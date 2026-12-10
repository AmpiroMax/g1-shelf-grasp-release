"""Custom recurrent actor-critic + PPO for the grasp task.

Adds two auxiliary heads on top of the actor LSTM latent, trained jointly with
PPO:

  * forward model   - predicts the NEXT-step value of a small, task-relevant obs
                      subset (object position relative to the palm + per-finger
                      grip forces). Forces the hidden state to model how the
                      interaction evolves rather than reacting frame-by-frame.
  * system-ID head  - predicts the (domain-randomized) object mass and friction
                      from the interaction history. Classic RMA-style privileged
                      distillation into the recurrent state.

The critic is asymmetric: it additionally consumes the privileged obs group.
The auxiliary losses are computed in padded-sequence space so the next-step
target alignment is exact (masked by valid transitions).
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from rsl_rl.algorithms import PPO  # noqa: E402
from rsl_rl.modules import ActorCriticRecurrent  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from grasp_env import (  # noqa: E402
    ACTION_NAMES,
    AUX_OBS_NAMES,
    POLICY_OBS_NAMES,
    PRIV_OBS_NAMES,
)

# obs-group layout produced by grasp_env._get_observations
AUX_DIM = 8          # aux_target = obj_rel(3) + finger force mags(5)
SYSID_DIM = 2        # first two dims of the privileged group: mass, friction


class GraspActorCriticRecurrent(ActorCriticRecurrent):
    """ActorCriticRecurrent + a forward-model head and a system-ID head, both
    reading the actor's recurrent latent."""

    def __init__(self, obs, obs_groups, num_actions,
                 aux_head_dims=(128,), **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        hidden = self.memory_a.rnn.hidden_size

        def mlp(out_dim):
            layers, last = [], hidden
            for h in aux_head_dims:
                layers += [nn.Linear(last, h), nn.ELU()]
                last = h
            layers += [nn.Linear(last, out_dim)]
            return nn.Sequential(*layers)

        self.fwd_head = mlp(AUX_DIM)
        self.sysid_head = mlp(SYSID_DIM)

    def actor_latent_padded(self, obs, masks, hidden_states):
        """Recompute the actor LSTM output in padded (T, n_traj, hidden) space,
        matching obs group layout used for the PPO update."""
        x = self.get_actor_obs(obs)
        x = self.actor_obs_normalizer(x)
        # LSTM expects a (h, c) tuple; the storage yields it as a list
        if isinstance(hidden_states, list):
            hidden_states = tuple(hidden_states)
        out, _ = self.memory_a.rnn(x, hidden_states)
        return out


class GraspPPO(PPO):
    """PPO with the two auxiliary losses. Trimmed of RND / symmetry / multi-GPU
    branches (unused here) so the update loop stays explicit."""

    def __init__(self, policy, aux_fwd_coef=0.5, aux_sysid_coef=0.5,
                 corr_every=10, actor_freeze_iters=0, anchor_coef=0.0,
                 anchor_decay_iters=0, **kwargs):
        super().__init__(policy, **kwargs)
        self.aux_fwd_coef = aux_fwd_coef
        self.aux_sysid_coef = aux_sysid_coef
        # дообучение с SFT (рецепт A/B): сначала учится только критик, затем затухающий якорь к SFT-политике
        self.actor_freeze_iters = int(actor_freeze_iters)
        self.anchor_coef = float(anchor_coef)
        self.anchor_decay_iters = int(anchor_decay_iters)
        self.anchor_policy = None           # замороженная копия политики после загрузки SFT (set_anchor)
        self.corr_every = int(corr_every)
        self._update_count = 0
        # diagnostics consumed by GraspRunner.log()
        self.diag_scalars: dict[str, float] = {}
        self.diag_corr_fig = None
        # name -> index maps for the correlation panel
        n2i = {n: i for i, n in enumerate(POLICY_OBS_NAMES)}
        self._idx_objrel = [n2i[f"obj_rel/{a}"] for a in ("x", "y", "z")]
        self._idx_contact = [n2i[f"contact/{f}"]
                             for f in ("thumb", "index", "middle", "ring", "pinky")]
        self._idx_force = [n2i[f"force_mag/{f}"]
                           for f in ("thumb", "index", "middle", "ring", "pinky")]
        self._idx_height = n2i["height"]
        self._idx_tilt = PRIV_OBS_NAMES.index("tilt")

    def process_env_step(self, obs, rewards, dones, extras):
        """On bad physics (NaN/Inf): zero reward, truncate, and scrub the last
        ``nan_truncate_lookback`` transitions so PPO does not learn the actions
        that led into the blow-up."""
        bad = extras.get("bad_physics", None)
        lookback = int(extras.get("nan_truncate_lookback", 12))
        if bad is not None:
            bad = bad.to(device=rewards.device).reshape(-1).bool()
            if bad.any():
                rewards = rewards.clone()
                rewards[bad] = 0.0
                dones = dones.clone()
                if dones.dtype == torch.bool:
                    dones[bad] = True
                else:
                    dones[bad] = 1
                # Never value-bootstrap through a NaN truncation.
                if "time_outs" in extras:
                    time_outs = extras["time_outs"].clone()
                    time_outs = time_outs.to(device=rewards.device).reshape(-1)
                    time_outs[bad] = False
                    extras = dict(extras)
                    extras["time_outs"] = time_outs

        super().process_env_step(obs, rewards, dones, extras)

        if bad is None or not bool(bad.any()):
            return
        # storage.step already advanced past the just-written transition
        cur = int(self.storage.step) - 1
        if cur < 0:
            return
        env_ids = bad.nonzero(as_tuple=False).view(-1)
        start = max(0, cur - lookback)
        for idx in range(start, cur + 1):
            self.storage.rewards[idx, env_ids] = 0
            self.storage.dones[idx, env_ids] = 1

    def set_anchor(self, policy):
        """Замороженная копия SFT-политики для якоря (вызывается после загрузки SFT-весов)."""
        self.anchor_policy = policy
        for p in self.anchor_policy.parameters():
            p.requires_grad_(False)

    def _anchor_weight(self):
        if self.anchor_policy is None or self.anchor_coef <= 0.0:
            return 0.0
        u = self._update_count - self.actor_freeze_iters
        if u < 0:
            return 0.0
        if self.anchor_decay_iters <= 0:
            return self.anchor_coef
        return self.anchor_coef * max(0.0, 1.0 - u / self.anchor_decay_iters)

    def update(self):  # noqa: C901
        mean_value_loss = 0.0
        mean_anchor_loss = 0.0
        w_anchor = self._anchor_weight()
        freeze_actor = self._update_count < self.actor_freeze_iters
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_fwd_loss = 0.0
        mean_sysid_loss = 0.0
        # prediction accumulators (Group 2)
        acc_value = 0.0
        _n_act = self.storage.actions.shape[-1]          # 19 для хвата, 34 для хвата всем телом (wb_env)
        acc_action_mean = torch.zeros(_n_act, device=self.device)
        acc_action_std = torch.zeros(_n_act, device=self.device)
        acc_fwd_pred = torch.zeros(AUX_DIM, device=self.device)
        acc_sysid_pred = torch.zeros(SYSID_DIM, device=self.device)
        # per-dim prediction ERROR |pred_t - actual_{t+1}| (what we actually care
        # about, not the absolute predicted value)
        acc_fwd_err = torch.zeros(AUX_DIM, device=self.device)
        acc_sysid_err = torch.zeros(SYSID_DIM, device=self.device)

        generator = self.storage.recurrent_mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs)

        for (obs_batch, actions_batch, target_values_batch, advantages_batch,
             returns_batch, old_actions_log_prob_batch, old_mu_batch,
             old_sigma_batch, hid_states_batch, masks_batch) in generator:

            # -- actor / critic forward (standard PPO) --
            self.policy.act(obs_batch, masks=masks_batch,
                            hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(
                obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy

            # -- adaptive LR via KL --
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch)
                           + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                    kl_mean = torch.mean(kl)
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = self.learning_rate

            # -- surrogate loss --
            ratio = torch.exp(actions_log_prob_batch
                              - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # -- value loss --
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (
                    value_batch - target_values_batch).clamp(
                        -self.clip_param, self.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            # -- auxiliary losses (padded sequence space) --
            latent = self.policy.actor_latent_padded(
                obs_batch, masks_batch, hid_states_batch[0])       # (T, n, H)
            m = masks_batch.bool()                                  # (T, n)

            # forward model: predict aux_target at t+1 from latent at t
            fwd_pred = self.policy.fwd_head(latent)                 # (T, n, AUX)
            fwd_tgt = obs_batch["aux_target"]                       # (T, n, AUX)
            valid_next = m[:-1] & m[1:]                             # (T-1, n)
            if valid_next.any():
                fwd_err = (fwd_pred[:-1] - fwd_tgt[1:]).pow(2).sum(-1)
                fwd_loss = fwd_err[valid_next].mean()
            else:
                fwd_loss = latent.sum() * 0.0

            # system-ID: predict mass, friction (constant per env) from history
            sys_pred = self.policy.sysid_head(latent)              # (T, n, 2)
            sys_tgt = obs_batch["privileged"][..., :SYSID_DIM]
            sys_err = (sys_pred - sys_tgt).pow(2).sum(-1)
            sysid_loss = sys_err[m].mean()

            loss = (surrogate_loss
                    + self.value_loss_coef * value_loss
                    - self.entropy_coef * entropy_batch.mean()
                    + self.aux_fwd_coef * fwd_loss
                    + self.aux_sysid_coef * sysid_loss)

            # якорь к SFT-политике: квадрат разницы средних действий (KL при фиксированном std)
            if w_anchor > 0.0:
                with torch.no_grad():
                    self.anchor_policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
                    mu_anchor = self.anchor_policy.action_mean
                anchor_loss = (mu_batch - mu_anchor).pow(2).sum(-1).mean()
                loss = loss + w_anchor * anchor_loss
                mean_anchor_loss += float(anchor_loss)

            self.optimizer.zero_grad()
            loss.backward()
            if freeze_actor:
                # прогрев критика: актор (LSTM, MLP, std) не двигается -- Adam пропускает параметры без градиента
                for mod in (self.policy.memory_a, self.policy.actor):
                    for p_ in mod.parameters():
                        p_.grad = None
                for name in ("std", "log_std"):
                    if hasattr(self.policy, name):
                        getattr(self.policy, name).grad = None
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_fwd_loss += float(fwd_loss)
            mean_sysid_loss += float(sysid_loss)
            with torch.no_grad():
                # actor/critic outputs are unpadded -> shape (T, mini_envs, .)
                acc_value += value_batch.mean().item()
                acc_action_mean += mu_batch.mean(dim=(0, 1))
                acc_action_std += sigma_batch.mean(dim=(0, 1))
                # aux heads run in padded space -> mask with m
                acc_fwd_pred += fwd_pred[m].mean(dim=0)
                acc_sysid_pred += sys_pred[m].mean(dim=0)
                # per-dim absolute prediction error vs the NEXT-step target
                if valid_next.any():
                    fwd_abs = (fwd_pred[:-1] - fwd_tgt[1:]).abs()      # (T-1,n,AUX)
                    acc_fwd_err += fwd_abs[valid_next].mean(dim=0)
                acc_sysid_err += (sys_pred - sys_tgt).abs()[m].mean(dim=0)

        n = self.num_learning_epochs * self.num_mini_batches
        self._update_count += 1
        self._collect_diagnostics(
            n, acc_value, acc_action_mean, acc_action_std,
            acc_fwd_pred, acc_sysid_pred, acc_fwd_err, acc_sysid_err)
        self.storage.clear()
        return {
            "value_function": mean_value_loss / n,
            "surrogate": mean_surrogate_loss / n,
            "entropy": mean_entropy / n,
            "aux_forward": mean_fwd_loss / n,
            "aux_sysid": mean_sysid_loss / n,
            "anchor": mean_anchor_loss / n,
            "anchor_weight": w_anchor,
            "actor_frozen": float(freeze_actor),
        }

    # ------------------------------------------------------------------
    # TensorBoard diagnostics (flushed by GraspRunner.log)
    # ------------------------------------------------------------------
    def _collect_diagnostics(self, n, acc_value, acc_action_mean,
                             acc_action_std, acc_fwd_pred, acc_sysid_pred,
                             acc_fwd_err, acc_sysid_err):
        scalars: dict[str, float] = {}

        # -- Group 1: every input dimension, as fed to the model (raw) --
        pol = self.storage.observations["policy"].flatten(0, 1)   # (T*N, 115)
        priv = self.storage.observations["privileged"].flatten(0, 1)
        pol_mean = pol.mean(dim=0)
        priv_mean = priv.mean(dim=0)
        for name, v in zip(POLICY_OBS_NAMES, pol_mean.tolist()):
            scalars[f"Inputs/{name}"] = v
        for name, v in zip(PRIV_OBS_NAMES, priv_mean.tolist()):
            scalars[f"InputsPrivileged/{name}"] = v

        # -- Group 2: predictions of the model and each head --
        am = (acc_action_mean / n).tolist()
        asd = (acc_action_std / n).tolist()
        _names = list(ACTION_NAMES) + [f"wb_{k}" for k in range(max(0, len(am) - len(ACTION_NAMES)))]
        for name, mu, sd in zip(_names, am, asd):
            scalars[f"Predictions/action_mean/{name}"] = mu
            scalars[f"Predictions/action_std/{name}"] = sd
        scalars["Predictions/value"] = acc_value / n
        # forward-model: log the PREDICTION ERROR |pred_t - actual_{t+1}| per dim
        # (this is what matters; the raw predicted value is kept as _pred for ref)
        fwd_err = (acc_fwd_err / n).tolist()
        fwd_pred = (acc_fwd_pred / n).tolist()
        for name, e, p in zip(AUX_OBS_NAMES, fwd_err, fwd_pred):
            scalars[f"PredErr/forward_next/{name}"] = e
            scalars[f"Predictions/forward_next/{name}_pred"] = p
        # system-ID: prediction error vs the true (privileged) mass / friction
        sysid_err = (acc_sysid_err / n).tolist()
        sysid_pred = (acc_sysid_pred / n).tolist()
        scalars["PredErr/sysid/mass"] = sysid_err[0]
        scalars["PredErr/sysid/friction"] = sysid_err[1]
        scalars["Predictions/sysid/mass_pred"] = sysid_pred[0]
        scalars["Predictions/sysid/friction_pred"] = sysid_pred[1]
        scalars["Predictions/sysid/mass_true"] = float(priv_mean[0])
        scalars["Predictions/sysid/friction_true"] = float(priv_mean[1])

        self.diag_scalars = scalars

        # -- Correlation heatmap (every corr_every updates) --
        if self._update_count % self.corr_every == 0:
            self.diag_corr_fig = self._build_corr_fig(pol, priv)

    def _build_corr_fig(self, pol, priv):
        rew = self.storage.rewards.flatten(0, 1).squeeze(-1)
        val = self.storage.values.flatten(0, 1).squeeze(-1)
        act = self.storage.mu.flatten(0, 1).abs().mean(dim=-1)

        cols = {
            "obj_dist": pol[:, self._idx_objrel].norm(dim=-1),
            "n_contact": pol[:, self._idx_contact].sum(dim=-1),
            "force_mean": pol[:, self._idx_force].mean(dim=-1),
            "height": pol[:, self._idx_height],
            "tilt": priv[:, self._idx_tilt],
            "value": val,
            "action_mag": act,
            "reward": rew,
        }
        # subsample for speed
        m = pol.shape[0]
        idx = torch.randperm(m, device=pol.device)[:min(m, 8192)]
        data = torch.stack([v[idx] for v in cols.values()], dim=-1)
        data = data.float().cpu().numpy()
        labels = list(cols.keys())
        corr = np.corrcoef(data, rowvar=False)
        corr = np.nan_to_num(corr)

        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(corr, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                        color="black", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("input / output / reward correlations")
        fig.tight_layout()
        return fig


class GraspRunner(OnPolicyRunner):
    """OnPolicyRunner that also flushes the GraspPPO diagnostics (all inputs,
    all predictions, and the correlation heatmap) to TensorBoard each iter, and
    (optionally) drives the exploration noise std by an explicit schedule instead
    of letting the entropy bonus inflate it."""

    _std_sched = None
    _rew_hist: dict[str, list] = None
    _rew_iters: list = None
    # Exit code used by watch_train_dense when PhysX is permanently NaN.
    BAD_PHYSICS_EXIT = 42
    _bad_phys_watch = None
    _bad_phys_streak = 0
    _last_good_iter = -1

    def configure_bad_physics_watch(
            self, kill_iters: int = 5, threshold: float = 0.999,
            snapshot_every: int = 25):
        """Exit with BAD_PHYSICS_EXIT after ``kill_iters`` consecutive iters
        with bad_physics_frac >= threshold. While healthy, periodically snapshot
        ``model_last_good.pt`` for a clean process restart."""
        self._bad_phys_watch = dict(
            kill_iters=max(int(kill_iters), 1),
            threshold=float(threshold),
            snapshot_every=max(int(snapshot_every), 1),
        )
        self._bad_phys_streak = 0
        self._last_good_iter = -1

    def _bad_physics_frac_from_locs(self, locs) -> float | None:
        vals = []
        for d in (locs.get("ep_infos") or []):
            if isinstance(d, dict) and "Metrics/bad_physics_frac" in d:
                try:
                    vals.append(float(d["Metrics/bad_physics_frac"]))
                except (TypeError, ValueError):
                    pass
        if vals:
            return sum(vals) / len(vals)
        # Fallback: last-step flag on the unwrapped env.
        env = self.env
        for _ in range(4):
            if hasattr(env, "_bad_physics"):
                try:
                    return float(env._bad_physics.float().mean().item())
                except Exception:  # noqa: BLE001
                    break
            env = getattr(env, "unwrapped", None) or getattr(env, "env", None)
            if env is None:
                break
        return None

    def _maybe_handle_bad_physics(self, locs):
        cfg = self._bad_phys_watch
        if not cfg or self.log_dir is None:
            return
        import json
        import os
        frac = self._bad_physics_frac_from_locs(locs)
        if frac is None:
            return
        it = int(locs["it"])
        if self.writer is not None:
            self.writer.add_scalar("Metrics/bad_physics_frac_watch", frac, it)
        if frac < cfg["threshold"]:
            self._bad_phys_streak = 0
            self._last_good_iter = it
            if it % cfg["snapshot_every"] == 0:
                path = os.path.join(self.log_dir, "model_last_good.pt")
                self.save(path)
                ptr = os.path.join(self.log_dir, "last_good_ckpt.txt")
                with open(ptr, "w", encoding="utf-8") as f:
                    f.write(path + f"\niter={it}\n")
            return
        self._bad_phys_streak += 1
        print(
            f"[bad_physics_watch] frac={frac:.3f} streak="
            f"{self._bad_phys_streak}/{cfg['kill_iters']} (it={it})",
            flush=True,
        )
        if self._bad_phys_streak < cfg["kill_iters"]:
            return
        # Prefer pre-collapse snapshot; fall back to newest model_*.pt.
        good = os.path.join(self.log_dir, "model_last_good.pt")
        if not os.path.isfile(good):
            cands = sorted(
                (p for p in os.listdir(self.log_dir)
                 if p.startswith("model_") and p.endswith(".pt")
                 and p != "model_last_good.pt"),
                key=lambda n: int(
                    "".join(ch for ch in n if ch.isdigit()) or "0"),
            )
            good = os.path.join(self.log_dir, cands[-1]) if cands else ""
        marker = os.path.join(self.log_dir, "bad_physics_restart.json")
        payload = {
            "reason": "bad_physics",
            "iter": it,
            "bad_physics_frac": frac,
            "streak": self._bad_phys_streak,
            "last_good_iter": self._last_good_iter,
            "resume": good,
            "log_dir": self.log_dir,
        }
        with open(marker, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(
            f"[bad_physics_watch] KILL physx zombie → exit "
            f"{self.BAD_PHYSICS_EXIT}; resume={good!r} marker={marker}",
            flush=True,
        )
        raise SystemExit(self.BAD_PHYSICS_EXIT)

    def _accumulate_reward_breakdown(self, locs):
        """Record the per-component mean reward from this iteration's rollout so
        we can render a single stacked-bar summary (positive terms up, penalties
        down) instead of eyeballing dozens of scalar plots."""
        ep_infos = locs.get("ep_infos") or []
        if not ep_infos:
            return
        if self._rew_hist is None:
            self._rew_hist, self._rew_iters = {}, []
        keys = [k for k in ep_infos[0] if k.startswith("Reward/")]
        for k in keys:
            vals = [float(d[k]) for d in ep_infos if k in d]
            if vals:
                self._rew_hist.setdefault(k, []).append(sum(vals) / len(vals))
        self._rew_iters.append(int(locs["it"]))

    def _build_reward_stack_fig(self, last_n=48):
        comps = sorted(self._rew_hist)
        if not comps:
            return None
        iters = self._rew_iters[-last_n:]
        x = np.arange(len(iters))
        # consistent color per component across the run
        cmap = plt.get_cmap("tab20")
        cmap2 = plt.get_cmap("tab20b")
        colors = [cmap(i % 20) if (i // 20) % 2 == 0 else cmap2(i % 20)
                  for i in range(len(comps))]

        fig, ax = plt.subplots(figsize=(11, 6))
        pos_b = np.zeros(len(iters))
        neg_b = np.zeros(len(iters))
        for c, col in zip(comps, colors):
            series = self._rew_hist[c]
            v = np.array(series[-last_n:], dtype=float)
            if len(v) < len(iters):                       # pad shorter histories
                v = np.concatenate([np.zeros(len(iters) - len(v)), v])
            pos = np.clip(v, 0.0, None)
            neg = np.clip(v, None, 0.0)
            label = c.replace("Reward/", "")
            ax.bar(x, pos, bottom=pos_b, color=col, width=0.9,
                   label=label, edgecolor="none")
            ax.bar(x, neg, bottom=neg_b, color=col, width=0.9, edgecolor="none")
            pos_b += pos
            neg_b += neg
        # net-reward outline
        ax.plot(x, pos_b + neg_b, color="black", lw=1.5, label="NET")
        ax.axhline(0.0, color="black", lw=0.8)
        step = max(1, len(iters) // 12)
        ax.set_xticks(x[::step])
        ax.set_xticklabels([str(iters[i]) for i in range(0, len(iters), step)],
                           fontsize=7)
        ax.set_xlabel("iteration")
        ax.set_ylabel("mean per-step reward contribution")
        ax.set_title("reward contribution stack (up = reward, down = penalty)")
        ax.legend(fontsize=6, ncol=2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()
        return fig

    def configure_std_schedule(self, floor, amp0, cycles, total):
        """Freeze the policy noise std and drive it by a cosine oscillation whose
        peak amplitude decays linearly to `floor`:

            p    = it / total                       in [0, 1]
            osc  = 0.5 * (1 - cos(2*pi*cycles*p))    rise -> fall -> rise ...
            std  = floor + amp0 * (1 - p) * osc

        Starts at `floor`, rises to the first (largest) peak, oscillates while the
        envelope shrinks linearly, and converges to `floor` for final exploitation.
        Freezing the std param means the entropy bonus / PPO can no longer blow it
        up -- exploration is now fully under this schedule.
        """
        self._std_sched = dict(floor=float(floor), amp0=float(amp0),
                               cycles=float(cycles), total=max(int(total), 1))
        pol = self.alg.policy
        with torch.no_grad():
            if getattr(pol, "noise_std_type", "scalar") == "log":
                pol.log_std.requires_grad_(False)
            else:
                pol.std.requires_grad_(False)
        self._apply_std_schedule(0)

    def _scheduled_std(self, it):
        import math
        s = self._std_sched
        p = min(it / s["total"], 1.0)
        osc = 0.5 * (1.0 - math.cos(2.0 * math.pi * s["cycles"] * p))
        return s["floor"] + s["amp0"] * (1.0 - p) * osc

    def _apply_std_schedule(self, it):
        import math
        val = self._scheduled_std(it)
        pol = self.alg.policy
        with torch.no_grad():
            if getattr(pol, "noise_std_type", "scalar") == "log":
                pol.log_std.fill_(math.log(max(val, 1e-4)))
            else:
                pol.std.fill_(val)
        return val

    def log(self, locs, width=80, pad=35):
        super().log(locs, width, pad)
        # set the std for the NEXT iteration's rollout collection
        if self._std_sched is not None:
            val = self._apply_std_schedule(locs["it"] + 1)
            if self.writer is not None:
                self.writer.add_scalar("Policy/scheduled_std", val, locs["it"])
        # accumulate the per-component reward breakdown every iteration
        self._accumulate_reward_breakdown(locs)
        # PhysX NaN watchdog (may SystemExit)
        self._maybe_handle_bad_physics(locs)
        if self.writer is None:
            return
        it = locs["it"]
        for key, value in getattr(self.alg, "diag_scalars", {}).items():
            self.writer.add_scalar(key, value, it)
        fig = getattr(self.alg, "diag_corr_fig", None)
        if fig is not None and hasattr(self.writer, "add_figure"):
            self.writer.add_figure("Correlations/inputs_outputs_reward", fig, it)
            plt.close(fig)
            self.alg.diag_corr_fig = None
        # stacked reward-contribution summary (one image, refreshed periodically)
        corr_every = int(getattr(self.alg, "corr_every", 10))
        if (self._rew_hist and hasattr(self.writer, "add_figure")
                and it % corr_every == 0):
            rfig = self._build_reward_stack_fig()
            if rfig is not None:
                self.writer.add_figure("Rewards/contribution_stack", rfig, it)
                plt.close(rfig)
