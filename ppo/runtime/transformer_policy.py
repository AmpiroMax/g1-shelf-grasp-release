"""Трансформерный актор в стиле UniGraspTransformer для нашего RL-раннера.

UniGraspTransformer (Wang et al., CVPR 2025, arXiv 2412.02699): RL-эксперты -> успешные траектории ->
офлайн-клонирование в трансформер. Здесь его архитектура встроена в наш rsl_rl-стек, чтобы обучать её
теми же способами, что и нашу LSTM: RL с нуля, SFT на роллаутах, SFT -> RL.

Устройство: вместо LSTM актора -- трансформер-энкодер над окном последних K нормированных наблюдений
(токен = одно наблюдение 146 чисел -> линейная проекция в d_model + обучаемая позиция). Выход -- вектор
последнего токена размерности d_model; дальше та же MLP-голова актора, те же вспомогательные головы.
Критик остаётся LSTM (асимметричный актор-критик как в основном рецепте).

«Скрытое состояние» для rsl_rl -- буфер истории (K, B, obs_dim): хранилище развёртки сохраняет его на
каждом шаге и режет по траекториям так же, как (h, c) у LSTM. В начале эпизода буфер обнуляется.
"""
from __future__ import annotations

from grasp_policy import GraspActorCriticRecurrent
from transformer_memory import TransformerMemory


class GraspActorCriticTransformer(GraspActorCriticRecurrent):
    """GraspActorCriticRecurrent с трансформером вместо LSTM у актора (критик -- LSTM)."""

    def __init__(self, obs, obs_groups, num_actions, tf_window=32, tf_layers=4, tf_heads=4, tf_ff=1024,
                 **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        num_actor_obs = sum(obs[g].shape[-1] for g in obs_groups["policy"])
        d_model = self.memory_a.rnn.hidden_size            # = rnn_hidden_dim: голова актора и aux-головы ждут его
        self.memory_a = TransformerMemory(num_actor_obs, d_model=d_model, window=tf_window, layers=tf_layers,
                                          heads=tf_heads, ff=tf_ff)
        n_par = sum(p.numel() for p in self.memory_a.parameters())
        print(f"[ugt] актор: трансформер d={d_model}, окно {tf_window}, слоёв {tf_layers}, голов {tf_heads}, "
              f"ff {tf_ff}; параметров памяти {n_par / 1e6:.2f} млн", flush=True)

    def actor_latent_padded(self, obs, masks, hidden_states):
        # GraspPPO.update сразу после act() на тех же траекториях просит латент для aux-голов:
        # берём сохранённый из act(), чтобы не держать в памяти второй граф трансформера
        lp = self.memory_a.last_padded
        if lp is not None and lp.shape[:2] == masks.shape[:2]:
            self.memory_a.last_padded = None
            return lp
        x = self.actor_obs_normalizer(self.get_actor_obs(obs))
        return self.memory_a.latent_padded(x, hidden_states)
