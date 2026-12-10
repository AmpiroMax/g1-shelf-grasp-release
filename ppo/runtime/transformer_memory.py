"""TransformerMemory: трансформер по окну истории с интерфейсом rsl_rl Memory (без зависимостей от Isaac)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from rsl_rl.utils import unpad_trajectories


class TransformerMemory(nn.Module):
    def __init__(self, input_size: int, d_model: int = 256, window: int = 32, layers: int = 4,
                 heads: int = 4, ff: int = 1024):
        super().__init__()
        self.window = int(window)
        self.hidden_size = int(d_model)          # как у nn.LSTM: размер выхода памяти
        self.inp = nn.Linear(input_size, d_model)
        self.pos = nn.Parameter(torch.zeros(self.window, d_model))
        nn.init.normal_(self.pos, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout=0.0, activation="gelu",
                                               batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.hidden_states = None
        self.last_padded = None

    # окно (N, K, D_in) -> (N, d_model): вектор последнего токена
    def _encode(self, win: torch.Tensor) -> torch.Tensor:
        z = self.inp(win) + self.pos
        if torch.is_grad_enabled() and z.requires_grad:
            # обновление PPO: ~13 тыс. окон x 32 такта на мини-батч -- активации пересчитываются в обратном
            # проходе (gradient checkpointing), иначе ~34 ГБ на мини-батч
            for layer in self.enc.layers:
                z = checkpoint(layer, z, use_reentrant=False)
        else:
            z = self.enc(z)
        return self.norm(z[:, -1])

    def latent_padded(self, x: torch.Tensor, h0) -> torch.Tensor:
        """x (T, n, D) -- наблюдения траекторий (с паддингом), h0 (K, n, D) -- история до их начала.
        Возвращает (T, n, d_model): для шага t окно = последние K наблюдений, заканчивая x[t]."""
        if isinstance(h0, (list, tuple)):
            h0 = h0[0]
        T, n, D = x.shape
        K = self.window
        seq = torch.cat([h0, x], 0)                          # (K+T, n, D)
        win = seq.unfold(0, K, 1)[1:]                        # (T, n, D, K): окна, заканчивающиеся на x[t]
        win = win.permute(0, 1, 3, 2).reshape(T * n, K, D)
        return self._encode(win).view(T, n, -1)

    def forward(self, input, masks=None, hidden_states=None):
        if masks is not None:                                # обновление PPO по траекториям
            if hidden_states is None:
                raise ValueError("TransformerMemory: в режиме обновления нужен буфер истории")
            out = self.latent_padded(input, hidden_states)
            self.last_padded = out           # переиспользуется aux-головами (не считать трансформер дважды)
            return unpad_trajectories(out, masks)
        # развёртка / инференс: сдвигаем буфер и кодируем окно
        B, D = input.shape
        if self.hidden_states is None or self.hidden_states.shape[1] != B:
            self.hidden_states = torch.zeros(self.window, B, D, device=input.device, dtype=input.dtype)
        self.hidden_states = torch.cat([self.hidden_states[1:], input.unsqueeze(0)], 0)
        return self._encode(self.hidden_states.permute(1, 0, 2)).unsqueeze(0)

    def reset(self, dones=None, hidden_states=None):
        if dones is None:
            self.hidden_states = hidden_states
        elif self.hidden_states is not None:
            self.hidden_states[:, dones == 1, :] = 0.0

    def detach_hidden_states(self, dones=None):
        if self.hidden_states is not None:
            self.hidden_states = self.hidden_states.detach()
