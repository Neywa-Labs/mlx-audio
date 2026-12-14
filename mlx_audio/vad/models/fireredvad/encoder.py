# Adapted from FireRedTeam/FireRedVAD, fireredvad/core/detect_model.py.
# Copyright 2026 Xiaohongshu (Kaituo Xu, Wenpeng Li, Kai Huang, Kun Liu).
# Licensed under Apache-2.0; see LICENSE in this directory.

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from .config import ModelConfig


class FSMN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.padding = (config.lookback_order - 1) * config.lookback_stride
        self.lookback_filter = nn.Conv1d(
            config.projection_dim,
            config.projection_dim,
            config.lookback_order,
            dilation=config.lookback_stride,
            groups=config.projection_dim,
            bias=False,
        )

    def __call__(
        self, x: mx.array, cache: Optional[mx.array] = None
    ) -> tuple[mx.array, mx.array]:
        if cache is None:
            cache = mx.zeros((x.shape[0], self.padding, x.shape[2]), dtype=x.dtype)
        expected = (x.shape[0], self.padding, x.shape[2])
        if cache.shape != expected:
            raise ValueError(f"Expected FSMN cache shape {expected}, got {cache.shape}")
        context = mx.concatenate([cache, x], axis=1)
        new_cache = (
            context[:, -self.padding :, :] if self.padding else context[:, :0, :]
        )
        # A slice may retain the entire input allocation. Materialize the small history
        # so an idle stream holds only the configured lookback, even after a
        # large chunk. Evaluating it also releases the previous lazy graph.
        return x + self.lookback_filter(context), new_cache + mx.zeros_like(new_cache)


class DFSMNBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.projection_dim, config.hidden_dim)
        self.fc2 = nn.Linear(config.hidden_dim, config.projection_dim, bias=False)
        self.fsmn = FSMN(config)

    def __call__(
        self, x: mx.array, cache: Optional[mx.array] = None
    ) -> tuple[mx.array, mx.array]:
        memory, cache = self.fsmn(self.fc2(nn.relu(self.fc1(x))), cache)
        return memory + x, cache


class DFSMN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.idim, config.hidden_dim)
        self.fc2 = nn.Linear(config.hidden_dim, config.projection_dim)
        self.fsmn1 = FSMN(config)
        self.fsmns = [DFSMNBlock(config) for _ in range(config.num_layers - 1)]
        self.dnns = [
            nn.Linear(
                config.projection_dim if i == 0 else config.hidden_dim,
                config.hidden_dim,
            )
            for i in range(config.num_dnn_layers)
        ]

    def __call__(
        self, x: mx.array, caches: Optional[Sequence[Optional[mx.array]]] = None
    ) -> tuple[mx.array, list[mx.array]]:
        if caches is None:
            caches = [None] * (len(self.fsmns) + 1)
        if len(caches) != len(self.fsmns) + 1:
            raise ValueError("Expected one cache per FSMN layer")
        x = nn.relu(self.fc2(nn.relu(self.fc1(x))))
        x, cache = self.fsmn1(x, caches[0])
        new_caches = [cache]
        for layer, cache in zip(self.fsmns, caches[1:]):
            x, cache = layer(x, cache)
            new_caches.append(cache)
        for layer in self.dnns:
            x = nn.relu(layer(x))
        return x, new_caches
