"""Gemma size configs used by the PyTorch pi0.5 model.

Excerpt of openpi's ``openpi/models/gemma.py``: only the ``Config`` dataclass and ``get_config`` for the two
variants pi0.5 uses. The JAX/Flax model code that lives in the original file is not needed by the PyTorch model.
"""

import dataclasses
from typing import Literal

PALIGEMMA_VOCAB_SIZE = 257_152


@dataclasses.dataclass
class Config:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


Variant = Literal["gemma_300m", "gemma_2b"]


def get_config(variant: Variant) -> Config:
    """Returns config for specified gemma variant."""
    if variant == "gemma_300m":
        # 311M params
        return Config(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    if variant == "gemma_2b":
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    raise ValueError(f"Unknown variant: {variant}")
