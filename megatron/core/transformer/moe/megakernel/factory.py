# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Construction entry point for MoE megakernel backends."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

from torch import nn
from torch.distributed import ProcessGroup

from megatron.core.transformer.moe.megakernel.backend import MegakernelBackend

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig


def build_megakernel_backend(
    *,
    config: TransformerConfig,
    ep_group: ProcessGroup,
    routed_experts: nn.Module,
    shared_experts: nn.Module,
    num_local_experts: int,
) -> MegakernelBackend:
    """Build the configured megakernel backend.

    Backend imports are deliberately lazy so ordinary MCore MoE configurations
    do not acquire optional megakernel dependencies.
    """
    backend = config.moe_megakernel_backend
    if backend == "mok":
        from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel

        return MoKMegakernel(
            config=config,
            ep_group=ep_group,
            routed_experts=routed_experts,
            shared_experts=shared_experts,
            num_local_experts=num_local_experts,
        )
    if backend == "cgg":
        from megatron.core.transformer.moe.megakernel.cgg.backend import CGGMegakernel

        return CGGMegakernel(
            config=config,
            ep_group=ep_group,
            routed_experts=routed_experts,
            shared_experts=shared_experts,
            num_local_experts=num_local_experts,
        )
    raise ValueError(f"Unsupported MoE megakernel backend: {backend!r}")


def _cgg_shared_expert_bf16(config: TransformerConfig) -> bool:
    import os

    value = (config.moe_megakernel_backend_config or {}).get(
        "cgg_shared_expert_bf16", os.environ.get("CGG_SHARED_EXPERT_BF16", "0")
    )
    return str(value).lower() in ("1", "true")


def prepare_megakernel_shared_expert_config(config: TransformerConfig) -> TransformerConfig:
    """Return the config used to construct backend-compatible shared experts."""
    backend = config.moe_megakernel_backend
    if backend is None:
        return config
    if backend == "mok":
        from megatron.core.transformer.moe.megakernel.mok.weights import (
            prepare_shared_expert_config,
        )

        return prepare_shared_expert_config(config)
    if backend == "cgg":
        # CGG runs MCore's native shared expert: the model's own (MXFP8) config, or BF16 when asked.
        if _cgg_shared_expert_bf16(config):
            from megatron.core.transformer.moe.megakernel.mok.weights import (
                prepare_shared_expert_config,
            )

            return prepare_shared_expert_config(config)
        return config
    raise ValueError(f"Unsupported MoE megakernel backend: {backend!r}")


def megakernel_shared_expert_init_context(config: TransformerConfig):
    """Return the backend-specific context used to construct shared experts."""
    backend = config.moe_megakernel_backend
    if backend is None:
        return nullcontext()
    if backend == "mok":
        from megatron.core.fp8_utils import get_fp8_disabled_context

        # MOK consumes native BF16 shared weights. Disable any model-wide TE
        # fp8_model_init context while the authoritative MCore module is built.
        return get_fp8_disabled_context(config, is_init=True)
    if backend == "cgg":
        if _cgg_shared_expert_bf16(config):
            from megatron.core.fp8_utils import get_fp8_disabled_context

            return get_fp8_disabled_context(config, is_init=True)
        return nullcontext()
    raise ValueError(f"Unsupported MoE megakernel backend: {backend!r}")
