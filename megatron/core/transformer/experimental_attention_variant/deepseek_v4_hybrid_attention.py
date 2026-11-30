# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


import inspect
import os
import warnings
from dataclasses import dataclass
from functools import partial
from types import MethodType
from typing import Callable, NoReturn, Optional, Union

import torch

from megatron.core import tensor_parallel
from megatron.core.dist_checkpointing.mapping import (
    ReplicaId,
    ShardedStateDict,
    ShardedTensor,
    ShardedTensorFactory,
)
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fusions.fused_mla_yarn_rope_apply import fused_mla_rope_inplace
from megatron.core.fusions.fused_q_norm_rope import (
    fused_q_norm_rope,
    fused_q_norm_rope_disabled,
    fused_q_norm_rope_supported,
    mxfp8_grad_output_quantizer,
)
from megatron.core.models.common.embeddings import (
    RotaryEmbedding,
    YarnRotaryEmbedding,
    apply_rotary_pos_emb,
)
from megatron.core.ops.norm.torch_norm import LayerNormBuilder
from megatron.core.packed_seq_params import resolve_cp_group
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.process_groups_config import ProcessGroupCollection, resolve_gtp_remat_group
from megatron.core.transformer.attention import Attention, QKVLayout
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.csa import (
    _build_csa_submodule,
    dsv4_gtp_remat_kwargs,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    headtail_layout,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import get_pg_size, is_te_min_version

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import (
        TELinear,
        attach_gtp_to_te_batched_linear,
        set_save_original_input,
    )
else:
    TEColumnParallelLinear, TELinear, set_save_original_input = (None, None, None)
    attach_gtp_to_te_batched_linear = None


def _cpd1_hoist_hca_gather_enabled() -> bool:
    """Return whether DSV4_CPD1=1 hoists the HCA compressor and its CP all-gather."""
    return os.environ.get("DSV4_CPD1", "0") == "1"


def _x13_keep_q_up_enabled() -> bool:
    """Return whether DSV4_X13=1 keeps the Q-up output under mla_up_proj recompute."""
    return os.environ.get("DSV4_X13", "0") == "1"


def _attn_offload_v2_enabled() -> bool:
    """Return whether DSV4_ATTN_OFFLOAD_V2=1 extends the core_attn offload group over the
    grouped output projection (see DSv4HybridAttention.forward)."""
    return os.environ.get("DSV4_ATTN_OFFLOAD_V2", "0") == "1"


@torch.compile
def _q_rms_norm(q: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused RMS normalization for query tensor (no learnable weight)."""
    return q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)


def _initialize_grouped_output_projection(
    weight: torch.Tensor, *, init_method: Callable[[torch.Tensor], None]
) -> None:
    """Initialize a grouped weight with the legacy 2D parameter layout."""
    init_method(weight.view(-1, weight.size(-1)))


def _skip_initialization(weight: torch.Tensor) -> None:
    """Leave the weight uninitialized when ``perform_initialization`` is disabled."""


def _batched_linear_batch_dim_kwargs(op_cls) -> dict:
    """Input batch-dimension kwarg for TE ``BatchedLinear``.

    TE main names it ``input_batch_dim``; some TE 2.22 dev builds name it ``batch_dim``.
    """
    try:
        params = inspect.signature(op_cls).parameters
    except (TypeError, ValueError):
        params = {}
    if "input_batch_dim" not in params and "batch_dim" in params:
        return {"batch_dim": -2}
    return {"input_batch_dim": -2}


@dataclass
class DSv4HybridSelfAttentionSubmodules:
    """Submodules for the DSv4HybridAttention layer."""

    q_layernorm: LayerNormBuilder
    kv_layernorm: LayerNormBuilder

    linear_q_down_proj: Union[ModuleSpec, type] = None
    linear_q_up_proj: Union[ModuleSpec, type] = None
    linear_kv_proj: Union[ModuleSpec, type] = None
    core_attention: Union[ModuleSpec, type] = None
    linear_o_group_proj: Union[ModuleSpec, type] = None
    linear_proj: Union[ModuleSpec, type] = None


class DSv4HybridAttention(Attention):
    """DeepSeek-v4 Hybrid Attention layer."""

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: DSv4HybridSelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        cp_comm_type: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        pp_layer_offset: Optional[int] = None,
        is_mtp_layer: bool = False,
        compress_ratio: Optional[int] = None,
        name: str | None = None,
    ) -> None:

        if pg_collection is None:
            raise ValueError("DSv4 hybrid attention requires an explicit ProcessGroupCollection.")
        if config.experimental_attention_variant != "dsv4_hybrid":
            raise ValueError(
                "DSv4 attention requires experimental_attention_variant='dsv4_hybrid' "
                "so the config validates and derives DSv4 projection dimensions."
            )
        assert config.multi_latent_attention, "Currently only MLA supports sparse attention."
        assert config.qk_l2_norm is False, "qk_l2_norm is not supported with MLA."
        assert (
            config.transformer_impl == "transformer_engine"
        ), "DSv4 HybridModel currently supports only the transformer-engine implementation."

        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attention_type=attention_type,
            attn_mask_type=attn_mask_type,
            pg_collection=pg_collection,
            cp_comm_type=cp_comm_type,
            pp_layer_offset=pp_layer_offset,
            is_mtp_layer=is_mtp_layer,
            name=name,
        )
        self.config: MLATransformerConfig

        assert (
            get_pg_size(self.pg_collection.tp) == 1
        ), "DSv4 Hybrid Attention only supports TP size 1."

        assert (
            not self.checkpoint_core_attention
        ), "Checkpoint core attention is not supported in DSv4 Hybrid Attention."
        assert (
            not self.offload_qkv_linear
        ), "Offload qkv linear is not supported in DSv4 Hybrid Attention."

        self.query_projection_size = self.config.v_head_dim * self.config.num_attention_heads

        self.q_head_dim = self.config.v_head_dim

        self.key_hidden_size = self.q_head_dim
        self.val_hidden_size = self.config.v_head_dim

        self.recompute_up_proj = (
            self.config.recompute_granularity == 'selective'
            and "mla_up_proj" in self.config.recompute_modules
        )
        self.qkv_up_checkpoint = None
        # X13 (DSV4_X13=1, default off): under mla_up_proj recompute, run the Q-up GEMM outside
        # the checkpoint. Its bf16 output is saved as the checkpoint input (about 512 MiB per
        # layer x microbatch at 4,096 tokens x 128 x 512) and TE saves its MXFP8 input for wgrad,
        # so backward no longer recomputes the Q-up fprop GEMM, its input quantize and its scale
        # swizzle. The Q norm/RoPE and the whole KV path are still recomputed. Numerics are
        # unchanged: the same GEMM on the same quantized operands, run once instead of twice.
        self.keep_q_up_output = self.recompute_up_proj and _x13_keep_q_up_enabled()
        # CP-D1 (DSV4_CPD1=1, default off): on HCA layers (compressor, no indexer) under THD
        # CP, run the compressor right after the Q down-projection and launch its CP
        # all-gather before the rest of the Q/KV path, which then covers it; its backward
        # reduce-scatter is waited by a deferred edge. Same kernels and collectives.
        self.cpd1_hoist_hca_gather = _cpd1_hoist_hca_gather_enabled()
        # Attention offload V2 (DSV4_ATTN_OFFLOAD_V2=1, default off): with core_attn offload,
        # the core_attn group also covers the grouped output projection, the other saver of
        # the sparse-attention output, so offloading that output frees it.
        self.attn_offload_v2 = _attn_offload_v2_enabled()

        self.softmax_scale = None

        # Per-layer compress ratio. When set explicitly (e.g. hybrid 'C'/'H' layer symbols
        # pass compress_ratio=4/128 via the spec), use it directly; otherwise fall back to the
        # per-(global)-layer csa_compress_ratios array (GPT-parity / array-driven path).
        _ratio_idx = self.config.num_layers + layer_number - 1 if is_mtp_layer else layer_number - 1
        if compress_ratio is None:
            compress_ratio = getattr(self.config, "compress_ratio", None)
        if compress_ratio is None:
            if _ratio_idx >= len(self.config.csa_compress_ratios):
                layer_kind = "MTP" if is_mtp_layer else "decoder"
                raise ValueError(
                    "csa_compress_ratios does not contain an entry for "
                    f"{layer_kind} layer {layer_number}: index {_ratio_idx} requires at least "
                    f"{_ratio_idx + 1} entries, got {len(self.config.csa_compress_ratios)}."
                )
            compress_ratio = self.config.csa_compress_ratios[_ratio_idx]
        # compress_ratio == 0 is a sliding-window-only layer (the 'W' symbol): no compressor /
        # no top-k indexer (see CompressedSparseAttention) AND standard (non-YARN) rope.
        use_compressed_yarn = compress_ratio > 1
        self._dsv4_compress_ratio = compress_ratio
        self._dsv4_uses_yarn_rope = use_compressed_yarn
        rope_base = (
            self.config.csa_compress_rotary_base if use_compressed_yarn else self.config.rotary_base
        )
        self._dsv4_compress_ratio = compress_ratio
        self._dsv4_rope_base = rope_base
        self._dsv4_uses_yarn_rope = use_compressed_yarn
        if not use_compressed_yarn:
            self.rotary_pos_emb = RotaryEmbedding(
                self.config.qk_pos_emb_head_dim,
                rotary_percent=self.config.rotary_percent,
                rotary_base=rope_base,
                cp_group=self.pg_collection.cp,
            )
        else:
            self.rotary_pos_emb = YarnRotaryEmbedding(
                self.config.qk_pos_emb_head_dim,
                rotary_base=rope_base,
                scaling_factor=self.config.rotary_scaling_factor,
                original_max_position_embeddings=self.config.original_max_position_embeddings,
                beta_fast=self.config.beta_fast,
                beta_slow=self.config.beta_slow,
                mscale=self.config.mscale,
                mscale_all_dim=self.config.mscale_all_dim,
                cp_group=self.pg_collection.cp,
            )

        core_attn_extra_kwargs = {
            "rotary_pos_emb": self.rotary_pos_emb,
            "compress_ratio": compress_ratio,
            "is_mtp_layer": is_mtp_layer,
            "name": (name + ".core_attention") if name is not None else None,
        }
        self.core_attention = _build_csa_submodule(
            submodules.core_attention,
            config=self.config,
            layer_number=self.layer_number,
            attn_mask_type=self.attn_mask_type,
            attention_type=self.attention_type,
            softmax_scale=self.softmax_scale,
            k_channels=self.q_head_dim,
            v_channels=self.config.v_head_dim,
            cp_comm_type=cp_comm_type,
            pg_collection=self.pg_collection,
            **core_attn_extra_kwargs,
        )

        # Output.
        self.o_local_groups = self.config.o_groups
        self.output_projection_local_groups = self.o_local_groups
        assert (
            self.query_projection_size % self.config.o_groups == 0
        ), "num_attention_heads * v_head_dim must be divisible by o_groups"
        group_proj_in_size = self.query_projection_size // self.config.o_groups
        device = (
            torch.device("cpu")
            if self.config.use_cpu_initialization
            else torch.device("cuda", torch.cuda.current_device())
        )
        self._uses_te_batched_linear = submodules.linear_o_group_proj is not None
        self._linear_o_group_proj_gtp = False
        if not self._uses_te_batched_linear:
            warnings.warn(
                "transformer_engine.pytorch.ops.BatchedLinear is unavailable. Please upgrade "
                "Transformer Engine to avoid a performance regression; "
                "DSv4HybridAttention.linear_o_group_proj is falling back to torch.einsum.",
                stacklevel=2,
            )
            group_proj_out_size = self.config.o_groups * self.config.o_lora_rank
            linear_o_group_proj = torch.empty(
                group_proj_out_size,
                group_proj_in_size,
                device=device,
                dtype=self.config.params_dtype,
            )
            if self.config.perform_initialization:
                self.config.init_method(linear_o_group_proj)
            self.linear_o_group_proj = torch.nn.Parameter(linear_o_group_proj)
        else:
            self.linear_o_group_proj = build_module(
                submodules.linear_o_group_proj,
                self.o_local_groups,
                group_proj_in_size,
                self.config.o_lora_rank,
                **_batched_linear_batch_dim_kwargs(submodules.linear_o_group_proj),
                device=device,
                dtype=self.config.params_dtype,
                bias=False,
                accumulate_into_main_grad=self.config.gradient_accumulation_fusion,
                init_method=(
                    partial(
                        _initialize_grouped_output_projection, init_method=self.config.init_method
                    )
                    if self.config.perform_initialization
                    else _skip_initialization
                ),
                name=(name + ".linear_o_group_proj") if name is not None else None,
            )
            set_save_original_input(self.linear_o_group_proj)
            # GTP shards the grouped weight as its [groups * rank, input] matrix rows, which is
            # already the checkpoint and Muon layout (see attach_gtp_to_te_batched_linear).
            self._linear_o_group_proj_gtp = attach_gtp_to_te_batched_linear(
                self.linear_o_group_proj,
                resolve_gtp_remat_group(self.pg_collection, is_expert=False),
                replica_group=getattr(self.pg_collection, "dp_cp", None),
            )
            if not self._linear_o_group_proj_gtp:
                # TE owns a [groups, rank, input] parameter, but Muon must still
                # orthogonalize the same complete matrix as the legacy einsum path.
                self.linear_o_group_proj.weight.muon_matrix_shape = (
                    self._linear_o_group_proj_checkpoint_shape
                )
            self._register_state_dict_hook(self._linear_o_group_proj_state_dict_hook)

        linear_proj_in_size = self.config.o_groups * self.config.o_lora_rank

        self.linear_proj = build_module(
            submodules.linear_proj,
            linear_proj_in_size,
            self.config.hidden_size,
            config=self.config,
            init_method=self.config.output_layer_init_method,
            bias=self.config.add_bias_linear,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name='proj',
            tp_group=self.pg_collection.tp,
            pg_collection=self.pg_collection,
        )

        if (
            HAVE_TE
            and isinstance(self.linear_proj, TELinear)
            and (
                (
                    self.config.fp8
                    and self.config.fp8_recipe != 'delayed'
                    and is_te_min_version("2.6.0dev0")
                )
                or (self.config.fp4 and is_te_min_version("2.7.0.dev0"))
            )
        ):
            # For fp8/fp4 training, the output of the fused core_attn is saved by itself, and
            # linear_proj also saves the quantized tensor of this output. Here we set the
            # linear_proj to save the original input tensors to avoid the extra memory usage of
            # the quantized tensor.
            set_save_original_input(self.linear_proj)

    def _apply(self, fn, recurse=True):
        """Restore grouped-projection weight attributes that TE quantized conversions drop.

        ``Module._apply`` moves a quantized parameter with ``swap_tensors``, which exchanges its
        whole ``__dict__``: the object survives but loses externally attached state (Muon's
        ``muon_matrix_shape``, GTP's shard metadata). TE modules re-attach that state in their
        own ``_apply``; TE fusible ops such as ``BatchedLinear`` do not, so do it here.
        """
        if not self._uses_te_batched_linear:
            return super()._apply(fn, recurse=recurse)
        old_weight = self.linear_o_group_proj.weight
        attrs = dict(old_weight.__dict__)
        result = super()._apply(fn, recurse=recurse)
        new_weight = self.linear_o_group_proj.weight
        for key, value in attrs.items():
            if key in new_weight.__dict__:
                continue  # tensor state that moved with the swap; the new value is right
            if isinstance(value, MethodType) and value.__self__ is old_weight:
                value = MethodType(value.__func__, new_weight)
            setattr(new_weight, key, value)
        return result

    @property
    def _linear_o_group_proj_weight(self) -> torch.nn.Parameter:
        """Return the grouped output-projection weight from either implementation."""
        if self._uses_te_batched_linear:
            return self.linear_o_group_proj.weight
        return self.linear_o_group_proj

    @property
    def _linear_o_group_proj_checkpoint_shape(self) -> tuple[int, int]:
        """Legacy 2D checkpoint shape for the grouped output projection."""
        return (
            self.o_local_groups * self.config.o_lora_rank,
            self._linear_o_group_proj_weight.size(-1),
        )

    def _linear_o_group_proj_state_dict_hook(
        self, module, state_dict, prefix, local_metadata
    ) -> None:
        """Serialize the TE grouped output projection in its legacy 2D layout."""
        assert module is self
        checkpoint_key = f"{prefix}linear_o_group_proj"
        runtime_key = f"{checkpoint_key}.weight"
        weight = state_dict.pop(runtime_key)
        if not self._linear_o_group_proj_gtp:
            # A GTP weight is already this rank's rows of the 2D layout.
            weight = weight.reshape(self._linear_o_group_proj_checkpoint_shape)
        state_dict[checkpoint_key] = weight
        state_dict.pop(f"{prefix}linear_o_group_proj._extra_state", None)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Map legacy 2D grouped projection weights into TE's 3D layout."""
        if self._uses_te_batched_linear:
            checkpoint_key = f"{prefix}linear_o_group_proj"
            runtime_key = f"{checkpoint_key}.weight"
            if checkpoint_key in state_dict:
                checkpoint_weight = state_dict.pop(checkpoint_key)
                state_dict.setdefault(runtime_key, checkpoint_weight)
            checkpoint_weight = state_dict.get(runtime_key)
            if (
                isinstance(checkpoint_weight, torch.Tensor)
                and tuple(checkpoint_weight.shape) == self._linear_o_group_proj_checkpoint_shape
            ):
                state_dict[runtime_key] = checkpoint_weight.reshape(
                    self._linear_o_group_proj_weight.shape
                )
            state_dict.setdefault(f"{prefix}linear_o_group_proj._extra_state", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """Map TE's 3D grouped weight to the legacy 2D dist-checkpoint layout."""
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if not self._uses_te_batched_linear:
            return sharded_state_dict

        checkpoint_key = f"{prefix}linear_o_group_proj"
        runtime_key = f"{checkpoint_key}.weight"
        runtime_sharded_weight = sharded_state_dict.pop(runtime_key)
        sharded_state_dict.pop(f"{prefix}linear_o_group_proj._extra_state", None)
        assert isinstance(runtime_sharded_weight, ShardedTensor)
        if self._linear_o_group_proj_gtp:
            # The GTP weight is a row shard of the legacy [groups * rank, input] matrix, and the
            # generic GTP sharding already placed it there (axis-0 offset, padding, replica id).
            runtime_sharded_weight.key = checkpoint_key
            sharded_state_dict[checkpoint_key] = runtime_sharded_weight
            return sharded_state_dict
        runtime_shape = runtime_sharded_weight.local_shape
        assert len(runtime_shape) == 3, runtime_shape
        local_groups, local_rank, local_in_features = runtime_shape
        checkpoint_shape = (local_groups * local_rank, local_in_features)

        # TP is fixed at one for DSv4. The only possible parameter sharding is
        # FSDP along the group axis, which becomes axis 0 in the legacy layout.
        group_axis = len(sharded_offsets)
        assert runtime_sharded_weight.prepend_axis_num == group_axis
        assert runtime_sharded_weight.axis_fragmentations is not None
        group_fragmentation = runtime_sharded_weight.axis_fragmentations[group_axis]
        group_offset = runtime_sharded_weight.global_offset[group_axis]
        group_rank, remainder = divmod(group_offset, local_groups)
        assert remainder == 0
        checkpoint_group_offset = (group_axis, group_rank, group_fragmentation)

        @torch.no_grad()
        def build_fn(
            key: str, tensor: torch.Tensor, replica_id: ReplicaId, flattened_range: Optional[slice]
        ) -> ShardedTensor:
            if flattened_range is not None:
                raise ValueError(
                    "DSv4 grouped output projection does not support the deprecated "
                    "fully_sharded_model_space optimizer checkpoint format"
                )
            return ShardedTensor.from_rank_offsets(
                key,
                tensor.reshape(checkpoint_shape),
                *sharded_offsets,
                checkpoint_group_offset,
                replica_id=replica_id,
                prepend_axis_num=len(sharded_offsets),
            )

        def merge_fn(checkpoint_tensor: torch.Tensor) -> torch.Tensor:
            return checkpoint_tensor.reshape(runtime_shape)

        runtime_weight = runtime_sharded_weight.data
        assert runtime_weight is not None
        sharded_state_dict[checkpoint_key] = ShardedTensorFactory(
            checkpoint_key, runtime_weight, build_fn, merge_fn, runtime_sharded_weight.replica_id
        )
        return sharded_state_dict

    def _apply_linear_o_group_proj(self, input_: torch.Tensor) -> torch.Tensor:
        """Apply TE BatchedLinear when available, otherwise use the legacy einsum."""
        if self._uses_te_batched_linear:
            return self.linear_o_group_proj(input_)
        weight = self._linear_o_group_proj_weight.reshape(
            self.o_local_groups, self.config.o_lora_rank, -1
        )
        return torch.einsum("...gd,grd->...gr", input_, weight)

    def _post_o_group_proj(
        self, attn_out: torch.Tensor, q_compressed: torch.Tensor
    ) -> torch.Tensor:
        """Hook between the grouped output projection and ``linear_proj``.

        Runs after the grouped output projection (wo_a, ``linear_o_group_proj``) and before
        ``linear_proj`` (wo_b). The default returns ``attn_out`` unchanged, which leaves the
        forward pass, the backward pass and the state dict bitwise unchanged. A subclass can
        override it, for example to gate ``attn_out`` with a projection of ``q_compressed``.
        DSv4 attention asserts a tensor-parallel size of 1, so the widths below are global.

        Args:
            attn_out: Grouped output projection result in
                ``[s, b, output_projection_groups * output_projection_lora_rank]`` layout,
                or ``[t, 1, output_projection_groups * output_projection_lora_rank]`` for
                packed THD input.
            q_compressed: ``q_layernorm`` output, reshaped to the leading dims of
                ``attn_out``: ``[s, b, q_lora_rank]``, or ``[t, 1, q_lora_rank]`` for packed
                THD input.

        Returns:
            A tensor with the shape and dtype of ``attn_out``. It becomes the ``linear_proj``
            input.

        Note:
            This hook runs before the ``attn_proj`` fine-grained activation offload group,
            whose input (the tensor returned here) is force-released after it is offloaded.
            An override must therefore not save the returned tensor, or a tensor that shares
            its storage, for backward. An override that builds Transformer Engine linears
            under ``delay_wgrad_compute`` must also override ``backward_dw`` so that their
            weight gradients are computed. With ``DSV4_ATTN_OFFLOAD_V2=1`` and core_attn
            offload, it runs inside the ``core_attn`` group, which offloads what it saves.
        """
        return attn_out

    def _offload_v2_external_tensors(self, *region_inputs) -> list:
        """Tensors whose storages outlive the core_attn offload group (DSV4_ATTN_OFFLOAD_V2).

        The region inputs that stay alive outside it (the attention input, the Q latent and
        the CP boundary rows, all kept by the Q/KV up-projection and its checkpoint), plus this
        module's weights, buffers and Transformer Engine quantized-weight caches. The group
        keeps these storages, and every alias of them, on GPU: copying them frees nothing.
        """
        tensors = [tensor for tensor in region_inputs if tensor is not None]
        tensors += self.parameters()
        tensors += self.buffers()
        for module in self.modules():
            workspaces = getattr(module, "_fp8_workspaces", None)
            if isinstance(workspaces, dict):
                tensors += workspaces.values()
        return tensors

    def _project_core_attention_output(
        self, core_attn_out: torch.Tensor, q_compressed: torch.Tensor, packed_seq_params
    ) -> torch.Tensor:
        """Grouped output projection of the core-attention output, up to ``linear_proj``.

        Also releases the Q/KV up-projection checkpoint outputs, recomputed when the gradient
        of the core-attention output is ready, which is after this projection's backward.
        """
        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            # reshape to same output shape as unpacked case
            # (t, np, hn) -> (t, b=1, h=np*hn)
            # t is the pack size = sum (sq_i)
            # note that batch is a dummy dimension in the packed case
            core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)

        if self.recompute_up_proj:
            assert self.qkv_up_checkpoint is not None
            self.qkv_up_checkpoint.discard_output_and_register_recompute(core_attn_out)
            self.qkv_up_checkpoint = None

        # ``core_attention`` already applied the inverse RoPE to the last
        # qk_pos_emb_head_dim of each head, fusing it into the sparse-attention
        # Function where that path allows it.

        # Grouped output
        core_attn_out = core_attn_out.view(
            core_attn_out.size(0), core_attn_out.size(1), self.o_local_groups, -1
        )
        core_attn_out = self._apply_linear_o_group_proj(core_attn_out)
        core_attn_out = core_attn_out.reshape(*core_attn_out.shape[:-2], -1)
        return self._post_o_group_proj(
            core_attn_out, q_compressed.reshape(*core_attn_out.shape[:-1], q_compressed.size(-1))
        )

    def forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        position_ids=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
    ):
        """Forward pass for DeepSeek-v4 Hybrid Attention"""
        assert (
            rotary_pos_emb is None
        ), "Rotary position embeddings should not be passed into DSv4HybridAttention."
        assert (
            attention_bias is None
        ), "Attention bias should not be passed into DSv4HybridAttention."
        assert (
            rotary_pos_cos is None and rotary_pos_sin is None
        ), "DSv4HybridAttention does not support Flash Decoding"
        assert (
            not rotary_pos_cos_sin
        ), "Flash-infer rope has not been tested with DSv4HybridAttention."
        assert (
            inference_context is None and inference_params is None
        ), "Inference is not supported for DSv4HybridAttention."

        # Select this microbatch's dynamic CP group. QKV captures it explicitly
        # for recompute; the rest of this forward reads it from pg_collection.
        # Restore the static group before returning.
        _orig_cp_group = self.pg_collection.cp
        cp_group = resolve_cp_group(_orig_cp_group, packed_seq_params)

        cp_size = cp_group.size()
        qkv_format = packed_seq_params.qkv_format if packed_seq_params is not None else None
        if cp_size > 1 and qkv_format != 'thd':
            raise ValueError("DSv4 Hybrid with CP requires qkv_format='thd'.")
        use_thd_cp = cp_size > 1 and qkv_format == 'thd'
        if use_thd_cp and packed_seq_params.cp_partition_mode not in ("contiguous", "headtail"):
            raise ValueError("DSv4 THD CP requires a contiguous CP partition.")
        self.pg_collection.cp = cp_group
        _zz_dump = headtail_layout.debug_dump_wanted(self.layer_number)
        _zz_dump_in = hidden_states if _zz_dump else None

        boundary_hidden = None
        if use_thd_cp and headtail_layout.is_headtail(packed_seq_params):
            # DSV4_ZZ head/tail layout: two boundaries [bA | bB] from ranks r-1 and r+1.
            boundary_hidden, hidden_states = headtail_layout.exchange_boundary_hidden_headtail(
                hidden_states,
                self._dsv4_compress_ratio,
                self.config.csa_window_size,
                self.pg_collection.cp,
            )
        elif use_thd_cp:
            # Later consumers use the returned alias of hidden_states, so the boundary
            # gradient goes into the tail rows of their summed gradient in place.
            boundary_hidden, hidden_states = cp_utils.exchange_cp_boundary_hidden(
                hidden_states,
                self._dsv4_compress_ratio,
                self.config.csa_window_size,
                self.pg_collection.cp,
                return_local=True,
            )

        # =====================
        # Query, Key, and Value
        # =====================
        # Get the query, key and value tensors based on the type of attention -
        # self or cross attn.
        qkv = self.get_query_key_value_tensors(
            hidden_states,
            key_value_states,
            position_ids,
            packed_seq_params,
            inference_context=inference_context,
            boundary_hidden=boundary_hidden,
        )
        if use_thd_cp:
            query, key, value, q_compressed, kv_compressed, boundary_kv = qkv
        else:
            query, key, value, q_compressed, kv_compressed = qkv
            boundary_kv = None

        # TODO: Currently, TE can only accept contiguous tensors for MLA
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()

        # ==================================
        # core attention computation
        # ==================================
        # Need corresponding TE change
        offload_core_attn = self.offload_core_attention and self.training
        # V2: the sparse-attention output is saved both by core attention and by the grouped
        # output projection, so the group must cover both for its offload to free the output.
        # The region inputs that stay alive outside it (attention input, Q latent, CP boundary
        # rows, weights) are registered so the group keeps them on GPU instead of copying them.
        offload_v2 = offload_core_attn and self.attn_offload_v2
        external_tensors = None
        if offload_v2:
            external_tensors = self._offload_v2_external_tensors(
                hidden_states, q_compressed, boundary_hidden
            )
        core_attn_manager = off_interface(
            offload_core_attn, query, "core_attn", external_tensors=external_tensors
        )
        with core_attn_manager as query:
            core_attn_out = self.core_attention(
                query,
                key,
                value,
                attention_mask,
                packed_seq_params=packed_seq_params,
                x=hidden_states,
                qr=q_compressed,
                boundary_hidden=boundary_hidden,
                boundary_kv=boundary_kv,
            )
            if offload_v2:
                # Rebinding drops the last forward reference to the sparse-attention output,
                # so once the commit copies it, only the host copy remains (not force-released:
                # an untracked reader would silently read freed memory).
                core_attn_out = self._project_core_attention_output(
                    core_attn_out, q_compressed, packed_seq_params
                )
        forced_released_tensors = [query, key, value]
        if boundary_kv is not None:
            forced_released_tensors.append(boundary_kv)
        core_attn_out = core_attn_manager.group_offload(
            core_attn_out, forced_released_tensors=forced_released_tensors
        )

        if not offload_v2:
            core_attn_out = self._project_core_attention_output(
                core_attn_out, q_compressed, packed_seq_params
            )

        # =================
        # Output. [sq, b, h]
        # =================
        _zz_dump_core = core_attn_out.detach().float().cpu() if _zz_dump else None
        attn_proj_manager = off_interface(self.offload_attn_proj, core_attn_out, "attn_proj")
        with attn_proj_manager as core_attn_out:
            output, bias = self.linear_proj(core_attn_out)
        output = attn_proj_manager.group_offload(output, forced_released_tensors=[core_attn_out])
        if _zz_dump:
            # DSV4_ZZ_DUMP_DIR (debug only): model-level virtual-CP oracle of the review.
            headtail_layout.debug_dump(
                self.layer_number,
                dict(hidden_in=_zz_dump_in, core_attn_out=_zz_dump_core, output=output),
                packed_seq_params,
                cp_group,
            )

        self.pg_collection.cp = _orig_cp_group
        return output, bias


class DSv4HybridSelfAttention(DSv4HybridAttention):
    """DSv4Hybrid Self-attention layer class

    Self-attention layer takes input with size [s, b, h]
    and returns output of the same size.
    """

    @classmethod
    def estimate_flops(
        cls,
        config: MLATransformerConfig,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
    ) -> float:
        """Estimate forward W/C/H attention, including projections, compression and indexing.

        Packed top-k saturation uses the token-weighted mean sequence length, as the
        batch aggregates do not retain individual document lengths. Includes FMA x2.
        """
        if config.compress_ratio not in (0, 4, 128):
            raise ValueError(f"Unsupported CSA compression ratio: {config.compress_ratio}")
        if total_real_tokens_in_batch == 0:
            return 0
        hidden = config.hidden_size
        heads = config.num_attention_heads
        # The stack config may still carry ordinary MLA's qk_head_dim default.
        head_dim = config.v_head_dim
        q_rank = config.q_lora_rank
        output_rank = config.output_projection_lora_rank
        output_groups = config.output_projection_groups
        sequence_length = seqlen_squared_sum_in_batch / total_real_tokens_in_batch
        token_term = (
            q_rank * (hidden + heads * head_dim + 1)
            + hidden * head_dim
            + head_dim
            + heads * head_dim * output_rank
            + output_groups * output_rank * hidden
            + heads * config.csa_window_size * head_dim * 2
        )
        core_term = 0
        if config.compress_ratio == 128:
            token_term += hidden * head_dim * 2
            core_term += heads * head_dim / 128
        elif config.compress_ratio == 4:
            # Ratio-4 compression overlaps two windows.
            token_term += hidden * (2 * head_dim) * 2
            if config.csa_dense_mode:
                core_term += heads * head_dim / 4
            else:
                indexer_heads = config.dsa_indexer_n_heads
                indexer_dim = config.dsa_indexer_head_dim
                topk = min(config.dsa_indexer_topk, sequence_length // 4)
                average_compressed_keys = topk * (1 - topk * 4 / (2 * sequence_length))
                token_term += heads * average_compressed_keys * head_dim * 2
                token_term += (
                    hidden * (2 * indexer_dim) * 2
                    + q_rank * indexer_heads * indexer_dim
                    + hidden * indexer_heads
                )
                core_term += indexer_heads * indexer_dim / 4
        return 2 * (
            token_term * total_real_tokens_in_batch + core_term * seqlen_squared_sum_in_batch
        )

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: DSv4HybridSelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type=AttnMaskType.padding,
        cp_comm_type: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
        pp_layer_offset: Optional[int] = None,
        compress_ratio: Optional[int] = None,
        name: str | None = None,
    ):
        if pg_collection is None:
            raise ValueError("DSv4 hybrid attention requires an explicit ProcessGroupCollection.")

        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            attention_type="self",
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            pp_layer_offset=pp_layer_offset,
            compress_ratio=compress_ratio,
            name=name,
        )

        q_down_proj_kwargs = {}
        if submodules.linear_q_down_proj in [TELinear]:
            q_down_proj_kwargs['parallel_mode'] = 'duplicated'
            q_down_proj_kwargs.update(
                dsv4_gtp_remat_kwargs(
                    self.config, pg_collection, "dsv4_q_down", submodules.linear_q_down_proj
                )
            )
        else:
            raise ValueError(f"Unsupported linear_q_down_proj: {submodules.linear_q_down_proj}")

        self.linear_q_down_proj = build_module(
            submodules.linear_q_down_proj,
            self.config.hidden_size,
            self.config.q_lora_rank,
            config=self.config,
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='q_down_proj',
            skip_weight_param_allocation=False,
            tp_group=None,
            name=(name + ".linear_q_down_proj") if name is not None else None,
            **q_down_proj_kwargs,
        )

        self.linear_q_up_proj = build_module(
            submodules.linear_q_up_proj,
            self.config.q_lora_rank,
            self.config.num_attention_heads * self.q_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='q_up_proj',
            tp_group=pg_collection.tp,
            pg_collection=pg_collection,
            name=(name + ".linear_q_up_proj") if name is not None else None,
        )
        # DSv4 hybrid packs each query head as [qk_head_dim | qk_pos_emb_head_dim]
        # (qk_head_dim is derived as v_head_dim - qk_pos_emb_head_dim); linear_kv_proj
        # is a single shared KV head, so it stays a whole matrix for Muon.
        self.linear_q_up_proj.weight.qkv_layout = QKVLayout.from_splits(
            self.config.num_attention_heads,
            (self.config.qk_head_dim, self.config.qk_pos_emb_head_dim),
        )

        self.linear_kv_proj = build_module(
            submodules.linear_kv_proj,
            self.config.hidden_size,
            self.config.v_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='kv_up_proj',
            tp_group=pg_collection.tp,
            pg_collection=pg_collection,
            name=(name + ".linear_kv_proj") if name is not None else None,
        )
        self.kv_layernorm = submodules.kv_layernorm(
            hidden_size=self.config.v_head_dim,
            config=self.config,
            eps=self.config.attention_latent_norm_epsilon,
        )

        self.q_layernorm = submodules.q_layernorm(
            hidden_size=self.config.q_lora_rank,
            config=self.config,
            eps=self.config.attention_latent_norm_epsilon,
        )

    def get_query_key_value_tensors(
        self,
        hidden_states,
        key_value_states=None,
        position_ids=None,
        packed_seq_params=None,
        inference_context=None,
        *,
        inference_params=None,
        boundary_hidden=None,
    ):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.

        Returns:
            Tuple of ``(query, key, value, q_compressed, kv_compressed)``. The THD CP
            path appends ``boundary_kv`` carrying the projected left-boundary rows.
        """
        # s = sequence length, b = batch size, h = hidden size, n = num attention heads
        # Attention heads [s, b, n*h]
        assert (
            hidden_states.ndim == 3
        ), f"hidden_states should be 3D, [s, b, n*h], got {hidden_states.ndim}D"

        assert (
            inference_context is None and inference_params is None
        ), "Inference is not supported for DSv4HybridSelfAttention."

        # =========================================
        # Prepare RoPE and seqlen related params
        # =========================================
        rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
            inference_context, None, hidden_states, self.config, packed_seq_params
        )

        # rotary_pos_emb:[s, b, 1, 64]
        # DSv4 reference (DS-Inf) RoPE is pure rotation (norm-preserving). Yarn's
        # concentration factor (mscale) is NOT part of the DSv4 model contract --
        # the model relies on Q/KV RMS-norm + unit-magnitude rotation. Force 1.0.
        mscale = 1.0
        rotary_pos_cos = None
        rotary_pos_sin = None
        packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        if self.config.apply_rope_fusion:
            # ``mscale=1.0`` strips yarn's concentration factor from the
            # cached cos/sin so the fused kernel matches the unfused
            # path's forced ``mscale=1.0`` (DSv4 "pure rotation").
            rotary_pos_cos, rotary_pos_sin = self.rotary_pos_emb.get_cached_cos_sin(
                rotary_seq_len, dtype=hidden_states.dtype, packed_seq=packed_seq, mscale=mscale
            )
            rotary_pos_emb = None
            assert inference_context is None, "Inference with MLA RoPE fusion is not supported"
            assert (
                fused_mla_rope_inplace is not None
            ), "Fused MLA RoPE apply is not imported successfully"
        elif self._dsv4_uses_yarn_rope:
            rotary_pos_emb, _ = self.rotary_pos_emb(rotary_seq_len, packed_seq=packed_seq)
        else:
            rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len, packed_seq=packed_seq)

        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            if packed_seq_params.cu_seqlens_q_padded is not None:
                cu_seqlens_q = packed_seq_params.cu_seqlens_q_padded
            else:
                cu_seqlens_q = packed_seq_params.cu_seqlens_q
            if packed_seq_params.cu_seqlens_kv_padded is not None:
                cu_seqlens_kv = packed_seq_params.cu_seqlens_kv_padded
            else:
                cu_seqlens_kv = packed_seq_params.cu_seqlens_kv
            rope_max_seqlen_q = packed_seq_params.max_seqlen_q
            rope_max_seqlen_kv = packed_seq_params.max_seqlen_kv
        else:
            cu_seqlens_q = cu_seqlens_kv = None
            rope_max_seqlen_q = rope_max_seqlen_kv = None

        # DSV4_ZZ head/tail CP: explicit per-row positions replace ``cp_rank * rows``.
        # Deterministic from cu_seqlens, so the mla_up_proj recompute sees equal values.
        # One launch per microbatch in eager (cached on packed_seq_params and reused by
        # every layer and by CSA); one launch per attention graph under CUDA graphs.
        zz_q_pos = zz_kv_pos = None
        if (
            packed_seq
            and headtail_layout.is_headtail(packed_seq_params)
            and self.pg_collection.cp.size() > 1
        ):
            zz_layout = headtail_layout.make_layout(
                self.pg_collection.cp, hidden_states.shape[0]
            )
            zz_q_pos, zz_kv_pos = headtail_layout.cached_positions(
                packed_seq_params,
                cu_seqlens_q,
                zz_layout,
                0 if boundary_hidden is None else boundary_hidden.shape[0] // 2,
            )

        # =========================================
        # QKV down projection and layernorm
        # =========================================
        # q_compressed: [s, b, q_lora_rank]
        q_compressed, _ = self.linear_q_down_proj(hidden_states)
        if (
            self.cpd1_hoist_hca_gather
            and boundary_hidden is not None
            and hasattr(self.core_attention, "cpd1_prelaunch_hca_kv_gather")
        ):
            # CP-D1: run the HCA compressor and launch its CP all-gather here, after Q-down
            # and before the rest of the Q/KV path (see cpd1_prelaunch_hca_kv_gather for
            # why this exact position keeps the hidden-gradient summation order).
            self.core_attention.cpd1_prelaunch_hca_kv_gather(
                hidden_states, boundary_hidden, packed_seq_params, self.pg_collection.cp
            )

        # Despite their legacy names, these are hidden-state inputs to linear_kv_proj;
        # DSv4's actual compressed KV is produced later by the CSA compressor.
        kv_compressed = hidden_states
        k_pos_emb = None
        boundary_kv_compressed = boundary_hidden

        if packed_seq_params is not None:
            # If sequence packing, TE expect [t, h, d] shaped qkv input.
            # In Megatron-Core, the qkv shape is [t, 1, h, d].
            # So we need to reshape qkv from [t, 1, h, d] to [t, h, d].
            q_compressed = q_compressed.squeeze(1)
            kv_compressed = kv_compressed.squeeze(1)
            if boundary_kv_compressed is not None:
                boundary_kv_compressed = boundary_kv_compressed.squeeze(1)

        # =========================================
        # Apply norm
        # =========================================

        if self.config.q_lora_rank is not None:
            # q_compressed: [num_tokens, q_lora_rank]
            q_compressed = apply_module(self.q_layernorm)(q_compressed)

        # =========================================
        # QKV up projection and RoPE apply
        # =========================================

        def qkv_up_proj_and_rope_apply(
            q_compressed,
            kv_compressed,
            k_pos_emb,
            rotary_pos_emb,
            cp_group,
            boundary_kv_compressed=None,
        ):
            """
            Apply the up projection and RoPE to the query and key.
            When sequence packing enabled, the input tensors adopt a packed shape of [t, ...];
            otherwise, they maintain the unpacked shape [s, b, ...]. In subsequent code comments,
            we uniformly use [num_tokens, ...] to denote [s, b, ...] or [t, ...] for two cases.

            With ``q_up_done`` (X13), ``q_compressed`` is already the Q-up output. Every path
            below normalizes it out of place before any in-place RoPE, so the saved checkpoint
            input is never modified.
            """
            if q_up_done:
                # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
                q = q_compressed
            else:
                # q_compressed: [num_tokens, q_lora_rank]
                # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
                q, _ = self.linear_q_up_proj(q_compressed)

            cp_size = cp_group.size()
            # The THD CP path normalizes and rotates q in one kernel (forward, recompute and
            # backward), unless DSV4_DISABLE_FUSED_Q_NORM_ROPE=1. The kernel rotates the trailing
            # qk_pos_emb_head_dim channels of each head, which the unfused path rotates from
            # qk_head_dim.
            fuse_q_norm_rope = (
                self.config.apply_rope_fusion
                and cp_size > 1
                and packed_seq
                and not fused_q_norm_rope_disabled()
                and self.config.qk_head_dim + self.config.qk_pos_emb_head_dim == self.q_head_dim
                and fused_q_norm_rope_supported(self.q_head_dim, self.config.qk_pos_emb_head_dim)
            )
            if fuse_q_norm_rope:
                # query: [num_tokens, n, q_head_dim]
                query = fused_q_norm_rope(
                    q,
                    self.num_attention_heads_per_partition,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    self.config.qk_pos_emb_head_dim,
                    self.config.layernorm_epsilon,
                    cu_seqlens_q,
                    # Rank r owns global rows [r * local_rows, (r + 1) * local_rows).
                    cp_group.rank() * q.shape[0],
                    # G4b-1 (DSV4_G4b1=1): the backward emits q_up's MXFP8 grad output.
                    grad_output_quantizer=mxfp8_grad_output_quantizer(
                        self.linear_q_up_proj,
                        self.num_attention_heads_per_partition,
                        self.config.qk_pos_emb_head_dim,
                    ),
                    positions=zz_q_pos,
                )
            else:
                # q: [num_tokens, n, q_head_dim]
                q = q.view(*q.size()[:-1], self.num_attention_heads_per_partition, self.q_head_dim)
                q = _q_rms_norm(q, self.config.layernorm_epsilon)

            boundary_rows = 0
            if boundary_kv_compressed is not None:
                boundary_rows = boundary_kv_compressed.shape[0]
                kv_projection_input = cp_utils.cat_rows(boundary_kv_compressed, kv_compressed)
            else:
                kv_projection_input = kv_compressed

            kv, _ = self.linear_kv_proj(kv_projection_input)
            kv = self.kv_layernorm(kv)
            boundary_kv = None

            # [num_tokens, qk_pos_emb_head_dim] -> [num_tokens, 1, qk_pos_emb_head_dim]
            if k_pos_emb is not None:
                k_pos_emb = torch.unsqueeze(k_pos_emb, -2)

            if self.config.apply_rope_fusion:
                if cp_size > 1 and packed_seq:
                    cp_rank = cp_group.rank()
                    # Rank r owns global rows [r * local_rows, (r + 1) * local_rows).
                    global_start = cp_rank * q.shape[0]
                    if not fuse_q_norm_rope:
                        query = cp_utils.apply_thd_cp_local_rope_fused(
                            q,
                            rotary_pos_cos,
                            rotary_pos_sin,
                            self.config.qk_head_dim,
                            self.config.qk_pos_emb_head_dim,
                            cu_seqlens_q,
                            global_start,
                            position_ids=zz_q_pos,
                        )
                    kv = kv.unsqueeze(-2)
                    kv = cp_utils.apply_thd_cp_local_rope_fused(
                        kv,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        global_start - boundary_rows,
                        position_ids=zz_kv_pos,
                    )
                    if boundary_kv_compressed is not None:
                        boundary_kv = kv[:boundary_rows]
                        kv = kv[boundary_rows:]
                else:
                    cp_rank = cp_group.rank()
                    query = fused_mla_rope_inplace(
                        q,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        cp_rank,
                        cp_size,
                        remove_interleaving=True,
                    )
                    kv = kv.unsqueeze(-2)
                    kv = fused_mla_rope_inplace(
                        kv,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        cp_rank,
                        cp_size,
                        remove_interleaving=True,
                    )
                key = kv
                value = kv
            else:
                if packed_seq and cp_size > 1:
                    global_start = cp_group.rank() * q.shape[0]
                    query = cp_utils.apply_thd_cp_local_rope_unfused(
                        q,
                        rotary_pos_emb,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        global_start,
                        self.config,
                        position_ids=zz_q_pos,
                    )
                    kv = cp_utils.apply_thd_cp_local_rope_unfused(
                        kv.unsqueeze(-2),
                        rotary_pos_emb,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_kv,
                        global_start - boundary_rows,
                        self.config,
                        position_ids=zz_kv_pos,
                    )
                    if boundary_kv_compressed is not None:
                        boundary_kv = kv[:boundary_rows]
                        kv = kv[boundary_rows:]
                    key = value = kv
                else:
                    q_len = q.size()[0]
                    # Shorten rotary_pos_emb to the sequence length when inference_params
                    # is not provided so direct forward accepts any sequence length.
                    rotary_pos_emb = rotary_pos_emb[0:q_len]

                    # q_no_pe: [num_tokens, n, qk_head_dim]
                    # q_pos_emb: [num_tokens, n, qk_pos_emb_head_dim]
                    q_no_pe, q_pos_emb = torch.split(
                        q, [self.config.qk_head_dim, self.config.qk_pos_emb_head_dim], dim=-1
                    )

                    # RoPE and query (shared for wkv and latent)
                    # q_pos_emb: [num_tokens, n, qk_pos_emb_head_dim]
                    q_pos_emb = apply_rotary_pos_emb(
                        q_pos_emb,
                        rotary_pos_emb,
                        config=self.config,
                        cu_seqlens=cu_seqlens_q,
                        mscale=mscale,
                        cp_group=cp_group,
                        mla_rotary_interleaved=True,
                        mla_output_remove_interleaving=True,
                        max_seqlen=rope_max_seqlen_q,
                    )
                    # query: [num_tokens, n, (qk_head_dim + v_head_dim)]
                    query = torch.cat([q_no_pe, q_pos_emb], dim=-1)

                    pos_dim = self.config.qk_pos_emb_head_dim
                    kv_no_pe, k_pos_emb = torch.split(kv, [kv.size(-1) - pos_dim, pos_dim], dim=-1)

                    # k_pos_emb:[num_tokens, 1, qk_pos_emb_head_dim]
                    k_pos_emb = apply_rotary_pos_emb(
                        k_pos_emb,
                        rotary_pos_emb,
                        config=self.config,
                        cu_seqlens=cu_seqlens_kv,
                        mscale=mscale,
                        cp_group=cp_group,
                        mla_rotary_interleaved=True,
                        mla_output_remove_interleaving=True,
                        max_seqlen=rope_max_seqlen_kv,
                    )

                    # Single head: key = value = [num_tokens, 1, v_head_dim]
                    kv = torch.cat([kv_no_pe, k_pos_emb], dim=-1).unsqueeze(-2)
                    key = value = kv

            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()
            if boundary_kv is not None:
                boundary_kv = boundary_kv.contiguous()

            if boundary_kv is None:
                return query, key, value
            return query, key, value, boundary_kv

        q_up_done = False
        if self.recompute_up_proj:
            quantization = self.config.fp8 or self.config.fp4
            # X13: the Q-up GEMM runs with autograd here, outside the checkpoint, and its
            # output becomes the checkpoint input in place of q_compressed. q_compressed itself
            # stays alive (core attention's qr and TE's saved MXFP8 input).
            ckpt_q_input = q_compressed
            if self.keep_q_up_output:
                ckpt_q_input, _ = self.linear_q_up_proj(q_compressed)
                q_up_done = True
            self.qkv_up_checkpoint = tensor_parallel.CheckpointWithoutOutput(fp8=quantization)
            if boundary_kv_compressed is None:
                query, key, value = self.qkv_up_checkpoint.checkpoint(
                    qkv_up_proj_and_rope_apply,
                    ckpt_q_input,
                    kv_compressed,
                    k_pos_emb,
                    rotary_pos_emb,
                    self.pg_collection.cp,
                )
                boundary_kv = None
            else:
                query, key, value, boundary_kv = self.qkv_up_checkpoint.checkpoint(
                    qkv_up_proj_and_rope_apply,
                    ckpt_q_input,
                    kv_compressed,
                    k_pos_emb,
                    rotary_pos_emb,
                    self.pg_collection.cp,
                    boundary_kv_compressed,
                )
        else:
            if boundary_kv_compressed is None:
                query, key, value = qkv_up_proj_and_rope_apply(
                    q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb, self.pg_collection.cp
                )
                boundary_kv = None
            else:
                query, key, value, boundary_kv = qkv_up_proj_and_rope_apply(
                    q_compressed,
                    kv_compressed,
                    k_pos_emb,
                    rotary_pos_emb,
                    self.pg_collection.cp,
                    boundary_kv_compressed,
                )

        result = (query, key, value, q_compressed, kv_compressed)
        if boundary_kv is not None:
            return result + (boundary_kv,)
        return result

    def backward_dw(self) -> NoReturn:
        """Execute weight gradient computation"""
        self._backward_kv_proj()
        self._backward_q_proj()
        # core_attention is always CompressedSparseAttention for the dsv4_hybrid
        # variant; its compressor/indexer linears defer their wgrads under
        # delay_wgrad_compute and must be flushed here as well.
        self.core_attention.backward_dw()
        self._backward_output_proj()

    def _backward_kv_proj(self):
        """Computes weight gradients of KV projection layers"""
        self.linear_kv_proj.backward_dw()

    def _backward_q_proj(self):
        """Computes weight gradients of Q projection layers"""
        self.linear_q_down_proj.backward_dw()
        self.linear_q_up_proj.backward_dw()

    def _backward_output_proj(self):
        """Computes weight gradients of output projection layer"""
        self.linear_proj.backward_dw()

    def set_for_recompute_input_layernorm(self):
        """Set the attention layer for recompute input_layernorm. Only needed for fp8/fp4."""
        set_save_original_input(self.linear_q_down_proj)
        set_save_original_input(self.linear_kv_proj)
