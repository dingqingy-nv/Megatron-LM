# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Quick-hook adapter running CGG (EPCompOverlap's Collective GroupedGEMM) as an MCore MoE megakernel backend.

A measurement hook, not the proper integration. MCore owns routing, parameters, DDP, the optimizer and the
checkpoint format. CGG's driver (``cgg_layer.CggMoE`` from the EPCompOverlap ``cgg-quick-hook`` branch on
PYTHONPATH) runs dispatch, the routed experts and combine, and reduce-adds the routed weight gradients into
FP32 ``main_grad`` (H1). The shared expert is MCore's native module, which MoELayer builds and runs
(``shared_experts_compute``, so its recompute, TP/GTP sharding and hooks are the native ones). MoELayer hands
the backend that call as ``shared_expert_fn`` so the backend chooses where it runs: after the routed forward,
or with DSV4_SEPLACE=1 inside the forward combine window.

FC1 rows are read gate|up interleaved in 32-row blocks (CGG's GLU layout). It is the same parameter with a
differently ordered gate/up split; under i.i.d. init the model is distributed identically, but checkpoints do
not transfer between this backend and MoK or the native path. The routed SwiGLU runs unclamped.
"""

from __future__ import annotations

import os
import warnings
from types import MethodType
from typing import TYPE_CHECKING, Callable, Optional

import torch
from torch import nn
from torch.distributed import ProcessGroup

from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.transformer.moe.megakernel.backend import MegakernelBackend
from megatron.core.transformer.moe.megakernel.mok.route_adapter import routing_map_to_mok_inputs
from megatron.core.transformer.moe.megakernel.parameter_bridge import (
    finish_weight_gradient as _finish_weight_gradient,
)
from megatron.core.transformer.moe.megakernel.parameter_bridge import (
    main_grad_buffer as _main_grad_buffer,
)

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig

# One CGG driver per process serves every MoE layer, each by its construction index.
_BACKENDS: list = []
_DRIVER = None
_SEPLACE_LOGGED = False


def _te_attr(param: nn.Parameter, name: str) -> torch.Tensor:
    """A TE MXFP8 storage attribute (rowwise_data, _rowwise_scale_inv, ...) of ``param``."""
    from megatron.core.transformer.moe.megakernel.mok.weights import _parameter_storage_attr

    value = _parameter_storage_attr(param, name)
    if value is None:
        raise RuntimeError(f"CGG needs TE MXFP8 storage {name!r} on every routed expert parameter")
    return value


def _load_cgg_from_hook_root() -> None:
    """CGG_HOOK_ROOT (an EPCompOverlap cgg-quick-hook checkout with its nccl-ep build under nccl-ep/build): put it on
    sys.path, point nccl-ep's JIT at its relocated headers, and load its libnccl_ep by path before nccl_ep_ctypes
    asks for the SONAME. No PYTHONPATH / LD_LIBRARY_PATH edits, which would replace the container's own."""
    root = os.environ.get("CGG_HOOK_ROOT")
    if not root:
        return
    import ctypes
    import sys

    if root not in sys.path:
        sys.path.insert(0, root)
    build = os.path.join(root, "nccl-ep", "build")
    os.environ.setdefault("NCCL_EP_HOME", build)      # JIT kernel sources: $NCCL_EP_HOME/include/nccl_ep
    os.environ.setdefault("NCCL_HOME", "/usr")        # NCCL device headers: /usr/include
    os.environ.setdefault("NCCL_EP_HT_PULL_PUSH", "1")
    ctypes.CDLL(os.path.join(build, "lib", "libnccl_ep.so.0"), mode=ctypes.RTLD_GLOBAL)


def _unswizzle(atoms: torch.Tensor, rows: int, blocks: int) -> torch.Tensor:
    """The GEMMs' SF atoms back to compact E8M0 [rows, blocks] (the swizzle's permutation is an involution)."""
    return atoms.view(rows // 128, blocks // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rows, blocks)


def _swizzle(compact: torch.Tensor, out: torch.Tensor) -> None:
    """Compact E8M0 [rows, K/32] -> the GEMMs' SF atoms (rows % 128 == 0, K % 128 == 0), into ``out``."""
    rows, blocks = compact.shape
    out.view(rows // 128, blocks // 4, 32, 4, 4).copy_(
        compact.reshape(rows // 128, 4, 32, blocks // 4, 4).permute(0, 3, 2, 1, 4)
    )


class CGGMegakernel(MegakernelBackend):
    """Execute CGG using trainable parameters owned by native MCore modules."""

    def __init__(
        self,
        config: TransformerConfig,
        ep_group: ProcessGroup,
        routed_experts: nn.Module,
        shared_experts: nn.Module | None,
        num_local_experts: int,
    ) -> None:
        super().__init__()
        if shared_experts is not None:
            raise ValueError(
                "CGG does not fuse the shared expert: MoELayer owns and runs it "
                "(megakernel_fuses_shared_expert is False for 'cgg')"
            )
        if not config.gradient_accumulation_fusion:
            raise ValueError("CGG writes routed dW into main_grad: gradient_accumulation_fusion=True")
        if not (config.fp8 is not None and config.fp8_recipe == "mxfp8" and config.fp8_param):
            raise ValueError("CGG runs MXFP8 routed experts only: fp8_recipe=mxfp8 with fp8_param")
        if config.moe_single_grouped_weight:
            raise ValueError("CGG hook reads split per-expert routed weights")
        if config.moe_mlp_glu_interleave_size is not None or config.moe_pad_expert_input_to_capacity:
            raise ValueError("CGG hook: no GLU interleave config and no padding to capacity")
        if config.moe_shared_expert_gate:
            raise ValueError("CGG hook does not support the shared-expert gate")
        if config.cuda_graph_impl == "full_iteration":
            raise ValueError("The CGG hook cannot be CUDA-graph captured (host-side nccl-ep calls per call)")
        from megatron.core import fp8_utils

        if fp8_utils.te_post_all_gather_processing is None:
            raise RuntimeError(
                "CGG reads TE's columnwise MXFP8 weights, which only TE's own expert forward refreshes "
                "without post_all_gather_processing (TE >= 2.10): as for MoK, refuse rather than use stale ones"
            )
        if config.activation_func_clamp_value is not None:
            warnings.warn(
                "CGG quick hook: the routed SwiGLU runs WITHOUT activation_func_clamp_value "
                f"({config.activation_func_clamp_value}); the shared expert keeps it",
                stacklevel=2,
            )
        # Options: moe_megakernel_backend_config keys, else CGG_* environment variables, else defaults.
        options = dict(config.moe_megakernel_backend_config or {})
        option = lambda key, env, default: options.get(key, os.environ.get(env, default))
        self.dispatch_sms = int(option("cgg_dispatch_sms", "CGG_DISPATCH_SMS", 56))
        self.combine_sms = int(option("cgg_combine_sms", "CGG_COMBINE_SMS", 48))
        self.capacity_factor = float(option("cgg_capacity_factor", "CGG_CAPACITY_FACTOR", 2.0))
        if str(option("cgg_shared_expert_bf16", "CGG_SHARED_EXPERT_BF16", "0")).lower() in ("1", "true"):
            raise ValueError(
                "cgg_shared_expert_bf16 is not supported on this tree: MoELayer builds the native "
                "shared expert with the model's own precision"
            )
        # DSV4_SEPLACE=1 (bundle-2 S2 test hook, off by default): launch the shared expert in the forward combine
        # window. The caller stream waits for FC2's completion only (not the combine), runs the shared expert beside
        # the combine (which holds the 48 combine SMs), then joins the combine before routed + shared. Inputs,
        # kernels and the add are unchanged, so results are bitwise; the backward is unchanged.
        self.se_place = str(option("cgg_se_place", "DSV4_SEPLACE", "0")).lower() in ("1", "true")
        self._defer_join = False
        # Fine-grained activation offload of CGG's saved rows (offload_modules 'cgg_moe'). The driver then keeps no
        # saved rows of its own: each forward allocates a set (saved_state='caller') that _CGGAutograd saves through
        # autograd, so the offload manager's saved-tensor hooks move it to the host after the forward and back
        # before the backward. CGG_SAVED_STATE=caller selects the same driver mode without offload (A/B control).
        self.offload_cgg = bool(
            config.fine_grained_activation_offloading and "cgg_moe" in (config.offload_modules or [])
        )
        self.saved_state = (
            "caller"
            if self.offload_cgg
            else str(option("cgg_saved_state", "CGG_SAVED_STATE", "layer")).lower()
        )
        if self.saved_state not in ("layer", "caller"):
            raise ValueError(f"cgg_saved_state must be 'layer' or 'caller', got {self.saved_state!r}")

        self.ep_group = ep_group
        self.num_local_experts = num_local_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_ffn_hidden_size
        self.topk = config.moe_router_topk
        self.num_experts = config.num_moe_experts
        fc1, fc2 = routed_experts.linear_fc1, routed_experts.linear_fc2
        self._fc1_names, self._fc2_names = [], []
        # Aliases of the MCore-owned Parameters, so DDP's forward pre-hook waits for their param-gather buckets.
        for expert in range(num_local_experts):
            for module, names, prefix in ((fc1, self._fc1_names, "fc1"), (fc2, self._fc2_names, "fc2")):
                name = f"routed_{prefix}_weight{expert}"
                self.register_parameter(name, module.get_parameter(f"weight{expert}"))
                names.append(name)
        # MegatronModule.set_is_first_microbatch resets this once per optimizer iteration.
        self.is_first_microbatch = True
        # PP1: each layer's forward is differentiated before that layer runs forward again (the driver keeps one
        # set of saved rows per layer).
        self._backward_pending = False
        self.layer_index = len(_BACKENDS)
        _BACKENDS.append(self)

    @property
    def routed_fc1_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(getattr(self, name) for name in self._fc1_names)

    @property
    def routed_fc2_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(getattr(self, name) for name in self._fc2_names)

    @property
    def autograd_routed_parameters(self) -> tuple[nn.Parameter, ...]:
        return self.routed_fc1_parameters + self.routed_fc2_parameters

    def driver(self, tokens: int):
        """The process's CGG driver, built at the first forward (collective over the EP group)."""
        global _DRIVER
        if _DRIVER is None:
            _load_cgg_from_hook_root()
            try:
                import cgg_layer
            except ImportError as exc:
                raise ImportError(
                    "moe_megakernel_backend='cgg' needs EPCompOverlap (branch cgg-quick-hook) on PYTHONPATH "
                    "and libnccl_ep on LD_LIBRARY_PATH"
                ) from exc
            _DRIVER = cgg_layer.CggMoE(
                ep_group=self.ep_group,
                num_layers=len(_BACKENDS),
                tokens=tokens,
                hidden=self.hidden_size,
                ffn=self.intermediate_size,
                top_k=self.topk,
                num_experts=self.num_experts,
                capacity=cgg_layer.capacity_rows(
                    tokens, self.topk, self.num_local_experts, self.capacity_factor
                ),
                dispatch_sms=self.dispatch_sms,
                combine_sms=self.combine_sms,
                **({"saved_state": "caller"} if self.saved_state == "caller" else {}),
            )
        if getattr(_DRIVER, "saved_state", "layer") != self.saved_state:
            raise RuntimeError(
                f"CGG driver keeps saved_state={getattr(_DRIVER, 'saved_state', 'layer')!r}, layer "
                f"{self.layer_index} needs {self.saved_state!r} (offload_modules 'cgg_moe' needs a CGG "
                "hook with CggMoE(saved_state='caller'))"
            )
        if _DRIVER.tokens != tokens:
            raise RuntimeError(f"CGG driver built for {_DRIVER.tokens} tokens per rank, got {tokens}")
        return _DRIVER

    @torch.no_grad()
    def refresh_weights(self, driver) -> None:
        """Once per optimizer iteration, exact (no requantization). FC1 forward and dGLU read copies of TE's bytes:
        FC1 rowwise (along H) and FC2 columnwise transposed (along H). FC2 forward and FC1 dgrad read TE's FC2
        rowwise and FC1 columnwise codes in place through the driver's per-expert address tables (set_codes, which
        rewrites them only when an address moves). Every orientation's scales are swizzled into the driver's SF
        atoms."""
        if not self.is_first_microbatch:
            return
        from megatron.core.transformer.moe.megakernel.mok.weights import (
            _require_compact_mxfp8_scales,
        )

        weights = driver.layers[self.layer_index].weights
        i2, h, i = 2 * self.intermediate_size, self.hidden_size, self.intermediate_size
        u8 = lambda t: t.view(torch.uint8)
        fc2_rowwise, fc1_columnwise = [], []
        for e, (p1, p2) in enumerate(zip(self.routed_fc1_parameters, self.routed_fc2_parameters)):
            # The atoms convert TE's compact scales; GEMM-swizzled ones would be misread silently.
            _require_compact_mxfp8_scales(p1, name=f"CGG routed fc1 expert {e}")
            _require_compact_mxfp8_scales(p2, name=f"CGG routed fc2 expert {e}")
            # FC1 [2I, H]: forward B = rowwise copy (along H); dgrad B = columnwise in place (blocked along 2I).
            u8(weights.fc1)[e * i2:(e + 1) * i2].copy_(u8(_te_attr(p1, "rowwise_data")).view(i2, h))
            _swizzle(_te_attr(p1, "_rowwise_scale_inv").view(i2, h // 32),
                     weights.fc1_atoms[e * i2 * h // 32:(e + 1) * i2 * h // 32])
            fc1_columnwise.append(_te_attr(p1, "columnwise_data"))
            _swizzle(_te_attr(p1, "_columnwise_scale_inv").view(i2 // 32, h).t(),
                     weights.fc1_t_atoms[e * h * i2 // 32:(e + 1) * h * i2 // 32])
            # FC2 [H, I]: forward B = rowwise in place (along I); dGLU's B = columnwise^T copy [I, H] (along H).
            fc2_rowwise.append(_te_attr(p2, "rowwise_data"))
            _swizzle(_te_attr(p2, "_rowwise_scale_inv").view(h, i // 32),
                     weights.fc2_atoms[e * h * i // 32:(e + 1) * h * i // 32])
            u8(weights.fc2_t)[e * i:(e + 1) * i].copy_(u8(_te_attr(p2, "columnwise_data")).view(h, i).t())
            _swizzle(_te_attr(p2, "_columnwise_scale_inv").view(h // 32, i).t(),
                     weights.fc2_t_atoms[e * i * h // 32:(e + 1) * i * h // 32])
        weights.set_codes(fc2_rowwise, fc1_columnwise)
        self.is_first_microbatch = False
        # Twice: at the first refresh and again after an optimizer step (stale columnwise data shows only then).
        if os.environ.get("CGG_HOOK_CHECK_WEIGHTS") == "1" and getattr(self, "_weights_checked", 0) < 2:
            self._check_weights(weights)
            self._weights_checked = getattr(self, "_weights_checked", 0) + 1

    @torch.no_grad()
    def _check_weights(self, weights) -> None:
        """Diagnostic (CGG_HOOK_CHECK_WEIGHTS=1): expert 0's four layouts as the GEMMs read them (copies, or TE's codes
        at the table's address, each with the driver's atoms) dequantized against TE's dequantized parameter; and
        every in-place table entry against TE's storage address. The reference is TE's rowwise dequantize, so the
        rowwise entries match exactly. Columnwise ones differ only by E4M3 subnormals under the other blocking (about
        5e-8 observed, toy 982797), so they get 1e-5: columnwise data one optimizer step stale is off by 1e-3 or more,
        and a swapped transpose or a scrambled scale by order 1."""
        from mxfp8_rubin import dequantize_mxfp8_rows

        i2, h, i = 2 * self.intermediate_size, self.hidden_size, self.intermediate_size
        p1, p2 = self.routed_fc1_parameters[0], self.routed_fc2_parameters[0]
        tables = (weights.fc2_codes_table.tolist(), weights.fc1_t_codes_table.tolist())
        expected = ([_te_attr(p, "rowwise_data").data_ptr() for p in self.routed_fc2_parameters],
                    [_te_attr(p, "columnwise_data").data_ptr() for p in self.routed_fc1_parameters])
        tables_match = list(tables) == list(expected)
        # The GEMMs read expert 0 at tables[k][0], which is TE's storage when the tables match.
        codes = lambda name, param, rows, cols: _te_attr(param, name).view(weights.fc1.dtype).view(rows, cols)
        w1, w2 = p1.dequantize().float(), p2.dequantize().float()
        rel = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-30))
        checks = {
            "fc1 rowwise": rel(dequantize_mxfp8_rows(weights.fc1[:i2], _unswizzle(weights.fc1_atoms[:i2 * h // 32],
                                                                                  i2, h // 32)), w1),
            "fc1 columnwise in place": rel(dequantize_mxfp8_rows(
                codes("columnwise_data", p1, i2, h).t().contiguous(),
                _unswizzle(weights.fc1_t_atoms[:h * i2 // 32], h, i2 // 32)).t(), w1),
            "fc2 rowwise in place": rel(dequantize_mxfp8_rows(
                codes("rowwise_data", p2, h, i), _unswizzle(weights.fc2_atoms[:h * i // 32], h, i // 32)), w2),
            "fc2 columnwise^T": rel(dequantize_mxfp8_rows(weights.fc2_t[:i], _unswizzle(
                weights.fc2_t_atoms[:i * h // 32], i, h // 32)).t(), w2),
        }
        ok = (checks["fc1 rowwise"] < 1e-2 and checks["fc2 rowwise in place"] < 1e-2
              and checks["fc1 columnwise in place"] < 1e-5 and checks["fc2 columnwise^T"] < 1e-5 and tables_match)
        print(f"CGG_HOOK_CHECK_WEIGHTS layer {self.layer_index} rank {torch.distributed.get_rank()}: "
              f"{'PASS' if ok else 'FAIL'} " + ", ".join(f"{k} {v:.2e}" for k, v in checks.items())
              + f", tables {'match' if tables_match else 'MISMATCH'}", flush=True)
        if not ok:
            raise RuntimeError(f"CGG weights do not match TE's parameters: {checks}, tables {tables} vs {expected}")

    def finish_routed_weight_gradients(self) -> tuple[torch.Tensor, ...]:
        return tuple(_finish_weight_gradient(param) for param in self.autograd_routed_parameters)

    # Checkpoint and device-move contract: as MoK's (native expert modules own every shard).
    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        del prefix, sharded_offsets, metadata
        return {}

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        del destination, prefix, keep_vars

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        del state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        self.is_first_microbatch = True

    def _apply(self, *args, **kwargs):
        """Keep externally attached parameter attributes across swap_tensors moves (see MoKMegakernel._apply)."""
        snapshots = {
            name: (param, dict(param.__dict__))
            for name, param in self._parameters.items()
            if param is not None
        }
        out = super()._apply(*args, **kwargs)
        for name, (old_param, attrs) in snapshots.items():
            new_param = self._parameters.get(name)
            if new_param is None:
                continue
            for key, value in attrs.items():
                if key in new_param.__dict__:
                    continue
                if isinstance(value, MethodType) and value.__self__ is old_param:
                    value = MethodType(value.__func__, new_param)
                setattr(new_param, key, value)
        return out

    # MoELayer passes its native shared-expert call as ``shared_expert_fn`` (see MoELayer.forward).
    schedules_shared_expert = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        routing_map: torch.Tensor,
        shared_expert_fn: Optional[Callable[[], torch.Tensor]] = None,
    ):
        """Routed experts through CGG; returns ``routed`` or, with ``shared_expert_fn``,
        ``(routed, shared)``.

        ``shared_expert_fn`` runs MoELayer's native shared expert on the layer input. It is
        called after the routed forward, as the fused hook did, or with DSV4_SEPLACE=1 while the
        routed combine is still in flight. MoELayer adds the two outputs.
        """
        original_shape = hidden_states.shape
        x = hidden_states.reshape(-1, original_shape[-1]).contiguous()
        probs = probs.reshape(x.shape[0], -1)
        routing_map = routing_map.reshape(x.shape[0], -1)
        router_weights, top_experts = routing_map_to_mok_inputs(probs, routing_map, self.topk)
        driver = self.driver(x.shape[0])
        self.refresh_weights(driver)
        if torch.is_grad_enabled():
            if self._backward_pending:
                raise RuntimeError(
                    f"CGG layer {self.layer_index}: a second forward before the previous one's backward "
                    "(the hook keeps one set of saved rows per layer: PP1, no interleaving)"
                )
            self._backward_pending = True
        se_place = self.se_place and shared_expert_fn is not None
        if se_place and not hasattr(driver, "join_forward"):
            raise RuntimeError(
                "DSV4_SEPLACE=1 needs a CGG driver with forward(defer_join=) and join_forward() "
                "(EPCompOverlap branch b2-se-place)"
            )
        self._defer_join = se_place
        # One offload group per layer-microbatch: the saved rows _CGGAutograd saves are its only tensors. The commit
        # after the routed call (before the shared expert) starts the D2H once FC2 is done on the caller stream; the
        # deferred combine does not read the saved rows.
        offload_manager = off_interface(self.offload_cgg, x, "cgg_moe")
        try:
            with offload_manager as x:
                routed = _CGGAutograd.apply(
                    self, x, router_weights, top_experts, *self.autograd_routed_parameters
                )
        finally:
            self._defer_join = False
        routed = offload_manager.group_offload(routed, forced_released_tensors=[])
        routed = routed.view(original_shape)
        if shared_expert_fn is None:
            return routed
        try:
            shared = shared_expert_fn()
        finally:
            if se_place:
                # The routed y is written by the combine on CGG's comm stream: join before it is read.
                driver.join_forward()
        if se_place:
            global _SEPLACE_LOGGED
            if not _SEPLACE_LOGGED:
                _SEPLACE_LOGGED = True
                rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                print(
                    f"[DSV4_SEPLACE] rank {rank}: shared expert launched in the CGG forward combine window "
                    f"(defer_join + join_forward, layer {self.layer_index}, "
                    "shared expert run by MoELayer.shared_experts_compute)",
                    flush=True,
                )
        if isinstance(shared, tuple):
            shared = shared[0]
        return routed, shared


class _CGGAutograd(torch.autograd.Function):
    """Autograd bridge from MCore parameters to the CGG driver."""

    @staticmethod
    def forward(ctx, module: CGGMegakernel, x, router_weights, top_experts, *parameters):
        y = torch.empty_like(x)
        # saved_state='caller': this call's saved rows, saved through autograd (offloadable); else the driver's own.
        saved = _DRIVER.new_saved_state() if module.saved_state == "caller" else None
        extra = {} if saved is None else {"saved": saved}
        if module._defer_join:
            # DSV4_SEPLACE: returns once FC2 is done on the caller stream; CGGMegakernel.forward joins the combine.
            _DRIVER.forward(
                module.layer_index, x, top_experts, router_weights, out=y, defer_join=True, **extra
            )
        else:
            _DRIVER.forward(module.layer_index, x, top_experts, router_weights, out=y, **extra)
        if saved is not None:
            ctx.save_for_backward(*saved)
        ctx.module = module
        return y

    @staticmethod
    def backward(ctx, grad_output):
        module = ctx.module
        ctx.module = None
        module._backward_pending = False
        _DRIVER.set_main_grads(
            module.layer_index,
            [_main_grad_buffer(p) for p in module.routed_fc1_parameters],
            [_main_grad_buffer(p) for p in module.routed_fc2_parameters],
        )
        grad_output = grad_output.contiguous()
        d_x = torch.empty_like(grad_output)
        d_router_weights = torch.empty(
            (grad_output.shape[0], module.topk), dtype=torch.float32, device=grad_output.device
        )
        extra = {"saved": tuple(ctx.saved_tensors)} if module.saved_state == "caller" else {}
        _DRIVER.backward(
            module.layer_index, grad_output, dx_out=d_x, dweights_out=d_router_weights, **extra
        )
        return (None, d_x, d_router_weights, None, *module.finish_routed_weight_gradients())
