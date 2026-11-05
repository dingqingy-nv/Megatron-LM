# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from megatron.core.fusions.fused_stream_broadcast import stream_expand
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import nvtx_decorator

if TYPE_CHECKING:
    from megatron.core.tensor_parallel.random import MHCCheckpointManager
    from megatron.core.transformer.mhc_recompute import MHCRecomputeArenaSlot

logger = logging.getLogger(__name__)

_MHC_SINKHORN_EPS = 1e-6
_MHC_COMPUTE_H_EPS = 1e-6


# dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
@torch.compile
def _sinkhorn_iterations(input_logits: Tensor, num_iterations: int, eps: float) -> Tensor:
    M = input_logits.softmax(dim=-1) + eps
    M = M / (M.sum(dim=-2, keepdim=True) + eps)
    for _ in range(num_iterations - 1):
        M = M / (M.sum(dim=-1, keepdim=True) + eps)
        M = M / (M.sum(dim=-2, keepdim=True) + eps)
    return M


class SinkhornKnopp(torch.autograd.Function):
    """Sinkhorn-Knopp projection to doubly stochastic matrix.

    This is an autograd.Function because the iterative forward is re-executed
    during backward (under torch.enable_grad) so that PyTorch's autograd can
    differentiate through it without storing all intermediate iteration states.
    """

    @staticmethod
    def forward(ctx, input_logits: Tensor, num_iterations: int, eps: float = 1e-6) -> Tensor:
        """Run Sinkhorn iterations and save inputs for backward recomputation."""
        M = _sinkhorn_iterations(input_logits, num_iterations, eps)
        ctx.save_for_backward(input_logits)
        ctx.num_iterations = num_iterations
        ctx.eps = eps
        return M

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        """Recompute forward under enable_grad and back-propagate."""
        (input_logits,) = ctx.saved_tensors
        with torch.enable_grad():
            logits = input_logits.detach().requires_grad_(True)
            M = _sinkhorn_iterations(logits, ctx.num_iterations, ctx.eps)
            M.backward(grad_output)
        return logits.grad, None, None


def native_sinkhorn(input_logits: Tensor, num_iterations: int, eps: float = 1e-6) -> Tensor:
    """Native Sinkhorn-Knopp (autograd.Function wrapper)."""
    return SinkhornKnopp.apply(input_logits, num_iterations, eps)


# dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
@torch.compile
def native_h_aggregate(x: Tensor, h_pre: Tensor) -> Tensor:
    """Native n-stream weighted aggregation: out = sum_j(h_pre_j * x_j)."""
    return (x * h_pre.unsqueeze(-1)).sum(dim=2)


class NativeHAggregateInto(torch.autograd.Function):
    """Native H-aggregate whose result is produced in caller-owned storage.

    The explicit output is needed when the consumer is a CUDA Graph: its input
    address is part of the captured launch parameters and therefore cannot be
    repaired by rebinding a logical tensor after recomputation.
    """

    @staticmethod
    def forward(ctx, x: Tensor, h_pre: Tensor, out: Tensor) -> Tensor:
        """Aggregate into caller-owned ``out`` after validating its contract."""
        if out.shape != x.shape[:2] + x.shape[3:]:
            raise ValueError(
                f"H-aggregate output shape {tuple(out.shape)} does not match "
                f"{tuple(x.shape[:2] + x.shape[3:])}"
            )
        if out.dtype != x.dtype or out.device != x.device:
            raise ValueError("H-aggregate output dtype/device must match x")
        # Mirror FusedHAggregateInto.forward's contract exactly: the consumer graph
        # dereferences the address seen at capture time, so a strided slot would
        # hand it a layout it was not captured against. Unreachable while the arena
        # only vends contiguous views -- the point is that both entry points fail
        # on the same inputs if that ever changes.
        if not out.is_contiguous():
            raise ValueError("H-aggregate caller-owned output must be contiguous")
        if out.requires_grad:
            raise ValueError("H-aggregate caller-owned output must be a detached tensor")

        ctx.mark_dirty(out)
        torch.sum(x * h_pre.unsqueeze(-1), dim=2, out=out)
        ctx.save_for_backward(x, h_pre)
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        """Back-propagate the aggregation, accumulating grad_h in fp32."""
        x, h_pre = ctx.saved_tensors
        grad_output_expanded = grad_output.unsqueeze(2)
        grad_x = grad_output_expanded * h_pre.unsqueeze(-1)
        # grad_h reduces over the hidden dimension, thousands of elements wide,
        # while the forward only reduces over the handful of residual streams.
        # Upcast both operands: torch.sum already accumulates bf16 in fp32, so
        # asking for dtype=float32 would change nothing; the cost is rounding each
        # product to bf16 before that reduction. h_pre carries the residual mixing
        # coefficients, so error here shifts how streams combine in every layer.
        # Matches _torch_h_aggregate_bwd, including its note on why the
        # temporary-free matmul form is not used.
        grad_h = torch.sum(grad_output_expanded.float() * x.float(), dim=-1)
        return grad_x.to(dtype=x.dtype), grad_h.to(dtype=h_pre.dtype), None


def native_h_aggregate_into(x: Tensor, h_pre: Tensor, out: Tensor) -> Tensor:
    """Native weighted aggregation that writes directly to ``out``."""
    return NativeHAggregateInto.apply(x, h_pre, out)


# dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
@torch.compile
def native_h_post_bda(
    h_res: Tensor, original_residual: Tensor, h_post: Tensor, x: Tensor, bias: Optional[Tensor]
) -> Tensor:
    """Native H_res.T @ residual + H_post * (x [+ bias])."""
    s, b, n, C = original_residual.shape
    h_res_batched = h_res.view(s * b, n, n)
    residual_batched = original_residual.view(s * b, n, C)
    mixed = torch.bmm(h_res_batched.transpose(1, 2), residual_batched).view(s, b, n, C)
    x_expanded = h_post.unsqueeze(-1) * x.unsqueeze(2)
    if bias is not None:
        bias_expanded = h_post.unsqueeze(-1) * bias.view(1, 1, 1, C)
        return x_expanded + bias_expanded + mixed
    return x_expanded + mixed


# dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
@torch.compile
def native_proj_rms(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tuple[Tensor, Tensor]:
    """Native fused projection + RMS normalization."""
    proj = torch.matmul(x, weight.t())
    norm = x.norm(dim=-1, keepdim=True)
    K = x.shape[-1]
    v = norm / math.sqrt(K) + eps
    r = 1.0 / v
    return proj, r


# dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
@torch.compile
def native_fused_add_3(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """Native 3-way elementwise add (torch.compile fuses into single kernel)."""
    return a + b + c


class MHCGradAccumulator:
    """Gradient of the mHC n-stream input, accumulated by the consumers' backward kernels.

    The n-stream input feeds three consumers (compute_mappings, aggregate and the
    h_res/h_post BDA), so its gradient is the sum of three [s, b, n*C] tensors.
    Summing them in BroadcastTensorFused's backward costs a pass that reads all
    three and writes the result. A fused backward that supports it instead writes
    its own gradient plus ``grad`` (the sum so far) into ``grad``, in place after
    the first contribution, and returns None for that input. Consumers whose
    backend cannot accumulate return their gradient as usual, and
    BroadcastTensorFused's backward adds ``grad`` to whatever arrives that way.
    """

    __slots__ = ("grad",)

    def __init__(self):
        self.grad: Optional[Tensor] = None

    def take(self) -> Optional[Tensor]:
        """Return the accumulated gradient (None if nothing was folded) and reset."""
        grad, self.grad = self.grad, None
        return grad


_UNFOLDED_INPUT_GRAD_WARNED = False


def _warn_unfolded_input_grad(num_unfolded: int) -> None:
    """Warn once that consumers returned their gradient although others were accumulated.

    The gradient is still correct, but the folding kernels have paid for reading the
    accumulator and BroadcastTensorFused adds the rest in one more pass, which can cost more
    than the 3-way sum.
    """
    global _UNFOLDED_INPUT_GRAD_WARNED
    if _UNFOLDED_INPUT_GRAD_WARNED:
        return
    _UNFOLDED_INPUT_GRAD_WARNED = True
    logger.warning(
        f"[mHC] {num_unfolded} of the n-stream input's gradient contributions arrived unfolded "
        "while the others were accumulated (MHCGradAccumulator); BroadcastTensorFused adds them "
        "in an extra pass. Expected when the proj_rms backward cannot fold (it needs bf16 "
        "activations and n*C >= 8192); otherwise the residual reached fused_h_res_h_post_bda "
        "without its accumulator. MHC_DISABLE_INPUT_GRAD_ACCUMULATION=1 restores the 3-way sum. "
        "Logged once."
    )


class BroadcastTensorFused(torch.autograd.Function):
    """Split one tensor into 3 autograd-graph children sharing the same storage.

    During backward the three incoming gradients are summed with a caller-
    supplied fused-add function (cuTile or torch.compile fallback) instead of
    PyTorch's default sequential accumulation. With a ``grad_accumulator``,
    consumers may fold their gradient into it instead (see MHCGradAccumulator);
    their incoming gradient is then None.
    """

    @staticmethod
    def forward(ctx, x, fused_add_3_fn, grad_accumulator=None):
        """Return three view aliases and save the fused gradient combiner."""
        ctx.fused_add_3_fn = fused_add_3_fn
        ctx.grad_accumulator = grad_accumulator
        ctx.x_shape = x.shape
        if grad_accumulator is not None:
            # A consumer that folded its gradient returns None for its alias.
            ctx.set_materialize_grads(False)
        return x.view_as(x), x.view_as(x), x.view_as(x)

    @staticmethod
    def backward(ctx, grad1, grad2, grad3):
        """Combine gradients from the three broadcast aliases."""
        grads = [g for g in (grad1, grad2, grad3) if g is not None]
        if ctx.grad_accumulator is not None:
            folded = ctx.grad_accumulator.take()
            if folded is not None:
                if grads:
                    _warn_unfolded_input_grad(len(grads))
                grads.append(folded.view(ctx.x_shape))
        if len(grads) == 0:
            return None, None, None
        if len(grads) == 1:
            return grads[0], None, None
        if len(grads) == 2:
            return grads[0] + grads[1], None, None
        return ctx.fused_add_3_fn(*grads), None, None


def _grad_accumulator_kwargs(grad_accumulator: Optional[MHCGradAccumulator]) -> dict:
    """Keyword for the fused ops; the native ops take no accumulator and never get one."""
    return {} if grad_accumulator is None else {"grad_accumulator": grad_accumulator}


def _attach_grad_accumulator(residual: Tensor, grad_accumulator: Optional[MHCGradAccumulator]):
    """Carry the accumulator on the residual alias to fused_h_res_h_post_bda.

    The residual reaches that call through the caller (the 4-tuple of forward), so it
    travels as an attribute. A residual that comes back through another path (for example
    a CUDA graph output) has no attribute, and its gradient takes the regular route.
    """
    if grad_accumulator is not None:
        residual._mhc_grad_accumulator = grad_accumulator


def _get_grad_accumulator(residual: Tensor) -> Optional[MHCGradAccumulator]:
    return getattr(residual, "_mhc_grad_accumulator", None)


@torch.compile
def learned_output_contract(
    hidden_states: Tensor, head_fn: Tensor, base: Tensor, scale: Tensor, n: int, eps: float
) -> Tensor:
    """Learned output contraction: n-stream → 1-stream via sigmoid-gated weighted sum."""
    dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    head_fn = head_fn.to(torch.float32)
    base = base.to(torch.float32)
    scale = scale.to(torch.float32)
    rsqrt = torch.rsqrt(hidden_states.square().mean(-1, keepdim=True) + eps)
    mixes = F.linear(hidden_states, head_fn) * rsqrt
    pre = torch.sigmoid(mixes * scale + base) + eps
    y = torch.sum(pre.unsqueeze(-1) * hidden_states.view(*hidden_states.shape[:-1], n, -1), dim=-2)
    return y.to(dtype)


# ============================================================================
# HyperConnectionModule
# ============================================================================


# TODO: keep hyper connection in fp32 computation
class HyperConnectionModule(MegatronModule):
    """
    Unified mHC (Manifold-Constrained Hyper-Connections) module.

    Implements the complete mHC propagation:
        x_{l+1} = H_res^T @ x_l + H_post^T @ F(H_pre @ x_l)

    This module handles:
    1. Computing learnable mappings: H_pre, H_post, H_res (with Sinkhorn-Knopp projection)
    2. Aggregation: n-stream → 1-stream (H_pre @ x)
    3. Expansion: 1-stream → n-stream (H_post^T @ output)
    4. Residual merge: H_res^T @ x + expanded_output
    5. Block-level expand/contract for TransformerBlock boundaries

    Args:
        config: TransformerConfig with hyper-connection fields
        layer_number: Current layer index for initialization
    """

    def __init__(self, config: TransformerConfig, layer_number: int):
        super().__init__(config)
        self.config = config
        self.layer_number = layer_number
        self.n = config.num_residual_streams
        self.hidden_size = config.hidden_size
        self.sinkhorn_iterations = config.mhc_sinkhorn_iterations
        self.sinkhorn_eps = _MHC_SINKHORN_EPS
        self.compute_h_eps = _MHC_COMPUTE_H_EPS

        # Projection weights for dynamic mappings
        # Input: [s, b, n*C] -> Output: n^2 + 2n values per token
        # - H_pre: n values
        # - H_post: n values
        # - H_res: n^2 values (before Sinkhorn projection)
        self.mapping_proj = nn.Linear(
            self.n * self.hidden_size, self.n * self.n + 2 * self.n, bias=False
        )

        init_alpha = config.mhc_init_gating_factor
        # Learnable scaling factors (Eq. 5 in paper)
        self.alpha_pre = nn.Parameter(torch.full((1,), init_alpha))
        self.alpha_post = nn.Parameter(torch.full((1,), init_alpha))
        self.alpha_res = nn.Parameter(torch.full((1,), init_alpha))

        # Static bias terms
        self.bias = nn.Parameter(torch.zeros(self.n * self.n + 2 * self.n))
        mark_keep_in_fp32(self.mapping_proj.weight)
        mark_keep_in_fp32(self.alpha_pre)
        mark_keep_in_fp32(self.alpha_post)
        mark_keep_in_fp32(self.alpha_res)
        mark_keep_in_fp32(self.bias)
        self.norm_eps = 1e-6

        # Choose implementation: unified fused kernels vs reference modules.
        # The fused public API selects the backend per operation internally.
        # fused_add_3 always uses torch.compile (native_fused_add_3) regardless
        # of the kernel backend. cuTile's register overhead (56 regs/thread for
        # a trivial a+b+c) is not worth it for a pure memory-bound elementwise op.
        self._fused_add_3_op = native_fused_add_3

        # The fused path computes the projection and compute_h in one op, so
        # _projection_and_get_norm — and therefore _proj_rms_op — is only ever
        # reached on the unfused path.
        self._proj_rms_op = native_proj_rms

        # With the fused backends, the consumers' backward kernels accumulate the
        # input gradient into an MHCGradAccumulator instead of BroadcastTensorFused
        # summing three [s, b, n*C] gradients.
        self._accumulate_input_grad = False

        if config.use_fused_mhc:
            from megatron.core.fusions.fused_mhc_kernels import (
                fused_h_aggregate,
                fused_h_aggregate_into,
                fused_h_post_bda,
                fused_mhc_input_grad_accumulation_enabled,
                fused_proj_rms_compute_h,
                fused_sinkhorn,
                log_fused_mhc_backend_once,
            )

            log_fused_mhc_backend_once()
            self._sinkhorn_op = fused_sinkhorn
            self._h_aggregate_op = fused_h_aggregate
            self._h_aggregate_into_op = fused_h_aggregate_into
            self._h_post_bda_op = fused_h_post_bda
            self._proj_rms_compute_h_op = fused_proj_rms_compute_h
            self._accumulate_input_grad = fused_mhc_input_grad_accumulation_enabled()
        else:
            self._sinkhorn_op = native_sinkhorn
            self._h_aggregate_op = native_h_aggregate
            self._h_aggregate_into_op = native_h_aggregate_into
            self._h_post_bda_op = native_h_post_bda
            self._proj_rms_compute_h_op = None

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights for stable training."""
        nn.init.xavier_uniform_(self.mapping_proj.weight)

        # Set sequence_parallel attribute on parameters for gradient synchronization
        # across TP ranks when sequence_parallel is enabled.
        # This is required because HyperConnectionModule uses non-TP-aware layers
        # (nn.Linear, nn.RMSNorm) whose gradients need to be all-reduced.
        if self.config.sequence_parallel:
            setattr(self.mapping_proj.weight, 'sequence_parallel', True)
            setattr(self.alpha_pre, 'sequence_parallel', True)
            setattr(self.alpha_post, 'sequence_parallel', True)
            setattr(self.alpha_res, 'sequence_parallel', True)
            setattr(self.bias, 'sequence_parallel', True)

    def _projection_and_get_norm(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Projection + RMS normalization.

        Args:
            x: [s, b, n*C] - n-stream hidden states
        """
        s, b, nC = x.shape
        # The mHC mapping computation runs in FP32: the parameters are kept in
        # FP32 and the activations are upcast here, then compute_mappings casts
        # the bounded mixing weights back to the activation dtype.
        x_2d = x.reshape(s * b, nC).to(torch.float32)
        weight = self.mapping_proj.weight.to(torch.float32)
        proj, r = self._proj_rms_op(x_2d, weight, self.norm_eps)
        return proj.view(s, b, proj.shape[-1]), r.view(s, b, 1)

    # dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
    @torch.compile
    def _compute_h(self, proj: Tensor, r: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute h from projected hidden states and scaling factors.

        Args:
            proj: [s, b, n^2 + 2n] - projected hidden states
            r: [s, b, 1] - scaling factors

        Returns:
            h_pre: [s, b, n] - aggregation weights
            h_post: [s, b, n] - expansion weights
            h_res: [s, b, n^2] - residual mixing logits
        """
        alpha_ = torch.cat(
            [
                self.alpha_pre.expand(self.n),
                self.alpha_post.expand(self.n),
                self.alpha_res.expand(self.n * self.n),
            ],
            dim=-1,
        )

        h = r * proj * alpha_ + self.bias
        # H_pre = σ(α_pre * (θ_pre @ x̃) + b_pre)
        h_pre = h[..., : self.n].sigmoid() + self.compute_h_eps  # [s, b, n]

        # H_post = 2σ(α_post * (θ_post @ x̃) + b_post)
        h_post = h[..., self.n : 2 * self.n].sigmoid() * 2
        h_res = h[..., 2 * self.n :]
        return h_pre, h_post, h_res

    @nvtx_decorator(message="HyperConnection::compute_mappings")
    def compute_mappings(
        self, x: Tensor, grad_accumulator: Optional[MHCGradAccumulator] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute mHC mappings from input hidden states.

        Reference: Eq. (5) and (8) in mHC paper

        Args:
            x: [s, b, n*C] - n-stream hidden states
            grad_accumulator: Optional accumulator for x's gradient (fused path only)

        Returns:
            h_pre: [s, b, n] - aggregation weights (sigmoid activated)
            h_post: [s, b, n] - expansion weights (2*sigmoid activated)
            h_res: [s, b, n, n] - residual mixing matrix (doubly stochastic)
        """
        s, b, _ = x.shape

        if self._proj_rms_compute_h_op is not None:
            # Fused path: proj_rms + compute_h in one kernel launch sequence
            x_2d = x.reshape(s * b, self.n * self.hidden_size)
            with torch.cuda.nvtx.range("HyperConnection::fused_proj_rms_compute_h"):
                h_pre, h_post, h_res, _ = self._proj_rms_compute_h_op(
                    x_2d,
                    self.mapping_proj.weight,
                    self.alpha_pre,
                    self.alpha_post,
                    self.alpha_res,
                    self.bias,
                    self.n,
                    self.norm_eps,
                    self.compute_h_eps,
                    **_grad_accumulator_kwargs(grad_accumulator),
                )
            h_pre = h_pre.view(s, b, self.n)
            h_post = h_post.view(s, b, self.n)
            h_res = h_res.view(s, b, self.n, self.n)
        else:
            # Native path: separate proj_rms + _compute_h
            with torch.cuda.nvtx.range("HyperConnection::projection_and_get_norm"):
                proj, r = self._projection_and_get_norm(x)
            with torch.cuda.nvtx.range("HyperConnection::compute_h"):
                h_pre, h_post, h_res = self._compute_h(proj, r)
            h_res = h_res.view(s, b, self.n, self.n)

        h_res = self._sinkhorn_op(
            h_res, self.sinkhorn_iterations, self.sinkhorn_eps
        )  # [s, b, n, n]

        # The mixing weights are bounded (sigmoid outputs / doubly stochastic
        # matrix), so after the FP32 computation they are safe to apply to the
        # streams in the activation dtype.
        dtype = x.dtype
        return h_pre.to(dtype), h_post.to(dtype), h_res.to(dtype)

    # dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
    @torch.compile
    def _apply_h_post(self, x: Tensor, h_post: Tensor) -> Tensor:
        """
        Core implementation of H_post application to a single tensor.

        Computes: H_post^T @ x

        Args:
            x: Input tensor, can be either:
               - [s, b, C] - standard hidden states
               - [C] - bias tensor (will be broadcast)
            h_post: [s, b, n] - expansion weights

        Returns:
            output: [s, b, n*C] - expanded tensor
        """
        n = self.n
        s, b, _ = h_post.shape

        if x.dim() == 1:
            # x is bias with shape [C], need to broadcast to [s, b, 1, C]
            C = x.shape[0]
            x_expanded = x.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(s, b, 1, C)
        else:
            # x is [s, b, C]
            C = x.shape[-1]
            x_expanded = x.unsqueeze(2)  # [s, b, 1, C]

        # h_post^T @ x : [s, b, n, 1] * [s, b, 1, C] -> [s, b, n, C]
        # Using broadcast multiply instead of einsum
        result = h_post.unsqueeze(-1) * x_expanded
        return result.view(s, b, n * C)

    @nvtx_decorator(message="HyperConnection::apply_h_post")
    def apply_h_post(
        self,
        x_with_bias: Tuple[Tensor, Optional[Tensor]],
        h_post: Tensor,
        manager: Optional['MHCCheckpointManager'] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Apply H_post to x and optionally bias, with optional checkpointing.

        This is the unified entry point that handles both normal execution
        and checkpoint-based execution for memory efficiency.

        Args:
            x_with_bias: Tuple of (x, bias) where:
                - x: [s, b, C] - hidden states
                - bias: [C] or None - optional bias tensor
            h_post: [s, b, n] - expansion weights
            manager: Optional MHCCheckpointManager for checkpoint management.
                When provided, wraps _apply_h_post with CheckpointWithoutOutput.

        Returns:
            Tuple of (x_out, bias_out) where:
                - x_out: [s, b, n*C] - expanded hidden states
                - bias_out: [s, b, n*C] or None - expanded bias if input bias was not None
        """
        x, bias = x_with_bias

        if manager is not None:
            from megatron.core.tensor_parallel.random import CheckpointWithoutOutput

            # Checkpoint _apply_h_post to discard the output
            x_out = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(
                self._apply_h_post, x, h_post
            )

            # Checkpoint _apply_h_post for bias if not None
            if bias is not None:
                bias_out = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(
                    self._apply_h_post, bias, h_post
                )
            else:
                bias_out = None
        else:
            # Normal execution without checkpoint
            x_out = self._apply_h_post(x, h_post)
            bias_out = self._apply_h_post(bias, h_post) if bias is not None else None

        return x_out, bias_out

    def aggregate(
        self,
        x: Tensor,
        h_pre: Tensor,
        out: Optional[Tensor] = None,
        grad_accumulator: Optional[MHCGradAccumulator] = None,
    ) -> Tensor:
        """
        Aggregate n-stream to 1-stream.

        Args:
            x: [s, b, n*C] - n-stream hidden states
            h_pre: [s, b, n] - aggregation weights
            grad_accumulator: Optional accumulator for x's gradient (fused path only)

        Returns:
            aggregated: [s, b, C] - single stream hidden states
        """
        s, b, _ = x.shape
        C = self.hidden_size
        x_streams = x.view(s, b, self.n, C)
        kwargs = _grad_accumulator_kwargs(grad_accumulator)
        if out is None:
            return self._h_aggregate_op(x_streams, h_pre, **kwargs)
        return self._h_aggregate_into_op(x_streams, h_pre, out, **kwargs)

    # dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
    @torch.compile
    def apply_h_res(self, h_res: Tensor, residual: Tensor) -> Tensor:
        """
        Apply H_res to residual using H_res weights.

        Computes: H_res.T @ residual

        Args:
            h_res: [s, b, n, n] - residual mixing matrix
            residual: [s, b, n*C] - n-stream hidden states
        """
        s, b, _ = residual.shape
        n = self.n
        C = self.hidden_size

        # Reshape for bmm: [s, b, n, n] -> [s*b, n, n]
        h_res_batched = h_res.view(s * b, n, n)
        # [s, b, n*C] -> [s, b, n, C] -> [s*b, n, C]
        residual_batched = residual.view(s, b, n, C).view(s * b, n, C)

        # Batch matrix multiply: [s*b, n, n].T @ [s*b, n, C] -> [s*b, n, C]
        mixed = torch.bmm(h_res_batched.transpose(1, 2), residual_batched)

        return mixed.view(s, b, n * C)

    def _new_input_grad_accumulator(self, hidden_states: Tensor) -> Optional[MHCGradAccumulator]:
        """Accumulator for this forward's input gradient, or None to sum it in BroadcastTensorFused.

        Not used under CUDA graph capture: a captured backward would replay
        against the accumulator state seen at capture time. Not used in the capture
        warmup either, so that the warmup compiles and tunes the kernels the capture runs.
        """
        from megatron.core.transformer.cuda_graphs import is_graph_capturing

        if not (
            self._accumulate_input_grad
            and hidden_states.requires_grad
            and torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing()
            and not is_graph_capturing()
        ):
            return None
        return MHCGradAccumulator()

    def forward(
        self,
        hidden_states: Tensor,
        mhc_recompute_manager: Optional['MHCCheckpointManager'] = None,
        output_slot: Optional['MHCRecomputeArenaSlot'] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Full mHC forward pass.

        Uses BroadcastTensorFused to split hidden_states into 3 autograd-graph
        children so that gradient accumulation from the 3 consumers
        (compute_mappings, aggregate, fused_h_res_h_post_bda) is handled by a
        single fused add instead of PyTorch's default sequential accumulation.

        Args:
            hidden_states: [s, b, n*C] - n-stream hidden states
            mhc_recompute_manager: Optional MHCCheckpointManager for checkpoint management.
                When provided, uses _forward_with_checkpoint for memory-efficient execution.
            output_slot: Optional arena slot used as the aggregate kernel's
                caller-owned output for both forward and recompute.

        Returns:
            A 4-tuple. This is an intentional breaking change from the older
            3-tuple API because fused_h_res_h_post_bda consumes the residual
            branch created by BroadcastTensorFused.
            aggregated: [s, b, C] - aggregated input for layer computation
            h_res: [s, b, n, n] - residual mixing matrix (for fused kernel)
            h_post: [s, b, n] - expansion weights
            residual: [s, b, n*C] - residual view for fused_h_res_h_post_bda
        """
        if mhc_recompute_manager is not None:
            return self._forward_with_checkpoint(
                hidden_states, mhc_recompute_manager, output_slot=output_slot
            )
        else:
            if output_slot is not None:
                raise ValueError("fixed mHC outputs require an mHC recompute manager")
            return self._forward_normal(hidden_states)

    def _forward_normal(self, hidden_states: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Normal forward pass without checkpointing.

        Args:
            hidden_states: [s, b, n*C] - n-stream hidden states

        Returns:
            aggregated: [s, b, C] - aggregated input for layer computation
            h_res: [s, b, n, n] - residual mixing matrix (for fused kernel)
            h_post: [s, b, n] - expansion weights
            residual: [s, b, n*C] - residual view for fused_h_res_h_post_bda
        """
        # Split into 3 views to avoid extra grad accumulations in backward
        grad_accumulator = self._new_input_grad_accumulator(hidden_states)
        hs_for_mappings, hs_for_aggregate, hs_for_residual = BroadcastTensorFused.apply(
            hidden_states, self._fused_add_3_op, grad_accumulator
        )
        _attach_grad_accumulator(hs_for_residual, grad_accumulator)

        # Compute mappings
        h_pre, h_post, h_res = self.compute_mappings(hs_for_mappings, grad_accumulator)

        # Aggregate for layer input
        with torch.cuda.nvtx.range("HyperConnection::aggregate"):
            aggregated = self.aggregate(hs_for_aggregate, h_pre, grad_accumulator=grad_accumulator)

        return aggregated, h_res, h_post, hs_for_residual

    def _forward_with_checkpoint(
        self,
        hidden_states: Tensor,
        manager: 'MHCCheckpointManager',
        output_slot: Optional['MHCRecomputeArenaSlot'] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Forward pass with checkpointing for memory efficiency.

        compute_mappings is called directly (not checkpointed) since its outputs
        (h_pre, h_post, h_res) are needed downstream. Only aggregate is wrapped with
        CheckpointWithoutOutput and auto-registered to the manager.
        apply_h_res is deferred to fused_h_res_h_post_bda for kernel fusion.

        Args:
            hidden_states: [s, b, n*C] - n-stream hidden states
            manager: MHCCheckpointManager for unified recomputation
            output_slot: Optional direct-write attention CUDA Graph input slot.

        Returns:
            aggregated: [s, b, C] - aggregated input for layer computation
            h_res: [s, b, n, n] - residual mixing matrix (for fused kernel)
            h_post: [s, b, n] - expansion weights
            residual: [s, b, n*C] - residual view for fused_h_res_h_post_bda
        """
        from megatron.core.tensor_parallel.random import CheckpointWithoutOutput

        # Split into 3 views to avoid extra grad accumulations in backward
        grad_accumulator = self._new_input_grad_accumulator(hidden_states)
        hs_for_mappings, hs_for_aggregate, hs_for_residual = BroadcastTensorFused.apply(
            hidden_states, self._fused_add_3_op, grad_accumulator
        )
        _attach_grad_accumulator(hs_for_residual, grad_accumulator)

        h_pre, h_post, h_res = self.compute_mappings(hs_for_mappings, grad_accumulator)

        # Checkpoint aggregate - auto-registers to manager
        # With an arena slot the aggregate direct-writes into the graph consumer's
        # captured input surface, so forward and recompute land at the same fixed
        # address. writer is read per call by design: it hands back a fresh view.
        # The recompute runs the same closure, so its backward folds into the same
        # accumulator.
        aggregate_function = (
            (lambda x, h: self.aggregate(x, h, grad_accumulator=grad_accumulator))
            if output_slot is None
            else lambda x, h: self.aggregate(
                x, h, out=output_slot.writer, grad_accumulator=grad_accumulator
            )
        )

        aggregated = CheckpointWithoutOutput(
            ckpt_manager=manager, output_slot=output_slot
        ).checkpoint(aggregate_function, hs_for_aggregate, h_pre)

        return aggregated, h_res, h_post, hs_for_residual

    # ==================== Block-level utilities ====================

    @staticmethod
    def input_expand(x: Tensor, n: int) -> Tensor:
        """
        Expand 1-stream to n-stream at TransformerBlock entry.

        Simple replication strategy: each stream initialized as a copy of input.

        Args:
            x: [s, b, C] - single stream hidden states
            n: Number of residual streams

        Returns:
            expanded: [s, b, n*C] - n-stream hidden states
        """
        s, b, C = x.shape
        # Replicate input to n streams
        expanded = stream_expand(x, n)
        return expanded.view(s, b, n * C)

    @staticmethod
    def output_contract(x: Tensor, n: int) -> Tensor:
        """
        Contract n-stream to 1-stream at TransformerBlock exit.

        Simple averaging strategy: average all streams.

        Args:
            x: [s, b, n*C] - n-stream hidden states
            n: Number of residual streams

        Returns:
            contracted: [s, b, C] - single stream hidden states
        """
        s, b, nC = x.shape
        C = nC // n
        # Average all streams
        x_streams = x.view(s, b, n, C)
        contracted = x_streams.mean(dim=2)
        return contracted

    # ==================== Fused kernel placeholder ====================

    @nvtx_decorator(message="HyperConnection::fused_h_res_h_post_bda")
    def fused_h_res_h_post_bda(
        self,
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias: Tuple[Tensor, Optional[Tensor]],
        dropout_prob: float,
        training: bool,
        fused: bool,
        manager: Optional['MHCCheckpointManager'] = None,
    ) -> Tensor:
        """
        Fused kernel combining apply_h_res, apply_h_post and bias-dropout-add.

        This is a placeholder for future kernel fusion optimization.
        Currently implements the operations sequentially using native PyTorch.

        The computation flow is:
            1. mixed = H_res.T @ original_residual (apply_h_res)
            2. expanded = H_post^T @ layer_output (apply_h_post)
            3. output = dropout(expanded + bias) + mixed (bias-dropout-add)

        Args:
            h_res: [s, b, n, n] - residual mixing matrix
            original_residual: [s, b, n*C] - n-stream hidden states (before H_res applied)
            h_post: [s, b, n] - expansion weights
            layer_output_with_bias: Tuple of (x, bias) where:
                - x: [s, b, C] - layer output (attention or MLP output)
                - bias: [C] or None - optional bias tensor
            dropout_prob: Dropout probability
            training: Whether in training mode
            fused: Whether to use fused BDA implementation
            manager: Optional MHCCheckpointManager for checkpoint management.
                When provided, each operation is wrapped with CheckpointWithoutOutput.

        Returns:
            output: [s, b, n*C] - final output after all operations
        """
        if manager is not None:
            return self._fused_h_res_h_post_bda_with_checkpoint(
                h_res,
                original_residual,
                h_post,
                layer_output_with_bias,
                dropout_prob,
                training,
                fused,
                manager,
            )
        else:
            return self._fused_h_res_h_post_bda_native(
                h_res,
                original_residual,
                h_post,
                layer_output_with_bias,
                dropout_prob,
                training,
                fused,
            )

    def _fused_h_res_h_post_bda_native(
        self,
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias: Tuple[Tensor, Optional[Tensor]],
        dropout_prob: float,
        training: bool,
        fused: bool,
    ) -> Tensor:
        """
        h_res, h_post and bda.

        When dropout is zero (or inference), uses a single fused/reference kernel
        for H_res.T @ residual + H_post * (x + bias). Falls back to unfused
        implementation when dropout is needed.

        Args:
            h_res: [s, b, n, n] - residual mixing matrix
            original_residual: [s, b, n*C] - n-stream hidden states
            h_post: [s, b, n] - expansion weights
            layer_output_with_bias: Tuple of (x, bias)
            dropout_prob: Dropout probability
            training: Whether in training mode
            fused: Whether to use fused BDA implementation

        Returns:
            output: [s, b, n*C] - final output
        """
        x, bias = layer_output_with_bias

        if dropout_prob == 0.0 or not training:
            s, b, _ = original_residual.shape
            n = self.n
            C = self.hidden_size
            orig_reshaped = original_residual.view(s, b, n, C)
            output = self._h_post_bda_op(
                h_res,
                orig_reshaped,
                h_post,
                x,
                bias,
                **_grad_accumulator_kwargs(_get_grad_accumulator(original_residual)),
            )
            return output.view(s, b, n * C)

        from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add

        with torch.cuda.nvtx.range("HyperConnection::apply_h_res"):
            mixed = self.apply_h_res(h_res, original_residual)
        with torch.cuda.nvtx.range("HyperConnection::apply_h_post"):
            x_expanded = self._apply_h_post(x, h_post)
            bias_expanded = self._apply_h_post(bias, h_post) if bias is not None else None
        bda_func = get_bias_dropout_add(training, fused)
        with torch.cuda.nvtx.range("HyperConnection::bda"):
            output = bda_func((x_expanded, bias_expanded), mixed, dropout_prob)
        return output

    @nvtx_decorator(message="HyperConnection::fused_h_res_h_post_bda_with_checkpoint")
    def _fused_h_res_h_post_bda_with_checkpoint(
        self,
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias: Tuple[Tensor, Optional[Tensor]],
        dropout_prob: float,
        training: bool,
        fused: bool,
        manager: 'MHCCheckpointManager',
    ) -> Tensor:
        """
        Checkpointed variant of _fused_h_res_h_post_bda_native.

        Wraps compute in CheckpointWithoutOutput for activation memory savings.
        Cannot reuse _native directly because checkpoint requires all args to be
        positional Tensors; tuple/Optional/scalar args are unpacked or captured
        via closure instead.

        Args:
            h_res: [s, b, n, n] - residual mixing matrix
            original_residual: [s, b, n*C] - n-stream hidden states
            h_post: [s, b, n] - expansion weights
            layer_output_with_bias: Tuple of (x, bias)
            dropout_prob: Dropout probability
            training: Whether in training mode
            fused: Whether to use fused BDA implementation
            manager: MHCCheckpointManager for checkpoint management

        Returns:
            output: [s, b, n*C] - final output
        """
        from megatron.core.tensor_parallel.random import CheckpointWithoutOutput

        x, bias = layer_output_with_bias
        n = self.n
        C = self.hidden_size

        # Fast path: no dropout — use fused/reference h_post_bda kernel (same as _native)
        if dropout_prob == 0.0 or not training:
            # Read before checkpointing: the recompute receives detached inputs.
            accumulator_kwargs = _grad_accumulator_kwargs(_get_grad_accumulator(original_residual))

            def _fused_wrapper(h_res, original_residual, h_post, x, *optional_bias):
                s, b, _ = original_residual.shape
                orig_reshaped = original_residual.view(s, b, n, C)
                b_arg = optional_bias[0] if optional_bias else None
                return self._h_post_bda_op(
                    h_res, orig_reshaped, h_post, x, b_arg, **accumulator_kwargs
                ).view(s, b, n * C)

            ckpt = CheckpointWithoutOutput(ckpt_manager=manager)
            if bias is not None:
                output = ckpt.checkpoint(_fused_wrapper, h_res, original_residual, h_post, x, bias)
            else:
                output = ckpt.checkpoint(_fused_wrapper, h_res, original_residual, h_post, x)

        # Slow path: dropout required — fused kernel does not support dropout,
        # fall back to sequential apply_h_res + apply_h_post + bda
        else:
            from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add

            bda_func = get_bias_dropout_add(training, fused)
            has_bias = bias is not None

            def _native_wrapper(h_res, original_residual, h_post, x, *optional_bias):
                with torch.cuda.nvtx.range("HyperConnection::apply_h_res"):
                    mixed = self.apply_h_res(h_res, original_residual)
                with torch.cuda.nvtx.range("HyperConnection::apply_h_post"):
                    x_expanded = self._apply_h_post(x, h_post)
                    if has_bias:
                        bias_expanded = self._apply_h_post(optional_bias[0], h_post)
                    else:
                        bias_expanded = None
                with torch.cuda.nvtx.range("HyperConnection::bda"):
                    output = bda_func((x_expanded, bias_expanded), mixed, dropout_prob)
                return output

            ckpt = CheckpointWithoutOutput(ckpt_manager=manager)
            if has_bias:
                output = ckpt.checkpoint(_native_wrapper, h_res, original_residual, h_post, x, bias)
            else:
                output = ckpt.checkpoint(_native_wrapper, h_res, original_residual, h_post, x)

        return output


# ==================== Checkpoint utilities for mHC ====================


class HyperConnectionCheckpoint:
    """
    Checkpoint utility for mHC intermediate activations.

    Implements the paper's "recomputing strategy" to reduce memory footprint
    by discarding intermediate n-stream activations and recomputing on-the-fly.
    """

    @staticmethod
    def compute_optimal_block_size(num_layers: int, num_streams: int) -> int:
        """
        Compute optimal recomputation block size.

        From paper Eq. (20): L_r^* ≈ sqrt(nL/(n+2))

        Args:
            num_layers: Total number of transformer layers
            num_streams: Number of residual streams (n)

        Returns:
            block_size: Optimal block size for checkpointing
        """
        block_size = int(math.sqrt(num_streams * num_layers / (num_streams + 2)))
        return max(1, block_size)
