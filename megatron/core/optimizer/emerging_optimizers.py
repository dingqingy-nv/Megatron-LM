# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Emerging optimizer registry.

To add a new emerging optimizer:
  1. Define its optimizer class (or import it).
  2. Write its ``_<name>_init_state_fn`` and ``_<name>_config_to_kwargs``.
  3. Add an ``EmergingOptimizerEntry`` to ``_EMERGING_OPTIMIZERS`` at the bottom.
"""

import collections
import inspect
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Literal, Optional, get_args

import torch
from torch.optim.optimizer import ParamsT

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_pg_size, log_single_rank

from .optimizer_config import ParamKey, ParamPredicate

try:
    from emerging_optimizers import registry
    from emerging_optimizers.orthogonalized_optimizers import (
        AdaptiveMuon,
        OrthogonalizedOptimizer,
        get_muon_scale_factor,
    )
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import (
        NSCoeffT,
        newton_schulz,
        newton_schulz_tp,
    )

    # It is necessary to import optimizers for the registry to work.
    from emerging_optimizers.scalar_optimizers import Lion  # pylint: disable=unused-import
    from emerging_optimizers.soap import SOAP  # pylint: disable=unused-import

    HAVE_EMERGING_OPTIMIZERS = True
except ImportError:
    HAVE_EMERGING_OPTIMIZERS = False
    OrthogonalizedOptimizer = object
    AdaptiveMuon = object


logger = logging.getLogger(__name__)


def get_supported_coefficient_types() -> tuple[str, ...]:
    """Return the coefficient types supported by the installed emerging_optimizers.

    Reads the members of the ``NSCoeffT`` Literal type so that new types
    added upstream are automatically available without code changes here.
    """
    assert (
        HAVE_EMERGING_OPTIMIZERS
    ), "emerging_optimizers >= 0.2 is required for NSCoeffT. Please install or upgrade it."
    return get_args(NSCoeffT)


def validate_coefficient_type(coefficient_type: str) -> None:
    """Raise ``ValueError`` if *coefficient_type* is not supported."""
    supported = get_supported_coefficient_types()
    if coefficient_type not in supported:
        raise ValueError(
            f"Unsupported muon coefficient type '{coefficient_type}'. "
            f"Supported types: {supported}"
        )


# ===========================================================================
# Registry dataclass and public API
# ===========================================================================


def _eopt_init_state_fn(opt, config=None):
    """Initialize emerging optimizer state for torch_dist checkpoint format."""
    for group in opt.param_groups:
        # Checkpoint init needs state for all parameters, including those without grads yet.
        opt._init_group(group, skip_non_grad_params=False)


def _default_param_overrides_factory() -> Dict[ParamKey, Dict[str, Any]]:
    """Default param overrides: route non-linear/embedding params to Adam."""
    return {
        ParamKey(
            predicate=ParamPredicate(name="nonlinear_or_embedding", fn=_is_nonlinear_or_embedding)
        ): {'optimizer': 'adam'}
    }


@dataclass
class EmergingOptimizerEntry:
    """Everything needed to create and configure an emerging optimizer.

    Attributes:
        optimizer_cls: The torch optimizer class.
        init_state_fn: Lazily initialises optimizer state (needed for checkpoint formats).
        config_to_kwargs: ``(config, model_chunks, pg_collection) -> dict`` of constructor kwargs.
        default_param_overrides: Per-parameter config overrides applied automatically
            (e.g. route non-linear params to Adam).
    """

    optimizer_cls: type
    init_state_fn: Callable = _eopt_init_state_fn
    config_to_kwargs: Callable | None = None
    default_param_overrides: Dict[ParamKey, Dict[str, Any]] = field(
        default_factory=_default_param_overrides_factory
    )


def _create_emerging_optimizer(config, param_groups, eopt_name, model_chunks, pg_collection):
    """Instantiate an emerging optimizer and return it with its init_state_fn."""
    entry = _EMERGING_OPTIMIZERS[eopt_name]
    if entry.config_to_kwargs is not None:
        eopt_kwargs = entry.config_to_kwargs(config, model_chunks, pg_collection)
    else:
        eopt_kwargs = _default_adam_based_eopt_config_to_kwargs(
            eopt_name, config, model_chunks, pg_collection
        )
    optimizer = entry.optimizer_cls(param_groups, **eopt_kwargs)
    return optimizer, entry.init_state_fn


# ===========================================================================
# Shared helpers
# ===========================================================================


def _is_nonlinear_or_embedding(param):
    """True for parameters that should NOT use the emerging optimizer."""
    return getattr(param, 'is_embedding_or_output_parameter', False) or len(param.shape) != 2


def _get_qkv_split_shapes(model_cfg) -> list[int]:
    """Compute QKV split shapes from model config."""
    query_projection_size = (
        model_cfg.num_attention_heads // model_cfg.num_query_groups * model_cfg.kv_channels
    )
    if getattr(model_cfg, 'attention_output_gate', False):
        return [
            query_projection_size,
            query_projection_size,
            model_cfg.kv_channels,
            model_cfg.kv_channels,
        ]
    return [query_projection_size, model_cfg.kv_channels, model_cfg.kv_channels]


# ---------------------------------------------------------------------------
# DSV4_SYRK=1: tsyrk_ex for the expert Newton-Schulz shapes only, one fixed Triton config each
# ---------------------------------------------------------------------------
# NS-oriented input shapes (rows <= cols, as newton_schulz orients them) that run the symmetric
# products (X @ X.mT, A @ A) through emerging_optimizers' syrk_kernel_bf16: expert fc1 X [6144, 7168]
# and expert fc2 X = W.mT [3072, 7168] (Batch A A2). Every other shape keeps the stock cuBLAS NS.
_SYRK_ROUTED_NS_SHAPES = frozenset({(6144, 7168), (3072, 7168)})

# One syrk_kernel_bf16 config per kernel key (N, K, TRANS): the fastest of 174 compilable configs in a
# per-config sweep on Rubin (Rhea jobs 84816 and 84990, CUPTI kernel medians; every config was bitwise
# equal to the nvjet product):
# (TILE_M, TILE_N, TILE_K, GROUP_SIZE_M, num_warps, num_stages).
# The kernel is called with this config directly instead of through triton.autotune, so a rank
# compiles one kernel per (key, alpha, beta): 7 for the expert fc1 + fc2 shapes under deepseekv4 coefficients,
# instead of autotuning up to 180 configs for every distinct NS shape.
_SYRK_FIXED_CONFIGS = {
    (6144, 7168, False): (128, 256, 64, 2, 4, 4),  # fc1 line 315: X @ X.mT
    (6144, 7168, True): (128, 256, 64, 2, 4, 4),  # line 315, first NS step of a [7168, 6144] weight
    (6144, 6144, False): (128, 256, 64, 4, 8, 4),  # fc1 line 318: c * A @ A + b * A
    (3072, 7168, True): (128, 256, 128, 8, 8, 3),  # fc2 line 315, first NS step (X = W.mT is column-major)
    (3072, 7168, False): (128, 256, 64, 4, 4, 4),  # fc2 line 315, NS steps 2-10
    (3072, 3072, False): (128, 256, 64, 2, 8, 3),  # fc2 line 318
}

_SYRK_ROUTE = {"syrk": collections.Counter(), "cublas": collections.Counter()}
_SYRK_STATE = {"unknown_keys": set()}


def _syrk_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))


def _syrk_log(msg: str) -> None:
    # Per-rank line on stdout (the routed shape set differs per rank).
    print(f"[DSV4_SYRK rank {_syrk_rank()}] {msg}", flush=True)


def _tsyrk_fixed(
    a: torch.Tensor,
    c: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    skip_upper_triangle: bool = False,
) -> torch.Tensor:
    """``tsyrk_ex`` with the config fixed per (N, K, TRANS) from ``_SYRK_FIXED_CONFIGS``.

    Same kernel (``syrk_kernel_bf16``), arguments and checks as emerging_optimizers' ``tsyrk_ex``; the
    tensor-descriptor block shapes are set here the way the autotuner's pre-hook sets them. Keys without
    a fixed config use the stock autotuned ``tsyrk_ex`` (logged once per key).
    """
    from emerging_optimizers.triton_kernels import syrk as syrk_mod
    from triton import cdiv
    from triton.tools.tensor_descriptor import TensorDescriptor

    if a.dtype != torch.bfloat16 or a.dim() != 2:
        raise TypeError("tsyrk: input must be a 2-D bfloat16 tensor")
    if not (a.is_contiguous() or a.T.is_contiguous()):
        raise TypeError("tsyrk: a or a.T must be contiguous")
    n, k = a.shape
    if not ((c is None and beta == 0.0) or (c is not None and c.shape == (n, n))):
        raise RuntimeError("tsyrk: if c is provided, c must be of shape (N, N)")
    is_trans = a.T.is_contiguous()
    cfg = _SYRK_FIXED_CONFIGS.get((n, k, is_trans))
    if cfg is None:
        if (n, k, is_trans) not in _SYRK_STATE["unknown_keys"]:
            _SYRK_STATE["unknown_keys"].add((n, k, is_trans))
            _syrk_log(f"no fixed config for (N, K, TRANS)={(n, k, is_trans)}; using autotuned tsyrk_ex")
        return syrk_mod.tsyrk_ex(a, c, alpha=alpha, beta=beta, skip_upper_triangle=skip_upper_triangle)
    tile_m, tile_n, tile_k, group_m, num_warps, num_stages = cfg
    d = torch.empty((n, n), device=a.device, dtype=a.dtype)
    if is_trans:
        a = a.T
    a_desc = TensorDescriptor(a, a.shape, a.stride(), [tile_k, tile_m] if is_trans else [tile_m, tile_k])
    a_t_desc = TensorDescriptor(a, a.shape, a.stride(), [tile_k, tile_n] if is_trans else [tile_n, tile_k])
    d_desc = TensorDescriptor(d, d.shape, d.stride(), [tile_m, tile_n])
    d_t_desc = TensorDescriptor(d, d.shape, d.stride(), [tile_n, tile_m])
    if beta != 0.0:
        if not (c.is_contiguous() or c.T.is_contiguous()):
            raise RuntimeError("tsyrk: c or c.T must be contiguous")
        c = c.T if c.T.is_contiguous() else c
        c_desc = TensorDescriptor(c, c.shape, c.stride(), [tile_m, tile_n])
    else:
        c_desc = None
    grid = (cdiv(n, tile_m) * cdiv(n, tile_n),)
    syrk_mod.syrk_kernel_bf16.fn[grid](
        d_desc,
        d_t_desc,
        a_desc,
        a_t_desc,
        c_desc,
        alpha,
        beta,
        skip_upper_triangle,
        is_trans,
        n,
        k,
        TILE_M=tile_m,
        TILE_N=tile_n,
        TILE_K=tile_k,
        GROUP_SIZE_M=group_m,
        WARP_SPECIALIZE=False,
        num_warps=num_warps,
        num_stages=num_stages,
        num_ctas=1,
    )
    return d


def _syrk_routed(x: torch.Tensor, transpose: bool | None = None) -> bool:
    """True if this NS input runs the fixed-config tsyrk path; counts the shape for the route log."""
    if x.ndim != 2:
        return False
    rows, cols = x.shape
    if transpose is None:
        transpose = rows > cols  # newton_schulz's own orientation rule
    ns_shape = (cols, rows) if transpose else (rows, cols)
    routed = ns_shape in _SYRK_ROUTED_NS_SHAPES
    _SYRK_ROUTE["syrk" if routed else "cublas"][tuple(x.shape)] += 1
    return routed


def _syrk_log_routes() -> None:
    """Log this rank's NS shape sets per path, as [shape]xcount (called after an optimizer's first step)."""
    fmt = lambda cnt: ", ".join(f"{list(s)}x{n}" for s, n in sorted(cnt.items())) or "none"
    _syrk_log(
        f"NS routes after first optimizer step: tsyrk(fixed config) {sum(_SYRK_ROUTE['syrk'].values())} matrices "
        f"[{fmt(_SYRK_ROUTE['syrk'])}]; nvjet/cuBLAS {sum(_SYRK_ROUTE['cublas'].values())} matrices "
        f"[{fmt(_SYRK_ROUTE['cublas'])}]; TRITON_CACHE_DIR={os.environ.get('TRITON_CACHE_DIR')}"
    )


def _newton_schulz_syrk(x: torch.Tensor, steps: int, coefficient_type: str, **kwargs) -> torch.Tensor:
    """``newton_schulz(..., use_syrk=True)`` with ``tsyrk_ex`` swapped for ``_tsyrk_fixed`` during the call.

    ``newton_schulz_step_tsyrk`` looks up ``triton_kernels.tsyrk_ex`` at call time; the swap is undone
    before returning.
    """
    from emerging_optimizers import triton_kernels

    stock = triton_kernels.tsyrk_ex
    triton_kernels.tsyrk_ex = _tsyrk_fixed
    try:
        return newton_schulz(x, steps, coefficient_type, use_syrk=True, **kwargs)
    finally:
        triton_kernels.tsyrk_ex = stock


def _newton_schulz_tp_syrk(
    x: torch.Tensor,
    steps: int,
    coefficient_type: str,
    tp_group: torch.distributed.ProcessGroup,
    partition_dim: int | None = None,
    tp_mode: str = "duplicated",
) -> torch.Tensor:
    """``newton_schulz_tp`` for DSV4_SYRK=1: routed expert shapes use the fixed-config tsyrk path.

    Mirrors emerging_optimizers' ``newton_schulz_tp`` branch for branch. For 2-D inputs whose NS shape is
    in ``_SYRK_ROUTED_NS_SHAPES`` the symmetric products (``X @ X.mT`` and ``A @ A``) run through
    ``syrk_kernel_bf16`` with a fixed config; ``B @ X`` stays on cuBLAS. All other inputs, including
    every dense shape and 3-D inputs, call the stock ``newton_schulz`` exactly as ``newton_schulz_tp``.
    SYRK only applies under the BF16 ("medium") matmul precision (``newton_schulz``'s own rule).
    """
    if x.ndim != 2:
        return newton_schulz_tp(
            x,
            steps=steps,
            coefficient_type=coefficient_type,
            tp_group=tp_group,
            partition_dim=partition_dim,
            tp_mode=tp_mode,
        )
    if partition_dim is None:
        # Non-TP params, and every param under tp_mode="blockwise" (the DSV4 proxy).
        if _syrk_routed(x):
            return _newton_schulz_syrk(x, steps, coefficient_type)
        return newton_schulz(x, steps, coefficient_type)
    if tp_mode == "duplicated":
        x_shards = [torch.empty_like(x) for _ in range(tp_group.size())]
        torch.distributed.all_gather(x_shards, x, tp_group)
        global_x = torch.cat(x_shards, dim=partition_dim)
        if _syrk_routed(global_x):
            orthogonalized_x = _newton_schulz_syrk(global_x, steps, coefficient_type, tp_group=None)
        else:
            orthogonalized_x = newton_schulz(global_x, steps, coefficient_type, tp_group=None)
        return orthogonalized_x.chunk(tp_group.size(), dim=partition_dim)[tp_group.rank()]
    if tp_mode == "distributed":
        if partition_dim == 0:
            transpose = True
        elif partition_dim == 1:
            transpose = False
        else:
            raise ValueError(f"Invalid partition_dim: {partition_dim}")
        kwargs = dict(transpose=transpose, tp_group=tp_group)
        if _syrk_routed(x, transpose):
            return _newton_schulz_syrk(x, steps, coefficient_type, **kwargs)
        return newton_schulz(x, steps, coefficient_type, **kwargs)
    raise ValueError(f"Invalid tp_mode: {tp_mode}")


# ===========================================================================
# Registry – populated below only when emerging_optimizers is installed.
# ===========================================================================

_EMERGING_OPTIMIZERS: Dict[str, EmergingOptimizerEntry] = {}


# ===========================================================================
# Muon
# ===========================================================================


class TensorParallelMuon(OrthogonalizedOptimizer):
    """Tensor Parallel Muon optimizer."""

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: list[int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed"] = "duplicated",
    ) -> None:
        if num_ns_steps < 1:
            raise ValueError(f"num_ns_steps must be at least 1, got {num_ns_steps}")

        # DSV4_SYRK=1 (read once here): the expert NS shapes (_SYRK_ROUTED_NS_SHAPES) run their
        # symmetric products through syrk_kernel_bf16 with one fixed config per kernel; every other
        # shape keeps cuBLAS. DSV4_SYRK_TRITON_CACHE_ROOT=<node-local dir> gives each rank its own
        # Triton cache, <root>/rank<global rank>, set here before any tsyrk compile.
        use_syrk = os.environ.get("DSV4_SYRK", "0") == "1"
        self._dsv4_syrk = use_syrk
        if use_syrk:
            cache_root = os.environ.get("DSV4_SYRK_TRITON_CACHE_ROOT")
            if cache_root:
                cache_dir = os.path.join(cache_root, f"rank{_syrk_rank()}")
                os.makedirs(cache_dir, exist_ok=True)
                os.environ["TRITON_CACHE_DIR"] = cache_dir
            log_single_rank(
                logger,
                logging.INFO,
                f'DSV4_SYRK=1: Muon NS uses fixed-config tsyrk for NS shapes '
                f'{sorted(_SYRK_ROUTED_NS_SHAPES)}, cuBLAS for all others '
                f'(fp32_matmul_prec={fp32_matmul_prec}; SYRK applies at "medium"); '
                f'TRITON_CACHE_DIR={os.environ.get("TRITON_CACHE_DIR")}',
            )
        ns_tp_fn = _newton_schulz_tp_syrk if use_syrk else newton_schulz_tp

        def scaled_orthogonalize_fn(
            grad: torch.Tensor,
            tp_group: torch.distributed.ProcessGroup,
            partition_dim: int | None = None,
        ) -> torch.Tensor:
            log_single_rank(
                logger,
                logging.DEBUG,
                f'Orthogonalizing grad with {num_ns_steps} steps, '
                f'{coefficient_type} coefficient, '
                f'{scale_mode} scale mode, extra_scale_factor={extra_scale_factor}',
            )
            size = [grad.size(-2), grad.size(-1)]
            if partition_dim is not None:
                size[partition_dim] *= get_pg_size(tp_group)
            orth_grad = ns_tp_fn(
                grad,
                steps=num_ns_steps,
                coefficient_type=coefficient_type,
                tp_group=tp_group,
                partition_dim=partition_dim,
                tp_mode="duplicated" if tp_mode == "blockwise" else tp_mode,
            )
            scale_factor = get_muon_scale_factor(size[0], size[1], mode=scale_mode)
            return orth_grad * scale_factor * extra_scale_factor

        self.pg_collection = pg_collection
        self.tp_mode = tp_mode
        self.split_qkv = split_qkv
        self.is_qkv_fn = is_qkv_fn
        self.qkv_split_shapes = qkv_split_shapes

        weight_decay_method = "decoupled" if use_decoupled_weight_decay else "l2"
        # Use explicit class call instead of super() so that subclasses with
        # multiple inheritance (e.g. TensorParallelAdaptiveMuon) don't route
        # through an intermediate class that doesn't accept scaled_orthogonalize_fn.
        OrthogonalizedOptimizer.__init__(
            self,
            params,
            lr,
            momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            weight_decay_method=weight_decay_method,
            fp32_matmul_prec=fp32_matmul_prec,
            scaled_orthogonalize_fn=scaled_orthogonalize_fn,
        )

    @torch.no_grad()
    def step(self, closure=None):
        """OrthogonalizedOptimizer.step; with DSV4_SYRK=1 also logs this rank's NS routes once."""
        loss = super().step(closure)
        if getattr(self, "_dsv4_syrk", False) and not getattr(self, "_dsv4_syrk_logged", False):
            self._dsv4_syrk_logged = True  # once per optimizer instance; counts are cumulative
            _syrk_log_routes()
        return loss

    def orthogonalize(self, p: torch.Tensor, grad: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Orthogonalize the momentum.

        Args:
            p: The parameter tensor. i is necessary to pass param tensor in addition to
                momentum because a lot of information is only available in the param tensor,
                attributes for example.
            grad: The momentum tensor.

        Returns:
            The orthogonalized gradient tensor.
        """
        # TODO(deyuf): switch to group
        if self.pg_collection:
            tp_group = (
                self.pg_collection.expt_tp
                if getattr(p, 'expert_tp', False)
                else self.pg_collection.tp
            )
        else:
            tp_group = None
        partition_dim = None if self.tp_mode == "blockwise" else getattr(p, "partition_dim", None)
        if partition_dim == -1:
            partition_dim = None

        if self.split_qkv and self.is_qkv_fn(p):  # type: ignore[misc]
            grad_shape = grad.shape
            qkv_split_shapes = getattr(p, "qkv_split_shapes", None)
            if qkv_split_shapes is None:
                qkv_split_shapes = self.qkv_split_shapes
            if qkv_split_shapes is None:
                raise RuntimeError("Muon QKV split requested but qkv_split_shapes is not set")
            qkv_split_dim = sum(qkv_split_shapes)
            if grad_shape[0] % qkv_split_dim != 0:
                raise RuntimeError(
                    f"Muon QKV split shape mismatch: grad_shape={tuple(grad_shape)}, "
                    f"split_shapes={qkv_split_shapes}"
                )
            log_single_rank(
                logger,
                logging.DEBUG,
                f'qkv split grad shape {grad_shape}, split shapes {qkv_split_shapes}',
            )
            num_query_groups = grad_shape[0] // qkv_split_dim
            qkv_grads = torch.split(
                grad.view(num_query_groups, qkv_split_dim, -1), qkv_split_shapes, dim=1
            )
            qkv_grads = [g.reshape(-1, grad_shape[-1]) for g in qkv_grads]

            qkv_grads = [
                self.scaled_orthogonalize_fn(g, tp_group, partition_dim).view(
                    num_query_groups, -1, grad_shape[-1]
                )
                for g in qkv_grads
            ]
            grad = torch.cat(qkv_grads, dim=1).view(grad_shape)
        else:
            grad = self.scaled_orthogonalize_fn(grad, tp_group, partition_dim)
        return grad


class TensorParallelAdaptiveMuon(TensorParallelMuon, AdaptiveMuon):
    """Tensor Parallel Adaptive Muon optimizer.

    This class extends Muon by adding AdamW-style or NorMuon-style second moment
    accumulation after orthogonalization. This idea was first explored in D.E. Carlson,
    E. Collins, Ya-Ping Hsieh, L. Carin, and V. Cevher. *Preconditioned spectral
    descent for deep learning.* In Advances in neural information processing systems 28 (2015).
    The step() method is overridden to include second moment normalization logic.

    Args:
        params: Iterable of parameters to optimize or dicts defining parameter groups.
        lr: Learning rate.
        momentum: The exponential decay rate for momentum.
        nesterov: Whether to use Nesterov momentum.
        weight_decay: Weight decay coefficient.
        use_decoupled_weight_decay: Whether to use decoupled weight decay.
        split_qkv: Whether to split QKV weights for orthogonalization.
        is_qkv_fn: Function to determine if a tensor is a QKV weight.
        qkv_split_shapes: Shapes for splitting QKV weights.
        fp32_matmul_prec: Precision for FP32 matrix multiplication.
        coefficient_type: The type of coefficient set to use for the Newton-Schulz iteration.
        num_ns_steps: The number of iteration steps to use in the Newton-Schulz iteration.
        scale_mode: The type of scale factor to use for the update.
        extra_scale_factor: The additional scale factor to use for the update.
        pg_collection: Process group collection for distributed training.
        tp_mode: Tensor parallel mode ("blockwise", "duplicated", or "distributed").
        moment2_method: Method for second moment accumulation ("adamuon" or "normuon").
        beta2: The exponential decay rate for second moment.
        eps: Small constant for numerical stability.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: list[int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed"] = "duplicated",
        moment2_method: Literal["adamuon", "normuon"] = "adamuon",
        beta2: float = 0.95,
        eps: float = 1e-8,
    ) -> None:
        TensorParallelMuon.__init__(
            self,
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            use_decoupled_weight_decay=use_decoupled_weight_decay,
            split_qkv=split_qkv,
            is_qkv_fn=is_qkv_fn,
            qkv_split_shapes=qkv_split_shapes,
            fp32_matmul_prec=fp32_matmul_prec,
            coefficient_type=coefficient_type,
            num_ns_steps=num_ns_steps,
            scale_mode=scale_mode,
            extra_scale_factor=extra_scale_factor,
            pg_collection=pg_collection,
            tp_mode=tp_mode,
        )
        self.scale_mode = scale_mode
        self.extra_scale_factor = extra_scale_factor
        self.moment2_method = moment2_method

        for group in self.param_groups:
            group.setdefault("beta2", beta2)
            group.setdefault("eps", eps)

    @torch.no_grad()  # type: ignore[misc]
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        """Step function"""
        return AdaptiveMuon.step(self, closure)


def _kwargs_from_config(optimizer_cls: type, prefix: str, config) -> Dict[str, Any]:
    """Match ``optimizer_cls.__init__`` parameters to config attributes.

    For each init parameter, looks for ``{prefix}_{name}`` on *config* first,
    then falls back to ``{name}`` (unprefixed).  ``self`` and ``params`` are
    always skipped.
    """
    skip_params = {"self", "params"}
    sig = inspect.signature(optimizer_cls.__init__)
    kwargs: Dict[str, Any] = {}
    for name in sig.parameters:
        if name in skip_params:
            continue
        prefixed = f"{prefix}_{name}"
        if hasattr(config, prefixed):
            kwargs[name] = getattr(config, prefixed)
        elif hasattr(config, name):
            kwargs[name] = getattr(config, name)
    return kwargs


def _muon_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """Convert OptimizerConfig to TensorParallelMuon constructor kwargs."""
    kwargs = _kwargs_from_config(TensorParallelMuon, "muon", config)
    kwargs["is_qkv_fn"] = lambda p: getattr(p, "is_qkv", False)
    kwargs["qkv_split_shapes"] = _get_qkv_split_shapes(model_chunks[0].config)
    kwargs["pg_collection"] = pg_collection
    return kwargs


def _adaptive_muon_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """Convert OptimizerConfig to TensorParallelAdaptiveMuon constructor kwargs."""
    kwargs = _muon_config_to_kwargs(config, model_chunks, pg_collection)
    kwargs.update(_kwargs_from_config(TensorParallelAdaptiveMuon, "adaptive_muon", config))
    return kwargs


def _default_adam_based_eopt_config_to_kwargs(
    eopt_name, config, model_chunks, pg_collection
) -> Dict[str, Any]:
    """Convert OptimizerConfig to default emerging optimizer constructor kwargs."""
    kwargs = _kwargs_from_config(registry.get_optimizer_cls(eopt_name), eopt_name, config)
    kwargs["betas"] = (config.adam_beta1, config.adam_beta2)
    return kwargs


# -----------------------------------------------------------------------
# Register emerging optimizers
# -----------------------------------------------------------------------
_EMERGING_OPTIMIZERS.update(
    {
        'muon': EmergingOptimizerEntry(
            optimizer_cls=TensorParallelMuon,
            init_state_fn=_eopt_init_state_fn,
            config_to_kwargs=_muon_config_to_kwargs,
            default_param_overrides={
                ParamKey(
                    predicate=ParamPredicate(
                        name="nonlinear_or_embedding", fn=_is_nonlinear_or_embedding
                    )
                ): {'optimizer': 'adam'}
            },
        ),
        "adaptive_muon": EmergingOptimizerEntry(
            optimizer_cls=TensorParallelAdaptiveMuon,
            init_state_fn=_eopt_init_state_fn,
            config_to_kwargs=_adaptive_muon_config_to_kwargs,
            default_param_overrides={
                ParamKey(
                    predicate=ParamPredicate(
                        name="nonlinear_or_embedding", fn=_is_nonlinear_or_embedding
                    )
                ): {'optimizer': 'adam'}
            },
        ),
    }
)

# Register soap with default config
# TODO(skyw): register all emerging optimizers.
if HAVE_EMERGING_OPTIMIZERS:
    for eopt_name in registry.get_optimizer_name_list():
        if eopt_name in _EMERGING_OPTIMIZERS:
            # skip already registered local versions, e.g. TensorParallel versions.
            continue
        _EMERGING_OPTIMIZERS[eopt_name] = EmergingOptimizerEntry(
            optimizer_cls=registry.get_optimizer_cls(eopt_name)
        )
