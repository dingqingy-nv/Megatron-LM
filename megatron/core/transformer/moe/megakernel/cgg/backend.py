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

Expert GTP (``expert_tensor_parallel_num_weight_shards`` > 1): each rank holds a row shard of every local expert's
MXFP8 weight and GTP gathers the full weight per use. The backend drives GTP's grouped-weight protocol itself,
as TE's GroupedLinear does: ``materialize_group_for_forward`` (rowwise, fc1 then fc2: the two prefetch chains
gather the next layer's group one block ahead) before every forward; ``materialize_group_for_backward``
(columnwise, fc2 then fc1) before every backward; the routed dW goes into full-size FP32 scratch from GTP's wgrad
pool, which ``finalize_group_grads`` reduce-scatters into the shard ``main_grad``. The driver then keeps one
LayerWeights for every layer (CggMoE(shared_weights=True)), refreshed from the gathered buffers per call. Each
backward's scratch holds that backward's dW only (gradient accumulation happens in ``main_grad``, at the
reduce-scatter's add), so by default the driver stores the dW over it (wgrad mode 'overwrite', which writes every
element, zeros for an expert without rows) instead of reduce-adding into zeroed scratch (cgg_egtp_wgrad_overwrite /
CGG_EGTP_WGRAD_OVERWRITE=0: the zeroed scratch, bitwise the same gradients). Opt-in cgg_egtp_wgrad_rs_bf16 /
CGG_EGTP_WGRAD_RS_BF16=1 (numerics change): the dW rounds once to BF16 in the wgrad epilogue (BF16 scratch) and GTP
reduce-scatters it in BF16 with the plain reduce-scatter instead of the FP32-accumulating one.

Chunk-wise CUDA graphs (``cuda_graph_impl='chunk_wise'``, Megatron-LM PR #5258; prototype, gap/chunk-cg): each
pipeline model chunk's decoder block is captured once per microbatch slot, CGG's forward and backward inside it. The
driver's calls capture as they are (cgg_layer's "CUDA graph capture" contract, hook branch cgg-chunk-cg); this backend
keeps the host side of that contract:
- the driver is built, and every routing slot's main_grad tables are bound, by an eager step before the capture
  (``cuda_graph_warmup_steps >= 1``; a table bind inside a capture raises in the driver);
- routing slots: a captured forward bakes the slot it took and its backward graph the same one. TE captures in the
  pipeline schedule's own order (``_order``), so replay liveness equals capture liveness; every slot must be free
  again when a step starts (checked before the first replay of each step);
- the MXFP8 weight copies (FC1 rowwise, FC2 columnwise^T, every SF atom) follow the optimizer: a replay runs none of
  ``forward()``, so ``chunk_graph_pre_replay`` refreshes them eagerly before the first replay of each step, after
  the block's manual DDP pre-hooks (cgg_chunk_refresh / CGG_CHUNK_REFRESH=replay, default), or the refresh is
  recorded into every captured forward as MoK does (=capture: about 0.13 ms of copies per layer-microbatch);
- TE's eager warm-up inside the capture routine feeds constant sample inputs, so every token takes the same route
  and overflows CGG's receive capacity (the sync-free dispatch traps): those calls route balanced instead
  (expert = (token * top_k + k) mod experts), their outputs are discarded;
- expert GTP is refused (as PR #5258 refuses GTP rematerialization).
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


# NCCL environment variables that override every communicator's own CTA config (NCCL reads them over ncclConfig_t).
_NCCL_CTA_ENV = (
    "NCCL_MAX_CTAS",
    "NCCL_MIN_CTAS",
    "NCCL_MAX_NCHANNELS",
    "NCCL_MIN_NCHANNELS",
    "NCCL_MIN_P2P_NCHANNELS",
    "NCCL_CGA_CLUSTER_SIZE",
)


def nccl_cta_caps(group: ProcessGroup | None) -> tuple[int, int | None, int | None]:
    """(ranks, max_ctas, cga_cluster_size) of a process group's NCCL communicators, as created.

    ``max_ctas`` / ``cga_cluster_size`` are None when the group leaves them to NCCL's default (ncclConfig_t
    NCCL_CONFIG_UNDEF_INT). Every communicator the group creates, pairwise P2P ones included, uses these options.
    A missing group, or one without an NCCL backend (gloo), launches no GPU kernels: ranks 0.
    """
    if group is None:
        return 0, None, None
    try:
        backend = group._get_backend(torch.device("cuda"))
    except RuntimeError:
        return 0, None, None
    if not isinstance(backend, torch.distributed.ProcessGroupNCCL):
        return 0, None, None
    config = backend.options.config
    as_set = lambda value: int(value) if value is not None and int(value) > 0 else None
    return group.size(), as_set(config.max_ctas), as_set(config.cga_cluster_size)


def resident_communicators(config: "TransformerConfig", pg_collection) -> list:
    """Communicators whose NCCL kernels can stay resident on this GPU during a CGG call, waiting on another rank.

    Rows (name, group, kernels): ``kernels`` = how many of its kernels can be resident at once (one per NCCL
    stream). Why only under pipeline parallelism: CGG's forward dispatch is a cooperative grid (an in-kernel grid
    barrier), so all its blocks must be resident together. A foreign kernel already holding SMs only delays it if
    the foreign kernel finishes on its own; it deadlocks it if the foreign kernel waits on a rank that is itself
    waiting on this rank's MoE. Under PP1 every rank runs the same schedule in lockstep, so the data-parallel
    collectives posted before a call complete without it. Under PP > 1:
    - the pipeline P2P: a posted receive waits for a neighbour stage that may sit in its own MoE, behind its EP
      peers. Unbatched P2P (overlap_p2p_comm, batch_p2p_comm off) runs one pairwise communicator per peer, each on
      its own NCCL stream: two resident kernels with distinct previous and next stages, one with two stages or
      batched P2P (one coalesced group);
    - the data-parallel collectives overlapped with compute (DDP / distributed optimizer gradient reduce-scatter and
      parameter all-gather, dense and expert, plus the inter-instance all-reduce): their peers sit in the same stage
      but can be held by their own pipeline waits;
    - the GTP weight-gather prefetch (dense and expert), for the same reason.
    Under PP1 the list is empty.
    """
    pp_size = config.pipeline_model_parallel_size or 1
    if pp_size <= 1 or pg_collection is None:
        return []
    group = lambda *names: next(
        (g for g in (getattr(pg_collection, n, None) for n in names) if g is not None), None
    )
    pp_kernels = 1 if (pp_size == 2 or config.batch_p2p_comm) else 2
    rows = [
        ("pp", group("pp"), pp_kernels),
        ("dense data-parallel", group("intra_dp_cp", "dp_cp"), 1),
        ("expert data-parallel", group("intra_expt_dp", "expt_dp"), 1),
        ("inter-instance optimizer", group("inter_dist_opt"), 1),
        ("dense GTP", group("gtp_remat"), 1),
        ("expert GTP", group("expt_gtp_remat"), 1),
    ]
    seen, unique = set(), []
    for name, g, kernels in rows:
        if g is not None and id(g) not in seen:
            seen.add(id(g))
            unique.append((name, g, kernels))
    return unique


def comm_reserved_sms(communicators, env=None) -> tuple[int, list[str]]:
    """SMs CGG must leave free for foreign NCCL kernels resident during a call: the sum of their CTA caps.

    ``communicators``: rows (name, ranks, kernels, max_ctas, cga_cluster_size). A communicator with more than one
    rank counts ``kernels x max_ctas``. It must be capped (max_ctas set) with cga_cluster_size 1: NCCL's default CTA
    count is sized for bandwidth (tens of CTAs), and a late multi-CTA cluster may not fit in the reserved SMs.
    Fewer CTAs per collective (e.g. NCCL symmetric kernels on registered buffers) lower the caps and the reserve.
    Raises if a co-resident communicator is uncapped or the NCCL environment overrides per-communicator caps.
    """
    env = os.environ if env is None else env
    overrides = [f"{name}={env[name]}" for name in _NCCL_CTA_ENV if env.get(name)]
    if overrides:
        raise ValueError(
            f"CGG comm reserve: {', '.join(overrides)} override every communicator's own CTA caps; unset them and "
            "cap the co-resident communicators per group (nccl_communicator_config_path: max_ctas, "
            "cga_cluster_size 1)"
        )
    total, parts, problems = 0, [], []
    for name, ranks, kernels, max_ctas, cga in communicators:
        if ranks <= 1 or kernels <= 0:
            continue
        if max_ctas is None:
            problems.append(f"{name} ({ranks} ranks) has no max_ctas")
        elif cga != 1:
            problems.append(f"{name} ({ranks} ranks) has cga_cluster_size {cga or 'default'}, needs 1")
        else:
            total += kernels * max_ctas
            parts.append(f"{name} {kernels}x{max_ctas}")
    if problems:
        raise ValueError(
            "CGG comm reserve: NCCL kernels of these communicators can be resident during a CGG call and must be "
            f"capped (nccl_communicator_config_path: max_ctas, cga_cluster_size 1): {'; '.join(problems)}"
        )
    return total, parts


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


def _as_list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _gtp_group_leader(module: nn.Module, num_local_experts: int, name: str):
    """The GTP group leader (weight0) of a routed GroupedLinear under expert GTP, checked for the protocol CGG drives:
    one native-MXFP8 group over every local expert."""
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import is_gtp_param

    leader = module.get_parameter("weight0")
    weights = getattr(leader, "weight_list", None)
    if not is_gtp_param(leader) or weights is None or len(weights) != num_local_experts:
        raise ValueError(
            f"CGG with expert GTP: routed {name}.weight0 must lead a GTP group over all {num_local_experts} local "
            "experts (moe_grouped_gemm with split per-expert weights)"
        )
    if not getattr(leader, "_gtp_native_fp8", False):
        raise ValueError(
            f"CGG with expert GTP: routed {name} must be native MXFP8 GTP shards (fp8_param with MXFP8), so GTP "
            "gathers the MXFP8 bytes CGG reads"
        )
    for e, w in enumerate(weights):
        if w is not module.get_parameter(f"weight{e}"):
            raise ValueError(f"CGG with expert GTP: {name} GTP group member {e} is not weight{e}")
        if getattr(w, "pad_length", 0):
            raise ValueError(
                f"CGG with expert GTP: {name}.weight{e} shard is padded ({w.pad_length} rows); CGG needs "
                "evenly divided expert rows"
            )
    return leader


def _unswizzle(atoms: torch.Tensor, rows: int, blocks: int) -> torch.Tensor:
    """The GEMMs' SF atoms back to compact E8M0 [rows, blocks] (the swizzle's permutation is an involution)."""
    return atoms.view(rows // 128, blocks // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rows, blocks)


def _swizzle(compact: torch.Tensor, out: torch.Tensor) -> None:
    """Compact E8M0 [rows, K/32] -> the GEMMs' SF atoms (rows % 128 == 0, K % 128 == 0), into ``out``.

    An atom's 4 scales along K are 4 consecutive bytes of a compact row, so a contiguous, 4-byte aligned ``compact``
    moves as int32 words: 0.024 vs 0.043 ms of GPU time for a DSV4 Pro layer's rowwise scales (6 experts) on Rubin.
    Anything else takes the byte permute."""
    rows, blocks = compact.shape
    try:
        words, out_words = compact.view(torch.int32), out.view(torch.int32)
    except RuntimeError:  # not contiguous along K, or not 4-byte aligned
        words = None
    if words is not None:
        out_words.view(rows // 128, blocks // 4, 32, 4).copy_(
            words.view(rows // 128, 4, 32, blocks // 4).permute(0, 3, 2, 1)
        )
        return
    out.view(rows // 128, blocks // 4, 32, 4, 4).copy_(
        compact.reshape(rows // 128, 4, 32, blocks // 4, 4).permute(0, 3, 2, 1, 4)
    )


try:
    import triton
    import triton.language as tl
except ImportError:  # the FC2 columnwise^T transpose then falls back to a strided copy_
    triton = None

if triton is not None:

    @triton.jit
    def _byte_transpose_kernel(src, dst, rows, cols, BLOCK: tl.constexpr):
        """dst [cols, rows] = src [rows, cols]^T, 1-byte elements, one BLOCK x BLOCK tile per program."""
        r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        inside = (r < rows)[:, None] & (c < cols)[None, :]
        tile = tl.load(src + r[:, None].to(tl.int64) * cols + c[None, :], mask=inside)
        tl.store(dst + c[:, None].to(tl.int64) * rows + r[None, :], tl.trans(tile), mask=tl.trans(inside))


_BYTE_TRANSPOSE_BLOCK = 64


def _byte_transpose_impl() -> str:
    """CGG_FC2T_TRANSPOSE: 'triton' (default; 'torch' without Triton), 'te' or 'torch' (see _byte_transpose)."""
    impl = os.environ.get("CGG_FC2T_TRANSPOSE", "triton").lower()
    if impl not in ("triton", "te", "torch"):
        raise ValueError(f"CGG_FC2T_TRANSPOSE={impl!r}: one of triton, te, torch")
    return "torch" if impl == "triton" and triton is None else impl


def _use_toolkit_ptxas() -> None:
    """SM107: Triton's bundled ptxas-blackwell rejects sm_107a, the toolkit's (CUDA_HOME, else PATH) takes it (as the
    CGG hook's Triton kernels do); other devices keep Triton's own."""
    import shutil

    if tuple(torch.cuda.get_device_capability()) != (10, 7) or "TRITON_PTXAS_BLACKWELL_PATH" in os.environ:
        return
    home = os.environ.get("CUDA_HOME")
    ptxas = os.path.join(home, "bin", "ptxas") if home else shutil.which("ptxas")
    if not ptxas or not os.path.exists(ptxas):
        raise RuntimeError("CGG FC2 transpose (Triton) on SM107: set CUDA_HOME or put a CUDA 13.x ptxas on PATH")
    os.environ["TRITON_PTXAS_BLACKWELL_PATH"] = ptxas


def _byte_transpose(src: torch.Tensor, out: torch.Tensor) -> None:
    """``out`` [N, M] = ``src`` [M, N] transposed, both contiguous 1-byte tensors (E4M3 codes). GPU time for the six
    [7168, 3072] FC2 experts of a DSV4 Pro layer on Rubin: strided ``copy_`` of the transposed view 0.405 ms (byte
    gathers at ~0.65 TB/s), TE's FP8 transpose 0.034 ms. CGG_FC2T_TRANSPOSE picks the kernel:
      triton (default)  a tiled Triton transpose;
      te                tex.fp8_transpose. Its first use compiles TE's NVRTC transpose mid-run, and the expert-GTP proxy
                        then segfaulted at process exit, after training, in TE's thread-local cuDNN norm-plan registry
                        (jobs 123778, 124258, 124396; clean with NVTE_DISABLE_NVRTC=1 or without this call);
      torch             the strided copy_.
    All three write the same bytes."""
    rows, cols = src.shape
    if tuple(out.shape) != (cols, rows) or not (src.is_contiguous() and out.is_contiguous()):
        raise RuntimeError(f"_byte_transpose: {tuple(src.shape)} -> {tuple(out.shape)} (both contiguous)")
    src, out = src.view(torch.uint8), out.view(torch.uint8)
    impl = _byte_transpose_impl()
    if impl == "triton":
        _use_toolkit_ptxas()
        block = _BYTE_TRANSPOSE_BLOCK
        grid = (triton.cdiv(rows, block), triton.cdiv(cols, block))
        _byte_transpose_kernel[grid](src, out, rows, cols, BLOCK=block, num_warps=4)
    elif impl == "te":
        import transformer_engine.pytorch  # noqa: F401  (loads transformer_engine_torch)
        import transformer_engine_torch as tex

        tex.fp8_transpose(src, tex.DType.kFloat8E4M3, out=out)
    else:
        out.copy_(src.t())


_BYTE_TRANSPOSE_WARMED = set()


def _warm_up_byte_transpose(rows: int, cols: int, device) -> None:
    """Run _byte_transpose once for [rows, cols] on the calling (main) thread at construction, so its kernel compiles
    here (Triton JIT, or TE's NVRTC) rather than inside the first backward, on every rank at once."""
    key = (rows, cols, str(device), _byte_transpose_impl())
    if key[-1] == "torch" or key in _BYTE_TRANSPOSE_WARMED:
        return
    _BYTE_TRANSPOSE_WARMED.add(key)
    src = torch.zeros((rows, cols), dtype=torch.uint8, device=device)
    _byte_transpose(src, torch.empty((cols, rows), dtype=torch.uint8, device=device))
    torch.cuda.synchronize(device)


def _swizzle_transposed(scales: torch.Tensor, out: torch.Tensor) -> None:
    """``_swizzle(scales.t(), out)`` for columnwise scales [K/32, rows], as one strided copy instead of a transposing
    reshape copy plus the permute copy (the same GPU time on Rubin, half the launches; a TE transpose into compact
    rows plus the int32 swizzle measured slower, 0.045 vs 0.036 ms per layer)."""
    blocks, rows = scales.shape
    out.view(rows // 128, blocks // 4, 32, 4, 4).copy_(
        scales.view(blocks // 4, 4, rows // 128, 4, 32).permute(2, 0, 4, 3, 1)
    )


def _adjacent_scales(scales):
    """``scales`` (contiguous, one shape) as one flat view when they lie back to back, in order, in one storage: the
    bytes a ``torch.cat`` of them would copy, in the same order. None otherwise."""
    first = scales[0]
    nbytes = first.numel() * first.element_size()
    start, storage = first.data_ptr(), first.untyped_storage().data_ptr()
    for e, s in enumerate(scales):
        if s.data_ptr() != start + e * nbytes or s.untyped_storage().data_ptr() != storage:
            return None
    return torch.as_strided(first, (len(scales) * first.numel(),), (1,), first.storage_offset())


def _swizzle_experts(groups, transposed: bool = False) -> None:
    """Every expert's scale swizzle of a layer in at most 1 + len(groups) launches instead of one per expert and role.

    ``groups`` is a list of (scales, out): one role's per-expert scales, all one shape, and the role's atoms for those
    experts, expert e at [e * numel, (e + 1) * numel) of ``out``. Compact scales [rows, K/32] take ``_swizzle``, or with
    ``transposed`` columnwise ones [K/32, rows] take ``_swizzle_transposed``. Each role's experts are swizzled by one
    permute copy from a stack of their scales: a view when they already lie back to back in one storage, else (GTP
    gathers each expert into its own buffer) a slice of one ``torch.cat`` of every such role's scales into a scratch
    (contiguous, 4-byte aligned). A swizzle maps each 128-row group (or the transposed view's) onto its own 512-byte
    atoms in order, so the stacked copy writes each expert's atoms exactly where its own copy would. Scales that are not
    contiguous take the per-expert path. Shapes and ``out`` ranges are checked before anything is launched."""
    one = _swizzle_transposed if transposed else _swizzle
    for scales, out in groups:
        if not scales:
            raise RuntimeError("_swizzle_experts: a role without experts")
        dim0, dim1 = scales[0].shape
        if any(tuple(s.shape) != (dim0, dim1) for s in scales):
            raise RuntimeError(f"_swizzle_experts: expert scales differ in shape {[tuple(s.shape) for s in scales]}")
        # Whole atoms per expert ([128 rows, 4 scale blocks]), so stacking cannot move an expert's atom boundaries.
        rows, blocks = (dim1, dim0) if transposed else (dim0, dim1)
        if rows % 128 or blocks % 4:
            raise RuntimeError(f"_swizzle_experts: expert scales {(dim0, dim1)} are not whole SF atoms")
        if out.numel() < len(scales) * dim0 * dim1:
            raise RuntimeError(
                f"_swizzle_experts: {out.numel()} atom bytes for {len(scales)} experts of {dim0 * dim1} scales"
            )
    if not all(s.is_contiguous() for scales, _ in groups for s in scales):
        for scales, out in groups:
            numel = scales[0].numel()
            for e, s in enumerate(scales):
                one(s, out[e * numel:(e + 1) * numel])
        return
    views = [_adjacent_scales(scales) for scales, _ in groups]
    to_stack = [s.view(-1) for (scales, _), view in zip(groups, views) if view is None for s in scales]
    stacked = torch.cat(to_stack) if to_stack else None
    offset = 0
    for (scales, out), block in zip(groups, views):
        experts, (dim0, dim1) = len(scales), scales[0].shape
        numel = experts * dim0 * dim1
        if block is None:
            block = stacked[offset:offset + numel]
            offset += numel
        if transposed:
            # [E, K/32, rows] -> E consecutive [rows // 128, K/128, 32, 4, 4] atom groups.
            out[:numel].view(experts, dim1 // 128, dim0 // 4, 32, 4, 4).copy_(
                block.view(experts, dim0 // 4, 4, dim1 // 128, 4, 32).permute(0, 3, 1, 5, 4, 2)
            )
        else:
            _swizzle(block.view(experts * dim0, dim1), out[:numel])


class CGGMegakernel(MegakernelBackend):
    """Execute CGG using trainable parameters owned by native MCore modules."""

    # Chunk-wise CUDA graph state (__init__ sets it; class defaults keep partially built stand-ins working).
    chunk_graphs = False
    chunk_refresh = "replay"
    _balanced_routes = None

    def __init__(
        self,
        config: TransformerConfig,
        ep_group: ProcessGroup,
        routed_experts: nn.Module,
        shared_experts: nn.Module | None,
        num_local_experts: int,
        pg_collection=None,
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
            raise ValueError(
                "The CGG hook is not wired for full-iteration CUDA graphs (its eager per-step weight refresh and "
                "routing-slot handling are chunk-graph only); use cuda_graph_impl='chunk_wise'"
            )
        # Chunk-wise CUDA graphs: CGG runs inside the captured block graphs (module docstring).
        self.chunk_graphs = config.cuda_graph_impl == "chunk_wise"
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
        # SMs CGG leaves free beside its dispatch windows for foreign NCCL kernels resident during a call (a pipeline
        # P2P posted before the compute, a data-parallel collective); see CggMoE's reserved_sms. 'auto' (default):
        # the sum of the CTA caps of the communicators that can be resident (resident_communicators), read from the
        # process groups when the driver is built; 0 under PP1. An integer is checked against that need.
        reserve = str(option("cgg_reserved_sms", "CGG_RESERVED_SMS", "auto")).strip().lower()
        self.reserved_sms_option = reserve
        self.reserved_sms = None if reserve == "auto" else int(reserve)
        self._pg_collection = pg_collection
        # Per-direction pairs (cgg_smsplit); each falls back to the one pair above (unset = unchanged).
        d, c = self.dispatch_sms, self.combine_sms
        self.fwd_dispatch_sms = int(option("cgg_fwd_dispatch_sms", "CGG_FWD_DISPATCH_SMS", d))
        self.fwd_combine_sms = int(option("cgg_fwd_combine_sms", "CGG_FWD_COMBINE_SMS", c))
        self.bwd_dispatch_sms = int(option("cgg_bwd_dispatch_sms", "CGG_BWD_DISPATCH_SMS", d))
        self.bwd_combine_sms = int(option("cgg_bwd_combine_sms", "CGG_BWD_COMBINE_SMS", c))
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
        # Pipeline parallelism keeps several forwards of a layer in flight (1F1B), each with its own saved rows: the
        # caller's (through autograd), never one persistent set per routing slot.
        self.pipeline = (config.pipeline_model_parallel_size or 1) > 1
        self.saved_state = (
            "caller"
            if self.offload_cgg or self.pipeline
            else str(option("cgg_saved_state", "CGG_SAVED_STATE", "layer")).lower()
        )
        if self.saved_state not in ("layer", "caller"):
            raise ValueError(f"cgg_saved_state must be 'layer' or 'caller', got {self.saved_state!r}")
        # Routing slots per layer (CggMoE(inflight=)): 'auto' = 1 under PP1, else the most forwards of one model
        # chunk whose backwards are pending on this pipeline rank in MCore's 1F1B order, plus one spare for a
        # no-grad forward (activation checkpointing's first pass) while that many are held.
        self.inflight_option = str(option("cgg_inflight", "CGG_INFLIGHT", "auto")).lower()
        self._config = config
        self._free_slots: list = []
        self._slots_ready = False

        self.ep_group = ep_group
        self.num_local_experts = num_local_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_ffn_hidden_size
        self.topk = config.moe_router_topk
        self.num_experts = config.num_moe_experts
        fc1, fc2 = routed_experts.linear_fc1, routed_experts.linear_fc2
        # Expert GTP: the routed weights are row shards; GTP's group leaders (weight0) gather them per call.
        # Decided by the parameters themselves (they are sharded when the expert GTP group has > 1 rank).
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import is_gtp_param

        self.egtp = is_gtp_param(fc1.get_parameter("weight0"))
        if self.egtp != (config.expert_gtp_weight_remat_size > 1):
            warnings.warn(
                f"CGG: routed experts are {'' if self.egtp else 'not '}GTP-sharded but "
                f"expert_gtp_weight_remat_size={config.expert_gtp_weight_remat_size}",
                stacklevel=2,
            )
        self._gtp_leaders = None
        if self.chunk_graphs:
            if self.egtp:
                raise ValueError(
                    "CGG with cuda_graph_impl='chunk_wise': expert GTP is not capturable (its gathers and "
                    "reduce-scatters report from Python; PR #5258 refuses GTP rematerialization too)"
                )
            if (config.cuda_graph_warmup_steps or 0) < 1:
                raise ValueError(
                    "CGG with cuda_graph_impl='chunk_wise' needs cuda_graph_warmup_steps >= 1: an eager step builds "
                    "the driver (nccl-ep group, handles, JIT) and binds every routing slot's main_grad tables "
                    "before the capture"
                )
        self.chunk_refresh = str(option("cgg_chunk_refresh", "CGG_CHUNK_REFRESH", "replay")).lower()
        if self.chunk_refresh not in ("replay", "capture"):
            raise ValueError(f"cgg_chunk_refresh must be 'replay' or 'capture', got {self.chunk_refresh!r}")
        self._balanced_routes = None
        # The driver's wgrad mode (cgg_layer.WGRAD_MODES): 'accumulate' reduce-adds into main_grad (or, under expert
        # GTP with cgg_egtp_wgrad_overwrite=0, into zeroed scratch); 'overwrite' stores each backward's dW over
        # expert GTP's per-call scratch, so it needs no zeroing.
        self.wgrad_mode = "accumulate"
        if self.egtp:
            self._gtp_leaders = (
                _gtp_group_leader(fc1, num_local_experts, "fc1"),
                _gtp_group_leader(fc2, num_local_experts, "fc2"),
            )
            # The FC2 columnwise^T transpose runs every backward: compile its kernel here, on the main thread.
            _warm_up_byte_transpose(
                self.hidden_size, self.intermediate_size, torch.device("cuda", torch.cuda.current_device())
            )
            if str(option("cgg_egtp_wgrad_overwrite", "CGG_EGTP_WGRAD_OVERWRITE", "1")).lower() in ("1", "true"):
                self.wgrad_mode = "overwrite"
            # Opt-in BF16 expert wgrads: the driver rounds each dW once to BF16 in its epilogue (wgrad mode
            # 'overwrite_bf16') and GTP reduce-scatters them in BF16 with the plain reduce-scatter (half the scratch
            # and wire bytes, no FP32 all-to-all + local sum); main_grad still adds the BF16 shard sum in its dtype.
            if str(option("cgg_egtp_wgrad_rs_bf16", "CGG_EGTP_WGRAD_RS_BF16", "0")).lower() in ("1", "true"):
                if self.wgrad_mode != "overwrite":
                    raise ValueError(
                        "cgg_egtp_wgrad_rs_bf16 needs the overwrite wgrad mode (cgg_egtp_wgrad_overwrite=1)"
                    )
                self.wgrad_mode = "overwrite_bf16"
                for leader in self._gtp_leaders:
                    leader._gtp_rs_fp32_accumulation = False
        elif str(option("cgg_egtp_wgrad_rs_bf16", "CGG_EGTP_WGRAD_RS_BF16", "0")).lower() in ("1", "true"):
            warnings.warn("cgg_egtp_wgrad_rs_bf16 applies to expert GTP only: ignored", stacklevel=2)
        self._fc1_names, self._fc2_names = [], []
        # Aliases of the MCore-owned Parameters, so DDP's forward pre-hook waits for their param-gather buckets.
        for expert in range(num_local_experts):
            for module, names, prefix in ((fc1, self._fc1_names, "fc1"), (fc2, self._fc2_names, "fc2")):
                name = f"routed_{prefix}_weight{expert}"
                self.register_parameter(name, module.get_parameter(f"weight{expert}"))
                names.append(name)
        # MegatronModule.set_is_first_microbatch resets this once per optimizer iteration.
        self.is_first_microbatch = True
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
        if _DRIVER is None and self.chunk_graphs and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "CGG driver would be built inside a CUDA graph capture: run an eager step first "
                "(cuda_graph_warmup_steps >= 1)"
            )
        if _DRIVER is None:
            _load_cgg_from_hook_root()
            try:
                import cgg_layer
            except ImportError as exc:
                raise ImportError(
                    "moe_megakernel_backend='cgg' needs EPCompOverlap (branch cgg-quick-hook) on PYTHONPATH "
                    "and libnccl_ep on LD_LIBRARY_PATH"
                ) from exc
            if self.wgrad_mode != "accumulate" and self.wgrad_mode not in getattr(cgg_layer, "WGRAD_MODES", ()):
                raise RuntimeError(
                    f"CGG wgrad mode {self.wgrad_mode!r} needs a CGG hook with that CggMoE(wgrad_modes=) mode (hook "
                    "branch cgg-egtp-lean); for an older hook set CGG_EGTP_WGRAD_OVERWRITE=0 and "
                    "CGG_EGTP_WGRAD_RS_BF16=0"
                )
            if self.chunk_graphs and not hasattr(cgg_layer, "_refuse_in_capture"):
                raise RuntimeError(
                    "CGG with cuda_graph_impl='chunk_wise' needs a CGG hook with the CUDA graph capture contract "
                    "(hook branch cgg-chunk-cg: capture-checked table writes)"
                )
            inflight = self._inflight()
            if inflight > 1 and "inflight" not in getattr(cgg_layer.CggMoE.__init__, "__code__").co_varnames:
                raise RuntimeError(
                    f"CGG under pipeline parallelism needs {inflight} routing slots per layer: a CGG hook with "
                    "CggMoE(inflight=) (hook branch cgg-pp-slots)"
                )
            # The comm reserve, from the communicators' own NCCL caps (the groups exist by the first call).
            comms = [
                (name, *nccl_cta_caps(g), kernels)
                for name, g, kernels in resident_communicators(self._config, self._pg_collection)
            ]
            need, parts = comm_reserved_sms(
                [(name, ranks, kernels, max_ctas, cga) for name, ranks, max_ctas, cga, kernels in comms]
            )
            if self.reserved_sms is None:
                self.reserved_sms = need
            elif self.reserved_sms < need:
                raise ValueError(
                    f"cgg_reserved_sms={self.reserved_sms} is below the {need} SMs the co-resident communicators "
                    f"can hold ({', '.join(parts)}); use 'auto' or at least {need}"
                )
            self.reserve_detail = (
                f"{self.reserved_sms} ({self.reserved_sms_option}; {' + '.join(parts) or 'no co-resident comm'})"
            )
            if self.reserved_sms and "reserved_sms" not in cgg_layer.CggMoE.__init__.__code__.co_varnames:
                raise RuntimeError(
                    f"cgg_reserved_sms={self.reserved_sms} needs a CGG hook with CggMoE(reserved_sms=) "
                    "(hook branch cgg-pp-reserve)"
                )
            fwd = (self.fwd_dispatch_sms, self.fwd_combine_sms)
            bwd = (self.bwd_dispatch_sms, self.bwd_combine_sms)
            # A backward pair only when it differs: a one-pair hook (no bwd_* arguments) keeps working.
            split = dict(bwd_dispatch_sms=bwd[0], bwd_combine_sms=bwd[1]) if bwd != fwd else {}
            if split and "bwd_dispatch_sms" not in cgg_layer.CggMoE.__init__.__code__.co_varnames:
                raise RuntimeError(
                    f"CGG backward SM pair {bwd[0]}:{bwd[1]} (forward {fwd[0]}:{fwd[1]}) needs a CGG "
                    "hook with CggMoE(bwd_dispatch_sms=, bwd_combine_sms=) (hook branch cgg-pp-split)"
                )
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
                dispatch_sms=fwd[0],
                combine_sms=fwd[1],
                **split,
                **({"reserved_sms": self.reserved_sms} if self.reserved_sms else {}),
                **({"saved_state": "caller"} if self.saved_state == "caller" else {}),
                # Expert GTP refreshes every call from transient gathered weights: one LayerWeights for all layers.
                **({"shared_weights": True} if self.egtp else {}),
                # Every layer shares one configuration, so one wgrad mode compiled (the default: 'accumulate').
                **({"wgrad_modes": (self.wgrad_mode,)} if self.wgrad_mode != "accumulate" else {}),
                # Pipeline parallelism: one routing slot per forward whose backward is pending (and a spare).
                **({"inflight": inflight} if inflight > 1 else {}),
            )
            rank = torch.distributed.get_rank()
            if torch.distributed.get_rank(self.ep_group) == 0:
                print(
                    f"[CGG] rank {rank}: driver for {len(_BACKENDS)} MoE layers, {inflight} routing slot(s) per "
                    f"layer (cgg_inflight={self.inflight_option}), saved_state={self.saved_state}, "
                    f"SMs {_DRIVER.num_sms}: dispatch:combine forward {_DRIVER.d}:{_DRIVER.c}, "
                    f"backward {getattr(_DRIVER, 'bwd_d', _DRIVER.d)}:"
                    f"{getattr(_DRIVER, 'bwd_c', _DRIVER.c)} "
                    f"(nccl-ep {getattr(_DRIVER, 'nccl_ep_pairs', None)}), "
                    f"reserved {getattr(_DRIVER, 'reserved_sms', 0)} = {self.reserve_detail}, "
                    f"base {_DRIVER.base_d} x {_DRIVER.cluster_size}",
                    flush=True,
                )
        if getattr(_DRIVER, "saved_state", "layer") != self.saved_state:
            raise RuntimeError(
                f"CGG driver keeps saved_state={getattr(_DRIVER, 'saved_state', 'layer')!r}, layer "
                f"{self.layer_index} needs {self.saved_state!r} (offload_modules 'cgg_moe' needs a CGG "
                "hook with CggMoE(saved_state='caller'))"
            )
        if _DRIVER.tokens != tokens:
            raise RuntimeError(f"CGG driver built for {_DRIVER.tokens} tokens per rank, got {tokens}")
        if self.egtp and not getattr(_DRIVER, "shared_weights", False):
            raise RuntimeError(
                "Expert GTP with CGG needs a CGG hook with CggMoE(shared_weights=True) and "
                "update_main_grads (hook branch cgg-egtp)"
            )
        if self.wgrad_mode not in getattr(_DRIVER, "wgrad_modes", ("accumulate",)):
            raise RuntimeError(
                f"CGG driver has wgrad modes {getattr(_DRIVER, 'wgrad_modes', ('accumulate',))}, layer "
                f"{self.layer_index} needs {self.wgrad_mode!r}"
            )
        if not self._slots_ready:
            self._free_slots = list(range(getattr(_DRIVER, "inflight", 1)))
            self._slots_ready = True
        return _DRIVER

    def _inflight(self) -> int:
        """Routing slots per layer for this process (cgg_inflight / CGG_INFLIGHT, else 'auto'): 1 under PP1; under
        pipeline parallelism the most forwards of one model chunk with pending backwards in MCore's own 1F1B order
        (get_pp_rank_microbatches, get_schedule_table, convert_schedule_table_to_order) plus one spare."""
        if self.inflight_option != "auto":
            return max(1, int(self.inflight_option))
        if not self.pipeline:
            return 1
        # Quick-hook compatibility point (no ProcessGroupCollection reaches the backend): the pipeline rank,
        # size and virtual size come from parallel_state, as get_pp_rank_microbatches reads them by default.
        from megatron.core import parallel_state
        from megatron.core.num_microbatches_calculator import get_num_microbatches
        from megatron.core.pipeline_parallel.schedules import (
            convert_schedule_table_to_order,
            get_pp_rank_microbatches,
            get_schedule_table,
        )

        config = self._config
        num_microbatches = get_num_microbatches()
        vp = parallel_state.get_virtual_pipeline_model_parallel_world_size()
        num_chunks = vp if vp is not None else 1
        group = config.microbatch_group_size_per_vp_stage or config.pipeline_model_parallel_size
        _, _, num_warmup, _ = get_pp_rank_microbatches(
            num_microbatches,
            num_chunks,
            group,
            overlap_moe_expert_parallel_comm=bool(config.overlap_moe_expert_parallel_comm),
        )
        order = convert_schedule_table_to_order(
            num_warmup, num_chunks, get_schedule_table(num_microbatches, num_chunks, group)
        )
        # TE's order format, 1-indexed chunks: +k is a forward of chunk k - 1, -k a backward of chunk k - 1 (the
        # schedule runs table position i's backward on chunk num_chunks - 1 - table chunk, get_model_chunk_id).
        # Sized once, at the first step's num_microbatches: a batch-size rampup needs cgg_inflight set explicitly.
        pending, most = [0] * num_chunks, 0
        for entry in order:
            if entry > 0:
                pending[entry - 1] += 1
                most = max(most, pending[entry - 1])
            else:
                pending[-entry - 1] -= 1
        return most + 1

    def _take_slot(self, hold: bool) -> int:
        """A free routing slot: held until its backward (``hold``), or returned at once (a no-grad forward)."""
        if not self._free_slots:
            raise RuntimeError(
                f"CGG layer {self.layer_index}: all {getattr(_DRIVER, 'inflight', 1)} routing slots hold a forward "
                "whose backward is pending (pipeline parallelism needs one slot per microbatch in flight: set "
                "cgg_inflight / CGG_INFLIGHT higher)"
            )
        slot = self._free_slots[0]
        if hold:
            self._free_slots.pop(0)
        return slot

    def _release_slot(self, slot: int) -> None:
        if slot in self._free_slots:
            raise RuntimeError(f"CGG layer {self.layer_index}: routing slot {slot} released twice")
        self._free_slots.append(slot)
        self._free_slots.sort()

    @torch.no_grad()
    def refresh_weights(self, driver, force: bool = False) -> None:
        """Once per optimizer iteration, exact (no requantization). FC1 forward and dGLU read copies of TE's bytes:
        FC1 rowwise (along H) and FC2 columnwise transposed (along H). FC2 forward and FC1 dgrad read TE's FC2
        rowwise and FC1 columnwise codes in place through the driver's per-expert address tables (set_codes, which
        rewrites them only when an address moves). Every orientation's scales are swizzled into the driver's SF
        atoms.

        ``force`` (chunk_wise with cgg_chunk_refresh='capture'): refresh regardless of the flag, recorded into the
        captured forward."""
        if not (self.is_first_microbatch or force):
            return
        from megatron.core.transformer.moe.megakernel.mok.weights import (
            _require_compact_mxfp8_scales,
        )

        weights = driver.layers[self.layer_index].weights
        for e, (p1, p2) in enumerate(zip(self.routed_fc1_parameters, self.routed_fc2_parameters)):
            # The atoms convert TE's compact scales; GEMM-swizzled ones would be misread silently.
            _require_compact_mxfp8_scales(p1, name=f"CGG routed fc1 expert {e}")
            _require_compact_mxfp8_scales(p2, name=f"CGG routed fc2 expert {e}")
        fc2_rowwise = self._refresh_rowwise(weights, self.routed_fc1_parameters, self.routed_fc2_parameters)
        fc1_columnwise = self._refresh_columnwise(
            weights, self.routed_fc1_parameters, self.routed_fc2_parameters
        )
        weights.set_codes(fc2_rowwise, fc1_columnwise)
        self.is_first_microbatch = False
        # Twice: at the first refresh and again after an optimizer step (stale columnwise data shows only then).
        # Host reads: never inside a capture.
        if (
            os.environ.get("CGG_HOOK_CHECK_WEIGHTS") == "1"
            and getattr(self, "_weights_checked", 0) < 2
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._check_weights(weights)
            self._weights_checked = getattr(self, "_weights_checked", 0) + 1

    def _refresh_rowwise(self, weights, fc1_weights, fc2_weights) -> list:
        """What the forward reads: FC1 rowwise codes copied (along H) with their atoms, FC2 rowwise atoms; returns
        the FC2 rowwise codes the FC2 GEMM reads in place."""
        i2, h, i = 2 * self.intermediate_size, self.hidden_size, self.intermediate_size
        u8 = lambda t: t.view(torch.uint8)
        for e, w1 in enumerate(fc1_weights):
            # FC1 [2I, H]: forward B = rowwise copy (along H).
            u8(weights.fc1)[e * i2:(e + 1) * i2].copy_(u8(_te_attr(w1, "rowwise_data")).view(i2, h))
        # FC2 [H, I]: forward B = rowwise in place (along I).
        fc2_rowwise = [_te_attr(w2, "rowwise_data") for w2 in fc2_weights]
        # Both roles' atoms, every expert: 3 launches instead of 2 per expert.
        _swizzle_experts([
            ([_te_attr(w1, "_rowwise_scale_inv").view(i2, h // 32) for w1 in fc1_weights], weights.fc1_atoms),
            ([_te_attr(w2, "_rowwise_scale_inv").view(h, i // 32) for w2 in fc2_weights], weights.fc2_atoms),
        ])
        return fc2_rowwise

    def _refresh_columnwise(self, weights, fc1_weights, fc2_weights) -> list:
        """What the backward reads: FC2 columnwise^T codes copied [I, H] (along H) with their atoms, FC1 columnwise
        atoms; returns the FC1 columnwise codes FC1 dgrad reads in place (blocked along 2I).

        The FC2 codes cannot be read in place: dGLU consumes the BWD dispatch's signals, and that scheduler takes one
        dense B (a uniform per-expert stride; no per-expert address table), while GTP gathers each expert into its own
        buffer. So they are transposed per backward, by a tiled transpose kernel (_byte_transpose, byte-exact, ~10x a
        strided copy_); the columnwise scales swizzle from their transposed view, one strided copy per role for every
        expert (_swizzle_experts)."""
        i2, h, i = 2 * self.intermediate_size, self.hidden_size, self.intermediate_size
        u8 = lambda t: t.view(torch.uint8)
        fc1_columnwise = [_te_attr(w1, "columnwise_data") for w1 in fc1_weights]
        for e, w2 in enumerate(fc2_weights):
            _byte_transpose(u8(_te_attr(w2, "columnwise_data")).view(h, i), u8(weights.fc2_t)[e * i:(e + 1) * i])
        # Both roles' atoms, every expert: 3 launches instead of 2 per expert.
        _swizzle_experts([
            ([_te_attr(w1, "_columnwise_scale_inv").view(i2 // 32, h) for w1 in fc1_weights], weights.fc1_t_atoms),
            ([_te_attr(w2, "_columnwise_scale_inv").view(h // 32, i) for w2 in fc2_weights], weights.fc2_t_atoms),
        ], transposed=True)
        return fc1_columnwise

    # ---- chunk-wise CUDA graphs ----

    def chunk_graph_pre_replay(self) -> None:
        """Before each replay of the block graph holding this layer (TECudaGraphMixin, after the block's manual
        DDP pre-hooks): on the step's first replay, refresh the weight copies eagerly (a replay runs none of
        forward()), and check that every routing slot is free (each captured forward's backward was captured, so no
        slot is held across steps). A no-op outside chunk_wise."""
        if not (self.chunk_graphs and self.is_first_microbatch) or _DRIVER is None:
            return
        inflight = getattr(_DRIVER, "inflight", 1)
        if len(self._free_slots) != inflight:
            raise RuntimeError(
                f"CGG layer {self.layer_index}: {inflight - len(self._free_slots)} routing slot(s) still held at the "
                "start of a step: a captured forward without its captured backward"
            )
        if self.chunk_refresh == "replay":
            self.refresh_weights(_DRIVER)
        else:
            self.is_first_microbatch = False  # the refresh is recorded in every captured forward

    def _balanced_route(self, top_experts: torch.Tensor) -> torch.Tensor:
        """A route of the same shape and dtype with every expert equally loaded: token t's k-th choice is expert
        (t * top_k + k) mod experts (distinct per token while top_k <= experts)."""
        cached = self._balanced_routes
        if (
            cached is None
            or cached.shape != top_experts.shape
            or cached.dtype != top_experts.dtype
            or cached.device != top_experts.device
        ):
            tokens, topk = top_experts.shape
            cached = (
                torch.arange(tokens * topk, device=top_experts.device, dtype=torch.int64) % self.num_experts
            ).view(tokens, topk).to(top_experts.dtype)
            self._balanced_routes = cached
        return cached

    # ---- expert GTP ----

    def _egtp_gathered(self, forward: bool) -> tuple[list, list]:
        """GTP's gathered full MXFP8 weights of every local expert, (fc1, fc2): rowwise for the forward (consumed
        fc1 then fc2, as TE's MLP does), columnwise for the backward (fc2 then fc1). Each consume prefetches the
        same role of the neighbouring MoE layer on GTP's grouped-expert chain."""
        fc1_leader, fc2_leader = self._gtp_leaders
        if forward:
            fc1 = _as_list(fc1_leader.materialize_group_for_forward())
            fc2 = _as_list(fc2_leader.materialize_group_for_forward())
        else:
            fc2 = _as_list(fc2_leader.materialize_group_for_backward())
            fc1 = _as_list(fc1_leader.materialize_group_for_backward())
        i2, h, i = 2 * self.intermediate_size, self.hidden_size, self.intermediate_size
        for name, gathered, shape in (("fc1", fc1, (i2, h)), ("fc2", fc2, (h, i))):
            if len(gathered) != self.num_local_experts:
                raise RuntimeError(
                    f"CGG expert GTP: {name} gathered {len(gathered)} experts, expected {self.num_local_experts}"
                )
            for e, w in enumerate(gathered):
                if tuple(w.shape) != shape:
                    raise RuntimeError(
                        f"CGG expert GTP: gathered {name} expert {e} is {tuple(w.shape)}, expected {shape} "
                        "(GTP padding is not supported: the shard rows must divide evenly)"
                    )
        return fc1, fc2

    @torch.no_grad()
    def refresh_weights_egtp_forward(self, driver) -> None:
        """Expert GTP, every forward: the forward's operands from GTP's gathered rowwise weights."""
        fc1, fc2 = self._egtp_gathered(forward=True)
        weights = driver.layers[self.layer_index].weights
        weights.set_fc2_codes(self._refresh_rowwise(weights, fc1, fc2))
        if os.environ.get("CGG_HOOK_CHECK_WEIGHTS") == "1" and getattr(self, "_weights_checked", 0) < 2:
            self._check_weights_egtp(weights, fc1, fc2, forward=True)

    @torch.no_grad()
    def refresh_weights_egtp_backward(self, driver) -> None:
        """Expert GTP, every backward: the backward's operands from GTP's gathered columnwise weights."""
        fc1, fc2 = self._egtp_gathered(forward=False)
        weights = driver.layers[self.layer_index].weights
        weights.set_fc1_t_codes(self._refresh_columnwise(weights, fc1, fc2))
        if os.environ.get("CGG_HOOK_CHECK_WEIGHTS") == "1" and getattr(self, "_weights_checked", 0) < 2:
            self._check_weights_egtp(weights, fc1, fc2, forward=False)
            self._weights_checked = getattr(self, "_weights_checked", 0) + 1

    def egtp_wgrad_buffers(self) -> tuple[list, list]:
        """Full-size wgrad scratch per local expert (fc1, fc2), from GTP's wgrad pool, for one backward: the driver
        writes that backward's dW into it and finalize_group_grads reduce-scatters it into the shard main_grad
        (recycling it once the collective has read it). FP32 whatever main_grad's dtype (a BF16 main_grad then rounds
        once, at the reduce-scatter's add), except BF16 in wgrad mode 'overwrite_bf16'. The overwrite modes store
        every element (zeros for an expert without rows), so the scratch is handed over as is; 'accumulate'
        reduce-adds, so it is zeroed first."""
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import _wgrad_pool_get

        dtype = torch.bfloat16 if self.wgrad_mode == "overwrite_bf16" else torch.float32
        buffers = []
        for leader in self._gtp_leaders:
            group = []
            for w in leader._weights:
                if getattr(w, "_wgrad_accum_buf", None) is not None:
                    # GTP's cross-backward accumulation window (output layer only) would hand back a buffer that
                    # already holds a sum: neither mode may write over it or zero it.
                    raise RuntimeError(f"CGG expert GTP: {w._debug_name} is inside a GTP wgrad accumulation window")
                if w.main_grad.dtype == dtype:
                    buf = w.get_wgrad_tensor()
                else:
                    buf = _wgrad_pool_get(tuple(w._unsharded_shape), dtype, w.device)
                if buf.dtype != dtype or tuple(buf.shape) != tuple(w._unsharded_shape):
                    raise RuntimeError(
                        f"CGG expert GTP: wgrad scratch {tuple(buf.shape)} {buf.dtype} for "
                        f"{w._debug_name}, expected {dtype} {tuple(w._unsharded_shape)}"
                    )
                group.append(buf)
            buffers.append(group)
        if self.wgrad_mode == "accumulate":
            torch._foreach_zero_(buffers[0] + buffers[1])
        return buffers[0], buffers[1]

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

    @torch.no_grad()
    def _check_weights_egtp(self, weights, fc1, fc2, forward: bool) -> None:
        """Diagnostic (CGG_HOOK_CHECK_WEIGHTS=1) under expert GTP, expert 0: this rank's rows of the gathered weight
        equal its own shard (the gather is a byte concatenation: exact), the driver's operands (copies or in-place
        codes at the table's address, with its atoms) dequantize to the gathered weight, and the backward's
        columnwise operands match the forward's rowwise dequantization (1e-5, as _check_weights)."""
        from mxfp8_rubin import dequantize_mxfp8_rows

        i2, h, i = 2 * self.intermediate_size, self.hidden_size, self.intermediate_size
        rel = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-30))
        codes = lambda t, name, rows, cols: _te_attr(t, name).view(weights.fc1.dtype).view(rows, cols)
        checks = {}
        if forward:
            table = weights.fc2_codes_table.tolist()
            tables_match = table == [_te_attr(w, "rowwise_data").data_ptr() for w in fc2]
            w1 = dequantize_mxfp8_rows(codes(fc1[0], "rowwise_data", i2, h),
                                       _te_attr(fc1[0], "_rowwise_scale_inv").view(i2, h // 32)).float()
            w2 = dequantize_mxfp8_rows(codes(fc2[0], "rowwise_data", h, i),
                                       _te_attr(fc2[0], "_rowwise_scale_inv").view(h, i // 32)).float()
            self._egtp_check_reference = (w1, w2)
            rank = self._gtp_leaders[0].group.rank()
            for name, full, param in (("fc1", w1, self.routed_fc1_parameters[0]),
                                      ("fc2", w2, self.routed_fc2_parameters[0])):
                rows = param.shape[0]
                checks[f"{name} own shard rows"] = rel(full[rank * rows:(rank + 1) * rows],
                                                       param.dequantize().float())
            checks["fc1 rowwise copy"] = rel(dequantize_mxfp8_rows(
                weights.fc1[:i2], _unswizzle(weights.fc1_atoms[:i2 * h // 32], i2, h // 32)), w1)
            checks["fc2 rowwise in place"] = rel(dequantize_mxfp8_rows(
                codes(fc2[0], "rowwise_data", h, i), _unswizzle(weights.fc2_atoms[:h * i // 32], h, i // 32)), w2)
            # Copies and in-place codes go through the same dequantization as the gathered weight: exactly equal.
            # The shard reference is TE's own dequantize of this rank's parameter.
            ok = tables_match and all(
                v < 1e-6 if k.endswith("own shard rows") else v == 0.0 for k, v in checks.items()
            )
        else:
            table = weights.fc1_t_codes_table.tolist()
            tables_match = table == [_te_attr(w, "columnwise_data").data_ptr() for w in fc1]
            w1, w2 = self._egtp_check_reference
            self._egtp_check_reference = None
            checks["fc1 columnwise in place"] = rel(dequantize_mxfp8_rows(
                codes(fc1[0], "columnwise_data", i2, h).t().contiguous(),
                _unswizzle(weights.fc1_t_atoms[:h * i2 // 32], h, i2 // 32)).t(), w1)
            checks["fc2 columnwise^T copy"] = rel(dequantize_mxfp8_rows(weights.fc2_t[:i], _unswizzle(
                weights.fc2_t_atoms[:i * h // 32], i, h // 32)).t(), w2)
            ok = all(v < 1e-5 for v in checks.values()) and tables_match
        print(f"CGG_HOOK_CHECK_WEIGHTS egtp {'fwd' if forward else 'bwd'} layer {self.layer_index} rank "
              f"{torch.distributed.get_rank()}: {'PASS' if ok else 'FAIL'} "
              + ", ".join(f"{k} {v:.2e}" for k, v in checks.items())
              + f", tables {'match' if tables_match else 'MISMATCH'}", flush=True)
        if not ok:
            raise RuntimeError(f"CGG expert-GTP weights do not match GTP's gathered weights: {checks}")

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
        capturing = self.chunk_graphs and torch.cuda.is_current_stream_capturing()
        if self.chunk_graphs and not capturing:
            from megatron.core.transformer.cuda_graphs import is_graph_capturing

            if is_graph_capturing():
                # TE's eager warm-up of a block (constant sample inputs): route balanced (module docstring).
                top_experts = self._balanced_route(top_experts)
        if self.egtp:
            self.refresh_weights_egtp_forward(driver)
        elif capturing:
            # The capture records the refresh only with cgg_chunk_refresh='capture'; with 'replay' the step's first
            # replay refreshes eagerly (chunk_graph_pre_replay).
            if self.chunk_refresh == "capture":
                self.refresh_weights(driver, force=True)
        else:
            self.refresh_weights(driver)
        # A forward that autograd will differentiate holds a routing slot until its backward (the driver's handle and
        # layout of that slot carry its routing to the backward); a no-grad forward borrows a free slot.
        differentiated = torch.is_grad_enabled() and any(
            t.requires_grad for t in (x, router_weights, *self.autograd_routed_parameters)
        )
        slot = self._take_slot(hold=differentiated)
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
                    self, slot, x, router_weights, top_experts, *self.autograd_routed_parameters
                )
        except BaseException:
            if differentiated:
                self._release_slot(slot)
            raise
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
    def forward(ctx, module: CGGMegakernel, slot: int, x, router_weights, top_experts, *parameters):
        y = torch.empty_like(x)
        # saved_state='caller': this call's saved rows, saved through autograd (offloadable); else the driver's own.
        saved = _DRIVER.new_saved_state() if module.saved_state == "caller" else None
        extra = {} if saved is None else {"saved": saved}
        # Routing slot (pipeline parallelism): only a hook with CggMoE(inflight=) takes it; slot 0 is PP1's layer.
        if slot:
            extra["slot"] = slot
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
        ctx.slot = slot
        return y

    @staticmethod
    def backward(ctx, grad_output):
        module, slot = ctx.module, ctx.slot
        ctx.module = None
        # The slot is free again once this backward is enqueued (stream order protects the in-flight kernels: the
        # next forward on it runs behind this call on CGG's streams).
        try:
            return _CGGAutograd._backward(ctx, module, slot, grad_output)
        finally:
            module._release_slot(slot)

    @staticmethod
    def _backward(ctx, module, slot, grad_output):
        on_slot = {"slot": slot} if slot else {}
        if module.egtp:
            module.refresh_weights_egtp_backward(_DRIVER)
            fc1_wgrads, fc2_wgrads = module.egtp_wgrad_buffers()
            mode = {} if module.wgrad_mode == "accumulate" else {"mode": module.wgrad_mode}
            _DRIVER.update_main_grads(module.layer_index, fc1_wgrads, fc2_wgrads, **mode, **on_slot)
        else:
            fc1_grads = [_main_grad_buffer(p) for p in module.routed_fc1_parameters]
            fc2_grads = [_main_grad_buffer(p) for p in module.routed_fc2_parameters]
            if module.chunk_graphs and not torch.cuda.is_current_stream_capturing():
                # Bind every routing slot's tables eagerly: a capture may not write them (the driver raises).
                for other in range(getattr(_DRIVER, "inflight", 1)):
                    _DRIVER.set_main_grads(
                        module.layer_index, fc1_grads, fc2_grads, **({"slot": other} if other else {})
                    )
            _DRIVER.set_main_grads(module.layer_index, fc1_grads, fc2_grads, **on_slot)
        grad_output = grad_output.contiguous()
        d_x = torch.empty_like(grad_output)
        d_router_weights = torch.empty(
            (grad_output.shape[0], module.topk), dtype=torch.float32, device=grad_output.device
        )
        extra = {"saved": tuple(ctx.saved_tensors)} if module.saved_state == "caller" else {}
        _DRIVER.backward(
            module.layer_index,
            grad_output,
            dx_out=d_x,
            dweights_out=d_router_weights,
            **extra,
            **on_slot,
        )
        # Gradients for (module, slot, x, router_weights, top_experts, *parameters).
        if module.egtp:
            # GTP's reduce-scatter (async except at the chain head; a later layer's backward or the end-of-backward
            # fence adds it into main_grad and fires DDP's grad-ready). Same order as TE's MLP: fc2, then fc1.
            fc1_leader, fc2_leader = module._gtp_leaders
            fc2_grads = _as_list(fc2_leader.finalize_group_grads(fc2_wgrads))
            fc1_grads = _as_list(fc1_leader.finalize_group_grads(fc1_wgrads))
            return (None, None, d_x, d_router_weights, None, *fc1_grads, *fc2_grads)
        return (None, None, d_x, d_router_weights, None, *module.finish_routed_weight_gradients())
