# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
import os
from collections import defaultdict, deque
from contextlib import nullcontext
from typing import Any, Dict, NamedTuple, Optional, Tuple

import torch
from torch.autograd.graph import saved_tensors_hooks

from megatron.core.tensor_parallel.random import is_checkpoint_without_output_tensor

# CPU offload implementation for pipeline parallelism
DEBUG = False
DEBUG_RANK = 0

try:
    from nemo.lens.helpers import trace_fn as _otel_trace_fn
except ImportError:
    from megatron.core.telemetry.fallbacks import trace_fn as _otel_trace_fn

from megatron.core.pipeline_parallel.pinned_activation_buffer import PinnedActivationBuffer
from megatron.core.transformer.cuda_graphs import is_graph_capturing
from megatron.core.utils import nvtx_range_pop, nvtx_range_push

logger = logging.getLogger(__name__)


def debug_rank(message):
    """Print debug message for a specific rank when DEBUG is enabled."""
    # pylint: disable=bad-builtin
    if not DEBUG:
        return
    assert torch.distributed.is_initialized()
    if torch.distributed.get_rank() == DEBUG_RANK:
        print(message)


def _rank_or_zero() -> int:
    """Global rank, or 0 without an initialized process group."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _capturing_graph_task_id() -> Optional[int]:
    """Return the autograd GraphTask id of a backward pass being captured, if any.

    TE captures every callable's backward with its own ``autograd.backward()``, so one
    GraphTask belongs to exactly one CUDA graph capture.
    """
    if not is_graph_capturing() or not torch.cuda.is_current_stream_capturing():
        return None
    return torch._C._current_graph_task_id()


def _te_do_not_offload(tensor):
    """Return whether TE marked a tensor-like object as non-offloadable."""
    if getattr(tensor, "_TE_do_not_offload", False):
        return True
    if not hasattr(tensor, "get_data_tensors"):
        return False
    try:
        data_tensors = tensor.get_data_tensors()
    except Exception:  # pragma: no cover - best effort for third-party tensor wrappers
        return False
    return any(
        data_tensor is not None and getattr(data_tensor, "_TE_do_not_offload", False)
        for data_tensor in data_tensors
    )


def _covers_whole_storage(tensor: torch.Tensor) -> bool:
    """Return whether a contiguous tensor spans every byte of its underlying storage."""
    return (
        tensor.is_contiguous()
        and tensor.storage_offset() == 0
        and tensor.numel() * tensor.element_size() == tensor.untyped_storage().nbytes()
    )


def print_offload_summary_table(
    total_offload_bytes: Dict[str, int],
    local_duplicate_summary: Optional[Dict[str, Tuple[int, int]]] = None,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """
    Print offload bytes and warn about duplicate copies across participating ranks.

    Gathers both summaries in one object collective and reports them on group rank 0.
    The table has rows representing ranks and columns representing groups.

    The reported bytes are every byte copied to CPU, so a redundant copy of an
    already-offloaded storage is counted like any other copy.

    Args:
        total_offload_bytes: Dict mapping group names to offload bytes for this rank.
        local_duplicate_summary: Dict mapping group names to redundant-copy counts
            and bytes for this rank.
        process_group: Ranks participating in fine-grained activation offloading.
    """
    # pylint: disable=bad-builtin
    assert torch.distributed.is_initialized()
    rank = torch.distributed.get_rank(group=process_group)
    world_size = torch.distributed.get_world_size(group=process_group)

    local_summary = {
        "offload_bytes": dict(total_offload_bytes),
        "duplicate_summary": dict(local_duplicate_summary or {}),
    }
    all_summaries = [None] * world_size
    torch.distributed.all_gather_object(all_summaries, local_summary, group=process_group)

    if rank == 0:
        details = []
        for summary_rank, summary in enumerate(all_summaries):
            for name, (copy_count, duplicate_bytes) in sorted(summary["duplicate_summary"].items()):
                details.append(
                    f"rank {summary_rank}, {name}: {copy_count} redundant copies, "
                    f"{duplicate_bytes / (1024 * 1024):.2f} MB"
                )
        if details:
            logger.warning(
                "Fine-grained activation offloading is copying the same tensor storage to CPU "
                "more than once within an offload group, wasting host memory and PCIe bandwidth "
                f"({', '.join(details)}). Offloading proceeds with the duplicated copies."
            )

        all_group_names = sorted(
            {name for summary in all_summaries for name in summary["offload_bytes"]}
        )
        all_bytes_list = [
            [summary["offload_bytes"].get(name, 0) for name in all_group_names]
            for summary in all_summaries
        ]

        # Calculate column widths
        col_width = max(12, max((len(name) for name in all_group_names), default=8) + 2)
        rank_col_width = max(6, len(f"Rank {world_size - 1}") + 2)

        # Build header
        header = "Rank".ljust(rank_col_width)
        header += "".join(name.rjust(col_width) for name in all_group_names)
        header += "Total".rjust(col_width)
        separator = "-" * len(header)

        print("\n" + "=" * len(header))
        print("Activation Offload Summary (MB)".center(len(header)))
        print("=" * len(header))
        print(header)
        print(separator)

        # Build rows for each rank
        grand_total = 0
        col_totals = [0] * len(all_group_names)
        for r in range(world_size):
            row_bytes = all_bytes_list[r]
            row_total = sum(row_bytes)
            grand_total += row_total
            for i, b in enumerate(row_bytes):
                col_totals[i] += b
            row_str = f"Rank {r}".ljust(rank_col_width)
            for b in row_bytes:
                row_str += f"{b / (1024 * 1024):.2f}".rjust(col_width)
            row_str += f"{row_total / (1024 * 1024):.2f}".rjust(col_width)
            print(row_str)

        # Print totals row
        print(separator)
        totals_row = "Total".ljust(rank_col_width)
        for ct in col_totals:
            totals_row += f"{ct / (1024 * 1024):.2f}".rjust(col_width)
        totals_row += f"{grand_total / (1024 * 1024):.2f}".rjust(col_width)
        print(totals_row)
        print("=" * len(header) + "\n")

    torch.distributed.barrier(group=process_group)


def _is_weight_for_offload(tensor) -> bool:
    """Weights are never activations, whatever object the saved-tensor hook receives.

    Autograd hands the pack hook an alias of a saved parameter, not the Parameter object, so
    Python-level markers (and isinstance(torch.nn.Parameter)) are lost; a distributed weight's
    tensor subclass still reports ``is_distributed_weight`` (TE DistributedWeight protocol, e.g.
    GTP_MXFP8Tensor).
    """
    return (
        isinstance(tensor, torch.nn.Parameter)
        or bool(getattr(tensor, "_is_param", False))
        or bool(getattr(tensor, "is_gtp_weight_remat", False))
        or bool(getattr(tensor, "is_distributed_weight", False))
    )


def _attn_offload_v2_enabled() -> bool:
    """Whether DSV4_ATTN_OFFLOAD_V2=1 selects storage-aware group offloads.

    Each offloaded group then copies a storage that several of its saved tensors share once,
    and keeps on GPU (without copying) the storages held outside it: registered region inputs,
    weights, and storages pinned by tensors the group itself keeps resident.
    """
    return os.environ.get("DSV4_ATTN_OFFLOAD_V2", "0") == "1"


def _offload_debug_level() -> int:
    """DSV4_OFFLOAD_DEBUG: 1 logs a per-group-name summary once, after the first steady
    iteration, on rank 0; 2 also lists every group of the first chunk."""
    try:
        return int(os.environ.get("DSV4_OFFLOAD_DEBUG", "0"))
    except ValueError:
        return 0


def _attn_offload_defer_requested() -> bool:
    """Whether DSV4_ATTN_OFFLOAD_DEFER=1 asks to defer captured group copies.

    A group committed inside a Transformer Engine graph forward capture then issues its D2H
    copy at the start of the next offload-bearing graph capture (the next layer's attention
    graph) instead of at its own commit, so the copy overlaps that graph's compute instead of
    extending its own graph. Effective only together with DSV4_ATTN_OFFLOAD_V2=1.
    """
    return os.environ.get("DSV4_ATTN_OFFLOAD_DEFER", "0") == "1"


def _attn_reload_ahead_depth() -> int:
    """DSV4_ATTN_RELOAD_AHEAD=<k>: how many earlier graph captures a backward graph reloads.

    0 (default) keeps the start-marker reloads. With k >= 1, the backward graph of a captured
    unit (one TE graph forward capture) issues, at its very start, the reloads of its own unit
    (if not yet reloaded) and of the next k captured units its chunk will consume.
    """
    value = os.environ.get("DSV4_ATTN_RELOAD_AHEAD", "0").strip() or "0"
    try:
        depth = int(value)
    except ValueError as error:
        raise ValueError(
            f"DSV4_ATTN_RELOAD_AHEAD must be a non-negative integer: {value!r}"
        ) from error
    if depth < 0:
        raise ValueError(f"DSV4_ATTN_RELOAD_AHEAD must be a non-negative integer: {value!r}")
    return depth


def _nonnegative_int_env(name: str) -> int:
    value = os.environ.get(name, "0").strip() or "0"
    try:
        number = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a non-negative integer: {value!r}") from error
    if number < 0:
        raise ValueError(f"{name} must be a non-negative integer: {value!r}")
    return number


def _attn_offload_defer_to_backward() -> int:
    """DSV4_ATTN_OFFLOAD_DEFER_TO_BACKWARD=<k> (with DSV4_ATTN_OFFLOAD_DEFER): keep up to k
    deferred captured copies pending across forward captures for the next backward captures.

    Without it, the next offload-bearing forward capture issues the previous one's deferred
    copies at its start and joins them at its tail. A forward attention graph computes for
    ~0.9 ms but copies ~0.7 GB (~1.9 ms, queued behind the eager cgg_moe copy), so its tail
    holds the in-order graph stream and the next attention graph waits (profile 191377). With
    k >= 1, a copy whose chunk's backward is not the next one stays pending (at most k, the
    oldest are issued by forward captures as before), and each backward capture issues up to
    DSV4_ATTN_OFFLOAD_BWD_FLUSH (default 1) of them, oldest first, under its longer compute
    (~2.4 ms). Pending activations stay on GPU until issued (at most k groups).
    """
    return _nonnegative_int_env("DSV4_ATTN_OFFLOAD_DEFER_TO_BACKWARD")


def _attn_offload_backward_flush_budget() -> int:
    """DSV4_ATTN_OFFLOAD_BWD_FLUSH=<m>: backward-deferred copies one backward capture issues."""
    value = os.environ.get("DSV4_ATTN_OFFLOAD_BWD_FLUSH", "").strip()
    return _nonnegative_int_env("DSV4_ATTN_OFFLOAD_BWD_FLUSH") if value else 1


def _offload_precise_reload_enabled() -> bool:
    """Whether DSV4_OFFLOAD_PRECISE_RELOAD=1 orders captured reloads per group.

    A backward capture that issues deferred D2H copies (DSV4_ATTN_OFFLOAD_DEFER) then no longer
    makes its whole H2D stream wait for them: a reload in that capture waits only for the D2H
    event of the group it reloads, when that group's copy was issued in the same capture, and
    the capture joins the D2H stream at its tail instead. The deferred copies are still issued
    before the capture's own reloads (a reload returns its pinned host buffer to the pool, and a
    copy issued after it in the same capture could be handed that buffer while the reload still
    reads it).
    """
    return os.environ.get("DSV4_OFFLOAD_PRECISE_RELOAD", "0") == "1"


def _offload_cross_chunk_prefetch_enabled() -> bool:
    """Whether DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH=1 prefetches the next backward chunk.

    With DSV4_ATTN_RELOAD_AHEAD >= 1, the backward graph of a chunk's first captured unit (the
    chunk's last attention backward graph) also reloads the last captured unit of the next
    backward chunk, which that chunk's first attention backward graph consumes. Only used when
    every graph slot replays exactly once per iteration in capture order
    (``PipelineOffloadManager.set_graph_schedule_info``); otherwise it falls back to off.
    """
    return os.environ.get("DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH", "0") == "1"


def _offload_separate_streams_enabled() -> bool:
    """Whether DSV4_OFFLOAD_SEPARATE_STREAMS=1 gives captured copies their own streams.

    Copies issued while the current stream is capturing (TE graph attention offload) then use a
    D2H/H2D stream pair distinct from the one eager copies (e.g. eager MoE offload) use.
    """
    return os.environ.get("DSV4_OFFLOAD_SEPARATE_STREAMS", "0") == "1"


def _offload_eager_d2h_after_graph_enabled() -> bool:
    """Whether DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH=1 queues eager copies behind graph copies.

    In a replayed forward, an eager group commit (e.g. cgg_moe) that has another group after it
    in its chunk holds its D2H copy until the next offload-bearing TE graph replay has been
    launched (the next layer's attention graph, which issues the previous attention group's
    deferred copy at its start), and then forks it from the caller stream, which that replay
    orders after the graph's compute. The attention copy, which the graph's tail (and so the
    next offload-bearing graph) waits for, then no longer queues behind the eager copy on the
    single D2H copy queue; the eager copy overlaps the next eager compute instead.
    Cost: the held group (and its force-released tensors) stays on GPU across that graph, so
    peak memory can grow by one eager group.
    """
    return os.environ.get("DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH", "0") == "1"


def _offload_graph_pinned_reserve_enabled() -> bool:
    """Whether DSV4_OFFLOAD_GRAPH_PINNED_RESERVE=1 keeps captured pinned buffers out of eager use.

    A copy captured into a CUDA graph writes (D2H) or reads (H2D) the pinned host buffer the
    shared ``OffloadTensorPool`` handed it at capture time, on every replay. The pool's reset
    after capture returns every buffer to the free lists, so an eager offload of the same pool
    key (shape and dtype; with DSV4_ATTN_OFFLOAD_V2 the byte size of a storage span), e.g. an
    eager cgg_moe group next to captured attention groups, can be handed a buffer a graph also
    uses, and the two overwrite each other. With the switch, a buffer handed out during a
    capture is owned by the graphs from then on: uncaptured allocations skip it (and create a
    new buffer when no other is free). Captures still reuse buffers among themselves, as before.
    """
    return os.environ.get("DSV4_OFFLOAD_GRAPH_PINNED_RESERVE", "0") == "1"


def _pool_allocation_is_captured() -> bool:
    """Whether a pinned-pool allocation now belongs to a CUDA graph capture."""
    if is_graph_capturing():
        return True
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _select_copy_stream(eager_stream, graph_stream):
    """The copy stream for work enqueued now (DSV4_OFFLOAD_SEPARATE_STREAMS).

    ``graph_stream`` (None when the switch is off) while the current stream is capturing, else
    ``eager_stream``. The capture state is the same for every call inside one capture, so the
    forks, copies, events and joins of a capture all use one stream.
    """
    if graph_stream is not None and torch.cuda.is_current_stream_capturing():
        return graph_stream
    return eager_stream


def _in_backward_capture(graph_task_id: Optional[int]) -> bool:
    """Whether ``_capturing_graph_task_id()`` reported a backward pass under CUDA graph capture.

    Outside an autograd backward the current GraphTask id is -1.
    """
    return graph_task_id is not None and graph_task_id >= 0


# Shared-storage copies start at this absolute-address alignment, so the reloaded views keep
# the alignment they had in the original allocation (caching-allocator blocks are 512-aligned).
_SHARED_STORAGE_ALIGNMENT = 512


def _storage_keys(tensor) -> list:
    """``(device, data_ptr)`` of every CUDA storage behind ``tensor``.

    Storage pointers survive the detached aliases autograd hands the saved-tensor hooks, where
    Python-level markers are lost. A quantized wrapper reports the storages of its data tensors.
    Storage-less tensors and released (zero-pointer) storages report nothing.
    """
    if not isinstance(tensor, torch.Tensor):
        return []
    data_tensors = (tensor,)
    if type(tensor) is not torch.Tensor and hasattr(tensor, "get_data_tensors"):
        try:
            data_tensors = tuple(t for t in tensor.get_data_tensors() if t is not None)
        except Exception:  # pragma: no cover - best effort for third-party tensor wrappers
            pass
    keys = []
    for data_tensor in data_tensors:
        if not isinstance(data_tensor, torch.Tensor) or data_tensor.device.type != "cuda":
            continue
        try:
            ptr = data_tensor.untyped_storage().data_ptr()
        except Exception:  # storage-less tensor subclass
            continue
        if ptr:
            keys.append((data_tensor.device, ptr))
    return keys


class _SharedStorageBackup:
    """Host copy of a storage byte span that several saved tensors of one group alias."""

    __slots__ = ("device", "cpu_backup", "use_cpu_pool", "gpu_buffer", "pending_views")

    def __init__(self, device, cpu_backup, use_cpu_pool):
        self.device = device
        self.cpu_backup = cpu_backup
        self.use_cpu_pool = use_cpu_pool
        # Reloaded buffer, held only until every view of it has been handed out.
        self.gpu_buffer = None
        self.pending_views = 0


class _SharedStorageView(NamedTuple):
    """Offload state of a saved tensor that is a view of a ``_SharedStorageBackup``.

    It is a tuple like every other offload state, so ``isinstance(state, tuple)`` keeps
    meaning "offloaded". The view is rebuilt with the original size and stride at
    ``storage_offset`` elements into the reloaded span.
    """

    backup: _SharedStorageBackup
    dtype: torch.dtype
    size: torch.Size
    stride: Tuple[int, ...]
    storage_offset: int


class _HeldEagerOffload:
    """An eager group copy held by DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH (slotted, like
    ``_DeferredGroupOffload``: comparing it never compares the tensors it holds)."""

    __slots__ = ("chunk", "group", "forced_released_tensors")

    def __init__(self, chunk, group, forced_released_tensors):
        self.chunk = chunk
        self.group = group
        self.forced_released_tensors = forced_released_tensors


class _DeferredGroupOffload:
    """A captured group commit whose D2H copy waits for the next offload-bearing capture
    (DSV4_ATTN_OFFLOAD_DEFER=1).

    Holds the force-released tensors that share storage with the group (they are released after
    the copy is issued) and, for DSV4_OFFLOAD_DEBUG, the bytes released at the commit itself.
    A plain slotted class: comparing it never compares the tensors it holds.
    """

    __slots__ = ("chunk", "group", "forced_released_tensors", "released_bytes", "to_backward")

    def __init__(self, chunk, group, forced_released_tensors, released_bytes, to_backward=False):
        self.chunk = chunk
        self.group = group
        self.forced_released_tensors = forced_released_tensors
        self.released_bytes = released_bytes
        # DSV4_ATTN_OFFLOAD_DEFER_TO_BACKWARD: may stay pending for a backward capture.
        self.to_backward = to_backward


class OffloadTensorPool:
    """
    Memory pool for efficient allocation and deallocation of tensors.

    Features:
    - Supports multiple tensor shapes and dtypes, each with its own pool by default
    - Dynamic allocation: tensors are created on-demand during allocation
    - Efficient reuse: freed tensors are returned to the pool for reuse
    - Uses queue-based management for O(1) allocation and deallocation
    - Optional fixed pinned backing storage supports reuse across shapes and dtypes

    Example:
        pool = OffloadTensorPool(device='cuda:0')
        tensor = pool.allocate((128, 512), dtype=torch.float32)
        # ... use tensor ...
        pool.free(tensor)
    """

    def __init__(
        self, device: str = "cuda", pin_memory: bool = False, capacity_bytes: int = 0
    ) -> None:
        """
        Initialize offload tensor pool.

        Args:
            device: Device, default 'cuda'
            pin_memory: Whether to use pinned memory (mainly for CPU tensors)
            capacity_bytes: Fixed pinned capacity; zero selects the shape/dtype cache.
        """
        self.device = torch.device(device)
        self.pin_memory = pin_memory
        self._fixed_buffer: PinnedActivationBuffer | None = None

        # Maintain a separate pool for each (shape, dtype) combination
        # Structure: {(shape, dtype): {'free': deque, 'all': list, 'allocated_count': int}}
        self._pools: Dict[Tuple, Dict[str, Any]] = {}

        # Statistics
        self._stats = {
            'total_allocated': 0,  # Total number of tensors ever allocated
            'current_in_use': 0,  # Number of tensors currently in use
            'allocation_requests': 0,  # Number of allocation requests
            'free_requests': 0,  # Number of free requests
            'pool_hits': 0,  # Number of times a tensor was reused from pool
            'pool_misses': 0,  # Number of times a new tensor was created
            # Uncaptured allocations that were (or, with the reserve off, would have been)
            # handed a buffer a captured graph uses (DSV4_OFFLOAD_GRAPH_PINNED_RESERVE).
            'graph_owned_conflicts': 0,
        }
        # ids of buffers handed out during a CUDA graph capture (graph-owned).
        self._graph_owned = set()
        self._reserve_graph_owned = _offload_graph_pinned_reserve_enabled()

        if capacity_bytes:
            self.configure_fixed_buffer(capacity_bytes)

    def configure_fixed_buffer(self, capacity_bytes: int) -> None:
        """Select fixed pinned storage before the pool is first used.

        The manager configures its shared pool when the first model chunk supplies
        the offload configuration. Storage and events live as long as this pool.
        """
        if self.device.type != "cpu" or not self.pin_memory:
            raise ValueError("Fixed offload storage requires a pinned CPU pool")
        if self._fixed_buffer is not None or self._stats["allocation_requests"]:
            raise RuntimeError("Configure fixed offload storage only once, before allocations")
        self._fixed_buffer = PinnedActivationBuffer(capacity_bytes)
        self._stats["total_allocated"] = 1

    @property
    def uses_fixed_buffer(self) -> bool:
        """Whether this pool supports fixed-capacity reuse across tensor shapes."""
        return self._fixed_buffer is not None

    def _get_pool_key(self, shape: Tuple, dtype: torch.dtype) -> Tuple:
        """Generate a unique key for the pool based on shape and dtype."""
        return (shape, dtype)

    @staticmethod
    def _calculate_memory_size(shape: Tuple, dtype: torch.dtype) -> int:
        """Calculate memory size in bytes."""
        element_size = torch.tensor([], dtype=dtype).element_size()
        numel = 1
        for dim in shape:
            numel *= dim
        return numel * element_size

    def allocate(
        self,
        shape: Tuple,
        dtype: torch.dtype = torch.float32,
        *,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> torch.Tensor:
        """
        Allocate a tensor with the specified shape and dtype.

        Args:
            shape: Shape of the tensor
            dtype: Data type of the tensor, default torch.float32
            stream: Already-active copy stream, avoiding repeated stream lookup for fixed storage.

        Returns:
            Allocated tensor. With fixed storage, its first write must use the
            current CUDA stream so reuse waits precede that write.
        """
        self._stats['allocation_requests'] += 1

        if self._fixed_buffer is not None:
            tensor = self._fixed_buffer.allocate(shape, dtype, stream=stream)
            self._stats["current_in_use"] += 1
            # Fixed allocations always reuse the one preallocated backing tensor.
            self._stats["pool_hits"] += 1
            return tensor

        pool_key = self._get_pool_key(shape, dtype)

        # Create pool for this (shape, dtype) if it doesn't exist
        if pool_key not in self._pools:
            self._pools[pool_key] = {
                'free': deque(),  # Queue of available tensors
                'all': [],  # List of all tensors (for tracking)
                'allocated_count': 0,  # Number of allocated tensors
            }

        pool = self._pools[pool_key]

        captured = _pool_allocation_is_captured()
        tensor = None
        # Try to reuse a tensor from the pool
        if len(pool['free']) > 0 and (captured or not self._graph_owned):
            tensor = pool['free'].popleft()
        elif len(pool['free']) > 0:
            # Uncaptured: a graph-owned buffer is rewritten/read by every replay of its graph.
            index = next(
                (i for i, t in enumerate(pool['free']) if id(t) not in self._graph_owned), None
            )
            if index is None or index > 0:
                self._stats['graph_owned_conflicts'] += 1
                if self._stats['graph_owned_conflicts'] == 1:
                    # Printed: this module's logger warnings do not reach the training log.
                    print(
                        f"[DSV4_OFFLOAD] rank {_rank_or_zero()}: an uncaptured pinned "
                        f"allocation (shape={tuple(shape)}, dtype={dtype}) "
                        + (
                            "skipped a buffer a CUDA graph uses "
                            if self._reserve_graph_owned
                            else "was handed a buffer a CUDA graph also uses (copies can "
                            "overwrite each other; set DSV4_OFFLOAD_GRAPH_PINNED_RESERVE=1) "
                        )
                        + "(DSV4_OFFLOAD_GRAPH_PINNED_RESERVE)",
                        flush=True,
                    )
            if not self._reserve_graph_owned:
                tensor = pool['free'].popleft()
            elif index is not None:
                tensor = pool['free'][index]
                del pool['free'][index]
        if tensor is not None:
            self._stats['pool_hits'] += 1
            debug_rank(
                f"OffloadTensorPool.allocate: Reused tensor from pool, "
                f"shape={shape}, dtype={dtype}, "
                f"remaining in pool={len(pool['free'])}"
            )
        else:
            # Allocate a new tensor
            tensor = torch.empty(shape, dtype=dtype, device=self.device, pin_memory=self.pin_memory)
            pool['all'].append(tensor)
            self._stats['total_allocated'] += 1
            self._stats['pool_misses'] += 1

            memory_mb = self._calculate_memory_size(shape, dtype) / (1024**2)
            debug_rank(
                f"OffloadTensorPool.allocate: Created new tensor, "
                f"shape={shape}, dtype={dtype}, "
                f"memory={memory_mb:.2f} MB, "
                f"total_created={len(pool['all'])}"
            )

        if captured:
            self._graph_owned.add(id(tensor))
        pool['allocated_count'] += 1
        self._stats['current_in_use'] += 1

        return tensor

    def free(self, tensor: torch.Tensor, *, stream: Optional[torch.cuda.Stream] = None):
        """
        Return a tensor to the pool for reuse.

        For fixed storage, call on the stream that enqueued the final H2D read.
        The buffer records that reader and delays subsequent writes until it finishes.

        Args:
            tensor: Tensor to free
            stream: Already-active H2D stream; defaults to the current stream.

        Raises:
            ValueError: If tensor doesn't belong to this pool
        """
        self._stats['free_requests'] += 1

        if self._fixed_buffer is not None:
            self._fixed_buffer.release(tensor, stream=stream)
            self._stats["current_in_use"] -= 1
            return

        shape = tensor.shape
        dtype = tensor.dtype

        pool_key = self._get_pool_key(shape, dtype)

        if pool_key not in self._pools:
            raise ValueError(
                f"No pool exists for shape={shape}, dtype={dtype}. "
                f"Available pools: {list(self._pools.keys())}"
            )

        pool = self._pools[pool_key]

        # Verify tensor belongs to this pool (use identity check, not value comparison)
        tensor_found = any(tensor is t for t in pool['all'])
        if not tensor_found:
            raise ValueError(
                f"Attempting to free a tensor that doesn't belong to this pool "
                f"(shape={shape}, dtype={dtype})"
            )

        # Return tensor to the free queue
        pool['free'].append(tensor)
        pool['allocated_count'] -= 1
        self._stats['current_in_use'] -= 1

        debug_rank(
            f"OffloadTensorPool.free: shape={shape}, dtype={dtype}, "
            f"available in pool={len(pool['free'])}"
        )

    def get_pool_status(self, shape: Tuple = None, dtype: torch.dtype = None) -> Dict[str, Any]:
        """
        Get the status of the memory pool.

        Args:
            shape: If specified along with dtype, return status for that specific pool
            dtype: Data type (required if shape is specified)

        Returns:
            Dictionary containing status information
        """
        if self._fixed_buffer is not None:
            if shape is not None or dtype is not None:
                raise ValueError("Fixed offload storage has no per-shape pools")
            return {
                "global_stats": self._stats.copy(),
                "pools": {},
                "fixed_buffer": {
                    "capacity_bytes": self._fixed_buffer.capacity_bytes,
                    "live_bytes": self._fixed_buffer.live_bytes,
                    "peak_live_bytes": self._fixed_buffer.peak_live_bytes,
                    "graph_reserved_bytes": self._fixed_buffer.graph_reserved_bytes,
                },
            }
        if shape is not None:
            if dtype is None:
                raise ValueError("dtype must be specified when shape is provided")

            pool_key = self._get_pool_key(shape, dtype)

            if pool_key not in self._pools:
                raise ValueError(f"No pool exists for shape={shape}, dtype={dtype}")

            pool = self._pools[pool_key]
            total_count = len(pool['all'])

            return {
                'shape': shape,
                'dtype': dtype,
                'total_count': total_count,
                'allocated_count': pool['allocated_count'],
                'free_count': len(pool['free']),
                'utilization': (
                    pool['allocated_count'] / total_count * 100 if total_count > 0 else 0
                ),
            }
        else:
            # Return status for all pools
            status = {'global_stats': self._stats.copy(), 'pools': {}}

            for pool_key in self._pools:
                shape, dtype = pool_key
                status['pools'][pool_key] = self.get_pool_status(shape, dtype)

            return status

    def reset(self):
        """Reset cached tensors; fixed storage reclaims only fully released epochs."""
        if self._fixed_buffer is not None:
            # Manager resets must not discard outstanding backups or the events
            # protecting their H2D readers. The allocator advances epochs itself.
            return
        debug_rank("OffloadTensorPool: Resetting pool...")

        for pool_key, pool in self._pools.items():
            # Clear and refill the free queue
            pool['free'].clear()
            for tensor in pool['all']:
                pool['free'].append(tensor)
            pool['allocated_count'] = 0

        self._stats['current_in_use'] = 0
        debug_rank("OffloadTensorPool: Reset complete")

    def clear(self):
        """Clear cached tensors; fixed storage stays alive for captured graph reuse."""
        if self._fixed_buffer is not None:
            # Even an idle buffer can be referenced by a captured graph. Keep its
            # backing allocation and external events for the pool's lifetime.
            return
        debug_rank("OffloadTensorPool: Clearing pool...")

        for pool_key, pool in self._pools.items():
            # Clear all references, allowing PyTorch GC to reclaim memory
            pool['free'].clear()
            pool['all'].clear()

        self._pools.clear()
        self._graph_owned = set()
        self._stats['current_in_use'] = 0

        # Trigger GPU cache cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        debug_rank("OffloadTensorPool: Clear complete")

    def __del__(self):
        """Destructor to ensure resources are released."""
        self.clear()


class OffloadTensorGroup:
    """
    A group of tensors to be offloaded together.
    """

    def __init__(self, name):
        self._name = name
        self._tensors = {}
        self._offload_event = torch.cuda.Event()
        self._reload_event = torch.cuda.Event()
        # GraphTask that captured the latest reload event, or None when it was recorded
        # eagerly. A captured event can only be awaited by the same capture.
        self._reload_graph_task_id = None
        # DSV4_OFFLOAD_PRECISE_RELOAD: backward GraphTask whose capture issued this group's
        # (deferred) D2H copy, or None. A reload captured in that same GraphTask must wait for
        # the group's offload event, which is recorded in that capture.
        self._offload_graph_task_id = None
        self.offload = True
        # Margin groups stay resident to provide compute time for the first reloads.
        self.is_offload_margin = False
        self.total_offload_bytes = 0
        self.total_tensor_count = 0
        self._offload_info_collected = False
        # Warmup-only bookkeeping for redundant copies within this group.
        self.duplicate_storage_tensor_count = 0
        self.duplicate_storage_bytes = 0
        # DSV4_ATTN_OFFLOAD_V2: storages held outside this group, recorded at each group start
        # (registered region inputs) and push (weights); the latest offload plan adds the
        # storages its resident tensors pin. Tensors on these storages are neither copied
        # nor force-released.
        self.external_storage_keys = set()
        self.resident_storage_keys = set()
        # DSV4_OFFLOAD_DEBUG: what the latest offload of this group did.
        self.debug_stats = None
        # DSV4_OFFLOAD_DEBUG: a deferred copy of the latest offload was cancelled (the group
        # stayed on GPU), and how its latest reload was issued ("ahead" or "marker").
        self.debug_deferral_cancelled = False
        self.debug_reload = None
        # DSV4_ATTN_OFFLOAD_DEFER / DSV4_ATTN_RELOAD_AHEAD: the TE graph forward capture (a
        # manager-wide increasing unit number) whose forward ran this group, or None when the
        # group ran eagerly or neither switch is set. Assigned at every group start.
        self.capture_unit = None
        # Using memory pool is for the compatibility with cuda graph.
        # Variable MoE shapes bypass the shape/dtype cache. ChunkOffloadHandler
        # overrides this when the pool has fixed byte storage for cross-shape reuse.
        if name in ("expert_fc1", "moe_act", "fused_group_mlp"):
            self.use_cpu_pool = False
        else:
            self.use_cpu_pool = True

    def push_tensor(self, tag, tensor):
        """Push a tensor to the group."""
        self._tensors[tag] = tensor

    def pop_tensor(self, tag):
        """Pop a tensor from the group."""
        return self._tensors.pop(tag)

    def record_offload_event(self, stream):
        """Record the offload event."""
        self._offload_event.record(stream)

    def wait_offload_event(self, stream):
        """Wait for the offload event."""
        stream.wait_event(self._offload_event)

    def record_reload_event(self, stream):
        """Record the reload event."""
        self._reload_event.record(stream)

    def wait_reload_event(self, stream):
        """Wait for the reload event."""
        stream.wait_event(self._reload_event)

    def update_offload_info(self, num_bytes: int):
        """Account for a candidate transfer without allocating a CPU backup."""
        self.total_offload_bytes += num_bytes
        self.total_tensor_count += 1

    def set_duplicate_storage_info(self, tensor_count, duplicate_bytes):
        """Set redundant-copy statistics calculated for this group."""
        self.duplicate_storage_tensor_count = tensor_count
        self.duplicate_storage_bytes = duplicate_bytes


class PipelineOffloadManager:
    """
    Singleton manager for coordinating activation offloading across pipeline stages.
    Manages chunk handlers, synchronizes GPU-CPU transfers,
    and handles virtual pipeline parallelism.
    """

    OFFLOAD_MGR = None
    # Set by the TE graph capture helper (class level: survives reset_instance). True when every
    # captured graph slot replays exactly once per iteration, in capture order, i.e. one slot per
    # microbatch; None (unknown) or False disables DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH. The
    # microbatch count the capture assumed (None: not checked at runtime).
    _graph_schedule_replays_capture_order = None
    _graph_schedule_num_microbatches = None

    @classmethod
    def set_graph_schedule_info(
        cls, replays_capture_order: bool, num_microbatches: Optional[int] = None
    ) -> None:
        """Record whether captured graphs replay once per iteration in capture order.

        DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH bakes a dependency between two different
        (chunk, microbatch) graphs into the capture: a graph reloads into a buffer that the next
        backward chunk's first graph reads. That holds only if every replay of the first graph
        is followed by the same second graph as at capture time.
        """
        cls._graph_schedule_replays_capture_order = bool(replays_capture_order)
        cls._graph_schedule_num_microbatches = num_microbatches

    @classmethod
    def get_instance(cls):
        """Get the singleton instance of PipelineOffloadManager."""
        if cls.OFFLOAD_MGR is None:
            cls.OFFLOAD_MGR = PipelineOffloadManager()
        return cls.OFFLOAD_MGR

    @classmethod
    def reset_instance(cls):
        """Reset the singleton instance of PipelineOffloadManager."""
        cls.OFFLOAD_MGR = None
        cls.OFFLOAD_MGR = PipelineOffloadManager()

    def __init__(self):
        """Initialize the manager with queues and dedicated CUDA streams."""
        # DSV4_OFFLOAD_HOST_TIMING=1: wrap the hook methods with host timers (before the
        # saved-tensor hooks below bind them); a no-op otherwise.
        from megatron.core.pipeline_parallel import offload_host_timing

        offload_host_timing.install(ChunkOffloadHandler, PipelineOffloadManager)
        # Queue to store chunk handlers for backward pass
        self._queue = deque()
        # Cache chunk handlers for each virtual pipeline stage
        self._stages = None
        # allocate streams and events for synchronization
        self._d2h_stream = torch.cuda.Stream()
        self._h2d_stream = torch.cuda.Stream()
        # Shared CPU tensor pool for all chunks to improve reuse efficiency
        self._cpu_tensor_pool = OffloadTensorPool(device="cpu", pin_memory=True)
        self._offload_buffer_size_gib = None

        # Whether the manager is in warmup phase.
        self._is_warmup = True
        # Whether eligible group commits should be queued until explicitly flushed.
        self.defer_group_commits = False
        # Cache OffloadChunkHandler objects for each virtual pipeline stage and each forward pass.
        self._cached_chunks_forward = []
        # Cache OffloadChunkHandler objects for each virtual pipeline stage and each backward pass.
        self._cached_chunks_backward = []
        # Index of the current backward chunk in the cached chunks backward.
        self._cached_chunks_index_backward = 0
        # Index of the current forward chunk in the cached chunks forward.
        self._cached_chunks_index_forward = 0

        self.do_offload = True

        # Do not offload the last X groups so that the reloading won't block the computing stream.
        self._offload_margin = 0
        # Sometimes we need to delay the offloading and launch it later.
        # The delayed offload groups are stored in a queue.
        self._delayed_offload_groups = []
        # DSV4_OFFLOAD_DEBUG: the per-group summary is logged once.
        self._debug_summary_logged = False
        # DSV4_ATTN_OFFLOAD_DEFER=1 (with DSV4_ATTN_OFFLOAD_V2=1): group copies committed in a TE
        # graph forward capture are issued by the next offload-bearing capture.
        self._defer_captured_offloads = (
            _attn_offload_defer_requested() and _attn_offload_v2_enabled()
        )
        if _attn_offload_defer_requested() and not self._defer_captured_offloads:
            logger.warning(
                "DSV4_ATTN_OFFLOAD_DEFER=1 requires DSV4_ATTN_OFFLOAD_V2=1; "
                "captured offload copies are not deferred."
            )
        # DSV4_ATTN_RELOAD_AHEAD=<k>: captured units a backward graph reloads at its start.
        self._reload_ahead = _attn_reload_ahead_depth()
        # TE graph forward captures that carry offload boundaries are numbered in capture order
        # (never reset, so numbers stay unique); the open capture's number, or None.
        self._graph_capture_unit_count = 0
        self._graph_capture_unit = None
        # Deferred captured group copies, in commit order (_DeferredGroupOffload).
        self._deferred_offloads = []
        # Capture unit -> the chunk handler whose groups that capture committed.
        self._unit_chunks = {}
        # Backward GraphTask whose reloads the reload-ahead boundary issued.
        self._reload_ahead_graph_task_id = None
        self._deferral_cancel_warned = False
        # DSV4_OFFLOAD_PRECISE_RELOAD / DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH /
        # DSV4_OFFLOAD_SEPARATE_STREAMS (all off by default).
        self._precise_reload = _offload_precise_reload_enabled()
        self._cross_chunk_prefetch = _offload_cross_chunk_prefetch_enabled()
        # Copy streams used while the current stream is capturing (None: the eager pair).
        self._graph_d2h_stream = None
        self._graph_h2d_stream = None
        if _offload_separate_streams_enabled():
            self._graph_d2h_stream = torch.cuda.Stream()
            self._graph_h2d_stream = torch.cuda.Stream()
        # DSV4_OFFLOAD_PRECISE_RELOAD / DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH: the backward capture
        # underway issued deferred D2H copies; its tail (TECudaGraphBackwardReloadSyncFunction)
        # records the backward D2H event over them and joins the D2H stream.
        self._backward_d2h_join_pending = False
        # DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH: warned that the graph schedule does not allow it;
        # a capture baked a cross-chunk prefetch (checked against the microbatch count).
        self._cross_chunk_prefetch_warned = False
        self._cross_chunk_prefetch_baked = False
        # DSV4_OFFLOAD_DEBUG: cross-chunk prefetches baked, and why the others were skipped.
        self._cross_chunk_prefetch_count = 0
        self._cross_chunk_prefetch_skips = defaultdict(int)
        # DSV4_OFFLOAD_PRECISE_RELOAD: groups tagged by the backward capture underway; their
        # tags are cleared when its tail joins the D2H stream (join_backward_d2h).
        self._precise_tagged_groups = []
        # DSV4_ATTN_OFFLOAD_DEFER_TO_BACKWARD / DSV4_ATTN_OFFLOAD_BWD_FLUSH, and how many
        # backward-deferred copies each backward GraphTask issued.
        self._defer_to_backward = (
            _attn_offload_defer_to_backward() if self._defer_captured_offloads else 0
        )
        self._backward_flush_budget = _attn_offload_backward_flush_budget()
        self._backward_flush_count = {}
        # DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH: held eager group copies (_HeldEagerOffload), and
        # whether an offload-bearing TE graph forward replay was launched yet.
        self._eager_d2h_after_graph = _offload_eager_d2h_after_graph_enabled()
        self._held_eager_offloads = []
        self._offload_graph_replay_seen = False
        self.reset()

        # Keep the hook context object around so each offload scope can enter/exit
        # the same autograd saved-tensor hooks without touching private torch APIs.
        self._saved_tensors_hooks = saved_tensors_hooks(
            self.on_save_for_backward, self.on_get_saved_tensor
        )

    @property
    def d2h_stream(self):
        """Get the device-to-host (GPU to CPU) transfer stream.

        With DSV4_OFFLOAD_SEPARATE_STREAMS=1, the captured-copy stream while the current stream
        is capturing. Every user of this stream inside one capture sees the same one.
        """
        return _select_copy_stream(self._d2h_stream, getattr(self, "_graph_d2h_stream", None))

    @property
    def h2d_stream(self):
        """Get the host-to-device (CPU to GPU) transfer stream (see ``d2h_stream``)."""
        return _select_copy_stream(self._h2d_stream, getattr(self, "_graph_h2d_stream", None))

    @property
    def backward_d2h_join_pending(self) -> bool:
        """This backward capture issued deferred D2H copies its tail must cover and join.

        Set only with DSV4_OFFLOAD_PRECISE_RELOAD or DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH.
        """
        return getattr(self, "_backward_d2h_join_pending", False)

    def join_backward_d2h(self, stream, event=None) -> bool:
        """Cover and join the D2H copies issued by this backward capture at its tail.

        Called by the backward-graph tail after the graph event and the H2D join, so the
        caller is released before the copies end while the graph itself still ends after them
        (the next graph on the in-order graph stream follows the copies). ``event`` (external)
        is recorded on the D2H stream first: a graph that replays on the caller stream, and may
        reuse the copied sources' pool memory, waits on it
        (``TECudaGraphOffloadingInterface.order_after_offload_graphs``). Returns whether
        anything was joined.
        """
        if not self.backward_d2h_join_pending:
            return False
        self._backward_d2h_join_pending = False
        d2h_stream = self.d2h_stream
        if event is not None:
            d2h_stream.record_event(event)
        stream.wait_stream(d2h_stream)
        self._clear_precise_tags()
        return True

    def _clear_precise_tags(self) -> None:
        """DSV4_OFFLOAD_PRECISE_RELOAD: forget the GraphTask tags of joined copies.

        A tag only says "this capture issued the group's copy and has not joined it yet". Once
        the capture's tail joined the D2H stream, the copy is ordered before the end of that
        graph, and every later offload-bearing graph (same in-order graph stream) starts after
        it, so a reload captured later needs no wait for it. A stale tag made every later
        capture that also issued deferred copies order its whole H2D stream after its D2H
        stream (``_order_captured_reload_after_offload``), undoing precise reload outside the
        warmup chunks.
        """
        for group in getattr(self, "_precise_tagged_groups", ()):
            group._offload_graph_task_id = None
        self._precise_tagged_groups = []

    @property
    def cpu_tensor_pool(self):
        """Get the shared CPU tensor pool."""
        return self._cpu_tensor_pool

    def push_offload_groups(self, group_hook, name, forced_released_tensors):
        """Push the offload groups to the delayed queue."""
        debug_rank(f"pushing offload groups to the delayed queue")
        # Store the group name because the delayed queue is flushed later,
        # after the original group-start site has already moved on.
        self._delayed_offload_groups.append((group_hook, name, forced_released_tensors))

    def flush_delayed_groups(self):
        """Flush the delayed groups."""
        debug_rank("flushing delayed groups")
        # Preserve the original forward commit order; reload scheduling still
        # relies on the same group order discovered during warmup.
        for group_hook, name, forced_released_tensors in self._delayed_offload_groups:
            group_hook(name, forced_released_tensors)
        self._delayed_offload_groups = []

    def reset(self, process_group: Optional[torch.distributed.ProcessGroup] = None):
        """Reset manager state for a new training iteration."""
        from megatron.core.pipeline_parallel import offload_host_timing

        offload_host_timing.on_reset(_rank_or_zero())
        # A reset that starts after warmup ends a steady (post-warmup) pass.
        steady_pass_done = not self._is_warmup
        if steady_pass_done and not self._debug_summary_logged and _offload_debug_level() > 0:
            self._debug_summary_logged = self._log_debug_summary()
        if self._deferred_offloads:
            # No later capture issued these copies; the groups stay on GPU, which is correct
            # (their backward reads the GPU tensors) but saves no memory.
            self._cancel_deferred_offloads(self._deferred_offloads, "the offload manager reset")
            self._deferred_offloads = []
        self._graph_capture_unit = None
        self._unit_chunks = {}
        self._reload_ahead_graph_task_id = None
        self._backward_d2h_join_pending = False
        self._clear_precise_tags()
        if getattr(self, "_held_eager_offloads", None):
            # Unreachable in a normal pass (a backward hook settles them); keep them on GPU.
            self._cancel_held_eager_offloads(self._held_eager_offloads)
            self._held_eager_offloads = []
        self._inside_context = False
        self._cur_forward_chunk = None
        self._cur_backward_chunk = None
        # Reset CPU tensor pool to reuse all CPU tensors for next iteration
        if hasattr(self, '_cpu_tensor_pool'):
            self._cpu_tensor_pool.reset()

        # Call post_warmup_callback after warmup to collect the offload information.
        if self._is_warmup and len(self._cached_chunks_forward) > 0:
            self.post_warmup_callback(process_group=process_group)
        self._cached_chunks_index_backward = 0
        self._cached_chunks_index_forward = 0

        for chunk in self._cached_chunks_forward:
            chunk.reset()
        self._delayed_offload_groups = []

    @property
    def offload_summary_bytes(self) -> Dict[str, int]:
        """Offload summary bytes per group collected after warmup."""
        return self._offload_summary_bytes

    @property
    def offload_summary_total_bytes(self) -> int:
        """Total offloaded bytes collected after warmup."""
        return self._offload_summary_total_bytes

    @property
    def offload_summary_duplicate_bytes(self) -> Dict[str, int]:
        """Redundant bytes per group inside ``offload_summary_bytes``.

        Bytes of a storage copied to CPU more than once within one group (two
        autograd aliases of the same tensor, or overlapping whole-storage views).
        They are still transferred, but free GPU memory only once, so
        ``offload_summary_bytes[name] - offload_summary_duplicate_bytes.get(name, 0)``
        is the per-group GPU saving. Only groups with duplicates are listed.
        """
        return self._offload_summary_duplicate_bytes

    def _log_debug_summary(self) -> bool:
        """DSV4_OFFLOAD_DEBUG: on rank 0, log what the latest offload of each group did.

        Returns False, so the next reset retries, until a group has been offloaded after
        warmup. A group inside a CUDA graph reports its capture, which every replay repeats.
        """

        # pylint: disable=bad-builtin
        def offloaded_after_warmup(group):
            return group.debug_stats is not None and group.debug_stats["steady"]

        records = [
            (chunk_index, group_index, group)
            for chunk_index, chunk in enumerate(self._cached_chunks_forward)
            for group_index, group in enumerate(chunk.offload_groups)
        ]
        if not any(offloaded_after_warmup(group) for _, _, group in records):
            return False
        pool_stats = getattr(self._cpu_tensor_pool, "_stats", {})
        if "graph_owned_conflicts" in pool_stats:
            reserve = getattr(self._cpu_tensor_pool, "_reserve_graph_owned", False)
            print(
                f"[DSV4_OFFLOAD_DEBUG] rank {_rank_or_zero()}: pinned pool graph-owned buffers "
                f"{len(getattr(self._cpu_tensor_pool, '_graph_owned', ()))}, uncaptured "
                f"allocations that {'skipped' if reserve else 'took'} one: "
                f"{pool_stats['graph_owned_conflicts']} (DSV4_OFFLOAD_GRAPH_PINNED_RESERVE="
                f"{int(reserve)})",
                flush=True,
            )
        if self._cross_chunk_prefetch:
            # Every rank: the pipeline stages differ (the first backward chunk of a step and
            # the last stage's chunk order are not prefetched).
            skips = ", ".join(
                f"{reason} {count}"
                for reason, count in sorted(self._cross_chunk_prefetch_skips.items())
            )
            print(
                f"[DSV4_OFFLOAD_DEBUG] rank {_rank_or_zero()}: cross-chunk prefetches baked "
                f"{self._cross_chunk_prefetch_count} (DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH); "
                f"skipped: {skips or 'none'}",
                flush=True,
            )
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return True

        def mib(num_bytes):
            return f"{num_bytes / 2**20:.1f}"

        mode = "v2 (DSV4_ATTN_OFFLOAD_V2=1)" if _attn_offload_v2_enabled() else "v1"
        lines = [
            f"[DSV4_OFFLOAD_DEBUG] rank 0, offload {mode}, deferred captured copies "
            f"{'on' if self._defer_captured_offloads else 'off'} (DSV4_ATTN_OFFLOAD_DEFER), "
            f"reload ahead {self._reload_ahead} (DSV4_ATTN_RELOAD_AHEAD): latest post-warmup "
            "offload of every group instance, MiB (released = drop in CUDA allocated bytes "
            "across the offload; resident = groups the policy keeps on GPU, e.g. margin groups; "
            "deferred = copy issued by the next graph capture; deferral cancelled = deferred "
            "copy never issued, group kept on GPU; reloads ahead/marker = issued at the start "
            "of a backward graph / at a group's start marker)"
        ]
        stats_by_name = defaultdict(list)
        resident_by_name = defaultdict(int)
        cancelled_by_name = defaultdict(int)
        for _, _, group in records:
            if offloaded_after_warmup(group):
                stats_by_name[group._name].append(group.debug_stats)
            else:
                resident_by_name[group._name] += 1
                cancelled_by_name[group._name] += int(group.debug_deferral_cancelled)
        reloads_by_name = defaultdict(lambda: defaultdict(int))
        for _, _, group in records:
            if offloaded_after_warmup(group) and group.debug_reload is not None:
                reloads_by_name[group._name][group.debug_reload] += 1
        for name, stats in sorted(stats_by_name.items()):
            copied = [s["copied_bytes"] for s in stats]
            released = [s["released_bytes"] for s in stats]
            reloads = reloads_by_name[name]
            lines.append(
                f"  {name}: instances={len(stats)} (captured {sum(s['captured'] for s in stats)},"
                f" deferred {sum(s.get('deferred', False) for s in stats)},"
                f" resident {resident_by_name[name]}, deferral cancelled "
                f"{cancelled_by_name[name]})"
                f" copied_d2h={mib(sum(copied))} (per instance {mib(min(copied))}"
                f"..{mib(max(copied))}) released={mib(sum(released))} (per instance "
                f"{mib(min(released))}..{mib(max(released))}) dedup_storages="
                f"{sum(s['dedup_storages'] for s in stats)} (copies avoided "
                f"{mib(sum(s['dedup_saved_bytes'] for s in stats))}) skipped_external="
                f"{sum(s['skipped_tensors'] for s in stats)} tensors "
                f"({mib(sum(s['skipped_bytes'] for s in stats))} not copied) reloads "
                f"ahead/marker={reloads['ahead']}/{reloads['marker']}"
            )
        if _offload_debug_level() > 1:
            for chunk_index, group_index, group in records:
                if chunk_index != 0:
                    continue
                if not offloaded_after_warmup(group):
                    state = "deferral cancelled" if group.debug_deferral_cancelled else "resident"
                    lines.append(f"    chunk 0 group {group_index} {group._name}: {state}")
                    continue
                s = group.debug_stats
                lines.append(
                    f"    chunk 0 group {group_index} {group._name}: copied_d2h "
                    f"{mib(s['copied_bytes'])} released {mib(s['released_bytes'])} "
                    f"dedup_storages {s['dedup_storages']} skipped_external "
                    f"{s['skipped_tensors']} ({mib(s['skipped_bytes'])})"
                    f"{' captured' if s['captured'] else ''}"
                    f"{' deferred' if s.get('deferred') else ''}"
                    f" unit {group.capture_unit} reload {group.debug_reload}"
                )
        print("\n".join(lines), flush=True)
        return True

    @property
    def reload_ahead_depth(self) -> int:
        """DSV4_ATTN_RELOAD_AHEAD: captured units a backward graph reloads at its start."""
        return self._reload_ahead

    def begin_graph_forward_capture(self) -> Optional[int]:
        """Open a TE graph forward capture whose callable carries offload boundaries.

        Called by the TE graph capture wrapper before the captured forward, only for callables
        that end their capture with ``TECudaGraphOffloadingInterface.forward_record`` (the D2H
        join). Numbers the capture and, with DSV4_ATTN_OFFLOAD_DEFER=1, issues the copies that
        earlier captures deferred: they become root nodes of this graph, overlapping its compute,
        and its closing D2H join covers them. Replay runs this graph after the deferring one on
        the same in-order graph stream, so the source activations are ready.

        Returns the capture unit, or None when neither DSV4_ATTN_OFFLOAD_DEFER nor
        DSV4_ATTN_RELOAD_AHEAD is set, offloading is disabled (TE warmup) or the stream is not
        capturing.
        """
        if not (self._defer_captured_offloads or self._reload_ahead):
            return None
        if not self.do_offload or not torch.cuda.is_current_stream_capturing():
            return None
        self._graph_capture_unit_count += 1
        self._graph_capture_unit = self._graph_capture_unit_count
        if self._deferred_offloads:
            entries, self._deferred_offloads = self._deferred_offloads, []
            keep = []
            if getattr(self, "_defer_to_backward", 0):
                # DSV4_ATTN_OFFLOAD_DEFER_TO_BACKWARD: the newest k backward-deferrable copies
                # stay pending for the next backward captures; all others are issued here.
                deferrable = [entry for entry in entries if entry.to_backward]
                keep = deferrable[-self._defer_to_backward :]
                entries = [entry for entry in entries if not any(entry is k for k in keep)]
            self._deferred_offloads = keep
            if entries:
                self._flush_deferred_offloads(entries, join_h2d=False)
        return self._graph_capture_unit

    def end_graph_forward_capture(self) -> None:
        """Close the capture opened by ``begin_graph_forward_capture`` (after its D2H join)."""
        self._graph_capture_unit = None

    def note_group_capture_unit(self, chunk, group) -> None:
        """Tag a group starting now with the open capture unit (None outside one)."""
        unit = self._graph_capture_unit
        if unit is not None and not torch.cuda.is_current_stream_capturing():
            unit = None
        group.capture_unit = unit
        if unit is not None:
            self._unit_chunks[unit] = chunk
            if not chunk._capture_units or chunk._capture_units[-1] != unit:
                chunk._capture_units.append(unit)

    def defers_group_offload(self, chunk, group) -> bool:
        """Whether DSV4_ATTN_OFFLOAD_DEFER=1 defers this group's copy to the next capture.

        Only groups started and committed inside the open registered capture are deferred;
        warmup and eager commits copy immediately.
        """
        return (
            self._defer_captured_offloads
            and self._graph_capture_unit is not None
            and group.capture_unit == self._graph_capture_unit
            and not chunk.is_warmup
            and torch.cuda.is_current_stream_capturing()
        )

    def defer_group_offload(self, chunk, group, forced_released_tensors) -> None:
        """Record a captured group commit; its copy is issued by the next capture.

        Force-released tensors that share no storage with this group or any group whose copy is
        still pending (nor with their registered external storages) are released now, exactly
        as an immediate commit would; the others are released after the copies are issued.
        """
        release_now, release_later = chunk.split_deferred_releases(
            [group] + [entry.group for entry in self._deferred_offloads], forced_released_tensors
        )
        released_bytes = 0
        if release_now:
            allocated_before = torch.cuda.memory_allocated() if chunk._debug_level else 0
            chunk.release_forced_tensors(group, release_now, check_resident=False)
            if chunk._debug_level:
                released_bytes = allocated_before - torch.cuda.memory_allocated()
        group.debug_deferral_cancelled = False
        # DSV4_ATTN_OFFLOAD_DEFER_TO_BACKWARD: not when this chunk's backward is the next one
        # (last pipeline stage): that backward would only cancel the copy.
        to_backward = bool(getattr(self, "_defer_to_backward", 0)) and (
            self.front_backward_chunk(group._name) is not chunk
        )
        self._deferred_offloads.append(
            _DeferredGroupOffload(chunk, group, release_later, released_bytes, to_backward)
        )
        debug_rank(f"deferring offload of group {group._name} (unit {group.capture_unit})")

    @torch.no_grad()
    def _flush_deferred_offloads(self, entries, *, join_h2d: bool) -> None:
        """Issue deferred copies on the D2H stream of the capture now underway, then release.

        ``join_h2d`` orders the H2D stream after the copies: a backward capture joins only the
        H2D stream at its tail (TECudaGraphBackwardReloadSyncFunction), and a reload of the same
        group in that capture must read the finished host copy. No host synchronization.
        With DSV4_OFFLOAD_PRECISE_RELOAD=1 a backward capture instead tags each group with its
        GraphTask (a reload of it in this capture waits on its D2H event) and joins the D2H
        stream at its tail, so unrelated reloads do not wait for these copies.

        Grad is disabled, as in the immediate path (FineGrainedOffloadingGroupCommitFunction
        forward): a forward capture runs with grad on, and a copy of a requires-grad activation
        into a pinned-buffer view would record CopySlices on the buffer's cached dtype view,
        keeping every captured forward autograd graph (and its ctx tensors) alive.
        """
        self.d2h_stream.wait_stream(torch.cuda.current_stream())
        # DSV4_OFFLOAD_PRECISE_RELOAD / DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH: a backward capture's
        # tail covers these copies with the backward D2H event and joins the D2H stream. With
        # precise reload, each group is also tagged with the capture that copies it, so a reload
        # in the same capture waits for that group's copy only.
        backward_task_id = None
        if join_h2d and (self._precise_reload or self._cross_chunk_prefetch):
            graph_task_id = _capturing_graph_task_id()
            if _in_backward_capture(graph_task_id):
                backward_task_id = graph_task_id
        precise_task_id = backward_task_id if self._precise_reload else None
        # Every copy first, then every release: a release must not free a storage that a
        # later entry's copy still reads.
        copies = []
        for entry in entries:
            debug = entry.chunk._debug_level
            allocated_before = torch.cuda.memory_allocated() if debug else 0
            stats = entry.chunk.bulk_offload_group(entry.group)
            if precise_task_id is not None:
                entry.group._offload_graph_task_id = precise_task_id
                self._precise_tagged_groups.append(entry.group)
            released = allocated_before - torch.cuda.memory_allocated() if debug else 0
            copies.append((entry, stats, released))
        for entry, stats, released in copies:
            debug = entry.chunk._debug_level
            allocated_before = torch.cuda.memory_allocated() if debug else 0
            entry.chunk.release_forced_tensors(entry.group, entry.forced_released_tensors)
            if debug:
                released += allocated_before - torch.cuda.memory_allocated()
                entry.chunk.record_offload_debug_stats(
                    entry.group, stats, entry.released_bytes + released, deferred=True
                )
        if backward_task_id is not None:
            # The backward tail records the backward D2H event and joins the D2H stream
            # (join_backward_d2h).
            self._backward_d2h_join_pending = True
        if join_h2d and precise_task_id is None:
            self.h2d_stream.wait_stream(self.d2h_stream)
        # Otherwise (precise reload) reloads of these groups in this capture wait on their own
        # D2H events (ChunkOffloadHandler._order_captured_reload_after_offload).

    def _cancel_deferred_offloads(self, entries, reason: str) -> None:
        """Keep the groups of deferred copies on GPU; they are reloaded as resident slots."""
        for entry in entries:
            entry.group.debug_deferral_cancelled = True
            entry.group.debug_stats = None
        if entries and not self._deferral_cancel_warned and reason != "backward":
            self._deferral_cancel_warned = True
            logger.warning(
                f"DSV4_ATTN_OFFLOAD_DEFER: {len(entries)} deferred offload copies were not issued "
                f"before {reason}; those groups stay on GPU."
            )

    def holds_eager_offload(self, chunk, group) -> bool:
        """Whether DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH holds this eager commit's copy.

        Only steady (post-warmup) commits outside any capture, once offload-bearing graphs
        replay, and only when ``chunk`` has another group after this one in its forward (so an
        attention graph follows in the same pass; the last group of a chunk copies at once).
        """
        return (
            getattr(self, "_eager_d2h_after_graph", False)
            and self._offload_graph_replay_seen
            and not chunk.is_warmup
            and not torch.cuda.is_current_stream_capturing()
            and chunk._offloaded_group_index < len(chunk.offload_groups)
        )

    def hold_eager_offload(self, chunk, group, forced_released_tensors) -> None:
        """Hold an eager group copy until the next offload-bearing graph replay (or hook)."""
        # At most one held copy, issued in commit order.
        self.flush_held_eager_offloads()
        self._held_eager_offloads.append(
            _HeldEagerOffload(chunk, group, list(forced_released_tensors))
        )

    def flush_held_eager_offloads(self, *, after_reloads: bool = False) -> None:
        """Issue the held eager copies, forked from the current stream.

        The current stream follows the copy sources' producers (they were committed on it
        earlier), and after an offload-bearing graph replay it also follows that graph's compute
        (``cuda_graph_event``), so the copy cannot start before the graph's own copies were
        launched. Never inside a capture (an eager copy must not be recorded into a graph).
        """
        if not getattr(self, "_held_eager_offloads", None):
            return
        if torch.cuda.is_current_stream_capturing():
            # Unreachable (nothing is held across a capture); never record an eager copy.
            entries, self._held_eager_offloads = self._held_eager_offloads, []
            self._cancel_held_eager_offloads(entries)
            return
        entries, self._held_eager_offloads = self._held_eager_offloads, []
        for entry in entries:
            entry.chunk.d2h_stream.wait_stream(torch.cuda.current_stream())
            if after_reloads:
                # Issued from a backward hook: a reload returns its pinned buffer to the pool
                # at issue time without a fence, so this copy may be handed a buffer an H2D
                # copy still reads; order it after every reload issued so far.
                entry.chunk.d2h_stream.wait_stream(entry.chunk.h2d_stream)
            entry.chunk.offload_and_release(entry.group, entry.forced_released_tensors)

    def on_offload_graph_replayed(self) -> None:
        """An offload-bearing TE graph forward replay was just launched."""
        self._offload_graph_replay_seen = True
        self.flush_held_eager_offloads()

    def settle_held_eager_offloads(self, backward_chunk) -> None:
        """Before backward offload work: issue held copies of other chunks, and keep the held
        groups of ``backward_chunk`` (whose backward is running and reads them next) on GPU."""
        if not getattr(self, "_held_eager_offloads", None):
            return
        own = [entry for entry in self._held_eager_offloads if entry.chunk is backward_chunk]
        self._held_eager_offloads = [
            entry for entry in self._held_eager_offloads if entry.chunk is not backward_chunk
        ]
        self._cancel_held_eager_offloads(own)
        self.flush_held_eager_offloads(after_reloads=True)

    @staticmethod
    def _cancel_held_eager_offloads(entries) -> None:
        """Keep held groups on GPU; their reload slots are consumed without a copy."""
        for entry in entries:
            entry.group.debug_stats = None

    def resolve_deferred_offloads(self, backward_chunk=None) -> None:
        """Issue or cancel deferred copies before work that needs them settled.

        Called at the first backward hook (or reload-ahead boundary) and before any reload.
        Inside a backward capture, copies of groups that ``backward_chunk`` (the chunk whose
        backward is running) owns are cancelled: that backward consumes them next, so a copy
        would only be undone by a reload. Other chunks' copies are issued in this capture and
        ordered before its H2D tail join. Outside a backward capture (a forward group start
        outside a registered capture, or eager code) copies are cancelled: an eager copy would
        run once while the captured graphs replay without it.
        """
        if not self._deferred_offloads:
            return
        entries, self._deferred_offloads = self._deferred_offloads, []
        if not _in_backward_capture(_capturing_graph_task_id()):
            self._cancel_deferred_offloads(entries, "an uncaptured or unregistered offload hook")
            return
        cancelled = [entry for entry in entries if entry.chunk is backward_chunk]
        issued = [entry for entry in entries if entry.chunk is not backward_chunk]
        if getattr(self, "_defer_to_backward", 0):
            # DSV4_ATTN_OFFLOAD_DEFER_TO_BACKWARD: this backward capture issues at most the
            # budget of backward-deferred copies (oldest first); the rest stay pending. Other
            # entries (from the last forward capture) are issued as before.
            task_id = _capturing_graph_task_id()
            done = self._backward_flush_count.get(task_id, 0)
            room = max(0, self._backward_flush_budget - done)
            kept, now = [], []
            for entry in issued:
                if entry.to_backward and room == 0:
                    kept.append(entry)
                    continue
                if entry.to_backward:
                    room -= 1
                    done += 1
                now.append(entry)
            self._backward_flush_count = {task_id: done}
            self._deferred_offloads = kept + self._deferred_offloads
            issued = now
        self._cancel_deferred_offloads(cancelled, "backward")
        if issued:
            self._flush_deferred_offloads(issued, join_h2d=True)

    def on_graph_backward_start(self, capture_unit: int) -> None:
        """First node of a captured unit's backward graph (DSV4_ATTN_RELOAD_AHEAD boundary).

        Settles deferred copies, then issues the reloads of this unit (if still pending) and of
        the next ``reload_ahead_depth`` captured units of its chunk, so they overlap this whole
        backward graph and complete at its H2D tail join, before the next backward graph (on the
        same in-order graph stream) consumes them. The start markers of this graph then leave
        captured slots alone.
        """
        if not self.do_offload:
            return
        graph_task_id = _capturing_graph_task_id()
        if not _in_backward_capture(graph_task_id):
            return
        chunk = self._unit_chunks.get(capture_unit)
        # Deferred copies first, with or without DSV4_OFFLOAD_PRECISE_RELOAD: each reload below
        # returns its pinned host buffer to the pool without a stream fence, so a copy issued
        # after it in this capture could be handed that buffer while the reload still reads it.
        # (Precise reload only drops the H2D stream's wait on these copies.)
        self.resolve_deferred_offloads(chunk)
        if self._reload_ahead > 0 and chunk is not None:
            self._reload_ahead_graph_task_id = graph_task_id
            chunk.reload_ahead(capture_unit, self._reload_ahead)
        if self._cross_chunk_prefetch and self._reload_ahead > 0 and chunk is not None:
            self._prefetch_next_backward_chunk(chunk, capture_unit)

    def _next_backward_chunk(self, chunk):
        """The chunk whose backward follows ``chunk``'s (DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH).

        The first non-empty chunk after ``chunk`` in backward order, or None.
        """
        chunks = self._cached_chunks_backward
        position = next((i for i, other in enumerate(chunks) if other is chunk), None)
        if position is None:
            return None
        return next((other for other in chunks[position + 1 :] if not other.is_empty_chunk()), None)

    def _prefetch_next_backward_chunk(self, chunk, capture_unit) -> None:
        """DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH: from the backward graph of ``chunk``'s first
        captured unit (its last attention backward graph), reload the last captured unit of the
        next backward chunk, which that chunk's first attention backward graph consumes.

        The reloads are part of this graph and complete at its H2D tail join, before the next
        offload-bearing graph on the in-order graph stream starts, exactly like the reload-ahead
        reloads of later units of one chunk. The next chunk's own reload-ahead then starts
        below the prefetched unit (its slots are consumed from the top as usual). Skipped when
        the next chunk has not run (captured) its forward in this pass, or its top slot is not
        a captured slot of its last unit.

        Assumption: unlike reload-ahead within one chunk (same microbatch slot), this bakes a
        dependency between graphs of two different (chunk, microbatch) slots: the next chunk's
        graph reads the reload buffers without an event wait. It is correct only if every
        replay of this graph is followed by the same next graph as at capture time, i.e. each
        graph slot replays exactly once per iteration in capture order (one slot per
        microbatch). Without that (``set_graph_schedule_info``) this falls back to off.
        """
        units = chunk._capture_units
        if not units or units[0] != capture_unit:
            return
        skips = self._cross_chunk_prefetch_skips
        if not type(self)._graph_schedule_replays_capture_order:
            skips["schedule"] += 1
            if not self._cross_chunk_prefetch_warned:
                self._cross_chunk_prefetch_warned = True
                # Printed: this module's logger warnings do not reach the training log.
                print(
                    f"[DSV4_OFFLOAD] rank {_rank_or_zero()}: DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH=1 "
                    "needs every TE graph slot to replay exactly once per iteration in capture "
                    "order (as many captured microbatches as runtime microbatches); this "
                    "capture does not guarantee it, so cross-chunk prefetch is off.",
                    flush=True,
                )
            return
        next_chunk = self._next_backward_chunk(chunk)
        if next_chunk is None or next_chunk is chunk:
            skips["no next chunk"] += 1
            return
        if not next_chunk._capture_units:
            skips["next chunk not captured"] += 1
            return
        last_unit = next_chunk._capture_units[-1]
        stack = next_chunk._groups_to_reload
        if not stack or stack[-1].capture_unit != last_unit:
            skips["next chunk top slot not its last unit"] += 1
            return
        if self._graph_capture_unit is not None:
            skips["forward capture open"] += 1
            return
        next_chunk._cross_chunk_prefetched = True
        self._cross_chunk_prefetch_baked = True
        self._cross_chunk_prefetch_count += 1
        next_chunk.reload_ahead(last_unit, 0)

    def check_graph_schedule(self, num_microbatches: int) -> None:
        """Fail if a schedule is about to run another microbatch count than the capture that
        baked a cross-chunk prefetch assumed.

        The captured cross-chunk dependencies pair graph slots by the capture's schedule; with
        another count the replay order differs and a graph could read a reload buffer its
        predecessor never filled. ``num_microbatches`` is the count the schedule runs (with
        sequence packing it can be below the source-batch count the capture helper saw), so the
        check runs before any graph of that schedule replays. A no-op unless a prefetch was
        baked.
        """
        if not getattr(self, "_cross_chunk_prefetch_baked", False):
            return
        expected = type(self)._graph_schedule_num_microbatches
        current = num_microbatches
        if expected is None or current is None:
            return
        if current != expected:
            raise RuntimeError(
                "DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH: the CUDA graphs were captured for "
                f"{expected} microbatches but this iteration runs {current}; recapture the "
                "graphs or disable cross-chunk prefetch."
            )

    def reload_ahead_owns_current_backward(self) -> bool:
        """Whether this backward capture's reloads were issued by the reload-ahead boundary."""
        return (
            self._reload_ahead_graph_task_id is not None
            and _capturing_graph_task_id() == self._reload_ahead_graph_task_id
        )

    def flush(self):
        """Flush all staged chunks to the backward queue in reverse order."""
        # Ensure all virtual pipeline stages have the same number of chunks
        if len(self._stages[0]) == len(self._stages[-1]):
            lens = [len(e) for e in self._stages]
            assert min(lens) == max(lens), "All stages must have same chunk count"
            # Clear the last stage and push all chunks in reverse order for backward
            self._stages[-1] = []
            for chunks in reversed(self._stages):
                for chunk in chunks:
                    self.push(chunk)
            # Clear all stages after flushing
            for i in range(self._vpp):
                self._stages[i] = []

    def disable_offload(self):
        """Disable the offload."""
        debug_rank("disable_offload")
        self.do_offload = False
        for chunk in self._cached_chunks_forward:
            chunk.do_offload = False

    def enable_offload(self):
        """Enable the offload."""
        debug_rank("enable_offload")
        self.do_offload = True
        for chunk in self._cached_chunks_forward:
            chunk.do_offload = True

    def post_warmup_callback(self, process_group: Optional[torch.distributed.ProcessGroup] = None):
        """Callback after warmup."""
        # pylint: disable=bad-builtin
        debug_rank("post_warmup_callback")
        self._is_warmup = False
        assert len(self._cached_chunks_forward) == len(
            self._cached_chunks_backward
        ), "Cached chunks forward and backward must have the same length"
        for chunk in self._cached_chunks_forward:
            chunk.is_warmup = False
            assert (
                chunk in self._cached_chunks_backward
            ), "Chunk not found in cached chunks backward"
            # Update the offload margin to the maximum number of deduplicated groups
            self._offload_margin = max(self._offload_margin, chunk.get_max_deduplicated_groups())
            debug_rank(f"offload margin {self._offload_margin}")
        # Find the last group with the same name in the cached chunks backward
        last_group_with_same_name = {}
        for chunk_idx, chunk in enumerate(reversed(self._cached_chunks_backward)):
            for group in chunk.offload_groups:
                last_group_with_same_name[group._name] = group
        # Mark the last group with the same name as not offloadable to make sure
        # the reloading won't block the main stream.
        for name, group in last_group_with_same_name.items():
            if self._offload_margin > 0:
                group.offload = False
                group.is_offload_margin = True
                self._offload_margin -= 1
                debug_rank(f"setting offload to false for group {name} at chunk index {chunk_idx}")
            else:
                break
        assert self._offload_margin == 0, "Offload margin is not 0"
        # Disable the groups to meet the delta offload bytes across PP ranks.
        keep_on_gpu_bytes = self._pp_rank * self._delta_offload_bytes_across_pp_ranks
        for chunk in self._cached_chunks_backward:
            for group in chunk.offload_groups:
                if group.offload and keep_on_gpu_bytes > 0:
                    debug_rank(f"group {group._name} offload {group.offload} \
                        keep_on_gpu_bytes {keep_on_gpu_bytes}")
                    keep_on_gpu_bytes -= group.total_offload_bytes
                    group.offload = False
        # Disable the later groups to meet the activation offload fraction.
        for chunk in self._cached_chunks_backward:
            eligible_offload_groups = [
                group
                for group in chunk.offload_groups
                if group.offload and group.total_offload_bytes > 0
            ]
            offloaded_groups_count = len(eligible_offload_groups)
            disabled_groups_count = int(
                offloaded_groups_count * (1 - self._activation_offload_fraction)
            )
            debug_rank(f"Disabled {disabled_groups_count}/{offloaded_groups_count} groups")
            # Prefer keeping earlier forward groups offloaded because releasing
            # those activations sooner gives the longest memory-pressure relief.
            for group in reversed(eligible_offload_groups):
                if disabled_groups_count > 0:
                    disabled_groups_count -= 1
                    group.offload = False
                else:
                    break
        # Warn about source bytes copied to CPU more than once within a single group.
        # Once one view takes the whole-storage path, every other copy from that
        # storage in the group is redundant. The copies are left in place -- this
        # is only a diagnostic. This summary is gathered with the offload bytes
        # below so post-warmup reporting needs only one object collective.
        local_duplicate_summary = defaultdict(lambda: [0, 0])
        for chunk in self._cached_chunks_forward:
            for group in chunk.offload_groups:
                if group.offload and group.duplicate_storage_tensor_count > 0:
                    local_duplicate_summary[group._name][0] += group.duplicate_storage_tensor_count
                    local_duplicate_summary[group._name][1] += group.duplicate_storage_bytes
        # Dump the offload information
        total_tensor_count = {}
        total_offload_bytes = {}
        # Redundant bytes inside total_offload_bytes, over the same chunks, so a
        # consumer can reduce the summary to one copy per storage.
        duplicate_offload_bytes = {}
        for chunk in self._cached_chunks_forward:
            for group in chunk.offload_groups:
                debug_rank(f"chunk {chunk} group {group} offload {group.offload}")
                if group.offload:
                    if group._name not in total_tensor_count:
                        total_tensor_count[group._name] = 0
                    total_tensor_count[group._name] += group.total_tensor_count
                    if group._name not in total_offload_bytes:
                        total_offload_bytes[group._name] = 0
                    total_offload_bytes[group._name] += group.total_offload_bytes
                    if group.duplicate_storage_bytes > 0:
                        duplicate_offload_bytes[group._name] = (
                            duplicate_offload_bytes.get(group._name, 0)
                            + group.duplicate_storage_bytes
                        )
            # Stop statistics at the first backward chunk after which 1F1B is running,
            # where the memory cost will not increase anymore.
            if chunk is self._cached_chunks_backward[0]:
                break
        debug_rank(f"total_tensor_count {total_tensor_count}")
        debug_rank(f"total_offload_bytes {total_offload_bytes}")
        debug_rank(f"duplicate_offload_bytes {duplicate_offload_bytes}")
        # Cache summary for downstream consumers (e.g., unit tests).
        self._offload_summary_bytes = dict(total_offload_bytes)
        self._offload_summary_total_bytes = int(sum(total_offload_bytes.values()))
        self._offload_summary_duplicate_bytes = dict(duplicate_offload_bytes)
        print_offload_summary_table(
            total_offload_bytes,
            {name: tuple(summary) for name, summary in local_duplicate_summary.items()},
            process_group=process_group,
        )

    def push(self, handler):
        """Add a chunk handler to the backward queue."""
        debug_rank(f"pushing handler {handler}")
        self._queue.append(handler)
        if self._is_warmup:
            self._cached_chunks_backward.append(handler)

    def pop_backward_chunk(self, name=None):
        """Get the next non-empty backward chunk containing the group with the given name."""
        self._cur_backward_chunk = None
        debug_rank(f"popping backward chunk {self._cached_chunks_index_backward}")
        debug_rank(f"cached chunks backward {self._cached_chunks_backward}")
        for idx, handler in enumerate(
            self._cached_chunks_backward[self._cached_chunks_index_backward :]
        ):
            self._cached_chunks_index_backward += 1
            if not handler.is_empty_chunk(name):
                self._cur_backward_chunk = (
                    handler  # set the first non-empty chunk as the current backward chunk
                )
                debug_rank(f"handler {handler} at index {idx} is not empty")
                break
        assert self._cur_backward_chunk is not None, "No non-empty chunk found"

    def front_backward_chunk(self, name=None):
        """Get the first non-empty backward chunk containing the group with the given name."""
        for idx, handler in enumerate(
            self._cached_chunks_backward[self._cached_chunks_index_backward :]
        ):
            if not handler.is_empty_chunk(name):
                debug_rank(f"front handler {handler} at index {idx}")
                return handler
        return None

    def init_model_chunk_offload_handler(
        self,
        pp_rank,
        vp_size,
        vp_stage,
        min_offloaded_tensor_size=1024 * 1024,
        delta_offload_bytes_across_pp_ranks=0,
        activation_offload_fraction: float = 1.0,
        max_inflight_offloads: Optional[int] = None,
        buffer_size_gib: float = 0.0,
    ):
        """
        Initialize a chunk offload handler for a model chunk (microbatch).

        Args:
            pp_rank: Pipeline parallel rank
            vp_size: Virtual pipeline size
            vp_stage: Virtual pipeline stage index (None means stage 0)
            min_offloaded_tensor_size: Minimum tensor size (in elements) to offload
            delta_offload_bytes_across_pp_ranks:
                Difference of offload bytes across PP ranks to balance the offload load.
            activation_offload_fraction: Fraction of eligible groups to offload, in range [0, 1].
            max_inflight_offloads: If set, cap pending offloads per group name before main
                wait_event; see ``fine_grained_offloading_max_inflight_offloads`` on
                ``TransformerConfig``.
            buffer_size_gib: Fixed shared pinned capacity per rank; zero disables it.
        """
        if not self._is_warmup:
            return

        vp_size = 1 if vp_size is None else vp_size
        if self._stages is None:
            self._vpp = vp_size
            self._stages = [[] for _ in range(vp_size)]

        self._delta_offload_bytes_across_pp_ranks = delta_offload_bytes_across_pp_ranks
        self._pp_rank = pp_rank
        self._activation_offload_fraction = activation_offload_fraction

        if vp_stage is None:
            cur_vpp_rank = 0
        else:
            cur_vpp_rank = vp_stage

        # Flush staged chunks when reaching the last virtual pipeline stage
        if cur_vpp_rank == self._vpp - 1:
            self.flush()

        if self._offload_buffer_size_gib is None:
            if buffer_size_gib:
                self._cpu_tensor_pool.configure_fixed_buffer(int(buffer_size_gib * 2**30))
            self._offload_buffer_size_gib = buffer_size_gib
        elif buffer_size_gib != self._offload_buffer_size_gib:
            raise ValueError(
                "All offload chunks on a rank must share the same pinned buffer budget"
            )

        # Use shared CPU storage so the budget is per rank, not per chunk.
        cur_chunk = ChunkOffloadHandler(
            min_offloaded_tensor_size,
            self._cpu_tensor_pool,
            max_inflight_offloads=max_inflight_offloads,
            activation_offload_fraction=activation_offload_fraction,
        )
        debug_rank(f"init_model_chunk_offload_handler {cur_chunk}")
        self._stages[cur_vpp_rank].append(cur_chunk)
        # For the last stage, push immediately and flush
        if cur_vpp_rank == self._vpp - 1:
            self.push(cur_chunk)
            self.flush()
        self._cur_forward_chunk = cur_chunk
        cur_chunk.vpp_rank = cur_vpp_rank
        self._cached_chunks_forward.append(cur_chunk)

    def pop_forward_chunk(self, name=None):
        """Get the next forward pass chunk handler."""
        debug_rank(f"pop_forward_chunk {self._cur_forward_chunk}")
        if not self.do_offload:
            return self._cur_forward_chunk
        while not self._is_warmup and (
            self._cur_forward_chunk is None or self._cur_forward_chunk.finish_all_groups(name)
        ):
            if self._cached_chunks_index_forward >= len(self._cached_chunks_forward):
                self._cur_forward_chunk = None
                break
            self._cur_forward_chunk = self._cached_chunks_forward[self._cached_chunks_index_forward]
            self._cached_chunks_index_forward += 1
            debug_rank(f"new cur_forward_chunk {self._cur_forward_chunk}")
        return self._cur_forward_chunk

    def cur_forward_chunk(self):
        """Get the current forward pass chunk handler."""
        return self._cur_forward_chunk

    def cur_backward_chunk(self):
        """Get the current backward pass chunk handler."""
        return self._cur_backward_chunk

    def mark_not_offload(self, tensor: torch.Tensor):
        """Mark the current forward chunk as not offloadable."""
        if tensor is not None:
            # TE marks some tensors with _TE_do_not_offload; this local flag
            # gives Megatron-owned tensors the same opt-out path.
            tensor._do_not_offload = True

    def __enter__(self):
        """Enter context manager to enable activation offloading hooks."""
        debug_rank("----__enter__")
        if self._cur_forward_chunk is None or not self.cur_forward_chunk().do_offload:
            return
        from megatron.core.extensions.transformer_engine import cpu_offload

        if cpu_offload is not None:
            cpu_offload.CPUOffloadEnabled = True
        else:
            raise RuntimeError("TE CPU offload is not available")
        self.inside_context = True
        self._saved_tensors_hooks.__enter__()

    def __exit__(self, *args: Any):
        """Exit context manager and restore original tensor saving behavior."""
        debug_rank("----__exit__")
        if self._cur_forward_chunk is None or not self.cur_forward_chunk().do_offload:
            return
        from megatron.core.extensions.transformer_engine import cpu_offload

        if cpu_offload is not None:
            cpu_offload.CPUOffloadEnabled = False
        else:
            raise RuntimeError("TE CPU offload is not available")
        self.inside_context = False
        self._saved_tensors_hooks.__exit__()

    def on_save_for_backward(self, tensor: torch.Tensor) -> Any:
        """
        Hook called when autograd saves a tensor for backward pass.
        Returns a tag to identify the tensor later.
        """
        debug_rank(f"------on_save_for_backward {tensor.shape}")
        assert self.inside_context, "Must be inside offload context"
        return self.cur_forward_chunk().tensor_push(tensor)

    def on_get_saved_tensor(self, saved_state: Any) -> torch.Tensor:
        """
        Hook called when autograd retrieves a saved tensor during backward pass.
        Returns the actual tensor (potentially reloading from CPU).
        """
        debug_rank("----on_get_saved_tensor")
        return self.cur_backward_chunk().tensor_pop(saved_state)


class ChunkOffloadHandler:
    """
    Handles activation offloading and reloading for a single pipeline chunk (microbatch).
    Manages tensor groups, coordinates asynchronous GPU-CPU transfers, and handles synchronization.
    """

    # Minimum fraction of the underlying storage bytes a non-contiguous view must
    # cover before offloading the storage instead of gathering the view: the
    # storage path trades D2H/H2D bytes on the copy engines for skipping the
    # gather kernel and its temporary GPU buffer, which only pays off when the
    # view spans most of the storage.
    BASE_OFFLOAD_MIN_COVERAGE = 0.5

    @_otel_trace_fn('activation_offload', 'megatron.activation.offload')
    def offload(self, src_tensor, pin_memory=True, use_cpu_pool=True, stream=None):
        """Offload.

        A non-contiguous view that covers most of its underlying storage is
        offloaded as the flat storage (a plain memcpy plus the view's
        (size, stride, storage_offset) metadata) instead of being gathered into a
        temporary contiguous copy. The base is resolved through
        ``untyped_storage()`` rather than ``._base`` because autograd hands the
        saved-tensor hooks a detach()-ed alias (e.g. CheckpointWithoutOutput's
        saved input), which drops the view metadata but not the storage.
        """
        debug_rank("--------offload")

        view_meta = self._get_offload_view_meta(src_tensor)
        if view_meta is not None:
            # Flat alias of the full storage; contiguous by construction.
            src_tensor = torch.empty(0, dtype=src_tensor.dtype, device=src_tensor.device).set_(
                src_tensor.untyped_storage()
            )
        elif not src_tensor.is_contiguous():
            src_tensor = src_tensor.contiguous()

        # Variable-shape MoE groups bypass the shape/dtype cache, but can share
        # the fixed byte buffer. Preserve a boolean ownership flag for reload.
        use_cpu_pool = use_cpu_pool or (pin_memory and self.cpu_tensor_pool.uses_fixed_buffer)
        if use_cpu_pool:
            cpu_backup = self.cpu_tensor_pool.allocate(
                src_tensor.shape, dtype=src_tensor.dtype, stream=stream
            )
        else:
            cpu_backup = torch.empty(
                src_tensor.shape, dtype=src_tensor.dtype, device="cpu", pin_memory=pin_memory
            )

        cpu_backup.copy_(src_tensor, non_blocking=pin_memory)
        state = (src_tensor.device, cpu_backup, use_cpu_pool, view_meta)
        return state

    @classmethod
    def _get_offload_view_meta(cls, tensor):
        """Describe a full-storage transfer, or return None for a logical tensor copy."""
        if not tensor.is_contiguous():
            storage_bytes = tensor.untyped_storage().nbytes()
            element_size = tensor.element_size()
            if (
                storage_bytes % element_size == 0
                and tensor.numel() * element_size >= cls.BASE_OFFLOAD_MIN_COVERAGE * storage_bytes
            ):
                return (tensor.size(), tensor.stride(), tensor.storage_offset())
        return None

    @staticmethod
    def _allocate_reload_buffer(state):
        """An empty GPU buffer for an offloaded ``state``, allocated on the current stream."""
        dev, cpu_backup, _, _ = state
        return torch.empty(
            cpu_backup.size(), dtype=cpu_backup.dtype, layout=cpu_backup.layout, device=dev
        )

    @_otel_trace_fn('activation_offload', 'megatron.activation.reload')
    def reload(self, state, non_blocking=None, stream=None, *, destination=None):
        """Copy an offloaded ``state`` back to the GPU on the current stream.

        ``destination`` is the buffer to copy into; when ``None`` it is allocated on the
        current stream. ``stream`` is the one the pinned source is released against.
        """
        debug_rank("------reload")
        if isinstance(state, _SharedStorageView):
            return self._reload_shared_view(state, non_blocking=non_blocking, stream=stream)
        dev, cpu_backup, use_cpu_pool, view_meta = state
        gpu_tensor = self._allocate_reload_buffer(state) if destination is None else destination
        if non_blocking is None:
            non_blocking = cpu_backup.is_pinned()
        gpu_tensor.copy_(cpu_backup, non_blocking=non_blocking)
        if use_cpu_pool:
            self.cpu_tensor_pool.free(cpu_backup, stream=stream)
        if view_meta is not None:
            size, stride, storage_offset = view_meta
            gpu_tensor = gpu_tensor.as_strided(size, stride, storage_offset)
        return gpu_tensor

    def _offload_storage_span(self, storage, start, num_bytes, device, use_cpu_pool):
        """Copy ``num_bytes`` of ``storage`` from byte ``start`` to host, on the current stream."""
        src = torch.empty(0, dtype=torch.uint8, device=device).set_(
            storage, start, (num_bytes,), (1,)
        )
        # Same pinned-storage selection as offload().
        use_cpu_pool = use_cpu_pool or self.cpu_tensor_pool.uses_fixed_buffer
        if use_cpu_pool:
            cpu_backup = self.cpu_tensor_pool.allocate(
                torch.Size((num_bytes,)), dtype=torch.uint8, stream=self.d2h_stream
            )
        else:
            cpu_backup = torch.empty((num_bytes,), dtype=torch.uint8, device="cpu", pin_memory=True)
        cpu_backup.copy_(src, non_blocking=True)
        return _SharedStorageBackup(device, cpu_backup, use_cpu_pool)

    @staticmethod
    def _allocate_shared_reload_buffer(backup):
        """An empty GPU buffer for a shared backup, allocated on the current stream."""
        return torch.empty(backup.cpu_backup.size(), dtype=torch.uint8, device=backup.device)

    def _reload_shared_backup(self, backup, gpu_buffer, non_blocking=None, stream=None):
        """Copy a shared backup into ``gpu_buffer`` on the current stream and retire the host copy."""
        cpu_backup = backup.cpu_backup
        if non_blocking is None:
            non_blocking = cpu_backup.is_pinned()
        gpu_buffer.copy_(cpu_backup, non_blocking=non_blocking)
        if backup.use_cpu_pool:
            self.cpu_tensor_pool.free(cpu_backup, stream=stream)
        backup.cpu_backup = None
        backup.gpu_buffer = gpu_buffer

    def _reload_shared_view(self, state, non_blocking=None, stream=None):
        """Rebuild one saved tensor as a view of its reloaded shared storage span.

        The first view reloads the span when no bulk reload did. Every view of a span shares
        the one reloaded storage, as the saved tensors shared theirs.
        """
        backup = state.backup
        if backup.gpu_buffer is None:
            self._reload_shared_backup(
                backup,
                self._allocate_shared_reload_buffer(backup),
                non_blocking=non_blocking,
                stream=stream,
            )
        view = torch.empty(0, dtype=state.dtype, device=backup.device).set_(
            backup.gpu_buffer.untyped_storage(), state.storage_offset, state.size, state.stride
        )
        backup.pending_views -= 1
        if backup.pending_views == 0:
            # The views own the buffer from here on; drop the backup's reference.
            backup.gpu_buffer = None
        return view

    def __init__(
        self,
        min_offloaded_tensor_size,
        cpu_tensor_pool,
        max_inflight_offloads: Optional[int] = None,
        activation_offload_fraction: float = 1.0,
    ):
        self.do_offload = True

        # Group management for batching offload/reload operations
        self.offload_groups = []
        self._offloaded_group_index = 0
        # Groups to be offloaded.
        self._groups_to_offload = []
        # Groups to be reloaded.
        self._groups_to_reload = []
        # Tensor count for the current group.
        self._tensor_count_current_group = 0
        # Maximum number of groups to offload or reload.
        self._max_group_size = 0
        # Groups being reloaded.
        self._reloading_group = []
        # Counter for special torch tensor types (FakeTensor, FunctionalTensor)
        self.torch_tensor_count = 0
        manager = PipelineOffloadManager.get_instance()
        self.d2h_stream = manager._d2h_stream
        self.h2d_stream = manager._h2d_stream
        # DSV4_OFFLOAD_SEPARATE_STREAMS: copy streams used while capturing (None when off).
        self._graph_d2h_stream = manager._graph_d2h_stream
        self._graph_h2d_stream = manager._graph_h2d_stream
        self.min_offloaded_tensor_size = min_offloaded_tensor_size
        self.cpu_tensor_pool = cpu_tensor_pool
        self.is_warmup = True
        self._activation_offload_fraction = activation_offload_fraction
        self._warmup_groups_by_name: Dict[str, int] = defaultdict(int)
        # Max per-group-name inflight offloads not yet joined on the main stream (None = off).
        self._max_inflight_offloads = max_inflight_offloads
        # group_name -> FIFO of offload events for that name (same cap for every name).
        self._offload_pending_by_name: Dict[str, deque] = defaultdict(deque)
        # Environment switches, read once per chunk.
        self._attn_offload_v2 = _attn_offload_v2_enabled()
        self._debug_level = _offload_debug_level()
        # Registered TE graph forward capture units of this pass, in forward order
        # (DSV4_ATTN_OFFLOAD_DEFER / DSV4_ATTN_RELOAD_AHEAD).
        self._capture_units = []
        # DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH: the previous backward chunk's last graph reloaded
        # this chunk's last captured unit in this pass.
        self._cross_chunk_prefetched = False

    @property
    def d2h_stream(self):
        """D2H copy stream for work enqueued now (see ``PipelineOffloadManager.d2h_stream``)."""
        return _select_copy_stream(self._eager_d2h_stream, getattr(self, "_graph_d2h_stream", None))

    @d2h_stream.setter
    def d2h_stream(self, stream):
        self._eager_d2h_stream = stream

    @property
    def h2d_stream(self):
        """H2D copy stream for work enqueued now (see ``PipelineOffloadManager.h2d_stream``)."""
        return _select_copy_stream(self._eager_h2d_stream, getattr(self, "_graph_h2d_stream", None))

    @h2d_stream.setter
    def h2d_stream(self, stream):
        self._eager_h2d_stream = stream

    def reset(self):
        """Reset the chunk offload handler."""
        self._offloaded_group_index = 0
        self._groups_to_offload = []
        self._groups_to_reload = []
        self._tensor_count_current_group = 0
        self._reloading_group = []
        self._capture_units = []
        self._cross_chunk_prefetched = False
        # Clear the pending-event FIFO at iter boundary so we never wait on
        # an event recorded in a previous (non-captured) iteration.
        self._offload_pending_by_name.clear()

    def find_group_with_name(
        self, groups: list[OffloadTensorGroup], name: str, start_index: int = 0
    ):
        """Find the group with the given name starting from the given index."""
        return next((group for group in groups[start_index:] if group._name == name), None)

    def is_empty_chunk(self, name=None):
        """Check if this chunk has no tensors to manage."""
        debug_rank(f"------is_empty_chunk {self._max_group_size}")
        if name is not None:
            return self.find_group_with_name(self.offload_groups, name) is None
        return self._max_group_size == 0

    def finish_all_groups(self, name=None) -> bool:
        """Return whether this handler has no remaining group named ``name``."""
        debug_rank(
            f"------finish_all_groups {self} {self._max_group_size} {self._offloaded_group_index}"
        )
        assert name is not None, "Name is required"
        return (
            self.find_group_with_name(self.offload_groups, name, self._offloaded_group_index)
            is None
        )

    def find_next_group(self, name=None):
        """Find the next group with the given name."""
        assert name is not None, "Name is required"
        return self.find_group_with_name(self.offload_groups, name, self._offloaded_group_index)

    @staticmethod
    def _can_manage_tensor_for_offload(tensor):
        """Return whether the tensor can be managed by activation offload hooks."""
        torch_stray_tensor = isinstance(
            tensor,
            (
                torch._subclasses.fake_tensor.FakeTensor,
                torch._subclasses.functional_tensor.FunctionalTensor,
            ),
        )
        return (
            not _is_weight_for_offload(tensor)
            and not torch_stray_tensor
            and tensor.device.type == "cuda"
        )

    def tensor_push(self, tensor):
        """Push tensor to the offload handler."""
        if not self._can_manage_tensor_for_offload(tensor):
            if self._attn_offload_v2 and self._offloaded_group_index > 0:
                # A weight stays resident; an alias of it saved in this group must too.
                self.offload_groups[self._offloaded_group_index - 1].external_storage_keys.update(
                    _storage_keys(tensor)
                )
            return tensor

        # Assign unique tag based on group index and position within group
        tensor_tag = (self._offloaded_group_index, self._tensor_count_current_group)
        self._tensor_count_current_group += 1
        self.offload_groups[self._offloaded_group_index - 1].push_tensor(tensor_tag, tensor)
        debug_rank(f"--------tensor_push {tensor_tag}")
        return tensor_tag

    def tensor_pop(self, tensor_tag):
        """Pop tensor from the offload handler."""
        if isinstance(tensor_tag, torch.Tensor):
            debug_rank(f"--------tensor_pop passthrough tensor {tensor_tag.shape}")
            return tensor_tag
        debug_rank(f"--------tensor_pop {tensor_tag}")
        group_id, idx = tensor_tag
        group = self.offload_groups[group_id - 1]
        tensor = group.pop_tensor(tensor_tag)
        # If tensor is offloaded (stored as tuple), reload it
        if isinstance(tensor, tuple):
            # On-demand reload of a group that was never bulk-reloaded (e.g. the chunk's last
            # group in the warmup iteration, before the offload margin keeps it on GPU). The
            # copy reads the host backup on the current stream, so it must wait for the group's
            # D2H copy; otherwise it can read a partly written backup. Under capture the stream
            # is already ordered behind the D2H stream (on_group_start_backward), except for a
            # copy DSV4_OFFLOAD_PRECISE_RELOAD issued in this capture.
            if not is_graph_capturing():
                group.wait_offload_event(torch.cuda.current_stream())
            else:
                self._order_captured_reload_after_offload(group, torch.cuda.current_stream())
            tensor = self.reload(tensor)
        debug_rank(f"--------tensor_pop {tensor.shape}")
        return tensor

    def tensor_need_offloading_checker(self, tensor):
        """Check if the tensor needs to be offloaded."""
        debug_rank("tensor_need_offloading_checker")
        if not self._can_manage_tensor_for_offload(tensor):
            return False
        if is_checkpoint_without_output_tensor(tensor):
            return False
        if _te_do_not_offload(tensor):
            return False
        if is_checkpoint_without_output_tensor(tensor):
            return False
        if tensor.numel() < self.min_offloaded_tensor_size:
            return False
        # Respect tensor's offload preference if specified
        if getattr(tensor, "_TE_do_not_offload", False) or getattr(
            tensor, "_do_not_offload", False
        ):
            return False
        if getattr(tensor, "_do_not_offload", False):
            return False
        return True

    def bulk_offload_group(self, group_to_offload):
        """offload a group of tensors recorded in tensor_push().

        Returns DSV4_OFFLOAD_DEBUG statistics of the copies, or None when it is off.
        """
        debug_rank("------bulk_offload_group")
        group_to_offload._offload_graph_task_id = None
        nvtx_msg = "activation offloading " + group_to_offload._name
        nvtx_range_push(nvtx_msg)
        stats = None
        if self._attn_offload_v2:
            stats = self._bulk_offload_group_v2(group_to_offload)
        else:
            copied_bytes = 0
            with torch.cuda.stream(self.d2h_stream):
                if self.is_warmup:
                    self._collect_offload_info(group_to_offload)
                for tensor_tag, tensor_on_device in group_to_offload._tensors.items():
                    if self.tensor_need_offloading_checker(tensor_on_device):
                        state = self.offload(
                            tensor_on_device,
                            use_cpu_pool=group_to_offload.use_cpu_pool,
                            stream=self.d2h_stream,
                        )
                        # record_stream on the view marks the shared storage
                        # allocation, so this also covers base-storage offloads.
                        tensor_on_device.record_stream(self.d2h_stream)
                        group_to_offload.push_tensor(tensor_tag, state)
                        if self._debug_level:
                            copied_bytes += state[1].numel() * state[1].element_size()
                group_to_offload.record_offload_event(self.d2h_stream)
            if self._debug_level:
                stats = self._new_debug_stats(copied_bytes=copied_bytes)
        nvtx_range_pop(nvtx_msg)
        # Under full-iteration CG capture, the main stream may not wait on d2h
        # events; optional max-inflight enqueues each group's offload event and
        # has main wait on older events for this group name when its pending
        # count exceeds the cap (each name is tracked separately).
        if self._max_inflight_offloads is not None:
            gname = group_to_offload._name
            self._offload_pending_by_name[gname].append(group_to_offload._offload_event)
            self._drain_offload_pending(gname)
        return stats

    @staticmethod
    def _new_debug_stats(**values):
        """DSV4_OFFLOAD_DEBUG statistics of one group offload."""
        stats = {
            "copied_bytes": 0,
            "dedup_storages": 0,
            "dedup_saved_bytes": 0,
            "skipped_tensors": 0,
            "skipped_bytes": 0,
        }
        stats.update(values)
        return stats

    def _single_offload_bytes(self, tensor):
        """Bytes offload() copies for ``tensor`` alone."""
        full_storage = self._get_offload_view_meta(tensor) is not None or _covers_whole_storage(
            tensor
        )
        if full_storage:
            return tensor.untyped_storage().nbytes()
        return tensor.numel() * tensor.element_size()

    @staticmethod
    def _byte_range(tensor):
        """``[begin, end)`` bytes of its storage that a non-empty tensor can address."""
        element_size = tensor.element_size()
        begin = tensor.storage_offset() * element_size
        extent = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
        return begin, begin + extent * element_size

    @classmethod
    def _overlapping_clusters(cls, members):
        """Split saved tensors of one storage into clusters of overlapping byte ranges."""
        if any(tensor.numel() == 0 for _, tensor in members):
            return [[member] for member in members]
        ranged = sorted(
            ((cls._byte_range(member[1]), member) for member in members), key=lambda r: r[0]
        )
        clusters, cluster_end = [], None
        for (begin, end), member in ranged:
            if cluster_end is not None and begin < cluster_end:
                clusters[-1].append(member)
                cluster_end = max(cluster_end, end)
            else:
                clusters.append([member])
                cluster_end = end
        return clusters

    def _shared_storage_span(self, members):
        """Byte span ``(storage, start, num_bytes)`` covering every saved tensor in ``members``.

        Returns None, so each member is copied on its own, when the members cannot be rebuilt
        as views of one span or when one span copy would move more bytes than separate copies.
        """
        storage = members[0][1].untyped_storage()
        storage_bytes = storage.nbytes()
        low, high, separate_bytes = None, 0, 0
        for _, tensor in members:
            if tensor.numel() == 0:
                return None
            begin, end = self._byte_range(tensor)
            low = begin if low is None else min(low, begin)
            high = max(high, end)
            separate_bytes += self._single_offload_bytes(tensor)
        if high > storage_bytes:
            return None
        start = max(0, low - (storage.data_ptr() + low) % _SHARED_STORAGE_ALIGNMENT)
        if high - start > separate_bytes + _SHARED_STORAGE_ALIGNMENT:
            return None
        for _, tensor in members:
            element_size = tensor.element_size()
            if (tensor.storage_offset() * element_size - start) % element_size:
                return None
        return storage, start, high - start

    def _plan_offload_v2(self, group):
        """Plan a DSV4_ATTN_OFFLOAD_V2 offload of ``group``.

        Returns ``(singles, shared, skipped)``: ``(tag, tensor)`` pairs copied on their own,
        ``(members, span)`` pairs whose members share one storage span copied once, and
        ``(tag, tensor)`` pairs left resident because their storage is held outside the copy
        (registered external, a weight, or pinned by a tensor this group keeps on GPU), where
        copying it would free nothing. Records the resident storages on the group.
        """
        resident = set(group.external_storage_keys)
        candidates = []
        for tag, tensor in group._tensors.items():
            if isinstance(tensor, tuple) or not isinstance(tensor, torch.Tensor):
                continue
            if self.tensor_need_offloading_checker(tensor):
                candidates.append((tag, tensor))
            elif self._can_manage_tensor_for_offload(
                tensor
            ) and not is_checkpoint_without_output_tensor(tensor):
                # Kept on GPU by this group (small, or marked not to offload). A checkpoint
                # output is excluded: its owner releases the storage itself.
                resident.update(_storage_keys(tensor))
        singles, skipped = [], []
        by_storage = defaultdict(list)
        for tag, tensor in candidates:
            keys = _storage_keys(tensor)
            if any(key in resident for key in keys):
                skipped.append((tag, tensor))
            elif type(tensor) is torch.Tensor and len(keys) == 1:
                by_storage[keys[0]].append((tag, tensor))
            else:
                # Quantized wrappers and storage-less tensors keep the per-tensor path.
                singles.append((tag, tensor))
        shared = []
        for members in by_storage.values():
            # Only overlapping tensors copy bytes twice; disjoint slices keep separate copies.
            for cluster in self._overlapping_clusters(members) if len(members) > 1 else [members]:
                span = self._shared_storage_span(cluster) if len(cluster) > 1 else None
                if span is None:
                    singles.extend(cluster)
                else:
                    shared.append((cluster, span))
        group.resident_storage_keys = resident
        return singles, shared, skipped

    def _bulk_offload_group_v2(self, group):
        """DSV4_ATTN_OFFLOAD_V2 body of bulk_offload_group: one D2H copy per owned storage.

        Saved tensors that share a storage are copied once and reload as views of one buffer,
        so the original aliasing is preserved; storages held outside the group stay resident.
        Every step is an asynchronous copy or host bookkeeping, so it is CUDA graph capturable.
        """
        stats = self._new_debug_stats() if self._debug_level else None
        with torch.cuda.stream(self.d2h_stream):
            if self.is_warmup:
                self._collect_offload_info(group)
            singles, shared, skipped = self._plan_offload_v2(group)
            for tag, tensor in singles:
                state = self.offload(
                    tensor, use_cpu_pool=group.use_cpu_pool, stream=self.d2h_stream
                )
                tensor.record_stream(self.d2h_stream)
                group.push_tensor(tag, state)
                if stats is not None:
                    stats["copied_bytes"] += state[1].numel() * state[1].element_size()
            for members, (storage, start, num_bytes) in shared:
                first = members[0][1]
                backup = self._offload_storage_span(
                    storage, start, num_bytes, first.device, group.use_cpu_pool
                )
                # Marks the one storage allocation all members alias.
                first.record_stream(self.d2h_stream)
                for tag, tensor in members:
                    element_size = tensor.element_size()
                    group.push_tensor(
                        tag,
                        _SharedStorageView(
                            backup,
                            tensor.dtype,
                            tensor.shape,
                            tensor.stride(),
                            (tensor.storage_offset() * element_size - start) // element_size,
                        ),
                    )
                backup.pending_views = len(members)
                if stats is not None:
                    stats["copied_bytes"] += num_bytes
                    stats["dedup_storages"] += 1
                    stats["dedup_saved_bytes"] += max(
                        0, sum(self._single_offload_bytes(t) for _, t in members) - num_bytes
                    )
            if stats is not None:
                stats["skipped_tensors"] = len(skipped)
                stats["skipped_bytes"] = sum(t.numel() * t.element_size() for _, t in skipped)
            group.record_offload_event(self.d2h_stream)
        return stats

    def _collect_offload_info(self, group):
        """Discover eligible bytes and duplicate storage even when warmup skips the copy."""
        if group._offload_info_collected:
            return
        if self._attn_offload_v2:
            # Account exactly what _bulk_offload_group_v2 copies; it copies no storage twice.
            singles, shared, _ = self._plan_offload_v2(group)
            for _, tensor in singles:
                group.update_offload_info(self._single_offload_bytes(tensor))
            for members, (_, _, num_bytes) in shared:
                group.update_offload_info(num_bytes)
                group.total_tensor_count += len(members) - 1
            group.set_duplicate_storage_info(0, 0)
            group._offload_info_collected = True
            return
        storage_records = defaultdict(
            lambda: {
                "storage_bytes": 0,
                "transfer_count": 0,
                "full_storage_count": 0,
                "transferred_bytes": 0,
            }
        )
        for tensor in group._tensors.values():
            if not self.tensor_need_offloading_checker(tensor):
                continue
            storage = tensor.untyped_storage()
            # A strided view routed through the whole-storage path and a contiguous
            # tensor spanning its whole storage both copy every storage byte, so any
            # further copy from that storage within the group is redundant (e.g. two
            # autograd aliases of one hidden_states saved by two linears).
            full_storage = self._get_offload_view_meta(tensor) is not None or _covers_whole_storage(
                tensor
            )
            num_bytes = storage.nbytes() if full_storage else tensor.numel() * tensor.element_size()
            group.update_offload_info(num_bytes)
            record = storage_records[(tensor.device, storage.data_ptr(), storage.nbytes())]
            record["storage_bytes"] = storage.nbytes()
            record["transfer_count"] += 1
            record["full_storage_count"] += int(full_storage)
            record["transferred_bytes"] += num_bytes
        self._set_duplicate_storage_info(group, storage_records)
        group._offload_info_collected = True

    @staticmethod
    def _set_duplicate_storage_info(group, storage_records):
        """Calculate exact redundant bytes for storages copied in full by this group."""
        duplicate_tensor_count = 0
        duplicate_bytes = 0
        for record in storage_records.values():
            # Without a full-storage copy, finding overlap between arbitrary
            # strided logical views requires real storage-address analysis.
            if record["full_storage_count"] == 0:
                continue
            storage_duplicate_bytes = record["transferred_bytes"] - record["storage_bytes"]
            if storage_duplicate_bytes > 0:
                duplicate_tensor_count += record["transfer_count"] - 1
                duplicate_bytes += storage_duplicate_bytes
        group.set_duplicate_storage_info(duplicate_tensor_count, duplicate_bytes)

    def get_max_deduplicated_groups(self):
        """Get the maximum number of deduplicated groups."""
        count_modules = []
        for group in self.offload_groups:
            if group._name not in count_modules:
                count_modules.append(group._name)
        return len(count_modules)

    def bulk_reload_group(self, reason="marker"):
        """Reload the next offloaded group: allocate the GPU buffers on the current
        (consumer) stream, copy into them on the H2D stream.

        The buffer's allocation stream decides which allocator pool it returns to when
        the backward frees it. Allocated on the H2D stream, those blocks could only be reused
        by later reloads; allocated on the consumer stream, they recirculate like any other
        activation. Stream order: the H2D stream waits for the consumer stream (a fresh block
        may still be in use there) and, outside CUDA-graph capture, for the group's offload
        event; the consumer waits for the group's reload event before its first use.

        ``reason`` ("marker" or "ahead") is recorded for DSV4_OFFLOAD_DEBUG.
        """
        debug_rank("----bulk_reload_group")
        manager = PipelineOffloadManager.get_instance()
        # A reload must never precede its group's copy (DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH).
        manager.settle_held_eager_offloads(self)
        if manager._deferred_offloads:
            # A reload must never precede its group's deferred copy (DSV4_ATTN_OFFLOAD_DEFER).
            manager.resolve_deferred_offloads(self)
        group_to_reload = self._groups_to_reload[-1]
        # GPU-resident or already-consumed groups still occupy a reload slot.
        # Consume only this slot: skipping ahead to the next CPU-backed group
        # would reload activations before backward reaches their neighboring
        # group, accumulating unused activations on GPU under partial offload.
        if not self._group_has_offloaded_tensor(group_to_reload):
            self._groups_to_reload.pop()
            return
        nvtx_msg = "activation reloading " + group_to_reload._name
        nvtx_range_push(nvtx_msg)
        consumer_stream = torch.cuda.current_stream()
        staged = []
        # One reload buffer per shared storage backup (DSV4_ATTN_OFFLOAD_V2), keyed by id.
        shared_buffers = {}
        for tensor_tag, state in group_to_reload._tensors.items():
            if not isinstance(state, tuple):  # only tensors that were offloaded
                continue
            if isinstance(state, _SharedStorageView):
                backup = state.backup
                if backup.gpu_buffer is None and id(backup) not in shared_buffers:
                    shared_buffers[id(backup)] = (
                        backup,
                        self._allocate_shared_reload_buffer(backup),
                    )
                staged.append((tensor_tag, state, None))
            else:
                staged.append((tensor_tag, state, self._allocate_reload_buffer(state)))
        self.h2d_stream.wait_stream(consumer_stream)
        if not is_graph_capturing():
            # The offload event is recorded outside the graph; under capture the H2D stream is
            # already ordered behind the capturing stream (on_group_start_backward).
            group_to_reload.wait_offload_event(self.h2d_stream)
        else:
            # DSV4_OFFLOAD_PRECISE_RELOAD: a capture that issued the group's deferred copy no
            # longer orders the whole H2D stream after the D2H stream (no-op otherwise).
            self._order_captured_reload_after_offload(group_to_reload, self.h2d_stream)
        with torch.cuda.stream(self.h2d_stream):
            for backup, gpu_buffer in shared_buffers.values():
                self._reload_shared_backup(backup, gpu_buffer, stream=self.h2d_stream)
            for tensor_tag, state, gpu_tensor in staged:
                recovered_tensor = self.reload(
                    state, stream=self.h2d_stream, destination=gpu_tensor
                )
                debug_rank(f"----recovered_tensor {recovered_tensor.shape}")
                group_to_reload.push_tensor(tensor_tag, recovered_tensor)
            group_to_reload.record_reload_event(self.h2d_stream)
        group_to_reload._reload_graph_task_id = _capturing_graph_task_id()
        if self._debug_level:
            group_to_reload.debug_reload = reason
        self._groups_to_reload.pop()
        # Add the group to the reloading group to wait for the reload event.
        self._reloading_group.append(group_to_reload)
        nvtx_range_pop(nvtx_msg)

    @staticmethod
    def _offload_copied_in_this_capture(group) -> bool:
        """Whether the backward capture underway issued ``group``'s D2H copy (precise reload).

        Only DSV4_OFFLOAD_PRECISE_RELOAD tags groups, so this is always False without it.
        """
        task_id = getattr(group, "_offload_graph_task_id", None)
        return task_id is not None and task_id == _capturing_graph_task_id()

    def _order_captured_reload_after_offload(self, group, stream) -> None:
        """Order a captured reload of ``group`` on ``stream`` after its precise-reload D2H copy.

        DSV4_OFFLOAD_PRECISE_RELOAD tags a group with the backward GraphTask whose capture
        issued its deferred copy. A reload in that GraphTask waits on the group's D2H event,
        recorded in the same capture. A reload in another GraphTask while a capture still has
        an unjoined precise copy (e.g. a reentrant checkpoint backward inside the graphed
        callable) cannot tell whether that copy is this group's, so it waits for the whole D2H
        stream, as without precise reload. An untagged group, or a copy whose capture already
        joined its D2H stream at its tail, needs nothing here.
        """
        task_id = getattr(group, "_offload_graph_task_id", None)
        if task_id is None:
            return
        if task_id == _capturing_graph_task_id():
            group.wait_offload_event(stream)
        elif PipelineOffloadManager.get_instance().backward_d2h_join_pending:
            stream.wait_stream(self.d2h_stream)

    def _group_has_offloaded_tensor(self, group):
        """Return True if the group has tensors currently offloaded to CPU."""
        return any(isinstance(state, tuple) for state in group._tensors.values())

    def pre_reload_last_layer(self):
        """Pre-reload the last layer of this chunk to hide reload latency."""
        debug_rank("pre_reload_last_layer")
        debug_rank(f"len(self._groups_to_reload) {len(self._groups_to_reload)}")
        if len(self._groups_to_reload) > 0:
            # Reload the last group (last layer) early
            self.bulk_reload_group()

    def reload_ahead(self, capture_unit: int, depth: int) -> None:
        """DSV4_ATTN_RELOAD_AHEAD: at the start of ``capture_unit``'s backward graph, reload
        every queued slot of that unit and of the ``depth`` captured units that precede it in
        this chunk's forward (the next ones its backward reaches).

        The reload stack is in forward order, so its top holds the units the backward reaches
        next. Slots are consumed from the top exactly as the start markers would consume them
        (resident slots are popped without a copy); only the issue point moves earlier. An
        eagerly committed slot (no capture unit) stops the walk and is left to the markers.
        """
        units = self._capture_units
        if capture_unit in units:
            lowest_unit = units[max(0, units.index(capture_unit) - depth)]
        else:
            lowest_unit = capture_unit
        stack = self._groups_to_reload
        while stack:
            top_unit = stack[-1].capture_unit
            if top_unit is None or top_unit < lowest_unit:
                break
            self.bulk_reload_group(reason="ahead")

    def should_bulk_offload(self, group):
        """Determine if the current group should be offloaded."""
        assert group in self._groups_to_offload, f"Group {group} is not pending offload"
        debug_rank(f"should_bulk_offload {self.is_warmup} {group.offload}")
        if self.is_warmup:
            # Count every occurrence separately for each module name, including
            # empty/ineligible groups. This keeps corresponding core_attn and
            # attn_proj occurrences aligned instead of splitting their shared
            # storage dependency with a quota across all module names.
            previous_count = self._warmup_groups_by_name[group._name]
            self._warmup_groups_by_name[group._name] += 1
            selected = math.ceil(
                (previous_count + 1) * self._activation_offload_fraction
            ) > math.ceil(previous_count * self._activation_offload_fraction)
            self._collect_offload_info(group)
            return selected and group.total_offload_bytes > 0
        # Don't offload if the group is marked as not offloadable
        if not group.offload:
            return False

        # Check if next backward chunk is this chunk (for last pipeline stage)
        next_backward_chunk = PipelineOffloadManager.get_instance().front_backward_chunk(
            group._name
        )
        if next_backward_chunk is not None and next_backward_chunk is self:
            # Don't offload the last group with the same name if it's about to be used immediately
            if self.find_next_group(group._name) is None:
                debug_rank(f"next group {group._name} is not found")
                return False

        return True

    def bulk_offload(self, name, forced_released_tensors):
        """Offload a group of tensors and optionally release their GPU memory.

        Returns the committed group. With DSV4_ATTN_OFFLOAD_DEFER=1, a group committed inside a
        registered TE graph forward capture only records its copy here; the next offload-bearing
        capture issues it (PipelineOffloadManager.begin_graph_forward_capture).
        """
        debug_rank("----bulk_offload")
        # CUDA graph scoped modules can create several pending groups before a
        # commit runs, so match by name instead of assuming LIFO order.
        group_to_offload = self.find_group_with_name(self._groups_to_offload, name)
        assert group_to_offload is not None, f"Group {name} not found in {self._groups_to_offload}"
        # Fraction/PP-delta resident groups retain slots to prevent early reloads.
        # Margin groups instead provide the initial prefetch opportunities. Their
        # backward markers still trigger reloads, but their slots must not consume
        # those opportunities (e.g. attn_norm commits after core_attn).
        if not group_to_offload.is_offload_margin:
            self._groups_to_reload.append(group_to_offload)
        if self.should_bulk_offload(group_to_offload):
            manager = PipelineOffloadManager.get_instance()
            if manager.defers_group_offload(self, group_to_offload):
                manager.defer_group_offload(self, group_to_offload, forced_released_tensors)
            elif manager.holds_eager_offload(self, group_to_offload):
                manager.hold_eager_offload(self, group_to_offload, forced_released_tensors)
            else:
                self.offload_and_release(group_to_offload, forced_released_tensors)
        # A group commit is consumed even when policy keeps its tensors on GPU.
        self._groups_to_offload.remove(group_to_offload)
        return group_to_offload

    def offload_and_release(self, group, forced_released_tensors):
        """Copy ``group`` to host on the D2H stream, then release the forced tensors."""
        allocated_before = torch.cuda.memory_allocated() if self._debug_level else 0
        stats = self.bulk_offload_group(group)
        # Manually release tensors not auto-freed by torch GC
        self.release_forced_tensors(group, forced_released_tensors)
        if self._debug_level:
            # Host-side allocator statistics only: no synchronization, capture safe.
            self.record_offload_debug_stats(
                group, stats, allocated_before - torch.cuda.memory_allocated(), deferred=False
            )

    def record_offload_debug_stats(self, group, stats, released_bytes, *, deferred):
        """DSV4_OFFLOAD_DEBUG: record what the latest offload of ``group`` did.

        ``deferred`` marks a DSV4_ATTN_OFFLOAD_DEFER copy issued by a later capture.
        """
        stats = dict(stats or self._new_debug_stats())
        stats["released_bytes"] = released_bytes
        stats["captured"] = is_graph_capturing()
        stats["steady"] = not self.is_warmup
        stats["deferred"] = deferred
        group.debug_stats = stats

    def release_forced_tensors(self, group, forced_released_tensors, *, check_resident=True):
        """Free the storage of force-released tensors once the current stream is done with it.

        ``check_resident`` skips storages DSV4_ATTN_OFFLOAD_V2 keeps on GPU for ``group``; it
        needs the plan of the copy just issued. A deferred commit releases at once only tensors
        sharing no storage with any pending group or its external storages (see
        ``split_deferred_releases``), which therefore cannot be resident.
        """
        if len(forced_released_tensors) == 0:
            return
        cur_stream = torch.cuda.current_stream()
        for release_tensor in forced_released_tensors:
            if self.tensor_need_offloading_checker(release_tensor) and not (
                check_resident and self._is_resident_in_group(group, release_tensor)
            ):
                # Ensure tensor is not in use before freeing
                release_tensor.record_stream(cur_stream)
                release_tensor.untyped_storage().resize_(0)

    @staticmethod
    def split_deferred_releases(groups, forced_released_tensors):
        """Split force-released tensors of a deferred commit into ``(now, after_copy)``.

        ``groups`` are the committing group and every group whose deferred copy is still
        pending. A tensor whose storage none of their saved tensors (or registered external
        tensors) shares is read by no pending copy, so it is released at the commit, as an
        immediate commit would. The others wait until the deferred copies are issued: e.g. the
        ``attn_proj`` input may alias an output that the pending ``core_attn`` copy still reads.
        """
        pending_keys = set()
        for group in groups:
            pending_keys.update(group.external_storage_keys)
            for tensor in group._tensors.values():
                if isinstance(tensor, torch.Tensor):
                    pending_keys.update(_storage_keys(tensor))
        now, after_copy = [], []
        for tensor in forced_released_tensors:
            if any(key in pending_keys for key in _storage_keys(tensor)):
                after_copy.append(tensor)
            else:
                now.append(tensor)
        return now, after_copy

    def _is_resident_in_group(self, group, tensor) -> bool:
        """Whether DSV4_ATTN_OFFLOAD_V2 keeps ``tensor``'s storage on GPU for ``group``.

        Such a storage was not copied, so releasing it would lose data backward still reads.
        """
        if not self._attn_offload_v2:
            return False
        return any(key in group.resident_storage_keys for key in _storage_keys(tensor))

    def _drain_offload_pending(self, group_name: str) -> None:
        """For ``group_name``, have the main stream wait on older D2H events
        when that name's pending count exceeds ``_max_inflight_offloads``
        (same cap for every name; 0 = wait on each commit for that name)."""
        if self._max_inflight_offloads is None:
            return
        cur = torch.cuda.current_stream()
        q = self._offload_pending_by_name[group_name]
        while len(q) > self._max_inflight_offloads:
            old_evt = q.popleft()
            cur.wait_event(old_evt)

    def on_group_commit_forward(self, name, forced_released_tensors):
        """Called at the end of a layer group's forward pass to trigger offloading.

        Returns the committed group, or None when offloading is disabled.
        """
        if not self.do_offload:
            return None
        debug_rank(f"--on_group_commit_forward {name}")
        # DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH: copies are issued in commit order.
        PipelineOffloadManager.get_instance().flush_held_eager_offloads()
        # Wait for compute to finish before starting offload. A deferred commit
        # (DSV4_ATTN_OFFLOAD_DEFER) keeps this fork: the capture's closing D2H join needs it.
        self.d2h_stream.wait_stream(torch.cuda.current_stream())
        return self.bulk_offload(name, forced_released_tensors)

    def bulk_reload(self):
        """Reload the next group of tensors from CPU to GPU."""
        debug_rank("--bulk_reload")
        if len(self._groups_to_reload) > 0:
            # Reload the next layer group
            self.bulk_reload_group()
        else:
            # Pre-load the last layer of the next backward chunk to hide latency
            next_backward_chunk = PipelineOffloadManager.get_instance().front_backward_chunk()
            # Don't pre-reload the last layer if the next backward chunk hasn't finished fprop yet.
            if (
                next_backward_chunk is not None
                and next_backward_chunk._offloaded_group_index
                == next_backward_chunk._max_group_size
                # DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH already reloaded its last captured unit;
                # another pre-reload would take the slot after it. The flag is set only by the
                # capture pass (chunk reset clears it; replay runs no capture hooks), so in
                # replay iterations this pre-reload behaves as without the switch.
                and not getattr(next_backward_chunk, "_cross_chunk_prefetched", False)
            ):
                next_backward_chunk.pre_reload_last_layer()

    def on_group_commit_backward(self, name, group=None):
        """
        Called at the end of a layer group's backward pass.
        Ensures correct chunk is active and synchronizes reloads.

        ``group`` is the committed group when the forward commit knew it. With
        DSV4_ATTN_RELOAD_AHEAD, reloads run ahead of the name order, so the reload awaited is
        matched by identity; otherwise by name (the oldest reload of that name).
        """
        if not self.do_offload:
            return
        debug_rank("--on_group_commit_backward")
        manager = PipelineOffloadManager.get_instance()
        manager.settle_held_eager_offloads(self)
        if manager._deferred_offloads:
            manager.resolve_deferred_offloads(self)
        cur_backward_chunk = PipelineOffloadManager.get_instance().cur_backward_chunk()
        # Switch to this chunk if it's not already current
        if cur_backward_chunk is not self:
            PipelineOffloadManager.get_instance().pop_backward_chunk(name)
        cur_backward_chunk = PipelineOffloadManager.get_instance().cur_backward_chunk()
        assert cur_backward_chunk is self, f"Chunk mismatch {cur_backward_chunk} {self}"
        match_identity = group is not None and manager.reload_ahead_depth > 0
        # Wait for reload to complete before using tensors. During CUDA graph capture, a
        # reload captured by an earlier callable is ordered by that graph's tail H2D join
        # and its event cannot be awaited here. Reload slots can also place a reload and
        # its consumer in the same captured backward (e.g. GPU-resident groups consuming
        # slots on the last pipeline stage); that graph has no H2D join before the consumer,
        # so the reload event must still be awaited.
        if len(self._reloading_group) > 0:
            capturing = is_graph_capturing()
            graph_task_id = _capturing_graph_task_id() if capturing else None
            for reloading_group in self._reloading_group:
                if match_identity:
                    matches = reloading_group is group
                else:
                    matches = reloading_group._name == name
                if matches:
                    if not capturing or (
                        graph_task_id is not None
                        and reloading_group._reload_graph_task_id == graph_task_id
                    ):
                        reloading_group.wait_reload_event(torch.cuda.current_stream())
                    self._reloading_group.remove(reloading_group)
                    break

    def on_group_start_forward(self, name, external_tensors=None):
        """
        Called at the start of a layer group's forward pass.
        Increments group index and prepares for offloading.

        With DSV4_ATTN_OFFLOAD_V2, ``external_tensors`` are region inputs that stay alive
        outside the group; the group keeps their storages, and every alias of them, on GPU.
        """
        if not self.do_offload:
            return
        debug_rank(f"--on_group_start_forward {name}")
        # DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH: no held copy outlives the next group start.
        PipelineOffloadManager.get_instance().flush_held_eager_offloads()
        self._offloaded_group_index = self._offloaded_group_index + 1
        if self.is_warmup:
            self.offload_groups.append(OffloadTensorGroup(name))
            self._max_group_size = max(self._max_group_size, self._offloaded_group_index)
            debug_rank(f"max group size {self._max_group_size}")
        else:
            for group in self.offload_groups[self._offloaded_group_index - 1 :]:
                if group._name == name:
                    break
                self._offloaded_group_index = self._offloaded_group_index + 1
        self._tensor_count_current_group = 0
        group = self.offload_groups[self._offloaded_group_index - 1]
        if self._attn_offload_v2:
            # Storage pointers of the tensors alive now; recorded afresh every forward.
            group.external_storage_keys = {
                key for tensor in (external_tensors or ()) for key in _storage_keys(tensor)
            }
        manager = PipelineOffloadManager.get_instance()
        if manager._deferred_offloads and manager._graph_capture_unit is None:
            # Deferred copies are issued only by a registered capture; any other forward
            # group start settles them (keeps their groups on GPU) instead.
            manager.resolve_deferred_offloads()
        manager.note_group_capture_unit(self, group)
        self._groups_to_offload.append(group)
        debug_rank(f"groups to offload {self._groups_to_offload}")
        return group

    def on_group_start_backward(self, current_group=None):
        """
        Called when backward reaches the group's forward-start marker.
        The group's internal backward has run; preload the next backward group.
        """
        if not self.do_offload:
            return
        debug_rank(f"--on_group_start_backward {self}")
        manager = PipelineOffloadManager.get_instance()
        manager.settle_held_eager_offloads(self)
        if manager._deferred_offloads:
            manager.resolve_deferred_offloads(self)
        self.h2d_stream.wait_stream(torch.cuda.current_stream())
        # The forward-start marker runs after this group's internal backward.
        # At backward entry, a GPU-resident final group may still have its slot
        # queued. Remove it before scheduling the next group. If an earlier
        # pre_reload_last_layer()/bulk_reload() already consumed it, the top is
        # a different group and must be left for bulk_reload() below.
        if (
            current_group is not None
            and len(self._groups_to_reload) > 0
            and self._groups_to_reload[-1] is current_group
        ):
            # A completed backward group must not retain CPU-backed tensors.
            assert not self._group_has_offloaded_tensor(current_group), (
                f"Group {current_group._name} still has offloaded tensors queued after "
                "its backward pass."
            )
            self._groups_to_reload.pop()
        if (
            self._groups_to_reload
            and self._groups_to_reload[-1].capture_unit is not None
            and manager.reload_ahead_owns_current_backward()
        ):
            # DSV4_ATTN_RELOAD_AHEAD: this backward graph's start issued the captured reloads;
            # the remaining captured slots belong to later backward graphs' starts.
            return
        self.bulk_reload()


def fine_grained_offloading_disable_offload():
    """Disable the offload."""
    debug_rank("fine_grained_offloading_disable_offload")
    PipelineOffloadManager.get_instance().disable_offload()


def fine_grained_offloading_enable_offload():
    """Enable the offload."""
    debug_rank("fine_grained_offloading_enable_offload")
    PipelineOffloadManager.get_instance().enable_offload()


class FineGrainedOffloadingGroupCommitFunction(torch.autograd.Function):
    """
    Identity operation that marks the end of a layer group for offload synchronization.
    Triggers offload during forward and synchronizes reload during backward.
    """

    @staticmethod
    def forward(ctx, tensor, cur_forward_chunk, name, forced_released_tensors, delay_offload):
        # pylint: disable=missing-function-docstring
        debug_rank("FineGrainedOffloadingGroupCommitFunction forward")

        group = None
        if delay_offload and PipelineOffloadManager.get_instance().defer_group_commits:
            # Queue eligible D2H work until the caller flushes the delayed groups.
            PipelineOffloadManager.get_instance().push_offload_groups(
                cur_forward_chunk.on_group_commit_forward, name, forced_released_tensors
            )
        else:
            group = cur_forward_chunk.on_group_commit_forward(name, forced_released_tensors)
        ctx.cpu_offload_handler = cur_forward_chunk
        ctx.name = name
        # The committed group, when known now (not for queued delayed commits).
        ctx.offload_group = group
        return tensor

    @staticmethod
    def backward(ctx, *grad_output):
        # pylint: disable=missing-function-docstring
        debug_rank("FineGrainedOffloadingGroupCommitFunction backward")

        cpu_offload_handler = ctx.cpu_offload_handler
        cpu_offload_handler.on_group_commit_backward(ctx.name, ctx.offload_group)
        return grad_output + (None, None, None, None)


def fine_grained_offloading_group_offload(
    tensor, name, forced_released_tensors=None, delay_offload=False
):
    """
    Specify the tensors to be released after offloading.
    forced_released_tensors is a list of tensors to be released after offloading.
    The tensors will be untyped_storage().resize_(0) after offloading.
    Note: specify the tensors only when they are not automatically released by torch gc.
    """
    # Be permissive: callers may pass a tuple/list of outputs (e.g., (q, k, v)).
    # We only need to insert a single identity op into the autograd graph; applying
    # it to the first tensor output is sufficient and keeps callers' code minimal.
    if forced_released_tensors is None:
        forced_released_tensors = []
    if isinstance(tensor, tuple):
        if len(tensor) == 0:
            return tensor
        offloaded0 = fine_grained_offloading_group_offload(
            tensor[0],
            name=name,
            forced_released_tensors=forced_released_tensors,
            delay_offload=delay_offload,
        )
        return (offloaded0,) + tensor[1:]
    if isinstance(tensor, list):
        if len(tensor) == 0:
            return tensor
        offloaded0 = fine_grained_offloading_group_offload(
            tensor[0],
            name=name,
            forced_released_tensors=forced_released_tensors,
            delay_offload=delay_offload,
        )
        return [offloaded0] + tensor[1:]

    cur_forward_chunk = PipelineOffloadManager.get_instance().cur_forward_chunk()
    if cur_forward_chunk is None:
        return tensor
    return FineGrainedOffloadingGroupCommitFunction.apply(
        tensor, cur_forward_chunk, name, forced_released_tensors, delay_offload
    )


def fine_grained_offloading_group_flush_delayed_groups():
    """Flush the delayed groups."""
    debug_rank("fine_grained_offloading_group_flush_delayed_groups")
    PipelineOffloadManager.get_instance().flush_delayed_groups()


class FineGrainedOffloadingGroupStartFunction(torch.autograd.Function):
    """
    Identity operation that marks the start of a layer group for offload/reload.
    Prepares for offload during forward and triggers reload during backward.
    """

    @staticmethod
    def forward(ctx, tensor, cpu_offload_handler, name, external_tensors=None):
        # pylint: disable=missing-function-docstring
        ctx.cpu_offload_handler = cpu_offload_handler
        debug_rank("FineGrainedOffloadingGroupStartFunction forward")

        ctx.offload_group = cpu_offload_handler.on_group_start_forward(name, external_tensors)
        # return the identical tensor
        return tensor

    @staticmethod
    def backward(ctx, grad_output):
        # pylint: disable=missing-function-docstring
        debug_rank("FineGrainedOffloadingGroupStartFunction backward")
        cpu_offload_handler = ctx.cpu_offload_handler
        cpu_offload_handler.on_group_start_backward(ctx.offload_group)
        return grad_output, None, None, None


def fine_grained_offloading_group_start(tensor, name=None, external_tensors=None):
    """Mark the start of a layer group and prepare for offload/reload.

    ``external_tensors`` (DSV4_ATTN_OFFLOAD_V2 only) are region inputs held outside the group.
    """
    cur_forward_chunk = PipelineOffloadManager.get_instance().pop_forward_chunk(name=name)
    if cur_forward_chunk is None:
        return tensor
    if external_tensors is None:
        return FineGrainedOffloadingGroupStartFunction.apply(tensor, cur_forward_chunk, name)
    # A list is opaque to autograd; only its storage pointers are recorded.
    return FineGrainedOffloadingGroupStartFunction.apply(
        tensor, cur_forward_chunk, name, list(external_tensors)
    )


class FineGrainedActivationOffloadingInterface:
    """Interface for fine-grained activation offloading."""

    def __init__(self, offload: bool, tensor: torch.Tensor, name: str, external_tensors=None):
        self.offload = offload
        self.tensor = tensor
        self.name = name
        # Region inputs held outside the group (DSV4_ATTN_OFFLOAD_V2): kept on GPU, not copied.
        self.external_tensors = external_tensors

    def __enter__(self):
        """Enter context manager to enable activation offloading hooks."""
        if self.offload:
            self.tensor = fine_grained_offloading_group_start(
                self.tensor, self.name, external_tensors=self.external_tensors
            )
            PipelineOffloadManager.get_instance().__enter__()
        return self.tensor

    def __exit__(self, *args: Any):
        """Exit context manager to disable activation offloading hooks."""
        if self.offload:
            PipelineOffloadManager.get_instance().__exit__()

    @staticmethod
    def init_chunk_handler(
        pp_rank,
        vp_size,
        vp_stage,
        min_offloaded_tensor_size,
        delta_offload_bytes_across_pp_ranks,
        activation_offload_fraction,
        max_inflight_offloads: Optional[int] = None,
        buffer_size_gib: float = 0.0,
    ):
        """Initialize the chunk handler, called at the start of a microbatch forward pass."""
        PipelineOffloadManager.get_instance().init_model_chunk_offload_handler(
            pp_rank,
            vp_size,
            vp_stage,
            min_offloaded_tensor_size,
            delta_offload_bytes_across_pp_ranks,
            activation_offload_fraction,
            max_inflight_offloads=max_inflight_offloads,
            buffer_size_gib=buffer_size_gib,
        )

    @staticmethod
    def get_context(flag):
        """Get the fine-grained offload context"""
        return PipelineOffloadManager.get_instance() if flag else nullcontext()

    def group_offload(self, tensor, forced_released_tensors=None, delay_offload=False):
        """Group offload the tensors."""
        if self.offload:
            return fine_grained_offloading_group_offload(
                tensor, self.name, forced_released_tensors, delay_offload
            )
        return tensor

    @staticmethod
    def mark_not_offload(tensor: torch.Tensor):
        """Mark the tensor as not offloadable."""
        PipelineOffloadManager.get_instance().mark_not_offload(tensor)

    @staticmethod
    def reset(process_group: Optional[torch.distributed.ProcessGroup] = None):
        """Reset the chunk handler."""
        PipelineOffloadManager.get_instance().reset(process_group=process_group)

    @staticmethod
    def check_graph_schedule(num_microbatches: int) -> None:
        """Before a pipeline schedule runs: fail if CUDA graphs that baked a cross-chunk
        prefetch (DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH) were captured for another microbatch
        count than ``num_microbatches`` (the count this schedule runs, e.g. after packing)."""
        PipelineOffloadManager.get_instance().check_graph_schedule(num_microbatches)

    @staticmethod
    def reset_instance():
        """Reset the singleton instance."""
        PipelineOffloadManager.reset_instance()

    @staticmethod
    def flush_delayed_groups():
        """Flush the delayed groups."""
        PipelineOffloadManager.get_instance().flush_delayed_groups()

    @staticmethod
    def disable_offload():
        """Disable the offload."""
        PipelineOffloadManager.get_instance().disable_offload()

    @staticmethod
    def enable_offload():
        """Enable the offload."""
        PipelineOffloadManager.get_instance().enable_offload()
