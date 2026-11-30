# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DSV4 CP-SYM (opt-in, ``DSV4_CPSYM=1``): symmetric-memory kernels for two latency-bound
context-parallel collectives of the DSv4 proxy.

* ``boundary_exchange``: the CP left-boundary P2P (``cp_utils._LeftBoundaryExchange``). Rank r
  pushes its rows into the receiving neighbour's symmetric buffer with NVLink stores and sets a
  per-block flag there; the receiver waits on the flag, copies the rows out and acknowledges, so
  the sender can reuse the buffer next call. One kernel launch per call, no NCCL.
* ``all_reduce_int_``: the router ``tokens_per_expert`` all-reduce (int64, a few hundred
  entries). One-shot push all-reduce in one CTA: every rank writes its vector into a slot of each
  peer's buffer, flags it, waits for every peer's slot and sums. Integer sum, so it is exact.

Both use unicast loads/stores through the peer mappings of ``torch.distributed._symmetric_memory``
(no multicast / NVLS, which the Rubin NCCL settings disable). Flags are self-resetting
(a release store of 1 signals; the consumer spins with acquire loads and stores 0 back), so a captured CUDA graph replays without host-side
state. Buffers are allocated once per (group, purpose, size) on the first (eager) call and reused;
allocating inside CUDA-graph capture raises.

Sub-flags: ``DSV4_CPSYM_P2P`` and ``DSV4_CPSYM_AR`` default to ``DSV4_CPSYM``.
The Triton code follows MCore's ``inference/communication/torch_symm_triton`` signal-pad pattern.
"""

import os
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    from unittest.mock import MagicMock

    from megatron.core.utils import null_decorator

    triton = MagicMock()
    tl = MagicMock()
    triton.jit = null_decorator

try:
    import torch.distributed._symmetric_memory as symm_mem

    HAVE_SYMM_MEM = True
except ImportError:  # pragma: no cover
    symm_mem = None
    HAVE_SYMM_MEM = False


def _env_flag(name: str) -> bool:
    master = os.environ.get("DSV4_CPSYM", "0") == "1"
    v = os.environ.get(name)
    return master if v is None else v == "1"


# Resolved on first use; unit tests may set these module attributes directly.
P2P_ENABLED: Optional[bool] = None
AR_ENABLED: Optional[bool] = None
# CTAs (0 = one CTA per P2P_BLOCK words), words (int64) per CTA iteration, warps per CTA.
P2P_BLOCKS = int(os.environ.get("DSV4_CPSYM_P2P_BLOCKS", "0"))
P2P_BLOCK = int(os.environ.get("DSV4_CPSYM_P2P_BLOCK", "4096"))
P2P_WARPS = int(os.environ.get("DSV4_CPSYM_P2P_WARPS", "16"))


def p2p_enabled() -> bool:
    """Whether the symmetric-memory CP boundary exchange is on."""
    global P2P_ENABLED
    if P2P_ENABLED is None:
        P2P_ENABLED = _env_flag("DSV4_CPSYM_P2P")
    return P2P_ENABLED


def ar_enabled() -> bool:
    """Whether the symmetric-memory int all-reduce for tokens_per_expert is on."""
    global AR_ENABLED
    if AR_ENABLED is None:
        AR_ENABLED = _env_flag("DSV4_CPSYM_AR")
    return AR_ENABLED


@triton.jit
def get_flat_tid():
    """Flat thread index within the CTA (same as torch_symm_triton.utils.get_flat_tid)."""
    tid_x, tid_y, tid_z = tl.inline_asm_elementwise(
        """
        mov.u32 $0, %tid.x;
        mov.u32 $1, %tid.y;
        mov.u32 $2, %tid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    ntid_x, ntid_y, _ = tl.inline_asm_elementwise(
        """
        mov.u32 $0, %ntid.x;
        mov.u32 $1, %ntid.y;
        mov.u32 $2, %ntid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    return tid_z * ntid_y * ntid_x + tid_y * ntid_x + tid_x


@triton.jit
def sync_threads():
    """CTA barrier."""
    tl.inline_asm_elementwise("bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


# =============================================================================
# Flag primitives (one thread per lane; lanes with pred == 0 do nothing)
# =============================================================================


@triton.jit
def _signal(addrs, pred, tag: tl.constexpr):
    """Set a (possibly remote) flag to 1 with a system-scope release store. The protocol
    guarantees the flag is 0 here: it is only set again after the consumer's acknowledgement."""
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .pred  %p<2>;
            setp.ne.u32 %p1, $2, 0;
            @%p1 st.release.sys.global.u32 [$1], 1;
            mov.u32 $0, 0;
        }}
        """,
        "=r, l, r",
        [addrs, pred],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait(addrs, pred, tag: tl.constexpr):
    """Spin on a local flag with system-scope acquire loads until it is 1, then reset it to 0
    (self-resetting, so a replayed CUDA graph needs no host-side state)."""
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<2>;
            setp.ne.u32 %p1, $2, 0;
            @!%p1 bra wait_done_{tag};
            wait_loop_{tag}:
                ld.acquire.sys.global.u32 %tmp32_0, [$1];
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_loop_{tag};
            st.relaxed.sys.global.u32 [$1], 0;
            wait_done_{tag}:
            mov.u32 $0, 0;
        }}
        """,
        "=r, l, r",
        [addrs, pred],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


# =============================================================================
# Point-to-point push (boundary exchange)
# =============================================================================


@triton.jit
def _p2p_push_kernel(
    src_ptr,  # int64 words to send (unused without a receiver)
    out_ptr,  # int64 words received (unused without a sender unless zero_out)
    my_buf,  # this rank's symmetric buffer (data words, then int32 flags)
    send_buf,  # the receiver's buffer, mapped into this process
    recv_buf,  # the sender's buffer, mapped into this process (for its ack flags)
    n_words,
    chunk,  # words per CTA (multiple of BLOCK)
    flag_off_words,  # flag region offset in int64 words from the buffer base
    has_send,
    has_recv,
    zero_out,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    nb = tl.num_programs(0)
    tid = get_flat_tid()
    lane = tl.arange(0, 2)
    lane0 = (lane == 0).to(tl.int32)
    my_flags = (my_buf + flag_off_words).to(tl.pointer_type(tl.int32))
    start = b * chunk
    offs = tl.arange(0, BLOCK)

    if has_send != 0:
        peer_flags = (send_buf + flag_off_words).to(tl.pointer_type(tl.int32))
        # 1. The receiver has consumed the previous contents of this block's slot.
        if tid < 2:
            _wait(my_flags + nb + b + lane * 0, lane0, "ack")
        sync_threads()
        # 2. Push this block's words into the receiver's buffer.
        for off in range(0, chunk, BLOCK):
            idx = start + off + offs
            m = idx < n_words
            v = tl.load(src_ptr + idx, mask=m)
            tl.store(send_buf + idx, v, mask=m)
        sync_threads()
        # 3. Data-ready flag in the receiver's flag region.
        if tid < 2:
            _signal(peer_flags + b + lane * 0, lane0, "data")

    if has_recv != 0:
        src_flags = (recv_buf + flag_off_words).to(tl.pointer_type(tl.int32))
        if tid < 2:
            _wait(my_flags + b + lane * 0, lane0, "data")
        sync_threads()
        for off in range(0, chunk, BLOCK):
            idx = start + off + offs
            m = idx < n_words
            v = tl.load(my_buf + idx, mask=m, cache_modifier=".cv")
            tl.store(out_ptr + idx, v, mask=m)
        sync_threads()
        # Acknowledge: the sender may overwrite this block's slot.
        if tid < 2:
            _signal(src_flags + nb + b + lane * 0, lane0, "ack")
    elif zero_out != 0:
        for off in range(0, chunk, BLOCK):
            idx = start + off + offs
            m = idx < n_words
            tl.store(out_ptr + idx, tl.zeros([BLOCK], dtype=tl.int64), mask=m)


class _P2PBuffer:
    """Symmetric buffer + flags for one (group, purpose, byte size)."""

    def __init__(self, group, n_words: int, n_blocks: int, send_to: int, recv_from: int):
        if not HAVE_SYMM_MEM:
            raise RuntimeError("DSV4_CPSYM: torch.distributed._symmetric_memory is unavailable")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DSV4_CPSYM: symmetric buffer must be allocated before CUDA-graph capture"
            )
        self.n_words = n_words
        self.n_blocks = n_blocks
        # Flags: [n_blocks data][n_blocks ack] int32, padded to int64 words.
        self.flag_off_words = n_words
        flag_words = (2 * n_blocks * 4 + 7) // 8
        _enable_group(group)
        self.buf = symm_mem.empty(n_words + flag_words, dtype=torch.int64, device="cuda")
        flags = self.buf[n_words:].view(torch.int32)[: 2 * n_blocks]
        flags.zero_()
        if send_to >= 0:
            flags[n_blocks:].fill_(1)  # the receiver's slot starts out free
        torch.cuda.synchronize()
        self.hdl = symm_mem.rendezvous(self.buf, group.group_name)
        total = self.buf.numel()
        # Peer buffers mapped into this process, as typed tensors (16-byte aligned pointers).
        self.send_buf = (
            self.hdl.get_buffer(send_to, (total,), torch.int64) if send_to >= 0 else self.buf
        )
        self.recv_buf = (
            self.hdl.get_buffer(recv_from, (total,), torch.int64) if recv_from >= 0 else self.buf
        )
        self.has_send = 1 if send_to >= 0 else 0
        self.has_recv = 1 if recv_from >= 0 else 0
        torch.cuda.synchronize()
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
        torch.cuda.synchronize()


_P2P_BUFFERS: Dict[Tuple, _P2PBuffer] = {}


def _enable_group(group):
    """Older torch needs symmetric memory enabled per group; newer torch deprecates the call."""
    fn = getattr(symm_mem, "enable_symm_mem_for_group", None)
    if fn is None:
        return
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        try:
            fn(group.group_name)
        except Exception:  # already enabled
            pass


def p2p_push(
    send: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    group,
    send_to: int,
    recv_from: int,
    purpose: str,
    zero_out: bool = False,
):
    """Send ``send`` to group rank ``send_to`` and receive into ``out`` from ``recv_from``.

    Ranks are group-local; -1 means none. ``send`` and ``out`` have the same byte size on every
    rank of the group (a byte size that is a multiple of 8). With ``zero_out`` and no sender,
    ``out`` is zero-filled by the kernel.
    """
    ref = send if send is not None else out
    nbytes = ref.numel() * ref.element_size()
    assert nbytes % 8 == 0, nbytes
    n_words = nbytes // 8
    block = P2P_BLOCK
    nb = P2P_BLOCKS if P2P_BLOCKS > 0 else -(-n_words // block)
    chunk = -(-n_words // nb)
    chunk = -(-chunk // block) * block
    key = (group.group_name, purpose, n_words, nb)
    st = _P2P_BUFFERS.get(key)
    if st is None:
        st = _P2PBuffer(group, n_words, nb, send_to, recv_from)
        _P2P_BUFFERS[key] = st
    src = send.view(-1).view(torch.int64) if send is not None else st.buf
    dst = out.view(-1).view(torch.int64) if out is not None else st.buf
    assert (st.has_send == 1) == (send_to >= 0) and (st.has_recv == 1) == (recv_from >= 0)
    _p2p_push_kernel[(nb,)](
        src,
        dst,
        st.buf,
        st.send_buf,
        st.recv_buf,
        n_words,
        chunk,
        st.flag_off_words,
        st.has_send,
        st.has_recv,
        1 if zero_out else 0,
        BLOCK=block,
        num_warps=P2P_WARPS,
    )


@triton.jit
def _p2p_push2_kernel(
    src0,
    out0,
    my0,
    send0,
    recv0,
    has_send0,
    has_recv0,
    zero_out0,
    src1,
    out1,
    my1,
    send1,
    recv1,
    has_send1,
    has_recv1,
    zero_out1,
    n_words,
    chunk,
    flag_off_words,
    BLOCK: tl.constexpr,
):
    """Two independent ``_p2p_push_kernel`` transfers (own buffers and flags) in one launch.

    Block b moves chunk b of both directions: both send phases first (each waits only on
    the ack of the previous call), then both receive phases, so one direction's flag round
    trip overlaps the other's and the launch count halves. The per-direction protocol is
    exactly the single-direction kernel's.
    """
    b = tl.program_id(0)
    nb = tl.num_programs(0)
    tid = get_flat_tid()
    lane = tl.arange(0, 2)
    lane0 = (lane == 0).to(tl.int32)
    flags0 = (my0 + flag_off_words).to(tl.pointer_type(tl.int32))
    flags1 = (my1 + flag_off_words).to(tl.pointer_type(tl.int32))
    start = b * chunk
    offs = tl.arange(0, BLOCK)

    # Send phases (direction 0, then 1).
    if has_send0 != 0:
        peer_flags0 = (send0 + flag_off_words).to(tl.pointer_type(tl.int32))
        if tid < 2:
            _wait(flags0 + nb + b + lane * 0, lane0, "ack0")
        sync_threads()
        for off in range(0, chunk, BLOCK):
            idx = start + off + offs
            m = idx < n_words
            v = tl.load(src0 + idx, mask=m)
            tl.store(send0 + idx, v, mask=m)
        sync_threads()
        if tid < 2:
            _signal(peer_flags0 + b + lane * 0, lane0, "data0")
    if has_send1 != 0:
        peer_flags1 = (send1 + flag_off_words).to(tl.pointer_type(tl.int32))
        if tid < 2:
            _wait(flags1 + nb + b + lane * 0, lane0, "ack1")
        sync_threads()
        for off in range(0, chunk, BLOCK):
            idx = start + off + offs
            m = idx < n_words
            v = tl.load(src1 + idx, mask=m)
            tl.store(send1 + idx, v, mask=m)
        sync_threads()
        if tid < 2:
            _signal(peer_flags1 + b + lane * 0, lane0, "data1")

    # Receive phases.
    if has_recv0 != 0:
        src_flags0 = (recv0 + flag_off_words).to(tl.pointer_type(tl.int32))
        if tid < 2:
            _wait(flags0 + b + lane * 0, lane0, "rdata0")
        sync_threads()
        for off in range(0, chunk, BLOCK):
            idx = start + off + offs
            m = idx < n_words
            v = tl.load(my0 + idx, mask=m, cache_modifier=".cv")
            tl.store(out0 + idx, v, mask=m)
        sync_threads()
        if tid < 2:
            _signal(src_flags0 + nb + b + lane * 0, lane0, "rack0")
    elif zero_out0 != 0:
        for off in range(0, chunk, BLOCK):
            idx = start + off + offs
            m = idx < n_words
            tl.store(out0 + idx, tl.zeros([BLOCK], dtype=tl.int64), mask=m)
    if has_recv1 != 0:
        src_flags1 = (recv1 + flag_off_words).to(tl.pointer_type(tl.int32))
        if tid < 2:
            _wait(flags1 + b + lane * 0, lane0, "rdata1")
        sync_threads()
        for off in range(0, chunk, BLOCK):
            idx = start + off + offs
            m = idx < n_words
            v = tl.load(my1 + idx, mask=m, cache_modifier=".cv")
            tl.store(out1 + idx, v, mask=m)
        sync_threads()
        if tid < 2:
            _signal(src_flags1 + nb + b + lane * 0, lane0, "rack1")
    elif zero_out1 != 0:
        for off in range(0, chunk, BLOCK):
            idx = start + off + offs
            m = idx < n_words
            tl.store(out1 + idx, tl.zeros([BLOCK], dtype=tl.int64), mask=m)


def _p2p_state(ref: torch.Tensor, group, send_to: int, recv_from: int, purpose: str):
    nbytes = ref.numel() * ref.element_size()
    assert nbytes % 8 == 0, nbytes
    n_words = nbytes // 8
    block = P2P_BLOCK
    nb = P2P_BLOCKS if P2P_BLOCKS > 0 else -(-n_words // block)
    chunk = -(-n_words // nb)
    chunk = -(-chunk // block) * block
    key = (group.group_name, purpose, n_words, nb)
    st = _P2P_BUFFERS.get(key)
    if st is None:
        st = _P2PBuffer(group, n_words, nb, send_to, recv_from)
        _P2P_BUFFERS[key] = st
    assert (st.has_send == 1) == (send_to >= 0) and (st.has_recv == 1) == (recv_from >= 0)
    return st, n_words, nb, chunk


def p2p_push2(dir0: Tuple, dir1: Tuple, group):
    """Two :func:`p2p_push` transfers of equal byte size in one kernel launch.

    Each direction is ``(send, out, send_to, recv_from, purpose, zero_out)`` with the
    :func:`p2p_push` meaning (group-local ranks, -1 for none) and its own symmetric buffer
    and flags (keyed on ``purpose``), so the protocol per direction is unchanged. Used by
    the DSV4_ZZ head/tail boundary exchange (head chain r -> r+1 and tail chain r -> r-1).
    """
    states = []
    for send, out, send_to, recv_from, purpose, _ in (dir0, dir1):
        ref = send if send is not None else out
        states.append(_p2p_state(ref, group, send_to, recv_from, purpose))
    (st0, n0, nb0, chunk0), (st1, n1, nb1, chunk1) = states
    if (n0, nb0, chunk0) != (n1, nb1, chunk1) or st0.flag_off_words != st1.flag_off_words:
        raise ValueError("p2p_push2 needs equal byte sizes in both directions")
    args = []
    for (send, out, _, _, _, zero_out), st in ((dir0, st0), (dir1, st1)):
        args += [
            send.view(-1).view(torch.int64) if send is not None else st.buf,
            out.view(-1).view(torch.int64) if out is not None else st.buf,
            st.buf,
            st.send_buf,
            st.recv_buf,
            st.has_send,
            st.has_recv,
            1 if zero_out else 0,
        ]
    _p2p_push2_kernel[(nb0,)](
        *args, n0, chunk0, st0.flag_off_words, BLOCK=P2P_BLOCK, num_warps=P2P_WARPS
    )


def boundary_forward(tensor: torch.Tensor, d_window: int, group) -> torch.Tensor:
    """Symmetric-memory form of the forward boundary exchange: rows ``tensor[-d_window:]`` go
    to rank r+1; rank r receives rank r-1's rows (zeros on rank 0)."""
    cp_size, cp_rank = group.size(), group.rank()
    boundary = torch.empty((d_window,) + tuple(tensor.shape[1:]), dtype=tensor.dtype,
                           device=tensor.device)
    send_to = cp_rank + 1 if cp_rank + 1 < cp_size else -1
    recv_from = cp_rank - 1 if cp_rank > 0 else -1
    send = tensor[-d_window:].contiguous() if send_to >= 0 else None
    p2p_push(send, boundary, group, send_to, recv_from, "bx_fwd", zero_out=True)
    return boundary


def boundary_backward(grad_boundary: torch.Tensor, group) -> Optional[torch.Tensor]:
    """Symmetric-memory form of the backward boundary exchange: ``grad_boundary`` goes to rank
    r-1; returns the gradient received from rank r+1 (None on the last rank)."""
    cp_size, cp_rank = group.size(), group.rank()
    send_to = cp_rank - 1 if cp_rank > 0 else -1
    recv_from = cp_rank + 1 if cp_rank + 1 < cp_size else -1
    recv = grad_boundary.new_empty(grad_boundary.shape) if recv_from >= 0 else None
    send = grad_boundary.contiguous() if send_to >= 0 else None
    p2p_push(send, recv, group, send_to, recv_from, "bx_bwd")
    return recv


def p2p_eligible(nbytes: int, group) -> bool:
    """Same answer on every rank of the group for a given shape."""
    return HAVE_SYMM_MEM and group.size() > 1 and nbytes % 8 == 0


# =============================================================================
# One-shot integer all-reduce (tokens_per_expert)
# =============================================================================


@triton.jit
def _ar_int_kernel(
    x_ptr,  # int64[n], reduced in place
    buf_ptrs,
    n,
    flag_off_words,
    rank,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tid = get_flat_tid()
    peers = tl.arange(0, WORLD)
    not_me = (peers != rank).to(tl.int32)
    bases = buf_ptrs.to(tl.pointer_type(tl.uint64))
    my_base = tl.load(bases + rank).to(tl.pointer_type(tl.int64))
    my_flags = (my_base + flag_off_words).to(tl.pointer_type(tl.int32))
    peer_bases = tl.load(bases + peers).to(tl.pointer_type(tl.int64))
    peer_flags = (peer_bases + flag_off_words).to(tl.pointer_type(tl.int32))
    # 1. Every peer has consumed my previous slot in its buffer.
    if tid < WORLD:
        _wait(my_flags + WORLD + peers, not_me, "ack")
    sync_threads()
    offs = tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x_ptr + offs, mask=m, other=0)
    # 2. Push my vector into slot `rank` of every peer.
    for p in tl.static_range(WORLD):
        if p != rank:
            pb = tl.load(bases + p).to(tl.pointer_type(tl.int64))
            tl.store(pb + rank * BLOCK + offs, v, mask=m)
    sync_threads()
    if tid < WORLD:
        _signal(peer_flags + rank, not_me, "data")
        _wait(my_flags + peers, not_me, "data")
    sync_threads()
    acc = v
    for p in tl.static_range(WORLD):
        if p != rank:
            acc += tl.load(my_base + p * BLOCK + offs, mask=m, other=0, cache_modifier=".cv")
    tl.store(x_ptr + offs, acc, mask=m)
    sync_threads()
    if tid < WORLD:
        _signal(peer_flags + WORLD + rank, not_me, "ack")


class _ARBuffer:
    def __init__(self, group, block: int):
        if not HAVE_SYMM_MEM:
            raise RuntimeError("DSV4_CPSYM: torch.distributed._symmetric_memory is unavailable")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DSV4_CPSYM: symmetric buffer must be allocated before CUDA-graph capture"
            )
        w = group.size()
        self.block = block
        self.flag_off_words = w * block
        flag_words = (2 * w * 4 + 7) // 8
        _enable_group(group)
        self.buf = symm_mem.empty(w * block + flag_words, dtype=torch.int64, device="cuda")
        flags = self.buf[w * block :].view(torch.int32)[: 2 * w]
        flags.zero_()
        flags[w:].fill_(1)  # every peer's slot starts out free
        flags[w + group.rank()] = 0  # own lane unused
        torch.cuda.synchronize()
        self.hdl = symm_mem.rendezvous(self.buf, group.group_name)
        self.buf_ptrs = self.hdl.buffer_ptrs_dev
        torch.cuda.synchronize()
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
        torch.cuda.synchronize()


_AR_BUFFERS: Dict[Tuple, _ARBuffer] = {}


def ar_eligible(t: torch.Tensor, group) -> bool:
    """Same answer on every rank of the group for a given dtype/shape."""
    w = group.size()
    return (
        HAVE_SYMM_MEM
        and w > 1
        and (w & (w - 1)) == 0
        and t.dtype == torch.int64
        and t.numel() <= 4096
    )


def all_reduce_int_(t: torch.Tensor, group) -> torch.Tensor:
    """In-place sum all-reduce of a contiguous int64 tensor (same semantics as
    ``mappings._reduce``: a non-contiguous input is copied and the copy is returned)."""
    t = t.contiguous()
    block = max(128, triton.next_power_of_2(t.numel()))
    key = (group.group_name, block)
    st = _AR_BUFFERS.get(key)
    if st is None:
        st = _ARBuffer(group, block)
        _AR_BUFFERS[key] = st
    _ar_int_kernel[(1,)](
        t, st.buf_ptrs, t.numel(), st.flag_off_words, group.rank(),
        WORLD=group.size(), BLOCK=block, num_warps=4,
    )
    return t
