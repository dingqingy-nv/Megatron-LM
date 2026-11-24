# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The CGG backend's weight refresh (``_refresh_rowwise`` / ``_refresh_columnwise``) against the byte permutes it
replaced, bitwise: the tiled transpose of the FC2 columnwise^T codes (each CGG_FC2T_TRANSPOSE kernel), the one-copy
swizzle of the transposed columnwise scales and the int32-word swizzle of compact scales (plus their byte fallbacks for
unaligned or non-contiguous scales). DSV4 Pro expert shape, 6 local experts, one GPU; no CGG hook needed (the driver's
LayerWeights is stood in by plain buffers). Prints old vs new GPU time per layer (CUDA-graph replays: no launch
overhead), and per transpose kernel.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.moe.megakernel.cgg import backend

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

E, H, I = 6, 7168, 3072
I2 = 2 * I


def _swizzle_ref(compact, out):
    """backend._swizzle before the int32 path (e94c8e0fa)."""
    rows, blocks = compact.shape
    out.view(rows // 128, blocks // 4, 32, 4, 4).copy_(
        compact.reshape(rows // 128, 4, 32, blocks // 4, 4).permute(0, 3, 2, 1, 4)
    )


def _columnwise_ref(weights, fc1_weights, fc2_weights):
    """backend._refresh_columnwise before TE's transpose (e94c8e0fa)."""
    u8 = lambda t: t.view(torch.uint8)
    for e, (w1, w2) in enumerate(zip(fc1_weights, fc2_weights)):
        _swizzle_ref(
            w1._columnwise_scale_inv.view(I2 // 32, H).t(),
            weights.fc1_t_atoms[e * H * I2 // 32 : (e + 1) * H * I2 // 32],
        )
        u8(weights.fc2_t)[e * I : (e + 1) * I].copy_(u8(w2._columnwise_data).view(H, I).t())
        _swizzle_ref(
            w2._columnwise_scale_inv.view(H // 32, I).t(),
            weights.fc2_t_atoms[e * I * H // 32 : (e + 1) * I * H // 32],
        )


def _rowwise_ref(weights, fc1_weights, fc2_weights):
    u8 = lambda t: t.view(torch.uint8)
    for e, (w1, w2) in enumerate(zip(fc1_weights, fc2_weights)):
        u8(weights.fc1)[e * I2 : (e + 1) * I2].copy_(u8(w1._rowwise_data).view(I2, H))
        _swizzle_ref(
            w1._rowwise_scale_inv.view(I2, H // 32),
            weights.fc1_atoms[e * I2 * H // 32 : (e + 1) * I2 * H // 32],
        )
        _swizzle_ref(
            w2._rowwise_scale_inv.view(H, I // 32),
            weights.fc2_atoms[e * H * I // 32 : (e + 1) * H * I // 32],
        )


def _layer_weights(device):
    u8 = lambda *shape: torch.zeros(shape, dtype=torch.uint8, device=device)
    return SimpleNamespace(
        fc1=u8(E * I2, H).view(torch.float8_e4m3fn),
        fc1_atoms=u8(E * I2 * H // 32),
        fc2_atoms=u8(E * H * I // 32),
        fc1_t_atoms=u8(E * H * I2 // 32),
        fc2_t=u8(E * I, H).view(torch.float8_e4m3fn),
        fc2_t_atoms=u8(E * I * H // 32),
    )


def _experts(device, generator):
    """Random MXFP8 storage per expert, TE's attribute names: FC1 [2I, H], FC2 [H, I]."""
    b = lambda *shape: torch.randint(
        0, 256, shape, dtype=torch.uint8, device=device, generator=generator
    )
    fc1 = [
        SimpleNamespace(
            _rowwise_data=b(I2, H),
            _rowwise_scale_inv=b(I2, H // 32),
            _columnwise_data=b(I2, H),
            _columnwise_scale_inv=b(I2 // 32, H),
        )
        for _ in range(E)
    ]
    fc2 = [
        SimpleNamespace(
            _rowwise_data=b(H, I),
            _rowwise_scale_inv=b(H, I // 32),
            _columnwise_data=b(H, I),
            _columnwise_scale_inv=b(H // 32, I),
        )
        for _ in range(E)
    ]
    return fc1, fc2


def _same(a, b):
    """Every buffer of two stand-in LayerWeights byte-equal (float8 has no equality op)."""
    return all(
        torch.equal(getattr(a, k).view(torch.uint8), getattr(b, k).view(torch.uint8))
        for k in vars(a)
    )


def _ms(fn, reps=20):
    """GPU time of ``fn`` per call, from CUDA-graph replays."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(reps):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def test_cgg_refresh_matches_byte_permutes(monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(5)
    fc1, fc2 = _experts(device, generator)
    me = SimpleNamespace(intermediate_size=I, hidden_size=H)
    new, ref = _layer_weights(device), _layer_weights(device)

    codes = backend.CGGMegakernel._refresh_columnwise(me, new, fc1, fc2)
    _columnwise_ref(ref, fc1, fc2)
    assert [c.data_ptr() for c in codes] == [w._columnwise_data.data_ptr() for w in fc1]
    fc2_codes = backend.CGGMegakernel._refresh_rowwise(me, new, fc1, fc2)
    _rowwise_ref(ref, fc1, fc2)
    assert [c.data_ptr() for c in fc2_codes] == [w._rowwise_data.data_ptr() for w in fc2]
    torch.cuda.synchronize()
    assert _same(new, ref), {
        k: torch.equal(getattr(new, k).view(torch.uint8), getattr(ref, k).view(torch.uint8))
        for k in vars(new)
    }
    # Every CGG_FC2T_TRANSPOSE kernel writes the same bytes, also on a shape that is not whole 64 x 64 tiles; GPU time
    # of each for the layer's six FC2 experts.
    odd = torch.randint(0, 256, (200, 72), dtype=torch.uint8, device=device, generator=generator)
    transpose_ms = {}
    for impl in ("triton", "te", "torch"):
        monkeypatch.setenv("CGG_FC2T_TRANSPOSE", impl)
        other = _layer_weights(device)
        backend.CGGMegakernel._refresh_columnwise(me, other, fc1, fc2)
        odd_t = torch.empty((72, 200), dtype=torch.uint8, device=device)
        backend._byte_transpose(odd, odd_t)
        torch.cuda.synchronize()
        assert torch.equal(other.fc2_t.view(torch.uint8), ref.fc2_t.view(torch.uint8)), impl
        assert torch.equal(odd_t, odd.t()), impl
        codes = [w._columnwise_data.view(H, I) for w in fc2]
        transpose_ms[impl] = _ms(
            lambda: [
                backend._byte_transpose(c, other.fc2_t.view(torch.uint8)[e * I : (e + 1) * I])
                for e, c in enumerate(codes)
            ]
        )
    monkeypatch.delenv("CGG_FC2T_TRANSPOSE")
    print(
        "\nCGG FC2 columnwise^T transpose per layer (6 experts): "
        + ", ".join(f"{k} {v:.3f} ms" for k, v in transpose_ms.items())
        + " of GPU time; bitwise equal",
        flush=True,
    )

    # The fallbacks: a compact that is not 4-byte aligned (storage offset 1) and a non-contiguous one.
    rows, blocks = 1024, 96
    base = torch.randint(
        0, 256, (rows * blocks + 1,), dtype=torch.uint8, device=device, generator=generator
    )
    unaligned = base[1:].view(rows, blocks)
    transposed = torch.randint(
        0, 256, (blocks, rows), dtype=torch.uint8, device=device, generator=generator
    ).t()
    for compact in (unaligned, transposed, unaligned.contiguous()):
        out, out_ref = torch.empty(rows * blocks, dtype=torch.uint8, device=device), torch.empty(
            rows * blocks, dtype=torch.uint8, device=device
        )
        backend._swizzle(compact, out)
        _swizzle_ref(compact, out_ref)
        assert torch.equal(out, out_ref)
    # The transposed swizzle on non-contiguous scales (a column slice and a transposed view).
    full = torch.randint(
        0, 256, (blocks, rows), dtype=torch.uint8, device=device, generator=generator
    )
    for scales in (full[:, : rows // 2], full.t().contiguous().t()):
        out, out_ref = (
            torch.empty(scales.numel(), dtype=torch.uint8, device=device) for _ in range(2)
        )
        backend._swizzle_transposed(scales, out)
        _swizzle_ref(scales.t(), out_ref)
        assert torch.equal(out, out_ref)

    old_bwd = _ms(lambda: _columnwise_ref(ref, fc1, fc2))
    new_bwd = _ms(lambda: backend.CGGMegakernel._refresh_columnwise(me, new, fc1, fc2))
    old_fwd = _ms(lambda: _rowwise_ref(ref, fc1, fc2))
    new_fwd = _ms(lambda: backend.CGGMegakernel._refresh_rowwise(me, new, fc1, fc2))
    print(
        f"\nCGG refresh per layer ({E} experts, H {H}, I {I}): backward (columnwise) {old_bwd:.3f} -> "
        f"{new_bwd:.3f} ms, forward (rowwise) {old_fwd:.3f} -> {new_fwd:.3f} ms of GPU time; bitwise equal",
        flush=True,
    )


def _kernels(fn) -> int:
    """CUDA kernels one call of ``fn`` launches."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)


def test_swizzle_experts_matches_per_expert_swizzles():
    """``_swizzle_experts`` (one cat of every role's scales, then one permute copy per role) against each expert's own
    swizzle, compact and transposed, and through its per-expert fallback for scales that are not contiguous. The refresh
    of a layer then launches 3 swizzle kernels instead of 2 per expert."""
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(9)
    b = lambda *shape: torch.randint(
        0, 256, shape, dtype=torch.uint8, device=device, generator=generator
    )
    roles = [(3, 256, 12), (3, 128, 36)]  # (experts, rows, K/32)
    for transposed in (False, True):
        for contiguous in (True, False):
            groups, refs = [], []
            for experts, rows, blocks in roles:
                if transposed:
                    scales = [
                        b(blocks, rows) if contiguous else b(rows, blocks).t()
                        for _ in range(experts)
                    ]
                else:
                    scales = [
                        b(rows, blocks) if contiguous else b(blocks, rows).t()
                        for _ in range(experts)
                    ]
                out = torch.zeros(experts * rows * blocks + 512, dtype=torch.uint8, device=device)
                ref = out.clone()
                for e, s in enumerate(scales):
                    _swizzle_ref(
                        s.t() if transposed else s, ref[e * rows * blocks : (e + 1) * rows * blocks]
                    )
                groups.append((scales, out))
                refs.append(ref)
            backend._swizzle_experts(groups, transposed=transposed)
            torch.cuda.synchronize()
            for (_, out), ref in zip(groups, refs):
                assert torch.equal(out, ref), (transposed, contiguous)

    fc1, fc2 = _experts(device, generator)
    me = SimpleNamespace(intermediate_size=I, hidden_size=H)
    weights = _layer_weights(device)
    backend.CGGMegakernel._refresh_rowwise(me, weights, fc1, fc2)
    backend.CGGMegakernel._refresh_columnwise(me, weights, fc1, fc2)
    fwd = _kernels(lambda: backend.CGGMegakernel._refresh_rowwise(me, weights, fc1, fc2))
    bwd = _kernels(lambda: backend.CGGMegakernel._refresh_columnwise(me, weights, fc1, fc2))
    print(
        f"\nCGG refresh kernels per layer ({E} experts): forward {fwd} (was {3 * E}), backward {bwd} (was {3 * E})",
        flush=True,
    )
    # FC1 codes copied per expert (forward) / FC2 codes transposed per expert (backward), plus 3 for the atoms.
    assert fwd == E + 3 and bwd == E + 3


@pytest.mark.parametrize("transposed", [False, True])
def test_swizzle_experts_reads_adjacent_scales_in_place(transposed):
    """Experts' scales already back to back in one buffer are swizzled from a view of it, with no cat; a role laid out
    any other way (its own buffers, or one buffer with gaps) is stacked by the cat. Bitwise equal to each expert's own
    swizzle either way, and the launches show which path ran (one copy per role, plus one cat if any role needs it).
    """
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(13)
    experts, rows, blocks = 3, 256, 12  # one role: [rows, K/32], or [K/32, rows] transposed
    shape = (blocks, rows) if transposed else (rows, blocks)
    numel = rows * blocks

    def role(layout):
        if layout == "own buffers":
            return [
                torch.randint(0, 256, shape, dtype=torch.uint8, device=device, generator=generator)
                for _ in range(experts)
            ]
        stride = numel + (64 if layout == "gapped" else 0)
        # Odd storage offset: also covers the int32 swizzle's byte fallback on the in-place view.
        buffer = torch.randint(
            0, 256, (1 + experts * stride,), dtype=torch.uint8, device=device, generator=generator
        )
        return [buffer[1 + e * stride : 1 + e * stride + numel].view(shape) for e in range(experts)]

    for layouts, cats in (
        (("adjacent", "adjacent"), 0),
        (("adjacent", "own buffers"), 1),
        (("gapped", "adjacent"), 1),
    ):
        groups, refs = [], []
        for layout in layouts:
            scales = role(layout)
            out = torch.zeros(experts * numel + 512, dtype=torch.uint8, device=device)
            ref = out.clone()
            for e, s in enumerate(scales):
                _swizzle_ref(s.t() if transposed else s, ref[e * numel : (e + 1) * numel])
            groups.append((scales, out))
            refs.append(ref)
        launches = _kernels(lambda: backend._swizzle_experts(groups, transposed=transposed))
        for (_, out), ref in zip(groups, refs):
            assert torch.equal(out, ref), layouts
        assert launches == len(groups) + cats, (layouts, launches)


def test_swizzle_experts_checks_before_launching():
    """Mismatched expert shapes, scales that are not whole SF atoms and atoms too small for every expert all raise
    before any kernel runs (the stacking cat included), leaving the atoms untouched."""
    device = torch.device("cuda", torch.cuda.current_device())
    b = lambda *shape: torch.zeros(shape, dtype=torch.uint8, device=device)
    good = ([b(256, 12) for _ in range(3)], b(3 * 256 * 12))
    for bad in (
        ([b(256, 12), b(128, 12), b(256, 12)], b(3 * 256 * 12)),
        ([b(192, 12) for _ in range(2)], b(2 * 192 * 12)),
        ([b(256, 12) for _ in range(3)], b(3 * 256 * 12 - 1)),
    ):
        outs = [out.clone() for _, out in (good, bad)]

        def call():
            with pytest.raises(RuntimeError, match="_swizzle_experts"):
                backend._swizzle_experts([good, bad])

        assert _kernels(call) == 0
        assert all(torch.equal(out, before) for (_, out), before in zip((good, bad), outs))
