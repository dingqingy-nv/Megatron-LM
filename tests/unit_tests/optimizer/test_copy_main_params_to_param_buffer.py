# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""``DistributedOptimizer._copy_main_params_to_param_buffer`` stages every FP32 master shard into
its slice of the DDP param buffer (``--reuse-grad-buf-for-mxfp8-param-ag``) with a few
multi-tensor copies instead of one ``copy_`` per param. The buffers must hold exactly the bytes of
the per-param loop it replaced: the FP32 -> BF16 rounding (ties, subnormals, overflow, NaN, signed
zero) and the bytes around the shards (bucket padding) included.

The optimizer is a stand-in carrying only what the method reads; one GPU, no process group.
"""

import time
import types
from types import SimpleNamespace

import pytest
import torch

from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer, Range

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _special_fp32(device):
    """FP32 values whose BF16 rounding is easy to get wrong."""
    one = 1.0
    values = [
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -0.0,
        1e-40,  # FP32 subnormal
        -3e-39,
        one + 2.0**-8,  # tie, rounds down to even
        one + 3 * 2.0**-8,  # tie, rounds up to even
        one + 2.0**-8 + 2.0**-20,  # just above a tie
        3.3895314e38,  # BF16 max
        3.4028235e38,  # FP32 max: rounds to inf in BF16
        -65504.0,
    ]
    return torch.tensor(values, dtype=torch.float32, device=device)


def _fake_optimizer(bucket_layouts, device, generator):
    """``bucket_layouts``: per buffer (param-buffer dtype, [per bucket: [shard sizes]]). Each shard
    gets its own range of its bucket's ``param_data`` with a few elements of padding around it."""
    buffers, model_group, main_group, gbuf_map, range_map = [], [], [], {}, {}
    special = _special_fp32(device)
    for gbuf_index, (dtype, buckets) in enumerate(bucket_layouts):
        buffer_buckets = []
        for bucket_id, sizes in enumerate(buckets):
            numel = sum(sizes) + 7 * (len(sizes) + 1)
            param_data = torch.randn(numel, generator=generator, device=device).to(dtype)
            buffer_buckets.append(SimpleNamespace(param_data=param_data))
            start = 7
            for size in sizes:
                model_param = object()  # only used as a key
                main = torch.randn(size, generator=generator, device=device) * 3.0
                main[: min(size, special.numel())] = special[: min(size, special.numel())]
                model_group.append(model_param)
                main_group.append(main)
                gbuf_map[model_param] = (gbuf_index, dtype, bucket_id)
                range_map[model_param] = {"gbuf_world_in_bucket": Range(start, start + size)}
                start += size + 7
        buffers.append(SimpleNamespace(buckets=buffer_buckets))
    fake = SimpleNamespace(
        ddp_config=SimpleNamespace(use_megatron_fsdp=False),
        ensure_master_weights_for_param_sync=lambda: None,
        assert_master_weights_resident=lambda operation: None,
        model_chunks=[],
        buffers=buffers,
        # Two optimizer param groups, as the dense optimizer has (decay / no decay).
        model_float16_groups=[model_group[::2], model_group[1::2]],
        shard_fp32_from_float16_groups=[main_group[::2], main_group[1::2]],
        model_param_gbuf_map=gbuf_map,
        _get_model_param_range_map=lambda model_param: range_map[model_param],
    )
    fake._main_param_buffer_shards = types.MethodType(
        DistributedOptimizer._main_param_buffer_shards, fake
    )
    return fake


def _reference_copy(fake):
    """The per-param loop ``_copy_main_params_to_param_buffer`` used before."""
    for main_group, model_group in zip(
        fake.shard_fp32_from_float16_groups, fake.model_float16_groups
    ):
        for main, model_param in zip(main_group, model_group):
            world_range = fake._get_model_param_range_map(model_param)["gbuf_world_in_bucket"]
            gbuf_index, _, bucket_id = fake.model_param_gbuf_map[model_param]
            param_buffer = fake.buffers[gbuf_index].buckets[bucket_id].param_data
            param_buffer.view(-1)[world_range.start : world_range.end].copy_(main)


def _param_datas(fake):
    return [bucket.param_data for buffer in fake.buffers for bucket in buffer.buckets]


def _bits(tensor):
    """Raw bits, so NaN compares equal to NaN."""
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _assert_same_bytes(fake, ref):
    for actual, expected in zip(_param_datas(fake), _param_datas(ref)):
        assert torch.equal(_bits(actual), _bits(expected))


def _clone(fake):
    """The same layout and values over separate buffers."""
    ref = SimpleNamespace(**vars(fake))
    ref.buffers = [
        SimpleNamespace(
            buckets=[SimpleNamespace(param_data=b.param_data.clone()) for b in buffer.buckets]
        )
        for buffer in fake.buffers
    ]
    return ref


def test_matches_per_param_copy_bitwise():
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(7)
    layouts = [
        (torch.bfloat16, [[1, 13, 4096, 3000], [65536, 17]]),  # dense buffer
        (torch.bfloat16, [[7168 * 3, 31]]),  # expert buffer
        (torch.float16, [[100, 2048]]),  # another dtype pairing: its own fused copy
    ]
    fake = _fake_optimizer(layouts, device, generator)
    ref = _clone(fake)

    DistributedOptimizer._copy_main_params_to_param_buffer(fake)
    _reference_copy(ref)
    torch.cuda.synchronize()
    _assert_same_bytes(fake, ref)

    # Again with new master values, through the cached shard views.
    cached = fake._main_param_buffer_shard_cache[1]
    for group in fake.shard_fp32_from_float16_groups:
        for main in group:
            main.mul_(-0.5).add_(0.25)
    DistributedOptimizer._copy_main_params_to_param_buffer(fake)
    _reference_copy(ref)
    torch.cuda.synchronize()
    assert fake._main_param_buffer_shard_cache[1] is cached
    _assert_same_bytes(fake, ref)

    # A replaced param_data rebuilds the views: the new tensor is written, the old one is not.
    old = fake.buffers[0].buckets[1].param_data
    old_bytes = old.clone()
    fake.buffers[0].buckets[1].param_data = torch.zeros_like(old)
    ref.buffers[0].buckets[1].param_data = torch.zeros_like(old)
    DistributedOptimizer._copy_main_params_to_param_buffer(fake)
    _reference_copy(ref)
    torch.cuda.synchronize()
    assert fake._main_param_buffer_shard_cache[1] is not cached
    assert torch.equal(_bits(old), _bits(old_bytes))
    _assert_same_bytes(fake, ref)


def test_launch_and_host_time_at_dsv4_scale():
    """About 500 shards of mixed size (the GTP16 proxy's dense + expert masters on one rank): the
    per-param loop issues one copy each; print host and GPU time of both."""
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device="cpu").manual_seed(3)
    exponents = torch.randint(8, 21, (500,), generator=generator)
    sizes = [int(2**e) + int(e) for e in exponents]
    buckets = [sizes[i : i + 25] for i in range(0, len(sizes), 25)]
    fake = _fake_optimizer(
        [(torch.bfloat16, buckets)], device, torch.Generator(device=device).manual_seed(1)
    )
    ref = _clone(fake)

    def timed(fn, reps=10):
        fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        host = (time.perf_counter() - t0) / reps * 1e3
        torch.cuda.synchronize()
        return host, start.elapsed_time(end) / reps

    old_host, old_gpu = timed(lambda: _reference_copy(ref))
    new_host, new_gpu = timed(lambda: DistributedOptimizer._copy_main_params_to_param_buffer(fake))
    torch.cuda.synchronize()
    _assert_same_bytes(fake, ref)

    from torch.profiler import ProfilerActivity, profile

    def kernels(fn):
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)

    old_kernels = kernels(lambda: _reference_copy(ref))
    new_kernels = kernels(lambda: DistributedOptimizer._copy_main_params_to_param_buffer(fake))
    print(
        f"\n_copy_main_params_to_param_buffer, {len(sizes)} shards, {sum(sizes) / 1e6:.1f} M "
        f"elements: {old_kernels} -> {new_kernels} kernels, host {old_host:.2f} -> "
        f"{new_host:.2f} ms, GPU (stream span) {old_gpu:.3f} -> {new_gpu:.3f} ms; bitwise equal",
        flush=True,
    )
    assert new_kernels < old_kernels / 10
