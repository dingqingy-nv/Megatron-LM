# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""A GTP weight that opts out of the FP32-accumulating wgrad reduce-scatter (``_gtp_rs_fp32_accumulation = False``,
what the CGG backend's opt-in BF16 expert wgrads set) takes the plain reduce-scatter in its wgrad's own dtype, and
the numerics of BF16 on the wire against the FP32 path; and the sync path's add of the BF16 shard sum into an FP32
main_grad (widened first) equals the mixed-dtype add bitwise.

Run with a torchrun launch of four or eight ranks (the FP32-accumulating path, an all-to-all plus a local FP32 sum,
is bypassed on groups of two ranks or fewer). Every rank holds an expert-like FP32 wgrad (a component shared by all
ranks plus a per-rank part, log-normal row scales); the exact shard sum is an FP64 all-reduce. Prints the relative
error of each path against it and of BF16 against FP32.
"""

import os

import pytest
import torch
import torch.distributed as dist

from tests.unit_tests.test_utilities import Utils

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))

requires_group = pytest.mark.skipif(
    WORLD_SIZE not in (4, 8) or not torch.cuda.is_available(),
    reason="needs a 4- or 8-rank torchrun launch",
)

ROWS_PER_RANK, COLS = 512, 3072
#: One BF16 spacing at 1.0 (2^-7, twice BF16's unit roundoff): the inputs round once and every partial sum of the
#: reduction again, each ~1e-3 relative; a wrong path or a lost contribution is orders larger.
BF16_BOUND = 2.0**-7


def _rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


@requires_group
@pytest.mark.parametrize("async_op", [False, True])
def test_gtp_rs_fp32_accumulation_opt_out_bf16(async_op):
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTP_CONFIG,
        get_rs_stream,
        reset_gtp_state,
        update_gtp_config,
        wrap_module_params_gtp,
    )

    Utils.initialize_distributed()
    group = dist.group.WORLD
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    device = torch.device("cuda", torch.cuda.current_device())
    previous = (
        GTP_CONFIG.reduce_scatter_with_fp32_accumulation,
        GTP_CONFIG.calculate_per_token_loss,
        GTP_CONFIG.async_reduction,
    )
    # Per-token loss keeps the reduce-scatter a plain SUM.
    update_gtp_config(
        reduce_scatter_with_fp32_accumulation=True,
        calculate_per_token_loss=True,
        async_reduction=async_op,
    )
    try:
        rows = ROWS_PER_RANK * world
        shared = torch.Generator(device=device).manual_seed(11)
        own = torch.Generator(device=device).manual_seed(1000 + rank)
        row_scale = torch.exp(torch.randn((rows, 1), generator=shared, device=device)) * 1e-3
        common = torch.randn((rows, COLS), generator=shared, device=device)
        wgrad = (common + torch.randn((rows, COLS), generator=own, device=device)) * row_scale
        exact = wgrad.double()
        dist.all_reduce(exact, group=group)
        exact = exact[rank * ROWS_PER_RANK : (rank + 1) * ROWS_PER_RANK]
        rounded_inputs = wgrad.to(torch.bfloat16).double()
        dist.all_reduce(rounded_inputs, group=group)
        rounded_inputs = rounded_inputs[rank * ROWS_PER_RANK : (rank + 1) * ROWS_PER_RANK]

        def reduce(opt_out, tensor):
            linear = torch.nn.Linear(COLS, rows, bias=False, dtype=torch.bfloat16, device=device)
            wrap_module_params_gtp(linear, ["weight"], group)
            weight = linear.weight
            assert weight.pad_length == 0 and weight._gtp_rs_fp32_accumulation
            if opt_out:
                weight._gtp_rs_fp32_accumulation = False
            outputs, handle, release_bufs = weight._reduce_scatter([tensor], async_op=async_op)
            if handle is not None:
                with torch.cuda.stream(get_rs_stream(weight.chain_id, group)):
                    handle.wait()
            torch.cuda.synchronize(device)
            (out,) = outputs
            out = out.clone()
            weight._wgrad_input_bufs = release_bufs
            weight._release_wgrad_scratch()
            return out

        out_fp32 = reduce(False, wgrad.clone())
        out_bf16 = reduce(True, wgrad.to(torch.bfloat16))
        # Which path ran: the FP32-accumulating one returns FP32 whatever the input; the plain one the input dtype.
        assert out_fp32.dtype == torch.float32, out_fp32.dtype
        assert out_bf16.dtype == torch.bfloat16, out_bf16.dtype
        fp32_err, bf16_err = _rel(out_fp32, exact), _rel(out_bf16, exact)
        input_rounding, vs_fp32 = _rel(rounded_inputs, exact), _rel(out_bf16, out_fp32)
        print(
            f"\n[rank {rank}] EGTP{world} reduce-scatter ({'async' if async_op else 'sync'}), rel L2 vs exact: "
            f"FP32-accumulating {fp32_err:.3e}, plain BF16 {bf16_err:.3e} (BF16 input rounding alone "
            f"{input_rounding:.3e}); BF16 vs FP32 path {vs_fp32:.3e}",
            flush=True,
        )
        assert fp32_err <= 1e-6
        assert bf16_err <= BF16_BOUND and vs_fp32 <= BF16_BOUND

        if not async_op:
            # The full sync path into an FP32 main_grad: the BF16 shard sum is widened before the add
            # (_add_reduced_wgrads), bitwise the mixed-dtype add of the same shard sum.
            linear = torch.nn.Linear(COLS, rows, bias=False, dtype=torch.bfloat16, device=device)
            wrap_module_params_gtp(linear, ["weight"], group)
            weight = linear.weight
            weight._gtp_rs_fp32_accumulation = False
            start = torch.randn(weight.shape, generator=own, device=device) * 1e-3
            weight.main_grad = start.clone()
            weight.grad_added_to_main_grad = False
            weight.wgrad_reduce_scatter(wgrad.to(torch.bfloat16))
            torch.cuda.synchronize(device)
            assert weight.main_grad.dtype == torch.float32 and weight.grad_added_to_main_grad
            assert torch.equal(weight.main_grad, start.clone().add_(out_bf16))
            assert torch.equal(weight.main_grad, start + out_bf16.float())
    finally:
        update_gtp_config(
            reduce_scatter_with_fp32_accumulation=previous[0],
            calculate_per_token_loss=previous[1],
            async_reduction=previous[2],
        )
        reset_gtp_state()
        dist.barrier(group)
