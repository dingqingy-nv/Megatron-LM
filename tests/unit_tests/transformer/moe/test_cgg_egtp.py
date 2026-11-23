# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CGG MoE megakernel under expert GTP matches CGG without it.

Two MoE layers (DSV4 Pro expert shape: hidden 7168, moe_ffn_hidden 3072; 8 experts, top-4) on 4 ranks, run twice
from the same BF16 master weights:

  A: EP2 x expert-DP2, no expert GTP. Each rank holds 4 full local experts.
  B: EP2 x EGTP2. Each rank holds the row shard of 4 local experts; the CGG backend gathers them through GTP per
     call and reduce-scatters the full-size FP32 wgrad into the shard main_grad.

Every rank feeds the same tokens and router in both runs, two microbatches (PP1 order: forward 1, 2; backward 2, 1),
so the second layer's GTP reduce-scatter is async and drained by the first layer's (the chain cascade), and the
gathered buffers alternate between the two layers. A runs twice (A, A'): CGG itself is not bitwise reproducible
(d topk_weights and the wgrad base|tail split reduce with atomics in FP32), and anything upstream of the last
layer's d topk_weights (the router grads, layer 0's dY, so the input grad and layer 0's dW) can then flip BF16
roundings. Checks:
  * forward outputs equal A's bitwise (MXFP8 row shards are exact: rowwise blocks run along the unsharded dim,
    columnwise blocks of 32 rows never straddle a 3072 / 3584-row shard boundary);
  * the last layer's shard main_grad equals A's main_grad summed over expert DP (which covers the same tokens as the
    EGTP group) and sliced to the shard rows, within FP32 reduction-order noise (rel 2e-5);
  * the quantities downstream of the atomics (input grads, router grads, layer 0's dW) within 2e-3, and every
    B-vs-A difference printed beside the A'-vs-A control;
  * GTP gathered the exact bytes A quantized (CGG_HOOK_CHECK_WEIGHTS=1 asserts each rank's own rows of the gather
    against its shard, and the driver's operands against the gather).
B runs the default wgrad mode 'overwrite' (the driver stores each backward's dW over unzeroed scratch). B0 repeats it
with CGG_EGTP_WGRAD_OVERWRITE=0 (zeroed scratch, reduce-add): outputs must equal B0's bitwise, the last layer's shard
main_grads (summed over both microbatches) within the same FP32 noise as A' vs A (2e-5), layer 0's within 2e-3.
BB repeats B with CGG_EGTP_WGRAD_RS_BF16=1 (opt-in: BF16 dW from the wgrad epilogue, plain BF16 reduce-scatter):
outputs bitwise equal to B's, every shard main_grad finite and within 2^-7 of B's (BF16's spacing at 1.0; the
measured relative error is printed: the numerics of the opt-in path end to end).

Needs a Rubin node and the CGG hook (CGG_HOOK_ROOT: EPCompOverlap branch cgg-egtp with its nccl-ep build) and
CUDA_DEVICE_MAX_CONNECTIONS unset.
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not os.environ.get("CGG_HOOK_ROOT"), reason="needs the CGG hook (CGG_HOOK_ROOT)"
)

HIDDEN, FFN, NUM_EXPERTS, TOPK = 7168, 3072, 8, 4
TOKENS = 2048  # per rank
NUM_LAYERS, MICROBATCHES = 2, 2
EP, EGTP = 2, 2


def _config(egtp):
    from megatron.core.transformer.transformer_config import TransformerConfig

    return TransformerConfig(
        num_layers=NUM_LAYERS,
        hidden_size=HIDDEN,
        num_attention_heads=8,
        num_moe_experts=NUM_EXPERTS,
        moe_ffn_hidden_size=FFN,
        moe_router_topk=TOPK,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_megakernel_backend="cgg",
        # The MoK EP whitelist {1, 4, 8, ...} is validated for every megakernel backend; the run below builds EP2
        # process groups itself, and MoELayer sizes its experts from them. EP > 1 is what TE's expert flag needs.
        expert_model_parallel_size=4,
        gradient_accumulation_fusion=True,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        bias_activation_fusion=False,
        bias_dropout_fusion=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        fp8="e4m3",
        fp8_recipe="mxfp8",
        fp8_param=True,
        calculate_per_token_loss=True,
        expert_tensor_parallel_num_weight_shards=EGTP if egtp else None,
    )


def _master(layer, expert, device):
    """BF16 (w1 [2I, H], w2 [H, I]) of GLOBAL ``expert`` in ``layer``: the same on every rank."""
    g = torch.Generator(device=device).manual_seed(1000 * (layer + 1) + expert)
    w1 = (torch.randn((2 * FFN, HIDDEN), generator=g, device=device) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn((HIDDEN, FFN), generator=g, device=device) * 0.02).to(torch.bfloat16)
    return w1, w2


def _reset_cgg():
    from megatron.core.transformer.moe.megakernel.cgg import backend as cgg

    if cgg._DRIVER is not None:
        cgg._DRIVER.close()
    cgg._DRIVER = None
    cgg._BACKENDS.clear()


def _run(egtp, wgrad_mode="accumulate"):
    """Build the two layers, load the masters, run the microbatches. Returns (outputs, input grads, router grads,
    {(layer, 'fc1'|'fc2', local expert): main_grad}, ep rank, egtp rank, expert-DP group). ``wgrad_mode``: the CGG
    backend's expected wgrad mode."""
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch import fp8_model_init

    from megatron.core import parallel_state as ps
    from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        _GTP_PARAMS,
        classify_gtp_remat_chains,
        configure_gtp_remat_from_recipe,
        get_global_GTP_cache,
        is_gtp_param,
        reset_gtp_state,
        wait_for_gtp_grad_reduction_on_current_stream,
    )
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.moe.moe_utils import get_default_pg_collection

    device = torch.device("cuda", torch.cuda.current_device())
    rank = dist.get_rank()
    ps.destroy_model_parallel()
    # Several expert-GTP runs per process: forget the previous model's prefetch chains (stale last-weight links),
    # params and gathered buffers.
    reset_gtp_state()
    _GTP_PARAMS.clear()
    get_global_GTP_cache().clear()
    ps.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=EP,
        expert_gtp_remat_size=EGTP if egtp else 1,
    )
    model_parallel_cuda_manual_seed(7)
    pgs = get_default_pg_collection()
    egtp_rank = 0
    if egtp:
        configure_gtp_remat_from_recipe(fp8=True, fp8_recipe="mxfp8", calculate_per_token_loss=True)
        pgs.expt_gtp_remat = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=["expt_gtp_remat"]
        ).expt_gtp_remat
        egtp_rank = pgs.expt_gtp_remat.rank()
        assert pgs.expt_gtp_remat.size() == EGTP
    ep_rank = pgs.ep.rank()
    assert pgs.ep.size() == EP
    local = NUM_EXPERTS // EP
    config = _config(egtp)
    spec = get_moe_module_spec(use_te=True, num_experts=NUM_EXPERTS, moe_grouped_gemm=True)
    layers = []
    with fp8_model_init(enabled=True, recipe=MXFP8BlockScaling()):
        for n in range(NUM_LAYERS):
            layers.append(
                spec(config, layer_number=n + 1, pg_collection=pgs, name=f"decoder.layers.{n}.mlp").cuda()
            )
    model = torch.nn.ModuleList(layers)
    router_g = torch.Generator(device=device).manual_seed(99)
    main_grads = {}
    with torch.no_grad():
        for n, layer in enumerate(layers):
            assert layer.megakernel_experts is not None and layer.megakernel_experts.egtp == egtp
            assert layer.megakernel_experts.wgrad_mode == wgrad_mode, layer.megakernel_experts.wgrad_mode
            layer.router.weight.copy_(
                torch.randn(layer.router.weight.shape, generator=router_g, device=device) * 0.05
            )
            for fc in ("fc1", "fc2"):
                module = getattr(layer.experts, f"linear_{fc}")
                for j in range(local):
                    param = module.get_parameter(f"weight{j}")
                    assert is_gtp_param(param) == egtp
                    full = _master(n, ep_rank * local + j, device)[0 if fc == "fc1" else 1]
                    rows = full.shape[0] // (EGTP if egtp else 1)
                    param.copy_(full[egtp_rank * rows:(egtp_rank + 1) * rows])
                    param.main_grad = torch.zeros(param.shape, dtype=torch.float32, device=device)
                    param.grad_added_to_main_grad = False
                    main_grads[(n, fc, j)] = param.main_grad
    if egtp:
        classify_gtp_remat_chains(model)

    outputs, input_grads = [], []
    for mb in range(MICROBATCHES):
        g = torch.Generator(device=device).manual_seed(10_000 + 31 * rank + mb)
        x = torch.randn((TOKENS, 1, HIDDEN), generator=g, device=device).to(torch.bfloat16)
        x.requires_grad_(True)
        dy = (torch.randn((TOKENS, 1, HIDDEN), generator=g, device=device) * 0.05).to(torch.bfloat16)
        h = x
        for layer in layers:
            h, _ = layer(h)
        h.backward(dy)
        if egtp:
            wait_for_gtp_grad_reduction_on_current_stream()
        torch.cuda.synchronize()
        outputs.append(h.detach().clone())
        input_grads.append(x.grad.detach().clone())
    router_grads = [layer.router.weight.grad.detach().clone() for layer in layers]
    grads = {k: v.clone() for k, v in main_grads.items()}
    expt_dp = ps.get_expert_data_parallel_group(with_gtp_remat=False)
    del layers, model
    _reset_cgg()
    torch.cuda.synchronize()
    return outputs, input_grads, router_grads, grads, ep_rank, egtp_rank, expt_dp


def _rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def test_cgg_egtp_matches_cgg(monkeypatch):
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        _GTP_PARAMS,
        GTP_CONFIG,
        reset_gtp_state,
    )
    from tests.unit_tests.test_utilities import Utils

    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("needs 4 ranks")
    monkeypatch.setenv("CGG_HOOK_CHECK_WEIGHTS", "1")
    monkeypatch.setenv("CGG_CAPACITY_FACTOR", "2.0")
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    Utils.initialize_distributed()
    saved_gtp = vars(GTP_CONFIG).copy()
    try:
        out_c, dx_c, dr_c, g_c, ep_c, _, expt_dp_c = _run(egtp=False)
        for grad in g_c.values():
            dist.all_reduce(grad, group=expt_dp_c)
        out_a, dx_a, dr_a, g_a, ep_a, _, expt_dp_a = _run(egtp=False)
        # A's expert grads summed over expert DP: the same tokens as B's EGTP group.
        for grad in g_a.values():
            dist.all_reduce(grad, group=expt_dp_a)
        out_b, dx_b, dr_b, g_b, ep_b, egtp_rank, _ = _run(egtp=True, wgrad_mode="overwrite")
        monkeypatch.setenv("CGG_EGTP_WGRAD_OVERWRITE", "0")
        out_b0, _, _, g_b0, ep_b0, egtp_rank_b0, _ = _run(egtp=True, wgrad_mode="accumulate")
        monkeypatch.delenv("CGG_EGTP_WGRAD_OVERWRITE")
        monkeypatch.setenv("CGG_EGTP_WGRAD_RS_BF16", "1")
        out_bb, _, _, g_bb, ep_bb, egtp_rank_bb, _ = _run(egtp=True, wgrad_mode="overwrite_bf16")
        monkeypatch.delenv("CGG_EGTP_WGRAD_RS_BF16")
    finally:
        for key, value in saved_gtp.items():
            setattr(GTP_CONFIG, key, value)
        reset_gtp_state()
        _GTP_PARAMS.clear()
        _reset_cgg()
        ps.destroy_model_parallel()
    rank = dist.get_rank()
    failures = []

    def check(name, value, bound, control=None):
        ok = value <= bound
        extra = "" if control is None else f", control A' vs A {control:.3e}"
        print(f"[rank {rank}] {'PASS' if ok else 'FAIL'} {name}: rel {value:.3e} (bound {bound:.0e}{extra})",
              flush=True)
        if not ok:
            failures.append(name)

    assert ep_c == ep_a
    for mb in range(MICROBATCHES):
        check(f"mb {mb} output", _rel(out_b[mb], out_a[mb]), 0.0, _rel(out_c[mb], out_a[mb]))
        check(f"mb {mb} input grad", _rel(dx_b[mb], dx_a[mb]), 2e-3, _rel(dx_c[mb], dx_a[mb]))
    for n in range(NUM_LAYERS):
        check(f"layer {n} router grad", _rel(dr_b[n], dr_a[n]), 2e-3, _rel(dr_c[n], dr_a[n]))
    # Expert placement: local expert j of EP rank r is global expert r * local + j in both runs, but A and B can put
    # a rank at different EP ranks. Every rank broadcasts the same sequence: each global expert's A grad from the
    # first rank that held it in A (after the expert-DP sum every holder has the same values).
    local = NUM_EXPERTS // EP
    world = dist.get_world_size()
    holders = [torch.zeros(1, dtype=torch.int64, device="cuda") for _ in range(world)]
    dist.all_gather(holders, torch.tensor([ep_a], dtype=torch.int64, device="cuda"))
    holders = [int(h) for h in holders]
    for n in range(NUM_LAYERS):
        for fc in ("fc1", "fc2"):
            for expert in range(NUM_EXPERTS):
                src = holders.index(expert // local)
                if rank == src:
                    full = g_a[(n, fc, expert % local)]
                    full_c = g_c[(n, fc, expert % local)]
                else:
                    shape = (2 * FFN, HIDDEN) if fc == "fc1" else (HIDDEN, FFN)
                    full = torch.empty(shape, dtype=torch.float32, device="cuda")
                    full_c = torch.empty_like(full)
                dist.broadcast(full, src=src)
                dist.broadcast(full_c, src=src)
                if expert // local != ep_b:
                    continue
                grad_b = g_b[(n, fc, expert % local)]
                rows = grad_b.shape[0]
                reference = full[egtp_rank * rows:(egtp_rank + 1) * rows]
                control = full_c[egtp_rank * rows:(egtp_rank + 1) * rows]
                check(
                    f"layer {n} {fc} expert {expert} shard main_grad",
                    _rel(grad_b, reference),
                    2e-5 if n == NUM_LAYERS - 1 else 2e-3,
                    _rel(control, reference),
                )
    # Wgrad mode 'overwrite' (B) against zeroed scratch (B0), the same placement. A call's dW is not bitwise
    # reproducible (the dispatch places an expert's rows in arrival order, the wgrad sums them in that order), so the
    # main_grads compare within the A'-vs-A noise; NaN would mean an element the overwrite did not write.
    assert (ep_b0, egtp_rank_b0) == (ep_b, egtp_rank)
    for mb in range(MICROBATCHES):
        check(f"mb {mb} output, overwrite vs zeroed scratch", _rel(out_b[mb], out_b0[mb]), 0.0)
    for key, grad_b in sorted(g_b.items()):
        n, fc, j = key
        name = f"layer {n} {fc} local expert {j} shard main_grad, overwrite vs zeroed scratch"
        if not bool(torch.isfinite(grad_b).all()):
            print(f"[rank {rank}] FAIL {name}: non-finite elements", flush=True)
            failures.append(name)
            continue
        check(name, _rel(grad_b, g_b0[key]), 2e-5 if n == NUM_LAYERS - 1 else 2e-3)
    # Opt-in BF16 expert wgrads (BB) against the FP32 path (B).
    assert (ep_bb, egtp_rank_bb) == (ep_b, egtp_rank)
    for mb in range(MICROBATCHES):
        check(f"mb {mb} output, BF16 wgrad RS vs FP32", _rel(out_bb[mb], out_b[mb]), 0.0)
    worst_bb = 0.0
    for key, grad_b in sorted(g_b.items()):
        n, fc, j = key
        name = f"layer {n} {fc} local expert {j} shard main_grad, BF16 wgrad RS vs FP32"
        if not bool(torch.isfinite(g_bb[key]).all()):
            print(f"[rank {rank}] FAIL {name}: non-finite elements", flush=True)
            failures.append(name)
            continue
        worst_bb = max(worst_bb, _rel(g_bb[key], grad_b))
        check(name, _rel(g_bb[key], grad_b), 2.0**-7)
    print(f"[rank {rank}] BF16 wgrad RS (EGTP{EGTP}) vs FP32 path: worst shard main_grad rel {worst_bb:.3e}", flush=True)
    verdict = torch.tensor([len(failures)], device="cuda")
    dist.all_reduce(verdict)
    assert int(verdict) == 0, failures
