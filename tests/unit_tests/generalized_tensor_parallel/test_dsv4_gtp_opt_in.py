# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GTP_remat opt-in for DSv4 hybrid attention's duplicated TELinears.

``linear_q_down_proj``, every compressor's ``linear_wkv`` / ``linear_wgate`` and the CSA
indexer's ``linear_wq_b`` are ``parallel_mode="duplicated"`` TELinears. They shard under GTP only
when the caller passes a ``gtp_remat_group``; ``gtp_remat_opt_in_modules`` (``dsv4_q_down``,
``dsv4_compressor``, ``dsv4_indexer``) does that. Each GPU case compares a GTP4 layer against a
GTP1 (data-parallel) reference with the same weights and tokens: gradients, Adam updates and a
distributed-checkpoint round trip. Run with torchrun on four GPUs.
"""

import dataclasses

import pytest
import torch
import torch.distributed as dist

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

from megatron.core import parallel_state as ps
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    GTP_CONFIG,
    gtp_remat_slice_rows,
    is_gtp_param,
    reset_gtp_state,
    update_gtp_config,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
)
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention import (
    _make_config,
)

OPT_IN = ["dsv4_q_down", "dsv4_compressor", "dsv4_indexer"]
# Weight suffixes each layer's opt-in must shard. Layer 2 is CSA (ratio 4, indexer with its own
# compressor), layer 3 is HCA (ratio 128, compressor only) in _make_config's [0, 4, 128, 4].
_Q_DOWN = ("linear_q_down_proj.weight",)
_ATTN_COMPRESSOR = (
    "core_attention.compressor.linear_wkv.weight",
    "core_attention.compressor.linear_wgate.weight",
)
_INDEXER = (
    "core_attention.indexer.linear_wq_b.weight",
    "core_attention.indexer.compressor.linear_wkv.weight",
    "core_attention.indexer.compressor.linear_wgate.weight",
)
OPTED_IN = {2: _Q_DOWN + _ATTN_COMPRESSOR + _INDEXER, 3: _Q_DOWN + _ATTN_COMPRESSOR}
STAYS_REPLICATED = {2: ("core_attention.indexer.linear_weights_proj.weight",), 3: ()}
# MXFP8's per-rank alignment: at GTP4 dim 0 pads to 128 rows, so the 64-row q_down and the
# 64-row HCA compressor exercise the padded shard (ranks 2-3 of q_down hold only padding).
_PAD = 32


@pytest.fixture(autouse=True)
def _gtp_config(set_env, monkeypatch):
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    original = {
        name: getattr(GTP_CONFIG, name)
        for name in (
            "pad_for_alignment",
            "calculate_per_token_loss",
            "reduce_scatter_with_fp32_accumulation",
        )
    }
    update_gtp_config(reduce_scatter_with_fp32_accumulation=False)
    yield
    update_gtp_config(**original)


def _build_attention(config, layer_number, pg_collection):
    """HybridModel's static DSv4 attention spec with the einsum grouped output projection.

    ``linear_o_group_proj`` (TE BatchedLinear) is out of scope here and its keyword contract
    differs across TE builds, so these tests pin the ``None`` (einsum) fallback.
    """
    from dataclasses import replace

    from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
    from megatron.core.transformer.spec_utils import build_module

    layer_spec = (
        hybrid_stack_spec.submodules.csa_qk_layernorm_layer
        if config.qk_layernorm
        else hybrid_stack_spec.submodules.csa_layer
    )
    spec = layer_spec.submodules.self_attention
    spec = replace(spec, submodules=replace(spec.submodules, linear_o_group_proj=None))
    return build_module(spec, config=config, layer_number=layer_number, pg_collection=pg_collection)


class _Model(torch.nn.Module):
    """DDP needs a config-bearing root; forward the THD params to the attention."""

    def __init__(self, attn, config):
        super().__init__()
        self.config = config
        self.attn = attn

    def forward(self, x, packed_seq_params=None):
        return self.attn(hidden_states=x, attention_mask=None, packed_seq_params=packed_seq_params)[
            0
        ]

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        return self.attn.sharded_state_dict(prefix + "attn.", sharded_offsets, metadata)


def _init_groups(weight, cp=1, num_sequence_shards=1):
    ps.destroy_model_parallel()
    reset_gtp_state()
    ps.initialize_model_parallel(
        context_parallel_size=cp * num_sequence_shards,
        gtp_remat_size=weight,
        gtp_remat_num_sequence_shards=num_sequence_shards,
    )
    model_parallel_cuda_manual_seed(42)
    update_gtp_config(pad_for_alignment=_PAD)
    return ProcessGroupCollection.use_mpu_process_groups()


def _parallel_kwargs(weight, cp, num_sequence_shards, opt_in):
    return dict(
        context_parallel_size=cp * num_sequence_shards,
        tensor_parallel_num_weight_shards=weight,
        tensor_parallel_num_sequence_shards=num_sequence_shards,
        gtp_remat_opt_in_modules=list(opt_in),
        gradient_accumulation_fusion=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )


def _gpu_init(config):
    # The DSv4 fixtures default to CPU init; build on the GPU as training does.
    return dataclasses.replace(config, use_cpu_initialization=False)


def _sbhd_config(weight, opt_in):
    return _gpu_init(
        _make_config(dsa_indexer_loss_coeff=1.0, **_parallel_kwargs(weight, 1, 1, opt_in))
    )


def _thd_config(weight, cp, num_sequence_shards, opt_in):
    from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention_cp import (  # pylint: disable=line-too-long
        _dsv4_cp_fused_kernels_available,
        _make_dsv4_cp_config,
    )

    return _gpu_init(
        _make_dsv4_cp_config(
            use_fused_kernels=_dsv4_cp_fused_kernels_available(),
            # GTP sequence sharding rejects a packing scheduler today (a separate gap);
            # static DSv4 accepts caller-built THD metadata without one.
            sequence_packing_scheduler=None,
            **_parallel_kwargs(weight, cp, num_sequence_shards, opt_in),
        )
    )


def _build(
    layer_number,
    weight,
    *,
    cp=1,
    num_sequence_shards=1,
    opt_in=OPT_IN,
    distopt=False,
    initial=None,
    thd=False,
):
    pg = _init_groups(weight, cp, num_sequence_shards)
    config = (
        _thd_config(weight, cp, num_sequence_shards, opt_in)
        if thd
        else _sbhd_config(weight, opt_in)
    )
    assert pg.gtp_remat.size() == weight
    model = _Model(_build_attention(config, layer_number, pg), config).cuda()
    if initial is not None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                value = initial[name]
                if is_gtp_param(param):
                    value = gtp_remat_slice_rows(value, pg.gtp_remat)
                param.copy_(value)
    initial_weights = {n: p.detach().clone() for n, p in model.named_parameters()}
    ddp = DistributedDataParallel(
        config,
        DistributedDataParallelConfig(
            use_distributed_optimizer=distopt, overlap_grad_reduce=False, grad_reduce_in_fp32=True
        ),
        model,
        pg_collection=pg,
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=1e-3,
            bf16=True,
            use_distributed_optimizer=distopt,
            use_precision_aware_optimizer=False,
            clip_grad=1e9,
        ),
        [ddp],
        pg_collection=pg,
        use_gloo_process_groups=False,
    )
    return ddp, optimizer, pg, initial_weights


def _inputs(model, pg, step, thd):
    """Same tokens on every CP/GTP peer of a batch shard; distinct across batch shards."""
    config = model.module.config
    generator = torch.Generator(device="cuda").manual_seed(
        1000 + step * 31 + pg.dp_gtp_remat.rank()
    )
    if not thd:
        x = torch.randn(256, 2, config.hidden_size, generator=generator, device="cuda")
        return x.bfloat16(), None
    from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention_cp import (  # pylint: disable=line-too-long
        _make_ragged_cp_case,
    )

    packed, total, local_idx = _make_ragged_cp_case(pg.cp.size(), pg.cp.rank())
    x = torch.randn(total, 1, config.hidden_size, generator=generator, device="cuda")
    return x.bfloat16().index_select(0, local_idx).contiguous(), packed


def _step(model, optimizer, pg, step, thd=False):
    optimizer.zero_grad()
    model.zero_grad_buffer()
    x, packed = _inputs(model, pg, step, thd)
    DSAIndexerLossAutoScaler.set_loss_scale(torch.ones((), device="cuda"))
    output = model(x, packed_seq_params=packed)
    DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
    loss = output.float().square().mean()
    loss.backward()
    finalize_model_grads([model], num_tokens=None, pg_collection=pg)
    grads = {}
    if not model.ddp_config.use_distributed_optimizer:
        grads = {n: p.main_grad.detach().clone() for n, p in model.module.named_parameters()}
    success, norm, _ = optimizer.step()
    assert success
    if model.ddp_config.param_sync_via_bucket_group:
        model.start_param_sync(force_sync=True)
    weights = {n: p.detach().clone() for n, p in model.module.named_parameters()}
    return float(norm), grads, weights, output.detach().clone()


def _to_layout(value, actual, pg):
    """Slice a full (replicated-layout) tensor to this rank's GTP rows when ``actual`` is a shard."""
    value = value.to(actual.device)
    return value if value.shape == actual.shape else gtp_remat_slice_rows(value, pg.gtp_remat)


def _rel_error(actual, expected, pg):
    """Relative L2 error over the whole GTP group (a rank may hold only padding rows)."""
    expected = _to_layout(expected, actual, pg).float()
    actual = actual.float()
    assert torch.isfinite(actual).all()
    sums = torch.stack([(actual - expected).norm().square(), expected.norm().square()])
    dist.all_reduce(sums)
    return (sums[0].sqrt() / sums[1].sqrt().clamp_min(1e-12)).item()


def _errors(run, reference, initial, pg):
    """``{(step, "grad"|"update", name): relative error}`` of ``run`` against ``reference``.

    Each entry of a run is ``(grad_norm, main_grads, weights, output)`` from :func:`_step`; updates are
    compared rather than weights, which the identical initialization dominates.
    """
    errors = {}
    prev_run = prev_ref = initial
    for step, ((_, grads, weights, _), (_, ref_grads, ref_weights, _)) in enumerate(
        zip(run, reference)
    ):
        for name, value in weights.items():
            if name in grads:
                errors[(step, "grad", name)] = _rel_error(grads[name], ref_grads[name], pg)
            if value.dim() < 2:
                # Adam turns a near-zero gradient into a +-lr step: on a short vector (norm
                # weights, attention sinks) one such element flips the relative error run to run.
                continue
            update = value - _to_layout(prev_run[name], value, pg)
            ref_update = ref_weights[name] - _to_layout(prev_ref[name], ref_weights[name], pg)
            errors[(step, "update", name)] = _rel_error(update, ref_update, pg)
        prev_run, prev_ref = weights, ref_weights
    return errors


def _assert_layout(model, pg, layer_number, *, opted_in):
    params = dict(model.module.named_parameters())
    for suffix in OPTED_IN[layer_number]:
        name = f"attn.{suffix}"
        assert is_gtp_param(params[name]) == opted_in, f"{name}: is_gtp_param != {opted_in}"
        if opted_in:
            assert params[name].gtp_replica_group is pg.dp_cp, f"{name}: replica group"
    for suffix in STAYS_REPLICATED[layer_number]:
        assert not is_gtp_param(params[f"attn.{suffix}"]), f"{suffix} must stay replicated"
    # The column/row-parallel projections shard with or without the opt-in.
    assert is_gtp_param(params["attn.linear_q_up_proj.weight"])


def _run_parity(layer_number, *, distopt, thd, cp=1, num_sequence_shards=1, steps=2):
    """Compare GTP4 with the DSv4 opt-ins against GTP4 without them and against GTP1.

    * GTP1 (data parallel, everything replicated) is the reference model.
    * GTP4 without the opt-ins is dev today: the column/row projections shard, the duplicated
      linears stay replicated. Its drift from GTP1 (GTP reduction order, amplified by Adam over
      steps; the tiny-sequence HCA compressor is the most sensitive) is the noise floor.
    * GTP4 with the opt-ins must (a) at step 0 reproduce the no-opt-in GTP4 forward bitwise
      and its gradients to bf16 accumulation-order precision, and (b) stay within the noise floor
      of GTP1 at every step.
    """
    weight = 4
    if dist.get_world_size() != cp * weight:
        pytest.skip(f"Requires {cp * weight} ranks")
    try:
        reference, opt, pg, initial = _build(
            layer_number, 1, cp=cp * num_sequence_shards, distopt=distopt, thd=thd
        )
        expected = [_step(reference, opt, pg, i, thd) for i in range(steps)]
        runs, errors = {}, {}
        for opt_in in ([], OPT_IN):
            model, opt, pg, _ = _build(
                layer_number,
                weight,
                cp=cp,
                num_sequence_shards=num_sequence_shards,
                opt_in=opt_in,
                distopt=distopt,
                initial=initial,
                thd=thd,
            )
            _assert_layout(model, pg, layer_number, opted_in=bool(opt_in))
            label = "opt_in" if opt_in else "dev"
            runs[label] = [_step(model, opt, pg, i, thd) for i in range(steps)]
            errors[label] = _errors(runs[label], expected, initial, pg)
            if opt_in:
                vs_dev = _errors(runs["opt_in"][:1], runs["dev"][:1], initial, pg)
                sharded = {n for n, p in model.module.named_parameters() if is_gtp_param(p)}
        failures = []
        # Sharding only moves where a weight lives: the gathered weight, hence the forward, is
        # bitwise the dev GTP4 one. Backward differs by bf16 accumulation/reduction order only.
        # Under THD CP a GTP-sharded compressor projects one compacted input instead of local
        # rows plus halo (one gather per weight), so its GEMM shapes, and hence bits, can differ.
        out_opt, out_dev = runs["opt_in"][0][3], runs["dev"][0][3]
        if not thd and not torch.equal(out_opt, out_dev):
            failures.append("step0 forward output differs from dev GTP4")
        if thd and (err := _rel_error(out_opt, out_dev, pg)) > 1e-2:
            failures.append(f"step0 forward output vs dev GTP4: {err:.3e} > 1e-2")
        for (step, kind, name), err in vs_dev.items():
            if kind == "grad" and err > 5e-2:
                failures.append(f"step0 grad {name} vs dev GTP4: {err:.3e} > 5e-2")
        for key, err in errors["opt_in"].items():
            step, kind, name = key
            floor = errors["dev"][key]
            tol = 1.5 * floor + (2e-2 if kind == "grad" else 0.1)
            if err > tol:
                failures.append(
                    f"step{step} {kind} {name} vs GTP1: {err:.3e} > {tol:.3e} (dev {floor:.3e})"
                )
        if dist.get_rank() == 0:
            worst = sorted(errors["opt_in"].items(), key=lambda kv: -kv[1])[:5]
            print(f"\n[dsv4-optin] layer {layer_number} worst vs GTP1: {worst}", flush=True)
            print(f"[dsv4-optin] GTP-sharded params: {sorted(sharded)}", flush=True)
        for step, ((norm, *_), (dev_norm, *_)) in enumerate(zip(runs["opt_in"], runs["dev"])):
            if abs(norm - dev_norm) > 0.03 * abs(dev_norm):
                failures.append(f"step{step} grad norm {norm} vs dev {dev_norm}")
        assert not failures, "\n".join(failures)
    finally:
        ps.destroy_model_parallel()
        reset_gtp_state()


def test_config_accepts_dsv4_opt_in_choices():
    """The DSv4 choices extend gtp_remat_opt_in_modules; unknown names still fail."""
    from megatron.core.transformer.transformer_config import TransformerConfig

    TransformerConfig(
        num_layers=1, hidden_size=32, num_attention_heads=4, gtp_remat_opt_in_modules=OPT_IN
    )
    with pytest.raises(AssertionError, match="Invalid choices"):
        TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            gtp_remat_opt_in_modules=["dsv4_weights_proj"],
        )


@pytest.mark.parametrize("layer_number", [2, 3], ids=["csa", "hca"])
def test_duplicated_linears_shard_only_with_opt_in(layer_number):
    """Without the opt-in the duplicated linears stay replicated under GTP4 (the gap)."""
    if dist.get_world_size() != 4:
        pytest.skip("Requires 4 ranks")
    try:
        model, _, pg, _ = _build(layer_number, 4, opt_in=[])
        _assert_layout(model, pg, layer_number, opted_in=False)
        model, _, pg, _ = _build(layer_number, 4)
        _assert_layout(model, pg, layer_number, opted_in=True)
        params = dict(model.module.named_parameters())
        q_down = params["attn.linear_q_down_proj.weight"]
        # 64 rows pad to _PAD * 4 = 128 and split 32 per rank.
        assert tuple(q_down.shape) == (_PAD, model.module.config.hidden_size)
        assert q_down.pad_length == 4 * _PAD - model.module.config.q_lora_rank

        # LayerWise Muon recovers the logical matrix from the padded shard.
        from megatron.core.optimizer.layer_sharded_muon import ParamShardSpec

        reference = _build_attention(
            _sbhd_config(1, []), layer_number, ProcessGroupCollection.use_mpu_process_groups()
        )
        ref_shapes = {f"attn.{n}": tuple(p.shape) for n, p in reference.named_parameters()}
        for suffix in OPTED_IN[layer_number]:
            name = f"attn.{suffix}"
            spec = ParamShardSpec.from_param(params[name], gtp_remat_size=4, tp_size=1)
            assert spec.gtp_sharded and spec.full_shape == ref_shapes[name], name
    finally:
        ps.destroy_model_parallel()
        reset_gtp_state()


@pytest.mark.parametrize("distopt", [False, True], ids=["ddp", "distopt"])
@pytest.mark.parametrize("layer_number", [2, 3], ids=["csa", "hca"])
def test_sbhd_gtp4_matches_gtp1(layer_number, distopt):
    """GTP4 with every DSv4 opt-in matches the replicated GTP1 layer (grads and Adam updates)."""
    _run_parity(layer_number, distopt=distopt, thd=False)


@pytest.mark.parametrize("layer_number", [2, 3], ids=["csa", "hca"])
def test_thd_cp_folded_gtp4_matches_gtp1(layer_number):
    """CP2 folded into GTP4 (two sequence shards, two batch shards), as in the 64-GPU recipe.

    A GTP-sharded CP compressor projects one compacted input (one GTP consume per weight per
    forward); the reference is ordinary CP2 x DP2, which projects local rows and halo separately.
    """
    _run_parity(layer_number, distopt=False, thd=True, cp=1, num_sequence_shards=2)


@pytest.mark.parametrize("layer_number", [2, 3], ids=["csa", "hca"])
def test_thd_cp_gtp_compressor_projects_once(layer_number):
    """Under GTP + CP each compressor linear runs once per forward, so its weight is gathered once.

    Without GTP (the dev layout) the CP compressor projects local rows and the halo through two
    calls of the same linear; under GTP the second call would be an on-demand gather.
    """
    if dist.get_world_size() != 4:
        pytest.skip("Requires 4 ranks")
    try:
        for opt_in, expected in (([], 2), (OPT_IN, 1)):
            model, opt, pg, _ = _build(
                layer_number, 4, num_sequence_shards=2, opt_in=opt_in, thd=True
            )
            linears = {
                name: module
                for name, module in model.module.named_modules()
                if name.endswith(("compressor.linear_wkv", "compressor.linear_wgate"))
            }
            assert linears, "no compressor linears found"
            calls = dict.fromkeys(linears, 0)
            handles = [
                module.register_forward_pre_hook(
                    lambda _m, _a, name=name: calls.__setitem__(name, calls[name] + 1)
                )
                for name, module in linears.items()
            ]
            try:
                _step(model, opt, pg, 0, thd=True)
            finally:
                for handle in handles:
                    handle.remove()
            assert calls == dict.fromkeys(linears, expected), f"opt_in={opt_in}: {calls}"
    finally:
        ps.destroy_model_parallel()
        reset_gtp_state()


def test_checkpoint_round_trip(tmp_path_dist_ckpt):
    """Model and Adam state of the opted-in shards survive a GTP4 save/load."""
    from megatron.core.dist_checkpointing import ShardedTensor, load, save
    from tests.unit_tests.dist_checkpointing import TempNamedDir

    if dist.get_world_size() != 4:
        pytest.skip("Requires 4 ranks")
    metadata = {"distrib_optim_sharding_type": "dp_reshardable"}

    def state(model, optimizer, pg, loading=False):
        model_state = model.module.sharded_state_dict(metadata={"dp_cp_group": pg.dp_cp_gtp_remat})
        return {
            "model": model_state,
            "optimizer": optimizer.sharded_state_dict(
                model_state, is_loading=loading, metadata=metadata
            ),
        }

    def leaves(value):
        if isinstance(value, ShardedTensor):
            yield value
        elif isinstance(value, dict):
            if getattr(value.get("padding"), "data", False):
                return
            for child in value.values():
                yield from leaves(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                yield from leaves(child)

    def snapshot(state_dict):
        return {
            (leaf.key, leaf.global_offset): leaf.data.clone()
            for leaf in leaves(state_dict)
            if leaf.data is not None
        }

    try:
        model, optimizer, pg, _ = _build(2, 4, distopt=True)
        _step(model, optimizer, pg, 0)
        saved = state(model, optimizer, pg)
        keys = {leaf.key for leaf in leaves(saved["model"])}
        for suffix in OPTED_IN[2]:
            assert f"attn.{suffix}" in keys, f"missing checkpoint key attn.{suffix}"
        for leaf in leaves(saved["optimizer"]):
            if "exp_avg" in leaf.key and leaf.data is not None:
                leaf.data.fill_(dist.get_rank() + 1)
        expected = snapshot(saved["optimizer"])
        expected_weights = {n: p.detach().clone() for n, p in model.module.named_parameters()}
        with TempNamedDir(tmp_path_dist_ckpt / "dsv4_gtp_opt_in", sync=True) as directory:
            save(saved, directory)
            model, optimizer, pg, _ = _build(2, 4, distopt=True)
            restored = load(state(model, optimizer, pg, loading=True), directory)
            model.module.load_state_dict(restored["model"])
            optimizer.load_state_dict(restored["optimizer"])
            actual = snapshot(state(model, optimizer, pg)["optimizer"])
            assert actual.keys() == expected.keys()
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            for name, param in model.module.named_parameters():
                torch.testing.assert_close(param, expected_weights[name], rtol=0, atol=0)
    finally:
        ps.destroy_model_parallel()
        reset_gtp_state()
