# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""dp_balanced THD sequence packing with GTP sequence shards (CP folded into GTP).

With ``tensor_parallel_num_sequence_shards`` the GTP_remat ranks of a weight group split
into sequence shards, which join CP, and batch shards, which join DP. The packing
scheduler must give one pack to every runtime CP group, distinct packs to the batch
shards, and per-token loss gradients that match ordinary CP x DP training.

Run the distributed test with torchrun on four GPUs.
"""

import random

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state as ps
from megatron.core.datasets.data_schedule import (
    get_batch_on_this_rank_for_sequence_packing,
    wrap_data_iterator,
)
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.tensor_parallel.gtp_parallel_layout import GTPParallelLayout
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)


def _group_of(groups, rank):
    return next(group for group in groups if rank in group)


@pytest.mark.parametrize(
    "tp,cp,weight,shards,dp",
    # Configured CP, GTP_remat weight shards (excluding TP), sequence shards, residual DP.
    [
        (1, 1, 4, 2, 1),
        (1, 1, 64, 16, 1),  # The DSV4 recipe: one weight group, 4 batch shards.
        (1, 1, 64, 16, 4),
        (2, 1, 8, 2, 2),
        (1, 2, 2, 2, 2),  # Configured CP, no batch shards.
        (1, 2, 4, 2, 1),  # Configured CP with batch shards: rejected.
        (2, 2, 4, 2, 2),  # Rejected.
        (1, 4, 8, 2, 1),  # Rejected.
    ],
)
def test_dp_balanced_columns_follow_runtime_cp_groups(tp, cp, weight, shards, dp):
    """dp_balanced gives DPxCP rank j the pack j // CP; check that against the GTP layout.

    The config must accept exactly the layouts where every runtime CP group shares one
    pack and the batch partitions get distinct packs.
    """
    world = tp * cp * weight * dp
    layout = GTPParallelLayout(world, tp, 1, cp, weight, num_sequence_shards=shards)
    # Groups as initialize_model_parallel builds them under GTP sequence sharding.
    batch_groups = layout.data.get_ranks("gtp_remat-dp")
    cp_groups = layout.data.get_ranks("cp")
    dp_cp_groups = layout.data.get_ranks("gtp_remat-dp-cp")
    dp_size, cp_size = len(batch_groups[0]), len(cp_groups[0])
    assert dp_size == layout.batch_parallel_size
    assert cp_size == cp * shards
    pack = {rank: _group_of(dp_cp_groups, rank).index(rank) // cp_size for rank in range(world)}
    mapping_ok = all(len({pack[rank] for rank in group}) == 1 for group in cp_groups) and all(
        sorted(pack[rank] for rank in group) == list(range(dp_size)) for group in batch_groups
    )
    assert mapping_ok == (cp == 1 or weight == shards)

    kwargs = dict(
        tensor_model_parallel_size=tp,
        sequence_parallel=tp > 1,
        tensor_parallel_num_weight_shards=tp * weight,
        tensor_parallel_num_sequence_shards=tp * shards,
        context_parallel_size=cp * shards,
        sequence_packing_scheduler="dp_balanced",
        max_seqlen_per_dp_cp_rank=256,
    )
    if mapping_ok:
        ModelParallelConfig(**kwargs)
    else:
        with pytest.raises(ValueError, match="requires configured context parallelism 1"):
            ModelParallelConfig(**kwargs)


def test_config_accepts_dp_balanced_only():
    common = dict(
        tensor_parallel_num_weight_shards=4,
        tensor_parallel_num_sequence_shards=2,
        context_parallel_size=2,
        max_seqlen_per_dp_cp_rank=256,
    )
    config = ModelParallelConfig(sequence_packing_scheduler="dp_balanced", **common)
    assert config.gtp_remat_num_sequence_shards == 2
    with pytest.raises(ValueError, match="supports only sequence_packing_scheduler='dp_balanced'"):
        ModelParallelConfig(sequence_packing_scheduler="default_dynamic_cp", **common)


# ---------------------------------------------------------------------------
# Four-GPU end-to-end check against ordinary CP x DP.
# ---------------------------------------------------------------------------

_HIDDEN = 256
_VOCAB = 97
_MAX_SEQLEN_PER_RANK = 256


@pytest.fixture
def _enable_cp_attention(set_env, monkeypatch):
    # The common unit fixture disables both TE attention backends; THD CP needs fused.
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTP_CONFIG,
        update_gtp_config,
    )

    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    names = ("pad_for_alignment", "calculate_per_token_loss", "reduce_scatter_with_fp32_accumulation")
    original = {name: getattr(GTP_CONFIG, name) for name in names}
    update_gtp_config(reduce_scatter_with_fp32_accumulation=False)
    yield
    update_gtp_config(**original)


def _lengths(num_samples=16):
    rng = random.Random(7)
    # Multiples of 16 keep every sequence divisible by 2 x CP for the zigzag split.
    return [16 * rng.randint(2, 16) for _ in range(num_samples)]


def _samples(lengths, sample_ids):
    samples = []
    for sample_id in sample_ids:
        length = lengths[sample_id]
        generator = torch.Generator(device="cuda").manual_seed(100 + sample_id)
        scalar = torch.tensor([length], dtype=torch.int32, device="cuda")
        samples.append(
            {
                "tokens": torch.randint(
                    0, _VOCAB, (length,), generator=generator, device="cuda"
                ),
                # Labels carry the sample ID so that packs can be traced to samples.
                "labels": torch.full((length,), sample_id, dtype=torch.int64, device="cuda"),
                "loss_mask": torch.ones(length, dtype=torch.float32, device="cuda"),
                "position_ids": torch.arange(length, dtype=torch.int64, device="cuda"),
                "original_seq_len": scalar,
                "padded_seq_len": scalar.clone(),
            }
        )
    return samples


def _build(cp, weight, shards, initial=None, packing=True):
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTPShardedParam,
        reset_gtp_state,
        update_gtp_config,
    )
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.transformer_config import TransformerConfig

    ps.destroy_model_parallel()
    reset_gtp_state()
    runtime_cp = cp * shards
    ps.initialize_model_parallel(
        context_parallel_size=runtime_cp,
        gtp_remat_size=weight,
        gtp_remat_num_sequence_shards=shards,
    )
    pg = ProcessGroupCollection.use_mpu_process_groups()
    model_parallel_cuda_manual_seed(42)
    update_gtp_config(pad_for_alignment=0, calculate_per_token_loss=True)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=_HIDDEN,
        num_attention_heads=8,
        ffn_hidden_size=512,
        tensor_parallel_num_weight_shards=weight,
        tensor_parallel_num_sequence_shards=shards,
        context_parallel_size=runtime_cp,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_backend=AttnBackend.fused,
        cp_comm_type="p2p",
        add_bias_linear=True,
        gradient_accumulation_fusion=False,
        calculate_per_token_loss=True,
        sequence_packing_scheduler="dp_balanced" if packing else None,
        max_seqlen_per_dp_cp_rank=_MAX_SEQLEN_PER_RANK if packing else None,
    )
    assert pg.cp.size() == runtime_cp
    spec = get_gpt_layer_with_transformer_engine_spec()

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.share_embeddings_and_output_weights = False
            self.layer = spec.module(config, spec.submodules, layer_number=1, pg_collection=pg)

        def forward(self, x, packed_seq_params):
            return self.layer(x, attention_mask=None, packed_seq_params=packed_seq_params)[0]

    model = _Model().cuda()
    if initial is not None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                value = initial[name]
                if isinstance(param, GTPShardedParam):
                    value = value.chunk(weight, dim=0)[pg.gtp_remat.rank()]
                param.copy_(value)
    saved = {name: param.detach().clone() for name, param in model.named_parameters()}
    ddp = DistributedDataParallel(
        config,
        DistributedDataParallelConfig(overlap_grad_reduce=False, grad_reduce_in_fp32=True),
        model,
        pg_collection=pg,
    )
    return ddp, config, pg, saved


def _single_sequence_batches(samples):
    """THD microbatches of one sequence each, as NT4 feeds them without a scheduler."""
    for sample in samples:
        length = int(sample["original_seq_len"].item())
        offsets = torch.tensor([0, length], dtype=torch.int32, device="cuda")
        yield {
            **{key: sample[key] for key in ("tokens", "labels", "loss_mask", "position_ids")},
            "cu_seqlens": offsets,
            "cu_seqlens_padded": offsets.clone(),
            "max_seqlen": torch.tensor([length], dtype=torch.int32, device="cuda"),
        }


def _train_step(model, config, pg, lengths, table, packing=True):
    """Pack one global batch, run forward/backward, and finalize per-token gradients.

    Without ``packing`` each microbatch holds one sequence and no scheduler runs.
    """
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads

    model.zero_grad_buffer()
    data_rank, data_size = pg.dp_gtp_remat.rank(), pg.dp_gtp_remat.size()
    per_rank = len(lengths) // data_size
    samples = _samples(lengths, range(data_rank * per_rank, (data_rank + 1) * per_rank))
    if packing:
        packed, num_microbatches, seqlen_sum, _ = wrap_data_iterator(
            iter(samples), config, per_rank, pg_collection=pg
        )
    else:
        packed, num_microbatches, seqlen_sum = _single_sequence_batches(samples), per_rank, None

    packs, loss_sum, num_tokens = [], torch.zeros((), device="cuda"), 0
    for _ in range(num_microbatches):
        tokens, labels, loss_mask, _, _, packed_seq_params, _ = (
            get_batch_on_this_rank_for_sequence_packing(packed, pg_collection=pg, config=config)
        )
        output = model(table[tokens.view(-1)].unsqueeze(1), packed_seq_params)
        # A non-linear per-token loss avoids a near-zero gradient through LayerNorm.
        losses = output.float().square().mean(dim=-1).view(-1) * loss_mask.view(-1)
        losses.sum().backward()
        loss_sum += losses.detach().sum()
        num_tokens += int(loss_mask.sum().item())
        packs.append(
            (
                tuple(sorted(set(labels.view(-1).tolist()))),
                tuple(packed_seq_params.cu_seqlens_q.tolist()),
            )
        )

    local_tokens = num_tokens
    token_tensor = torch.tensor(num_tokens, device="cuda", dtype=torch.int64)
    finalize_model_grads([model], num_tokens=token_tensor, pg_collection=pg)
    dist.all_reduce(loss_sum)
    loss = float(loss_sum) / int(token_tensor)
    grads = {name: param.main_grad.clone() for name, param in model.module.named_parameters()}
    return {
        "num_microbatches": num_microbatches,
        "seqlen_sum": None if seqlen_sum is None else float(seqlen_sum),
        "packs": packs,
        "local_tokens": local_tokens,
        "global_tokens": int(token_tensor),
        "loss": loss,
        "grads": grads,
    }


@pytest.mark.usefixtures("_enable_cp_attention")
# fixed: every sample is one full pack (offline-packed fixed-length THD, as in the DSV4
# perf runs), so dp_balanced packs one sample per microbatch. no_scheduler feeds the same
# fixed-length THD samples one per microbatch without any scheduler (NT4's setup).
@pytest.mark.parametrize(
    "data,packing",
    [("varlen", True), ("fixed", True), ("fixed", False)],
    ids=["varlen_dp_balanced", "fixed_dp_balanced", "fixed_no_scheduler"],
)
@pytest.mark.parametrize(
    "cp,weight,shards,dp",
    [
        (1, 4, 2, 1),  # CLI CP 1: runtime CP2 x two batch shards (the recipe's shape).
        (1, 2, 2, 2),  # Runtime CP2, one batch shard, residual DP2.
        (2, 2, 2, 1),  # Configured CP2: runtime CP4, one batch shard.
    ],
)
def test_dp_balanced_packs_and_matches_cp_dp_reference(cp, weight, shards, dp, data, packing):
    from megatron.core.tensor_parallel.gtp_api import HAVE_GTP
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        GTPShardedParam,
        reset_gtp_state,
    )

    if not HAVE_GTP:
        pytest.skip("GTP requires TransformerEngine >= 2.19")
    if dist.get_world_size() != cp * weight * dp:
        pytest.skip(f"Requires {cp * weight * dp} ranks")

    if data == "fixed":
        # One pack's capacity: max_seqlen_per_dp_cp_rank x runtime CP.
        lengths = [_MAX_SEQLEN_PER_RANK * cp * shards] * 8
    else:
        lengths = _lengths()
    generator = torch.Generator(device="cuda").manual_seed(5)
    table = torch.randn(_VOCAB, _HIDDEN, generator=generator, device="cuda").bfloat16()
    try:
        # Reference: ordinary CP over the same runtime CP size, replicated weights.
        reference, ref_config, ref_pg, initial = _build(cp * shards, 1, 1, packing=packing)
        expected = _train_step(reference, ref_config, ref_pg, lengths, table, packing)

        model, config, pg, _ = _build(cp, weight, shards, initial=initial, packing=packing)
        assert pg.cp.size() == ref_pg.cp.size()
        assert pg.dp_gtp_remat.size() == ref_pg.dp.size()
        result = _train_step(model, config, pg, lengths, table, packing)

        # Pack ownership: one pack per runtime CP group, distinct packs across batch partitions.
        record = (
            dist.get_rank(),
            dist.get_process_group_ranks(pg.cp),
            dist.get_process_group_ranks(pg.dp_gtp_remat),
            result["packs"],
            result["local_tokens"],
            result["num_microbatches"],
        )
        records = [None] * dist.get_world_size()
        dist.all_gather_object(records, record)
        by_rank = {entry[0]: entry for entry in records}
        assert len({entry[5] for entry in records}) == 1
        for entry in records:
            for sibling in entry[1]:
                assert by_rank[sibling][3] == entry[3], "CP ranks received different packs"
            owned = [
                {sample for pack, _ in by_rank[member][3] for sample in pack}
                for member in entry[2]
            ]
            assert sum(len(samples) for samples in owned) == len(lengths), owned
            assert set().union(*owned) == set(range(len(lengths)))

        # Token and sample accounting.
        if packing:
            assert result["seqlen_sum"] == pytest.approx(sum(lengths))
        assert result["global_tokens"] == sum(lengths)
        assert sum(entry[4] for entry in records) == sum(lengths)
        assert result["num_microbatches"] == expected["num_microbatches"]
        if data == "fixed":
            assert result["num_microbatches"] == len(lengths) // pg.dp_gtp_remat.size()
            assert all(len(pack) == 1 for pack, _ in result["packs"])

        # Loss and per-token gradients match the CP x DP reference.
        assert result["loss"] == pytest.approx(expected["loss"], rel=1e-2)
        for name, param in model.module.named_parameters():
            target = expected["grads"][name]
            if isinstance(param, GTPShardedParam):
                target = target.chunk(weight, dim=0)[pg.gtp_remat.rank()]
            grad = result["grads"][name]
            assert grad.shape == target.shape, name
            error = (grad.float() - target.float()).norm() / target.float().norm().clamp(min=1e-12)
            assert error < 0.03, f"{name}: relative gradient error {float(error):.4f}"
    finally:
        ps.destroy_model_parallel()
        reset_gtp_state()
