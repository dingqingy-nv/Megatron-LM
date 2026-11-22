# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GTP weight sharding of DSv4's grouped output projection (TE ``ops.BatchedLinear``).

GTP attaches through TE *module* constructors, so the fusible-op grouped projection used to stay
replicated. These tests build the projection with GTP and check it against a GTP-off reference:
sharding, numerics and gradients (BF16, MXFP8 compute, MXFP8 parameters), Muon's matrix, and the
legacy 2D checkpoint layout. Run with 4 ranks (GTP4).
"""

import copy
from contextlib import nullcontext

import pytest
import torch

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention import (
    _build_attention,
    _get_te_batched_linear,
    _make_config,
)

if HAVE_TE:
    import transformer_engine.common.recipe as te_recipe
    import transformer_engine.pytorch as te_pytorch
    from transformer_engine.pytorch.tensor import QuantizedTensor as TEQuantizedTensor

GTP_SIZE = 4
GROUPS = 8
RANK = 128  # out_features % 128 == 0 so TE keeps GEMM-swizzled MXFP8 weight scales
SEQ, BATCH = 16, 8

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    pytest.mark.skipif(not HAVE_TE, reason="transformer_engine not available"),
]


def _deterministic_init(weight: torch.Tensor) -> None:
    """RNG-free init, so GTP and reference builds start from identical weights."""
    with torch.no_grad():
        values = torch.arange(weight.numel(), device=weight.device, dtype=torch.float32)
        weight.copy_((torch.sin(values * 0.37) * 0.05).view_as(weight))


def _mxfp8_recipe():
    return te_recipe.MXFP8BlockScaling(fp8_format=te_recipe.Format.E4M3, backward_override=None)


def _dequant(t: torch.Tensor) -> torch.Tensor:
    from megatron.core.tensor_parallel.gtp_api import dequantize_gtp_native_fp8, is_gtp_param

    if isinstance(t, TEQuantizedTensor):
        return dequantize_gtp_native_fp8(t) if is_gtp_param(t) else t.dequantize()
    return t.detach()


class TestDSv4OGroupProjGTP:
    @pytest.fixture(autouse=True)
    def setup(self):
        if Utils.world_size % GTP_SIZE != 0:
            pytest.skip(f"needs a world size divisible by {GTP_SIZE}")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=Utils.world_size // GTP_SIZE,
            gtp_remat_size=GTP_SIZE,
        )
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
            GTP_CONFIG,
            configure_gtp_remat_from_recipe,
            reset_gtp_state,
            update_gtp_config,
        )

        saved_pad = GTP_CONFIG.pad_for_alignment
        # The DSv4 MXFP8 recipe's GTP alignment, so every GTP-sharded weight in the layer
        # (not just o_group_proj) stays MXFP8-quantizable.
        configure_gtp_remat_from_recipe(fp8_recipe="mxfp8", fp8=True)
        reset_gtp_state()
        yield
        reset_gtp_state()
        update_gtp_config(pad_for_alignment=saved_pad)
        Utils.destroy_model_parallel()

    def _build(self, *, gtp: bool, quantized_weight: bool):
        if _get_te_batched_linear() is None:
            pytest.skip("Transformer Engine BatchedLinear is not available")
        torch.manual_seed(1234)
        model_parallel_cuda_manual_seed(1234)
        config = _make_config(output_projection_groups=GROUPS, output_projection_lora_rank=RANK)
        config.use_cpu_initialization = False
        config.init_method = _deterministic_init
        pg = ProcessGroupCollection.use_mpu_process_groups()
        if not gtp:
            # The gtp_remat-excluded DP group is a singleton here: GTP off, same ranks.
            pg = copy.copy(pg)
            pg.gtp_remat = pg.dp
            assert pg.gtp_remat.size() == 1
        init_context = (
            te_pytorch.quantized_model_init(enabled=True, recipe=_mxfp8_recipe())
            if quantized_weight
            else nullcontext()
        )
        with init_context:
            attn = _build_attention(config, layer_number=1, pg_collection=pg)
        return attn.cuda(), config

    def _rows_per_rank(self):
        return GROUPS * RANK // GTP_SIZE

    @pytest.mark.parametrize("quantized_weight", [False, True], ids=["bf16_param", "mxfp8_param"])
    def test_weight_is_gtp_sharded(self, quantized_weight):
        """The reproducer: with GTP on, o_group_proj must hold 1/GTP of the rows."""
        from megatron.core.tensor_parallel.gtp_api import is_gtp_param

        if quantized_weight and not te_pytorch.is_mxfp8_available():
            pytest.skip("MXFP8 unavailable")
        attn, config = self._build(gtp=True, quantized_weight=quantized_weight)
        ref, _ = self._build(gtp=False, quantized_weight=quantized_weight)
        weight = attn.linear_o_group_proj.weight
        in_features = ref.linear_o_group_proj.weight.size(-1)

        assert is_gtp_param(weight), "o_group_proj weight is not GTP-sharded (replicated)"
        assert weight.group.size() == GTP_SIZE
        assert tuple(weight.shape) == (self._rows_per_rank(), in_features)
        assert weight.numel() * GTP_SIZE == ref.linear_o_group_proj.weight.numel()
        assert isinstance(weight, TEQuantizedTensor) == quantized_weight
        # Muon must not get the replicated-only grouped-matrix override: the 2D GTP shard
        # already is a row block of the [G * R, D] matrix it orthogonalizes.
        assert getattr(weight, "muon_matrix_shape", None) is None
        assert not is_gtp_param(ref.linear_o_group_proj.weight)

        # Sharding slices the full initialized weight: exactly the reference rows (MXFP8
        # re-quantization of MXFP8 values is lossless).
        gtp_rank = weight.group.rank()
        rows = slice(gtp_rank * self._rows_per_rank(), (gtp_rank + 1) * self._rows_per_rank())
        ref_rows = _dequant(ref.linear_o_group_proj.weight).reshape(-1, in_features)[rows]
        assert torch.equal(_dequant(weight), ref_rows)

    @pytest.mark.parametrize(
        ("use_mxfp8", "quantized_weight"),
        [(False, False), (True, False), (True, True)],
        ids=["bf16", "mxfp8", "mxfp8_param"],
    )
    def test_forward_backward_match_gtp_off(self, use_mxfp8, quantized_weight):
        """Output, dgrad and the reduce-scattered wgrad match the GTP-off reference."""
        if use_mxfp8 and not te_pytorch.is_mxfp8_available():
            pytest.skip("MXFP8 unavailable")
        attn, config = self._build(gtp=True, quantized_weight=quantized_weight)
        ref, _ = self._build(gtp=False, quantized_weight=quantized_weight)
        weight = attn.linear_o_group_proj.weight
        ref_weight = ref.linear_o_group_proj.weight
        in_features = ref_weight.size(-1)
        # DDP normally attaches main_grad; GTP reduce-scatters the wgrad into it.
        weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")

        # Same input on every rank: the GTP mean-reduction then returns that rank's wgrad rows.
        gen = torch.Generator(device="cuda").manual_seed(7)
        x = torch.empty(SEQ, BATCH, GROUPS, in_features, device="cuda", dtype=torch.bfloat16)
        x.uniform_(-1, 1, generator=gen)
        dy = torch.empty(SEQ, BATCH, GROUPS, RANK, device="cuda", dtype=torch.bfloat16)
        dy.uniform_(-1, 1, generator=gen)

        def run(module):
            inp = x.clone().requires_grad_(True)
            ctx = (
                te_pytorch.autocast(enabled=True, recipe=_mxfp8_recipe())
                if use_mxfp8
                else nullcontext()
            )
            with ctx:
                out = module._apply_linear_o_group_proj(inp)
            out.backward(dy)
            return out, inp.grad

        out_ref, dx_ref = run(ref)
        out, dx = run(attn)
        from megatron.core.tensor_parallel.gtp_api import (
            wait_for_gtp_grad_reduction_on_current_stream,
        )

        wait_for_gtp_grad_reduction_on_current_stream()
        torch.cuda.synchronize()

        torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx, dx_ref, rtol=0, atol=0)
        gtp_rank = weight.group.rank()
        rows = slice(gtp_rank * self._rows_per_rank(), (gtp_rank + 1) * self._rows_per_rank())
        wgrad_ref = ref_weight.grad.float().reshape(-1, in_features)[rows]
        # The reference wgrad is rounded to BF16; GTP emits main_grad's FP32 and reduces it.
        torch.testing.assert_close(weight.main_grad, wgrad_ref, rtol=1e-2, atol=1e-2)
        assert weight.main_grad.abs().sum() > 0

    def test_muon_orthogonalizes_the_same_matrix(self):
        """Muon on the GTP row shard equals Muon on the legacy [G * R, D] matrix."""
        from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

        attn, _ = self._build(gtp=True, quantized_weight=False)
        ref, _ = self._build(gtp=False, quantized_weight=False)
        weight = attn.linear_o_group_proj.weight
        ref_weight = ref.linear_o_group_proj.weight
        assert ref_weight.muon_matrix_shape == (GROUPS * RANK, ref_weight.size(-1))

        gen = torch.Generator(device="cuda").manual_seed(11)
        grad_full = torch.randn(ref_weight.shape, device="cuda", generator=gen)
        gtp_rank = weight.group.rank()
        rows = slice(gtp_rank * self._rows_per_rank(), (gtp_rank + 1) * self._rows_per_rank())
        grad_shard = grad_full.reshape(-1, grad_full.size(-1))[rows].contiguous()

        pg = attn.pg_collection
        expected = TensorParallelMuon(
            params=[ref_weight], pg_collection=ref.pg_collection, tp_mode="duplicated"
        ).orthogonalize(ref_weight, grad_full)
        actual = TensorParallelMuon(
            params=[weight], pg_collection=pg, tp_mode="duplicated"
        ).orthogonalize(weight, grad_shard)
        torch.testing.assert_close(
            actual, expected.reshape(-1, expected.size(-1))[rows], rtol=1e-3, atol=1e-3
        )

    @pytest.mark.parametrize("quantized_weight", [False, True], ids=["bf16_param", "mxfp8_param"])
    def test_checkpoint_uses_legacy_2d_layout(self, quantized_weight, tmp_path_dist_ckpt):
        """GTP saves into the legacy [G * R, D] checkpoint tensor and reloads across GTP sizes."""
        from megatron.core import dist_checkpointing
        from megatron.core.dist_checkpointing.mapping import ShardedTensor
        from tests.unit_tests.dist_checkpointing import TempNamedDir

        if quantized_weight and not te_pytorch.is_mxfp8_available():
            pytest.skip("MXFP8 unavailable")
        attn, _ = self._build(gtp=True, quantized_weight=quantized_weight)
        ref, _ = self._build(gtp=False, quantized_weight=quantized_weight)
        weight = attn.linear_o_group_proj.weight
        in_features = ref.linear_o_group_proj.weight.size(-1)
        checkpoint_shape = (GROUPS * RANK, in_features)
        gtp_rank = weight.group.rank()

        # Plain state dict: legacy key, this rank's rows.
        state_dict = attn.state_dict()
        assert "linear_o_group_proj.weight" not in state_dict
        assert tuple(state_dict["linear_o_group_proj"].shape) == (
            self._rows_per_rank(),
            in_features,
        )

        sharded = attn.sharded_state_dict()
        assert "linear_o_group_proj.weight" not in sharded
        sh = sharded["linear_o_group_proj"]
        assert isinstance(sh, ShardedTensor)
        assert sh.key == "linear_o_group_proj"
        assert sh.global_shape == checkpoint_shape
        assert sh.global_offset == (gtp_rank * self._rows_per_rank(), 0)
        assert sh.data.dtype == torch.bfloat16

        full = _dequant(ref.linear_o_group_proj.weight).reshape(checkpoint_shape).clone()
        with TempNamedDir(tmp_path_dist_ckpt / f"o_group_proj_gtp_{quantized_weight}") as ckpt:
            dist_checkpointing.save({"linear_o_group_proj": sh}, ckpt)
            # GTP4 -> GTP off: the legacy layout loads into the replicated 3D weight.
            ref_sharded = ref.sharded_state_dict()["linear_o_group_proj"]
            with torch.no_grad():
                if quantized_weight:
                    ref.linear_o_group_proj.weight.copy_(
                        torch.zeros_like(full).view(GROUPS, RANK, -1)
                    )
                else:
                    ref.linear_o_group_proj.weight.zero_()
            loaded = dist_checkpointing.load({"linear_o_group_proj": ref_sharded}, ckpt)
            ref.load_state_dict({**ref.state_dict(), **loaded}, strict=False)
            torch.testing.assert_close(
                _dequant(ref.linear_o_group_proj.weight).reshape(checkpoint_shape), full
            )

        if not quantized_weight:
            # GTP off -> GTP4.
            with TempNamedDir(tmp_path_dist_ckpt / "o_group_proj_ref") as ckpt:
                dist_checkpointing.save(
                    {"linear_o_group_proj": ref.sharded_state_dict()["linear_o_group_proj"]}, ckpt
                )
                with torch.no_grad():
                    weight.zero_()
                sh = attn.sharded_state_dict()["linear_o_group_proj"]
                loaded = dist_checkpointing.load({"linear_o_group_proj": sh}, ckpt)
                attn.load_state_dict({**attn.state_dict(), **loaded}, strict=False)
                rows = slice(
                    gtp_rank * self._rows_per_rank(), (gtp_rank + 1) * self._rows_per_rank()
                )
                torch.testing.assert_close(weight.detach(), full[rows])
