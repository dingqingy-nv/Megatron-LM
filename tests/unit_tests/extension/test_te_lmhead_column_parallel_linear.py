# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for TELMHeadColumnParallelLinear and is_mxfp8_output_proj_active."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import HAVE_TE, TELMHeadColumnParallelLinear
from megatron.core.fp8_utils import is_mxfp8_output_proj_active
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

_IS_BLACKWELL = torch.cuda.is_available() and (torch.cuda.get_device_properties(0).major >= 10)


def _fake_config(*, fp8_output_proj=True, fp8=True, fp8_recipe="mxfp8", fp4=None):
    """SimpleNamespace stub of TransformerConfig used by is_mxfp8_output_proj_active."""
    return SimpleNamespace(fp8_output_proj=fp8_output_proj, fp8=fp8, fp8_recipe=fp8_recipe, fp4=fp4)


class TestIsMxfp8OutputProjActive:
    """Pure-Python tests for the gating helper."""

    def test_returns_true_for_complete_mxfp8_config(self):
        if not HAVE_TE:
            pytest.skip("TE not installed; helper always returns False")
        assert is_mxfp8_output_proj_active(_fake_config()) is True

    def test_returns_false_when_flag_off(self):
        assert is_mxfp8_output_proj_active(_fake_config(fp8_output_proj=False)) is False

    def test_returns_false_when_fp8_off(self):
        assert is_mxfp8_output_proj_active(_fake_config(fp8=False)) is False

    def test_returns_false_for_non_mxfp8_recipe(self):
        assert is_mxfp8_output_proj_active(_fake_config(fp8_recipe="tensorwise")) is False
        assert is_mxfp8_output_proj_active(_fake_config(fp8_recipe="delayed")) is False
        assert is_mxfp8_output_proj_active(_fake_config(fp8_recipe="blockwise")) is False

    def test_accepts_enum_style_recipe(self):
        if not HAVE_TE:
            pytest.skip("TE not installed; helper always returns False")
        enum_like = SimpleNamespace(value="mxfp8")
        assert is_mxfp8_output_proj_active(_fake_config(fp8_recipe=enum_like)) is True

    def test_returns_false_when_attributes_missing(self):
        assert is_mxfp8_output_proj_active(SimpleNamespace()) is False

    def test_returns_true_for_fp4(self):
        """FP4 models run the LM head under its own MXFP8 autocast, without fp8 set."""
        if not HAVE_TE:
            pytest.skip("TE not installed; helper always returns False")
        assert is_mxfp8_output_proj_active(_fake_config(fp8=None, fp4="e2m1")) is True

    def test_returns_false_for_fp4_when_flag_off(self):
        config = _fake_config(fp8_output_proj=False, fp8=None, fp4="e2m1")
        assert is_mxfp8_output_proj_active(config) is False


@pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine not installed")
class TestTELMHeadColumnParallelLinearRejections:
    """Constructor validation checks.

    Each invalid kwarg triggers a raise before super().__init__() runs, so these
    tests do not require GPU initialization of the TE parent.
    """

    def _kwargs(self, **overrides):
        kwargs = dict(
            input_size=8, output_size=16, config=_fake_config(), init_method=lambda w: None
        )
        kwargs.update(overrides)
        return kwargs

    def test_rejects_inactive_config(self):
        with pytest.raises(RuntimeError, match="fp8_output_proj=True"):
            TELMHeadColumnParallelLinear(**self._kwargs(config=_fake_config(fp8=False)))

    def test_rejects_keep_master_weight_for_test(self):
        with pytest.raises(ValueError, match="keep_master_weight_for_test"):
            TELMHeadColumnParallelLinear(**self._kwargs(keep_master_weight_for_test=True))

    def test_rejects_skip_weight_param_allocation(self):
        with pytest.raises(ValueError, match="skip_weight_param_allocation"):
            TELMHeadColumnParallelLinear(**self._kwargs(skip_weight_param_allocation=True))

    def test_rejects_embedding_activation_buffer(self):
        with pytest.raises(ValueError, match="defer_embedding_wgrad_compute"):
            TELMHeadColumnParallelLinear(**self._kwargs(embedding_activation_buffer=[]))

    def test_rejects_grad_output_buffer(self):
        with pytest.raises(ValueError, match="defer_embedding_wgrad_compute"):
            TELMHeadColumnParallelLinear(**self._kwargs(grad_output_buffer=[]))

    def test_rejects_disable_grad_reduce(self):
        with pytest.raises(ValueError, match="disable_grad_reduce"):
            TELMHeadColumnParallelLinear(**self._kwargs(disable_grad_reduce=True))

    def test_rejects_output_dtype(self):
        with pytest.raises(ValueError, match="output_dtype"):
            TELMHeadColumnParallelLinear(**self._kwargs(output_dtype=torch.float32))


class TestFp8OutputProjConfigValidation:
    """fp8_output_proj needs fp8 with the mxfp8 recipe, or fp4."""

    def test_rejects_without_fp8_or_fp4(self):
        with pytest.raises(ValueError, match="fp8_output_proj must be used together with fp8"):
            TransformerConfig(
                num_layers=2, hidden_size=12, num_attention_heads=4, fp8_output_proj=True
            )

    def test_rejects_non_mxfp8_recipe(self):
        with pytest.raises(ValueError, match="fp8_output_proj requires fp8_recipe='mxfp8'"):
            TransformerConfig(
                num_layers=2,
                hidden_size=12,
                num_attention_heads=4,
                fp8="e4m3",
                fp8_recipe="tensorwise",
                fp8_output_proj=True,
            )

    def test_accepts_fp4(self):
        config = TransformerConfig(
            num_layers=2, hidden_size=12, num_attention_heads=4, fp4="e2m1", fp8_output_proj=True
        )
        assert config.fp8_output_proj and config.fp8 is None


def _lm_head_config(**overrides):
    kwargs = dict(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        use_cpu_initialization=False,
        params_dtype=torch.bfloat16,
        bf16=True,
        fp8_output_proj=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


class TestGPTModelOutputLayerSelection:
    """Verify GPTModel picks the right output-layer class based on config."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def test_default_uses_column_parallel_linear(self):
        """Without fp8_output_proj, the LM head is the plain ColumnParallelLinear."""
        config = TransformerConfig(
            num_layers=2, hidden_size=12, num_attention_heads=4, use_cpu_initialization=True
        )
        model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=4,
        )
        assert isinstance(model.output_layer, tensor_parallel.ColumnParallelLinear)
        assert not isinstance(model.output_layer, TELMHeadColumnParallelLinear)

    @pytest.mark.internal
    def test_logit_dtype_is_forwarded_to_output_layer(self):
        config = TransformerConfig(
            num_layers=2, hidden_size=12, num_attention_heads=4, use_cpu_initialization=True
        )
        model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=4,
            logit_dtype=torch.float32,
        )
        assert model.output_layer.output_dtype == torch.float32

    @pytest.mark.internal
    @pytest.mark.skipif(
        not _IS_BLACKWELL, reason="MXFP8 output projection requires Blackwell (SM >= 10)"
    )
    def test_mxfp8_active_uses_te_lm_head(self):
        """With fp8_output_proj=True under mxfp8, the LM head is TELMHeadColumnParallelLinear."""
        config = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            use_cpu_initialization=False,
            params_dtype=torch.bfloat16,
            bf16=True,
            fp8="hybrid",
            fp8_recipe="mxfp8",
            fp8_output_proj=True,
        )
        model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=128,
            max_sequence_length=8,
        )
        assert isinstance(model.output_layer, TELMHeadColumnParallelLinear)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not _IS_BLACKWELL, reason="MXFP8 output projection requires Blackwell (SM >= 10)"
    )
    def test_fp4_uses_te_lm_head(self):
        """With fp8_output_proj=True under fp4, the LM head is TELMHeadColumnParallelLinear."""
        model = GPTModel(
            config=_lm_head_config(fp4="e2m1"),
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=128,
            max_sequence_length=8,
        )
        assert isinstance(model.output_layer, TELMHeadColumnParallelLinear)


@pytest.mark.internal
@pytest.mark.skipif(
    not _IS_BLACKWELL, reason="MXFP8 output projection requires Blackwell (SM >= 10)"
)
class TestTELMHeadColumnParallelLinearFp4Forward:
    """Under fp4 the LM head runs under its own MXFP8 autocast, as it does under fp8 mxfp8."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_fp4_matches_mxfp8_lm_head(self):
        heads = []
        for overrides in ({"fp8": "e4m3", "fp8_recipe": "mxfp8"}, {"fp4": "e2m1"}):
            heads.append(
                TELMHeadColumnParallelLinear(
                    128,
                    256,
                    config=_lm_head_config(**overrides),
                    init_method=torch.nn.init.normal_,
                    bias=False,
                )
            )
        mxfp8_head, fp4_head = heads
        fp4_head.load_state_dict(mxfp8_head.state_dict())

        torch.manual_seed(0)
        x = torch.randn(64, 2, 128, dtype=torch.bfloat16, device="cuda")
        grad_output = torch.randn(64, 2, 256, dtype=torch.bfloat16, device="cuda")
        results = []
        for head in heads:
            inp = x.clone().requires_grad_(True)
            output, _ = head(inp)
            output.backward(grad_output)
            assert head.fp8_meta["recipe"].mxfp8()
            results.append((output.detach(), inp.grad, head.weight.grad))
        (ref_out, ref_dx, ref_dw), (out, dx, dw) = results
        assert torch.equal(out, ref_out)
        assert torch.equal(dx, ref_dx)
        assert torch.equal(dw, ref_dw)


@pytest.mark.internal
@pytest.mark.skipif(
    not _IS_BLACKWELL, reason="MXFP8 output projection requires Blackwell (SM >= 10)"
)
class TestTELMHeadSharedByMTP:
    """With MTP the main and MTP heads call the LM head twice per microbatch on one weight.

    Both calls must add their weight gradient into main_grad (gradient_accumulation_fusion).
    is_first_microbatch=True on the step's first call would make TE overwrite main_grad in that
    call's backward, which runs after the MTP call's backward and drops the MTP gradient.
    """

    hidden, vocab, tokens = 128, 256, 64

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _head(self, mtp_num_layers):
        config = _lm_head_config(
            fp8="e4m3",
            fp8_recipe="mxfp8",
            gradient_accumulation_fusion=True,
            mtp_num_layers=mtp_num_layers,
        )
        head = TELMHeadColumnParallelLinear(
            self.hidden, self.vocab, config=config, init_method=torch.nn.init.normal_, bias=False
        )
        head.weight.main_grad = torch.zeros(
            head.weight.shape, dtype=torch.float32, device=head.weight.device
        )
        head.weight.grad_added_to_main_grad = False
        return head

    def _inputs(self, microbatches):
        torch.manual_seed(0)
        shape_x, shape_g = (self.tokens, 1, self.hidden), (self.tokens, 1, self.vocab)
        return [
            [
                (
                    torch.randn(shape_x, dtype=torch.bfloat16, device="cuda"),
                    torch.randn(shape_g, dtype=torch.bfloat16, device="cuda"),
                )
                for _ in range(2)  # main head, MTP head
            ]
            for _ in range(microbatches)
        ]

    def _run_step(self, head, inputs):
        """One step: per microbatch, main head then MTP head forward, one backward for both."""
        head.weight.main_grad.zero_()
        head.is_first_microbatch = True  # as at the start of every quantized step
        for calls in inputs:
            outputs, grads = [], []
            for x, g in calls:
                out, _ = head(x.clone().requires_grad_(True))
                outputs.append(out)
                grads.append(g)
            torch.autograd.backward(outputs, grads)
            head.weight.grad = None  # TE's dummy wgrad; MCore DDP's grad hook drops it the same way
        return head.weight.main_grad.clone()

    def _reference(self, head, inputs):
        """Sum of each call's weight gradient, every call accumulating into a zeroed buffer."""
        total = torch.zeros_like(head.weight.main_grad)
        was_repeated = getattr(head, "is_repeated_layer", False)
        head.is_repeated_layer = True
        for calls in inputs:
            for x, g in calls:
                head.weight.main_grad.zero_()
                out, _ = head(x.clone().requires_grad_(True))
                out.backward(g)
                head.weight.grad = None
                total += head.weight.main_grad
        head.is_repeated_layer = was_repeated
        return total

    def test_mtp_marks_lm_head_repeated(self):
        assert self._head(mtp_num_layers=1).is_repeated_layer is True
        assert not getattr(self._head(mtp_num_layers=None), "is_repeated_layer", False)

    def test_both_heads_accumulate_into_main_grad(self):
        head = self._head(mtp_num_layers=1)
        inputs = self._inputs(microbatches=2)
        got = self._run_step(head, inputs)
        ref = self._reference(head, inputs)
        # Missing one call's gradient would differ by a whole [vocab, hidden] GEMM.
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-3)

    def test_unmarked_head_drops_the_mtp_gradient(self):
        """Control: without the repeated-layer mark the first microbatch's MTP gradient is lost."""
        head = self._head(mtp_num_layers=1)
        head.is_repeated_layer = False
        inputs = self._inputs(microbatches=2)
        got = self._run_step(head, inputs)
        ref = self._reference(head, inputs)
        mtp_first = self._reference(head, [inputs[0][1:]])
        torch.testing.assert_close(got, ref - mtp_first, rtol=1e-4, atol=1e-3)
