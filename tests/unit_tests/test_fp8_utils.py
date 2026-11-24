# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from contextlib import nullcontext
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from megatron.core import fp8_utils
from megatron.core.transformer import TransformerConfig
from megatron.training.utils import get_device_arch_version
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    HAVE_MXFP8_TENSOR = True
except ImportError:
    HAVE_MXFP8_TENSOR = False

# MXFP8 needs Blackwell or newer.
mxfp8_available = HAVE_MXFP8_TENSOR and get_device_arch_version() >= 10
reason_for_no_mxfp8 = "MXFP8 requires Transformer Engine and device arch >= 10"


@pytest.mark.skipif(not fp8_utils.HAVE_TE, reason="Transformer Engine is not installed")
@pytest.mark.parametrize(
    ("is_init", "config_values", "te_helper"),
    [
        (
            False,
            {"fp8": "hybrid", "fp4": None, "fp8_param": False, "fp4_param": False},
            "fp8_autocast",
        ),
        (True, {"fp8": None, "fp4": None, "fp8_param": True, "fp4_param": False}, "fp8_model_init"),
    ],
)
def test_get_fp8_disabled_context_uses_disabled_te_context(is_init, config_values, te_helper):
    config = Mock(**config_values)
    disabled_context = Mock()

    with patch.object(
        fp8_utils.transformer_engine.pytorch, te_helper, return_value=disabled_context
    ) as te_context:
        result = fp8_utils.get_fp8_disabled_context(config, is_init=is_init)

    assert result is disabled_context
    te_context.assert_called_once_with(enabled=False)


def _dummy_quantizer_factory(*args, **kwargs):
    return None


@pytest.mark.skipif(not fp8_utils.HAVE_TE, reason="Transformer Engine required")
def test_fp8_model_init_uses_custom_recipe_attrs(monkeypatch):
    if not hasattr(fp8_utils.transformer_engine.common.recipe, "CustomRecipe"):
        pytest.skip("CustomRecipe requires newer Transformer Engine")

    captured = {}

    def fake_fp8_model_init(enabled=False, recipe=None, **kwargs):
        captured["enabled"] = enabled
        captured["recipe"] = recipe
        captured["kwargs"] = kwargs
        return nullcontext()

    monkeypatch.setattr(fp8_utils.transformer_engine.pytorch, "fp8_model_init", fake_fp8_model_init)

    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        fp8="e4m3",
        fp8_param=True,
        fp8_recipe="custom",
        fp8_quantizer_factory="tests.unit_tests.test_fp8_utils._dummy_quantizer_factory",
        fp8_recipe_attrs={"_test_recipe_flag": "set"},
    )

    with fp8_utils.get_fp8_context(config, is_init=True):
        pass

    assert captured["enabled"] is True
    assert isinstance(captured["recipe"], fp8_utils.transformer_engine.common.recipe.CustomRecipe)
    assert captured["recipe"]._test_recipe_flag == "set"


class MockTELinear(nn.Module):
    """Mock TE Linear module for testing."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        return x @ self.weight.t()


class TestFP8Padding:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        # Clear the wrapped modules set before each test
        fp8_utils._fp8_inference_wrapped_modules.clear()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        fp8_utils._fp8_inference_wrapped_modules.clear()

    def test_prepare_model_for_fp8_inference_basic(self):
        """Test prepare_model_for_fp8_inference wraps TE modules."""

        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.te_layer = MockTELinear(128, 128)
                self.regular_layer = nn.Linear(128, 128)

        with (
            patch.object(fp8_utils, 'HAVE_TE', True),
            patch.object(fp8_utils, 'Fp8Padding'),
            patch.object(fp8_utils, 'Fp8Unpadding'),
            patch.object(fp8_utils, 'TE_LINEAR_TYPES', (MockTELinear,)),
        ):

            model = SimpleModel()
            original_te_forward = model.te_layer.forward
            original_regular_forward = model.regular_layer.forward

            # Prepare model
            prepared_model = fp8_utils.prepare_model_for_fp8_inference(model)

            # Check same model returned
            assert prepared_model is model

            # Check TE layer was wrapped
            assert model.te_layer.forward != original_te_forward
            assert model.te_layer in fp8_utils._fp8_inference_wrapped_modules

            # Check regular layer was not wrapped
            assert model.regular_layer.forward == original_regular_forward

    def test_padding_mechanism_works(self):
        """Test that the padding mechanism actually pads and unpads correctly."""

        with (
            patch.object(fp8_utils, 'HAVE_TE', True),
            patch.object(fp8_utils, 'Fp8Padding') as mock_pad_class,
            patch.object(fp8_utils, 'Fp8Unpadding') as mock_unpad_class,
        ):

            # Setup padding mock to pad from 6 to 16
            mock_pad_instance = Mock()
            mock_pad_instance.return_value = (torch.zeros(16, 8192), [16])
            mock_pad_class.return_value = mock_pad_instance

            # Setup unpadding mock to unpad from 16 to 6
            mock_unpad_instance = Mock()
            mock_unpad_instance.return_value = torch.zeros(6, 8192)
            mock_unpad_class.return_value = mock_unpad_instance

            # Create module and get access to padded_forward directly
            module = MockTELinear(4096, 4096)
            module.cuda()

            # Store original forward to track what it receives
            original_forward_input = None

            def track_forward(x):
                nonlocal original_forward_input
                original_forward_input = x
                return torch.randn(x.shape[0], x.shape[1], 4096).cuda()

            module.forward = track_forward

            # Manually create the wrapped forward function
            fp8_utils._wrap_te_linear_for_padding(module)
            padded_forward = module.forward

            # Mock FP8GlobalStateManager.is_fp8_enabled to return True
            with patch(
                'transformer_engine.pytorch.fp8.FP8GlobalStateManager.is_fp8_enabled',
                return_value=True,
            ):
                # Create input: (seq_len=6, batch=2, hidden=4096)
                input_tensor = torch.randn(6, 2, 4096).cuda()

                # Call padded_forward directly
                output = padded_forward(input_tensor)

            # Verify padding was called with correct reshaped input
            mock_pad_instance.assert_called_once()
            call_args = mock_pad_instance.call_args[0]
            assert call_args[0].shape == (6, 8192)  # Reshaped to 2D
            assert call_args[1] == [6]  # Split info

            # Verify the original forward received padded input with correct shape
            assert original_forward_input.shape == (16, 2, 4096)  # Padded to 16

            # Verify unpadding was called
            mock_unpad_instance.assert_called_once()
            unpad_args = mock_unpad_instance.call_args[0]
            assert unpad_args[0].shape == (16, 8192)  # Padded 2D tensor
            assert unpad_args[1] == [6]  # Original split

            # Verify output has original shape
            assert output.shape == (6, 2, 4096)  # Back to original seq_len


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
class TestCopyTensorsToQuantizedParams:
    """Cover the batched MXFP8 param copy-back used by _post_param_sync.

    ``copy_tensors_to_quantized_params`` bypasses ``copy_`` and calls the destination quantizer
    directly, so the contract to protect is that it still writes exactly what the per-param
    ``copy_tensor_to_quantized_param`` would have written.
    """

    SHAPES = [(1024, 512), (2048, 256), (512, 1024)]

    def _make_param(self, shape, swizzled=False):
        quantizer = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        # GEMM-swizzled scales, as MXFP8 primary weights keep them under
        # NVTE_MXFP8_PRESWIZZLE_PRIMARY_WEIGHTS=1.
        quantizer.optimize_for_gemm = swizzled
        tensor = quantizer.make_empty(shape, dtype=torch.bfloat16, device="cuda")
        return torch.nn.Parameter(tensor, requires_grad=False)

    def _raw_buffers(self, param):
        """The four buffers MXFP8 storage is made of, i.e. everything a cast writes."""
        data = param.data
        return (
            data._rowwise_data,
            data._rowwise_scale_inv,
            data._columnwise_data,
            data._columnwise_scale_inv,
        )

    def test_matches_per_param_copy(self):
        """Batched copy-back is bitwise identical to copying one param at a time."""
        torch.manual_seed(0)
        reference_params = [self._make_param(shape) for shape in self.SHAPES]
        batched_params = [self._make_param(shape) for shape in self.SHAPES]
        # Sources are flat slices, matching how _post_param_sync views the param buffer.
        srcs = [
            torch.randn(shape, dtype=torch.bfloat16, device="cuda").view(-1)
            for shape in self.SHAPES
        ]

        for param, src in zip(reference_params, srcs):
            fp8_utils.copy_tensor_to_quantized_param(param, src)
        fp8_utils.copy_tensors_to_quantized_params(batched_params, srcs)
        torch.cuda.synchronize()

        for reference, batched in zip(reference_params, batched_params):
            for expected, actual in zip(self._raw_buffers(reference), self._raw_buffers(batched)):
                assert torch.equal(expected, actual)

    def test_falls_back_without_quantizer(self):
        """A destination with no quantizer of its own still gets written."""
        param = self._make_param(self.SHAPES[0])
        param.data._quantizer = None
        src = torch.randn(self.SHAPES[0], dtype=torch.bfloat16, device="cuda").view(-1)

        fp8_utils.copy_tensors_to_quantized_params([param], [src])
        torch.cuda.synchronize()

        # A quantized copy of a non-zero source cannot be all zeros.
        assert param.data._rowwise_data.any()

    def test_empty_input(self):
        """No params is a no-op rather than an error."""
        fp8_utils.copy_tensors_to_quantized_params([], [])

    # GTP16 shards of the DSV4 proxy's dense MXFP8 weights: compact scales, and GEMM-swizzled ones,
    # some with rows or columns that are not whole 128-element tiles (their casts also zero the
    # scale padding).
    GRAPH_CASES = [
        ((448, 7168), False),
        ((1536, 448), False),
        ((96, 7168), True),
        ((512, 1536), True),
        ((4096, 224), True),
        ((2048, 7168), False),
    ]

    def _bucket(self, cases, swizzle_all=None):
        """Params of ``cases`` and their sources: slices of one flat BF16 buffer with padding
        between them, as ``_post_param_sync`` views a bucket's gathered ``param_data``."""
        offsets, start = [], 0
        for shape, _ in cases:
            offsets.append(start)
            start += shape[0] * shape[1] + 64
        flat = torch.zeros(start, dtype=torch.bfloat16, device="cuda")
        srcs = [
            flat[offset : offset + shape[0] * shape[1]]
            for offset, (shape, _) in zip(offsets, cases)
        ]

        def params():
            return [self._make_param(shape, swizzled) for shape, swizzled in cases]

        return flat, srcs, params

    def _refill(self, flat, generator):
        flat.copy_(
            torch.randn(flat.numel(), generator=generator, device="cuda", dtype=torch.float32) * 4.0
        )

    def _cast_outputs(self, param):
        """What a cast defines: the data buffers whole, and the scales without the padding of
        compact (not GEMM-swizzled) scales. TE's MXFP8 cast leaves that padding unspecified: two
        eager casts of one source can differ there, e.g. scale columns 14-15 of a (1536, 448)
        param. GEMM-swizzled scales have their padding zeroed by the cast, so they compare whole.
        """
        rowwise_data, rowwise_scale, columnwise_data, columnwise_scale = self._raw_buffers(param)
        if not param.data._quantizer.optimize_for_gemm:
            rows, cols = param.data.shape
            rowwise_scale = rowwise_scale[:rows, : cols // 32]
            columnwise_scale = columnwise_scale[: rows // 32, :cols]
        return rowwise_data, rowwise_scale, columnwise_data, columnwise_scale

    def _assert_same(self, reference_params, params):
        for reference, param in zip(reference_params, params):
            for expected, actual in zip(self._cast_outputs(reference), self._cast_outputs(param)):
                assert torch.equal(expected, actual)

    def _reference_casts(self, params, srcs):
        for param, src in zip(params, srcs):
            fp8_utils.copy_tensor_to_quantized_param(param, src)

    def test_cast_graph_matches_eager_casts(self, monkeypatch):
        """QuantizedParamCastGraph: eager first, then captured and replayed; every call bitwise
        the per-param casts, on fresh source values each time."""
        monkeypatch.setenv("MCORE_MXFP8_PARAM_CAST_GRAPH", "1")
        generator = torch.Generator(device="cuda").manual_seed(11)
        flat, srcs, make = self._bucket(self.GRAPH_CASES)
        reference, graphed = make(), make()
        casts = fp8_utils.QuantizedParamCastGraph(graphed, srcs)

        def step(rowwise_only=False):
            self._refill(flat, generator)
            self._reference_casts(reference, srcs)
            casts()
            torch.cuda.synchronize()
            if rowwise_only:
                for ref, param in zip(reference, graphed):
                    assert torch.equal(self._cast_outputs(ref)[0], self._cast_outputs(param)[0])
                    assert torch.equal(self._cast_outputs(ref)[1], self._cast_outputs(param)[1])
            else:
                self._assert_same(reference, graphed)

        for _ in range(4):
            step()
        assert (casts.eager_calls, casts.captures, casts.replays) == (1, 1, 3)

        # A storage rebound on a param: that call is eager and writes the new storage (the old
        # one, still referenced by the graph, stays untouched); the next call re-captures.
        old = graphed[2]._rowwise_scale_inv
        old_bytes = old.clone()
        graphed[2]._rowwise_scale_inv = torch.zeros_like(old)
        step()
        assert torch.equal(old, old_bytes)
        assert (casts.eager_calls, casts.captures) == (2, 1)
        step()
        step()
        assert (casts.eager_calls, casts.captures, casts.replays) == (2, 2, 5)

        # A usage switched off on a quantizer: no cast of that usage, eagerly or replayed.
        for params in (reference, graphed):
            params[3]._quantizer.set_usage(rowwise=True, columnwise=False)
        columnwise = graphed[3]._columnwise_data.clone()
        step(rowwise_only=True)  # eager: the configuration changed
        assert casts.eager_calls == 3
        step(rowwise_only=True)  # re-captured without that param's columnwise cast
        step(rowwise_only=True)
        assert torch.equal(graphed[3]._columnwise_data, columnwise)
        assert (casts.eager_calls, casts.captures, casts.replays) == (3, 3, 7)
        for params in (reference, graphed):
            params[3]._quantizer.set_usage(rowwise=True, columnwise=True)
        step()

        # Inside another capture (e.g. a full-iteration graph) the casts are captured eagerly
        # into it.
        outer = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.cuda.graph(outer):
                casts()
        torch.cuda.current_stream().wait_stream(stream)
        self._refill(flat, generator)
        self._reference_casts(reference, srcs)
        outer.replay()
        torch.cuda.synchronize()
        self._assert_same(reference, graphed)

        # Disabled: eager every call.
        monkeypatch.setenv("MCORE_MXFP8_PARAM_CAST_GRAPH", "0")
        eager_calls, replays = casts.eager_calls, casts.replays
        step()
        assert (casts.eager_calls, casts.replays) == (eager_calls + 1, replays)

    def test_cast_graph_rechecks_param_scale_layout_and_fp8_dtype(self, monkeypatch):
        """A replay skips what the eager cast checks or sets on the param besides its storage, so a
        changed scale-layout flag or FP8 dtype on a param leaves the graph: a compact cast into a
        param marked GEMM-swizzled raises TE's error, as the eager cast does, instead of replaying;
        a changed FP8 dtype runs eagerly and is captured again. Bitwise the per-param casts."""
        monkeypatch.setenv("MCORE_MXFP8_PARAM_CAST_GRAPH", "1")
        flat, srcs, make = self._bucket(self.GRAPH_CASES[:3])  # compact, compact, swizzled
        reference, params = make(), make()
        casts = fp8_utils.QuantizedParamCastGraph(params, srcs)
        generator = torch.Generator(device="cuda").manual_seed(6)

        def step():
            self._refill(flat, generator)
            self._reference_casts(reference, srcs)
            casts()
            torch.cuda.synchronize()
            self._assert_same(reference, params)

        for _ in range(3):
            step()
        assert (casts.eager_calls, casts.captures, casts.replays) == (1, 1, 2)

        params[0]._with_gemm_swizzled_scales = True  # its quantizer writes compact scales
        for _ in range(2):
            with pytest.raises(ValueError, match="GEMM-swizzled"):
                casts()
        assert casts.graph is None and casts.captures == 1
        params[0]._with_gemm_swizzled_scales = False
        step()  # the configuration captured before: captured again right away
        step()
        assert (casts.eager_calls, casts.captures, casts.replays) == (3, 2, 4)

        fp8_dtype = params[1]._fp8_dtype
        params[1]._fp8_dtype = tex.DType.kFloat8E5M2
        step()  # eager
        step()  # captured
        params[1]._fp8_dtype = fp8_dtype
        step()  # eager
        step()  # captured
        assert (casts.eager_calls, casts.captures, casts.replays) == (5, 4, 6)

    def test_cast_graph_summary_logged_once(self, monkeypatch, caplog):
        """One INFO line per process, at a bucket's 4th call, says how many buckets replay from
        graphs and why the others stay eager; quantized_param_cast_graph_stats has the totals."""
        import logging
        import weakref

        monkeypatch.setenv("MCORE_MXFP8_PARAM_CAST_GRAPH", "1")
        monkeypatch.setattr(fp8_utils, "_CAST_GRAPHS", weakref.WeakSet())
        monkeypatch.setattr(fp8_utils, "_cast_graph_summary_logged", False)
        flat, srcs, make = self._bucket(self.GRAPH_CASES[:2])
        self._refill(flat, torch.Generator(device="cuda").manual_seed(8))
        bf16 = torch.nn.Parameter(
            torch.zeros(self.GRAPH_CASES[1][0], dtype=torch.bfloat16, device="cuda"),
            requires_grad=False,
        )
        graphed = fp8_utils.QuantizedParamCastGraph(make(), srcs)
        mixed_storage = fp8_utils.QuantizedParamCastGraph([make()[0], bf16], srcs)
        before_bf16 = fp8_utils.QuantizedParamCastGraph(make()[:1], srcs[:1], mixed_bucket=True)
        empty = fp8_utils.QuantizedParamCastGraph([], [], mixed_bucket=True)
        buckets = (graphed, mixed_storage, before_bf16, empty)

        def summaries():
            return [r for r in caplog.records if "MXFP8 param cast graphs" in r.getMessage()]

        with caplog.at_level(logging.INFO, logger="megatron.core.fp8_utils"):
            for _ in range(3):
                for casts in buckets:
                    casts()
            assert not summaries()
            for _ in range(2):
                for casts in buckets:
                    casts()
        torch.cuda.synchronize()
        assert len(summaries()) == 1
        message = summaries()[0].getMessage()
        # Logged at the first 4th call: each bucket has had 3 (the one without quantized params
        # counts apart).
        for part in (
            "3 buckets with quantized params, 2 replaying CUDA graphs (3 params), 1 cast eagerly "
            "(1 mixed storage); 1 of them also hold a non-quantized param; 1 buckets without",
            "2 captures, 0 invalidations, 4 replays, 5 eager calls",
        ):
            assert part in message, message
        assert fp8_utils.quantized_param_cast_graph_stats() == dict(
            buckets=3,
            graphed=2,
            params_graphed=3,
            eager={"mixed storage": 1},
            mixed_buckets=1,
            without_quantized_params=1,
            captures=2,
            invalidations=0,
            replays=8,
            eager_calls=7,
            calls_in_capture=0,
        )

    def test_cast_graph_capture_failure_raises(self, monkeypatch):
        """A capture that fails raises (no eager fallback that could continue on a broken
        allocator), at every call that tries again; the opt-out still runs the eager casts."""
        monkeypatch.setenv("MCORE_MXFP8_PARAM_CAST_GRAPH", "1")
        flat, srcs, make = self._bucket(self.GRAPH_CASES[:3])
        reference, params = make(), make()
        self._refill(flat, torch.Generator(device="cuda").manual_seed(4))
        casts = fp8_utils.QuantizedParamCastGraph(params, srcs)
        casts()  # eager
        real_casts = fp8_utils.copy_tensors_to_quantized_params

        def failing_casts(params, srcs):
            # One cast recorded, then an error inside the capture (one that does not invalidate
            # it, so this process stays usable after the test).
            real_casts(params[:1], srcs[:1])
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("injected cast failure")
            real_casts(params[1:], srcs[1:])

        monkeypatch.setattr(fp8_utils, "copy_tensors_to_quantized_params", failing_casts)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="MCORE_MXFP8_PARAM_CAST_GRAPH=0") as info:
                casts()
            assert isinstance(info.value.__cause__, ValueError)
            assert casts.graph is None and casts.replays == 0
        monkeypatch.setattr(fp8_utils, "copy_tensors_to_quantized_params", real_casts)
        monkeypatch.setenv("MCORE_MXFP8_PARAM_CAST_GRAPH", "0")
        casts()
        self._reference_casts(reference, srcs)
        torch.cuda.synchronize()
        self._assert_same(reference, params)

    def test_cast_graph_keeps_ineligible_params_eager(self, monkeypatch):
        """A list with anything but plain MXFP8 params (here a BF16 one, which the eager path
        copies) stays on the eager path every call."""
        monkeypatch.setenv("MCORE_MXFP8_PARAM_CAST_GRAPH", "1")
        flat, srcs, make = self._bucket(self.GRAPH_CASES[:2])
        params = make()
        bf16 = torch.nn.Parameter(
            torch.zeros(self.GRAPH_CASES[1][0], dtype=torch.bfloat16, device="cuda"),
            requires_grad=False,
        )
        reference = make()[:1]
        casts = fp8_utils.QuantizedParamCastGraph([params[0], bf16], srcs)
        self._refill(flat, torch.Generator(device="cuda").manual_seed(2))
        for _ in range(3):
            casts()
        self._reference_casts(reference, srcs[:1])
        torch.cuda.synchronize()
        assert (casts.eager_calls, casts.captures) == (3, 0)
        self._assert_same(reference, params[:1])
        assert torch.equal(bf16.view(-1), srcs[1])

    def test_post_param_sync_replays_bucket_casts(self, monkeypatch):
        """``_post_param_sync`` (--reuse-grad-buf-for-mxfp8-param-ag) through the cached bucket
        casts: params bitwise the per-param casts and ``param_data`` zeroed after every call; a
        bucket that also holds a BF16 param is cast up to it and not zeroed."""
        from types import SimpleNamespace

        from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup

        monkeypatch.setenv("MCORE_MXFP8_PARAM_CAST_GRAPH", "1")
        generator = torch.Generator(device="cuda").manual_seed(5)
        flat, srcs, make = self._bucket(self.GRAPH_CASES)
        reference, params = make(), make()
        offsets = [src.data_ptr() - flat.data_ptr() for src in srcs]
        bucket = SimpleNamespace(
            param_data=flat,
            params=params,
            param_to_index={
                p: (o // 2, o // 2 + s.numel()) for p, o, s in zip(params, offsets, srcs)
            },
        )
        mixed_flat, mixed_srcs, mixed_make = self._bucket(self.GRAPH_CASES[:2])
        mixed_params = mixed_make()
        mixed_reference = mixed_make()
        bf16_param = torch.nn.Parameter(
            torch.zeros(64, dtype=torch.bfloat16, device="cuda"), requires_grad=False
        )
        mixed_offsets = [s.data_ptr() - mixed_flat.data_ptr() for s in mixed_srcs]
        mixed = SimpleNamespace(
            param_data=mixed_flat,
            params=[mixed_params[0], bf16_param, mixed_params[1]],
            param_to_index={
                mixed_params[0]: (0, mixed_srcs[0].numel()),
                bf16_param: (mixed_offsets[1] // 2 - 64, mixed_offsets[1] // 2),
                mixed_params[1]: (
                    mixed_offsets[1] // 2,
                    mixed_offsets[1] // 2 + mixed_srcs[1].numel(),
                ),
            },
        )
        group = SimpleNamespace(
            buckets=[bucket, mixed],
            ddp_config=SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=True),
        )
        for _ in range(3):
            self._refill(flat, generator)
            self._refill(mixed_flat, generator)
            self._reference_casts(reference, srcs)
            self._reference_casts(mixed_reference[:1], mixed_srcs[:1])
            mixed_bytes = mixed_flat.clone()
            _ParamAndGradBucketGroup._post_param_sync(group)
            torch.cuda.synchronize()
            self._assert_same(reference, params)
            self._assert_same(mixed_reference[:1], mixed_params[:1])
            assert not flat.any()
            assert torch.equal(mixed_flat, mixed_bytes)
        casts = bucket._quantized_param_casts[1]
        assert (casts.eager_calls, casts.captures, casts.replays) == (1, 1, 2)
        assert bucket._quantized_param_casts[2] is False
        assert mixed._quantized_param_casts[2] is True
        assert len(mixed._quantized_param_casts[1].params) == 1

    def test_cast_graph_host_time(self):
        """Host time of ~330 casts (the proxy's per-forward count on one rank) eager vs replayed
        with its per-call checks; printed, not asserted."""
        import time

        cases = [((256, 1024), False), ((128, 2048), True), ((96, 1536), True)] * 110
        flat, srcs, make = self._bucket(cases)
        params = make()
        self._refill(flat, torch.Generator(device="cuda").manual_seed(3))
        casts = fp8_utils.QuantizedParamCastGraph(params, srcs)
        casts()
        casts()
        assert casts.replays == 1

        def host_ms(fn, reps=20):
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

        eager_host, eager_gpu = host_ms(
            lambda: fp8_utils.copy_tensors_to_quantized_params(params, srcs)
        )
        graph_host, graph_gpu = host_ms(casts)
        print(
            f"\nMXFP8 param casts, {len(cases)} params: host {eager_host:.2f} -> {graph_host:.2f} ms "
            f"per call, stream span {eager_gpu:.3f} -> {graph_gpu:.3f} ms (eager -> graph replay)",
            flush=True,
        )


def test_stage_param_to_bf16_rejects_cpu_master():
    """fp8 param-gather staging must fail loudly on a CPU-bound (offloaded) fp32 master.

    Chunked optimizer-state offload rebinds selected masters to pinned CPU buffers whose
    D2H copies may still be in flight; silently staging from them gathers stale weights.
    """
    param = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16), requires_grad=False)
    param.main_param = torch.zeros(4, 4, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="CPU-resident fp32 master"):
        fp8_utils._stage_param_to_bf16(param)
    if torch.cuda.is_available():
        param.main_param = torch.ones(4, 4, dtype=torch.float32, device="cuda")
        staged = fp8_utils._stage_param_to_bf16(param)
        assert staged.dtype == torch.bfloat16 and staged.is_cuda
        assert torch.equal(staged, torch.ones_like(staged))
