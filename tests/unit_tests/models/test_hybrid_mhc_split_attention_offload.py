# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""HybridModel mHC attention split with fine-grained attention offloading inside the graph.

``HyperConnectionHybridLayer._te_cuda_graph_capture`` plants the offload synchronization edges
(``backward_record`` on the graph input, ``forward_capture_begin``, ``backward_start_record`` and
``forward_record`` after the body) at the wrapper boundary before dispatching to the split body,
and split replay hands TE the offload stream and event through the inner layer's replay
arguments. Offloading ``core_attn``/``attn_proj`` (and ``qkv_linear``) inside the split graph must
therefore be numerically invisible: the same graphed model with and without offloading must
produce bitwise-equal outputs and input/parameter gradients over several training steps with
weight updates, while the offloaded run really captures D2H copies into its attention graphs.

Runs on a single GPU.
"""

import importlib

import pytest
import torch

from megatron.core.extensions.te_cuda_graphs import TECudaGraphOffloadingInterface
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.hybrid.layers.hybrid_hyper_connection import HyperConnectionHybridLayer
from megatron.core.pipeline_parallel.fine_grained_activation_offload import ChunkOffloadHandler
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.pipeline_parallel.fine_grained_activation_offload import PipelineOffloadManager
from megatron.core.transformer.enums import AttnBackend, CudaGraphModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import is_te_min_version
from tests.unit_tests.test_utilities import Utils

SEQ_LENGTH = 32
MICRO_BATCH_SIZE = 2
HIDDEN_SIZE = 64
VOCAB_SIZE = 64
PATTERN = "*-*-"
NUM_WARMUP_ITERS = 3
NUM_GRAPH_ITERS = 3
LR = 1e-2


def _enable_te_cpu_offload_v1(monkeypatch):
    """Launch-time NVTE_CPU_OFFLOAD_V1=1 that fine-grained offloading requires with TE >= 2.10.

    Mirrors test_fine_grained_activation_offloading._enable_te_cpu_offload_v1: TE caches the
    flag at import, so patch the cached module attributes too.
    """
    monkeypatch.setenv("NVTE_CPU_OFFLOAD_V1", "1")
    for module_name in (
        "transformer_engine.pytorch.cpu_offload",
        "transformer_engine.pytorch.attention.dot_product_attention.backends",
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, "NVTE_CPU_OFFLOAD_V1"):
            monkeypatch.setattr(module, "NVTE_CPU_OFFLOAD_V1", True)


def _build_model(offload_modules):
    config = TransformerConfig(
        num_layers=len(PATTERN),
        hidden_size=HIDDEN_SIZE,
        ffn_hidden_size=2 * HIDDEN_SIZE,
        num_attention_heads=4,
        use_cpu_initialization=True,
        enable_hyper_connections=True,
        num_residual_streams=2,
        mhc_sinkhorn_iterations=3,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_backend=AttnBackend.unfused,
        bias_dropout_fusion=False,
        gradient_accumulation_fusion=False,
        recompute_granularity="selective",
        recompute_modules=["mhc"],
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=[CudaGraphModule.attn],
        cuda_graph_warmup_steps=NUM_WARMUP_ITERS,
        mhc_recompute_attn_cuda_graph_split=True,
        fine_grained_activation_offloading=bool(offload_modules),
        offload_modules=list(offload_modules) or None,
        min_offloaded_tensor_size=1,
        use_te_rng_tracker=True,
    )
    model = HybridModel(
        config=config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=VOCAB_SIZE,
        max_sequence_length=SEQ_LENGTH,
        hybrid_layer_pattern=PATTERN,
        position_embedding_type="rope",
        parallel_output=False,
    ).cuda()
    model.train()
    # TECudaGraphHelper expects the DDP wrapper's method; a plain module has nothing to zero.
    model.zero_grad_buffer = lambda: None
    return model


def _attention_wrappers(model):
    wrappers = [
        layer
        for layer in model.decoder.layers
        if isinstance(layer, HyperConnectionHybridLayer)
        and layer._uses_mhc_recompute_attn_cuda_graph_split()
    ]
    assert len(wrappers) == PATTERN.count("*")
    return wrappers


def _run(model, offload, data):
    """Eager warmup, capture, then graph replay; SGD after every step. Returns per-step results."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        return _run_with_spies(model, offload, data, monkeypatch)


def _run_with_spies(model, offload, data, monkeypatch):
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
        init_num_microbatches_calculator,
    )
    from megatron.core.transformer.cuda_graphs import TECudaGraphHelper

    events = {"backward_record": 0, "forward_record": 0, "inner_capture": 0, "captured_d2h": 0}
    capturing = [False]

    original_backward_record = TECudaGraphOffloadingInterface.backward_record
    original_forward_record = TECudaGraphOffloadingInterface.forward_record
    original_inner_capture = TransformerLayer._te_cuda_graph_capture
    original_offload = ChunkOffloadHandler.offload

    def backward_record(tensor):
        events["backward_record"] += 1
        return original_backward_record(tensor)

    def forward_record(self):
        events["forward_record"] += 1
        return original_forward_record(self)

    def inner_capture(self, *args, **kwargs):
        events["inner_capture"] += 1
        return original_inner_capture(self, *args, **kwargs)

    def counting_offload(self, src_tensor, *args, **kwargs):
        if capturing[0]:
            events["captured_d2h"] += src_tensor.numel() * src_tensor.element_size()
        return original_offload(self, src_tensor, *args, **kwargs)

    monkeypatch.setattr(
        TECudaGraphOffloadingInterface, "backward_record", staticmethod(backward_record)
    )
    monkeypatch.setattr(TECudaGraphOffloadingInterface, "forward_record", forward_record)
    monkeypatch.setattr(TransformerLayer, "_te_cuda_graph_capture", inner_capture)
    monkeypatch.setattr(ChunkOffloadHandler, "offload", counting_offload)

    replay_offload_streams = []
    original_replay_args = HyperConnectionHybridLayer._get_te_cuda_graph_replay_args

    def replay_args(self, *args, **kwargs):
        result = original_replay_args(self, *args, **kwargs)
        if self._uses_mhc_recompute_attn_cuda_graph_split():
            replay_offload_streams.append("cuda_graph_stream" in result[1])
        return result

    monkeypatch.setattr(HyperConnectionHybridLayer, "_get_te_cuda_graph_replay_args", replay_args)

    # AccumulateGrad nodes created during eager warmup must not sit on the default stream, or
    # graph capture fails with cudaErrorStreamCaptureImplicit (as in the GPT offload tests).
    original_stream = torch.cuda.current_stream()
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(original_stream)
    torch.cuda.set_stream(side_stream)
    init_num_microbatches_calculator(
        rank=0,
        rampup_batch_size=None,
        global_batch_size=MICRO_BATCH_SIZE,
        micro_batch_size=MICRO_BATCH_SIZE,
        data_parallel_size=1,
        decrease_batch_size_if_needed=False,
    )
    helper = None
    results = []
    try:

        def step(index):
            decoder_input = data[index]
            if offload:
                off_interface.reset()
            for param in model.parameters():
                param.grad = None
            decoder_input = decoder_input.detach().clone().requires_grad_()
            logits = model(
                input_ids=None, position_ids=None, attention_mask=None, decoder_input=decoder_input
            )
            grad_output = torch.randn(
                logits.shape,
                dtype=logits.dtype,
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(1000 + index),
            )
            logits.backward(grad_output)
            torch.cuda.synchronize()
            results.append(
                dict(
                    logits=logits.detach().clone(),
                    input_grad=decoder_input.grad.detach().clone(),
                    param_grads={
                        name: None if param.grad is None else param.grad.detach().clone()
                        for name, param in model.named_parameters()
                    },
                )
            )
            with torch.no_grad():
                for param in model.parameters():
                    if param.grad is not None:
                        param.sub_(LR * param.grad)

        for index in range(NUM_WARMUP_ITERS):
            step(index)
        if offload:
            # Post-warmup offload decisions (offload_summary_bytes), as the training loop does.
            off_interface.reset()

        helper = TECudaGraphHelper(
            model=[model],
            config=model.config,
            seq_length=SEQ_LENGTH,
            micro_batch_size=MICRO_BATCH_SIZE,
            optimizers=[],
        )
        capturing[0] = True
        try:
            helper.create_cudagraphs()
        finally:
            capturing[0] = False
        assert helper.graphs_created()
        for wrapper in _attention_wrappers(model):
            assert wrapper.te_cuda_graphs, "the split attention wrapper was not captured"

        for index in range(NUM_WARMUP_ITERS, NUM_WARMUP_ITERS + NUM_GRAPH_ITERS):
            step(index)
    finally:
        if helper is not None and helper.graphs_created():
            helper.delete_cuda_graphs()
        destroy_num_microbatches_calculator()
        original_stream.wait_stream(side_stream)
        torch.cuda.set_stream(original_stream)
    return results, events, replay_offload_streams


@pytest.fixture
def isolated_compiler_cache():
    """Give both models the same torch.compile specializations for the mHC ops."""
    torch.compiler.reset()
    try:
        yield
    finally:
        torch.compiler.reset()


@pytest.mark.usefixtures("isolated_compiler_cache")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph offload test requires a GPU")
@pytest.mark.skipif(
    not is_te_min_version("2.14.0"), reason="Offloading inside TE CUDA graphs requires TE >= 2.14.0"
)
@pytest.mark.parametrize(
    "offload_modules",
    [
        pytest.param(["core_attn", "attn_proj"], id="core-attn-proj"),
        pytest.param(["qkv_linear", "core_attn", "attn_proj"], id="qkv-core-attn-proj"),
    ],
)
def test_hybrid_mhc_split_attention_offload_is_bitwise(monkeypatch, offload_modules):
    from megatron.core.tensor_parallel.random import (
        initialize_rng_tracker,
        model_parallel_cuda_manual_seed,
    )
    from megatron.core.transformer.mhc_recompute import uses_mhc_recompute_attn_cuda_graph_split

    for name in ("NVTE_FUSED_ATTN", "NVTE_FLASH_ATTN", "NVTE_UNFUSED_ATTN"):
        monkeypatch.delenv(name, raising=False)
    _enable_te_cpu_offload_v1(monkeypatch)
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
    model_parallel_cuda_manual_seed(123)
    off_interface.reset_instance()
    try:
        generator = torch.Generator(device="cuda").manual_seed(7)
        data = [
            torch.randn(
                SEQ_LENGTH, MICRO_BATCH_SIZE, HIDDEN_SIZE, device="cuda", generator=generator
            )
            for _ in range(NUM_WARMUP_ITERS + NUM_GRAPH_ITERS)
        ]

        base = _build_model([])
        initial_state = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in base.state_dict().items()
        }
        assert uses_mhc_recompute_attn_cuda_graph_split(base.config)
        for wrapper in _attention_wrappers(base):
            assert not wrapper.offload_module_in_cuda_graph
        base_results, base_events, base_replays = _run(base, False, data)
        del base
        torch.cuda.empty_cache()

        off_interface.reset_instance()
        offloaded = _build_model(offload_modules)
        offloaded.load_state_dict(initial_state)
        # The config validates (no config-level rejection) and every split attention wrapper
        # owns an offload boundary that its inner layer agrees with.
        for wrapper in _attention_wrappers(offloaded):
            assert wrapper.offload_module_in_cuda_graph
            assert wrapper.inner_layer.offload_module_in_cuda_graph
        off_results, off_events, off_replays = _run(offloaded, True, data)

        # Offloading really happened: groups were recorded in warmup and the captured attention
        # graphs contain D2H copies that every replay repeats.
        summary = PipelineOffloadManager.get_instance().offload_summary_bytes
        for module in offload_modules:
            assert summary.get(module, 0) > 0, summary
        assert off_events["captured_d2h"] > 0, off_events
        assert base_events["captured_d2h"] == 0, base_events

        # The wrapper planted the edges once per captured attention graph, and the inner
        # TransformerLayer never ran its own capture (no nested events).
        num_attention_graphs = len(_attention_wrappers(offloaded))
        assert off_events["backward_record"] >= num_attention_graphs, off_events
        assert off_events["forward_record"] == off_events["backward_record"], off_events
        assert off_events["inner_capture"] == 0 and base_events["inner_capture"] == 0
        assert base_events["backward_record"] == base_events["forward_record"] == 0
        # Replay hands TE the offload stream/event exactly when the capture planted the edges.
        assert off_replays and all(off_replays), off_replays
        assert base_replays and not any(base_replays), base_replays

        assert len(off_results) == len(base_results) == NUM_WARMUP_ITERS + NUM_GRAPH_ITERS
        mismatches = []
        for step, (got, want) in enumerate(zip(off_results, base_results)):
            phase = "eager" if step < NUM_WARMUP_ITERS else "graph"
            for key in ("logits", "input_grad"):
                if not torch.equal(got[key], want[key]):
                    diff = (got[key].float() - want[key].float()).abs().max().item()
                    mismatches.append(f"step {step} ({phase}) {key}: max diff {diff}")
            assert got["param_grads"].keys() == want["param_grads"].keys()
            for name, want_grad in want["param_grads"].items():
                got_grad = got["param_grads"][name]
                if (got_grad is None) != (want_grad is None):
                    mismatches.append(f"step {step} ({phase}) {name}: grad None mismatch")
                elif want_grad is not None and not torch.equal(got_grad, want_grad):
                    diff = (got_grad.float() - want_grad.float()).abs().max().item()
                    mismatches.append(f"step {step} ({phase}) {name}: max diff {diff}")
        assert not mismatches, "\n".join(mismatches)
    finally:
        off_interface.reset_instance()
        Utils.destroy_model_parallel()
