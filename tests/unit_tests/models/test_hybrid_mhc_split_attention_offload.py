# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""HybridModel mHC attention split with fine-grained attention offloading inside the graph.

``HyperConnectionHybridLayer._te_cuda_graph_capture`` plants the offload synchronization edges
(``backward_record`` on the graph input, ``forward_capture_begin``, ``backward_start_record`` and
``forward_record`` after the body) at the wrapper boundary before dispatching to the split body,
and split replay hands TE the offload stream and event through the inner layer's replay
arguments. Graphs without an offload boundary (the moe_router prefixes of ``[attn, moe_router]``)
replay on the caller stream and are ordered after the offload graphs' D2H tails
(``TECudaGraphOffloadingInterface.order_after_offload_graphs``), because all TE callables share
one memory pool. Offloading ``core_attn``/``attn_proj`` inside the split graph must therefore be
numerically invisible: the same graphed model with and without offloading must produce
bitwise-equal outputs and input/parameter gradients over several training steps with weight
updates, while the offloaded run really captures D2H copies into its attention graphs.

Offload and reload are exact copies, so results can only differ if a copy races a read or write.
To give such a race a real window the copies are slowed down (``torch.cuda._sleep`` on the D2H
and H2D streams, captured into the graphs), tensors are not tiny, and steps are not
synchronized. A negative control strips the wrapper's edges and must fail.

Scope: one GPU, PP=1, one microbatch per step. Interleaved microbatches (F, F, B, B) need a
PP>1 capture order -- with PP=1 TECudaGraphHelper captures F, B per microbatch, and replaying in
another order would itself break TE's shared-pool contract -- so PP/VPP interleaving and
DSV4HybridAttention are left to the DSV4 HybridModel run on the cluster. The multi-chunk paths
of the copy-ordering switches (deferred copies of another chunk flushed by a backward graph,
cross-chunk prefetch) are checked by ``test_toy_multi_microbatch_offload_is_bitwise``, which
captures a toy offload layer with TE ``make_graphed_callables`` and an F..F, B..B ``_order``.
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

SEQ_LENGTH = 256
MICRO_BATCH_SIZE = 2
HIDDEN_SIZE = 256
VOCAB_SIZE = 64
NUM_WARMUP_ITERS = 3
NUM_GRAPH_ITERS = 3
LR = 1e-2
# ~10 ms per copy at typical clocks: long enough that a copy racing a read shows up reliably
# (at ~1 ms the eager on-demand reload race of the last group was flaky).
COPY_SLEEP_CYCLES = 20_000_000
OFFLOAD_MODULES = ["core_attn", "attn_proj"]
DSV4_OFFLOAD_ENV = {
    "DSV4_ATTN_OFFLOAD_V2": "1",
    "DSV4_ATTN_OFFLOAD_DEFER": "1",
    "DSV4_ATTN_RELOAD_AHEAD": "1",
}
# Copy-ordering switches, each off by default (megatron fine_grained_activation_offload).
OFFLOAD_ORDERING_FLAGS = (
    "DSV4_OFFLOAD_PRECISE_RELOAD",
    "DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH",
    "DSV4_OFFLOAD_SEPARATE_STREAMS",
    "DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH",
    "DSV4_OFFLOAD_GRAPH_PINNED_RESERVE",
)


def _with_flags(*flags):
    return {**DSV4_OFFLOAD_ENV, **{flag: "1" for flag in flags}}


CASES = [
    pytest.param("*-*-", [CudaGraphModule.attn], {}, id="dense-attn"),
    # MoE layers stay eager between the split attention graphs (the DSV4 production scope).
    pytest.param("*E*E", [CudaGraphModule.attn], {}, id="moe-attn"),
    pytest.param(
        "*E*E", [CudaGraphModule.attn], DSV4_OFFLOAD_ENV, id="moe-attn-v2-defer-reload-ahead"
    ),
    # Copy-ordering switches on top of the DSV4 V2/defer/ahead case, one at a time and together.
    # With PP=1 and one microbatch the deferred copies all belong to the backward chunk and there
    # is no next backward chunk, so precise reload and cross-chunk prefetch are checked here for
    # not perturbing results; their multi-chunk paths are exercised by
    # test_toy_multi_microbatch_offload_is_bitwise below.
    pytest.param(
        "*E*E",
        [CudaGraphModule.attn],
        _with_flags("DSV4_OFFLOAD_PRECISE_RELOAD"),
        id="moe-attn-dsv4-precise-reload",
    ),
    pytest.param(
        "*E*E",
        [CudaGraphModule.attn],
        _with_flags("DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH"),
        id="moe-attn-dsv4-cross-chunk-prefetch",
    ),
    pytest.param(
        "*E*E",
        [CudaGraphModule.attn],
        _with_flags("DSV4_OFFLOAD_SEPARATE_STREAMS"),
        id="moe-attn-dsv4-separate-streams",
    ),
    pytest.param(
        "*E*E",
        [CudaGraphModule.attn],
        _with_flags(*OFFLOAD_ORDERING_FLAGS),
        id="moe-attn-dsv4-all-ordering-flags",
    ),
    # Separate streams without the DSV4 switches (plain captured offload + eager MoE offload).
    pytest.param(
        "*E*E",
        [CudaGraphModule.attn],
        {"DSV4_OFFLOAD_SEPARATE_STREAMS": "1"},
        id="moe-attn-separate-streams",
    ),
    # This tiny alltoall MoE does not get a moe_router prefix graph from TECudaGraphHelper
    # (job 186287: "the moe_router prefix was not captured"), so the boundary-less ordering
    # path needs a capturable MoE (CGG) to be exercised; kept as a marked gap.
    pytest.param(
        "*E*E",
        [CudaGraphModule.attn, CudaGraphModule.moe_router],
        {},
        id="moe-attn-router",
        marks=pytest.mark.skip(reason="test MoE is not moe_router-capturable; needs a CGG MoE"),
    ),
]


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


def _build_model(offload_modules, pattern, cuda_graph_modules):
    moe_kwargs = {}
    if "E" in pattern:
        moe_kwargs = dict(
            num_moe_experts=4,
            moe_router_topk=2,
            moe_ffn_hidden_size=HIDDEN_SIZE,
            moe_token_dispatcher_type="alltoall",
            moe_router_load_balancing_type="none",
        )
    config = TransformerConfig(
        num_layers=len(pattern),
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
        cuda_graph_modules=list(cuda_graph_modules),
        cuda_graph_warmup_steps=NUM_WARMUP_ITERS,
        mhc_recompute_attn_cuda_graph_split=True,
        fine_grained_activation_offloading=bool(offload_modules),
        offload_modules=list(offload_modules) or None,
        min_offloaded_tensor_size=1,
        use_te_rng_tracker=True,
        **moe_kwargs,
    )
    model = HybridModel(
        config=config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=VOCAB_SIZE,
        max_sequence_length=SEQ_LENGTH,
        hybrid_layer_pattern=pattern,
        position_embedding_type="rope",
        parallel_output=False,
    ).cuda()
    model.train()
    # TECudaGraphHelper expects the DDP wrapper's method; a plain module has nothing to zero.
    model.zero_grad_buffer = lambda: None
    return model


def _attention_wrappers(model, pattern):
    wrappers = [
        layer
        for layer in model.decoder.layers
        if isinstance(layer, HyperConnectionHybridLayer)
        and layer._uses_mhc_recompute_attn_cuda_graph_split()
    ]
    assert len(wrappers) == pattern.count("*")
    return wrappers


def _slow_down_copies(monkeypatch, count_d2h=None):
    """Delay every offload D2H and reload H2D copy (captured into the graphs when capturing).

    Covers the per-tensor copies (``offload``/``reload``) and the DSV4_ATTN_OFFLOAD_V2 shared
    storage spans (``_offload_storage_span``/``_reload_shared_backup``), which bypass them. The
    sleep runs on the copy's stream right before it, so a graph that reuses a source's pool
    block too early overwrites it first, and a consumer that does not wait for a reload reads
    a stale buffer. ``count_d2h(num_bytes)`` is called for every D2H copy.
    """
    original_offload = ChunkOffloadHandler.offload
    original_reload = ChunkOffloadHandler.reload
    original_span = ChunkOffloadHandler._offload_storage_span
    original_shared_reload = ChunkOffloadHandler._reload_shared_backup

    def slow_offload(self, src_tensor, *args, **kwargs):
        if count_d2h is not None:
            count_d2h(src_tensor.numel() * src_tensor.element_size())
        torch.cuda._sleep(COPY_SLEEP_CYCLES)
        return original_offload(self, src_tensor, *args, **kwargs)

    def slow_span(self, storage, start, num_bytes, *args, **kwargs):
        if count_d2h is not None:
            count_d2h(num_bytes)
        torch.cuda._sleep(COPY_SLEEP_CYCLES)
        return original_span(self, storage, start, num_bytes, *args, **kwargs)

    def slow_reload(self, *args, **kwargs):
        torch.cuda._sleep(COPY_SLEEP_CYCLES)
        return original_reload(self, *args, **kwargs)

    def slow_shared_reload(self, *args, **kwargs):
        torch.cuda._sleep(COPY_SLEEP_CYCLES)
        return original_shared_reload(self, *args, **kwargs)

    monkeypatch.setattr(ChunkOffloadHandler, "offload", slow_offload)
    monkeypatch.setattr(ChunkOffloadHandler, "_offload_storage_span", slow_span)
    monkeypatch.setattr(ChunkOffloadHandler, "reload", slow_reload)
    monkeypatch.setattr(ChunkOffloadHandler, "_reload_shared_backup", slow_shared_reload)


def _run(model, offload, data, pattern):
    """Eager warmup, capture, then graph replay; SGD after every step. Returns per-step results."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        return _run_with_spies(model, offload, data, pattern, monkeypatch)


def _run_with_spies(model, offload, data, pattern, monkeypatch):
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
        init_num_microbatches_calculator,
    )
    from megatron.core.transformer.cuda_graphs import TECudaGraphHelper

    events = {
        "backward_record": 0,
        "forward_record": 0,
        "inner_capture": 0,
        "captured_d2h": 0,
        "ordered_boundaryless_replay": 0,
        # Streams the D2H copies ran on while capturing (DSV4_OFFLOAD_SEPARATE_STREAMS).
        "captured_d2h_streams": set(),
    }
    capturing = [False]

    original_backward_record = TECudaGraphOffloadingInterface.backward_record
    original_forward_record = TECudaGraphOffloadingInterface.forward_record
    original_inner_capture = TransformerLayer._te_cuda_graph_capture
    original_order = TECudaGraphOffloadingInterface.order_after_offload_graphs

    def backward_record(tensor):
        events["backward_record"] += 1
        return original_backward_record(tensor)

    def forward_record(self):
        events["forward_record"] += 1
        return original_forward_record(self)

    def inner_capture(self, *args, **kwargs):
        events["inner_capture"] += 1
        return original_inner_capture(self, *args, **kwargs)

    def count_captured_d2h(num_bytes):
        if capturing[0]:
            events["captured_d2h"] += num_bytes
            if torch.cuda.is_current_stream_capturing():
                events["captured_d2h_streams"].add(torch.cuda.current_stream().cuda_stream)

    _slow_down_copies(monkeypatch, count_captured_d2h)

    def counting_order(self):
        if self._offload_graph_forward_recorded and not torch.cuda.is_current_stream_capturing():
            events["ordered_boundaryless_replay"] += 1
        return original_order(self)

    monkeypatch.setattr(
        TECudaGraphOffloadingInterface, "backward_record", staticmethod(backward_record)
    )
    monkeypatch.setattr(TECudaGraphOffloadingInterface, "forward_record", forward_record)
    monkeypatch.setattr(TransformerLayer, "_te_cuda_graph_capture", inner_capture)
    monkeypatch.setattr(
        TECudaGraphOffloadingInterface, "order_after_offload_graphs", counting_order
    )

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
            # No synchronize: the clones below are stream-ordered, and syncing every step would
            # drain in-flight copies and hide a race.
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
        for wrapper in _attention_wrappers(model, pattern):
            assert wrapper.te_cuda_graphs, "the split attention wrapper was not captured"

        for index in range(NUM_WARMUP_ITERS, NUM_WARMUP_ITERS + NUM_GRAPH_ITERS):
            step(index)
        torch.cuda.synchronize()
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


def _setup(monkeypatch, env):
    from megatron.core.tensor_parallel.random import (
        initialize_rng_tracker,
        model_parallel_cuda_manual_seed,
    )

    for name in ("NVTE_FUSED_ATTN", "NVTE_FLASH_ATTN", "NVTE_UNFUSED_ATTN"):
        monkeypatch.delenv(name, raising=False)
    for name in (
        *DSV4_OFFLOAD_ENV,
        *OFFLOAD_ORDERING_FLAGS,
        "DSV4_ATTN_OFFLOAD_DEFER_TO_BACKWARD",
        "DSV4_ATTN_OFFLOAD_BWD_FLUSH",
    ):
        monkeypatch.delenv(name, raising=False)
    # Class-level graph schedule info (TECudaGraphHelper sets it); restored after the test.
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_replays_capture_order", None)
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_num_microbatches", None)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    _enable_te_cpu_offload_v1(monkeypatch)
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
    model_parallel_cuda_manual_seed(123)
    # The offload manager reads the DSV4 flags when it is (re)created.
    off_interface.reset_instance()
    generator = torch.Generator(device="cuda").manual_seed(7)
    return [
        torch.randn(SEQ_LENGTH, MICRO_BATCH_SIZE, HIDDEN_SIZE, device="cuda", generator=generator)
        for _ in range(NUM_WARMUP_ITERS + NUM_GRAPH_ITERS)
    ]


def _compare(off_results, base_results):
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
    return mismatches


def _base_and_offloaded(pattern, cuda_graph_modules, data):
    base = _build_model([], pattern, cuda_graph_modules)
    initial_state = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in base.state_dict().items()
    }
    for wrapper in _attention_wrappers(base, pattern):
        assert not wrapper.offload_module_in_cuda_graph
    base_run = _run(base, False, data, pattern)
    del base
    torch.cuda.empty_cache()

    off_interface.reset_instance()
    offloaded = _build_model(OFFLOAD_MODULES, pattern, cuda_graph_modules)
    offloaded.load_state_dict(initial_state)
    return base_run, offloaded


requires_gpu_te = [
    pytest.mark.usefixtures("isolated_compiler_cache"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph offload test needs a GPU"),
    pytest.mark.skipif(
        not is_te_min_version("2.14.0"),
        reason="Offloading inside TE CUDA graphs requires TE >= 2.14.0",
    ),
]


def _apply(marks):
    def decorate(fn):
        for mark in reversed(marks):
            fn = mark(fn)
        return fn

    return decorate


@_apply(requires_gpu_te)
@pytest.mark.parametrize("pattern, cuda_graph_modules, env", CASES)
def test_hybrid_mhc_split_attention_offload_is_bitwise(
    monkeypatch, pattern, cuda_graph_modules, env
):
    from megatron.core.transformer.mhc_recompute import uses_mhc_recompute_attn_cuda_graph_split

    data = _setup(monkeypatch, env)
    try:
        (base_results, base_events, base_replays), offloaded = _base_and_offloaded(
            pattern, cuda_graph_modules, data
        )
        assert uses_mhc_recompute_attn_cuda_graph_split(offloaded.config)
        # The config validates (no config-level rejection) and every split attention wrapper
        # owns an offload boundary that its inner layer agrees with; MoE-prefix wrappers do not.
        for wrapper in _attention_wrappers(offloaded, pattern):
            assert wrapper.offload_module_in_cuda_graph
            assert wrapper.inner_layer.offload_module_in_cuda_graph
        moe_wrappers = [
            layer
            for layer in offloaded.decoder.layers
            if isinstance(layer, HyperConnectionHybridLayer)
            and layer._inner_is_partial_moe_capture()
        ]
        router_graphs = CudaGraphModule.moe_router in cuda_graph_modules
        assert len(moe_wrappers) == (pattern.count("E") if router_graphs else 0)
        for wrapper in moe_wrappers:
            assert not wrapper.offload_module_in_cuda_graph
        off_results, off_events, off_replays = _run(offloaded, True, data, pattern)
        for wrapper in moe_wrappers:
            assert wrapper.te_cuda_graphs, "the moe_router prefix was not captured"

        # Offloading really happened: groups were recorded in warmup and the captured attention
        # graphs contain D2H copies that every replay repeats.
        summary = PipelineOffloadManager.get_instance().offload_summary_bytes
        for module in OFFLOAD_MODULES:
            assert summary.get(module, 0) > 0, summary
        assert off_events["captured_d2h"] > 0, off_events
        assert base_events["captured_d2h"] == 0, base_events
        # DSV4_OFFLOAD_SEPARATE_STREAMS: captured copies ran on the captured-copy D2H stream,
        # never on the eager one; otherwise on the eager D2H stream.
        manager = PipelineOffloadManager.get_instance()
        eager_d2h = manager._d2h_stream.cuda_stream
        if env.get("DSV4_OFFLOAD_SEPARATE_STREAMS") == "1":
            assert manager._graph_d2h_stream is not None
            assert off_events["captured_d2h_streams"] == {
                manager._graph_d2h_stream.cuda_stream
            }, off_events
        else:
            assert manager._graph_d2h_stream is None
            assert off_events["captured_d2h_streams"] <= {eager_d2h}, off_events

        # The wrapper planted the edges for every captured attention graph, and the inner
        # TransformerLayer never ran its own capture (no nested events).
        num_attention_graphs = len(_attention_wrappers(offloaded, pattern))
        assert off_events["backward_record"] >= num_attention_graphs, off_events
        assert off_events["forward_record"] == off_events["backward_record"], off_events
        assert off_events["inner_capture"] == 0 and base_events["inner_capture"] == 0
        assert base_events["backward_record"] == base_events["forward_record"] == 0
        # Replay hands TE the offload stream/event exactly when the capture planted the edges.
        assert off_replays and all(off_replays), off_replays
        assert base_replays and not any(base_replays), base_replays
        # Boundary-less moe_router replays (forward and backward) were ordered after the
        # offload graphs' D2H tails; without offload graphs nothing waits.
        if moe_wrappers:
            assert off_events["ordered_boundaryless_replay"] >= 2 * len(moe_wrappers), off_events
        assert base_events["ordered_boundaryless_replay"] == 0, base_events

        mismatches = _compare(off_results, base_results)
        assert not mismatches, "\n".join(mismatches)
    finally:
        off_interface.reset_instance()
        Utils.destroy_model_parallel()


@_apply(requires_gpu_te)
def test_hybrid_mhc_split_offload_without_wrapper_edges_fails(monkeypatch):
    """Negative control: without the wrapper's offload edges the test above must fail.

    Strip backward_record/forward_capture_begin/backward_start_record/forward_record from the
    wrapper capture. The D2H stream is then never joined back into the capture, so CUDA
    rejects the capture (unjoined stream); if it ever did not, the copies would be unordered
    and the slowed-down D2H would make the bitwise comparison fail.
    """
    pattern, cuda_graph_modules = "*-*-", [CudaGraphModule.attn]
    data = _setup(monkeypatch, {})

    def capture_without_edges(self, *args, **kwargs):
        self._reconstruct_packed_seq_params_from_kwargs(kwargs)
        return self._te_cuda_graph_capture_impl(*args, **kwargs)

    try:
        (base_results, _, _), offloaded = _base_and_offloaded(pattern, cuda_graph_modules, data)
        monkeypatch.setattr(
            HyperConnectionHybridLayer, "_te_cuda_graph_capture", capture_without_edges
        )
        try:
            off_results, _, _ = _run(offloaded, True, data, pattern)
        except RuntimeError as error:
            message = str(error).lower()
            assert "captur" in message or "unjoined" in message, error
            return
        assert _compare(
            off_results, base_results
        ), "offloading without the wrapper's edges neither failed capture nor changed results"
    finally:
        off_interface.reset_instance()
        Utils.destroy_model_parallel()


class _FakeSplitWrapper:
    """Just enough of HyperConnectionHybridLayer for the capture-boundary agreement check."""

    offload_module_in_cuda_graph = True

    def __init__(self, inner_flag):
        self.inner_layer = type("Inner", (), {"offload_module_in_cuda_graph": inner_flag})()

    def _reconstruct_packed_seq_params_from_kwargs(self, kwargs):
        pass

    def get_offload_interface(self):
        return object()

    def _uses_mhc_recompute_attn_cuda_graph_split(self):
        return True


def test_hybrid_split_capture_rejects_wrapper_inner_offload_disagreement():
    """Capture edges follow the wrapper's flag, replay stream/event the inner layer's."""
    with pytest.raises(RuntimeError, match="disagree on offload_module_in_cuda_graph"):
        HyperConnectionHybridLayer._te_cuda_graph_capture(_FakeSplitWrapper(False), None)


@pytest.mark.parametrize(
    "offload_modules", [["qkv_linear"], ["qkv_linear", "core_attn", "attn_proj"]]
)
def test_mhc_split_rejects_qkv_linear_offload(offload_modules):
    """qkv_linear's input is the eager-written static graph input under the split."""
    with pytest.raises(ValueError, match="does not support offload_modules 'qkv_linear'"):
        TransformerConfig(
            num_layers=2,
            hidden_size=HIDDEN_SIZE,
            num_attention_heads=4,
            enable_hyper_connections=True,
            num_residual_streams=2,
            recompute_granularity="selective",
            recompute_modules=["mhc"],
            cuda_graph_impl="transformer_engine",
            cuda_graph_modules=[CudaGraphModule.attn],
            mhc_recompute_attn_cuda_graph_split=True,
            fine_grained_activation_offloading=True,
            offload_modules=offload_modules,
        )


# ---------------------------------------------------------------------------------------------
# Several microbatches (F..F, B..B): deferred copies of another chunk flushed by a backward
# graph, and cross-chunk prefetch.
# ---------------------------------------------------------------------------------------------

TOY_SEQ = 2048
TOY_HIDDEN = 512
TOY_EAGER_ITERS = 2
TOY_GRAPH_ITERS = 3


class _ToyOffloadLayer(torch.nn.Module):
    """One offload group between the TE graph offload edges, placed like the split wrapper's.

    The group saves activations that are freed after its forward (tanh/sigmoid outputs), so
    their pool blocks are reused by later graphs and a copy that reads them late, or a consumer
    that reads a reload early, changes the results.
    """

    def __init__(self, offload):
        super().__init__()
        generator = torch.Generator(device="cuda").manual_seed(11)
        scale = TOY_HIDDEN**-0.5
        self.w1 = torch.nn.Parameter(
            torch.randn(TOY_HIDDEN, TOY_HIDDEN, device="cuda", generator=generator) * scale
        )
        self.w2 = torch.nn.Parameter(
            torch.randn(TOY_HIDDEN, TOY_HIDDEN, device="cuda", generator=generator) * scale
        )
        self.offload = offload

    def forward(self, hidden_states):
        from megatron.core.transformer.cuda_graphs import is_graph_capturing

        # Edges in TE warmup and capture only, as HyperConnectionHybridLayer._te_cuda_graph_capture.
        edges = self.offload and is_graph_capturing()
        interface = TECudaGraphOffloadingInterface.get_instance() if edges else None
        capture_unit = None
        if edges:
            hidden_states = interface.backward_record(hidden_states)
            capture_unit = interface.forward_capture_begin()
        region = off_interface(self.offload, hidden_states, "core_attn")
        with region as region_input:
            first = torch.tanh(region_input @ self.w1)
            second = torch.sigmoid(first @ self.w2)
            output = second * first
        output = region.group_offload(output, forced_released_tensors=[])
        if edges:
            output = interface.backward_start_record(output, capture_unit)
            interface.forward_record()
        return output


class _ToyEagerOffloadLayer(torch.nn.Module):
    """An eager offload group before the graphed toy layer, like the eager cgg_moe group that
    precedes the next layer's attention graph in a DSV4 chunk (DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH
    holds its copy until that graph's replay is launched). Its saved activations are freed after
    its forward, so a copy reading them late, or a reload read early, changes the results."""

    def __init__(self, offload):
        super().__init__()
        generator = torch.Generator(device="cuda").manual_seed(13)
        self.w = torch.nn.Parameter(
            torch.randn(TOY_HIDDEN, TOY_HIDDEN, device="cuda", generator=generator)
            * TOY_HIDDEN**-0.5
        )
        self.offload = offload

    def forward(self, hidden_states):
        region = off_interface(self.offload, hidden_states, "cgg_moe")
        with region as region_input:
            first = torch.tanh(region_input @ self.w)
            output = torch.sigmoid(first) * first
        return region.group_offload(output, forced_released_tensors=[])


def _toy_data(num_microbatches):
    generator = torch.Generator(device="cuda").manual_seed(5)
    num_iters = TOY_EAGER_ITERS + TOY_GRAPH_ITERS

    def make():
        return [
            [
                torch.randn(TOY_SEQ, TOY_HIDDEN, device="cuda", generator=generator)
                for _ in range(num_microbatches)
            ]
            for _ in range(num_iters)
        ]

    return make(), make()


def _run_toy(offload, num_microbatches, inputs, grads, eager_pre=False):
    """Eager iterations (warmup + one steady), TE capture with order F..F, B..B, then replays.

    With ``eager_pre`` an eager offload group runs before the graphed layer of each microbatch.
    Returns per-iteration outputs and gradients, and capture-time counters.
    """
    # Spies are undone after each run, so a later run does not wrap (or count into) them.
    with pytest.MonkeyPatch.context() as monkeypatch:
        return _run_toy_with_spies(
            offload, num_microbatches, inputs, grads, monkeypatch, eager_pre=eager_pre
        )


def _run_toy_with_spies(offload, num_microbatches, inputs, grads, monkeypatch, eager_pre=False):
    import transformer_engine.pytorch as te

    from megatron.core.transformer.cuda_graphs import _set_capture_end, _set_capture_start

    events = {
        "captured_d2h": 0,
        "precise_tags": 0,
        "backward_d2h_joins": 0,
        "eager_holds": 0,
        "eager_flushed_after_replay": 0,
    }
    capturing = [False]

    def count_d2h(num_bytes):
        if capturing[0] and torch.cuda.is_current_stream_capturing():
            events["captured_d2h"] += num_bytes

    _slow_down_copies(monkeypatch, count_d2h)

    original_flush = PipelineOffloadManager._flush_deferred_offloads
    original_join = PipelineOffloadManager.join_backward_d2h

    def counting_flush(self, entries, *, join_h2d):
        original_flush(self, entries, join_h2d=join_h2d)
        events["precise_tags"] += sum(
            entry.group._offload_graph_task_id is not None for entry in entries
        )

    def counting_join(self, stream, event=None):
        joined = original_join(self, stream, event)
        events["backward_d2h_joins"] += int(joined)
        return joined

    monkeypatch.setattr(PipelineOffloadManager, "_flush_deferred_offloads", counting_flush)
    monkeypatch.setattr(PipelineOffloadManager, "join_backward_d2h", counting_join)

    original_hold = PipelineOffloadManager.hold_eager_offload
    original_replayed = PipelineOffloadManager.on_offload_graph_replayed

    def counting_hold(self, chunk, group, forced_released_tensors):
        events["eager_holds"] += 1
        return original_hold(self, chunk, group, forced_released_tensors)

    def counting_replayed(self):
        events["eager_flushed_after_replay"] += len(self._held_eager_offloads)
        return original_replayed(self)

    monkeypatch.setattr(PipelineOffloadManager, "hold_eager_offload", counting_hold)
    monkeypatch.setattr(PipelineOffloadManager, "on_offload_graph_replayed", counting_replayed)

    layer = _ToyOffloadLayer(offload)
    pre = _ToyEagerOffloadLayer(offload) if eager_pre else None
    original_stream = torch.cuda.current_stream()
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(original_stream)
    torch.cuda.set_stream(side_stream)
    results = []
    graphed = None

    def iteration(index):
        if offload:
            off_interface.reset()
        layer.w1.grad = layer.w2.grad = None
        if pre is not None:
            pre.w.grad = None
        args = [x.detach().clone().requires_grad_() for x in inputs[index]]
        outputs = []
        for microbatch, arg in enumerate(args):
            if graphed is None:
                if offload:
                    # Creates the chunk handler in the warmup iteration; a no-op afterwards.
                    off_interface.init_chunk_handler(
                        pp_rank=0,
                        vp_size=None,
                        vp_stage=None,
                        min_offloaded_tensor_size=1,
                        delta_offload_bytes_across_pp_ranks=0,
                        activation_offload_fraction=1.0,
                    )
                hidden = pre(arg) if pre is not None else arg
                outputs.append(layer(hidden))
            else:
                hidden = pre(arg) if pre is not None else arg
                kwargs = {}
                if offload:
                    interface = TECudaGraphOffloadingInterface.get_instance()
                    kwargs = dict(
                        cuda_graph_stream=interface.cuda_graph_stream(),
                        cuda_graph_event=interface.cuda_graph_event(),
                    )
                outputs.append(graphed[microbatch](hidden, **kwargs))
                if offload:
                    # As TECudaGraphMixin._te_cuda_graph_replay_graph after an offload-bearing
                    # replay.
                    interface.after_offload_graph_replay()
        for output, grad in zip(outputs, grads[index]):
            output.backward(grad)
        # No synchronize: the clones are stream-ordered; a sync would hide a race.
        results.append(
            dict(
                outputs=[output.detach().clone() for output in outputs],
                input_grads=[arg.grad.detach().clone() for arg in args],
                param_grads={
                    "w1": layer.w1.grad.detach().clone(),
                    "w2": layer.w2.grad.detach().clone(),
                    **({"w_pre": pre.w.grad.detach().clone()} if pre is not None else {}),
                },
            )
        )
        with torch.no_grad():
            layer.w1.sub_(LR * layer.w1.grad)
            layer.w2.sub_(LR * layer.w2.grad)
            if pre is not None:
                pre.w.sub_(LR * pre.w.grad)

    try:
        for index in range(TOY_EAGER_ITERS):
            iteration(index)
        if offload:
            off_interface.reset()
        kwargs = {}
        if offload:
            kwargs = dict(
                pre_warmup_hook=off_interface.disable_offload,
                post_warmup_hook=off_interface.enable_offload,
            )
        sample_args = tuple(
            (torch.randn(TOY_SEQ, TOY_HIDDEN, device="cuda", requires_grad=True),)
            for _ in range(num_microbatches)
        )
        order = [1] * num_microbatches + [-1] * num_microbatches
        torch.cuda.synchronize()
        _set_capture_start()
        capturing[0] = True
        try:
            graphed = te.make_graphed_callables(
                (layer,),
                sample_args,
                num_warmup_iters=1,
                allow_unused_input=True,
                _order=order,
                **kwargs,
            )
        finally:
            capturing[0] = False
            _set_capture_end()
        if offload:
            off_interface.reset()
        torch.cuda.synchronize()
        assert len(graphed) == num_microbatches
        for index in range(TOY_EAGER_ITERS, TOY_EAGER_ITERS + TOY_GRAPH_ITERS):
            iteration(index)
        torch.cuda.synchronize()
    finally:
        original_stream.wait_stream(side_stream)
        torch.cuda.set_stream(original_stream)
    return results, events


def _compare_toy(got_results, want_results):
    mismatches = []
    for step, (got, want) in enumerate(zip(got_results, want_results)):
        phase = "eager" if step < TOY_EAGER_ITERS else "graph"
        pairs = [
            (f"output[{mb}]", g, w)
            for mb, (g, w) in enumerate(zip(got["outputs"], want["outputs"]))
        ]
        pairs += [
            (f"input_grad[{mb}]", g, w)
            for mb, (g, w) in enumerate(zip(got["input_grads"], want["input_grads"]))
        ]
        pairs += [
            (name, got["param_grads"][name], want["param_grads"][name])
            for name in want["param_grads"]
        ]
        for name, g, w in pairs:
            if not torch.equal(g, w):
                diff = (g.float() - w.float()).abs().max().item()
                mismatches.append(f"step {step} ({phase}) {name}: max diff {diff}")
    return mismatches


TOY_CASES = [
    pytest.param({}, id="dsv4"),
    pytest.param({"DSV4_OFFLOAD_PRECISE_RELOAD": "1"}, id="precise-reload"),
    pytest.param({"DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH": "1"}, id="cross-chunk-prefetch"),
    pytest.param({"DSV4_OFFLOAD_SEPARATE_STREAMS": "1"}, id="separate-streams"),
    pytest.param({"DSV4_ATTN_OFFLOAD_DEFER_TO_BACKWARD": "2"}, id="defer-to-backward"),
    pytest.param(
        {
            "DSV4_ATTN_OFFLOAD_DEFER_TO_BACKWARD": "2",
            "DSV4_OFFLOAD_PRECISE_RELOAD": "1",
            "DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH": "1",
            "DSV4_OFFLOAD_GRAPH_PINNED_RESERVE": "1",
        },
        id="defer-to-backward-f12",
    ),
    pytest.param({flag: "1" for flag in OFFLOAD_ORDERING_FLAGS}, id="all-ordering-flags"),
]


@_apply(requires_gpu_te)
@pytest.mark.parametrize("num_microbatches", [2, 3])
@pytest.mark.parametrize("flags", TOY_CASES)
def test_toy_multi_microbatch_offload_is_bitwise(monkeypatch, flags, num_microbatches):
    """Offloaded TE graphs captured in F..F, B..B order match the same graphs without offload.

    With DEFER, the last forward graph's copies stay pending until the first backward graph,
    which (owning another chunk) issues them: with DSV4_OFFLOAD_PRECISE_RELOAD that is the
    tagged, H2D-unordered flush joined at the backward tail. The first backward chunk's chunk
    keeps its group on GPU (offload margin), and its graph reloads the next chunk's group:
    with DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH at its start (with two microbatches the same group it
    just copied out, a D2H-then-H2D round trip in one graph), otherwise at the end through the
    marker pre-reload. Copies are slowed down and steps unsynchronized, so a missing wait shows.
    """
    env = {**DSV4_OFFLOAD_ENV, **flags}
    _setup(monkeypatch, env)
    # The toy captures one graph slot per microbatch and replays each once per iteration in
    # capture order, which DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH requires (TECudaGraphHelper sets
    # this for real models).
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_replays_capture_order", True)
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_num_microbatches", None)
    inputs, grads = _toy_data(num_microbatches)
    try:
        base_results, base_events = _run_toy(False, num_microbatches, inputs, grads)
        torch.cuda.empty_cache()
        off_interface.reset_instance()
        off_results, off_events = _run_toy(True, num_microbatches, inputs, grads)
        manager = PipelineOffloadManager.get_instance()
        interface = TECudaGraphOffloadingInterface.get_instance()

        assert base_events["captured_d2h"] == 0, base_events
        assert off_events["captured_d2h"] > 0, off_events
        precise = flags.get("DSV4_OFFLOAD_PRECISE_RELOAD") == "1"
        cross_chunk = flags.get("DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH") == "1"
        # A backward graph issued another chunk's deferred copies (tagged only when precise).
        assert (off_events["precise_tags"] > 0) == precise, off_events
        # Its tail covered them with the backward D2H event under either switch.
        assert (off_events["backward_d2h_joins"] > 0) == (precise or cross_chunk), off_events
        assert interface._offload_graph_backward_d2h_recorded == (precise or cross_chunk)
        assert manager._cross_chunk_prefetch_baked == cross_chunk

        mismatches = _compare_toy(off_results, base_results)
        assert not mismatches, "\n".join(mismatches)
    finally:
        off_interface.reset_instance()
        Utils.destroy_model_parallel()


# The eager group's spans have the captured group's size, so without
# DSV4_OFFLOAD_GRAPH_PINNED_RESERVE the eager copies are handed pinned buffers the graphs also
# use (job 190780: wrong gradients from the first replay); every case here reserves them.
RESERVE = {"DSV4_OFFLOAD_GRAPH_PINNED_RESERVE": "1"}
EAGER_PRE_CASES = [
    pytest.param(RESERVE, id="dsv4-reserve"),
    pytest.param(
        {**RESERVE, "DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH": "1"}, id="eager-d2h-after-graph"
    ),
    pytest.param({flag: "1" for flag in OFFLOAD_ORDERING_FLAGS}, id="all-ordering-flags"),
]


@_apply(requires_gpu_te)
@pytest.mark.parametrize("num_microbatches", [2, 3])
@pytest.mark.parametrize("flags", EAGER_PRE_CASES)
def test_toy_eager_group_before_graph_offload_is_bitwise(monkeypatch, flags, num_microbatches):
    """An eager offload group before each graphed layer (cgg_moe before the next attention
    graph) matches the run without offload. With DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH the eager
    copy is held and issued only after the following offload-bearing replay is launched; copies
    are slowed down, so a late copy of a reused source, or an early reload, shows."""
    env = {**DSV4_OFFLOAD_ENV, **flags}
    _setup(monkeypatch, env)
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_replays_capture_order", True)
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_num_microbatches", None)
    inputs, grads = _toy_data(num_microbatches)
    try:
        base_results, _ = _run_toy(False, num_microbatches, inputs, grads, eager_pre=True)
        torch.cuda.empty_cache()
        off_interface.reset_instance()
        off_results, off_events = _run_toy(True, num_microbatches, inputs, grads, eager_pre=True)
        pool = PipelineOffloadManager.get_instance().cpu_tensor_pool
        # The collision this test guards against happened (and was avoided).
        assert pool._stats["graph_owned_conflicts"] > 0, pool._stats
        holding = flags.get("DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH") == "1"
        # Each replayed microbatch after the first replay holds its eager copy.
        assert (off_events["eager_holds"] > 0) == holding, off_events
        assert off_events["eager_flushed_after_replay"] == off_events["eager_holds"], off_events
        mismatches = _compare_toy(off_results, base_results)
        assert not mismatches, "\n".join(mismatches)
    finally:
        off_interface.reset_instance()
        Utils.destroy_model_parallel()
