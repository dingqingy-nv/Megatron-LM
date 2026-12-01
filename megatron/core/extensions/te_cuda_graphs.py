# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Transformer Engine CUDA graph execution attached to Megatron modules."""

from __future__ import annotations

from functools import partial
from weakref import WeakKeyDictionary, proxy

import torch

from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.utils import ensure_params_ready, get_attr_wrapped_model


class _TECudaGraphBackwardDWWrapperMixin:
    """Skip captured eager weight gradients and replay the TE backward graph."""

    def __init__(self, layer) -> None:
        if layer.config.cuda_graph_impl == "transformer_engine":
            assert isinstance(
                layer, TECudaGraphMixin
            ), "TE cuda graphed ep overlap requires TECudaGraphMixin."
        super().__init__(layer)
        self.graphed_backward_dw_callable = None
        self.cuda_graph_modules = layer.config.cuda_graph_modules

    def backward_dw(self):
        """Run eager or graphed backward wgrad callables for the wrapped layer."""
        is_replay = (
            self.layer.config.cuda_graph_impl == "transformer_engine"
            and hasattr(self.layer, 'te_cuda_graphs')
            and self.layer.te_cuda_graphs
        )
        if self.shared_expert_dw_callable is not None and (
            not is_replay or not self._graph_computes_shared_expert()
        ):
            self.shared_expert_dw_callable()
        if not is_replay or CudaGraphModule.attn not in self.cuda_graph_modules:
            self.attn_dw_callable()
        if is_replay and self.graphed_backward_dw_callable is not None:
            self.graphed_backward_dw_callable()
        self.layer = None

    def _graph_computes_shared_expert(self) -> bool:
        """Whether the replayed router graph ran the shared expert, so its wgrad is graphed.

        Asks the MoE layer (te_cuda_graph_captures_shared_expert): a shared expert that
        overlaps dispatch, or that a megakernel backend fuses or schedules, stays eager.
        """
        if CudaGraphModule.moe_router not in self.cuda_graph_modules:
            return False
        captures_shared = getattr(self.layer.mlp, "te_cuda_graph_captures_shared_expert", None)
        return captures_shared is not None and captures_shared()

    def set_graphed_backward_dw_callable(self, graphed_backward_dw_callable):
        """Plug the cuda-graph backward wgrad replay callable."""
        self.graphed_backward_dw_callable = graphed_backward_dw_callable


class TECudaGraphOffloadingInterface:
    """Coordinate TE graph execution with the current activation offload manager."""

    _instances = WeakKeyDictionary()

    @classmethod
    def get_instance(cls):
        """Share graph resources across layers for the lifetime of the offload manager."""
        from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
            PipelineOffloadManager,
        )

        manager = PipelineOffloadManager.get_instance()
        if manager not in cls._instances:
            cls._instances[manager] = cls(manager)
        return cls._instances[manager]

    def __init__(self, manager) -> None:
        # Do not keep a replaced manager (and its offloaded tensors) alive through the cache.
        self._manager = proxy(manager)
        # TE CUDA graph offload paths need a stream/event pair that lives outside
        # individual layer objects so capture, replay, and backward hooks order
        # the same D2H/H2D work with the same synchronization primitives.
        self._cuda_graph_stream = torch.cuda.Stream()
        self._cuda_graph_event = torch.cuda.Event(external=True)
        # Recorded inside every offload-bearing forward graph AFTER its D2H join (see
        # forward_record), unlike _cuda_graph_event, which precedes the join. Graph replays
        # without an offload boundary wait on it (order_after_offload_graphs).
        self._forward_d2h_join_event = torch.cuda.Event(external=True)
        self._offload_graph_forward_recorded = False
        # DSV4_OFFLOAD_PRECISE_RELOAD / DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH: recorded on the D2H
        # stream at the tail of a backward graph that issued deferred D2H copies (after
        # _cuda_graph_event, which can then precede them). Also awaited by
        # order_after_offload_graphs.
        self._backward_d2h_join_event = torch.cuda.Event(external=True)
        self._offload_graph_backward_d2h_recorded = False

    def cuda_graph_stream(self):
        """Get the CUDA graph stream."""
        return self._cuda_graph_stream

    def cuda_graph_event(self):
        """Get the CUDA graph event."""
        return self._cuda_graph_event

    def forward_capture_begin(self):
        """Open an offload-bearing forward capture before the captured forward runs.

        With DSV4_ATTN_OFFLOAD_DEFER=1 this issues the D2H copies that earlier captures
        deferred, at the start of this graph, so they overlap its compute; the closing
        ``forward_record`` joins them. Returns the capture unit used by
        ``backward_start_record``, or None when neither DSV4_ATTN_OFFLOAD_DEFER nor
        DSV4_ATTN_RELOAD_AHEAD is set (then nothing is recorded).
        """
        return self._manager.begin_graph_forward_capture()

    def forward_record(self) -> None:
        """Record the forward event for cuda graph capture.

        The event precedes the D2H join, so replay releases the caller's stream at the end of
        the graph's compute while the graph itself still ends after its D2H copies (with
        DSV4_ATTN_OFFLOAD_DEFER=1: the previous capture's copies, issued at this graph's start).
        """
        mgr = self._manager
        torch.cuda.current_stream().record_event(self._cuda_graph_event)
        torch.cuda.current_stream().wait_stream(mgr.d2h_stream)
        torch.cuda.current_stream().record_event(self._forward_d2h_join_event)
        self._offload_graph_forward_recorded = True
        mgr.end_graph_forward_capture()

    def order_after_offload_graphs(self) -> None:
        """Order the caller stream after the D2H tail of every replayed offload-bearing graph.

        All TE callables share one private memory pool. An offload-bearing graph releases its
        D2H source tensors during capture (record_stream on the D2H stream, or a forced
        ``resize_(0)``), so a graph captured later can be handed the same addresses. On replay
        the offload-bearing graph runs on ``cuda_graph_stream`` and releases the caller at
        ``cuda_graph_event``, before its D2H join, while a graph without an offload boundary
        replays on the caller stream. Without this wait such a graph (e.g. a HybridStack
        moe_router prefix after a split attention graph) could overwrite a D2H source while
        the copy is still reading it. Offload-bearing graphs replay serially on
        ``cuda_graph_stream``, so waiting on the most recent forward join covers all of them.
        Deferred D2H copies issued by a backward graph (DSV4_ATTN_OFFLOAD_DEFER) are covered by
        the backward D2H event when DSV4_OFFLOAD_PRECISE_RELOAD or
        DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH is on (``join_backward_d2h``): those switches let the
        backward graph release the caller before such copies end. Backward reload buffers are
        not covered: they stay live until consumed (the reloads a backward graph needs complete
        before its compute; reload-ahead buffers outlive it).
        No-op before any offload-bearing graph exists, and never inside a capture.
        """
        if not self._offload_graph_forward_recorded or torch.cuda.is_current_stream_capturing():
            return
        current_stream = torch.cuda.current_stream()
        if current_stream != self._cuda_graph_stream:
            current_stream.wait_event(self._forward_d2h_join_event)
            if getattr(self, "_offload_graph_backward_d2h_recorded", False):
                current_stream.wait_event(self._backward_d2h_join_event)

    def join_backward_d2h(self, stream) -> None:
        """Backward-graph tail: cover this capture's deferred D2H copies with the backward D2H
        event and join the D2H stream (no-op unless the manager has such copies pending)."""
        if self._manager.join_backward_d2h(stream, self._backward_d2h_join_event):
            self._offload_graph_backward_d2h_recorded = True

    @staticmethod
    def backward_record(tensor) -> torch.Tensor:
        """Insert TE graph synchronization with activation reloads in backward."""
        return TECudaGraphBackwardReloadSyncFunction.apply(tensor)

    def backward_start_record(self, outputs, capture_unit):
        """Route the capture outputs through the DSV4_ATTN_RELOAD_AHEAD backward-start boundary.

        Its backward is the first node of this callable's backward graph and issues the
        reloads of upcoming backward graphs there; they complete at this graph's H2D tail join
        (``backward_record``). A no-op without a capture unit or reload-ahead depth.
        """
        if (
            capture_unit is None
            or self._manager.reload_ahead_depth <= 0
            or not torch.is_grad_enabled()
        ):
            return outputs
        single = isinstance(outputs, torch.Tensor)
        flat = [outputs] if single else list(outputs)
        grad_idx = [
            i for i, out in enumerate(flat) if isinstance(out, torch.Tensor) and out.requires_grad
        ]
        if not grad_idx:
            return outputs
        bounded = TECudaGraphBackwardStartReloadFunction.apply(
            capture_unit, *(flat[i] for i in grad_idx)
        )
        if isinstance(bounded, torch.Tensor):
            bounded = (bounded,)
        for i, out in zip(grad_idx, bounded):
            flat[i] = out
        return flat[0] if single else type(outputs)(flat)

    def flush_delayed_groups(self):
        """Flush the delayed groups."""
        self._manager.flush_delayed_groups()

    def after_offload_graph_replay(self):
        """An offload-bearing graph's forward replay was launched (the caller stream now
        follows its compute): issue eager copies DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH held."""
        self._manager.on_offload_graph_replayed()

    def enter_replay(self):
        """Enter CUDA graph replay mode to enable delayed offloading."""
        self._manager.defer_group_commits = True

    def exit_replay(self):
        """Exit CUDA graph replay mode."""
        self._manager.defer_group_commits = False


class TECudaGraphBackwardReloadSyncFunction(torch.autograd.Function):
    """Synchronize TE CUDA graph backward with activation reloads.

    Forward is an identity. Backward queues a GraphTask-tail callback that records the
    graph synchronization event and waits for the offload manager's H2D stream. It marks a
    Transformer Engine per-callable capture boundary; MCore local and full-iteration CUDA
    graph runners do not use this callback-based boundary.
    """

    @staticmethod
    def forward(ctx, tensor) -> torch.Tensor:
        """Forward pass for cuda graph capture."""
        from megatron.core.pipeline_parallel.fine_grained_activation_offload import debug_rank

        debug_rank("TECudaGraphBackwardReloadSyncFunction forward")
        return tensor

    @staticmethod
    def backward(ctx, grad_output):
        """Queue the event and H2D join at the current TE callable's GraphTask tail."""
        from megatron.core.pipeline_parallel.fine_grained_activation_offload import debug_rank

        debug_rank("TECudaGraphBackwardReloadSyncFunction backward")

        def record_backward_completion():
            off_interface = TECudaGraphOffloadingInterface.get_instance()
            mgr = off_interface._manager
            current_stream = torch.cuda.current_stream()
            # TE uses this external event to synchronize the main stream after
            # replay. Record it only after the entire GraphTask, including all
            # requested parameter and input gradients, has completed. The following
            # H2D join remains after the event so next-group reload can overlap
            # main-stream work while still belonging to the captured graph.
            current_stream.record_event(off_interface.cuda_graph_event())
            current_stream.wait_stream(mgr.h2d_stream)
            # DSV4_OFFLOAD_PRECISE_RELOAD / DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH: deferred D2H
            # copies this capture issued are covered by the backward D2H event (awaited by
            # boundary-less graph replays) and joined here (a no-op otherwise).
            if getattr(mgr, "backward_d2h_join_pending", False):
                off_interface.join_backward_d2h(current_stream)

        # TE warms up and captures every callable with a separate autograd.backward(),
        # so this callback runs before that callable's backward capture context closes.
        # Its CUDA commands become the tail of that callable's backward graph; normal
        # training replay calls bwd_graph.replay() and does not run this Python callback
        # again. Keep backward_record's node on this outer per-callable boundary: moving
        # it into a reentrant checkpoint would instead target the inner GraphTask tail.
        torch.autograd.Variable._execution_engine.queue_callback(record_backward_completion)
        return (grad_output,)


class TECudaGraphBackwardStartReloadFunction(torch.autograd.Function):
    """DSV4_ATTN_RELOAD_AHEAD boundary at the start of a TE callable's backward graph.

    Forward is an identity over the callable's differentiable outputs, so its backward is the
    first node of the callable's backward capture. It asks the offload manager to settle
    deferred copies and issue the reloads of upcoming backward graphs (on the H2D stream, joined
    at this graph's tail by TECudaGraphBackwardReloadSyncFunction). Replay never runs this
    Python code; the reloads are part of the captured backward graph.
    """

    @staticmethod
    def forward(ctx, capture_unit, *tensors):
        """Identity."""
        ctx.capture_unit = capture_unit
        return tensors if len(tensors) > 1 else tensors[0]

    @staticmethod
    def backward(ctx, *grads):
        """Issue the reload-ahead copies at the start of this backward graph."""
        TECudaGraphOffloadingInterface.get_instance()._manager.on_graph_backward_start(
            ctx.capture_unit
        )
        return (None, *grads)


class TECudaGraphOrderAfterOffloadFunction(torch.autograd.Function):
    """Identity whose backward orders a boundary-less graph's backward after offload D2H tails.

    Applied to the outputs of a replayed TE graph that carries no offload boundary, so its
    backward runs before that graph's backward replay (see
    ``TECudaGraphOffloadingInterface.order_after_offload_graphs``). Runs only in eager
    autograd around replay, never inside a capture.
    """

    @staticmethod
    def forward(ctx, *tensors):
        """Identity."""
        return tensors if len(tensors) > 1 else tensors[0]

    @staticmethod
    def backward(ctx, *grads):
        """Wait for in-flight offload D2H tails before the graph's backward replays."""
        TECudaGraphOffloadingInterface.get_instance().order_after_offload_graphs()
        return grads if len(grads) > 1 else grads[0]


def _order_boundaryless_backward_after_offload(off_interface, outputs):
    """Route a boundary-less graph's outputs through the backward offload-ordering identity.

    The forward half (waiting before the replay itself) is the caller's
    ``off_interface.order_after_offload_graphs()``.
    """
    if not off_interface._offload_graph_forward_recorded or not torch.is_grad_enabled():
        return outputs
    single = isinstance(outputs, torch.Tensor)
    flat = [outputs] if single else list(outputs)
    grad_idx = [
        i for i, out in enumerate(flat) if isinstance(out, torch.Tensor) and out.requires_grad
    ]
    if not grad_idx:
        return outputs
    ordered = TECudaGraphOrderAfterOffloadFunction.apply(*(flat[i] for i in grad_idx))
    if isinstance(ordered, torch.Tensor):
        ordered = (ordered,)
    for i, out in zip(grad_idx, ordered):
        flat[i] = out
    return flat[0] if single else type(outputs)(flat)


def _te_cuda_graph_uses_gtp(config) -> bool:
    """Whether GTP weight sharding is active for any parameter this module can graph."""
    return (
        getattr(config, "gtp_weight_remat_size", 1) > 1
        or getattr(config, "expert_gtp_weight_remat_size", 1) > 1
    )


def _join_graphed_gtp_comms(state, *, finalize: bool) -> None:
    """Drain GRAPHED-chain GTP work owned by one TE capture or warmup pass.

    A TE graph replays on the caller's stream, and graph capture rejects side-stream work
    that is not joined before capture ends. Forward passes only issue AG prefetches. Backward
    passes also issue wgrad reduce-scatters; ``finalize`` accumulates their results into
    ``main_grad`` inside the same graph and records the DDP grad-ready occurrences that
    ``_fire_gtp_grad_ready_hooks`` must replay. UNGRAPHED work keeps its eager lifecycle.
    """
    from megatron.core.tensor_parallel.gtp_api import is_graphed_chain, wait_async_comms

    params, ag_streams, rs_streams = state.get_comms_for_chains(is_graphed_chain)
    current_stream = torch.cuda.current_stream()
    wait_async_comms(graphed_only=True, skip_rs=True, params=params)
    for stream in ag_streams:
        current_stream.wait_stream(stream)
    if finalize:
        wait_async_comms(graphed_only=True, finalize_after_drain=True, params=params)
        for stream in rs_streams:
            current_stream.wait_stream(stream)


def _gtp_finalize_hook_plan(finalized_params):
    """Group captured GRAPHED wgrad finalizations by the RS stream that produced them."""
    from megatron.core.tensor_parallel.gtp_api import get_rs_stream

    plan = {}
    for param in finalized_params:
        stream = get_rs_stream(param.chain_id, param.group)
        plan.setdefault(stream, (stream, []))[1].append(param)
    return tuple(plan.values())


def _fire_gtp_grad_ready_hooks(plan) -> None:
    """Replay the DDP grad-ready notifications a captured GTP backward cannot issue itself.

    GTP drives DDP grad-ready manually from ``_handle_megatron_grad_accum``. That hook is a
    no-op while graphs are captured, so after each backward replay it is fired here, once per
    captured occurrence (DDP compares the count with what eager iterations observed). The
    hooks are issued on each RS stream after it is ordered behind the replayed graph, so a
    bucket reduction they dispatch observes the graph's ``main_grad`` accumulation.
    """
    current_stream = torch.cuda.current_stream()
    for stream, params in plan:
        stream.wait_stream(current_stream)
        with torch.cuda.stream(stream):
            for param in params:
                # Autograd may still install TE's placeholder wgrad; main_grad holds the result.
                param.grad = None
                if hasattr(param, "grad_added_to_main_grad"):
                    param.grad_added_to_main_grad = True
                hook = getattr(param, "_grad_accum_hook", None)
                if hook is not None:
                    hook()


class _TECudaGraphGTPBackwardBoundary(torch.autograd.Function):
    """Own the GTP communication issued by one TE callable's backward.

    Forward is an identity over the callable's differentiable outputs, so its backward is the
    first node of that callable's backward. It starts communication tracking and queues a
    GraphTask-tail callback that drains the tracked GRAPHED work. TE warms up and captures each
    callable with a separate ``autograd.backward()``, so the drain is part of that callable's
    backward graph; replay never runs this Python code (see TECudaGraphBackwardReloadSyncFunction).
    """

    @staticmethod
    def forward(ctx, layer, *tensors):
        """Identity."""
        ctx.layer = layer
        return tensors if len(tensors) > 1 else tensors[0]

    @staticmethod
    def backward(ctx, *grads):
        """Track this callable's backward GTP work and drain it at the GraphTask tail."""
        from megatron.core.tensor_parallel.gtp_cuda_graphs import (
            begin_gtp_capture_comms,
            end_gtp_capture_comms,
        )

        layer = ctx.layer
        ctx.layer = None
        state = begin_gtp_capture_comms()

        def finish_backward_capture():
            try:
                _join_graphed_gtp_comms(state, finalize=True)
            finally:
                end_gtp_capture_comms(state)
            # Warmup passes record the same plan; the last capture defines what replay fires.
            layer._te_cuda_graph_gtp_finalize_plan = _gtp_finalize_hook_plan(state.finalized_params)

        torch.autograd.Variable._execution_engine.queue_callback(finish_backward_capture)
        return (None, *grads)


def _attach_gtp_backward_boundary(layer, outputs):
    """Route the differentiable capture outputs through the GTP backward boundary."""
    single = isinstance(outputs, torch.Tensor)
    flat = [outputs] if single else list(outputs)
    grad_idx = [
        i for i, out in enumerate(flat) if isinstance(out, torch.Tensor) and out.requires_grad
    ]
    if not grad_idx:
        return outputs
    bounded = _TECudaGraphGTPBackwardBoundary.apply(layer, *(flat[i] for i in grad_idx))
    if isinstance(bounded, torch.Tensor):
        bounded = (bounded,)
    for i, out in zip(grad_idx, bounded):
        flat[i] = out
    return flat[0] if single else type(outputs)(flat)


def _register_gtp_grad_ready_after_replay(outputs, plan) -> None:
    """Fire the captured grad-ready plan once the replayed backward graph has run."""
    flat = [outputs] if isinstance(outputs, torch.Tensor) else list(outputs)
    for out in flat:
        if isinstance(out, torch.Tensor) and out.grad_fn is not None:
            # All outputs of one TE graphed callable share its Graphed autograd node; a node
            # post-hook runs after that node's backward, i.e. after bwd_graph.replay().
            out.grad_fn.register_hook(
                lambda grad_inputs, grad_outputs: _fire_gtp_grad_ready_hooks(plan)
            )
            return
    raise RuntimeError("TE CUDA graph replay with GTP produced no differentiable output")


class TECudaGraphMixin:
    """Run a Megatron module through Transformer Engine CUDA graphs.

    When config.cuda_graph_impl == "transformer_engine", a training-mode call to the
    module is redirected: while graphs are being captured it records a graph, and once
    te_cuda_graphs is populated it replays the graph for the current microbatch.
    Eval-mode calls, and calls with any other cuda_graph_impl, run forward() normally.

    How to use:
        List this mixin before the module's base class, so its __call__ runs first:

            class MambaLayer(TECudaGraphMixin, GraphableMegatronModule, ...):

        Every __init__ in the class chain must call super().__init__(...). This
        mixin's __init__ passes its arguments through unchanged, then sets up the
        graph state after the base constructor returns.

    Default behavior:
        The whole forward() is one graph with a single tensor input, hidden_states.
        Modules can supply additional tensor inputs, such as masks or rotary embeddings,
        through their static-input and replay methods. These inputs pass through the shared
        methods as **kwargs so this mixin does not need each module's argument list.

    Graphing only part of the module:
        Subclasses override these methods (see TECudaGraphTransformerLayerMixin):

        _te_cuda_graph_capture_forward: runs the selected computation during capture.
        _te_cuda_graph_prepare_replay: runs any eager code that comes before the graph, then
            returns two callables: one that replays the graph, and one that takes
            the graph outputs and finishes the call.
        _te_cuda_graph_finish_replay: the default for that second callable. Runs any eager
            code after the graph and returns what forward() would have returned.
        is_graphable_for_scope / _get_submodules_under_cudagraphs: which
            cuda_graph_modules scopes this module covers and which submodules
            are inside the graph.

    Rules for subclasses:
        Graph inputs must be tensors or None; drop anything else (e.g.
        packed_seq_params, inference_context) before replay.
        Bind state that the after-graph code needs (masks, context, etc.) into
        the callable returned by _te_cuda_graph_prepare_replay, not onto self, so one
        call's state cannot leak into another.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.config.cuda_graph_impl == "transformer_engine":
            self.register_te_cuda_graph()

    def register_te_cuda_graph(self):
        """Initialize TE graph state without changing this module's parameters."""
        if self.config.cuda_graph_impl != "transformer_engine":
            raise ValueError("TE graph registration requires cuda_graph_impl='transformer_engine'")

        # List to store CUDA graphs. A list of `N` CUDA graphs for this layer where N is
        # the number of microbatches. Multiple CUDA graphs per layer is required to support
        # pipelining which requires running FWD graph of multiple microbatches before BWD
        # graph. To enable CUDA graph, this list should be populated in the model training
        # script with the graphs returned by make_graphed_callables API before the first
        # training step.
        self.te_cuda_graphs = []
        # Positional hidden-state inputs used as TE's fixed CUDA Graph input
        # surfaces, indexed exactly like ``te_cuda_graphs``.  Most layers do not
        # need to retain these handles.  They are exposed for eager producers
        # whose recompute must restore bytes at the address captured by a
        # downstream graph (for example, mHC aggregation feeding attention).
        self._te_cuda_graph_static_hidden_inputs = ()
        self._te_cuda_graph_static_hidden_input_ptrs = ()
        # List to store forward pre-hooks. Forward pre-hooks are not captured into CUDA
        # graphs. Those hooks and args are collected in this list and should be manually
        # triggered before CUDA Graph running. This is required to ensure the correct param
        # all-gather overlap with forward compute.
        self.te_cuda_graph_manual_hooks = []
        self.te_cuda_graph_current_microbatch = 0
        if self.config.fine_grained_activation_offloading:
            # Allocate the shared graph stream/event before capture starts.
            self.get_offload_interface()
        return self

    def __call__(self, *args, **kwargs):
        """Capture or replay the TE graph when this module owns the scope."""
        if self._should_call_te_cudagraph():
            if not self.te_cuda_graphs:
                # Do CUDA Graphs capture.
                cuda_graph_func = self._te_cuda_graph_capture
                if _te_cuda_graph_uses_gtp(self.config):
                    cuda_graph_func = self._te_cuda_graph_capture_with_gtp
            else:
                # Do CUDA Graphs replay.
                cuda_graph_func = self._te_cuda_graph_replay
            return cuda_graph_func(*args, **kwargs)
        return super().__call__(*args, **kwargs)

    def is_graphable_for_scope(self, modules):
        """Whether this module covers one of the requested graph scopes."""
        return not modules

    def _set_te_cuda_graph_route_replay_state(self, packed_seq_params):
        """Pin replay to the graph slot retained by a checkpointed packed invocation."""
        from megatron.core.transformer.module import (
            _TE_CUDA_GRAPH_ROUTE_MICROBATCH_ATTR,
            _TE_CUDA_GRAPH_ROUTE_SLOT_ATTR,
        )

        microbatch_idx = getattr(packed_seq_params, _TE_CUDA_GRAPH_ROUTE_MICROBATCH_ATTR, None)
        slot = getattr(packed_seq_params, _TE_CUDA_GRAPH_ROUTE_SLOT_ATTR, None)
        if microbatch_idx is None and slot is None:
            self._te_cuda_graph_route_replay_state = None
            return
        if (
            not getattr(self.config, "dsa_cp_balance_indexer_graph_dynamic_packs", False)
            or not isinstance(microbatch_idx, int)
            or isinstance(microbatch_idx, bool)
            or microbatch_idx < 0
            or not self.te_cuda_graphs
            or slot != microbatch_idx % len(self.te_cuda_graphs)
        ):
            raise RuntimeError(
                "TE CUDA Graph replay received malformed staged route-slot metadata: "
                f"microbatch={microbatch_idx!r}, slot={slot!r}"
            )
        self._te_cuda_graph_route_replay_state = (microbatch_idx, slot)

    def _te_cuda_graph_replay_microbatch(self):
        """Return the microbatch whose graph slot the next replay must use."""
        replay_state = getattr(self, "_te_cuda_graph_route_replay_state", None)
        if replay_state is not None:
            # Match the slot retained by a checkpointed packed invocation that is
            # revisited after the schedule's current microbatch has advanced.
            return replay_state[0]
        return getattr(self, 'te_cuda_graph_current_microbatch', 0)

    def set_te_cuda_graph_static_hidden_inputs(self, inputs):
        """Retain TE's fixed hidden-state input surface for each graph slot.

        ``TECudaGraphHelper`` calls this only after ``make_graphed_callables``
        returns because TE may rebind sample inputs while optimizing graph-buffer
        reuse.  Different slots are allowed to alias when their schedule
        lifetimes do not overlap.
        """
        inputs = tuple(inputs)
        if len(inputs) != len(self.te_cuda_graphs):
            raise ValueError(
                "TE CUDA Graph static-input count must match graph count: "
                f"got {len(inputs)} inputs and {len(self.te_cuda_graphs)} graphs"
            )
        if not all(isinstance(tensor, torch.Tensor) and tensor.is_cuda for tensor in inputs):
            raise TypeError("TE CUDA Graph static hidden inputs must be CUDA tensors")

        self._te_cuda_graph_static_hidden_inputs = inputs
        self._te_cuda_graph_static_hidden_input_ptrs = tuple(tensor.data_ptr() for tensor in inputs)

    def get_te_cuda_graph_static_hidden_input(self, microbatch_idx=None):
        """Return the fixed hidden-state input for a TE CUDA Graph slot."""
        if not self._te_cuda_graph_static_hidden_inputs:
            raise RuntimeError("TE CUDA Graph static hidden inputs have not been attached")

        if microbatch_idx is None:
            microbatch_idx = self._te_cuda_graph_replay_microbatch()
        graph_index = microbatch_idx % len(self._te_cuda_graph_static_hidden_inputs)
        tensor = self._te_cuda_graph_static_hidden_inputs[graph_index]
        expected_ptr = self._te_cuda_graph_static_hidden_input_ptrs[graph_index]
        if tensor.data_ptr() != expected_ptr:
            raise RuntimeError(
                f"TE CUDA Graph static hidden input {graph_index} changed address: "
                f"expected {expected_ptr}, got {tensor.data_ptr()}"
            )
        return tensor

    def clear_te_cuda_graph_static_hidden_inputs(self):
        """Release retained TE static-input handles when graphs are deleted."""
        self._te_cuda_graph_static_hidden_inputs = ()
        self._te_cuda_graph_static_hidden_input_ptrs = ()

    def _is_thd_cuda_graph(self):
        """Check if THD format with CUDA Graph is being used."""
        return (
            getattr(self.config, 'sequence_packing_scheduler', None) is not None
            and self.config.cuda_graph_impl != "none"
        )

    def set_te_cuda_graph_backward_dw_wrapper(self):
        """Replace the backward_dw callable with dw cuda graph."""
        assert (
            self.backward_dw_wrapper is not None
        ), "`backward_dw_wrapper` must be set when cuda graphs are enabled for ep overlap."
        self.backward_dw_wrapper.set_graphed_backward_dw_callable(
            partial(self._te_cuda_graph_backward_dw_graph, self.te_cuda_graph_current_microbatch)
        )

    def _te_cuda_graph_index(self, microbatch_idx):
        """Select the replay slot shared by forward and deferred weight gradients."""
        if (
            self.config.sequence_packing_scheduler == "dp_balanced"
            and self.config.cuda_graph_impl == "transformer_engine"
            and self.config.pipeline_model_parallel_size > 1
            and microbatch_idx >= len(self.te_cuda_graphs)
        ):
            raise RuntimeError(
                "Packed microbatch count exceeds the captured source-batch bound; "
                "recapture CUDA graphs before increasing the source batch size."
            )
        # PP1 captures one slot. Preserve modulo reuse for non-packed TE callers too;
        # only scheduler-produced packed PP batches guarantee a fixed source-batch bound.
        return microbatch_idx % len(self.te_cuda_graphs)

    def _te_cuda_graph_backward_dw_graph(self, microbatch_idx):
        """
        CUDA Graph backward weight gradient computation for current layer.
        """
        cg_index = self._te_cuda_graph_index(microbatch_idx)
        if not hasattr(self.te_cuda_graphs[cg_index], 'backward_dw'):
            return
        off_interface = self.get_offload_interface()
        if off_interface is not None and not getattr(self, 'offload_module_in_cuda_graph', False):
            # Replays on the caller stream, like a boundary-less forward/backward graph.
            off_interface.order_after_offload_graphs()
        self.te_cuda_graphs[cg_index].backward_dw()

    def get_layer_static_inputs(self, seq_length, micro_batch_size):
        """
        Get the static inputs for the layer.
        We assume that the module has one hidden_states input, whose shape is inferred
        from the seq_length, micro_batch_size, and parallel config.
        Override this method if the module has other inputs.

        For THD + CUDA Graph, hidden_states uses the padded max sequence length with
        micro_batch_size=1 (packed sequence format).

        Returns:
            Dict[str, torch.Tensor]: A dictionary containing the static inputs for the layer.
        """
        # Calculate data shape related values.
        context_parallel_size = self.config.context_parallel_size
        sequence_parallel = self.config.sequence_parallel
        tensor_model_parallel_size = self.config.tensor_model_parallel_size

        if self._is_thd_cuda_graph():
            # THD + CUDA Graph: pre-padded packed-sequence buffer, batch dim = 1.
            assert (
                self.config.max_seqlen_per_dp_cp_rank is not None
            ), "max_seqlen_per_dp_cp_rank must be set when using THD format with CUDA Graph."
            slen_full = self.config.max_seqlen_per_dp_cp_rank
            batch = 1
        else:
            # SBHD path: per-rank seq is split by CP and (optionally) by TP under SP.
            slen_full = seq_length // context_parallel_size
            batch = micro_batch_size
        slen_per_cptp = slen_full // tensor_model_parallel_size if sequence_parallel else slen_full

        # Static input dtype must match the runtime activation dtype that flows
        # through the captured graph.
        if self.config.bf16:
            dtype = torch.bfloat16
        elif self.config.fp16:
            dtype = torch.float16
        else:
            dtype = torch.float32

        return {
            "hidden_states": torch.ones(
                (slen_per_cptp, batch, self.config.hidden_size),
                dtype=dtype,
                requires_grad=True,
                device=torch.cuda.current_device(),
            )
        }

    def setup_manual_hooks(self, make_hook_func):
        """
        Set CUDA Graph manual hooks for the submodules that contain direct parameters and are
        covered by cudagraphs.
        """
        self.te_cuda_graph_manual_hooks = []

        # Select the modules who contain direct parameters and are covered by cudagraphs.
        # Add these modules to the `te_cuda_graph_manual_hooks` because their hooks will not
        # be automatically triggered when they go through the CUDA Graph path.
        param_modules = {}
        for submodule in self._get_submodules_under_cudagraphs():
            for module in submodule.modules():
                if next(module.parameters(recurse=False), None) is not None:
                    # Module contains direct parameters.
                    param_modules[id(module)] = module
        for module in param_modules.values():
            self.te_cuda_graph_manual_hooks.append((make_hook_func(), (module,)))

    def _get_submodules_under_cudagraphs(self):
        """
        Get the submodules that are covered by cudagraphs. Return a list that only contains the
        module itself if the whole layer is covered by cudagraphs.
        """
        return [self]

    def _te_cuda_graph_capture(self, hidden_states: torch.Tensor, *args, **kwargs):
        """Capture the selected computation, including its offload dependencies."""
        off_interface = self.get_offload_interface()
        record_offload = off_interface is not None and getattr(
            self, 'offload_module_in_cuda_graph', False
        )
        # Record the backward event on cuda graph stream in backward pass.
        # This is to ensure the main stream waits for computing on cuda graph stream to complete,
        # and overlaps with the H2D transfer on reload stream.
        capture_unit = None
        if record_offload:
            hidden_states = off_interface.backward_record(hidden_states)
            # DSV4_ATTN_OFFLOAD_DEFER / DSV4_ATTN_RELOAD_AHEAD (None when both are off).
            capture_unit = off_interface.forward_capture_begin()
        cuda_graph_outputs = self._te_cuda_graph_capture_forward(hidden_states, *args, **kwargs)
        # Record the forward event on cuda graph stream for cuda graph capture.
        # This is to ensure the main stream waits for computing on cuda graph stream to complete,
        # and overlaps with the D2H transfer on offloading stream.
        if record_offload:
            cuda_graph_outputs = off_interface.backward_start_record(
                cuda_graph_outputs, capture_unit
            )
            off_interface.forward_record()
        return cuda_graph_outputs

    def _te_cuda_graph_capture_forward(self, *args, **kwargs):
        """Capture the entire module by forwarding its inputs to forward()."""
        return self.forward(*args, **kwargs)

    def _te_cuda_graph_capture_with_gtp(self, *args, **kwargs):
        """Capture this callable while owning the GTP communication it issues.

        The forward drains the GRAPHED all-gather prefetches it issued (including the
        cross-graph prefetch of the next graphed layer's first weight, which the consumer graph
        waits on through the weight's external event) and records the GTP weights it read, so
        replay can publish them first under ``--overlap-param-gather``. Backward ownership is
        handed to ``_TECudaGraphGTPBackwardBoundary``.
        """
        from megatron.core.tensor_parallel.gtp_cuda_graphs import (
            is_tracking_gtp_capture_comms,
            track_gtp_capture_comms,
        )

        if is_tracking_gtp_capture_comms():
            # An outer graphed callable already owns this work (nested graphable modules).
            return self._te_cuda_graph_capture(*args, **kwargs)
        with track_gtp_capture_comms() as comms:
            outputs = self._te_cuda_graph_capture(*args, **kwargs)
            _join_graphed_gtp_comms(comms, finalize=False)
        self._te_cuda_graph_gtp_params_to_ensure_ready = tuple(comms.params_to_ensure_ready)
        if not torch.is_grad_enabled():
            return outputs
        return _attach_gtp_backward_boundary(self, outputs)

    def _te_cuda_graph_replay(self, hidden_states: torch.Tensor, *args, **kwargs):
        """Replay the graph and run its continuation with shared offload ordering."""
        try:
            replay_graph, after_replay = self._te_cuda_graph_prepare_replay(
                hidden_states, *args, **kwargs
            )
            off_interface = self.get_offload_interface()
            delay_offload_until_cuda_graph = (
                off_interface is not None and self.config.delay_offload_until_cuda_graph
            )
            if delay_offload_until_cuda_graph:
                off_interface.enter_replay()

            try:
                cuda_graph_output = replay_graph()
                # Flush delayed offload groups from previous layers after graph replay.
                # The CPU is idle during the sync between graph replay and a2a comm,
                # so we use that time to execute the delayed offload operations.
                if delay_offload_until_cuda_graph:
                    off_interface.flush_delayed_groups()
                return after_replay(cuda_graph_output)
            finally:
                if delay_offload_until_cuda_graph:
                    off_interface.exit_replay()
        finally:
            # A staged route slot pins exactly one replay.
            self._te_cuda_graph_route_replay_state = None

    def _te_cuda_graph_prepare_replay(self, hidden_states: torch.Tensor, *args, **kwargs):
        """Bind tensor inputs for graph replay and its eager continuation."""
        return (
            partial(self._te_cuda_graph_replay_graph, hidden_states, *args, **kwargs),
            self._te_cuda_graph_finish_replay,
        )

    def _te_cuda_graph_finish_replay(self, outputs):
        """Restore the public forward result; whole-module graphs need no adaptation."""
        return outputs

    def get_offload_interface(self):
        """Return the shared TE graph offload interface when activation offloading is enabled."""
        if self.config.fine_grained_activation_offloading:
            return TECudaGraphOffloadingInterface.get_instance()
        return None

    def _te_cuda_graph_replay_graph(self, hidden_states: torch.Tensor, *args, **kwargs):
        """Prepare tensor inputs and replay this microbatch's graph."""
        microbatch_idx = self._te_cuda_graph_replay_microbatch()
        cg_index = self._te_cuda_graph_index(microbatch_idx)
        cudagraph_args, cudagraph_kwargs = self._get_te_cuda_graph_replay_args(
            hidden_states, *args, **kwargs
        )
        if 'is_first_microbatch' in cudagraph_kwargs:
            cudagraph_kwargs['is_first_microbatch'] = microbatch_idx == 0

        for hook, hook_args in self.te_cuda_graph_manual_hooks:
            hook(*hook_args)
        # GTP prefetches can read weights owned by other modules (the next graphed layer's first
        # weight); the manual hooks above only publish this callable's own modules.
        gtp_params = getattr(self, "_te_cuda_graph_gtp_params_to_ensure_ready", ())
        if gtp_params:
            ensure_params_ready(gtp_params)
        # A graph without an offload boundary replays on the caller stream; order it (and its
        # backward) after the D2H tails of offload-bearing graphs that share the memory pool.
        boundaryless_off_interface = (
            self.get_offload_interface() if 'cuda_graph_stream' not in cudagraph_kwargs else None
        )
        if boundaryless_off_interface is not None:
            boundaryless_off_interface.order_after_offload_graphs()
        outputs = self.te_cuda_graphs[cg_index](*cudagraph_args, **cudagraph_kwargs)
        if boundaryless_off_interface is None and 'cuda_graph_stream' in cudagraph_kwargs:
            # DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH: eager copies held for this replay go now,
            # behind the graph's own copies (no-op without held copies).
            self.get_offload_interface().after_offload_graph_replay()
        gtp_plan = getattr(self, "_te_cuda_graph_gtp_finalize_plan", ())
        if gtp_plan and torch.is_grad_enabled():
            _register_gtp_grad_ready_after_replay(outputs, gtp_plan)
        if boundaryless_off_interface is not None:
            outputs = _order_boundaryless_backward_after_offload(
                boundaryless_off_interface, outputs
            )
        return outputs

    def _get_te_cuda_graph_replay_args(self, hidden_states: torch.Tensor, *args, **kwargs):
        """Validate the module's tensor inputs and add TE execution metadata."""
        assert isinstance(hidden_states, torch.Tensor), "CUDA graph accepts only Tensor inputs."
        for arg in args:
            assert isinstance(arg, torch.Tensor), "CUDA graph accepts only Tensor inputs."
        for value in kwargs.values():
            assert value is None or isinstance(
                value, torch.Tensor
            ), "CUDA graph accepts only Tensor inputs."
        cudagraph_args = (hidden_states, *args)
        cudagraph_kwargs = kwargs.copy()
        cudagraph_kwargs['is_first_microbatch'] = (
            getattr(self, 'te_cuda_graph_current_microbatch', 0) == 0
        )
        if self.config.fine_grained_activation_offloading and getattr(
            self, 'offload_module_in_cuda_graph', False
        ):
            off_interface = self.get_offload_interface()

            # TE captures/replays the module on its own graph stream. Passing the
            # offload stream/event in lets TE order graph compute with D2H/H2D
            # transfers managed by the fine-grained offload manager.
            cudagraph_kwargs['cuda_graph_stream'] = off_interface.cuda_graph_stream()
            cudagraph_kwargs['cuda_graph_event'] = off_interface.cuda_graph_event()
        return cudagraph_args, cudagraph_kwargs

    def _should_call_te_cudagraph(self):
        """
        Check if we should call the TE cudagraph path.
        """
        if self.config.cuda_graph_impl != "transformer_engine":
            return False
        from megatron.core.transformer.cuda_graphs import is_graph_capturing

        return self.training and (is_graph_capturing() or self.te_cuda_graphs)


# ---------------------------------------------------------------------------
# set_te_cuda_graph_current_microbatch: sets per-layer microbatch index for TE graph replay
# ---------------------------------------------------------------------------


def set_te_cuda_graph_current_microbatch(model, microbatch_id):
    """Set the current microbatch on all layers that use TE CUDA graph replay.

    current_microbatch is read by _te_cuda_graph_replay to select the
    correct graph index.  This helper is called from the pipeline-parallel
    schedule before each forward step.

    Check each layer's backend: a multimodal model can use different backends
    for its language decoder and vision encoder.
    """
    decoder_exists = True
    model_with_decoder = None
    try:
        model_with_decoder = get_attr_wrapped_model(
            model, "decoder", allow_none=False, return_model_obj=True
        )
    except RuntimeError:
        decoder_exists = False
    if decoder_exists and model_with_decoder is not None:
        for layer in model_with_decoder.decoder.layers:
            if layer.config.cuda_graph_impl == "transformer_engine":
                layer.te_cuda_graph_current_microbatch = microbatch_id
        if hasattr(model_with_decoder, 'mtp'):
            for layer in model_with_decoder.mtp.layers:
                assert hasattr(
                    layer, 'mtp_model_layer'
                ), f"MTP layer {layer} must have 'mtp_model_layer' attribute"
                mtp_model_layer = layer.mtp_model_layer
                # Hybrid MTP captures TE graphs on the stack's inner layers, and their
                # backend can differ from the stack's own.
                for graph_layer in (mtp_model_layer, *getattr(mtp_model_layer, "layers", ())):
                    if graph_layer.config.cuda_graph_impl == "transformer_engine":
                        graph_layer.te_cuda_graph_current_microbatch = microbatch_id

    # Also set current_microbatch on vision encoder layers so that
    # _te_cuda_graph_replay selects the correct graph index. Without this,
    # vision layers always use graph 0 (since current_microbatch defaults to 0),
    # causing all microbatch forwards to overwrite the same static buffers.
    # When backward runs for earlier microbatches, the buffers contain stale
    # data from later forwards, producing NaN gradients.
    try:
        model_with_vision = get_attr_wrapped_model(
            model, "vision_model", allow_none=True, return_model_obj=True
        )
    except RuntimeError:
        model_with_vision = None
    if model_with_vision is not None and hasattr(model_with_vision, 'vision_model'):
        vision_model = model_with_vision.vision_model
        if hasattr(vision_model, 'decoder') and hasattr(vision_model.decoder, 'layers'):
            for layer in vision_model.decoder.layers:
                if layer.config.cuda_graph_impl == "transformer_engine":
                    layer.te_cuda_graph_current_microbatch = microbatch_id
