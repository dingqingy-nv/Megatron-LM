# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""TE moe_router graphs for a megakernel backend that schedules the shared expert (CGG).

HybridStack mHC layers, alternating attention and MoE as in DSv4, with the attention-only mHC
split and ``cuda_graph_modules=[attn, moe_router]``: attention wrappers capture the inner
attention after eager mHC aggregation, MoE wrappers capture their prefix (mHC aggregate,
pre-MLP norm, router) and resume the backend eagerly on replay. The backend here is a
deterministic stand-in with CGG's contract (``schedules_shared_expert``: MoELayer passes the
native shared expert as ``shared_expert_fn`` and the backend runs it after the router), so the
graphed layers must reproduce eager execution bit for bit: outputs, input and parameter
gradients, routing (including the hash-routed layer and random force-load-balancing logits,
whose RNG the router graph must advance), expert-bias token counts and aux-loss metrics.
"""

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from megatron.core.models.hybrid.hybrid_block import HyperConnectionHybridLayer
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from megatron.core.transformer.transformer_layer import TransformerLayer

VOCAB = 64
NUM_EXPERTS = 4


class _SchedulingMegakernel(torch.nn.Module):
    """Routed experts outside MCore's dispatcher; runs the shared expert itself, after the
    routed compute, as CGG does. Every routed expert runs densely on every token and its output
    is weighted by the token's routing probability, so the routed path depends on the router's
    probs and routing map and on the native expert weights it reads."""

    schedules_shared_expert = True

    def __init__(self, *, routed_experts, **_):
        super().__init__()
        # Not registered: MoELayer owns the expert parameters, as it does for CGG.
        self._experts = [routed_experts]
        self.routing_maps = []

    def forward(self, hidden_states, probs, routing_map, shared_expert_fn=None):
        assert not torch.cuda.is_current_stream_capturing(), "the backend must stay eager"
        self.routing_maps.append(routing_map.detach().clone())
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        weights = (probs * routing_map).reshape(x.shape[0], -1).to(x.dtype)
        routed = torch.zeros_like(x)
        for expert, expert_mlp in enumerate(self._experts[0].local_experts):
            expert_out, _ = expert_mlp(x)
            routed = routed + weights[:, expert : expert + 1] * expert_out
        routed = routed.view(hidden_states.shape)
        if shared_expert_fn is None:
            return routed
        return routed, shared_expert_fn()


def _rng_generators():
    from transformer_engine.pytorch.distributed import get_all_rng_states

    return [torch.cuda.default_generators[torch.cuda.current_device()]] + list(
        get_all_rng_states().values()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph test requires a GPU")
@pytest.mark.parametrize("force_load_balancing", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_hybrid_megakernel_router_graph_matches_eager(monkeypatch, force_load_balancing, packed):
    te_graph = pytest.importorskip("transformer_engine.pytorch.graph")
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.tensor_parallel.random import (
        MHCCheckpointManager,
        get_cuda_rng_tracker,
        get_expert_parallel_rng_tracker_name,
        initialize_rng_tracker,
        model_parallel_cuda_manual_seed,
    )
    from megatron.core.transformer.cuda_graphs import _set_capture_end, _set_capture_start
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.mhc_recompute import uses_mhc_recompute_attn_cuda_graph_split
    from megatron.core.transformer.moe import moe_layer as moe_layer_module
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
    from megatron.core.transformer.transformer_config import MLATransformerConfig
    from megatron.core.utils import is_te_min_version
    from tests.unit_tests.test_utilities import Utils

    if not is_te_min_version("2.10.0"):
        pytest.skip("Partial CUDA graph capture requires Transformer Engine >= 2.10.0")
    monkeypatch.setattr(
        moe_layer_module,
        "build_megakernel_backend",
        lambda **kwargs: _SchedulingMegakernel(routed_experts=kwargs["routed_experts"]),
    )
    Utils.initialize_model_parallel()
    initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
    model_parallel_cuda_manual_seed(123)
    config_kwargs = dict(
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_head_dim=32,
        qk_pos_emb_head_dim=16,
        v_head_dim=32,
        multi_latent_attention=True,
        is_hybrid_model=True,
        enable_hyper_connections=True,
        num_residual_streams=2,
        recompute_granularity="selective",
        recompute_modules=["mhc"],
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=[CudaGraphModule.attn, CudaGraphModule.moe_router],
        mhc_recompute_attn_cuda_graph_split=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_backend=AttnBackend.fused if packed else AttnBackend.unfused,
        bf16=packed,
        params_dtype=torch.bfloat16 if packed else torch.float32,
        create_attention_mask_in_dataloader=False,
        gradient_accumulation_fusion=False,
        use_cpu_initialization=True,
        use_te_rng_tracker=True,
        bias_dropout_fusion=False,
        sequence_packing_scheduler="dp_balanced" if packed else None,
        max_seqlen_per_dp_cp_rank=64 if packed else None,
        thd_max_packed_sequences=2 if packed else None,
        pad_packed_seq_alignment="max" if packed else None,
        # DSv4's router: sqrt-softplus scores with expert bias, per-sequence aux loss and
        # per-token loss scaling, the first MoE layer hash-routed.
        num_moe_experts=NUM_EXPERTS,
        moe_ffn_hidden_size=32,
        moe_shared_expert_intermediate_size=32,
        moe_grouped_gemm=False,
        moe_router_topk=2,
        moe_router_score_function="sqrtsoftplus",
        moe_router_topk_scaling_factor=2.5,
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-2,
        moe_router_dtype="fp32",
        moe_router_fusion=True,
        moe_router_force_load_balancing=force_load_balancing,
        moe_num_hash_layers=1,
        hash_moe_vocab_size=VOCAB,
        calculate_per_token_loss=True,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
    )

    def make_config(**overrides):
        config = MLATransformerConfig(**dict(config_kwargs, **overrides))
        # Megakernel validation requires CGG's MXFP8 setup; the stand-in backend needs none of
        # it, so select the backend after validation. The router-graph config rules have their
        # own tests (test_mok_weights.py, test_mhc_attention_graph_split.py).
        config.moe_megakernel_backend = "cgg"
        return config

    def build_layers(layer_config):
        attention = get_gpt_layer_with_transformer_engine_submodules(multi_latent_attention=True)
        # As HybridStack's specs: attention layers have no MLP and MoE layers no attention,
        # each with the identity bias-dropout-add of the missing branch.
        attention.mlp = IdentityOp
        attention.pre_mlp_layernorm = IdentityOp
        attention.mlp_bda = IdentityFuncOp
        moe = get_gpt_layer_with_transformer_engine_submodules(
            num_experts=NUM_EXPERTS, moe_grouped_gemm=False, multi_latent_attention=True
        )
        moe.self_attention = IdentityOp
        moe.input_layernorm = IdentityOp
        moe.self_attn_bda = IdentityFuncOp
        layers = torch.nn.ModuleList()
        for layer_number, spec in enumerate((attention, moe, attention, moe), start=1):
            # Hybrid stacks count hash layers over MoE positions: layer 2 is the first.
            inner = TransformerLayer(
                layer_config, deepcopy(spec), layer_number=layer_number, hash_moe_layer_threshold=2
            )
            layers.append(HyperConnectionHybridLayer(layer_config, inner))
        return layers.cuda()

    try:
        reference = build_layers(
            make_config(
                cuda_graph_impl="none",
                cuda_graph_modules=[],
                mhc_recompute_attn_cuda_graph_split=False,
            )
        )
        graphed_config = make_config()
        assert uses_mhc_recompute_attn_cuda_graph_split(graphed_config)
        graphed = build_layers(graphed_config)
        graphed.load_state_dict(reference.state_dict())
        moe_wrappers = [graphed[1], graphed[3]]
        assert graphed[1].inner_layer.mlp.router.is_hash_layer
        assert not graphed[3].inner_layer.mlp.router.is_hash_layer
        for wrapper in moe_wrappers:
            assert wrapper._inner_is_partial_moe_capture()
            moe = wrapper.inner_layer.mlp
            # CGG's contract: the shared expert stays eager, off the graph's manual hooks.
            assert not moe.te_cuda_graph_captures_shared_expert()
            covered = wrapper._get_submodules_under_cudagraphs()
            assert any(module is moe.router for module in covered)
            assert not any(module is moe.shared_experts for module in covered)
        for wrapper in (graphed[0], graphed[2]):
            assert wrapper._uses_mhc_recompute_attn_cuda_graph_split()

        seq_length = 64 if packed else 8
        dtype = graphed_config.params_dtype
        sample_kwargs = [
            layer.get_layer_static_inputs(seq_length, 1) for _ in range(2) for layer in graphed
        ]
        assert "input_ids" in sample_kwargs[1] and "input_ids" not in sample_kwargs[3]
        sample_args = [(kwargs.pop("hidden_states"),) for kwargs in sample_kwargs]
        _set_capture_start()
        try:
            graphs = te_graph.make_graphed_callables(
                tuple(graphed),
                sample_args,
                sample_kwargs=sample_kwargs,
                num_warmup_iters=3,
                allow_unused_input=True,
                _order=[1, 1, -1, -1],
                _num_layers_per_chunk=[len(graphed)],
            )
        finally:
            _set_capture_end()
        for layer_index, layer in enumerate(graphed):
            indices = [slot * len(graphed) + layer_index for slot in range(2)]
            layer.te_cuda_graphs = [graphs[index] for index in indices]
            layer.set_te_cuda_graph_static_hidden_inputs(
                [sample_args[index][0] for index in indices]
            )
        # The router graphs must advance the force-load-balancing RNG, which TE can only do for
        # the graph-safe generators it registered.
        ep_rng = get_cuda_rng_tracker().get_states()[get_expert_parallel_rng_tracker_name()]
        assert any(gen is ep_rng for gen in _rng_generators())

        def backends(layers):
            return [
                layers[1].inner_layer.mlp.megakernel_experts,
                layers[3].inner_layer.mlp.megakernel_experts,
            ]

        def run(layers, data, grad_outputs, layer_inputs):
            layers.zero_grad(set_to_none=True)
            for backend in backends(layers):
                backend.routing_maps.clear()
            graphed[3].inner_layer.mlp.router.local_tokens_per_expert.zero_()
            reference[3].inner_layer.mlp.router.local_tokens_per_expert.zero_()
            get_moe_metrics_tracker().clear()
            inputs = [value.detach().clone().requires_grad_() for value in data]
            outputs = []
            for microbatch, hidden in enumerate(inputs):
                manager = MHCCheckpointManager()
                for layer_index, layer in enumerate(layers):
                    layer.current_microbatch = microbatch
                    layer.te_cuda_graph_current_microbatch = microbatch
                    manager.is_last_layer_in_recompute_block = layer_index == len(layers) - 1
                    hidden, _ = layer(
                        hidden,
                        mhc_recompute_manager=manager,
                        **layer_inputs[microbatch][layer_index],
                    )
                manager.discard_all_outputs_and_register_unified_recompute(hidden)
                outputs.append(hidden)
            for output, grad in zip(outputs, grad_outputs):
                output.backward(grad)
            torch.cuda.synchronize()
            return dict(
                outputs=[output.detach() for output in outputs],
                input_grads=[value.grad for value in inputs],
                param_grads={name: param.grad for name, param in layers.named_parameters()},
                routing_maps=[list(backend.routing_maps) for backend in backends(layers)],
                tokens_per_expert=layers[3].inner_layer.mlp.router.local_tokens_per_expert.clone(),
                metrics={
                    name: entry.values.clone()
                    for name, entry in get_moe_metrics_tracker().metrics.items()
                },
            )

        def assert_equal(got, want, name):
            assert torch.equal(
                got, want
            ), f"{name}: max abs diff {(got.float() - want.float()).abs().max().item()}"

        routing_by_replay = []
        for replay_index in range(3):
            data = [torch.randn(seq_length, 1, 128, device="cuda", dtype=dtype) for _ in range(2)]
            grads = [torch.randn_like(value) for value in data]
            layer_inputs = []
            for microbatch in range(2):
                common = {}
                if packed:
                    boundary = 16 * (1 + (replay_index + microbatch) % 3)
                    cu = torch.tensor([0, boundary, 64], dtype=torch.int32, device="cuda")
                    padding_mask = torch.zeros(1, 64, dtype=torch.bool, device="cuda")
                    padding_mask[0, -4:] = True
                    common = dict(
                        packed_seq_params=PackedSeqParams(
                            qkv_format="thd",
                            cu_seqlens_q=cu,
                            cu_seqlens_kv=cu.clone(),
                            cu_seqlens_q_padded=cu.clone(),
                            cu_seqlens_kv_padded=cu.clone(),
                            max_seqlen_q=max(boundary, 64 - boundary),
                            max_seqlen_kv=max(boundary, 64 - boundary),
                            pad_between_seqs=True,
                        ),
                        padding_mask=padding_mask,
                    )
                input_ids = torch.randint(0, VOCAB, (1, seq_length), device="cuda")
                # As HybridStack does, only the hash-routed layer receives the token IDs.
                layer_inputs.append([common, dict(common, input_ids=input_ids), common, common])
            # Both runs start from the same RNG states; TE restored them after capture warmup.
            rng_states = [gen.get_state() for gen in _rng_generators()]
            expected = run(reference, data, grads, layer_inputs)
            for gen, state in zip(_rng_generators(), rng_states):
                gen.set_state(state)
            actual = run(graphed, data, grads, layer_inputs)

            for kind in ("outputs", "input_grads"):
                for microbatch, (got, want) in enumerate(zip(actual[kind], expected[kind])):
                    assert_equal(got, want, f"replay {replay_index} {kind}[{microbatch}]")
            for name, want in expected["param_grads"].items():
                got = actual["param_grads"][name]
                assert (got is None) == (want is None), f"replay {replay_index} {name}"
                if want is not None:
                    assert_equal(got, want, f"replay {replay_index} grad {name}")
            for layer, (got_maps, want_maps) in enumerate(
                zip(actual["routing_maps"], expected["routing_maps"])
            ):
                assert len(got_maps) == len(want_maps) == 2
                for got, want in zip(got_maps, want_maps):
                    assert_equal(got, want, f"replay {replay_index} MoE {layer} routing map")
            assert_equal(
                actual["tokens_per_expert"], expected["tokens_per_expert"], "tokens per expert"
            )
            assert expected["tokens_per_expert"].sum() > 0
            assert expected["metrics"].keys() == actual["metrics"].keys()
            assert "seq_load_balancing_loss" in expected["metrics"]
            for name, want in expected["metrics"].items():
                assert_equal(actual["metrics"][name], want, f"replay {replay_index} metric {name}")
            routing_by_replay.append(actual["routing_maps"][1][0])
        if force_load_balancing:
            # Random logits: a replay that did not advance the RNG would route alike.
            assert not torch.equal(routing_by_replay[0], routing_by_replay[1])
    finally:
        Utils.destroy_model_parallel()
