# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GTP with Transformer Engine attention-scope CUDA graphs.

Trains a small GPT with GTP weight-remat=2 (x DP-replicate 2 on 4 GPUs) through the production
schedule (``forward_backward_no_pipelining`` + ``finalize_model_grads`` + DistributedOptimizer),
with ``--overlap-grad-reduce`` and ``--overlap-param-gather``, and a varying number of
microbatches per step (as ``--sequence-packing-scheduler dp_balanced`` produces). The run that
captures attention with ``--cuda-graph-impl transformer_engine --cuda-graph-modules attn`` must
reproduce the eager run's per-step losses and global gradient norms.
"""

import pytest
import torch

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP, is_graphed_chain

if not HAVE_GTP:
    pytest.skip(
        "GTP requires TransformerEngine with the GTP hook registry", allow_module_level=True
    )

from megatron.core import parallel_state as ps
from megatron.core.distributed import finalize_model_grads
from megatron.core.enums import ModelType
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
    is_gtp_param,
    update_gtp_config,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.utils import get_model_config, is_te_min_version, unwrap_model
from megatron.training.global_vars import get_run_config
from megatron.training.training import (
    disable_forward_pre_hook,
    enable_forward_pre_hook,
    setup_model_and_optimizer,
    should_disable_forward_pre_hook,
)
from megatron.training.utils import get_device_arch_version
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401 (autouse)
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)

# Non-"Test*" alias so pytest does not re-collect the TestFP8Param suite here.
from tests.unit_tests.test_fp8_param import TestFP8Param as _FP8ParamHarness
from tests.unit_tests.test_utilities import Utils

_SEED = 1234
# Varying microbatch counts per step; step 0 is the eager warmup step before capture.
_MICROBATCHES = (2, 3, 1, 4, 2, 3)
_WARMUP_STEPS = 1


class _GTPTECudaGraphHarness(_FP8ParamHarness):
    """Production-schedule GPT training loop, eager or with TE attention graphs."""

    def run(self, *, use_cuda_graph, overlap, precision, num_microbatches=_MICROBATCHES):
        """Return per-step (losses, grad_norms) over ``len(num_microbatches)`` steps."""
        kwargs = dict(
            num_layers=2,
            hidden_size=256,
            num_attention_heads=8,
            ffn_hidden_size=512,
            padded_vocab_size=1024,
            max_position_embeddings=self.seq_length,
            tensor_parallel_num_weight_shards=2,
            untie_embeddings_and_output_weights=True,
            global_batch_size=4,
            overlap_grad_reduce=overlap,
            overlap_param_gather=overlap,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            fp8=None,
            create_attention_mask_in_dataloader=False,
            lr=1e-3,
            clip_grad=0.0,
        )
        if use_cuda_graph:
            kwargs.update(
                cuda_graph_modules=["attn"],
                cuda_graph_warmup_steps=_WARMUP_STEPS,
                cuda_graph_dynamic_microbatches=True,
            )
        mxfp8 = precision == "mxfp8"
        if mxfp8:
            # The DSV4 recipe: MXFP8 with native-FP8 GTP gathers, grad-buffer reuse for the
            # param all-gather (set by the harness) and per-token loss normalization.
            kwargs.update(fp8="e4m3", calculate_per_token_loss=True)
        args = self.create_test_args(
            1,
            "mxfp8" if mxfp8 else "delayed",
            self.seq_length,
            self.micro_batch_size,
            False,
            mxfp8,
            use_cuda_graph,
            **kwargs,
        )
        torch.manual_seed(_SEED)
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, gtp_remat_size=args.gtp_weight_remat_size
        )
        model_parallel_cuda_manual_seed(
            _SEED,
            te_rng_tracker=args.te_rng_tracker,
            use_cudagraphable_rng=args.cuda_graph_impl != "none",
            force_reset_rng=True,
        )
        cfg_container = get_run_config()
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        model, optimizer, _ = setup_model_and_optimizer(
            ModelType.encoder_or_decoder, cfg_container=cfg_container, pg_collection=pg_collection
        )
        assert len(model) == 1
        attn_gtp_params = [
            p
            for name, p in unwrap_model(model[0]).named_parameters()
            if is_gtp_param(p) and ".self_attention." in name
        ]
        assert attn_gtp_params, "attention weights must be GTP-sharded"
        # Graphed attention weights must live on the GRAPHED chain; eager runs keep everything
        # on the UNGRAPHED chain.
        assert all(is_graphed_chain(p.chain_id) == use_cuda_graph for p in attn_gtp_params)

        # Mirror training.py's schedule configuration.
        config = get_model_config(model[0])
        config.grad_scale_func = optimizer.scale_loss
        if overlap:
            config.no_sync_func = model[0].no_sync
            config.grad_sync_func = model[0].start_grad_sync
            config.param_sync_func = model[0].start_param_sync
        config.finalize_model_grads_func = finalize_model_grads
        forward_backward_func = get_forward_backward_func()

        helper = None
        if use_cuda_graph:
            from megatron.core.transformer.cuda_graphs import TECudaGraphHelper

            helper = TECudaGraphHelper(
                model=model,
                config=config,
                seq_length=self.seq_length,
                micro_batch_size=self.micro_batch_size,
                optimizers=[optimizer],
                pg_collection=pg_collection,
            )
            self.cuda_graph_helper = helper

        # Same production start: param-gather pre-hooks off for the first iteration.
        pre_hook_disabled = should_disable_forward_pre_hook(args, optimizer)
        param_sync_func = config.param_sync_func
        if pre_hook_disabled:
            disable_forward_pre_hook(model, param_sync=False)
            config.param_sync_func = None

        dp_rank = ps.get_data_parallel_rank()
        seq = self.seq_length

        def make_iterator(step, n):
            batches = []
            for mb in range(n):
                g = torch.Generator(device="cpu").manual_seed(1000 * step + 10 * mb + dp_rank)
                tokens = torch.randint(0, args.padded_vocab_size, (1, seq + 1), generator=g)
                batches.append(tokens.cuda())
            return iter(batches)

        position_ids = torch.arange(seq, device="cuda").unsqueeze(0)

        def loss_func(output_tensor):
            loss = output_tensor.float()
            if args.calculate_per_token_loss:
                num_tokens = torch.tensor(loss.numel(), dtype=torch.int, device=loss.device)
                return loss.sum(), num_tokens, {"lm loss": loss.detach().mean()}
            loss = loss.mean()
            return loss, {"lm loss": loss.detach()}

        def forward_step(data_iterator, m):
            tokens = next(data_iterator)
            output = m(
                input_ids=tokens[:, :-1],
                position_ids=position_ids,
                attention_mask=None,
                labels=tokens[:, 1:],
            )
            return output, loss_func

        losses, grad_norms = [], []
        for step, n in enumerate(num_microbatches):
            if helper is not None and step == _WARMUP_STEPS:
                # training.py: capture with the pre-hooks off, then re-enable them and
                # register the manual hooks the graphed submodules can no longer trigger.
                if pre_hook_disabled:
                    disable_forward_pre_hook(model, param_sync=False)
                helper.create_cudagraphs()
                if pre_hook_disabled:
                    enable_forward_pre_hook(model)
                    helper.cuda_graph_set_manual_hooks()
                graphed = [layer for layers in helper.callables_per_chunk for layer in layers]
                assert graphed and all(layer.te_cuda_graphs for layer in graphed)
                # Every graphed layer replays the grad-ready occurrences of its GTP weights.
                assert all(layer._te_cuda_graph_gtp_finalize_plan for layer in graphed)
            model[0].zero_grad_buffer()
            optimizer.zero_grad()
            out = forward_backward_func(
                forward_step_func=forward_step,
                data_iterator=make_iterator(step, n),
                model=model,
                num_microbatches=n,
                seq_length=seq,
                micro_batch_size=1,
                forward_only=False,
            )
            ok, grad_norm, _ = optimizer.step()
            assert ok
            if step == 0 and pre_hook_disabled:
                enable_forward_pre_hook(model)
                config.param_sync_func = param_sync_func
            step_loss = torch.stack([o["lm loss"] for o in out]).mean()
            torch.distributed.all_reduce(step_loss, group=ps.get_data_parallel_group())
            losses.append(step_loss.item() / ps.get_data_parallel_world_size())
            grad_norms.append(float(grad_norm))
        torch.cuda.synchronize()
        if helper is not None and helper.graphs_created():
            helper.delete_cuda_graphs()
        self.cuda_graph_helper = None
        return torch.tensor(losses), torch.tensor(grad_norms)


@pytest.mark.skipif(not is_te_min_version("2.10.0"), reason="TE CUDA graph reset needs TE 2.10")
class TestGTPTECudaGraph:
    @pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
    @pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "no-overlap"])
    def test_attention_graphs_match_eager(self, overlap, precision, monkeypatch):
        """TE attention graphs + GTP must reproduce eager losses and grad norms.

        ``overlap`` turns on --overlap-grad-reduce and --overlap-param-gather; the step loop
        varies the microbatch count as --cuda-graph-dynamic-microbatches allows.
        """
        if torch.distributed.get_world_size() != 4:
            pytest.skip("Requires 4 ranks (GTP2 x DP2)")
        if precision == "mxfp8" and get_device_arch_version() < 10:
            pytest.skip("MXFP8 requires Blackwell or newer")
        monkeypatch.setenv("CUDA_GRAPHS_USE_NODE_PRIORITY", "1")
        results = {}
        for use_cuda_graph in (False, True):
            harness = _GTPTECudaGraphHarness()
            harness.setup_method(None)
            harness.seq_length = 128
            harness.micro_batch_size = 1
            try:
                results[use_cuda_graph] = harness.run(
                    use_cuda_graph=use_cuda_graph, overlap=overlap, precision=precision
                )
            finally:
                harness.teardown_method(None)
                update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)
        (eager_loss, eager_norm), (graph_loss, graph_norm) = results[False], results[True]
        if torch.distributed.get_rank() == 0:
            print(f"eager loss {eager_loss.tolist()}\ngraph loss {graph_loss.tolist()}")
            print(f"eager norm {eager_norm.tolist()}\ngraph norm {graph_norm.tolist()}")
        torch.testing.assert_close(graph_norm, eager_norm, rtol=2e-3, atol=1e-5)
        torch.testing.assert_close(graph_loss, eager_loss, rtol=2e-3, atol=1e-5)
