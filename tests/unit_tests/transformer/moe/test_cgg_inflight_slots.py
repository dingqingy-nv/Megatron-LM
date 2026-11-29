# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The CGG backend's routing slots under pipeline parallelism, without a CGG hook: the 'auto' slot count from
MCore's 1F1B order (most forwards of one model chunk with pending backwards, plus a spare) and the slot pool
(a differentiated forward holds a slot until its backward; a no-grad forward borrows one; exhaustion raises)."""

from types import SimpleNamespace

import pytest
from torch import nn

from megatron.core import parallel_state
from megatron.core.transformer.moe.megakernel.cgg import backend as cgg


def _module(pp, vp=None, option="auto", group=None, overlap=False):
    module = cgg.CGGMegakernel.__new__(cgg.CGGMegakernel)
    nn.Module.__init__(module)
    module.layer_index = 0
    module.pipeline = pp > 1
    module.inflight_option = option
    module._config = SimpleNamespace(
        pipeline_model_parallel_size=pp,
        microbatch_group_size_per_vp_stage=group,
        overlap_moe_expert_parallel_comm=overlap,
    )
    return module


def _patch(monkeypatch, pp, rank, vp, num_microbatches):
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_world_size", lambda: pp)
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(parallel_state, "get_virtual_pipeline_model_parallel_world_size", lambda: vp)
    import megatron.core.num_microbatches_calculator as calculator

    monkeypatch.setattr(calculator, "get_num_microbatches", lambda: num_microbatches)


@pytest.mark.parametrize(
    "pp,vp,num_microbatches,expected",
    [
        # Non-interleaved 1F1B: stage r holds pp - r forwards.
        (4, None, 64, [5, 4, 3, 2]),
        # The 256-GPU recipe (PP4 VP4, 64 microbatches): up to 8 forwards of one chunk pending on every stage.
        (4, 4, 64, [9, 9, 9, 9]),
        (2, 2, 8, [5, 4]),
        # Every microbatch in warmup: a chunk holds all of them.
        (4, 4, 4, [5, 5, 5, 5]),
    ],
)
def test_auto_inflight(monkeypatch, pp, vp, num_microbatches, expected):
    for rank in range(pp):
        _patch(monkeypatch, pp, rank, vp, num_microbatches)
        assert _module(pp, vp)._inflight() == expected[rank], (pp, vp, num_microbatches, rank)


def test_inflight_pp1_and_override(monkeypatch):
    assert _module(1)._inflight() == 1
    assert _module(4, option="3")._inflight() == 3
    assert _module(1, option="2")._inflight() == 2


def test_slot_pool(monkeypatch):
    module = _module(4)
    module._free_slots = [0, 1, 2]
    a, b = module._take_slot(hold=True), module._take_slot(hold=True)
    assert (a, b) == (0, 1)
    # A no-grad forward borrows the free slot without holding it.
    assert module._take_slot(hold=False) == 2 and module._free_slots == [2]
    c = module._take_slot(hold=True)
    with pytest.raises(RuntimeError, match="routing slots hold a forward"):
        module._take_slot(hold=False)
    module._release_slot(a)
    assert module._take_slot(hold=True) == 0
    module._release_slot(c)
    with pytest.raises(RuntimeError, match="released twice"):
        module._release_slot(c)
    module._release_slot(b)
    assert sorted(module._free_slots) == [1, 2]
