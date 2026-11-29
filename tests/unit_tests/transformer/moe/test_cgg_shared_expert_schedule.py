# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""CGG runs MoELayer's native shared expert through ``shared_expert_fn``.

Without DSV4_SEPLACE the shared expert runs after the routed forward has joined; with it, the
routed forward returns before the combine joins, the shared expert runs, and then the combine is
joined. The CGG driver is replaced by a recorder, so this needs no EPCompOverlap build.
"""

import pytest
import torch
from torch import nn

from megatron.core.transformer.moe.megakernel import factory
from megatron.core.transformer.moe.megakernel.cgg import backend as cgg


class _Recorder:
    def __init__(self):
        self.events = []
        self.tokens = None

    def forward(self, layer_index, x, top_experts, router_weights, out, defer_join=False):
        self.events.append(("routed", defer_join))
        out.copy_(2 * x)

    def join_forward(self):
        self.events.append(("join",))


def _backend(monkeypatch, recorder, se_place):
    module = cgg.CGGMegakernel.__new__(cgg.CGGMegakernel)
    nn.Module.__init__(module)
    module.topk = 2
    module.se_place = se_place
    module._defer_join = False
    module._free_slots, module._slots_ready = [0], True
    module.egtp, module.offload_cgg, module.saved_state = False, False, "layer"
    module.layer_index = 0
    module._fc1_names, module._fc2_names = [], []
    monkeypatch.setattr(cgg, "_DRIVER", recorder)
    monkeypatch.setattr(module, "driver", lambda tokens: recorder, raising=False)
    monkeypatch.setattr(module, "refresh_weights", lambda driver: None, raising=False)
    monkeypatch.setattr(
        cgg,
        "routing_map_to_mok_inputs",
        lambda probs, routing_map, topk: (probs[:, :topk], routing_map[:, :topk].int()),
    )
    return module


@pytest.mark.parametrize("se_place", [False, True])
def test_shared_expert_fn_schedule(monkeypatch, se_place):
    recorder = _Recorder()
    module = _backend(monkeypatch, recorder, se_place)
    hidden = torch.randn(3, 1, 8)
    probs = torch.rand(3, 4)
    routing_map = torch.ones(3, 4, dtype=torch.bool)

    def shared_expert_fn():
        recorder.events.append(("shared",))
        return hidden + 1

    with torch.no_grad():
        routed, shared = module(hidden, probs, routing_map, shared_expert_fn=shared_expert_fn)
    expected = [("routed", True), ("shared",), ("join",)] if se_place else [("routed", False), ("shared",)]
    assert recorder.events == expected
    assert torch.equal(routed, 2 * hidden)
    assert torch.equal(shared, hidden + 1)


def test_without_shared_expert_returns_routed_only(monkeypatch):
    recorder = _Recorder()
    module = _backend(monkeypatch, recorder, se_place=True)
    hidden = torch.randn(3, 1, 8)
    with torch.no_grad():
        routed = module(hidden, torch.rand(3, 4), torch.ones(3, 4, dtype=torch.bool))
    # No shared expert to place in the combine window: the routed forward joins itself.
    assert recorder.events == [("routed", False)]
    assert torch.equal(routed, 2 * hidden)


def test_factory_keeps_shared_expert_in_moe_layer():
    class _Config:
        moe_megakernel_backend = "cgg"
        moe_megakernel_backend_config = None

    assert not factory.megakernel_fuses_shared_expert(_Config())
    assert cgg.CGGMegakernel.schedules_shared_expert
