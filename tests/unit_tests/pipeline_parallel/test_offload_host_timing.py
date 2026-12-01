# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU tests of the DSV4_OFFLOAD_HOST_TIMING hook timers."""

import importlib

import pytest

from megatron.core.pipeline_parallel import offload_host_timing


@pytest.fixture
def timing(monkeypatch):
    module = importlib.reload(offload_host_timing)
    yield module
    importlib.reload(offload_host_timing)


def _classes():
    class Handler:
        def tensor_push(self, x):
            return self.bulk_offload_group(x) + 1

        def bulk_offload_group(self, x):
            return x

    class Manager:
        def on_save_for_backward(self, x):
            return x * 2

    return Handler, Manager


def test_off_wraps_nothing(monkeypatch, timing):
    monkeypatch.delenv(timing.ENV, raising=False)
    handler, manager = _classes()
    original = handler.tensor_push
    timing.install(handler, manager)
    assert handler.tensor_push is original


def test_on_counts_outer_calls_and_prints_selected_steps(monkeypatch, capsys, timing):
    monkeypatch.setenv(timing.ENV, "1")
    monkeypatch.setenv(timing.ENV_STEPS, "2")
    handler_cls, manager_cls = _classes()
    timing.install(handler_cls, manager_cls)
    timing.install(handler_cls, manager_cls)  # once per process
    handler, manager = handler_cls(), manager_cls()
    assert handler.tensor_push(1) == 2  # behaviour unchanged
    assert manager.on_save_for_backward(3) == 6
    timing.on_reset(0)  # step 1: not printed
    assert capsys.readouterr().out == ""
    handler.tensor_push(1)
    timing.on_reset(5)  # step 2
    out = capsys.readouterr().out
    # Nested bulk_offload_group is inside tensor_push: one outer call.
    assert "rank 5 reset 2" in out and "in 1 outer calls" in out
    assert "tensor_push" in out and "bulk_offload_group" in out
