# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""CGG's wgrad mode follows the routed main_grad dtype (no expert GTP).

The driver reduce-adds the routed dW straight into main_grad: wgrad mode 'accumulate' for an FP32
main_grad, 'accumulate_bf16' for a BF16 one (grad_reduce_in_fp32=False). The CGG driver is replaced
by a recorder, so this needs no EPCompOverlap build.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from megatron.core.transformer.moe.megakernel.cgg import backend as cgg

EXPERTS = 2


class _Recorder:
    def __init__(self):
        self.set_main_grads_calls = []
        self.backward_calls = 0

    def set_main_grads(self, index, fc1, fc2, **kwargs):
        self.set_main_grads_calls.append((index, [g.dtype for g in fc1 + fc2], kwargs))

    def backward(self, index, dy, dx_out, dweights_out, **kwargs):
        self.backward_calls += 1
        dx_out.copy_(dy)
        dweights_out.zero_()


def _backend(main_grad_dtypes, egtp=False):
    """A CGGMegakernel shell with EXPERTS fc1/fc2 routed parameters whose main_grads have ``main_grad_dtypes``
    (one dtype for all, a list per parameter, or None for no main_grad)."""
    module = cgg.CGGMegakernel.__new__(cgg.CGGMegakernel)
    nn.Module.__init__(module)
    module.egtp, module.saved_state, module.topk, module.layer_index = egtp, "layer", 2, 0
    module.wgrad_mode, module._wgrad_mode_resolved = "accumulate", False
    module._fc1_names, module._fc2_names = [], []
    if not isinstance(main_grad_dtypes, list):
        main_grad_dtypes = [main_grad_dtypes] * (2 * EXPERTS)
    dtypes = iter(main_grad_dtypes)
    for names, prefix, shape in ((module._fc1_names, "fc1", (8, 4)), (module._fc2_names, "fc2", (4, 4))):
        for expert in range(EXPERTS):
            param = nn.Parameter(torch.zeros(shape))
            dtype = next(dtypes)
            if dtype is not None:
                param.main_grad = torch.zeros(shape, dtype=dtype)
            name = f"routed_{prefix}_weight{expert}"
            module.register_parameter(name, param)
            names.append(name)
    return module


@pytest.mark.parametrize(
    "dtype, mode", [(torch.float32, "accumulate"), (torch.bfloat16, "accumulate_bf16")]
)
def test_mode_follows_main_grad_dtype(dtype, mode):
    module = _backend(dtype)
    module._resolve_direct_wgrad_mode()
    assert module.wgrad_mode == mode and module._wgrad_mode_resolved


def test_mixed_main_grad_dtypes_fail():
    module = _backend([torch.float32, torch.bfloat16, torch.float32, torch.float32])
    with pytest.raises(RuntimeError, match="main_grad dtypes"):
        module._resolve_direct_wgrad_mode()


def test_without_main_grad_waits():
    module = _backend(None)
    module._resolve_direct_wgrad_mode()
    assert module.wgrad_mode == "accumulate" and not module._wgrad_mode_resolved
    for param in module.autograd_routed_parameters:
        param.main_grad = torch.zeros(param.shape, dtype=torch.bfloat16)
    module._resolve_direct_wgrad_mode()
    assert module.wgrad_mode == "accumulate_bf16"


def test_expert_gtp_keeps_its_mode():
    # Under expert GTP the driver writes into GTP's scratch, whatever main_grad's dtype.
    module = _backend(torch.bfloat16, egtp=True)
    module.wgrad_mode = "overwrite"
    module._resolve_direct_wgrad_mode()
    assert module.wgrad_mode == "overwrite"


@pytest.mark.parametrize(
    "dtype, kwargs", [(torch.float32, {}), (torch.bfloat16, {"mode": "accumulate_bf16"})]
)
def test_backward_passes_the_mode(monkeypatch, dtype, kwargs):
    recorder = _Recorder()
    monkeypatch.setattr(cgg, "_DRIVER", recorder)
    module = _backend(dtype)
    module._resolve_direct_wgrad_mode()
    dy = torch.randn(3, 4)
    grads = cgg._CGGAutograd._backward(SimpleNamespace(saved_tensors=()), module, 0, dy)
    assert recorder.set_main_grads_calls == [(0, [dtype] * (2 * EXPERTS), kwargs)]
    assert recorder.backward_calls == 1
    assert torch.equal(grads[2], dy)
    assert all(p.grad_added_to_main_grad for p in module.autograd_routed_parameters)
