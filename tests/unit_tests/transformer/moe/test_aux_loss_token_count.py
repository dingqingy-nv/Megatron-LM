# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""get_tokens_per_expert_and_token_count keeps this rank's valid-token count.

The token-count all-reduce runs in place on a contiguous input (mappings._reduce). The
per-token-loss scaling of the seq-aux and global-aux losses all-reduces local_num_tokens over
the aux-loss group itself, so a reduced local count makes that scale group-size times too large.
"""

import pytest
import torch

import megatron.core.tensor_parallel.mappings as mappings
from megatron.core.transformer.moe.moe_utils import get_tokens_per_expert_and_token_count


class _Group:
    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("num_groups", [1, 2])
def test_local_token_count_survives_in_place_reduce(monkeypatch, device, num_groups):
    groups = tuple(_Group(2) for _ in range(num_groups))

    # Every peer rank holds the same counts as this one, so each reduction doubles them in place,
    # as the real collective writes into a contiguous input.
    def _in_place_all_reduce(tensor, group=None, **kwargs):
        assert any(group is g for g in groups)
        tensor.mul_(2)

    monkeypatch.setattr(mappings, "get_tensor_model_parallel_group_if_none", lambda g: g)
    monkeypatch.setattr(torch.distributed, "all_reduce", _in_place_all_reduce)

    topk = 2
    routing_map = torch.zeros(5, 4, dtype=torch.bool, device=device)
    routing_map[0, :2] = True
    routing_map[1, 1:3] = True
    routing_map[2, 2:] = True  # 3 valid tokens; rows 3 and 4 are padding
    factor = 2**num_groups

    tokens_per_expert, local_tokens, total_tokens = get_tokens_per_expert_and_token_count(
        routing_map, reduce_group=groups[0], reduce_groups=groups, topk=topk, with_padding_mask=True
    )
    assert torch.equal(tokens_per_expert.cpu(), routing_map.sum(dim=0).cpu() * factor)
    assert int(local_tokens) == 3
    assert int(total_tokens) == 3 * factor

    # Without a padding mask the counts come from the shape.
    tokens_per_expert, local_tokens, total_tokens = get_tokens_per_expert_and_token_count(
        routing_map, reduce_group=groups[0], reduce_groups=groups, topk=topk, with_padding_mask=False
    )
    assert torch.equal(tokens_per_expert.cpu(), routing_map.sum(dim=0).cpu() * factor)
    assert int(local_tokens) == 5
    assert int(total_tokens) == 5 * factor
