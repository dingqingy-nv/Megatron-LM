# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CGG's automatic comm reserve: the SMs left free for foreign NCCL kernels resident during a CGG call."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.megakernel.cgg.backend import (
    comm_reserved_sms,
    nccl_cta_caps,
    resident_communicators,
)
from tests.unit_tests.test_utilities import Utils


class TestCommReservedSms:
    def test_sums_capped_ctas_per_resident_kernel(self):
        rows = [("pp", 4, 2, 4, 1), ("dense data-parallel", 16, 1, 4, 1)]
        assert comm_reserved_sms(rows, env={}) == (12, ["pp 2x4", "dense data-parallel 1x4"])

    def test_single_rank_and_absent_groups_count_nothing(self):
        rows = [("expert data-parallel", 1, 1, None, None), ("dense GTP", 0, 1, None, None)]
        assert comm_reserved_sms(rows, env={}) == (0, [])

    def test_lower_caps_lower_the_reserve(self):
        # e.g. symmetric-kernel collectives capped at 2 CTAs
        rows = [("pp", 4, 2, 4, 1), ("dense data-parallel", 16, 1, 2, 1)]
        assert comm_reserved_sms(rows, env={})[0] == 10

    def test_uncapped_communicator_fails(self):
        with pytest.raises(ValueError, match="expert data-parallel .* has no max_ctas"):
            comm_reserved_sms([("pp", 4, 2, 4, 1), ("expert data-parallel", 4, 1, None, 1)], env={})

    def test_cluster_launch_fails(self):
        with pytest.raises(ValueError, match="cga_cluster_size default, needs 1"):
            comm_reserved_sms([("pp", 4, 2, 4, None)], env={})
        with pytest.raises(ValueError, match="cga_cluster_size 4, needs 1"):
            comm_reserved_sms([("pp", 4, 2, 4, 4)], env={})

    def test_environment_override_fails(self):
        with pytest.raises(ValueError, match="NCCL_MIN_CTAS=8"):
            comm_reserved_sms([("pp", 4, 2, 4, 1)], env={"NCCL_MIN_CTAS": "8"})


def _config(pp, batch_p2p_comm=False, split=False, **kwargs):
    return SimpleNamespace(
        pipeline_model_parallel_size=pp,
        batch_p2p_comm=batch_p2p_comm,
        pipeline_p2p_split_direction_comm=split,
        **kwargs,
    )


class TestResidentCommunicators:
    def _pgs(self, **groups):
        return SimpleNamespace(**groups)

    def test_pipeline_one_has_none(self):
        assert resident_communicators(_config(1), self._pgs(pp=object(), dp_cp=object())) == []

    def test_pp_kernels(self):
        pp, dp = object(), object()
        rows = lambda cfg: {n: k for n, g, k in resident_communicators(cfg, self._pgs(pp=pp, dp_cp=dp))}
        assert rows(_config(4)) == {"pp": 2, "dense data-parallel": 1}
        assert rows(_config(2))["pp"] == 1  # previous and next stage are the same peer
        assert rows(_config(4, batch_p2p_comm=True))["pp"] == 1  # one coalesced group

    def test_split_direction_counts_backward_pipeline_group(self):
        """pipeline_p2p_split_direction_comm: one communicator per direction and peer."""
        pp, bwd, dp = object(), object(), object()
        pgs = self._pgs(pp=pp, pp_bwd_p2p=bwd, dp_cp=dp)
        rows = lambda cfg: [(n, g, k) for n, g, k in resident_communicators(cfg, pgs)]
        # Flag off: the backward group (if any) is not used, so it is not counted.
        assert rows(_config(4)) == [("pp", pp, 2), ("dense data-parallel", dp, 1)]
        # Flag on, more than two stages, unbatched: two pair streams on each direction's group.
        assert rows(_config(4, split=True)) == [
            ("pp", pp, 2),
            ("pp backward", bwd, 2),
            ("dense data-parallel", dp, 1),
        ]
        # Where the flag does not apply, it changes nothing.
        assert rows(_config(2, split=True)) == [("pp", pp, 1), ("dense data-parallel", dp, 1)]
        assert rows(_config(4, batch_p2p_comm=True, split=True))[:1] == [("pp", pp, 1)]
        for extra in (dict(use_ring_exchange_p2p=True), dict(pipeline_model_parallel_comm_backend="ucc")):
            assert "pp backward" not in {n for n, _, _ in rows(_config(4, split=True, **extra))}

    def test_split_direction_without_backward_group_fails(self):
        pgs = self._pgs(pp=object(), dp_cp=object())
        with pytest.raises(ValueError, match="pp_bwd_p2p, which is missing"):
            resident_communicators(_config(4, split=True), pgs)
        # Flag off or two stages: no backward group needed.
        assert resident_communicators(_config(4), pgs)
        assert resident_communicators(_config(2, split=True), pgs)

    def test_split_direction_reserve(self):
        """Reserve with the flag on and off, caps from the same 'pp' options on both groups."""
        caps = {"pp": (4, 4, 1), "pp backward": (4, 4, 1), "dense data-parallel": (16, 4, 1)}
        pgs = self._pgs(pp=object(), pp_bwd_p2p=object(), dp_cp=object())

        def reserve(cfg, caps=caps):
            rows = [(n, *caps[n], k) for n, _, k in resident_communicators(cfg, pgs)]
            return comm_reserved_sms([(n, r, k, m, c) for n, r, m, c, k in rows], env={})

        assert reserve(_config(4)) == (12, ["pp 2x4", "dense data-parallel 1x4"])
        assert reserve(_config(4, split=True)) == (
            20,
            ["pp 2x4", "pp backward 2x4", "dense data-parallel 1x4"],
        )
        # An uncapped backward group (e.g. created without the pp NCCL options) fails fast.
        uncapped = dict(caps, **{"pp backward": (4, None, None)})
        with pytest.raises(ValueError, match="pp backward .* has no max_ctas"):
            reserve(_config(4, split=True), uncapped)
        assert reserve(_config(4), uncapped)[0] == 12  # flag off: not co-resident

    def test_prefers_partial_groups_and_dedups(self):
        pp, dp = object(), object()
        pgs = self._pgs(pp=pp, dp_cp=object(), intra_dp_cp=dp, expt_dp=dp, gtp_remat=None)
        rows = resident_communicators(_config(4), pgs)
        assert [(n, g) for n, g, _ in rows] == [("pp", pp), ("dense data-parallel", dp)]


class TestNcclCaps:
    """Reads the caps from real groups (4 GPUs): PP2 x DP2, a caps file for pp and dp_cp only."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_caps_from_config_file(self, tmp_path):
        if Utils.world_size != 4:
            pytest.skip("needs 4 ranks")
        path = tmp_path / "caps.yaml"  # per-rank tmp_path: every rank writes its own copy
        path.write_text(
            "pp: {max_ctas: 4, min_ctas: 1, cga_cluster_size: 1}\n"
            "dp_cp: {max_ctas: 2, min_ctas: 1, cga_cluster_size: 1}\n"
        )
        Utils.initialize_model_parallel(1, 2, nccl_communicator_config_path=str(path))
        pgs = ProcessGroupCollection.use_mpu_process_groups()
        assert nccl_cta_caps(pgs.pp) == (2, 4, 1)
        assert nccl_cta_caps(pgs.dp_cp) == (2, 2, 1)
        assert nccl_cta_caps(pgs.expt_dp) == (2, None, None)  # 'ep_dp' not in the file
        assert nccl_cta_caps(None) == (0, None, None)

        rows = [
            (name, *nccl_cta_caps(g), kernels)
            for name, g, kernels in resident_communicators(_config(2), pgs)
        ]
        names = [r[0] for r in rows]
        assert names[:2] == ["pp", "dense data-parallel"]
        as_input = lambda rs: [(n, r, k, m, c) for n, r, m, c, k in rs]
        with pytest.raises(ValueError, match="expert data-parallel"):
            comm_reserved_sms(as_input(rows), env={})
        capped = [r for r in rows if r[0] != "expert data-parallel"]
        assert comm_reserved_sms(as_input(capped), env={}) == (6, ["pp 1x4", "dense data-parallel 1x2"])

    def test_backward_pipeline_group_gets_pp_caps(self, tmp_path):
        """PP4 with create_pipeline_bwd_p2p_group: same ranks and NCCL caps as pp, counted in the reserve."""
        if Utils.world_size != 4:
            pytest.skip("needs 4 ranks")
        path = tmp_path / "caps.yaml"
        path.write_text("pp: {max_ctas: 4, min_ctas: 1, cga_cluster_size: 1}\n")
        Utils.initialize_model_parallel(
            1, 4, nccl_communicator_config_path=str(path), create_pipeline_bwd_p2p_group=True
        )
        pgs = ProcessGroupCollection.use_mpu_process_groups()
        assert pgs.pp_bwd_p2p is not None and pgs.pp_bwd_p2p is not pgs.pp
        assert torch.distributed.get_process_group_ranks(
            pgs.pp_bwd_p2p
        ) == torch.distributed.get_process_group_ranks(pgs.pp)
        assert nccl_cta_caps(pgs.pp_bwd_p2p) == nccl_cta_caps(pgs.pp) == (4, 4, 1)

        rows = [
            (name, *nccl_cta_caps(g), kernels)
            for name, g, kernels in resident_communicators(_config(4, split=True), pgs)
        ]
        as_input = lambda rs: [(n, r, k, m, c) for n, r, m, c, k in rs]
        # PP4 alone: dp_cp and the other groups have one rank and count nothing.
        assert comm_reserved_sms(as_input(rows), env={}) == (16, ["pp 2x4", "pp backward 2x4"])

    def test_backward_pipeline_group_not_created_by_default(self):
        if Utils.world_size != 4:
            pytest.skip("needs 4 ranks")
        Utils.initialize_model_parallel(1, 4)
        assert ProcessGroupCollection.use_mpu_process_groups().pp_bwd_p2p is None
