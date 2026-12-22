# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify SHMEM backend selection without requiring a NIC."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from catlass.tla_dist import _rdma


@pytest.fixture
def selection(monkeypatch):
    selected = {"selected_backend": "950_hns1825"}
    monkeypatch.setitem(sys.modules, "shmem", SimpleNamespace(_BACKEND_SELECTION=selected))
    _rdma.get_rdma_config.cache_clear()
    yield selected
    _rdma.get_rdma_config.cache_clear()


@pytest.mark.parametrize("selected,backend", [("910", "NONE"), ("950", "NONE"), ("950_xscale", "XSCALE")])
def test_non_hns_does_not_probe_firmware(selection, monkeypatch, selected, backend):
    selection["selected_backend"] = selected
    probe = Mock()
    monkeypatch.setattr(_rdma, "_hinicadm5", probe)
    assert _rdma.get_rdma_config() == _rdma.RdmaConfig(backend)
    probe.assert_not_called()


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_default_hns_without_devices_skips_firmware_probe(selection, monkeypatch):
    selection.update(selection_source="package_default", probe_status="sysfs_no_devices")
    probe = Mock()
    monkeypatch.setattr(_rdma, "_hinicadm5", probe)
    assert _rdma.get_rdma_config() == _rdma.RdmaConfig("HNS_1825", 1)
    probe.assert_not_called()


def test_default_hns_with_incomplete_probe_still_checks_firmware(selection, monkeypatch):
    selection.update(selection_source="package_default", probe_status="sysfs_incomplete")
    probe = Mock(side_effect=FileNotFoundError("hinicadm5"))
    monkeypatch.setattr(_rdma, "_hinicadm5", probe)
    with pytest.warns(RuntimeWarning, match="firmware detection failed"):
        assert _rdma.get_rdma_config() == _rdma.RdmaConfig("HNS_1825", 1)
    probe.assert_called_once_with("info")


def test_missing_selection_disables_rdma(selection):
    selection.clear()
    with pytest.warns(RuntimeWarning, match="Unknown SHMEM backend"):
        assert _rdma.get_rdma_config().compiler_flags() == ("-DTLA_DIST_ENABLE_RDMA=0",)


@pytest.mark.parametrize("npu,driver,expected", [(37, 37, 1), (36, 37, 0), (37, 36, 0), (9, 100, 0)])
def test_hns_version_boundary_and_process_cache(selection, monkeypatch, npu, driver, expected):
    firmware = f"npu: 30.5.1.{npu}\nhiroce5 driver : 30.5.1.{driver} (release)"
    probe = Mock(side_effect=["Card num: 2\n  |--hinic3(0)\n  |--hinic7(1)", firmware, firmware])
    monkeypatch.setattr(_rdma, "_hinicadm5", probe)
    config = _rdma.get_rdma_config()
    assert config == _rdma.RdmaConfig("HNS_1825", expected)
    assert _rdma.get_rdma_config() is config
    assert probe.call_args_list == [call("info"), call("version", "-i", "hinic3"), call("version", "-i", "hinic7")]


def test_mixed_modes_warn_and_use_pi_on_chip(monkeypatch):
    probe = Mock(
        side_effect=[
            "Card num: 2\n|-hinic0(0)\n|-hinic1(1)",
            "npu: 30.5.1.36\nhiroce5 driver: 30.5.1.36",
            "npu: 30.5.1.37\nhiroce5 driver: 30.5.1.37",
        ]
    )
    monkeypatch.setattr(_rdma, "_hinicadm5", probe)
    with pytest.warns(RuntimeWarning, match="Mixed HNS_1825"):
        assert _rdma._detect_pi_on_chip() == 1


@pytest.mark.parametrize(
    "responses",
    [
        [FileNotFoundError("hinicadm5")],
        ["Card num: 0"],
        ["Card num: 2\n|-hinic0(0)"],
        ["Card num: 2\n|-hinic0(0)\n|-hinic0(1)"],
        ["Card num: 1\n|-hinic0(0)", subprocess.TimeoutExpired("hinicadm5", 15)],
        ["Card num: 1\n|-hinic0(0)", "npu: 30.5.1.36"],
        ["Card num: 1\n|-hinic0(0)", "npu: unknown\nhiroce5 driver: 30.5.1.36"],
    ],
)
def test_incomplete_probe_warns_and_uses_pi_on_chip(monkeypatch, responses):
    monkeypatch.setattr(_rdma, "_hinicadm5", Mock(side_effect=responses))
    with pytest.warns(RuntimeWarning, match="firmware detection failed"):
        assert _rdma._detect_pi_on_chip() == 1
