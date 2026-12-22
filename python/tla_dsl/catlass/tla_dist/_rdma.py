# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Resolve the SHMEM backend and HNS_1825 doorbell mode once per process."""

import re
import subprocess
import warnings
from dataclasses import dataclass
from functools import cache


@dataclass(frozen=True)
class RdmaConfig:
    backend: str
    pi_on_chip: int | None = None

    def compiler_flags(self) -> tuple[str, ...]:
        if self.backend == "NONE":
            return ("-DTLA_DIST_ENABLE_RDMA=0",)
        flags = ("-DTLA_DIST_ENABLE_RDMA=1", f"-DACLSHMEMI_RDMA_K_BACKEND_{self.backend}=1")
        if self.backend == "HNS_1825":
            return (*flags, f"-DACLSHMEMI_HNS_1825_PI_ON_CHIP={self.pi_on_chip}")
        return flags


def _hinicadm5(*args: str) -> str:
    return subprocess.run(["hinicadm5", *args], capture_output=True, text=True, check=True, timeout=15).stdout


def _card_pi_on_chip(card: str) -> bool:
    firmware = _hinicadm5("version", "-i", card)
    versions = []
    for component in ("npu", r"hiroce5[ \t]+driver"):
        rows = re.findall(rf"^[ \t]*{component}[ \t]*:(.*)$", firmware, re.MULTILINE)
        if len(rows) != 1:
            raise ValueError(f"expected one {component} version for {card}")
        match = re.match(r"\s*(\d+\.\d+\.\d+\.\d+)(?:\s|$)", rows[0])
        if not match:
            raise ValueError(f"invalid {component} version for {card}")
        versions.append(tuple(map(int, match[1].split("."))))
    return all(version > (30, 5, 1, 36) for version in versions)


def _detect_pi_on_chip() -> int:
    # Match SHMEM's CMake probe: only a complete, uniformly legacy fleet selects 0.
    try:
        info = _hinicadm5("info")
        counts = re.findall(r"Card[ \t]+num[ \t]*:([^\n]*)", info)
        cards = re.findall(r"^[ \t]*\|-+(hinic\d+)\(", info, re.MULTILINE)
        if len(counts) != 1 or not cards or int(counts[0]) != len(cards) or len(set(cards)) != len(cards):
            raise ValueError("incomplete or duplicate hinicadm5 card list")
        modes = {_card_pi_on_chip(card) for card in cards}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        warnings.warn(f"HNS_1825 firmware detection failed ({exc}). Using PI_ON_CHIP=1.", RuntimeWarning)
        return 1
    if len(modes) > 1:
        warnings.warn("Mixed HNS_1825 doorbell modes. Using PI_ON_CHIP=1.", RuntimeWarning)
    return int(True in modes)


@cache
def get_rdma_config() -> RdmaConfig:
    try:
        import shmem
    except (ImportError, OSError, RuntimeError) as exc:
        warnings.warn(f"Cannot load SHMEM ({exc}). RDMA disabled.", RuntimeWarning)
        return RdmaConfig("NONE")

    # Read the exact directory chosen for the host library, including package defaults.
    selection = getattr(shmem, "_BACKEND_SELECTION", None)
    selected = selection.get("selected_backend") if isinstance(selection, dict) else None
    if selected == "950_xscale":
        return RdmaConfig("XSCALE")
    if selected == "950_hns1825":
        # SHMEM also selects HNS_1825 for offline compilation without a visible RDMA device.
        if (
            selection.get("selection_source") == "package_default"
            and selection.get("probe_status") == "sysfs_no_devices"
        ):
            return RdmaConfig("HNS_1825", 1)
        return RdmaConfig("HNS_1825", _detect_pi_on_chip())
    if selected not in ("950", "910"):
        warnings.warn(f"Unknown SHMEM backend {selected!r}. RDMA disabled.", RuntimeWarning)
    return RdmaConfig("NONE")
