# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Address-space enum and **architecture** tokens for ``!tla.ptr`` pointers.

:func:`~catlass.core_api.make_ptr` and :func:`~catlass.core_api.allocate` use
:class:`AddressSpace` to select the pointer memory space.

Pointer addrspace uses :class:`AddressSpace` only, as a :class:`~enum.IntEnum`; MLIR asm
keywords match **member names** (``generic``, ``gm``, ``l0c``, …) and are produced via
:meth:`AddressSpace.__str__`; parsing uses :meth:`AddressSpace.from_mlir_token`.
"""

from __future__ import annotations

import enum


class AddressSpace(enum.IntEnum):
    """Tla **pointer** address spaces; values match ``Tla_AddressSpaceEnum`` in ``Tla.td``.

    Member names are the ``!tla.ptr`` / ``stringifyAddressSpace`` keywords (slot ``0`` is ``generic``).
    """

    generic = 0
    gm = 1
    l1 = 2
    l0a = 3
    l0b = 4
    l0c = 5
    ub = 6
    ssbuf = 11
    biasbuf = 12
    rmem = 13

    def __str__(self) -> str:
        return self.name

    @classmethod
    def from_mlir_token(cls, s: str) -> AddressSpace:
        """Parse MLIR / ``!tla.ptr`` addrspace keyword (e.g. ``l0c``)."""
        t = str(s).strip().lower()
        try:
            return cls[t]
        except KeyError as exc:
            raise ValueError(f"unknown address space arch token: {s!r}") from exc


__all__ = [
    "AddressSpace",
]
