# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Package exports and integer operand conversion shared by communication operations."""

from __future__ import annotations

import pytest

from catlass import _tla_type_bridge, tla_dist
from catlass._mlir import ir as mlir_ir
from catlass.tla_dist import _comm


def test_public_communication_exports():
    for module_name in ("direct", "rma"):
        assert module_name in tla_dist.__all__
        module = getattr(tla_dist, module_name)
        for name in module.__all__:
            assert name in tla_dist.__all__
            assert getattr(tla_dist, name) is getattr(module, name)
    for name in (
        "Action",
        "SubmitState",
        "RemoteCopyParams",
        "MTERemoteCopyParams",
        "UDMARemoteCopyParams",
        "RDMARemoteCopyParams",
    ):
        assert name in tla_dist.params.__all__
        assert not hasattr(tla_dist, name)
    for name in ("Char", "arch", "kernel", "copy", "compile", "shmem_ptr", "from_dlpack"):
        assert name not in tla_dist.__all__
        assert not hasattr(tla_dist, name)
    for name in ("get", "put", "signal_op", "sync", "sync_all", "barrier", "barrier_all", "submit_state"):
        for module in (tla_dist, tla_dist.direct, tla_dist.rma):
            assert name not in module.__all__
            assert not hasattr(module, name)
    assert not hasattr(tla_dist, "collective")
    assert not hasattr(tla_dist, "comm")
    assert not hasattr(tla_dist, "remote_get_gm_to_gm")
    assert not hasattr(tla_dist, "remote_store_bypass")
    for name in ("CopyParams", "CopyUbToGmParams", "AtomicMode"):
        assert not hasattr(tla_dist.params, name)
    assert not hasattr(tla_dist, "remote_copy")


@pytest.mark.parametrize("signedness", ["signless", "signed", "unsigned"])
@pytest.mark.parametrize("source_width", [16, 32, 64])
def test_integer_ssa_is_normalized_to_signless_i32(signedness, source_width):
    with mlir_ir.Context() as context, mlir_ir.Location.unknown():
        _tla_type_bridge.load_tla_dialect(context)
        source_type = getattr(mlir_ir.IntegerType, f"get_{signedness}")(source_width)
        result_type = mlir_ir.IntegerType.get_signless(32)
        module = mlir_ir.Module.create()
        with mlir_ir.InsertionPoint(module.body):
            function = mlir_ir.Operation.create(
                "func.func",
                attributes={
                    "sym_name": mlir_ir.StringAttr.get("normalize_pe"),
                    "function_type": mlir_ir.TypeAttr.get(mlir_ir.FunctionType.get([source_type], [result_type])),
                },
                regions=1,
            )
        block = function.regions[0].blocks.append(source_type)
        source = block.arguments[0]
        with mlir_ir.InsertionPoint(block):
            result = _comm._as_integer_value("tla_dist.team_my_pe", source, loc=None)
            mlir_ir.Operation.create("func.return", operands=[result])
        assert result.type == result_type
        assert module.operation.verify()
        if source_width == 32:
            if signedness == "signless":
                assert result == source
            else:
                assert result.owner.name == "builtin.unrealized_conversion_cast"
                assert result.owner.operands[0] == source
        else:
            expected_cast = (
                "arith.trunci" if source_width > 32 else ("arith.extui" if signedness == "unsigned" else "arith.extsi")
            )
            assert result.owner.name == expected_cast
            cast_input = result.owner.operands[0]
            assert cast_input.type == mlir_ir.IntegerType.get_signless(source_width)
            if signedness != "signless":
                assert cast_input.owner.name == "builtin.unrealized_conversion_cast"
                assert cast_input.owner.operands[0] == source
