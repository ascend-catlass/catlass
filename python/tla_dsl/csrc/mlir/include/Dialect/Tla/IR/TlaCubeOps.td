/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//===----------------------------------------------------------------------===//
// Cube-unit ops: the mmad family. The tla.cube region itself is in
// TlaRegionOps.td.
//
// Included by Dialect/Tla/IR/Tla.td, the file mlir-tblgen is run on.
//===----------------------------------------------------------------------===//

def Tla_MmadOp : Tla_Op<"mmad", []> {
  let summary = "Matrix multiply-accumulate";
  let description = [{
    Perform a matrix multiply-accumulate on tensor views. Must be nested inside a
    ``tla.cube`` region.

    Cube lowering configures ``CTRL[51]`` from ``compute_order`` and
    ``CTRL[46]``/``CTRL[47]`` from ``hf32_mode``. Uniform settings can be
    applied once at function entry.

    The ``lhs`` layout selects the form of the same instruction: a 1-D
    ``VectorLayout`` row is the GEMV form, a ``zN`` matrix tile the normal 2-D
    form. In both cases the accumulator stays ``L0Clayout`` and ``rhs`` stays
    ``nZ``.
  }];
  let arguments = (ins Tla_TensorType:$acc, Tla_TensorType:$lhs, Tla_TensorType:$rhs,
                       I1:$init_c, I64:$unit_flag, Optional<Tla_TensorType>:$bias,
                       Tla_ComputeOrderAttr:$compute_order,
                       Tla_HF32ModeAttr:$hf32_mode);
  let assemblyFormat = [{
    $acc `,` $lhs `,` $rhs `,` $init_c `,` $unit_flag (`,` $bias ^)? attr-dict `:`
    qualified(type($acc)) `,` qualified(type($lhs)) `,` qualified(type($rhs)) `,` type($init_c) `,` type($unit_flag) (`,` qualified(type($bias))^)?
  }];
  let hasVerifier = 1;
}

def Tla_MmadMxOp : Tla_Op<"mmad_mx", []> {
  let summary = "Microscaling (MX) matrix multiply-accumulate";
  let description = [{
    Perform a microscaling matrix multiply-accumulate on tensor views. Must be
    nested inside a ``tla.cube`` region.

    A distinct op rather than a flag on ``tla.mmad``, mirroring the hardware:
    the cube has a dedicated ``mad_mx`` instruction, which AscendC exposes as
    ``asc_mmad_mx``.

    Like that instruction, this op takes **no scale operand**. ``lhs``/``rhs``
    must have been loaded by ``tla.copy`` with its ``scale`` operand, which is
    what attaches the e8m0 block to the L0 tile; the scale then lives in a side
    buffer addressed from the L0 tile rather than being passed here.

    A packed-fp4 operand names its encoding in its own element type
    (``!tla.f4e2m1`` / ``!tla.f4e1m2``), so there is nothing to state here and
    nothing that can disagree with the load that wrote the tile.
  }];
  let arguments = (ins Tla_TensorType:$acc, Tla_TensorType:$lhs, Tla_TensorType:$rhs,
                       I1:$init_c, I64:$unit_flag, Optional<Tla_TensorType>:$bias,
                       Tla_ComputeOrderAttr:$compute_order);
  let assemblyFormat = [{
    $acc `,` $lhs `,` $rhs `,` $init_c `,` $unit_flag (`,` $bias ^)? attr-dict `:`
    qualified(type($acc)) `,` qualified(type($lhs)) `,` qualified(type($rhs)) `,` type($init_c) `,` type($unit_flag) (`,` qualified(type($bias))^)?
  }];
  let hasVerifier = 1;
}
