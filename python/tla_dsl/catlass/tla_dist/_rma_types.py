# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Element types for bit-preserving remote copies, keyed by MLIR spelling."""

REMOTE_COPY_TYPES = {
    "f16": "half",
    "bf16": "bfloat16_t",
    "f32": "float",
    "f64": "float64_bits_t",
    "i8": "int8_t",
    "i16": "int16_t",
    "i32": "int32_t",
    "i64": "int64_t",
    "ui8": "uint8_t",
    "ui16": "uint16_t",
    "ui32": "uint32_t",
    "ui64": "uint64_t",
}


if __name__ == "__main__":
    # Keep the original unsuffixed FP32 network ABI.
    for mlir, device in REMOTE_COPY_TYPES.items():
        suffix = "" if mlir == "f32" else "_" + device
        print(f'RMA_TYPE("{mlir}", {device}, {suffix})')
