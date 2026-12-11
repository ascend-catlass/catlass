# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.

import torch


def check_precision(actual, golden):
    actual = actual.cpu()
    if not torch.isfinite(actual).all():
        raise AssertionError("gradWeight contains non-finite values")
    error = (actual.double() - golden.double()).abs()
    tolerance = 2 ** (-10 if actual.dtype == torch.float16 else -7)
    matched = (error <= tolerance + tolerance * golden.abs()).double().mean().item()
    if matched < 0.99:
        raise AssertionError("precision ratio below 0.99")
    rounded = golden.abs().to(actual.dtype)
    ulp = (torch.nextafter(rounded, torch.full_like(rounded, float("inf"))) - rounded).double()
    if not torch.all((error <= 0.1) | (error <= 32 * ulp)):
        raise AssertionError("precision failure, max error {}".format(error.max().item()))
