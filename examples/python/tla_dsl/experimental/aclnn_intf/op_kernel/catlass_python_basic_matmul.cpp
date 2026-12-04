// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// The CANN source collector requires a .cpp op-file mapping. Device code is
// implemented in catlass_python_basic_matmul.py and compiled by CatlassAclnn.cmake.
// Fail explicitly if a build attempts to use the Ascend C compilation path.
#error "Compile CatlassPythonBasicMatmul with the CATLASS Python device generator"
