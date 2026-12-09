
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

TEST_P(${UnittestName}, ${TestSuiteName})
{
    // Previous operations (initialize tensors, set compile-time variables, etc.)
    
    AscendCCallLogger& logger = AscendCCallLogger::Instance();
    auto logs = logger.GetLogs();

    ASSERT_EQ(logs.size(), /* 期望调用次数：1 / row / col / fractal 循环数 */);
    ASSERT_EQ(logs[0].name, /* "DataCopy" / "LoadData" / "Fixpipe" / ... */);
    ASSERT_EQ(logs[0].args.size(), /* API的参数量 */);

    const auto* params = logs[0].GetArgsAt(2).Value</* 对应 Params 类型 */>();
    // ... 逐字段 ASSERT_EQ ...

    ASSERT_EQ(logs[0].GetArgsTAt(0).Type(), typeid(Element));  // Element 校验
}