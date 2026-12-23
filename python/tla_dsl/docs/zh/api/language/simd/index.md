---
nav_order: 5
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/simd/index.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# SIMD 向量计算

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

默认向量执行模式，以 `tla.vec.func(mode="simd")` 进入。数据先搬到 UB，以 tile 视图载入为 `VectorSSA`，再在可选的 lane 掩码下参与向量运算。下列接口均适用于这类规则、稠密计算。寄存器布局见 [RegTensor](../../../kernel_development/core_concepts/reg_tensor.md)。

部分接口在 `tla.vec.func(mode="simt")` 内还有逐线程形态，各条目约束说明中会写明；
该模式见 [SIMT 向量计算](../simt.md#simt-向量计算)。

## 子页面

- [Mask 计算](mask.md)
- [基础算术](arithmetic.md)
- [逻辑计算](logical.md)
- [比较与选择](compare_select.md)
- [数据填充](fill.md)
- [离散与聚合](discrete_aggregate.md)
- [数据重排](rearrange.md)
- [数据压缩](compress.md)
- [类型转换](type_conversion.md)
- [直方图计算](histogram.md) |
