# Epilogue/Block 类模板概述

## API 清单

### blockEpilogue清单

| 组件                                                                      |                         描述                          |
| :------------------------------------------------------------------------ | :---------------------------------------------------: |
| [block_epilogue](./block_epilogue.md)                                     |               包含BlockEpilogue基础模板               |
| [block_epilogue_per_token_dequant](./block_epilogue_per_token_dequant.md) | BlockEpilogue偏特化实现，做perToken和perChannel反量化 |
| [block_epilogue_fa_softmax_ascend950](./block_epilogue_fa_softmax_ascend950.md) | Ascend 950 Flash Attention Online Softmax 偏特化实现及约束 |
| [block_epilogue_visitor](./block_epilogue_visitor.md)                     |        EVG 使用的 BlockEpilogue visitor 偏特化        |
