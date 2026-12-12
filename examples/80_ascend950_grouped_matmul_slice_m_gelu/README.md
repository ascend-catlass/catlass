# GroupedMatmulSliceMGelu Example Readme

## 功能说明

- 算子功能：按左矩阵的 M 轴分组，与对应的右矩阵相乘，并对结果逐元素应用 GELU。
- 计算公式：

  $$
  O_{s_g:s_{g+1},:}=\operatorname{GELU}\bigl(A_{s_g:s_{g+1},:} B_g\bigr)
  $$

  其中 $s_0=0$，$s_{g+1}$ 为分组列表中第 $g$ 组的结束行。

- 支持产品型号：Ascend 950PR&950DT系列产品。

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | `fp16` | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(group_num,k,n)` | `fp16` | 分组右矩阵，layout 支持 `RowMajor` |
| `GroupList` | Input | `(group_num,)` | `int64` | 各组结束行的前缀和 |
| `O` | Output | `(m,n)` | `fp16` | 分组矩阵乘的 GELU 输出，layout 支持 `RowMajor` |

## 使用范围说明

本样例在基础矩阵乘的基础上增加 M 轴分组和 GELU 后处理。

支持范围：

- 分组列表的值非递减，位于 `[0,m]`。生成脚本将最后一组的结束行置为 `m`。

## 代码组织

```text
80_ascend950_grouped_matmul_slice_m_gelu
├── README.md
├── ascend950_grouped_matmul_slice_m_gelu.cpp  # 样例入口及精度校验
├── gen_data.py  # 生成测试数据和参考结果
├── launcher  # 算子启动代码
│   └── grouped_matmul_slice_m_gelu_launcher.h  # 内核参数和调度
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

```bash
./output/bin/80_ascend950_grouped_matmul_slice_m_gelu group_num m n k [device_id]
```

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `group_num` | 无 | 分组数 |
| `m` | 无 | 左矩阵总行数 |
| `n` | 无 | 每组右矩阵列数 |
| `k` | 无 | 归约维度 |
| `device_id` | 0 | NPU 设备 ID |

生成测试数据命令行如下。维度含义与上表一致，设备 ID 须显式传入。

```bash
python examples/80_ascend950_grouped_matmul_slice_m_gelu/gen_data.py group_num m n k device_id
```

### 执行示例

1. 从项目根目录编译。

    ```bash
    bash scripts/build.sh 80_ascend950_grouped_matmul_slice_m_gelu -DCATLASS_ARCH=3510
    ```

2. 从项目根目录生成数据并运行。

    ```bash
    python examples/80_ascend950_grouped_matmul_slice_m_gelu/gen_data.py 4 2048 256 256 0
    ./output/bin/80_ascend950_grouped_matmul_slice_m_gelu 4 2048 256 256 0
    ```

3. 精度通过时输出包含：

    ```text
    Compare success.
    ```

## 补充说明

- 样例采用 `MmadPreloadAsyncWithCallbackL0CToUB` 和 `BlockMmadTla` 执行矩阵乘，由 `EpilogueElemWiseGeluRegBase`、`BlockEpilogue`、`TileCopy`、`TileElemwiseGeluRegbase` 完成 GELU 后处理。
- 编译流程见[快速入门](../../docs/zh/1_Practice/01_quick_start.md)。
