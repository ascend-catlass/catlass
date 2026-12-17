# StreamkMatmul Example Readme

## 功能说明

- 算子功能：完成矩阵乘，将尾轮基本块的归约维度分配到多个核心，再归约部分结果。
- 计算公式：

  $$
    \begin{aligned}
    C &= A \times B \\
    C_{i,j} &= \Sigma_{l=0}^{k-1} A_{i,l}B_{l,j}
    \end{aligned}
  $$

  A、B、C 的形状分别为 `(m,k)`、`(k,n)`、`(m,n)`。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | fp16 | 左矩阵，layout 支持 `RowMajor` |
| `B` | Input | `(k,n)` | fp16 | 右矩阵，layout 支持 `RowMajor` |
| `C` | Output | `(m,n)` | fp16 | 部分结果归约后的矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例通过 Stream-K 均分尾轮任务，采用 L1 分块 `(128,256,256)`、L0 分块 `(128,256,64)`。

推荐范围：

- 设 `B=ceil(M/128)*ceil(N/256)`，实际 Cube Core 数为 `C`（通过 `PlatformAscendCManager::GetInstance()->GetCoreNumAic()` 查询），推荐 `B/C > 1` 且 `0 < B%C <= C*0.8`。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
37_streamk_matmul [m] [n] [k] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m` | 无 | 左矩阵行数与输出行数 |
| `n` | 无 | 右矩阵列数与输出列数 |
| `k` | 无 | 矩阵乘归约维度 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 37_streamk_matmul
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./37_streamk_matmul 256 512 1024 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

原路由参考来自 `102_dynamic_optimized_matmul`：在24核配置下记录的场景为 `24 < blocks < 192`、`blocks % 24` 在1至19之间、`K > 3072`。该记录为历史场景，不替代本机实际核数，不作为算子能力上限。尾轮分配按当前核心数执行。测试性能时原说明采用注释精度比较代码的方式；本示例保留精度校验，不将带校验的总耗时作为算子性能。
