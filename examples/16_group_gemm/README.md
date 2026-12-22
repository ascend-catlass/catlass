# GroupGemm Example Readme

## 功能说明

- 算子功能：完成分组矩阵乘（Group GEMM）计算，各组独立指定 `m`、`n`、`k`，并在 epilogue 中按组完成 `alpha` 缩放、`beta` 加权残差累加与结果写回。
- 计算公式：

  $$
    \begin{aligned}
    D_i &= \alpha_i \times (A_i \times B_i) + \beta_i \times X_i \\
    D_{i,p,q} &= \alpha_i \times \Sigma_{k_i} A_{i,p,k_i}B_{i,k_i,q} + \beta_i \times X_{i,p,q}
    \end{aligned}
  $$

  其中 $g$ 为分组数量，$i$ 为分组下标，各组 $A_i$、$B_i$、$X_i$、$D_i$ 的逻辑形状分别为 `(m_i,k_i)`、`(k_i,n_i)`、`(m_i,n_i)`、`(m_i,n_i)`；各组张量按组展平后连续拼接存储，$\alpha_i$、$\beta_i$ 为按组给定的标量缩放系数。

- 支持产品型号：Atlas A2/A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `problemShapeList` | Input | `(g,)` | `GemmCoord` | 各组矩阵乘的 `(m_i,n_i,k_i)`，由 `mList`、`nList`、`kList` 按组构造 |
| `A` | Input | `(m_i,k_i)` | `fp16` | 各组左矩阵，layout 支持 `RowMajor`，按组展平后连续拼接 |
| `B` | Input | `(k_i,n_i)` | `fp16` | 各组右矩阵，layout 支持 `RowMajor`，按组展平后连续拼接 |
| `X` | Input | `(m_i,n_i)` | `fp16` | 各组残差矩阵，layout 支持 `RowMajor`，按组展平后连续拼接 |
| `alpha` | Input | `(g,)` | `fp32` | 各组的矩阵乘结果缩放系数 |
| `beta` | Input | `(g,)` | `fp32` | 各组的残差项缩放系数 |
| `D` | Output | `(m_i,n_i)` | `fp16` | 各组缩放累加结果，layout 支持 `RowMajor`，样例中写回 `X` 所在缓冲 |

## 使用范围说明

本样例相对基础矩阵乘增加分组维度与按组的 epilogue 缩放累加，各组 A/B 按 256 元素对齐搬入 workspace，L1 分块为 `(128,256,256)`，L0 分块为 `(128,256,64)`。

支持范围：

- 分组数量 `g` 须满足 `1 <= g <= 32`；超出时输出 `Unsupported group count: require groupCnt <= 32.` 并以非零退出码结束，不启动算子。
- `groupCnt`、各组 `m_i`、`n_i`、`k_i` 须为正整数，且 `mList`、`nList`、`kList` 的长度均须等于 `groupCnt`；不满足时在命令行解析阶段报错退出。
- `alpha`、`beta` 由样例内部按组在 [-1, 1] 内随机生成，不从命令行传入。

- 列表中不能有空项。设备编号可为 0，各组尺寸还需满足可用内存及计数类型限制。

推荐范围：

- 各组 `m`、`n`、`k` 分别取 128、256、256 的倍数，以匹配 L1 分块。

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
16_group_gemm [groupCnt] [mList] [nList] [kList] [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `groupCnt` | 无 | 分组数量，取值范围 1~32 |
| `mList` | 无 | 各组 m 轴大小，按组顺序以英文逗号分隔 |
| `nList` | 无 | 各组 n 轴大小，按组顺序以英文逗号分隔 |
| `kList` | 无 | 各组 k 轴大小，按组顺序以英文逗号分隔 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 16_group_gemm
    ```

2. 切换到可执行文件的编译目录 `output/bin`，执行算子样例程序。

    ```bash
    cd output/bin
    ./16_group_gemm 3 "128,256,512" "256,512,128" "512,256,128" 0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```
