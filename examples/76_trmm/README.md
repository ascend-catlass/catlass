# Trmm Example Readme

## 功能说明

- 算子功能：完成带缩放系数的左侧或右侧三角矩阵乘，支持三角矩阵转置。
- 计算公式：

  $$
    \begin{aligned}
    C &= alpha \times op(A) B, && side=0 \\
    C &= alpha \times A op(B), && side=1
    \end{aligned}
  $$

  左侧模式k=m、A为方阵，右侧模式k=n、B为方阵；输出形状为 `(m,n)`，op由trans选择是否转置。

- 支持产品型号：Atlas A2系列产品、Atlas A3系列产品

## 样例参数说明

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `A` | Input | `(m,k)` | fp32 | 左矩阵，layout 支持 `RowMajor`（默认）和 `ColumnMajor`；仅side=0且trans=1时采用后者 |
| `B` | Input | `(k,n)` | fp32 | 右矩阵，layout 支持 `RowMajor`（默认）和 `ColumnMajor`；仅side=1且trans=1时采用后者 |
| `alpha` | Input | `()` | fp32 | 有限的缩放系数 |
| `C` | Output | `(m,n)` | fp32 | 缩放后的三角矩阵乘结果，layout 支持 `RowMajor` |

## 使用范围说明

本样例根据side/uplo/trans及尺寸分发三角矩阵乘，默认L1=(128,128,256)、L0=(128,128,64)。小规模分支还使用L1=(128,128,64)或(128,128,128)，L0均为(128,128,64)。

支持范围：

- side/uplo/trans均为0或1；side指定三角矩阵所在侧，uplo指定存储的上/下三角，trans指定该三角矩阵是否转置。
- diag仅支持0（使用实际对角元素），不支持unit diagonal。
- k由side推导，不是独立命令行参数：左侧k=m、右侧k=n。

推荐范围：

- `k <= 2048`。

## 代码组织

```text
76_trmm
├── README.md
├── 76_trmm.md  # 三角矩阵乘设计
├── trmm.cpp  # 按侧/三角/转置及尺寸分发
└── CMakeLists.txt
```

## 使用示例

### 命令行参数

执行样例命令如下：

```bash
76_trmm m n side uplo trans diag alpha [deviceId]
```

上述命令行参数具体说明如下：

| 参数 | 默认值 | 参数说明 |
| --- | --- | --- |
| `m/n` | 无 | 输出行列数 |
| `side` | 无 | 0左侧三角、1右侧三角 |
| `uplo` | 无 | 0下三角、1上三角 |
| `trans` | 无 | 0不转置、1转置三角矩阵 |
| `diag` | 无 | 当前须为0 |
| `alpha` | 无 | 有限缩放系数 |
| `deviceId` | `0` | 指定运行设备ID |

### 执行示例

1. 进入项目根目录，编译样例代码生成相应的算子可执行文件。

    ```bash
    bash scripts/build.sh 76_trmm
    ```

2. 从output/bin分别执行左侧不转置、右侧转置示例。

    ```bash
    cd output/bin
    ./76_trmm 256 512 0 0 0 0 1.0
    ./76_trmm 512 256 1 1 1 0 1.0
    ```

3. 执行结果如下，说明样例执行成功，精度通过：

    ```text
    Compare success.
    ```

## 补充说明

设计见[76_trmm.md](76_trmm.md)。host生成三角矩阵和普通矩阵，与CPU reference比对。小规模分支由effectiveUplo=uplo XOR trans、三角维度256/512分界选择；alpha可在输入准备或输出阶段应用，计算公式不变。
