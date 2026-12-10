# FMHA Backward 算子设计方案（Ascend950）

> 本文件描述**已落地的实现**：`examples/105_ascend950_fmha_backward`（host/tiling/主核）+
> `include/catlass/gemm/{block,tile}`（组件）。文中出现的文件名、函数名、常量
> 都可以在仓库里检索到；不写行号，以符号定位（实现会动、符号不会）。

## 一、设计概述

FMHA Backward 面向 Ascend 950，采用 packed TND 布局，支持 `fp16` / `bf16`、headSize
64/128/192/256、qHeads:kvHeads = N:1（`qHeads` 为 `kvHeads` 的正整数倍），以及 no-mask 与
causal 两种 MASK。使用场景为大模型训练/微调的反向传播，与前向配对（输入含前向给出的 LSE）。

整体执行分**三次 MIX_AIC_1_2 launch**，先后关系由 host 在同一个 stream 上依次下发保证：

| # | kernel 入口 | 作用 |
|---|---|---|
| 1 | `FA950PreD` | D = rowsum(dO ⊙ O) 一次算完，写 `dRowT[qHeads][totalQ]` fp32；D 与任务迭代无关，不能在块内重算 |
| 2 | `FA950PreLse` | `lse[totalQ][qHeads]` → `lseT[qHeads][totalQ]` fp32，并兼职把 workspace 累加器清零 |
| 3 | `FA950Backward` | 主核：AIC 矩阵 + AIV 向量（P/dS）；末尾全核栅栏后就地执行 merged Post |

**Post 不单独 launch**：主核在全核 `SyncAll<false>()`（AIC+AIV 全核栅栏）之后由 AIV 直接调用 `FA950Post6AImpl`（§七）。
PreD / PreLse 必须先于主核完成，所以保留独立 launch —— 曾试过并进主核 prologue，会留下未配对的
事件令牌污染主循环，dk/dv 全 0，不要再试。

调度以任务 = `(b, qHead, chunk, s2o)` 为单元（KV 外 Q 内），1 个 AIC + 2 个 AIV 配对一个核组，
核组内按块完成 Cube → Vector → Cube 流水。

## 二、整体架构

| 层级 | 落位 | 主要职责 |
|---|---|---|
| host | `examples/105_ascend950_fmha_backward/fab.cpp` | 读 case、per-batch padding、workspace/tiling、三次 launch、golden 比对 |
| Tiling | `examples/105_ascend950_fmha_backward/fab_tiling.h` | 任务切分、min-max 分核、派发选择器、workspace 布局、确定性 tiling |
| Tiling ABI | `examples/105_ascend950_fmha_backward/fab_tiling_data.h` | `FABTilingData` / `FABMultiCoreParams` / `FABInputParams`，host 与 device 共用 |
| Kernel | `examples/105_ascend950_fmha_backward/fab_kernel.hpp` | `Ascend950FAGBackward` 主核 + `FA950Backward` / `FA950PreD` / `FA950PreLse` / `FA950Post6AImpl` |
| Kernel 公共件 | `examples/105_ascend950_fmha_backward/fab_kernel_common.hpp` | `FABKernelParams` / `FABConstInfo` / `VECTOR_BASEM` / `GetFabL1Layout6A` / `GetFabAivUbLayout` |
| 缓冲池 | `examples/105_ascend950_fmha_backward/fab_kernel_pool.hpp` | `fab::v2::Pool` 槽 / 旗账本（H64 的 MM2 路径使用） |
| Block | `include/catlass/gemm/block/` | `BlockMmadFAGQK950` / `PV` / `DQ` / `KV` / `Sched` |
| Tile | `include/catlass/gemm/tile/` | `PackedTileCopyTlaToUB`（`CopyL0CToUBMode::SPLIT_M`）、`PackedTileCopyTla`、`TileMmadTla`、`copy_l0c_to_gm.hpp`（`FixpipeInstr`） |

四个 Block 组件由 `MmadFAGQK950 / MmadFAGPV950 / MmadFAGDQ950 / MmadFAGKV950` 四个 dispatch policy 选择（注册在
`include/catlass/gemm/dispatch_policy.hpp`）。事件/元胞 id 的唯一权威是
`include/catlass/gemm/block/fag_ascend950_events.hpp` 里的 `Catlass::Gemm::Block::FAG950`；
example 侧**不持有任何 block 私有副本**，只做 `using` 装配。

- mm1(dp) / mm2(S) 复用 `BlockMmadFAGPV950` / `BlockMmadFAGQK950`；
- mm3(dQ) / mm4(dK) / mm5(dV) 由 `BlockMmadFAGDQ950` / `BlockMmadFAGKV950` **手工组装**：
  输出要原子累加、dK/dV 的 A 侧是转置面，**不继承通用模板**，只复用其 TileCopy 子组件；
- H64 的 MM2 另走 `BlockMmadFAGQKSched950`：把 `operator()` 拆成 LoadA / LoadB / Compute / Store
  四步，PipeBarrier 原样保留 —— 行为与走组件路径逐位等价。

所有 Block 共享同一 `Arch::Resource` 的 L1 / L0A / L0B / L0C 物理资源；L1 与 UB 的切分随 headSize
由 `GetFabL1Layout6A` / `GetFabAivUbLayout` 给出（H≤128 与 H>128 是两套布局）。

## 三、原型设计与数据约定

### 3.1 输入输出张量（packed TND）

| 张量 | 布局 | Shape | 语义 |
|---|---|---|---|
| Q / K / V | TND | `[totalQ/Kv, heads, D]` | 注意力三输入 |
| O / dO | TND RowMajor | `[totalQ, qHeads, D]` | 前向输出 / 输出梯度 |
| LSE | RowMajor fp32 | `[totalQ, qHeads]` | 前向 log-sum-exp，用于在线重算 P |
| scale | 标量 | — | QK 缩放（默认 1/√D） |
| dQ / dK / dV | TND RowMajor | `[totalQ/Kv, heads, D]` | 输出梯度（fp16 / bf16） |

边界寻址：`cu_seqlens_q` / `cu_seqlens_kv` 前缀和，第 b 条序列 token 行区间 = `[cu[b], cu[b+1])`。

### 3.2 padding 约定（host 一次做好，kernel 只见整块）

- 每个 batch 的 Q 行段各自向上对齐到 `FAB_BLOCK_SIZE`（=128），K/V 段对齐到 `FAB_OUTER_BLOCK`
  （=128）。多 batch 变长时**中间 batch 的尾块同样补**，不假设只有最后一条序列带尾巴。
- Q / O / dO 的 pad 行**填 0**；LSE 的 pad 行填 **1e30**（`exp(S·scale − 1e30) → 0`，不污染 P）。
- kernel 全程只用 padded cu_seqlens；host 另把**原始** cu 作为 `cuSeqlensQOrig` / `cuSeqlensKvOrig`
  传给 Post，输出按原始区间回映 —— GM 上仍是 unpadded 布局。
- 不需要 pad 时 host 直接复用输入缓冲，不做一次全量 memcpy。

### 3.3 约束

- dtype ∈ {half, bf16}；D ∈ {64, 128, 192, 256}；`qHeads` 为 `kvHeads` 的正整数倍且
  `kvHeads <= qHeads`；mask ∈ {无, causal}。测试覆盖口径为 `kvHeads == 1` 且
  qHeads/kvHeads ∈ {1/1, 8/1, 16/1}；其它合法组合可运行，但不在测试覆盖内。
- **H>128 时任务级二次切分强制关闭**：`fab_tiling.h` 里 `if (info.headSize > 128) chunkW = 0;`。
  大 head 的 dK/dV 本来就逐块写，切 chunk 无收益，还要多付原子加冲水。

## 四、计算流程

### 4.1 数学定义

```text
dp = dO @ V^T                  (mm1)
S  = Q @ K^T                   (mm2)
D  = rowsum(dO ⊙ O)            (PreD 预核，不在单块里算)
P  = exp(S*scale + mask − LSE) (v2)
dS = P ⊙ (dp − D)              (v3)
dQ = dS @ K                    (mm3)
dK = dS^T @ Q                  (mm4)
dV = P^T @ dO                  (mm5)
dQ,dK *= scale（Post 乘）；GQA 归约在主核原子加里完成
```

三条取舍：

1. **不存 P**：LSE 由前向给出，P 在线重算，省一次 128×128 中间量的存储与搬运。
2. **D 提前到 PreD**：任务序是 KV 外 Q 内，同一 Q 块会被每个 s2o 命中一次；若在单块 v1 里算 D，
   会付出 O(S1o × S2o) 的重算，PreD 把它降到 O(totalQ × qHeads)，单块只读 `dRowT`。
3. **scale 分两处、只乘两次**：v2 把 scale 乘进 S，Post 再对 dQ / dK 补乘一次，**dV 不乘**。
   scale **绝不能提前折进 dS**（见 §7.3 的负结果）。

### 4.2 单块执行

```text
1. AIC 执行 mm2(S) / mm1(dp)，L0C 经 FixPipe SPLIT_M 按行拆半双写到配对 AIV 的 UB，发 C2 / C1
2. AIV 收 C2 / C1 后执行 v2(P) → v3(dS)（D 读 dRowT），dS / P cast fp16 写 L1，用 V 计数信箱通知 AIC
3. AIC 等 V 计数到额后执行 mm3(dQ) / mm4(dK) / mm5(dV)
4. mm3/4/5 的输出以 FixPipe 原子模式累加进 workspace；dK/dV 在 chunk 末冲水
```

- **跨核同步**：C1/C2 是 AIC→AIV 的队列级旗（`CrossCoreSetFlag` / `CrossCoreWaitFlag` +
  `FAG950::SYNC_MODE`）；AIV→AIC 的"dS/P 已落 L1"改由 **GM 计数信箱**承担
  （`fab::MbPost` / `fab::MbRead` / `fab::MbWait2`）—— 背压立住后 AIC-AIV 拉距恒 ≤1，C1/C2 旗不混叠。
- **chunk 末冲水**：dK/dV 在 chunk 内是 L0C 累加，chunk 末把 L0C 原子加进 workspace，下个 chunk 重新起链。
  原子加次数 ∝ chunk 数，比"一个 f 冲一次"多，这是切 chunk 的必要代价。

## 五、任务调度与分核

### 5.1 任务空间

```text
任务 t = (b, n = qHead, ck = chunk, s2o = KV 外层块)

chunkOrder = 0 (chunk 居中):     b → n → [ck] → s2o
chunkOrder = 1 (chunk 最内层):   b → n → s2o → [ck]
内层: s1o ∈ [cb, ce)             (causal 下 s1o < s2o 的块整块跳过)
```

- `cb / ce` 由 `FABTiling::ChunkRange` 给出；`chunkW = FAB_CHUNK_W_DEFAULT`（=64），
  H>128 时整关（1 个 f = 1 个任务，与切 chunk 前逐位一致）。
- 空任务（`cb >= ce`，causal 高位 chunk）在 kernel 里直接跳过。
- 为什么切 chunk：单个 f 的权重（该 f 的 s1o 块数）本身就是 2.5% 量级的派发单位，28 核均摊后每核
  f 数取整会带来 4~5% 的量化失衡；切到 W=64 后派发粒度同比例缩小，每核块数 max/avg 从 1.045 降到 1.004。

### 5.2 chunkOrder 选择表（Constraint：这是 L2 形态开关，不是性能细节）

| mask | qHeads | chunkOrder | 理由 |
|---|---|---|---|
| full（`FAB_NO_MASK`） | 任意 | 0（chunk 居中） | 步进窗口 = 同一 chunk、相邻 s2o，与切 chunk 前的 L2 形态同构；换成最内层会与 coreNum 共振，块数重新失衡 |
| causal（`FAB_BAND_LEFT_UP_CAUSAL`） | **1** | 1（chunk 最内层） | 步进窗口 = 同一 s2o 的 nCh 个 chunk + 相邻 s2o，相邻核共享同一段 Q，L2 命中回到切 chunk 前 |
| causal | **>1** | **0（居中）** | 例外：qh16 causal 换最内层后 103.5 → 176.3 ms（**+70%**）—— 多头 Q 本体大，最内层把 28 核的 Q 窗口按 chunk 拉开 ±64 块，L2 放不下 |

causal 若用居中，28 核的 Q 扫描位置彼此散开、L2 互相打穿（+2.97%）。判据落在 `ChunkOrderFor`，
host 写进 `mc.chunkOrder`，device 的 `DecodeTask` 只读这一位 —— 两侧必须同序。
`chunkW <= 0` 时两种序退化到同一 f 空间，恒返回 0。

### 5.3 权重与分核

- **权重 = 本 chunk 的 s1o 块数**（线性，`ce - cb`）。面积权（causal 三角）已证否：
  全面回退（row0 +45% / r1 +77% / c39 +60%），实现已移除。
- **分核 = min-max 连续切**：二分最大核负载 `wLo`（贪心计数得段数，取"段数 ≤ coreNum"的最小界），
  每段至少 2 个任务。单块核的 AIC 完成 1 块就退出实例，与配对 AIV 的生命周期失配，所以这条下限是硬约束。
- **派发二选一**（`mc.flatStride`）：连续区间 vs 步进（核 k 处理 t = k, k+coreNum, …）。
  选择器用线性权**预演两种派法**的每核负载，取最大核负载低者；裕度 δ = 1%·(总权/coreNum) 偏向步进
  （步进有块数模型看不见的 L2 共享：同窗的核读同一批 Q/dO/lse）。
- **掉核否决**：连续切只切出 < coreNum 段时（causal 小尺寸常见），强制回退步进，避免"工作量减半 ×
  核数减半"反而更慢（causal d64 +66% / d192 +116%）。
- **禁区**：qh ≥ 8 一律步进，禁止连续切（qh8 full −11.6%、qh16 causal −23%）：连续切把 28 核摊到
  不同 (b, n) 和不同 Q 扫描位置，28 条 Q 流打穿 L2。选择器只对 qh == 1 启用。
- 派发方式只在 host 内部按负载预测选择（连续切分或步进），不提供运行时环境变量开关。

### 5.4 单核与空输入回退

- 任务数 0：`coreNum = 2`，两个复合体都是空区间，空跑返回。
- `coreNum == 1`：改成 `coreNum = 2` 的"复合体 0 空 + 复合体 1 全量"形态（blockDim=2）。
  原因：0 工作 + 1 空闲的复合体组合在出场链上会挂死；复合体全忙或反向空转都正常。
- 任务数 < 2·coreNum 时直接减核，保证每核 ≥ 2 块。

## 六、MASK 与 GQA

causal 三角由 device 块内生成，不读 GM、不跨块保存。每块的列分类是三态：

| 分类 | 判定 | 处理 |
|---|---|---|
| 全有效 | 块内所有列都 ≤ 行下界 | 不生成 mask，零开销 |
| 全遮蔽 | 块的列全部 > 行下界 | **整块跳过**（连 MM 都不发） |
| 边界 | 其余 | 只对无效列写 mask 值（`maskMinValue`） |

GQA：dQ 按 qHead 展开写 workspace；**dK/dV 按 kvHead 单份写 workspace，多 qHead 的部分和由主核
`SetAtomicAdd<float>` 完成，Post 不做 GQA 归约**。workspace 与 Post 读带宽都省 gqa 倍（qh16 时
dK/dV 只有 per-qHead 方案的 1/16）。`headSizeGroup` 字段（小 head 让 dK/dV 常驻 L0C）已定义但
**未启用**。

## 七、归约与 Post

### 7.1 merged Post

主核出场链 `ExitChain`：AIC 发一轮出场信箱 → AIV 轮询到后 `DataSyncBarrier` + 全核
`SyncAll<false>()`（全核栅栏）→ **AIV 就地调用 `FA950Post6AImpl`**。并行度 = 2 × AIC 数
（`aivCore*2 + sub`），与主核共享 `Arch::Resource` 池（**严禁重复 InitBuffer**）。独立 Post kernel
的形态仍保留（函数注释里写明"独立 kernel 传新建池"），但当前走 merged：省一次 launch，也省掉整个
fp32 workspace 的重读窗口；Post 只占总时长的一成量级，独立化的收益上限 <1%。

### 7.2 三段语义

| 段 | 读 | 写 | scale |
|---|---|---|---|
| dQ | `wsDQ[paddedQ][n]` fp32 | `dq[origQ][n]`（按原始 cu 回映） | **× scale** |
| dK | `wsDK[paddedKv][kvh]`；确定性模式下按 `partOff` 以 core 号升序把各核 slab 相加 | `dk[origKv][kvh]` | **× scale（求和之后乘）** |
| dV | `wsDV[paddedKv][kvh]` | `dv[origKv][kvh]` | **不乘** |

workspace 布局由 `FABTiling::GetWorkspaceLayout` 给出，`FAB_GM_ALIGN`（512B）对齐：
`dq = totalQ·qHeads·H·4`，`dk = dv = totalKv·kvHeads·H·4`。Post 的 UB 按 headSize 分块：
H≤192 一次 128 行，H=256 降为 64 行（否则 UB 溢出）。

### 7.3 【负结果】fixpipe 随路量化

旧版设计文档在 §七 末尾写"后续优化考虑 fixpipe 随路量化，避免额外的 cast"。**已试并证否，不要再试**：

- 做法：把 scale 折进 dS，workspace 直出终值，Post 删掉 Muls。
- 后果：scale（2⁻³ ~ 2⁻⁴）把近零密集的 dS 推进 **fp16 次正规区（< 2⁻¹⁴）**，相对量化误差爆炸 ——
  64K 长序族的相对误差 **1.35~1.55**、dk 的小序列族 **2.0~17.6**；bf16 指数域宽，免疫（=1.000）。
- 结论：**scale 一律留到 Post，在 fp32 部分和上乘**。dK 的 scale 还必须在**求和之后**乘：先乘后加会让
  每份部分和各自截断。

## 八、确定性

`--deterministic` 打开（`info.deterministic` → `FABTiling::GetDetTiling`），默认关；关闭时逐位走
旧 tiling 路径。三条机制：

1. **dQ：任务亲和单写者** —— 同一 `(b, qHead, 行段)` 的所有块绑到同一核，块内按程序序原子加，
   结果与到达序无关。
2. **dK/dV：per-core partial slab** —— `BuildDetKvPart` 给每核每 batch 一段 slab，
   `partOff[coreNum][batch+1]` 记行偏移；Post 按 **core 号升序**把 slab 相加（顺序只由 k 决定）。
   `detDkv` 随 `--deterministic` 固定开启。
3. **wsDQ 同样确定** —— 同 1。

三条铁律（改任务序 / 分核前必读）：

- causal 的行段必须先搬到**绝对网格** `[ck·W, (ck+1)·W) ∩ [s2o, S1o)`（`ChunkRange` 的 `align` 分支），
  否则 `(ck, s2o)` 与 `(ck−1, s2o+W)` 会在同一批行上重叠，单写者不成立。
- dK/dV 的写者是 gqa × nCh 而不是 gqa，所以**只能**用 per-core partial，不能按 head 分组归约。
- TLA 的 `GetTile` 按 `originShape()` 裁剪；确定性把行号放大时必须同步放大 originShape，否则 kernel 挂死。

代价：5 个门禁 shape × 20 连发，dq / dk / dV / ws_dq 各 1 个 sha256、**100/100** 一致；耗时
**1.02× ~ 1.44×**，额外显存 +60 ~ +857 MiB。

## 九、验证口径

1. **功能**：验收网格的 1870 个形态按 L0 / L1 / L2 三级判定（L2 = 与 golden 的精度比对，
   L1 / L0 = 结构与一致性）。当前状态：**half 1868/1870 PASS**（2 例为已知的确定性数值
   边缘，数值与基线一致）；**bf16 同口径仍在跑**，未完成。结果由合并前的构建产出，该构建
   与最终提交的逐位对拍见 §九.2。
2. **逐位一致（本仓库的硬门禁）**：三个门禁用例各连发 2~3 次，`--deterministic` 下
   dq / dk / dv 的 sha256 必须每次相同；覆盖 d64/qh8/causal、d128/qh8/causal、
   d64/qh16/full 三种形态。具体哈希随输入与环境而定，不作为固定值写入仓库。另：验收结果
   所用的合并前构建与最终提交，在同一组 101 发单例（risk 4×20 + anchors 7×3，一例一进程，
   `--deterministic`）上 dQ/dK/dV 的 MD5 逐例相同（101/101）。

3. **性能口径**：

   ```text
   FLOPS    = 10 · Σ_b(L_b²) · H · d · [causal ? 0.5 : 1]
   MFU_npu  = FLOPS / (t_npu  · 378e12)      t_npu  = PreD + PreLse + 主核（三段和）
   MFU_b200 = FLOPS / (t_b200 · 2250e12)
   ratio    = 5.945 · t_b200 / t_npu   ≡   MFU_npu / MFU_b200
   ```

   5.945 是两卡的 fp16 稠密峰值比（2250 / ≈378.6 TFLOPS；由 36 个目标点反解的中值 5.9444）。
   ratio 与耗时、与 FLOPs 都无关，纯粹是两边 MFU 的比：判据 ratio ≥ 0.8 等价于"950PR 的 MFU
   不低于 B200 的 80%"。
4. **工程门禁**：`bash scripts/build.sh 105_ascend950_fmha_backward -DCATLASS_ARCH=3510` rc=0；
   `clang-format 18.1.8 --dry-run --Werror` 对本样例新增文件 rc=0；改动文件 codecmp
   （去注释/空白后比 token）逻辑零改动。

## 十、与 `experimental/attention/fag_tla` 的关系

仓库里另有一份 FAG（FlashAttention backward）实现 `experimental/attention/fag_tla/`（已随 `master` 合入）。
两者算同一个算子，但面向不同芯片、切法不同，**不合并、各自独立维护**。逐项关系如下。

| 维度 | `experimental/attention/fag_tla/` | 本实现 `examples/105_ascend950_fmha_backward/` |
|---|---|---|
| 目标 arch | Atlas A2，`CATLASS_ARCH=2201` | Ascend950，`CATLASS_ARCH=3510` |
| 编译期关系 | `include/catlass/gemm/block/block_mmad.hpp` 的 `CATLASS_ARCH == 2201` 段，include `block_mmad_fag_sdp.hpp` / `block_mmad_fag_dqkv.hpp`；dispatch policy 为 `MmadAtlasA2FagSdp` / `MmadAtlasA2FagdQKV`（`include/catlass/gemm/dispatch_policy.hpp`） | 同一 `block_mmad.hpp` 的 `CATLASS_ARCH == 3510` 段，include 6 个 `block_mmad_fag_*_ascend950.hpp`；dispatch policy 为 `MmadFAGQK950` / `MmadFAGPV950` / `MmadFAGDQ950` / `MmadFAGKV950` |
| causal mask | 不支持：`fag_main.cpp` 里 `maskType` 恒为 0，`fag_tiling.cpp` 的 `LEFT_UP_CAUSAL` tiling 分支因此不可达 | 支持 none / causal（左上对齐，`FAB_BAND_LEFT_UP_CAUSAL`） |
| 确定性 | 编译期唯一路径：`fag_main.cpp` 里 `IS_DTM = 1`，样例没有关闭入口 | 运行时开关 `--deterministic`，默认关；代价与覆盖见 §八 |
| D_qk ≠ D_v | 支持：`qkHeadDim` 与 `vHeadDim` 是两个独立参数 | 不支持：只有单一 `headSize`（Q/K 与 V 共用同一维度，`qkHeadDim` 与 `vHeadDim` 未区分） |
| 构建 | `experimental/attention/fag_tla/CMakeLists.txt` 存在，但没有被任何上层 `CMakeLists.txt` 通过 `add_subdirectory` 引入；独立编译需按它的 README 把目录复制到 `examples/` 并加入 `EXAMPLE_ATLASA2` 白名单。`tests/optest/kernels/87_fag_tla/CMakeLists.txt` 有 `NPU_ARCH_LIST 2201` 的 prebuilt 测试目标，但那是 optest 接入，不是 `examples/` 标准构建 | 由 `examples/CMakeLists.txt` 直接注册，走 `scripts/build.sh` 标准构建 |
| 切法 | 2 类 block、3 个实例：`BlockMmadFagSdp`（S 与 dP 复用）+ `BlockMmadFAG` ×2（dQ / dK+dV）；复杂度主要在 epilogue，6 个 `block_epilogue_fag_*.hpp` | 4 个专用 block：`BlockMmadFAGQK950` / `BlockMmadFAGPV950` / `BlockMmadFAGDQ950` / `BlockMmadFAGKV950`，另有 H64 分步调度器与事件表，6 个组件分别在 `block_mmad_fag_{qk,qk_sched,pv,kv,dq}_ascend950.hpp` 与 `fag_ascend950_events.hpp` 中；复杂度在 block + kernel |

结论：

- **语义重复**：两者都计算 (dQ, dK, dV) = FAG(dO, Q, K, V, O, LSE, cu_seqlens)，输入输出语义一致；
- **arch 互斥**：2201 与 3510 两个编译期分支互斥，同一构建不会同时编入两族 block；
- **能力互补**：它多 `D_qk ≠ D_v`（唯一强于本实现的点），本实现多 causal mask 与运行时确定性开关；
- **不合并**：两份实现面向两条芯片线，语义重复但 arch 互斥、能力互补，各自独立演进。

## 十一、同步与依赖清单

出现"这个门能不能删 / 能不能换个写法"的问题时先看这张表，再看原位注释。表里把同步点分成两类：
**真依赖**（写者给出显式凭据，读者等凭据）与**排空门**（`PipeBarrier<PIPE_ALL>`，等队列空；
位置必须覆盖它要保护的全部搬运，否则退化成固定延时）。排空门共三道，全部位于 QK 的 L1→L0
装载之后、mmad 之前：H>128 与 H≤128 共用 `block_mmad_fag_qk_ascend950.hpp` 的 `BlockMmadFAGQK950`
同一条门，H64 在同一头文件的 `BlockMmadFAGQKSched950` MM2 分步调度器内。

| 同步点 | 现状 | 为什么不能换成别的写法 |
|---|---|---|
| **出场门**（`ExitChain`） | AIC 与 AIV 两侧各一次 `SyncAll<false>()`（AIC+AIV 全核栅栏） | `MbPost` 只是"到达"，是标量写，与 FixPipe 的 GM 原子加无保序；`SyncAll<true>` 只栅 AIV，盖不住 AIC 侧在途的 FixPipe。实测只有全核栅栏能关掉"标记已到、数据未落"的窗口（删掉即 0/20，恢复 20/20） |
| **dp 单缓冲（H≤128）** | AIV 在 `V3` 之后用 `V_S` 事件把"读毕 dp"变成标量可见，随后发 `CC_V3D` 跨核旗；AIC 写下一块 dp 前在 `DpGate` 里等 `CC_V3D` 及其孪生（`16+id`，硬件孪生路由），严格 1:1 配对 | 不用 GM 信箱：信箱是同一条边的慢速副本，不提供额外的序；删掉信箱后 1738/1738 全过，d64 约 -5%。只排空、只加单管屏障、`V_MTE3`/`S_MTE3` 事件对都实测无效；AIC 会赶在 V3 读毕前覆写 dp。H>128 的 dp 是双槽，由块顶 `mbV` 距-2 门保护，不需要这条 |
| **qk 的 L1->L0 段（H>128）** | `block_mmad_fag_qk_ascend950.hpp`：`if (kIdx == 0) PipeBarrier<PIPE_ALL>()`，位于 `copyL1ToL0B` 之后、`SetFlag<MTE1_M>` 之前（`kIdx == 1` 不加门：每块 `kIdx == 0` 的排空已覆盖跨块 L0A hazard，多加只多一次全排空） | 结构性顺序门：64 条编译期 nop 直接 FAIL（507015 ECC），256 / 1024 条挂死 ⇒ 不是时间垫。但把固定延时放大到约 10 倍也能过 ⇒ 属"超长窗口"的顺序 hazard，不是"任何延时都不行" |
| **qk 的 L1->L0 段（H≤128）** | 同文件、同一条门：`kLoops == 1` ⇒ `kIdx` 恒 0，`static_assert` 钉住该前提 | 延迟类 hazard：约 192 条 nop 起即可替代。自适应排空（等队列空）比任何固定延时都安全——拷贝慢就多等，不会欠等 |
| **H64 调度器内部**（`block_mmad_fag_qk_sched_ascend950.hpp` 的 `BlockMmadFAGQKSched950`） | 同一位置的 `PipeBarrier<PIPE_ALL>`（`LoadB` 内 `copyL1ToL0B` 之后） | 延迟类 hazard：约 192 条 nop 起可替代。删掉时 H64 批量 0/80（90s 超时）、c168 / c42 挂死 |
| **c1 旗**（MM1 的 dp 就绪） | `CrossCoreSetFlag<PIPE_FIX>`（+ 孪生 `16+id`，AIV 双 sub 各取其一） | 旗本来就从 FIX 队列出发、排在 MM1 的 FixPipe 之后退休 ⇒ 旗到即 dp 落地，**不需要**额外垫层；改成 `PIPE_S` 发旗立刻复现 dq/dk 错数 |

三条判据：

1. 真依赖的共同点是"读者等的是凭据"（事件 / 跨核旗 / 全核栅栏），删掉它必然出错。
2. 排空门等的是"队列空"，所以位置必须在它要覆盖的**全部**搬运之后。放在两条 copy 之间时，
   `PIPE_ALL` 只能排空第一条，第二条还没发出 ⇒ 保护来自耗时而非顺序（实测：原位需 6.4 倍于
   屏障自身耗时的固定延时才能替代）。挪到两条 copy 之后，排空必然覆盖两条 ⇒ 等的是“队列空”而不是
   “时间到”；拷贝慢就多等，不会欠等。
3. nop 对照只用来判定某道门的性质，不是生产写法；同一道门在不同 head 上可以是不同类别
   （H>128 结构性、H≤128 与 H64 延迟类），所以"某处能换 nop"不能外推到别处。

> **Constraint**：任何改动**发射节奏**的修改（增删搬运、改 tile 尺寸、改 dma 数量）之后，必须重跑 nop 对照。
> c192 的失败模式曾在两次构建间 ECC / 挂死双稳 —— 那道门就站在"刚好承重"的边界上。

> 注：dp WAR 早期走 GM 信箱（`mbV3`），op-timeout 的 PC 会显示部分 AIC 停在信箱等待；该信箱
> 已删除，这条诊断入口不再存在，排查 dp WAR 改看 `CC_V3D` 的跨核等待。

> 注：设计早期 ExitChain 用的是 `SyncAll<true>()`（仅 AIV），后发现盖不住 AIC 侧在途的 FixPipe，
> 已改为全核栅栏 `SyncAll<false>()`（§一、§7.1、§十一 已同步）。
