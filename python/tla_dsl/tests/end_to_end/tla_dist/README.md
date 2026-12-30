# tla_dist 端到端测试

本目录测试 CATLASS Python 的分布式通信接口。每个用例都会编译真实的 TLA kernel，初始化 SHMEM，在 Ascend 950 设备上执行，并在每个 rank 上与 CPU 参考结果做精确比较。测试不使用 mock。

## 测试文件

| 文件 | 测试内容 | 进程规模 | 关键参数 |
| --- | --- | --- | --- |
| `tla_dist_blocking_copy.py` | 阻塞式 GET/PUT，覆盖 MTE、UDMA、RDMA。 | 2 个或更多 rank | `--transport`、`--case`、`--list` |
| `tla_dist_mte.py` | MTE GM<->GM、GM<->UB、UB<->GM、peer view、原子 ADD、BF16 和远端标量写。 | 2 个或更多 rank | `--case`、`--list` |
| `tla_dist_network.py` | UDMA/RDMA 的 QP、多轮提交、批量提交、credit、ordering、偏移和边界用例。 | 2 个或更多 rank | `--transport`、`--case`、`--list` |
| `tla_dist_typed.py` | 12 种 dtype 的 NBI GET/PUT。 | 2 个或更多 rank | 必须传 `--transport` |
| `tla_dist_sync.py` | `signal_op`、`signal_wait`、`wait_op`、`wait`，以及 `sync`、`sync_all`、`barrier`、`barrier_all`。 | 恰好 2 个 rank | `--case` |
| `tla_dist_simt.py` | 标量、thread、warp、block 的 SIMT 访问，以及 MTE/UDMA NBI。 | 恰好 2 个 rank | `--engine mte` 或 `--engine udma` |
| `tla_dist_pe.py` | WORLD 和 team 的 PE 查询，覆盖 AIV、MIX、scalar 和 SIMT。 | 恰好 4 个 rank | 无 |
| `tla_dist_runtime.py` | 多 rank SHMEM 初始化、编译、启动、同步和结果校验工具。 | 不单独运行 | 由其他测试导入 |

所有端到端测试都位于 `python/tla_dsl/tests/end_to_end/tla_dist`。普通 `pytest` 会跳过该目录，必须使用 `torchrun` 启动。

## 环境与编译

CATLASS Python 的软件要求见 [`python/tla_dsl/README.md`](../../../README.md)。运行前需要准备匹配版本的 CANN、PyTorch、`torch_npu` 和 SHMEM Python binding。分布式编译需要 AscendNPU-IR 的可用源码和安装产物。

在 CATLASS 仓库根目录执行：

```bash
export CATLASS_ROOT=/path/to/catlass
source /path/to/cann/set_env.sh

cd "$CATLASS_ROOT/python/tla_dsl"
export CATLASS_DSL_SHMEM_ROOT="$PWD/3rdparty/shmem"
bash build.sh --enable-dist

export PYTHONPATH="$CATLASS_ROOT/python/tla_dsl${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

python - <<'PY'
import torch
import torch_npu
import shmem
from catlass import tla, tla_dist
print("torch:", torch.__version__)
print("torch_npu:", torch_npu.__version__)
print("tla_dist import: OK")
PY
```

`build.sh --enable-dist` 会构建 CATLASS Python 的分布式编译扩展。若 AscendNPU-IR 没有安装到默认位置，先设置 `CATLASS_DSL_ASCENDNPU_IR_ROOT` 和 `CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR`，再执行上述命令。

### Ascend 950PR RDMA 配置

以下配置与 SHMEM 的 [`rdma_demo` 环境要求](https://gitcode.com/cann/shmem/blob/master/examples/rdma_demo/README.md) 保持一致。

使用 `--transport rdma` 时，Ascend 950PR 平台需要先确认 RDMA 网卡：

```bash
# XSCALE
ibv_devinfo | grep xscale

# HNS_1825
ibv_devinfo | grep hrn
```

HNS_1825 网卡同端口通信时，还需要确认交换机端口桥已经开启，否则 RDMA 可能无法正常收发数据。

运行 RDMA 用例前，必须将对应网卡驱动提供的 Verbs provider 动态库完整路径设置到 `IBV_EXTEND_DRIVERS`：

```bash
# XSCALE
export IBV_EXTEND_DRIVERS=/path/to/libxscale_nda.so

# HNS_1825
export IBV_EXTEND_DRIVERS=/path/to/libhrn5-rdmav34.so
```

这两个 `.so` 由网卡驱动安装包提供，不是 CATLASS 或 SHMEM 编译产物。可以使用以下命令查找实际路径：

```bash
find / -name "libxscale_nda.so" 2>/dev/null
find / -name "libhrn5-rdmav34.so" 2>/dev/null
```

`IBV_EXTEND_DRIVERS` 是 `libibverbs` 的环境变量，用于加载不在默认搜索路径中的 provider 插件。它与 SHMEM 动态库路径是两件事。若 SHMEM 动态库不在系统默认搜索路径，还需要按 SHMEM 安装位置设置：

```bash
export SHMEM_ROOT=/path/to/shmem
export LD_LIBRARY_PATH="$SHMEM_ROOT/build/lib:${LD_LIBRARY_PATH:-}"
```

以上配置需要在启动每个 rank 的 shell 中保持一致。

## 单机运行

选择两张有对应通信链路的卡。运行目录为：

```bash
cd "$CATLASS_ROOT/python/tla_dsl/tests/end_to_end/tla_dist"
export ASCEND_RT_VISIBLE_DEVICES=0,1
```

### 阻塞式复制

```bash
torchrun --standalone --nproc-per-node=2 \
  tla_dist_blocking_copy.py --transport mte
torchrun --standalone --nproc-per-node=2 \
  tla_dist_blocking_copy.py --transport udma
torchrun --standalone --nproc-per-node=2 \
  tla_dist_blocking_copy.py --transport rdma
```

先查看或筛选用例：

```bash
python tla_dist_blocking_copy.py --list --transport mte
torchrun --standalone --nproc-per-node=2 \
  tla_dist_blocking_copy.py --transport udma --case put
```

### MTE 用例

```bash
torchrun --standalone --nproc-per-node=2 tla_dist_mte.py
python tla_dist_mte.py --list
torchrun --standalone --nproc-per-node=2 \
  tla_dist_mte.py --case gm-to-gm/atomic-add/get
```

该文件只使用 MTE，`run_cases` 会默认选择 `mte` transport。

### UDMA/RDMA 网络用例

```bash
torchrun --standalone --nproc-per-node=2 \
  tla_dist_network.py --transport udma
torchrun --standalone --nproc-per-node=2 \
  tla_dist_network.py --transport rdma
```

典型筛选：

```bash
python tla_dist_network.py --transport udma --list
torchrun --standalone --nproc-per-node=2 \
  tla_dist_network.py --transport udma --case multi-qp
torchrun --standalone --nproc-per-node=2 \
  tla_dist_network.py --transport rdma --case batch-one-quiet
```

网络测试运行时会配置两个 QP，验证 QP 复用、多 QP、批量提交、队列额度、数据顺序、UB 偏移、空搬运和重复 `quiet`。

### 多 dtype NBI 复制

```bash
torchrun --standalone --nproc-per-node=2 \
  tla_dist_typed.py --transport mte
torchrun --standalone --nproc-per-node=2 \
  tla_dist_typed.py --transport udma
torchrun --standalone --nproc-per-node=2 \
  tla_dist_typed.py --transport rdma
```

每个 transport 会执行 Float16、BFloat16、Float32、Float64，以及 Int/UInt 的 8/16/32/64 位类型，每种类型都执行 GET 和 PUT。

### 信号与集合同步

```bash
torchrun --standalone --nproc-per-node=2 tla_dist_sync.py
```

运行单个 case：

```bash
torchrun --standalone --nproc-per-node=2 \
  tla_dist_sync.py --case sync_auto
torchrun --standalone --nproc-per-node=2 \
  tla_dist_sync.py --case sync_mte
torchrun --standalone --nproc-per-node=2 \
  tla_dist_sync.py --case signal_wait
```

可选 case 为 `wait`、`wait_op`、`signal_wait`、`sync_auto` 和 `sync_mte`。

### SIMT 远程访问

```bash
torchrun --standalone --nproc-per-node=2 \
  tla_dist_simt.py --engine mte
torchrun --standalone --nproc-per-node=2 \
  tla_dist_simt.py --engine udma
```

MTE 覆盖 thread、warp、block 的阻塞和 NBI 访问，以及 UB round trip 和标量 `p/g`。UDMA 覆盖 warp/block NBI、多 QP 和 `quiet_block`。该样例没有 RDMA 分支。

### PE 查询

该测试要求四个 rank，并检查 WORLD、INVALID team 以及 WORLD rank 1 和 3 组成的 strided team：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
torchrun --standalone --nproc-per-node=4 tla_dist_pe.py
```

## 双机运行

这些脚本通过 `torch.distributed` 广播 SHMEM UniqueId。双机运行时将单机的 `--standalone` 替换为标准的多机 `torchrun` 参数，两端使用相同的 `MASTER_ADDR`、`MASTER_PORT`、`--nnodes` 和 `--nproc-per-node`，分别设置 `--node-rank=0` 和 `--node-rank=1`：

```bash
export MASTER_ADDR=<节点0地址>
export MASTER_PORT=29500

torchrun --nnodes=2 --nproc-per-node=16 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tla_dist_network.py --transport rdma
```

双机 RDMA 还要求两端设备使用匹配的 SHMEM RDMA backend，并且网卡、端口和拓扑已经配置完成。UDMA 只能在设备支持 UDMA 且链路可用时运行。测试代码本身不读取 `hccl_rootinfo.json`，通信初始化使用 `tla_dist_runtime.py` 中的 UniqueId 路径。

## 结果与故障定位

- rank 0 打印 `RUN`、`PASS` 和最终通过数量，任意 rank 的编译、执行或精度错误都会通过 Gloo 汇总并让所有 rank 失败。
- 每个测试会在 kernel 执行前后执行设备同步和 SHMEM 全卡 barrier，释放对称 tensor 前会等待所有 rank 完成校验。
- 运行 `--list` 只枚举 case，不初始化 SHMEM 或 NPU，适合先检查筛选条件。
- RDMA 初始化失败时优先检查 SHMEM backend、设备 RDMA 链路和多机端口。
- UDMA 初始化或队列测试失败时优先检查设备 UDMA 支持、QP 数量和本机拓扑。
- 若出现 `No module named 'shmem'`，说明当前 Python 环境没有安装或没有暴露与 CANN/SHMEM 匹配的 Python binding。
