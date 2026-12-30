# `tla_dist` End-to-End Tests

This directory tests CATLASS Python distributed communication APIs on real Ascend 950 devices. Each case compiles a TLA kernel, initializes SHMEM, launches it with `torchrun`, and compares every rank with an exact CPU reference. No device operation or SHMEM call is mocked.

## Test files

| File | Coverage | Ranks | Main options |
| --- | --- | --- | --- |
| `tla_dist_blocking_copy.py` | Blocking GET/PUT over MTE, UDMA, and RDMA. | 2 or more | `--transport`, `--case`, `--list` |
| `tla_dist_mte.py` | MTE GM<->GM, GM<->UB, UB<->GM, peer views, atomic ADD, BF16, and remote stores. | 2 or more | `--case`, `--list` |
| `tla_dist_network.py` | UDMA/RDMA QPs, batch submission, credits, ordering, offsets, and boundary cases. | 2 or more | `--transport`, `--case`, `--list` |
| `tla_dist_typed.py` | NBI GET/PUT for 12 element types. | 2 or more | `--transport` |
| `tla_dist_sync.py` | Signal operations, waits, sync, sync_all, barrier, and barrier_all. | Exactly 2 | `--case` |
| `tla_dist_simt.py` | Scalar, thread, warp, and block SIMT access with MTE or UDMA. | Exactly 2 | `--engine mte` or `--engine udma` |
| `tla_dist_pe.py` | WORLD and team PE queries in AIV, MIX, scalar, and SIMT paths. | Exactly 4 | None |
| `tla_dist_runtime.py` | Shared SHMEM initialization, compilation, launch, synchronization, and checking utilities. | Not standalone | Imported by other tests |

The tests are under `python/tla_dsl/tests/end_to_end/tla_dist`. Ordinary `pytest` skips this directory. Use `torchrun` for device execution.

## Build and environment

See [`python/tla_dsl/README.md`](../../../README.md) for CATLASS Python requirements. Prepare compatible CANN, PyTorch, `torch_npu`, and SHMEM Python bindings. Distributed compilation also needs an available AscendNPU-IR source and install tree.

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

If AscendNPU-IR is not in the default location, set `CATLASS_DSL_ASCENDNPU_IR_ROOT` and `CATLASS_DSL_ASCENDNPU_IR_INSTALL_DIR` before running `build.sh`.

### Ascend 950PR RDMA setup

The following setup follows the SHMEM [`rdma_demo` environment requirements](https://gitcode.com/cann/shmem/blob/master/examples/rdma_demo/README.md).

When `--transport rdma` is used on Ascend 950PR, check the RDMA device first:

```bash
# XSCALE
ibv_devinfo | grep xscale

# HNS_1825
ibv_devinfo | grep hrn
```

For HNS_1825, verify that the switch port bridge is enabled when the two endpoints communicate through the same port. Without it, RDMA traffic may not work correctly.

Before running an RDMA case, set `IBV_EXTEND_DRIVERS` to the full path of the Verbs provider library supplied by the NIC driver:

```bash
# XSCALE
export IBV_EXTEND_DRIVERS=/path/to/libxscale_nda.so

# HNS_1825
export IBV_EXTEND_DRIVERS=/path/to/libhrn5-rdmav34.so
```

The two `.so` files are installed by the NIC driver packages. They are not built by CATLASS or SHMEM. Find the installed path with:

```bash
find / -name "libxscale_nda.so" 2>/dev/null
find / -name "libhrn5-rdmav34.so" 2>/dev/null
```

`IBV_EXTEND_DRIVERS` is a `libibverbs` variable for loading a provider plugin outside the default search path. It is separate from the SHMEM library path. If the SHMEM libraries are not in the system search path, set that path too:

```bash
export SHMEM_ROOT=/path/to/shmem
export LD_LIBRARY_PATH="$SHMEM_ROOT/build/lib:${LD_LIBRARY_PATH:-}"
```

Keep these settings consistent in the shell that launches every rank.

## Single-host commands

Select two cards connected by the target communication link. Run from:

```bash
cd "$CATLASS_ROOT/python/tla_dsl/tests/end_to_end/tla_dist"
export ASCEND_RT_VISIBLE_DEVICES=0,1
```

### Blocking copy

```bash
torchrun --standalone --nproc-per-node=2 \
  tla_dist_blocking_copy.py --transport mte
torchrun --standalone --nproc-per-node=2 \
  tla_dist_blocking_copy.py --transport udma
torchrun --standalone --nproc-per-node=2 \
  tla_dist_blocking_copy.py --transport rdma
```

List or filter cases first:

```bash
python tla_dist_blocking_copy.py --list --transport mte
torchrun --standalone --nproc-per-node=2 \
  tla_dist_blocking_copy.py --transport udma --case put
```

### MTE cases

```bash
torchrun --standalone --nproc-per-node=2 tla_dist_mte.py
python tla_dist_mte.py --list
torchrun --standalone --nproc-per-node=2 \
  tla_dist_mte.py --case gm-to-gm/atomic-add/get
```

This file uses MTE only, and `run_cases` defaults to the `mte` transport.

### UDMA/RDMA network cases

```bash
torchrun --standalone --nproc-per-node=2 \
  tla_dist_network.py --transport udma
torchrun --standalone --nproc-per-node=2 \
  tla_dist_network.py --transport rdma
```

Typical filters:

```bash
python tla_dist_network.py --transport udma --list
torchrun --standalone --nproc-per-node=2 \
  tla_dist_network.py --transport udma --case multi-qp
torchrun --standalone --nproc-per-node=2 \
  tla_dist_network.py --transport rdma --case batch-one-quiet
```

The network tests configure two QPs and verify QP reuse, multi-QP submission, batch submission, queue credit, data ordering, UB offsets, empty transfers, and repeated `quiet` calls.

### Multi-dtype NBI copy

```bash
torchrun --standalone --nproc-per-node=2 \
  tla_dist_typed.py --transport mte
torchrun --standalone --nproc-per-node=2 \
  tla_dist_typed.py --transport udma
torchrun --standalone --nproc-per-node=2 \
  tla_dist_typed.py --transport rdma
```

Each transport runs Float16, BFloat16, Float32, Float64, and signed/unsigned 8/16/32/64-bit integer types for both GET and PUT.

### Signal and collective synchronization

```bash
torchrun --standalone --nproc-per-node=2 tla_dist_sync.py
```

Run an individual case:

```bash
torchrun --standalone --nproc-per-node=2 \
  tla_dist_sync.py --case sync_auto
torchrun --standalone --nproc-per-node=2 \
  tla_dist_sync.py --case sync_mte
torchrun --standalone --nproc-per-node=2 \
  tla_dist_sync.py --case signal_wait
```

Available cases are `wait`, `wait_op`, `signal_wait`, `sync_auto`, and `sync_mte`.

### SIMT remote access

```bash
torchrun --standalone --nproc-per-node=2 \
  tla_dist_simt.py --engine mte
torchrun --standalone --nproc-per-node=2 \
  tla_dist_simt.py --engine udma
```

MTE covers thread, warp, and block blocking and NBI access, UB round trips, and scalar `p/g`. UDMA covers warp/block NBI, multiple QPs, and `quiet_block`. This test has no RDMA branch.

### PE queries

This test requires four ranks and checks WORLD, the INVALID team, and a strided team consisting of WORLD ranks 1 and 3:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
torchrun --standalone --nproc-per-node=4 tla_dist_pe.py
```

## Multi-host commands

The tests broadcast an SHMEM UniqueId through the Gloo process group. Replace `--standalone` with normal multi-host `torchrun` arguments. Use the same `MASTER_ADDR`, `MASTER_PORT`, `--nnodes`, and `--nproc-per-node` on both hosts, with node ranks 0 and 1:

```bash
export MASTER_ADDR=<node-0-address>
export MASTER_PORT=29500

torchrun --nnodes=2 --nproc-per-node=16 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tla_dist_network.py --transport rdma
```

RDMA also requires a matching SHMEM backend, configured device links, and reachable network ports on both hosts. UDMA requires device UDMA support and a usable local topology. The tests use the UniqueId path in `tla_dist_runtime.py`, rather than an HCCL root-info file.

## Results and troubleshooting

- Rank 0 prints `RUN`, `PASS`, and the final pass count. Compilation, execution, or numerical errors from any rank are gathered through Gloo and fail all ranks.
- The runtime helper synchronizes devices and SHMEM before launch and before releasing symmetric tensors.
- `--list` enumerates cases without initializing SHMEM or an NPU.
- For RDMA initialization failures, check the SHMEM backend, RDMA links, and multi-host ports.
- For UDMA failures, check UDMA support, QP configuration, and device topology.
- `No module named 'shmem'` means that the active Python environment does not expose a matching SHMEM Python binding.
