# TorchNPU Graph Example

[中文](README.md)

## Description

[npu_graph.py](npu_graph.py) demonstrates TorchNPU Graph with three dependent CATLASS SIMD operators. `x` is the input, and `center`, `scale`, and `bias` are its parameters. All four are `float32` tensors of the same shape. The operators run in order:

| Step | Operator | Result written |
| --- | --- | --- |
| 1 | Elementwise subtraction | `centered = x - center` |
| 2 | Elementwise multiplication | `scaled = centered * scale` |
| 3 | Elementwise addition | `out = scaled + bias` |

Both `centered` and `scaled` stay on the NPU and feed the next operator. The example supplies the parameters rather than computing input statistics. The eager path launches the three operators individually from Python. The graph path captures those same launches on one NPU stream and runs the entire chain with one `graph.replay()` call. The example does not fuse the operators; replay still runs all three.

## Usage

Supported products: Ascend 950PR and Ascend 950DT series products. Follow the [CATLASS Python Quick Start](../../../../../python/tla_dsl/docs/en/quick_start.md) to set up the environment, then run from the repository root:

```bash
python examples/python/tla_dsl/dsl_tutorials/npu_graph/npu_graph.py --device 0 --shape 16 32
```

`--shape` defaults to `128` and accepts space-separated positive integers, with up to 8192 elements in total. One group runs the entire three-operator chain. The program checks both intermediate results and the final output, then prints three timings:

- `Eager`: steady-state time per group when launching the three operators individually.
- `Graph first run`: graph construction plus first replay, excluding CATLASS JIT compilation before capture. This includes any first-use loading that occurs during capture.
- `Graph replay`: steady-state time per group when reusing the captured graph, with the `Eager / replay` ratio.

The example captures the first launch without an eager run first. After timing, it copies `x + 8` and then `x - 4` into the captured input buffer with `x.copy_()`. It replays the same graph and checks the new results after each copy, without replacing the buffer or recapturing. The copies and checks are untimed. `--warmup` controls only the number of untimed runs before steady-state measurements and can be set to `0`.

## Capture Existing Operators

The snippet follows the [official TorchNPU capture and replay test](https://github.com/Ascend/pytorch/blob/0b483ce8dfd62a8014013be6f2ec7bd61031dc18/test/npu/test_aclgraph_multi_stream.py#L129-L191): capture once, then update the original input buffer with `copy_()` before each replay. It replaces the test workload with three CATLASS operators on one stream and does not import the example.

Select the NPU device, allocate and bind the input, intermediate, and output buffers, and finish `tla.compile()`. `subtract`, `multiply`, and `add` are the compiled kernels, and `tla_*` are the bound tensors. `static_x` is the original input bound to `tla_x`; `batches` supplies inputs of the same shape and data type.

```python
from torch_npu import npu


def launch():
    subtract(tla_x, tla_center, tla_centered, block_num=1)
    multiply(tla_centered, tla_scale, tla_scaled, block_num=1)
    add(tla_scaled, tla_bias, tla_out, block_num=1)


npu.synchronize()
stream = npu.Stream()
graph = npu.NPUGraph()
with npu.graph(graph, stream=stream):
    launch()

for batch in batches:
    with npu.stream(stream):
        static_x.copy_(batch)
        graph.replay()
    stream.synchronize()
    # Read the current results before the next batch overwrites the output.
```

The `npu.synchronize()` before capture waits for input preparation; it does not run the operator chain. Only submit launches inside the capture region. Compile kernels, explicitly allocate device buffers, read results back to the host, and synchronize outside that region. The three operators run in order on the same stream without host synchronization between them.

### Constraints

- This example demonstrates fixed-shape replay only. Keep the operator sequence, tensor shapes, and data types fixed, retain the compiled artifacts and captured buffers, and update only the input values in place. The example does not cover dynamic parameter updates.
- **CATLASS kernels that use `tla.print()` do not support `NPUGraph` mode.** The print path calls `acl.rt.synchronize_stream()` separately after each launch to wait for and read debug output. This synchronization cannot run during capture. Use eager execution for debug printing and remove the print calls before switching to graph mode.
