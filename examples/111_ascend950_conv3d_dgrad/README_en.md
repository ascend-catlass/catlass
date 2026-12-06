# Conv3dDgrad Example Readme

## Functionality

- Operator: compute the input gradient `dX` of ordinary convolution from output gradient `dY`, weights `W`, and the forward input shape. `dY` and `dX` use contiguous NCDHW storage; weights use contiguous OIDHW storage. FP16 and BF16 inputs use FP32 accumulation and device-side conversion to the output dtype. Only the input gradient is computed; weight and bias gradients are excluded.
- Equations:

  $$
  \begin{aligned}
  O_q &= \left\lfloor\frac{I_q+2p_q-d_q(K_q-1)-1}{s_q}\right\rfloor+1, \\
  C_i &= C_{\mathrm{in}}/G,\quad C_o=C_{\mathrm{out}}/G,\quad
  g=\left\lfloor c_i/C_i\right\rfloor, \\
  u_q &= (i_q+p_q-k_qd_q)/s_q, \\
  \mathrm{dX}_{n,c_i,\mathbf{i}}
  &= \sum_{c_o=gC_o}^{(g+1)C_o-1}
     \sum_{\mathbf{k}\in\mathcal{K}}
     W_{c_o,c_i-gC_i,\mathbf{k}}\,
     \mathrm{dY}_{n,c_o,\mathbf{u}}.
  \end{aligned}
  $$

  Here `q` ranges over the spatial axes `D,H,W`; `I_q`, `O_q`, `K_q`, `s_q`, `d_q`, and `p_q` denote input size, forward output size, kernel size, stride, dilation, and symmetric padding. `G` is groups; `C_in` and `C_out` are total channel counts, and `C_i` and `C_o` are channel counts per group. `n` is the batch index; `c_i` and `c_o` are global channel indices. The vectors of spatial input, kernel, and output indices are `i`, `k`, and `u`, with `0 <= k_q < K_q` for every axis in the kernel index set $\mathcal{K}$. A term contributes only when every `u_q` is an integer and `0 <= u_q < O_q`; otherwise its contribution is zero.

- Supported products: Ascend 950PR&950DT series products.

## Example parameters

| Parameter | Attribute | shape | dtype | Description |
| --- | --- | --- | --- | --- |
| `dY` | Input | `(N,Cout,Do,Ho,Wo)` | `fp16` / `bf16` | Forward output gradient; contiguous NCDHW. |
| `W` | Input | `(Cout,Cin/groups,Kd,Kh,Kw)` | `fp16` / `bf16` | Weights; contiguous OIDHW, with group-local input channels. |
| `dX` | Output | `(N,Cin,Di,Hi,Wi)` | `fp16` / `bf16` | Input gradient; contiguous NCDHW. |

All three tensors have the same dtype. The forward input shape is supplied by the positional geometry arguments; no forward input tensor is required.

## Supported inputs

Supported inputs:

- Dimensions, kernel sizes, stride, dilation, and `groups` are positive; padding is nonnegative and every forward output size is positive.
- `Cin % groups == 0` and `Cout % groups == 0`; channel tails are supported.
- The CLI uses symmetric padding on each axis. Transposed convolution is unsupported.
- Every axis parameter and `N`, `Cin`, `Cout`, and `groups` is `<= INT32_MAX`. Input, output, and kernel spatial volumes are each `<= UINT32_MAX`.
- Element counts of `dY`, `W`, and `dX` must each be `<= INT64_MAX / 2`, using integer division, so their two-byte element addressing remains representable.
- `CanImplement` validates geometry and addressing bounds. Packed and Pointwise have additional path constraints listed below; legal requests outside those constraints use Gather. Invalid requests are rejected before launch.

## Code organization

```text
111_ascend950_conv3d_dgrad
├── CMakeLists.txt  # Build target
├── README.md  # Chinese usage guide
├── README_en.md  # English usage guide
├── ascend950_conv3d_dgrad.md  # Layering and dataflow design
├── conv3d_dgrad.cpp  # Static tiling, type assembly, and entry points
└── gen_data.py  # Generate inputs and the CPU FP32 reference
```

## Usage

### Command-line arguments

Run the example with:

```bash
output/bin/111_ascend950_conv3d_dgrad N Cin Di Hi Wi Cout Kd Kh Kw sD sH sW dD dH dW pD pH pW dtype [deviceId] [warmup] [iterations] [groups]
```

| Parameter | Default | Description |
| --- | --- | --- |
| `N` | None | Batch size |
| `Cin / Cout` | None | Input / output channel counts of forward convolution |
| `Di / Hi / Wi` | None | Forward input spatial dimensions |
| `Kd / Kh / Kw` | None | Kernel dimensions |
| `sD / sH / sW` | None | Stride per axis |
| `dD / dH / dW` | None | Dilation per axis |
| `pD / pH / pW` | None | Symmetric padding per axis |
| `dtype` | None | `float16` or `bfloat16` |
| `deviceId` | `0` | Device ID, from 0 to 7 |
| `warmup` | `5` | Warmup calls; zero is allowed |
| `iterations` | `20` | Measured calls; must be positive |
| `groups` | `1` | Number of convolution groups |

Arguments are positional. Supply preceding optional arguments before a later one; `warmup + iterations <= INT32_MAX`. Geometry and `dtype` are required. Slashes in the table group related parameter names; the command supplies each value separately.

Generate data with:

```bash
python3 examples/111_ascend950_conv3d_dgrad/gen_data.py N Cin Di Hi Wi Cout Kd Kh Kw sD sH sW dD dH dW pD pH pW dtype [groups]
```

| Parameter | Default | Description |
| --- | --- | --- |
| `N` | None | Batch size |
| `Cin / Cout` | None | Input / output channel counts of forward convolution |
| `Di / Hi / Wi` | None | Forward input spatial dimensions |
| `Kd / Kh / Kw` | None | Kernel dimensions |
| `sD / sH / sW` | None | Stride per axis |
| `dD / dH / dW` | None | Dilation per axis |
| `pD / pH / pW` | None | Symmetric padding per axis |
| `dtype` | None | `float16` or `bfloat16` |
| `groups` | `1` | Number of convolution groups |

### Execution example

Load the CANN environment and run all commands below from the repository root. Data generation requires CPU PyTorch and NumPy.

1. Compile.

    ```bash
    bash scripts/build.sh 111_ascend950_conv3d_dgrad -DCATLASS_ARCH=3510
    ```

2. Generate data and execute. Each dtype must be generated immediately before its run because both commands use `data/` in the current directory. Generation writes input-dtype `data/dy.bin` and `data/weight.bin`, and CPU FP32 `data/golden.bin` computed from those quantized inputs.

    ```bash
    # FP16
    python3 examples/111_ascend950_conv3d_dgrad/gen_data.py 1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 float16
    output/bin/111_ascend950_conv3d_dgrad 1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 float16 0 5 20
    # BF16
    python3 examples/111_ascend950_conv3d_dgrad/gen_data.py 1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 bfloat16
    output/bin/111_ascend950_conv3d_dgrad 1 16 3 8 8 16 3 3 3 1 1 1 1 1 1 1 1 1 bfloat16 0 5 20
    ```

3. Check the output. Successful numerical comparison prints:

    ```text
    Compare success.
    ```

    Exit code `0` indicates that this run passed the precision check. A numerical mismatch prints `Compare failed.` and returns `1`; invalid arguments or execution errors also return a nonzero code. File sizes and finite values are checked, and the full output is compared with the single reference through `golden::CompareData`. Regenerate data after changing geometry or dtype.

## Additional notes

### Test interface

The optest interface supports before/after padding for each spatial axis. This is separate from the symmetric-padding CLI contract above.

### Shared components and static configuration

- `examples/common/dgrad_operation.hpp`: CLI parsing and Torch dimension mapping selected by `Rank`, shared 2D/3D Tile/Block/Kernel assembly, parameter construction, and `RunPacked`, `RunPointwise`, and `RunGather` flows, launched through the existing `DeviceConv` / `DeviceGemm` adapters.
- `examples/common/dgrad_geometry.hpp`: shared 2D/3D convolution geometry, addressing predicates, workspace layout calculation, and Torch parameter mapping. 2D uses an NCDHW view with unit depth.
- `examples/common/dgrad_example.hpp`: CLI parsing, resource management, data loading, and numerical comparison.
- `include/catlass/conv/`: Kernels schedule cores, Blocks manage on-core pipelines, and Tiles perform transfers and layout conversion. Existing public components and interfaces are unchanged.

Edit the source configuration and recompile. The example neither reads a shape configuration table nor searches for performance configurations at runtime. Optest compiles the same source.

| Mode/configuration | Default | Purpose |
| --- | --- | --- |
| `MODE` | `DgradExample::Mode::Packed` | Packed convolution pipeline |
| `FmapL1` | `Conv2dFmapL1Shape<8, 32, 4>` | Output H/W tile and reduction channel blocks |
| `FilterL1` | `Conv2dFilterL1Shape<128, 4>` | Output channel tile and reduction channel blocks |
| `ConvL0` | `Conv2dL0Shape<256, 128, 64>` | Packed M/N/K tile |
| `GatherTile` | `GemmShape<64, 32, 32>` | Gather spatial rows, output channels, and reduction chunk |
| `GemmL1` / `GemmL0` | `256*256*256` / `256*256*64` | Pointwise GEMM M/N/K tiles |

`Packed` reuses existing dY expansion/packing, reversed-weight packing, and convolution components, writing NCHW/NCDHW directly. GM workspace contains packed dY, packed weights, and zero bias, with each slice aligned to 512 Byte; it does not store an additional full dX tensor. Every invocation repacks its inputs, so timing must include these tasks.

The `Packed` fast path requires `groups=1`, symmetric convertible padding, supported transfer field widths, and sufficient L1 capacity for the selected tile. Other valid shapes use Gather; invalid convolution geometry is rejected before launch. L0 alignment and capacity are checked at compile time. Kernel coverage changes with the shape, so actual L1 usage is checked at runtime without searching other tiles.

Set `MODE` to `DgradExample::Mode::Pointwise` for the 1×1 GEMM implementation. It requires unit kernels and strides on all spatial axes, zero padding, `groups=1`, Cin/Cout divisible by 16, and a spatial volume no larger than `INT32_MAX`. Other valid shapes fall back to Gather. Set `MODE` to `DgradExample::Mode::Gather` for configurable vectorized Gather; shapes outside its vector addressing contract use the single-row fallback with 64-bit addressing.

The main Packed path uses `PackedDgradStorage`: each dY depth slice is `NC1HWC0`, each reversed-weight depth slice is `CI1KHKWCOCI0`, and dX is a contiguous NCDHW view (unit depth for 2D). The physical reduction channel span is `cin1()*cin0()`, with tail channels zero-filled during packing. The strategy type defines the layout semantics. This interface accepts only this packed contract at compile time.

These examples provide configurable Packed, Pointwise, and Gather paths. Additional Raw/SmallC0, Direct OIHW, and local stride-2 configurations are outside this static interface; those configurations from the separate performance implementation cannot be applied directly to this interface.

Modes have distinct computation and storage contracts. With a fixed configuration, runtime logic derives only geometry, valid lengths, task counts, and workspace. The default configuration does not guarantee optimal performance for every shape.

Before execution, the example prints `Dgrad path: Packed`, `Pointwise`, or `Gather`. The default configuration permits fallback according to support checks. For path verification, set `-DCATLASS_DGRAD_MODE=0/1/2` to select Gather/Packed/Pointwise and `-DCATLASS_DGRAD_STRICT_MODE=1` to forbid fallback from Packed or Pointwise. Unsupported forced-mode shapes are rejected before launch.

Use a separate build directory for each forced mode. Build forced Packed mode from the repository root:

```bash
cmake -S . -B build-dgrad-packed -DCATLASS_ARCH=3510 '-DCMAKE_ASC_FLAGS=-DCATLASS_DGRAD_MODE=1 -DCATLASS_DGRAD_STRICT_MODE=1'
cmake --build build-dgrad-packed --target 111_ascend950_conv3d_dgrad -j2
```

The executable is `build-dgrad-packed/examples/111_ascend950_conv3d_dgrad/111_ascend950_conv3d_dgrad`. Generate data as described in "Execution example", run this executable, and check the printed path and numerical result. For the other modes, change the compiler macro to 0 or 2 and use another build directory; unsupported forced-mode shapes must be rejected before launch.

Optest is in `tests/optest/`. See the [design description](ascend950_conv3d_dgrad.md) for dataflow and layer responsibilities.

### Timing

`CATLASS average time` is the average Host submission and stream-completion time over `iterations` calls after warmup. It excludes input upload, output download, and CPU comparison. Use profiling for device task time. Remeasure performance after changing the configuration; measurements from another static configuration do not apply.
