# FmhaBackward Example Readme

## Description

- Function: implements the FMHA (FlashAttentionScoreGrad) backward pass on Ascend 950. Given Q/K/V, the forward output O, the output gradient dO, and the forward log-sum-exp (LSE), it produces dQ/dK/dV for training and fine-tuning.
- Formula: for one batch and one Q head, let $g$ be its KV head and $\mathcal{G}(g)$ the set of Q heads mapped to $g$. $i$, $j$, and $c$ index query rows, key rows, and the head dimension:

  $$
    \begin{aligned}
    S_{i,j} &= \mathrm{scale}\,(Q_i K_j^{\top}) + M_{i,j}, \\
    P_{i,j} &= \exp(S_{i,j} - \mathrm{LSE}_i), \\
    D_i &= \sum_{c} dO_{i,c}\,O_{i,c}, \\
    dp_{i,j} &= \sum_{c} dO_{i,c}\,V_{j,c}, \\
    dS_{i,j} &= P_{i,j}\,(dp_{i,j} - D_i), \\
    dQ_i &= \mathrm{scale}\sum_{j} dS_{i,j}\,K_j, \\
    dK_j &= \mathrm{scale}\sum_{h \in \mathcal{G}(g)}\sum_{i} dS^{(h)}_{i,j}\,Q^{(h)}_i, \\
    dV_j &= \sum_{h \in \mathcal{G}(g)}\sum_{i} P^{(h)}_{i,j}\,dO^{(h)}_i.
    \end{aligned}
  $$

  Here $S_q$ and $S_{kv}$ are the query and key row counts of the current batch, and $H_q$ and $H_{kv}$ are the Q and KV head counts; `D` in the shapes denotes the head dimension (`headsize`). $Q$, $O$, $dO$, and $dQ$ have shape `[S_q, H_q, D]`; $K$, $V$, $dK$, and $dV$ have shape `[S_kv, H_kv, D]`; $LSE$ has shape `[S_q, H_q]`. For each (batch, head), $S$, $P$, $dp$, and $dS$ have shape `[S_q, S_kv]`, and $D_i$ is a scalar for each (token, head). $M$ is the mask: 0 without a mask, and `mask_min_value` (default `-40000`) for causal masking.

  $P$ and $dS$ are quantized to the input dtype (`half`/`bf16`) before entering the Cube matrix multiplications: $P$ feeds $dV$, and $dS$ feeds $dQ$ and $dK$. $dS$ does not carry `scale`, which keeps near-zero values out of the subnormal range in low precision and avoids amplified relative error.

  $dQ$, $dK$, and $dV$ above are the final gradients after the merged Post: the `scale` of $dQ$ and $dK$ is applied to fp32 partial sums in the merged Post (for $dK$, after the GQA reduction). The values in the workspace before the merged Post are unscaled partial sums, not final gradients. $D_i$ is computed once by the PreD pre-kernel.

- Supported products: Ascend 950PR&950DT series products (`CATLASS_ARCH=3510`).

## Code Organization

The files on the example side and their responsibilities are as follows:

```text
105_ascend950_fmha_backward/
├── CMakeLists.txt              # Build target: 105_ascend950_fmha_backward
├── README.md                   # Chinese documentation
├── README_en.md                # English documentation
├── fab.cpp                     # Host: data loading, host padding, workspace/tiling, three launches, golden comparison
├── fab_data_io.h               # Host: shape_info.json parsing and bin loading
├── fab_tiling.h                # Host tiling: task split, min-max core balance, dispatch selection, deterministic tiling
├── fab_tiling_data.h           # Tiling structures shared by host and device
├── fab_kernel.hpp              # Kernel: Ascend950FAGBackward main kernel, PreD/PreLse, merged Post, cross-core synchronization
├── fab_kernel_common.hpp       # Kernel common: parameter structs, L1/UB layouts
├── fab_kernel_pool.hpp         # Kernel buffer pool: slot and event-flag ledger
├── gen_data.py                 # Data generator: inputs, golden data, shape_info.json
└── ascend950_fmha_bwd.md       # Design notes: data flow, scheduling, synchronization, verification basis
```

## Usage Scope

### Supported Scope

- Stage: backward only; forward and generation are not included.
- Mask: no mask and left-up aligned causal (`FAB_BAND_LEFT_UP_CAUSAL`); sliding-window, document, additive, and ALiBi masks are not included.
- Variants: MHA (`qHeads == kvHeads`) and MQA/GQA (`kvHeads < qHeads`, `qHeads % kvHeads == 0`). `kvHeads == 1` with `qHeads ∈ {1, 8, 16}` is the tested coverage (1:1, 8:1, 16:1); other valid combinations run but are outside the tested coverage. MLA is not included.
- dtype: `half` / `bf16`; `fp8` / `int8` are not included.
- headSize: 64 / 128 / 192 / 256; Q/K and V share the same head dimension (`D_qk == D_v`).
- Sequences: fixed length (all samples equal) and varlen (`cu_seqlens`, length `batch + 1`); paged KV is not included.
- Softmax: standard `scale = 1/√D`, supplied by the `scale` field of `shape_info.json`; softcapping, attention sinks, and dropout are not included.
- Determinism: `--deterministic` makes dQ/dK/dV bitwise reproducible; it is off by default.
- Attention form: self-attention (`q == k`), requiring `total_q == total_kv` and `cu_seqlens_q.bin` equal to `cu_seqlens_kv.bin` element by element.

Of the constraints above, the host validates the following after reading `shape_info.json` and before any allocation or launch; a violation is reported explicitly and the process exits with code 1:

- Self-attention: `total_q == total_kv`, and `cu_seqlens_q` equals `cu_seqlens_kv` element by element;
- Heads: `qHeads > 0`, `0 < kvHeads <= qHeads`, and `qHeads % kvHeads == 0`;
- dtype: `dtype` must be `half` or `bf16` (a missing field or any other value is rejected);
- headSize: `headsize` must be `64` / `128` / `192` / `256` (the kernel instantiates only these four templates).

Sequence length itself is not a host rejection rule: the host pads each `seqlen` to a multiple of 128 before running, so any positive sequence length is accepted.

## Parameters

Tensors use the packed TND layout: the token axis concatenates the samples, and `cu_seqlens` marks the boundaries.

| Parameter | Attribute | Shape | dtype | Description |
| --- | --- | --- | --- | --- |
| `Q` | Input | `[total_q, qHeads, D]` | `fp16/bf16` | Query |
| `K` | Input | `[total_kv, kvHeads, D]` | `fp16/bf16` | Key |
| `V` | Input | `[total_kv, kvHeads, D]` | `fp16/bf16` | Value |
| `O` | Input | `[total_q, qHeads, D]` | `fp16/bf16` | Forward output; used for `D = rowsum(dO * O)` |
| `dO` | Input | `[total_q, qHeads, D]` | `fp16/bf16` | Output gradient |
| `LSE` | Input | `[total_q, qHeads]` | `fp32` | Forward log-sum-exp; the kernel recomputes P from it |
| `cu_seqlens_q` | Input | `[batch + 1]` | `int64` | Q-side prefix sum, first element 0 |
| `cu_seqlens_kv` | Input | `[batch + 1]` | `int64` | KV-side prefix sum; must match the Q side element by element |
| `dQ` | Output | `[total_q, qHeads, D]` | `fp16/bf16` | Q gradient, already scaled in the merged Post |
| `dK` | Output | `[total_kv, kvHeads, D]` | `fp16/bf16` | K gradient, scaled after the GQA reduction |
| `dV` | Output | `[total_kv, kvHeads, D]` | `fp16/bf16` | V gradient, not scaled |

## Usage Example

All commands below run from the repository root.

### Command Line Parameters

```bash
./output/bin/105_ascend950_fmha_backward <data_dir> [--device N] [--core-num N] [--no-verify] [--deterministic]
```

The command line parameters are described as follows:

| Parameter | Default Value | Description |
| --- | --- | --- |
| `<data_dir>` | Required | Input data directory containing `shape_info.json` and the input / golden bins |
| `--device N` | `0` | Device ID |
| `--core-num N` | Automatic | If omitted, the sample requests the device AIC core count. Specify a positive integer. Passing `0` causes an error. The core count passed to tiling is the minimum of the requested count, the device AIC core count, and `FAB_MAX_CORE_NUM` (64). |
| `--no-verify` | Off | Skips the golden comparison |
| `--deterministic` | Off | Deterministic tiling; dQ/dK/dV are bitwise reproducible |

Data is generated by [gen_data.py](./gen_data.py), which ships with the example:

```bash
python3 examples/105_ascend950_fmha_backward/gen_data.py <batch> <seqlen_list> <num_heads> <kv_heads> <head_size> <mask> <dtype> [data_dir]
```

| Parameter | Default Value | Description |
| --- | --- | --- |
| `<batch>` | Required | Batch size, that is, the number of samples |
| `<seqlen_list>` | Required | Comma separated per-sample sequence lengths; a single value is broadcast to every sample |
| `<num_heads>` | Required | Number of Q heads, `qHeads` |
| `<kv_heads>` | Required | Number of KV heads, `kvHeads`; requires `0 < kvHeads <= num_heads` and `num_heads % kv_heads == 0` |
| `<head_size>` | Required | Head dimension `D`, one of 64 / 128 / 192 / 256 |
| `<mask>` | Required | `0` for no mask, `1` for left-up aligned causal |
| `<dtype>` | Required | `half` or `bf16` |
| `[data_dir]` | `data/` under the example directory | Output directory for `shape_info.json` and the input / golden bins |

### Execution Example

1. Build the example to generate the operator executable.

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    bash scripts/build.sh 105_ascend950_fmha_backward -DCATLASS_ARCH=3510
    ```

    The executable is `output/bin/105_ascend950_fmha_backward`.

2. Generate data and run the example. The generator will create the `examples/105_ascend950_fmha_backward/data` directory if needed; the same directory is used as `<data_dir>` by the run command.

    ```bash
    python3 examples/105_ascend950_fmha_backward/gen_data.py 2 256,128 8 1 128 1 half examples/105_ascend950_fmha_backward/data
    ./output/bin/105_ascend950_fmha_backward examples/105_ascend950_fmha_backward/data --device 0
    ```

3. Check the output. A passing comparison prints:

    ```text
    [verify] RESULT: PASS
    ```

    The example prints `[verify] RESULT: FAIL` if any element exceeds the tolerance or if either value in a comparison is NaN or infinite. The process exits with code 0 if the comparison passes and a nonzero code if it fails.

    If the example cannot read an input file or a golden file, or if a binary file has an unexpected size, it reports the affected file and stops with a nonzero exit code. With `--no-verify`, the example skips the comparison and requires no golden files.

## Additional Notes

### Data Files and Golden Mapping

`<data_dir>` is generated by `gen_data.py` and contains the metadata plus the following bins:

| File | Shape | dtype | Description |
| --- | --- | --- | --- |
| `shape_info.json` | — | — | Metadata |
| `q.bin` | `[total_q, qHeads, D]` | `fp16/bf16` | Q |
| `k.bin` / `v.bin` | `[total_kv, kvHeads, D]` | `fp16/bf16` | K / V |
| `o.bin` | `[total_q, qHeads, D]` | `fp16/bf16` | Forward output O |
| `d_o.bin` | `[total_q, qHeads, D]` | `fp16/bf16` | Output gradient dO |
| `lse.bin` | `[total_q, qHeads]` | `fp32` | Forward log-sum-exp |
| `cu_seqlens_q.bin` / `cu_seqlens_kv.bin` | `[batch + 1]` | `int64` | Prefix sums |
| `golden_dq.bin` | `[total_q, qHeads, D]` | `fp16/bf16` | Reference dQ |
| `golden_dk.bin` / `golden_dv.bin` | `[total_kv, kvHeads, D]` | `fp16/bf16` | Reference dK / dV |

`shape_info.json` records `batch`, `seqlens`, `total_q`, `total_kv`, `headsize`, `qheadnum`, `kvheadnum`, `gqa`, `dtype`, `mask`, `cu_seqlens`, `scale`, and `mask_min_value`; the host and the golden data use its `scale`.

### Library Block Components and Existing FAG Comparison

The example keeps no private copy of the Block components. The Block-level MM components live in `include/catlass/gemm/block/`: `BlockMmadFAGQK950` computes $S = Q @ K^{\top}$, `BlockMmadFAGPV950` computes $dp = dO @ V^{\top}$, `BlockMmadFAGDQ950` computes $dQ = dS @ K$, and `BlockMmadFAGKV950` computes dK/dV. For headSize 64, MM2 uses the `BlockMmadFAGQKSched950` step scheduler, and event and slot IDs are defined by the `FAG950` event table. The four components are selected by the `MmadFAGQK950` / `MmadFAGPV950` / `MmadFAGDQ950` / `MmadFAGKV950` dispatch policies in `include/catlass/gemm/dispatch_policy.hpp`.

The existing `block_mmad_fag_dqkv.hpp` / `block_mmad_fag_sdp.hpp` (`BlockMmadFAG` / `BlockMmadFagSdp`, `MmadAtlasA2FagdQKV` / `MmadAtlasA2FagSdp`) target Atlas A2 and use the A2 FIX/M/CrossCore event table and L0C usage. Ascend 950 event IDs, L0C slots, and cross-core modes are incompatible with A2, so this example defines the `BlockMmadFAG*950` family and its own `FAG950` event table. Both are Block-level MM components for FAG semantics, but they are not interchangeable.

### Design Document

See [ascend950_fmha_bwd.md](./ascend950_fmha_bwd.md) for the operator design, scheduling, synchronization points, and verification basis.
