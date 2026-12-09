# MLA Example Readme

[中文](README.md)

## Function

This example implements multi-head latent attention (MLA) with a paged KV cache. It computes attention independently for each sequence and Query head. The page table maps tokens to the latent and RoPE caches. The latent cache supplies both the latent component of K and V.

$$
\begin{aligned}
S &= Q_{\mathrm{latent}}K_{\mathrm{latent}}^{\mathsf{T}} + Q_{\mathrm{rope}}K_{\mathrm{rope}}^{\mathsf{T}} \quad \text{(QK)} \\
s &= 1 / \sqrt{512 + 64} = 1 / 24 \\
P &= \operatorname{Softmax}_{\mathrm{KV}}(sS) \\
O &= PV = PK_{\mathrm{latent}}
\end{aligned}
$$

Softmax runs along the KV sequence.

Supported products are the Ascend 950PR and Ascend 950DT series.

## Example parameters

`T = sum(qSeqlenList)` is the total number of Query tokens and `M = ceil(max(kvSeqlenList) / blockSize)` is the page-table row length.

| Parameter | Attribute | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| `query_nope` | Input | `[T, numHeads, 512]` | `fp16` / `bf16` | Latent component of Query |
| `query_rope` | Input | `[T, numHeads, 64]` | `fp16` / `bf16` | RoPE component of Query |
| `key_cache` | Input | `[numBlocks, blockSize, 1, 512]` | `fp16` / `bf16` | Paged latent cache, used both as the latent component of K and as V |
| `key_rope_cache` | Input | `[numBlocks, blockSize, 1, 64]` | `fp16` / `bf16` | Paged RoPE cache |
| `qSeqlenList` | Input | `[batch]` | int32 | Query length per sequence, 1–4 |
| `kvSeqlenList` | Input | `[batch]` | int32 | KV length per sequence, 1–16384 |
| `block_table` | Input | `[batch, M]` | int32 | Logical-to-physical page mapping per sequence, with used page indices in `[0, numBlocks)` |
| `output` | Output | `[T, numHeads, 512]` | `fp16` / `bf16` | Attention output with the same dtype as Query |

## Supported configuration

### Supported ranges

- `batch` is 1–374. Both `qSeqlenList` and `kvSeqlenList` contain `batch` entries. Each sequence has 1–4 Query tokens and 1–16384 KV tokens.
- `numHeads` supports 16, 32, 64, and 128 Query heads. The example uses one KV head and runs without an attention mask.
- `blockSize` is fixed at 128 tokens per page. `numBlocks` must be positive. The data generator reserves `M` separate pages per sequence and requires `numBlocks >= batch * M`.
- All four floating-point inputs share a dtype. fp16 and bf16 instantiate the same Kernel components with their respective data types.

See the [fixed tile policy](#fixed-tile-policy) and the [MLA design](mla_design.md) for the tile sizes and computation pipeline.

## Code organization

```text
107_ascend950_mla
├── CMakeLists.txt  # Example build configuration
├── README.md       # Chinese usage instructions
├── README_en.md    # English usage instructions
├── gen_data.py     # Generates inputs, the page table, and the CPU reference
├── mla.cpp         # Parses arguments, assembles components, manages memory, launches the Kernel, and checks accuracy
└── mla_design.md   # Ascend 950 MLA operator design
```

## Usage example

### Command-line arguments

Use the following command to run the example.

```bash
107_ascend950_mla batch "qSeqlenList" "kvSeqlenList" numHeads numBlocks blockSize \
    [--dtype DTYPE] [--datapath DATA_PATH] [--device DEVICE_ID]
```

| Argument | Default | Description |
| --- | --- | --- |
| `batch` | None | Number of sequences |
| `qSeqlenList` | None | Comma-separated Query lengths |
| `kvSeqlenList` | None | Comma-separated KV lengths |
| `numHeads` | None | Number of Query heads |
| `numBlocks` | None | Number of KV cache pages |
| `blockSize` | None | Tokens per page, pass `128` |
| `--dtype` | `half` | `half` for fp16 or `bf16` for bf16 |
| `--datapath` | `../../examples/107_ascend950_mla/data` | Input and reference data directory, with the default relative to `output/bin` |
| `--device` | `0` | Device ID |

Use the following command to generate data. All seven positional arguments are required.

```bash
python3 examples/107_ascend950_mla/gen_data.py \
    batch "qSeqlenList" "kvSeqlenList" numHeads numBlocks blockSize dtype
```

| Argument | Default | Description |
| --- | --- | --- |
| `batch` | None | Number of sequences |
| `qSeqlenList` | None | Comma-separated Query lengths |
| `kvSeqlenList` | None | Comma-separated KV lengths |
| `numHeads` | None | Number of Query heads |
| `numBlocks` | None | Number of KV cache pages, at least `batch * M` |
| `blockSize` | None | Tokens per page, pass `128` |
| `dtype` | None | `half` for fp16 or `bf16` for bf16. Generating bf16 data requires `ml_dtypes` |

### Running the example

Run from the repository root on Linux with CANN toolkit installed. Adjust the environment script path to match the installation.

1. Load the CANN environment and build the example.

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    bash scripts/build.sh 107_ascend950_mla -DCATLASS_ARCH=3510
    ```

2. Install the dependencies and run the FP16 and BF16 examples below. Each group allocates `4 * ceil(1024 / 128) = 32` pages. The generator uses NumPy random seed `1`. Both groups overwrite the files in the same `data/` directory, so generate the data and run one group before starting the other.

    ```bash
    python3 -m pip install numpy ml_dtypes

    # FP16
    python3 examples/107_ascend950_mla/gen_data.py \
        4 "1,2,3,4" "128,256,512,1024" 16 32 128 half
    ./output/bin/107_ascend950_mla \
        4 "1,2,3,4" "128,256,512,1024" 16 32 128 \
        --dtype half --datapath examples/107_ascend950_mla/data --device 0

    # BF16
    python3 examples/107_ascend950_mla/gen_data.py \
        4 "1,2,3,4" "128,256,512,1024" 16 32 128 bf16
    ./output/bin/107_ascend950_mla \
        4 "1,2,3,4" "128,256,512,1024" 16 32 128 \
        --dtype bf16 --datapath examples/107_ascend950_mla/data --device 0
    ```

3. Check the output. When a run satisfies the [accuracy criteria](#accuracy-criteria), the program returns `0` and prints the following result.

    ```text
    Compare success.
    ```

## Additional notes

### Implementation files

- [ascend950_mla.hpp](../../include/catlass/gemm/kernel/ascend950_mla.hpp) schedules QK, Softmax, PV, and FlashDecoding.
- [ascend950_mla_params.hpp](../../include/catlass/gemm/kernel/ascend950_mla_params.hpp) defines the fixed tile constants, input constraints, and task metadata. `kLatent`, `kRope`, and `kSoftmaxScale` give C++ the latent and RoPE dimensions and the scale. `gen_data.py` derives the scale from the same QK dimension.
- The QK and PV Blocks are in `include/catlass/gemm/block/block_mmad_ascend950_mla*.hpp`. The Softmax and output reduction implementations are in `include/catlass/epilogue/block/block_epilogue_ascend950_mla*.hpp`.

### Fixed tile policy

Each task handles one group of Query heads and one KV partition. Each group contains 32 Query heads, or 16 when `numHeads` is 16. A KV tile contains 128 tokens, and a KV partition handles up to 2048 tokens. Tail tiles and partitions use their valid lengths. Each sequence has `ceil(numHeads / 32) * ceil(kvLen / 2048)` tasks.

The host computes task prefixes, address offsets, and valid lengths in input order. The Kernel writes the final output directly when every sequence in the batch has exactly one KV partition. When any sequence needs multiple partitions, all sequences write partial outputs and log-sum-exp (LSE) values. FlashDecoding merges each sequence using its actual partition count. The Query head group size, KV tile size, and KV partition limit are fixed.

QK writes its results directly to UB, Softmax passes intermediates through L1, and PV transfers its output through double-buffered UB. Softmax separates each FP32 intermediate into a low-precision main value `P_hi` and a residual `P_lo`. PV accumulates both products, while row sums use the original FP32 values. Pipeline synchronization protects reuse of the Query buffer and the P buffer pair.

### Accuracy criteria

The data generator computes the CPU reference in FP32 and writes it to `golden.bin`. FP16 uses `CompareData` and BF16 uses `CompareDataBfloat16`. `computeNum` is the maximum KV length in the batch. The host checks that every element in the reference and NPU output is finite. [Comparison functions](../common/golden/compare_data.hpp)

Every element must satisfy `abs(actual - golden) <= rtol * max(floor, abs(golden))`. A failed check returns a nonzero exit code.

| Input type | `floor` | `rtol` when maximum KV length is below 2048 | `rtol` when maximum KV length is at least 2048 |
| --- | --- | --- | --- |
| `fp16` | `1` | `1/256` | `1/128` |
| `bf16` | `1/256` | `1/128` | `1/64` |
