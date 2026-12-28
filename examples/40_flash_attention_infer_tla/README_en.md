# FlashAttentionInferTla Example Readme

## Description

- Function: supports Flash Attention inference with a paged KV cache, GQA/MQA, and a causal mask. Its function matches [23_flash_attention_infer](../23_flash_attention_infer/README_en.md).
- Formula:

  $$
    \begin{aligned}
    O &= \mathrm{softmax}\left(\frac{QK^{\mathrm{T}}}{\sqrt{d}} + M\right) \times V
    \end{aligned}
  $$

  $Q$ is the query matrix. $K$ and $V$ are the paged KV caches. $d$ is `headDim`, and $M$ is the mask. See the table below for tensor shapes and Usage Scope for mask modes and head count constraints.

- Supported products: Atlas A2 series products and Atlas A3 series products

## Parameters

| Parameter | Attribute | Shape | dtype | Description |
| --- | --- | --- | --- | --- |
| `query` | Input | `(qTokenNum, numHeads, headDim)` | `fp16 / bf16` | Query matrix; the layout supports `RowMajor` |
| `keyCache` | Input | `(numBlocks, blockSize, kvHeads, headDim)` | `fp16 / bf16` | Key cache of the paged KV cache |
| `valueCache` | Input | `(numBlocks, blockSize, kvHeads, headDim)` | `fp16 / bf16` | Value cache of the paged KV cache |
| `blockTable` | Input | `(batch, ceil(kvSeqlen / blockSize))` | `int32` | Physical block index of the paged KV cache for each logical block |
| `qSeqLengths` | Input | `(batch,)` | `int64` | Query sequence length of each batch; all entries are `qSeqlen` when `isVariedLen=0` |
| `kvSeqLengths` | Input | `(batch,)` | `int64` | KV sequence length of each batch; all entries are `kvSeqlen` when `isVariedLen=0` |
| `mask` | Input | `(1024, 1024)` | `fp16 / bf16` | Upper-triangular causal mask, required only when `maskType=1` |
| `output` | Output | `(qTokenNum, numHeads, headDim)` | `fp16 / bf16` | Flash Attention inference result; the layout supports `RowMajor` |

## Usage Scope

This example uses TLA (Tensor Level Abstraction) templates for Flash Attention inference. At startup, `CanImplement` validates the arguments. The example exits if validation fails.

Supported range:

- `batch`, `qSeqlen`, `kvSeqlen`, `numHeads`, and `kvHeads` must all be greater than 0.
- `numHeads` must be a positive integer multiple of `kvHeads` (`numHeads % kvHeads == 0`), and `qSeqlen <= kvSeqlen`.
- `headDim` (`headSize` / `embeddingSize`) is fixed to `128`, and `blockSize` is fixed to `128`.
- `isVariedLen` supports only `0`: all batches have the same `qSeqlen` and `kvSeqlen`; therefore `qTokenNum = batch * qSeqlen` and `numBlocks = batch * ceil(kvSeqlen / blockSize)`.
- `maskType` supports only `0` (no mask) and `1` (causal mask).
- `cacheMode` in `gen_data.py` supports only `1` (Paged Attention).
- `gen_data.py` samples `query`, `keyCache`, and `valueCache` uniformly from [-1, 1]. A wider sampling range may cause the absolute error to exceed the comparison threshold.

## Code Organization

```text
40_flash_attention_infer_tla
├── README.md
├── README_en.md
├── gen_data.py  # Generate test data and golden results
├── kernel_common.hpp  # Common constants, tiling data structure, and helper functions
├── fai.cpp  # Argument parsing, CanImplement validation, kernel launch, and result comparison
├── fai_kernel.cpp  # Flash Attention inference kernel implemented with TLA templates
├── fai_tiling.cpp  # Host-side tiling calculation
└── CMakeLists.txt
```

## Usage Example

### Command Line Parameters

The sample is executed as follows:

```bash
./40_flash_attention_infer_tla batch qSeqlen kvSeqlen numHeads kvHeads headSize isVariedLen maskType [--dtype DTYPE] [--datapath DATA_PATH] [--device DEVICE_ID]
```

The command line parameters are described as follows:

| Parameter | Default Value | Description |
| --- | --- | --- |
| `batch` | None | Batch size |
| `qSeqlen` | None | Query sequence length; must satisfy `qSeqlen <= kvSeqlen` |
| `kvSeqlen` | None | Key/value sequence length |
| `numHeads` | None | Number of query heads; must be a positive integer multiple of `kvHeads` |
| `kvHeads` | None | Number of key/value heads |
| `headSize` | None | Head dimension (`embeddingSize`); the only supported value is `128` |
| `isVariedLen` | None | Whether to use variable-length sequences; only `0` is supported |
| `maskType` | None | Mask type: `0` for no mask, `1` for causal mask |
| `--dtype` | `half` | Data type (`half` for FP16 or `bf16` for BF16). Must match `dtype` in `gen_data.py` |
| `--datapath` | `../../examples/40_flash_attention_infer_tla/data` | Input data path |
| `--device` | `0` | ID of the device on which the program runs |

Generate test data:

```bash
python3 examples/40_flash_attention_infer_tla/gen_data.py batch qSeqlen kvSeqlen numHeads kvHeads headSize isVariedLen maskType dtype cacheMode
```

The command line parameters are described as follows:

| Parameter | Default Value | Description |
| --- | --- | --- |
| `batch` | None | Batch size |
| `qSeqlen` | None | Query sequence length; must satisfy `qSeqlen <= kvSeqlen` |
| `kvSeqlen` | None | Key/value sequence length |
| `numHeads` | None | Number of query heads; must be a positive integer multiple of `kvHeads` |
| `kvHeads` | None | Number of key/value heads |
| `headSize` | None | Head dimension; the only supported value is `128` |
| `isVariedLen` | None | Whether to use variable-length sequences; only `0` is supported |
| `maskType` | None | Mask type: `0` for no mask, `1` for causal mask |
| `dtype` | None | Data type (`half` for FP16 or `bf16` for BF16). Must match `--dtype` of the executable |
| `cacheMode` | None | Cache mode; only `1` (Paged Attention) is supported |

The script validates the count and values of its 10 positional arguments and exits with an error if arguments are missing, extra, or invalid.

The generated files are written to `data/` under the example directory.

```text
data/
├── q.bin  # Input data
├── k.bin  # Input data
├── v.bin  # Input data
├── block_table.bin  # Input data
├── q_seqlen.bin  # Input data
├── kv_seqlen.bin  # Input data
├── q_ntokens.bin  # Sequence metadata
├── kv_ntokens.bin  # Sequence metadata
├── dataext.bin  # Sequence metadata
├── mask.bin  # Mask input (generated only for maskType=1)
├── golden.bin  # Golden data
├── golden_gpu.bin  # Golden data
├── golden_lse.bin  # Golden data
└── golden_gpu_lse.bin  # Golden data
```

### Example

1. Go to the project root directory and compile the sample code to generate the corresponding operator executable file.

    ```bash
    bash scripts/build.sh 40_flash_attention_infer_tla
    ```

2. Set `dtype` and generate test data, then enter `output/bin` and run the example. The example uses `bf16`. Set `dtype` to `half` to run FP16.

    ```bash
    dtype="bf16"
    python3 examples/40_flash_attention_infer_tla/gen_data.py 1 177 512 1 1 128 0 1 "$dtype" 1
    cd output/bin
    ./40_flash_attention_infer_tla 1 177 512 1 1 128 0 1 --dtype "$dtype" --device 0
    cd ../..
    ```

3. If the following result is displayed, the sample is successfully executed and the precision verification passes:

    ```text
    Compare success.
    ```

## Additional Notes

For build steps, see [CATLASS Quick Start](../../docs/en/1_Practice/01_quick_start.md#build-and-execution).

The complete shell script below uses `bf16` by default. Set `dtype` to `half` to run FP16.

```bash
batch=1
qSeqlen=177
kvSeqlen=512
numHeads=1
kvHeads=1
headSize=128
isVariedLen=0
maskType=1
dtype="bf16"
cacheMode=1
device=0

function build() {
    rm -rf build
    rm -rf output
    bash scripts/build.sh 40_flash_attention_infer_tla
}

function gen_data() {
    python3 examples/40_flash_attention_infer_tla/gen_data.py $batch $qSeqlen $kvSeqlen $numHeads $kvHeads $headSize $isVariedLen $maskType "$dtype" $cacheMode
    echo "Data gen finished"
}

function run_kernel() {
    echo 'Case: B=' $batch ' qS=' $qSeqlen ' kvS=' $kvSeqlen ' qN=' $numHeads ' kvN=' $kvHeads ' D=' $headSize ' mask=' $maskType
    cd output/bin/
    ./40_flash_attention_infer_tla $batch $qSeqlen $kvSeqlen $numHeads $kvHeads $headSize $isVariedLen $maskType --device $device --dtype "$dtype"
}

build
gen_data
run_kernel
```
