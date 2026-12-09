# Flex Attention

This Ascend 950 inference example fuses custom score and mask callbacks into the attention forward kernel. Inputs use logical BSND layout. All samples in a batch share the query length `Sq` and the key/value length `Sk`. The two lengths can differ and need not be multiples of 128. Variable-length TND inputs are unsupported. Passing only a mask callback visits every KV block. Use the same callback to build a block table on the NPU and reuse it across forward calls to skip fully masked blocks.

## Performance

The benchmark covers 13 custom mask and score callback scenarios on a single Ascend 950PR against torch_npu 2.13.0 Flex Attention compiled with torch.compile using the same rules. The table shows the geometric mean of per-scenario speedups (baseline time / CATLASS time). Counts in parentheses indicate how often CATLASS was faster.

| Execution path | NPU kernel speedup | Synchronous API speedup |
| --- | ---: | ---: |
| Reuse the block table, forward only | **1.61x** (13/13) | 1.26x (13/13) |
| Rebuild the block table and run forward on each call | **1.67x** (12/13) | 1.33x (12/13) |

With table reuse, CATLASS had lower forward kernel time in all 13 cases, which cover a 4K GQA prefill shape for a 7B model, a 16K sliding window, chunked prefill, Prefix-LM, per-head score bias and soft-cap across head dimensions 64, 96 and 128. For the eight-document packing mask, rebuilding on each call was slower because the scalar SIMT table-building kernel took 222.24 μs, but reusing the table across layers brought CATLASS forward kernel time to 55.24 μs versus 67.26 μs for the baseline.

<details markdown="1">
<summary>Device times and measurement conditions for all 13 scenarios</summary>

Results were measured with the current implementation, CANN 9.2.0, PyTorch 2.13.0+cpu, torch_npu 2.13.0 and Triton-Ascend 3.6.0.post2, and actual timings vary with software and hardware versions. Each scenario ran in a separate process with empty caches. Both implementations shared contiguous BNSD inputs. CATLASS read prebuilt BSND transpose views directly and returned BSND output. The baseline returned BNSD output. Both returned the output and row-wise log-sum-exp (LSE) and passed checks against a CPU FP32 reference. All scenarios built tables from mask callbacks. Twelve used `@simd`, and document packing used scalar SIMT. The vector soft-cap callback used `exp(-abs(s))` to compute the equivalent score modification.

After compilation and five warm-up calls, the benchmark alternated execution order across five groups of ten calls and took the median of the group means. Device time sums NPU kernel durations per call. Synchronous API time was measured separately with profiling off and an immediate synchronization after each call. The baseline used `torch.compile(backend="inductor", fullgraph=True, dynamic=False)` to compile a wrapper around `torch.nn.attention.flex_attention.flex_attention`. The reuse path built the table in advance. On each rebuild, CATLASS called the table builder and then the forward interface, while the baseline compiled both together.

Device times are listed as baseline / CATLASS (speedup). `B` is batch size, `Hq/Hkv` gives the query and key/value head counts, and `D` is the head dimension.

| Scenario | B, Sq/Sk, Hq/Hkv, D, dtype | Reuse table (μs) | Rebuild and run forward (μs) |
| --- | --- | ---: | ---: |
| 7B GQA causal prefill | 1, 4096/4096, 32/8, 128, BF16 | 667.38 / 502.17 (1.33x) | 690.67 / 520.43 (1.33x) |
| 16K causal window (width 128) | 1, 16384/16384, 8/2, 128, FP16 | 144.54 / 111.17 (1.30x) | 809.06 / 455.62 (1.78x) |
| Batched causal window (width 256) | 4, 2048/2048, 16/16, 128, FP16 | 222.03 / 129.55 (1.71x) | 250.04 / 146.44 (1.71x) |
| Chunked prefill with Q and KV tails | 2, 700/3500, 16/4, 128, BF16 | 88.68 / 65.18 (1.36x) | 123.37 / 91.47 (1.35x) |
| Bidirectional window (256 on each side) | 2, 4096/4096, 16/16, 64, FP16 | 213.72 / 157.09 (1.36x) | 272.16 / 187.34 (1.45x) |
| Prefix-LM (prefix length 1024) | 1, 4096/4096, 16/4, 128, BF16 | 329.50 / 250.41 (1.32x) | 385.21 / 274.49 (1.40x) |
| Head-dependent linear score bias with a causal mask | 1, 4096/4096, 8/8, 128, BF16 | 274.91 / 164.36 (1.67x) | 320.82 / 190.09 (1.69x) |
| Soft-cap `2*tanh(s/2)` with a causal mask | 1, 2304/2304, 8/4, 128, BF16 | 120.70 / 71.18 (1.70x) | 145.60 / 86.19 (1.69x) |
| Causal GQA with head dimension 96 | 1, 1536/1536, 12/3, 96, BF16 | 60.34 / 31.51 (1.92x) | 81.18 / 41.53 (1.95x) |
| Window on even heads, causal mask on odd heads | 1, 1792/1792, 8/2, 128, FP16 | 76.75 / 29.39 (2.61x) | 146.08 / 59.06 (2.47x) |
| Causal attention on a large batch of short sequences | 16, 384/384, 4/4, 64, FP16 | 33.36 / 19.26 (1.73x) | 49.74 / 22.33 (2.23x) |
| `Sq > Sk` with fully masked rows and a single-key tail | 2, 513/257, 6/2, 128, BF16 | 19.29 / 8.55 (2.26x) | 43.30 / 11.44 (3.79x) |
| Eight packed documents with a scalar SIMT mask | 1, 4096/4096, 8/2, 128, FP16 | 67.26 / 55.24 (1.22x) | 165.36 / 277.15 (0.60x) |

</details>

## Run the example

Follow the [quick start](../../../../../../../python/tla_dsl/docs/en/quick_start.md) to set up CATLASS, CANN, PyTorch and torch_npu. Run the commands below from the repository root. The example checks the output and row-wise log-sum-exp (LSE) of the attention scores against an FP32 CPU reference.

```bash
python examples/python/tla_dsl/experimental/kernel/attention/flex_attention/example.py --device 0
python examples/python/tla_dsl/experimental/kernel/attention/flex_attention/example.py --device 0 --dtype bf16 --head-dim 96 --simd-score --sparse
```

## Causal sliding window example

The example aligns the last query with the last key. For query `q_idx`, the current key is `end = q_idx + Sk - Sq`, where `Sq` and `Sk` are the query and key lengths. The example's `causal_sliding_window_mask` callback keeps the current key and up to 63 preceding keys. For example, 128 cached tokens followed by 129 new tokens give 129 queries and 257 keys. Query 0 aligns with key 128 and sees keys 65 through 128, inclusive.

For this visibility rule alone, pass `window_size=(63, 0)` to `flash_attn_func` without a mask callback. The example spells out the rule so the same function can run in attention and build a reusable block table. The first call below visits every KV block. The second uses the table and checks that the output and LSE agree. The two auxiliary scalars are the window width (64) and the score multiplier (0.75). Each dot product is first scaled by the default `1/sqrt(D)`, then multiplied by 0.75 in the score callback before masking and softmax.

Save the Python snippet below as `flex_window.py` anywhere outside the checkout. From the repository root, run the following command with the path to your script.

```bash
PYTHONPATH="$PWD/examples/python/tla_dsl${PYTHONPATH:+:$PYTHONPATH}" python /path/to/flex_window.py
```

```python
import torch
import torch_npu
from experimental.kernel.attention.flex_attention import (
    compute_block_sparsity,
    flash_attn_func,
    simd,
)


def causal_sliding_window_mask(
    b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars
):
    end = q_idx + seqlen_info.seqlen_k - seqlen_info.seqlen_q
    return (kv_idx <= end) & (kv_idx > end - aux_scalars[0])


@simd
def vector_scale_score(
    score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars
):
    return score * aux_scalars[1]


q = torch.randn(1, 129, 2, 96, device="npu:0", dtype=torch.bfloat16)
k = torch.randn(1, 257, 1, 96, device=q.device, dtype=q.dtype)
v = torch.randn_like(k)
aux_scalars = (64, 0.75)
args = dict(
    mask_mod=causal_sliding_window_mask,
    score_mod=vector_scale_score,
    aux_scalars=aux_scalars,
    return_lse=True,
)
out, lse = flash_attn_func(q, k, v, **args)

blocks = compute_block_sparsity(
    tile_m=128,
    tile_n=128,
    batch_size=q.size(0),
    num_heads=q.size(2),
    seqlen_q=q.size(1),
    seqlen_k=k.size(1),
    mask_mod=causal_sliding_window_mask,
    aux_tensors=None,
    device=q.device,
    aux_scalars=aux_scalars,
)
sparse_out, sparse_lse = flash_attn_func(q, k, v, block_sparse_tensors=blocks, **args)
torch.testing.assert_close(sparse_out, out, atol=0.05, rtol=0)
torch.testing.assert_close(sparse_lse, lse, atol=0.05, rtol=0)
```

## Python API

### `flash_attn_func` · Inference forward

The minimal call is `out, lse = flash_attn_func(q, k, v)`. All parameters after `q`, `k` and `v` are keyword-only. All three inputs must be on the same NPU with the same FP16 or BF16 dtype, `requires_grad=False` and plain NPU storage format (ND or NCHW). The logical axis order is BSND for either storage format. Dimensions are positive, and the head dimension `D` is 64, 96 or 128.

| Parameter | Default | Type, shape and behavior |
| --- | --- | --- |
| `q` | Required | Query tensor with logical shape `[B, Sq, Hq, D]`. |
| `k`, `v` | Required | Key and value tensors, both shaped `[B, Sk, Hkv, D]`. `Hq` must be divisible by `Hkv`, allowing multi-head and grouped-query attention. |
| `softmax_scale` | `None` | Scale within the finite FP32 range for the QK dot product. Defaults to `1/sqrt(D)`. |
| `causal` | `False` | Enable a bottom-right-aligned causal mask by setting the window's right edge to the current aligned key. |
| `window_size` | `(None, None)` | A pair or two-element list. Each side accepts `None` or an integer, excluding booleans. A nonnegative integer gives the maximum visible distance from the aligned position, inclusive. `None` or a negative integer leaves that side unbounded. For example, `(-1, 0)` gives bottom-right-aligned causal attention. |
| `score_mod` | `None` | Callback that receives a scaled score and returns the modified score before masking and softmax. |
| `mask_mod` | `None` | Callback that returns whether each query/key pair is visible. With an explicit callback, forward uses its visibility rule and ignores the bounds specified by `causal` and `window_size`. |
| `aux_tensors` | `None` | List or tuple of read-only callback tensors. Each must be contiguous, nonempty and on the same device as Q, with gradients disabled and rank at least one. Supported types are bool, signed and unsigned 8/16/32/64-bit integers, FP16, BF16 and FP32. If omitted, `mask_mod` receives `None` and `score_mod` receives an empty tuple `()`. |
| `aux_scalars` | `None` | List or tuple of `bool`, `int`, `float` or `tla.Numeric` values. Python integers must fit signed int32 and finite floats must fit the FP32 range. Explicit NaN and infinities are allowed. The callback receives this argument only for a nonempty sequence. |
| `block_sparse_tensors` | `None` | The block table selects the KV blocks to visit. For partially visible blocks, also pass the `mask_mod` used to build the table and the same auxiliary data read by that mask. Passing only `mask_mod` visits every KV block. |
| `return_lse` | `False` | Set to `True` to compute the log-sum-exp (LSE) for each query row. |

Sequence lengths are limited to `2**31 - 128`. The task count `B * Hq * ceil(Sq/128)`, intermediate coordinates for active built-in windows, and the largest block-table element index must fit signed int32. Q/K/V storage offsets can use 64-bit addressing.

The result is always `(out, lse)`. The contiguous BSND tensor `out` has the shape and dtype of Q. By default `lse` is `None`. When requested, it is an FP32 tensor shaped `[B, Hq, Sq]`. Fully masked rows produce zero output and negative-infinity LSE.

Pass a BNSD source as `x.transpose(1, 2)`. Q, K and V are checked independently. Direct reads require a 16-byte-aligned starting address, 16-byte-aligned B/S/H byte strides and a D stride of one element. For FP16/BF16, the effective S stride must be a multiple of 8 between 8 and 65528 elements. When S is 1, the effective row stride is D elements and the original S stride may be zero. Packed QKV projection slices, broadcast batch or head axes, and read-only slices with partially overlapping rows can meet these conditions. Multirow sequence broadcasts and slices with an unaligned starting address are copied per input.

### `compute_block_sparsity` · Build a table from a mask

| Parameter | Default | Type and behavior |
| --- | --- | --- |
| `tile_m`, `tile_n` | Required | Q and KV block sizes. Pass the integer 128 for each. |
| `batch_size`, `num_heads` | Required | Positive integers giving the batch size `B` and the query head count `Hq`. |
| `seqlen_q`, `seqlen_k` | Required | Positive integers giving `Sq` and `Sk`. The lengths may differ. |
| `mask_mod` | Required | Use the same visibility callback as in the forward call. |
| `aux_tensors` | Required | Auxiliary tensors read by the mask, subject to the same constraints as in forward. Pass `None` explicitly when there are none. |
| `device` | Required | NPU device on which to build the table. Typically `q.device`. |
| `aux_scalars` | `None` | List or tuple of scalars. Values read by the mask, such as the window width, must match the forward call. |

The returned `BlockSparseTensorsTorch` stores block indices and counts. Forward calls the same mask again to determine which positions are visible within partially visible blocks. If the rule selects only whole blocks, the table alone suffices. Reuse the table when only Q/K/V values change. Rebuild it when the sequence lengths, mask rule or data read by the mask change. After changing B or Hq, reuse requires compatible table dimensions and identical visibility across the batches or heads that share entries. When switching devices, move the table tensors to Q's device or rebuild the table there.

## Callbacks and block tables

- `h` identifies a query head. `q_idx` and `kv_idx` index their respective sequences. A plain Python function or `@tla.jit` helper uses scalar SIMT. Mark either callback independently with `@simd` to process 64 lanes. Each lane computes its result from its own logical coordinates `(b, h, q_idx, kv_idx)`, score and auxiliary inputs. The coordinates are 64-lane Int32 vectors. Block classification and forward execution may group lanes along different axes. Score and mask rules must be independent of physical lane numbers and other tokens in the group. A SIMD score returns an FP32 vector. A SIMD mask returns a predicate, for example with `tla.cmp`. See [example.py](example.py) for all four combinations.
- The mask receives positional arguments. The score receives its first three arguments positionally and the rest by the names shown above.
- `compute_block_sparsity` classifies `128*128` blocks exactly. Empty blocks are skipped, partial blocks apply the mask and full blocks still apply score modification and tail bounds.

For example, query block 1 contains only query 128, which sees keys 193 through 256. KV block 0 (keys 0–127) is skipped. Block 1 (128–255) is partially visible and needs the mask. Block 2 contains only key 256, so all its valid positions are visible. The partial and full lists for this query block are therefore `[1]` and `[2]`, respectively.

To supply your own table, construct `BlockSparseTensorsTorch` with `block_size=(128, 128)`. The `mask_block_cnt` and `mask_block_idx` fields hold the count and KV block indices for partially visible blocks. The optional `full_block_cnt` and `full_block_idx` pair describes fully visible blocks.

Use contiguous `int32` tensors on the same NPU as Q. Counts have shape `[B, Hq, ceil(Sq/128)]`. Indices add a final capacity dimension, which can be zero. A size of 1 in B or Hq shares that tensor across batches or query heads. Only the first `count` entries of each row are read. Counts must fit the capacity, and valid KV block indices must be in range and unique across both lists for that row. Leave the variable-length and backward fields at their default `None`.

## Code guide

| Where to start | Files | What to look for |
| --- | --- | --- |
| Run the sliding-window example | [README.md](README.md), [README_en.md](README_en.md), [example.py](example.py) | The READMEs describe the interface in Chinese and English. The script defines the causal sliding-window and score-scaling callbacks and checks the output and optional LSE against a CPU FP32 reference. |
| Trace a forward call | [\_\_init\_\_.py](__init__.py), [interface.py](interface.py) | The package entry point exports the public interface. Follow `flash_attn_func` through Q/K/V layout checks, copies when needed, output allocation, compiled kernel reuse and launch. |
| Understand the sparse block table | [compute_block_sparsity.py](compute_block_sparsity.py), [block_sparsity.py](block_sparsity.py) | The builder evaluates `mask_mod` on the NPU and records partially and fully visible KV blocks in separate lists. `block_sparsity.py` defines `BlockSparseTensorsTorch` and checks the shape, dtype and device of the count and index tensors. |
| Trace the forward kernel | [flash_fwd.py](flash_fwd.py), [cube_stages.py](cube_stages.py) | `flex_attention_kernel` selects KV blocks and schedules the pipeline. The two Cube matrix multiplications are implemented in `_qk_mmad` and `_pv_mmad`. |
| Read the callbacks and online softmax | [modifiers.py](modifiers.py), [seqlen_info.py](seqlen_info.py), [softmax.py](softmax.py) | `modifiers.py` runs scalar or SIMD callbacks. `seqlen_info.py` defines the sequence information available to callbacks, including the Q and KV lengths. `softmax.py` updates the per-row maximum and exponential sum, combines block outputs and normalizes the result. |
| Find compiler and device tests | [test_flex_attention_lowering.py](../../../../../../../python/tla_dsl/tests/test_flex_attention_lowering.py), [test_flex_attention.py](../../../../../../../tests/dsl_battery/test_flex_attention.py), [test_battery.py](../../../../../../../tests/dsl_battery/test_battery.py) | The frontend tests cover mixed callbacks, invalid return types, window bounds and large address offsets. Device tests cover layouts, block tables, single-column tails, byte-valued auxiliary tensors and input storage lifetime across streams. The test runner also registers command-line cases for four callback combinations. |

### Per-block computation

For each KV block that contributes to the output, Cube first computes the transposed attention scores `K @ Q.T`. The vector stage scales the scores, applies the configured `score_mod` and `mask_mod`, and uses online softmax to produce the block’s unnormalized weights P. A block marked fully visible skips `mask_mod` and still applies the configured `score_mod` and tail bounds. Cube then computes `P @ V`. The vector stage rescales the previous accumulator using the updated row maximum and adds the current block’s contribution. After the final block, it normalizes each row and writes the output.
