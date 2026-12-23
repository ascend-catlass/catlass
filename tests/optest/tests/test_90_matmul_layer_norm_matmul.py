"""optest tests for experimental/matmul/matmul_layer_norm_matmul.

Run from the repository root after building and installing torch_catlass
(``$CANN_HOME/python/site-packages`` is needed for ``import acl``, used by the arch guard):

    PYTHONPATH="$PWD/tests/optest/tests:$ASCEND_HOME_PATH/python/site-packages" \\
        python3 -m pytest experimental/matmul/matmul_layer_norm_matmul/test_matmul_layer_norm_matmul.py -v

``TASK_SET_SHAPES`` is the task test set (M0, K0, N0, M1); the reference is the three-step
sequence the operator is benchmarked against, evaluated in fp32 on the device.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import torch_catlass

from common import only_on_3510

# rtol = atol = 2**-9 is the ecosystem precision standard for fp16 outputs.
RTOL = ATOL = 2.0 ** -9
MATCHED_RATIO = 0.99

TASK_SET_SHAPES = [
    (128, 768, 2048, 768),  # idx1
    (128, 768, 2048, 2048),  # idx2
    (128, 768, 2048, 4096),  # idx3
    (128, 768, 3072, 768),  # idx4
    (128, 768, 3072, 2048),  # idx5
    (128, 768, 3072, 4096),  # idx6
    (128, 768, 4096, 768),  # idx7
    (128, 768, 4096, 2048),  # idx8
    (128, 768, 4096, 4096),  # idx9
    (128, 2048, 2048, 768),  # idx10
    (128, 2048, 2048, 2048),  # idx11
    (128, 2048, 2048, 4096),  # idx12
    (128, 2048, 3072, 768),  # idx13
    (128, 2048, 3072, 2048),  # idx14
    (128, 2048, 3072, 4096),  # idx15
    (128, 2048, 4096, 768),  # idx16
    (128, 2048, 4096, 2048),  # idx17
    (128, 2048, 4096, 4096),  # idx18
    (128, 4096, 2048, 768),  # idx19
    (128, 4096, 2048, 2048),  # idx20
    (128, 4096, 2048, 4096),  # idx21
    (128, 4096, 3072, 768),  # idx22
    (128, 4096, 3072, 2048),  # idx23
    (128, 4096, 3072, 4096),  # idx24
    (128, 4096, 4096, 768),  # idx25
    (128, 4096, 4096, 2048),  # idx26
    (128, 4096, 4096, 4096),  # idx27
    (512, 768, 2048, 768),  # idx28
    (512, 768, 2048, 2048),  # idx29
    (512, 768, 2048, 4096),  # idx30
    (512, 768, 3072, 768),  # idx31
    (512, 768, 3072, 2048),  # idx32
    (512, 768, 3072, 4096),  # idx33
    (512, 768, 4096, 768),  # idx34
    (512, 768, 4096, 2048),  # idx35
    (512, 768, 4096, 4096),  # idx36
    (512, 2048, 2048, 768),  # idx37
    (512, 2048, 2048, 2048),  # idx38
    (512, 2048, 2048, 4096),  # idx39
    (512, 2048, 3072, 768),  # idx40
    (512, 2048, 3072, 2048),  # idx41
    (512, 2048, 3072, 4096),  # idx42
    (512, 2048, 4096, 768),  # idx43
    (512, 2048, 4096, 2048),  # idx44
    (512, 2048, 4096, 4096),  # idx45
    (512, 4096, 2048, 768),  # idx46
    (512, 4096, 2048, 2048),  # idx47
    (512, 4096, 2048, 4096),  # idx48
    (512, 4096, 3072, 768),  # idx49
    (512, 4096, 3072, 2048),  # idx50
    (512, 4096, 3072, 4096),  # idx51
    (512, 4096, 4096, 768),  # idx52
    (512, 4096, 4096, 2048),  # idx53
    (512, 4096, 4096, 4096),  # idx54
    (1024, 768, 2048, 768),  # idx55
    (1024, 768, 2048, 2048),  # idx56
    (1024, 768, 2048, 4096),  # idx57
    (1024, 768, 3072, 768),  # idx58
    (1024, 768, 3072, 2048),  # idx59
    (1024, 768, 3072, 4096),  # idx60
    (1024, 768, 4096, 768),  # idx61
    (1024, 768, 4096, 2048),  # idx62
    (1024, 768, 4096, 4096),  # idx63
    (1024, 2048, 2048, 768),  # idx64
    (1024, 2048, 2048, 2048),  # idx65
    (1024, 2048, 2048, 4096),  # idx66
    (1024, 2048, 3072, 768),  # idx67
    (1024, 2048, 3072, 2048),  # idx68
    (1024, 2048, 3072, 4096),  # idx69
    (1024, 2048, 4096, 768),  # idx70
    (1024, 2048, 4096, 2048),  # idx71
    (1024, 2048, 4096, 4096),  # idx72
    (1024, 4096, 2048, 768),  # idx73
    (1024, 4096, 2048, 2048),  # idx74
    (1024, 4096, 2048, 4096),  # idx75
    (1024, 4096, 3072, 768),  # idx76
    (1024, 4096, 3072, 2048),  # idx77
    (1024, 4096, 3072, 4096),  # idx78
    (1024, 4096, 4096, 768),  # idx79
    (1024, 4096, 4096, 2048),  # idx80
    (1024, 4096, 4096, 4096),  # idx81
    (2048, 768, 2048, 768),  # idx82
    (2048, 768, 2048, 2048),  # idx83
    (2048, 768, 2048, 4096),  # idx84
    (2048, 768, 3072, 768),  # idx85
    (2048, 768, 3072, 2048),  # idx86
    (2048, 768, 3072, 4096),  # idx87
    (2048, 768, 4096, 768),  # idx88
    (2048, 768, 4096, 2048),  # idx89
    (2048, 768, 4096, 4096),  # idx90
    (2048, 2048, 2048, 768),  # idx91
    (2048, 2048, 2048, 2048),  # idx92
    (2048, 2048, 2048, 4096),  # idx93
    (2048, 2048, 3072, 768),  # idx94
    (2048, 2048, 3072, 2048),  # idx95
    (2048, 2048, 3072, 4096),  # idx96
    (2048, 2048, 4096, 768),  # idx97
    (2048, 2048, 4096, 2048),  # idx98
    (2048, 2048, 4096, 4096),  # idx99
    (2048, 4096, 2048, 768),  # idx100
    (2048, 4096, 2048, 2048),  # idx101
    (2048, 4096, 2048, 4096),  # idx102
    (2048, 4096, 3072, 768),  # idx103
    (2048, 4096, 3072, 2048),  # idx104
    (128, 8192, 8192, 768),  # idx105
    (128, 8192, 8192, 2048),  # idx106
    (128, 8192, 8192, 4096),  # idx107
    (512, 8192, 8192, 768),  # idx108
    (512, 8192, 8192, 2048),  # idx109
    (512, 8192, 8192, 4096),  # idx110
    (1024, 8192, 8192, 768),  # idx111
    (1024, 8192, 8192, 2048),  # idx112
    (1024, 8192, 8192, 4096),  # idx113
    (2048, 8192, 8192, 768),  # idx114
    (2048, 8192, 8192, 2048),  # idx115
    (2048, 8192, 8192, 4096),  # idx116
]


def _make_inputs(m0, k0, n0, m1, dtype, device="npu", seed=0):
    """A0 row-major, B0 / B1 dense column-major, fp32 LayerNorm parameters."""
    gen = torch.Generator(device=device).manual_seed(seed)
    a0 = torch.randn((m0, k0), dtype=dtype, device=device, generator=gen)
    b0 = torch.randn((n0, k0), dtype=dtype, device=device, generator=gen).t()
    b1 = torch.randn((m1, n0), dtype=dtype, device=device, generator=gen).t()
    gamma = torch.randn(n0, dtype=torch.float32, device=device, generator=gen)
    beta = torch.randn(n0, dtype=torch.float32, device=device, generator=gen)
    return a0, b0, b1, gamma, beta


def _golden(a0, b0, b1, gamma, beta, n0):
    """Reference with the operator's own dtype contract at each boundary: fp32 accumulation for the
    first Matmul, rounded to fp16 on the fp16-C0 arm (m0 >= 512, what torch's mm returns) and left
    in the accumulator on the fp32 arm, fp32 LayerNorm on it, the normalized row
    rounded to fp16 (the only GM form the second Matmul accepts), then fp32 accumulation again.
    Keeping the fp16 round of the intermediate in the reference matters: dropping it leaves a
    ~2^-11 relative perturbation on every row element, which after a K = 2048 reduction is ~0.02
    absolute on the output and therefore fails rtol = 2^-9 on the near-zero elements of any
    correct implementation."""
    c0 = a0.float() @ b0.float()
    if a0.shape[0] >= 512 or (a0.shape[0] == 128 and n0 >= 3072):
        # fp16-C0 arm (same m0 gate as the kernel's RunC0): C0 lands in GM as fp16, exactly the
        # tensor torch's mm returns, so the reference rounds it before the LayerNorm reads it back.
        c0 = c0.half().float()
    c0n = F.layer_norm(c0, (n0,), weight=gamma, bias=beta, eps=1e-6).half()
    return c0n.float() @ b1.float()


def _check_fp16(result, expected, record_property, label):
    assert result.shape == expected.shape
    assert result.dtype == torch.float16
    assert result.device.type == "npu"
    torch.npu.synchronize()
    actual = result.float().cpu()
    expected = expected.cpu()
    assert torch.isfinite(actual).all(), f"{label}: non-finite output"
    diff = (actual - expected).abs()
    threshold = ATOL + RTOL * expected.abs()
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    matched = (diff <= threshold).float().mean().item()
    max_abs_error = diff[finite].max().item() if finite.any() else 0.0
    # Mixed-tolerance standard 2.1.2: the case passes only when both the matched ratio and a
    # hard absolute-error cap hold. The cap is max(1e-1, 32 * ULP(g_low)), with g_low the golden
    # value at the largest-error point narrowed to the fp16 output dtype.
    worst = diff.masked_fill(~finite, -1.0).view(-1).argmax().item()
    g_low = np.float16(expected.view(-1)[worst].item())
    spacing = float(np.spacing(g_low))
    limit = max(1e-1, 32.0 * spacing) if np.isfinite(spacing) else float("inf")
    record_property("matched_ratio", matched)
    record_property("max_abs_error", max_abs_error)
    assert matched >= MATCHED_RATIO, (
        f"{label}: matched_ratio={matched:.4f} max_abs_error={max_abs_error}")
    assert max_abs_error <= limit, (
        f"{label}: max_abs_error={max_abs_error} > limit={limit} (g_low={g_low})")


@only_on_3510
@pytest.mark.parametrize("m0,k0,n0,m1", TASK_SET_SHAPES, ids=[str(i + 1) for i in range(len(TASK_SET_SHAPES))])
def test_matmul_layer_norm_matmul_task_set(m0, k0, n0, m1, record_property):
    """The fused single-launch operator against the mm + layer_norm + mm reference."""
    a0, b0, b1, gamma, beta = _make_inputs(m0, k0, n0, m1, torch.float16)
    result = torch_catlass.matmul_layer_norm_matmul(a0, b0, b1, gamma, beta)
    _check_fp16(result, _golden(a0, b0, b1, gamma, beta, n0), record_property, f"idx({m0},{k0},{n0},{m1})")


@only_on_3510
def test_matmul_layer_norm_matmul_storage_offset():
    """Views with a non-zero storage offset must read the view, not the storage base."""
    m0, k0, n0, m1 = TASK_SET_SHAPES[0]
    a0_full = torch.randn(m0 + 1, k0, dtype=torch.float16, device="npu")
    b0_full = torch.randn(n0 + 1, k0, dtype=torch.float16, device="npu")
    b1_full = torch.randn(m1 + 1, n0, dtype=torch.float16, device="npu")
    gamma_full = torch.randn(n0 + 8, dtype=torch.float32, device="npu")
    beta_full = torch.randn(n0 + 8, dtype=torch.float32, device="npu")
    # Row-major A0 view, dense column-major B views, and parameter-vector views. The offsets stay
    # 32B aligned so this case isolates the storage_offset question from address alignment.
    a0 = a0_full[1:]
    b0 = b0_full[1:].t()
    b1 = b1_full[1:].t()
    gamma = gamma_full[8:]
    beta = beta_full[8:]
    assert [t.storage_offset() for t in (a0, b0, b1, gamma, beta)] == [k0, k0, n0, 8, 8]

    out_view = torch_catlass.matmul_layer_norm_matmul(a0, b0, b1, gamma, beta)

    # The same logical data with a zero storage offset.
    a0c = a0.clone()
    b0c = torch.empty_strided((k0, n0), (1, k0), dtype=b0.dtype, device=b0.device)
    b0c.copy_(b0)
    b1c = torch.empty_strided((n0, m1), (1, n0), dtype=b1.dtype, device=b1.device)
    b1c.copy_(b1)
    gammac = gamma.clone()
    betac = beta.clone()
    assert [t.storage_offset() for t in (a0c, b0c, b1c, gammac, betac)] == [0, 0, 0, 0, 0]
    out_ref = torch_catlass.matmul_layer_norm_matmul(a0c, b0c, b1c, gammac, betac)

    torch.npu.synchronize()
    assert torch.equal(out_view.cpu(), out_ref.cpu()), "non-zero storage_offset was ignored"


@only_on_3510
def test_matmul_layer_norm_matmul_splitk_slice_span(record_property):
    """M0*M1 = 64 keeps the uniform split-K on (the %64 gate passes) and N0 = 2048 makes the
    factor 16, while one slice is 64 fp32 elements written at the 512B-aligned span (128).
    The fold must read that span; a tight 64-element read drops slices from the second one on."""
    m0, k0, n0, m1 = 1, 768, 2048, 64
    a0, b0, b1, gamma, beta = _make_inputs(m0, k0, n0, m1, torch.float16)
    result = torch_catlass.matmul_layer_norm_matmul(a0, b0, b1, gamma, beta)
    _check_fp16(result, _golden(a0, b0, b1, gamma, beta, n0), record_property, "splitk-span")

@only_on_3510
@pytest.mark.parametrize(
    "m0,k0,n0,m1",
    [
        # N0 = 120 is not even 32B aligned and 80 is not a whole number of fp32 vectors;
        # the row loop is vector-granular, so both are rejected.
        (128, 128, 120, 128),
        (128, 128, 80, 128),
        # Any zero-sized dimension is rejected before the kernel sees it.
        (0, 768, 2048, 768),
        (128, 0, 2048, 768),
        (128, 768, 0, 768),
        (128, 768, 2048, 0),
    ],
)
def test_matmul_layer_norm_matmul_domain_reject(m0, k0, n0, m1):
    """Out-of-domain shapes are rejected at the wrapper: an N0 row that is not vector
    granular (120 / 80) and any zero-sized dimension."""
    if 0 in (m0, k0, n0, m1):
        a0 = torch.empty((m0, k0), dtype=torch.float16, device="npu")
        b0 = torch.empty((k0, n0), dtype=torch.float16, device="npu")
        b1 = torch.empty((n0, m1), dtype=torch.float16, device="npu")
        gamma = torch.empty(n0, dtype=torch.float32, device="npu")
        beta = torch.empty(n0, dtype=torch.float32, device="npu")
    else:
        a0 = torch.randn((m0, k0), dtype=torch.float16, device="npu")
        b0 = torch.randn((n0, k0), dtype=torch.float16, device="npu").t()
        b1 = torch.randn((m1, n0), dtype=torch.float16, device="npu").t()
        gamma = torch.randn(n0, dtype=torch.float32, device="npu")
        beta = torch.randn(n0, dtype=torch.float32, device="npu")
    with pytest.raises(RuntimeError):
        torch_catlass.matmul_layer_norm_matmul(a0, b0, b1, gamma, beta)

