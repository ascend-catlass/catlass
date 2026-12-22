import pytest
import torch
import torch_npu

from common import only_on_2201

pytestmark = [only_on_2201, pytest.mark.skipif(
    torch_npu.npu.device_count() <= 0,
    reason="torch-catlass integration tests require an available Ascend NPU",
)]


def test_group_gemm():
    import torch_catlass

    shapes = [(128, 256, 256), (256, 512, 512), (384, 256, 768)]
    # Exactly representable data separates packing and residual errors from FP16 rounding.
    a = torch.cat([torch.full((m * k,), i + 1, dtype=torch.float16) for i, (m, n, k) in enumerate(shapes)])
    b = torch.ones(sum(k * n for m, n, k in shapes), dtype=torch.float16)
    x = (torch.arange(sum(m * n for m, n, k in shapes)) % 7).half()
    alpha = torch.tensor([0.5, -0.25, 0.0])
    beta = torch.tensor([0.25, -0.5, 1.0])
    buffers = [v.npu() for v in (a, b, x, alpha, beta)]
    result = torch_catlass.group_gemm(*buffers, shapes)
    assert result.dtype == torch.float16 and result.device == buffers[0].device
    chunks = x.split([m * n for m, n, k in shapes])
    expected = torch.cat([alpha[i] * (i + 1) * k + beta[i] * chunks[i]
                          for i, (_, _, k) in enumerate(shapes)])
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="Short buffer"):
        torch_catlass.group_gemm(buffers[0][:-1], *buffers[1:], shapes)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
