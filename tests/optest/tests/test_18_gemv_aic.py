import pytest
import torch
import torch_npu

from common import only_on_2201

pytestmark = [only_on_2201, pytest.mark.skipif(
    torch_npu.npu.device_count() <= 0,
    reason="torch-catlass integration tests require an available Ascend NPU",
)]


@pytest.mark.parametrize("alpha,beta", [(1.0, 0.0), (0.0, 1.0), (0.5, -0.75)])
def test_gemv_aic(alpha, beta):
    import torch_catlass

    m, n = 128, 512

    a = torch.randn(m, n, dtype=torch.float32, device="npu")
    x = torch.randn(n, dtype=torch.float32, device="npu")

    y = torch.randn(m, dtype=torch.float32, device="npu")
    result = torch_catlass.gemv_aic(a, x, y, "float32", alpha=alpha, beta=beta)
    expected = alpha * torch.matmul(a.cpu(), x.cpu()) + beta * y.cpu()

    assert result.shape == (m,)
    assert result.dtype == torch.float32
    assert result.device.type == "npu"

    result = result.cpu()
    if alpha == 0.0:
        assert torch.equal(result, expected)
    rtol = 1e-2
    atol = 1e-2
    assert torch.allclose(result, expected, rtol=rtol, atol=atol), (
        f"Results not close (alpha={alpha}, beta={beta}): max diff = {(result - expected).abs().max().item()}"
    )

def test_gemv_aic_temporary_inputs():
    import torch_catlass

    generator = torch.Generator().manual_seed(123)
    for m, n in [(1024, 512), (2048, 513), (2048, 512)]:
        a = torch.randn(m, n, generator=generator)
        x = torch.randn(n, generator=generator)
        y = torch.randn(m, generator=generator)
        result = torch_catlass.gemv_aic(a.npu(), x.npu(), y.npu(), "float32", 0.75, -0.6)
        expected = 0.75 * (a @ x) - 0.6 * y
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
