import torch
from torch import Tensor


def matmul_layer_norm_matmul(
    a0: Tensor,
    b0: Tensor,
    b1: Tensor,
    gamma: Tensor,
    beta: Tensor,
    outDType: str | torch.dtype | None = None,
) -> Tensor:
    """Run CATLASS ``C1 = LayerNorm(A0 @ B0, gamma, beta) @ B1`` in a single kernel.

    The first matmul, the row-wise LayerNorm over ``N0`` (eps fixed at 1e-6) and the second
    matmul run inside one Ascend 950 MIX launch; the intermediate ``C0`` / ``C0n`` live in a
    kernel-private workspace and are never materialised as tensors.

    Source: experimental/matmul/matmul_layer_norm_matmul (optest kernel 90).

    Args:
        a0: ``(M0, K0)`` float16, row-major.
        b0: ``(K0, N0)`` float16, dense column-major (``torch.randn(N0, K0).t()``).
        b1: ``(N0, M1)`` float16, dense column-major.
        gamma: ``(N0,)`` float32 LayerNorm weight.
        beta: ``(N0,)`` float32 LayerNorm bias.
        outDType: Output dtype; only float16 is supported. Defaults to ``a0.dtype``.

    Returns:
        ``(M0, M1)`` float16 tensor on the active NPU device.
    """
    if outDType is None:
        outDType = a0.dtype
    if isinstance(outDType, str):
        dtype_lower = outDType.lower()
        if dtype_lower in ("fp16", "float16"):
            outDType = torch.float16
        else:
            outDType = getattr(torch, dtype_lower, None)
    if outDType is None:
        raise ValueError(f"{outDType} is not a data type of torch")
    return torch.ops.catlass.matmul_layer_norm_matmul(a0, b0, b1, gamma, beta, outDType)
