import torch
from torch import Tensor


def group_gemm(mat1: Tensor, mat2: Tensor, residual: Tensor, alpha: Tensor,
               beta: Tensor, problem_shapes: list) -> Tensor:
    """Compute packed D_i = alpha_i A_i @ B_i + beta_i X_i on the current NPU.

    Pass flat, contiguous row-major FP16 buffers, FP32 coefficient vectors and
    1..32 (M, N, K) triples aligned to (128, 256, 256). Returns flat FP16 D.
    """
    if any(len(shape) != 3 for shape in problem_shapes):
        raise ValueError("Each group requires (m, n, k)")
    dims = [dim for shape in problem_shapes for dim in shape]
    return torch.ops.catlass.group_gemm(mat1, mat2, residual, alpha, beta, dims)
