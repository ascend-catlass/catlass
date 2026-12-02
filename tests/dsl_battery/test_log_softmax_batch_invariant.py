"""log_softmax batch invariance: one input, three partitions, bitwise equal."""

import pytest

pytestmark = pytest.mark.npu


def test_batch_invariant(device: int) -> None:
    import example_runner
    import torch
    import torch_npu  # noqa: F401

    ls = example_runner.load_example(
        example_runner.resolve_script("tla/kernel/vec/log_softmax_batch_invariant/log_softmax_batch_invariant.py")
    )

    torch.manual_seed(0)
    torch.npu.set_device(device)
    dev = f"npu:{device}"
    # 513 = 512 batched rows (full groups) plus one remainder row.
    x = torch.randn(513, 1024, dtype=torch.float32, device=dev)
    g = torch.randn_like(x)

    y_full = ls.log_softmax_dsl(x)
    dx_full = ls.log_softmax_bwd_dsl(y_full, g)

    y_512 = ls.log_softmax_dsl(x[:512])
    dx_512 = ls.log_softmax_bwd_dsl(y_512, g[:512])
    assert torch.equal(y_512, y_full[:512])
    assert torch.equal(dx_512, dx_full[:512])

    y_rows = torch.cat([ls.log_softmax_dsl(x[i : i + 1]) for i in range(513)])
    dx_rows = torch.cat([ls.log_softmax_bwd_dsl(y_rows[i : i + 1], g[i : i + 1]) for i in range(513)])
    assert torch.equal(y_rows, y_full)
    assert torch.equal(dx_rows, dx_full)
