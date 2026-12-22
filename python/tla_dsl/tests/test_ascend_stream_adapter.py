from __future__ import annotations


import pytest

from catlass.base_dsl.runtime.ascend_stream_adapter import as_stream
from catlass.execution import TlaRuntimeUnavailableError


class _FakeTorchStream:
    def __init__(self, handle: int, device: int | None = None) -> None:
        self.npu_stream = handle
        if device is not None:
            self.device = device


def test_as_stream_accepts_int() -> None:
    assert as_stream(42, device=0) == 42


def test_as_stream_accepts_torch_like_stream() -> None:
    assert as_stream(_FakeTorchStream(99), device=0) == 99


def test_as_stream_rejects_stream_from_another_device() -> None:
    with pytest.raises(TlaRuntimeUnavailableError, match="stream belongs to device 2"):
        as_stream(_FakeTorchStream(99, device=2), device=1)


def test_fast_launch_uses_raw_getters_when_torch_npu_loaded(monkeypatch) -> None:
    """With ``torch_npu`` imported the raw C getters answer for the live
    stream/device (no Stream object); models the fast path with fakes.
    """
    import sys
    import types

    from catlass.base_dsl.runtime import ascend_stream_adapter as adapter

    fake_c = types.SimpleNamespace(
        _npu_getCurrentRawStream=None,
        _npu_getDevice=lambda: 3,
    )
    handles = {"stream": 4242}

    def _raw_stream(device):
        return handles["stream"] + int(device)

    fake_c._npu_getCurrentRawStream = _raw_stream
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    monkeypatch.setitem(sys.modules, "torch_npu._C", fake_c)
    monkeypatch.setattr(adapter, "_RAW_GETTERS", {})

    assert adapter.current_device() == 3
    assert adapter.current_stream(1) == 4243
    # The handle is read live on every call (only the getter binding is
    # resolved once): a stream switch is picked up by the next call.
    handles["stream"] = 9999
    assert adapter.current_stream(1) == 10000


def test_fast_launch_falls_back_when_raw_stream_fails_or_returns_zero(
    monkeypatch,
) -> None:
    """A failing or zero raw stream getter falls back to the torch wrapper."""
    import sys
    import types

    from catlass.base_dsl.runtime import ascend_stream_adapter as adapter

    class _TorchStream:
        npu_stream = 77

    fake_npu = types.SimpleNamespace(current_stream=lambda _device: _TorchStream())
    fake_torch = types.ModuleType("torch")
    fake_torch.npu = fake_npu
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    def _boom(_device):
        raise RuntimeError("boom")

    for raw in (_boom, lambda _device: 0):
        fake_c = types.SimpleNamespace(
            _npu_getCurrentRawStream=raw, _npu_getDevice=lambda: 3
        )
        monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
        monkeypatch.setitem(sys.modules, "torch_npu._C", fake_c)
        monkeypatch.setattr(adapter, "_RAW_GETTERS", {})
        assert adapter.current_stream(0) == 77


def test_fast_launch_falls_back_to_env_device_when_raw_device_fails(
    monkeypatch,
) -> None:
    import sys
    import types

    from catlass.base_dsl.runtime import ascend_stream_adapter as adapter

    def _raw(_args):
        raise RuntimeError("boom")

    fake_c = types.SimpleNamespace(_npu_getCurrentRawStream=_raw, _npu_getDevice=_raw)
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    monkeypatch.setitem(sys.modules, "torch_npu._C", fake_c)
    monkeypatch.setattr(adapter, "_RAW_GETTERS", {})
    monkeypatch.setenv("CATLASS_DSL_NPU_DEVICE", "2")
    monkeypatch.setitem(sys.modules, "torch", None)

    assert adapter.current_device() == 2
