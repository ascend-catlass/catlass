import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


@tla.kernel
def _restore(out: tla.Tensor, mode: tla.Constexpr):
    with tla.vector():
        flag = tla.arch.get_saturation_mode(mode)
        if flag:
            out[0] = 1
        tla.arch.set_saturation_mode(mode, not flag)
        tla.arch.set_saturation_mode(mode, flag)


@tla.kernel
def _invalid_value(value: tla.Constexpr):
    with tla.vector():
        tla.arch.set_saturation_mode(tla.params.SaturationMode.INT, value)


@tla.kernel
def _invalid_region():
    tla.arch.get_saturation_mode(tla.params.SaturationMode.INT)


@pytest.mark.parametrize("mode", list(tla.params.SaturationMode))
def test_runtime_values_stage_in_control_flow(mode):
    out = make_fake_tensor(tla.Int32, (8,), (1,))
    _restore.dump_mlir(type_args=(out, mode))


def test_invalid_mode():
    out = make_fake_tensor(tla.Int32, (8,), (1,))
    with pytest.raises(Exception, match=r"mode must be a tla.params.SaturationMode"):
        _restore.dump_mlir(type_args=(out, 48))


def test_enabled_requires_boolean():
    with pytest.raises(Exception, match="enabled must be a Python bool or tla.Bool"):
        _invalid_value.dump_mlir(type_args=(1,))


def test_requires_scalar_core_region():
    with pytest.raises(Exception, match=r"must be nested inside"):
        _invalid_region.dump_mlir(type_args=())


@tla.kernel
def _lazy_strategy_compare(out: tla.Tensor, enabled: tla.Int32):
    with tla.vector():
        saved = tla.arch.get_saturation_strategy()
        global_mode = tla.params.OverrideStrategy.USE_GLOBAL
        if enabled != 0 and saved == global_mode:
            out[0] = 1
        if global_mode != saved:
            out[1] = 1
        tla.arch.set_saturation_strategy(saved)


def test_runtime_lazy_strategy_comparison():
    out = make_fake_tensor(tla.Int32, (8,), (1,))
    _lazy_strategy_compare.dump_mlir(type_args=(out, tla.Int32(1)))


@tla.kernel
def _invalid(value: tla.Constexpr):
    with tla.vector():
        tla.arch.set_saturation_strategy(value)


def test_strategy_requires_typed_value():
    with pytest.raises(
        Exception, match=r"strategy must be a tla.params.OverrideStrategy"
    ):
        _invalid.dump_mlir(type_args=(1,))
