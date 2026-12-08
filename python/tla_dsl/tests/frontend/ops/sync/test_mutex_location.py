import inspect

import catlass.tla as tla
from catlass.execution_lowering import lower_jit_to_tlair_module_by_execution


@tla.kernel
def mutex_locations():
    buf = tla.mutex(resource="ub", id=0)
    with tla.vector():
        buf.lock(pipe=tla.pipes.MTE2)
        buf.unlock(pipe=tla.pipes.MTE2)
        buf.lock(pipe=tla.pipes.VECTOR)
        buf.unlock(pipe=tla.pipes.VECTOR)


def test_mutex_methods_keep_each_kernel_call_site():
    lowered = lower_jit_to_tlair_module_by_execution(mutex_locations.fn, kind="kernel")
    kernel = lowered.module.body.operations[0]
    vector = next(
        op
        for op in kernel.regions[0].blocks[0].operations
        if op.operation.name == "tla.vector"
    )
    ops = [
        op
        for op in vector.regions[0].blocks[0].operations
        if op.operation.name in ("tla.mutex_lock", "tla.mutex_unlock")
    ]
    source, first = inspect.getsourcelines(mutex_locations.fn)
    calls = [
        (number, line)
        for number, line in enumerate(source, first)
        if line.strip().startswith("buf.")
    ]
    assert len(ops) == len(calls) == 4
    for op, (number, line) in zip(ops, calls, strict=True):
        assert op.operation.name == (
            "tla.mutex_lock" if "buf.lock(" in line else "tla.mutex_unlock"
        )
        assert f'"{__file__}":{number}:' in str(op.location)
