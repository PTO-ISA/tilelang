"""Consumers of scalar and one-lane values across Parallel units."""

import pytest
from tilelang.ascend import language as T

from testing.ascend.language.pto.test_pto_parallel_vectorize_structure import _lower_capture, _vmi_calls

pytestmark = pytest.mark.pto


def index_kernel(consumer):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            saved = T.alloc_shared((1,), T.int32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                acc = T.alloc_reducer((1,), T.float32, op="max")
                result = T.alloc_local((1,), T.float32)
                T.reducer_init(acc)
                for i in T.Parallel(128):
                    T.reducer_update(acc[0], x[i])
                T.finalize_reducer(acc, result)
                if consumer == "inline_result":
                    for i in T.Parallel(128):
                        y[i] = x[(i + T.cast(result[0], T.int32)) % 128]
                elif consumer == "inline_product":
                    for i in T.Parallel(128):
                        y[i] = x[(i + T.cast(alpha * T.float32(0.25), T.int32)) % 128]
                else:
                    idx = T.bind(T.cast(result[0] * alpha, T.int32))
                    if consumer == "serial":
                        for r in T.serial(idx):
                            for i in T.Parallel(128):
                                y[i] = x[i + r]
                    elif consumer == "readback":
                        saved[0] = idx
                    else:
                        for i in T.Parallel(128):
                            if consumer == "base":
                                y[i] = x[i + idx]
                            elif consumer == "gather":
                                y[i] = x[(i + idx) % 128]
                            else:
                                y[i] = T.cast(i + idx, T.float32)
            if consumer == "readback":
                with T.SimdVF(lanes=128):
                    for i in T.Parallel(128):
                        y[i] = x[(saved[0] % 2) * 128 + i]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("consumer", ["alu", "gather", "readback", "base", "serial", "inline_result", "inline_product"])
def test_cast_result_consumers(consumer):
    reject = consumer in ("base", "serial")
    mod, error = _lower_capture(index_kernel(consumer), expect_error=reject)
    if reject:
        assert "VerifyParallelToPTO" in str(error) and "reload it as a scalar of the same type" in str(error)
        return
    ops = _vmi_calls(mod)
    converted = [c for c in ops["tl.vmi.vcvt"] if str(c.dtype) == "int32"]
    assert len(converted) == 1
    if consumer == "readback":
        assert any(len(s.args) == 3 and str(s.args[0].dtype) == "int32" for s in ops["tl.vmi.vstore"])
    else:
        assert any(b.args[0].dtype.lanes == 1 and str(b.dtype) == "int32x128" for b in ops["tl.vmi.vbrc"])
        assert bool(ops.get("tl.vmi.vgather")) == (consumer in ("gather", "inline_result", "inline_product"))


def integer_row_kernel():
    @T.prim_func
    def main(X: T.Tensor((4, 128), "int32"), Y: T.Tensor((4, 128), "int32"), step: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((4, 128), T.int32)
            y = T.alloc_shared((4, 128), T.int32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                row = T.alloc_var(T.int32, init=0)
                boundary = T.alloc_var(T.int32, init=step)
                for r in T.serial(4):
                    if r >= boundary:
                        row += 1
                        boundary += step
                    for i in T.Parallel(128):
                        y[r, i] = x[row, i]
            T.copy(y, Y)

    return main


def test_integer_row_uses_contiguous_load():
    mod, _ = _lower_capture(integer_row_kernel())
    ops = _vmi_calls(mod)
    assert len(ops["tl.vmi.vload"]) == 1 and "tl.vmi.vgather" not in ops
    assert "tl.vmi.vadd" not in ops
