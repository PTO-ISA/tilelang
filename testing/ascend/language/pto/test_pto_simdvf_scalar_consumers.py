"""Consumers of scalar and one-lane values across Parallel units."""

import pytest
from tilelang import tvm
from tilelang.ascend import language as T

from testing.ascend.language.pto.test_pto_parallel_vectorize_structure import _lower_capture, _vmi_calls

pytestmark = pytest.mark.pto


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


@pytest.mark.parametrize("use", ["direct", "bound", "inline", "scalar"])
def test_region_load_address(use):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32"), alpha: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.float32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                if use == "inline":
                    y[0] = x[T.cast(x[1] * alpha, T.int32)]
                elif use == "scalar":
                    y[0] = x[k] + 1.0
                else:
                    idx = T.bind(T.cast(x[1] * alpha, T.int32))
                    if use == "direct":
                        y[0] = x[idx]
                    else:
                        value = T.bind(x[idx])
                        for i in T.Parallel(128):
                            y[i] = x[i] + value
            T.copy(y, Y)

    if use == "scalar":
        _lower_capture(main)
    else:
        with pytest.raises(Exception, match="VerifyParallelToPTO.*region-level buffer address.*reload it as a scalar of the same type"):
            _lower_capture(main)


@pytest.mark.parametrize(
    "use,diagnostic",
    [
        ("store", "region-level buffer address"),
        ("store_mod", "region-level buffer address"),
        ("min", "serial loop min"),
        ("extent", "serial loop extent"),
        ("inner_min", "T.serial shell lower bound"),
        ("inner_extent", "T.serial shell extent"),
        ("inner_mod", "T.serial shell extent"),
        ("integer", None),
        ("nested_integer", None),
    ],
)
def test_inline_scalar_consumers(use, diagnostic):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), alpha: T.float32, n: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                # Keep the cast inline and the rest of the VF free of float math.
                if use == "store":
                    y[T.cast(x[1] * alpha, T.int32, round="rp")] = x[0]
                if use == "store_mod":
                    y[T.cast(x[1] * alpha, T.int32, round="rm") % 4] = x[0]
                if use == "min":
                    for j in T.serial(T.cast(alpha, T.int32, round="rp"), 128):
                        y[j] = x[j]
                if use == "extent":
                    for j in T.serial(T.cast(x[1] * alpha, T.int32, round="rp")):
                        y[j] = x[j]
                if use == "inner_min":
                    for i in T.Parallel(128):
                        for j in T.serial(T.cast(alpha, T.int32, round="rp"), 2):
                            y[i] = x[128 * j + i]
                if use == "inner_extent":
                    for i in T.Parallel(128):
                        for j in T.serial(T.cast(alpha, T.int32, round="rp")):
                            y[i] = x[128 * j + i]
                if use == "inner_mod":
                    for i in T.Parallel(128):
                        for j in T.serial((T.cast(alpha, T.int32, round="rp") % 2) + 1):
                            y[i] = x[128 * j + i]
                if use == "integer":
                    for j in T.serial(n):
                        y[j % 4] = x[j]
                if use == "nested_integer":
                    for i in T.Parallel(128):
                        for k in T.serial(n):
                            for j in T.serial(k + 1):
                                y[i] = x[128 * j + i]
            T.copy(y, Y)

    if diagnostic is None:
        _lower_capture(main)
    else:
        with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*{diagnostic}.*reload it as a scalar of the same type"):
            _lower_capture(main)
