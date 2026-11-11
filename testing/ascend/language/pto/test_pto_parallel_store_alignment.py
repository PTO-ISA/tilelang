"""Parallel stores with serial bounds and padded version slots."""

import pytest

from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.engine.lower import lower


@pytest.mark.pto
@pytest.mark.parametrize("stride", [16, 17])
def test_conditional_versioned_store_uses_inner_serial_loop_bounds(stride):
    @T.prim_func
    def kernel(A: T.Tensor((128,), "float16"), C: T.Tensor((2, 257), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float16")
            y = T.alloc_shared((2, 257), "float16")
            T.annotate_manual_multi_buffer(y)
            T.copy(A, x)
            T.copy(C[0, :], y[0, :])
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    for t in T.serial(3):
                        if i < 16:
                            y[0, stride * t + i] = x[i]
            T.copy(y[0, :], C[0, :])

    target = normalize_pto_target("pto")
    with target:
        if stride == 17:
            with pytest.raises(tvm.error.TVMError, match="cannot prove destination alignment"):
                lower(kernel, target=target)
            return
        source = lower(kernel, target=target).kernel_source
    mask = next(line.split("=")[0].strip() for line in source.splitlines() if "pto.vmi.vand(" in line)
    (store,) = [line for line in source.splitlines() if "pto.vmi.vstore(" in line]
    assert "pto.vmi.vscatter(" not in source
    assert store.endswith(f", {mask})")


@pytest.mark.pto
@pytest.mark.parametrize("stride", [16, 17])
def test_2d_conditional_versioned_store_uses_inner_serial_loop_bounds(stride):
    @T.prim_func
    def kernel(A: T.Tensor((2, 128), "float16"), C: T.Tensor((2, 513), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((2, 128), "float16")
            y = T.alloc_shared((2, 513), "float16")
            T.annotate_manual_multi_buffer(y)
            T.copy(A, x)
            T.copy(C[0, :], y[0, :])
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(2, 128):
                    for t in T.serial(3):
                        if j < 16:
                            y[0, 256 * i + stride * t + j] = x[i, j]
            T.copy(y[0, :], C[0, :])

    target = normalize_pto_target("pto")
    with target:
        source = lower(kernel, target=target).kernel_source
    (store,) = [line for line in source.splitlines() if "pto.vmi.vstore(" in line or "pto.vmi.vscatter(" in line]
    if stride == 16:
        mask = next(line.split("=")[0].strip() for line in source.splitlines() if "pto.vmi.vand(" in line)
        assert "pto.vmi.vstore(" in store
        assert store.endswith(f", {mask})")
    else:
        # Only the outer axis (i) is legal, so `if j < 16` stays a scalar guard.
        assert "pto.vmi.vscatter(" in store
        assert "if " in source


@pytest.mark.pto
def test_2d_b16_indexed_access_uses_inner_serial_loop_bounds():
    @T.prim_func
    def kernel(A: T.Tensor((4, 128), "float16"), C: T.Tensor((4, 512), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((4, 128), "float16")
            y = T.alloc_shared((4, 512), "float16")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(4, 128):
                    for t in T.serial(2):
                        y[i, 2 * j + t] = x[i, j]
            T.copy(y, C)

    target = normalize_pto_target("pto")
    with target:
        source = lower(kernel, target=target).kernel_source
    assert "pto.vmi.vscatter(" in source
