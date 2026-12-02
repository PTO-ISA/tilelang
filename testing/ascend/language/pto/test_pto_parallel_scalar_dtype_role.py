"""Role-aware dtype admission for Parallel expressions (bishengir pattern).

A dtype is legal *for a role*: a lane-uniform 64-bit integer may name or offset
an address or feed scalar arithmetic (the backend scalarizes it), but it can
never be a vector element. The address side of the same policy (the multi-buffer
write counter) is covered by ``test_pto_parallel_write_counter.py``; these cases
pin the value side: casts and scalar arithmetic.
"""

from contextlib import contextmanager

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.target import normalize_pto_target
from tilelang.engine.lower import lower

pytestmark = pytest.mark.pto


@contextmanager
def _capture_vectorize():
    captured = {}
    original = ascend_transform.VectorizeParallelToPTO

    def factory():
        transform = original()

        def run(mod):
            result = transform(mod)
            captured["after"] = result
            return result

        return run

    ascend_transform.VectorizeParallelToPTO = factory
    try:
        yield captured
    finally:
        ascend_transform.VectorizeParallelToPTO = original


def scalar_cast_kernel(combine=False):
    """One or two external int64 scalars, cast to int32 inside the vector body."""

    @T.prim_func
    def kernel(
        A: T.Tensor((256,), "int32"),
        C: T.Tensor((256,), "int32"),
        n: T.int64,
        m: T.int64,
    ):
        with T.Kernel(1):
            a = T.alloc_shared((256,), "int32")
            c = T.alloc_shared((256,), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    if combine:
                        c[i] = a[i] + T.cast(n + m, "int32")
                    else:
                        c[i] = a[i] + T.cast(n, "int32")
            T.copy(c, C)

    return kernel


def int64_vector_kernel():
    """A 64-bit vector element has no PTO element form and stays rejected."""

    @T.prim_func
    def kernel(A: T.Tensor((256,), "int64"), B: T.Tensor((256,), "int64")):
        with T.Kernel(1):
            a = T.alloc_shared((256,), "int64")
            b = T.alloc_shared((256,), "int64")
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    b[i] = a[i]
            T.copy(b, B)

    return kernel


def _lower(func):
    with _capture_vectorize() as captured:
        lower(func, target=normalize_pto_target("pto"))
    return captured


@pytest.mark.parametrize("combine", [False, True], ids=["single", "add"])
def test_int64_scalar_value_is_admitted(combine):
    """A lane-uniform 64-bit scalar cast to int32 is a legal scalar value."""
    cached = tilelang.is_cache_enabled()
    tilelang.disable_cache()
    try:
        captured = _lower(scalar_cast_kernel(combine=combine))
    finally:
        if cached:
            tilelang.enable_cache()
    after = str(captured["after"])
    # Scalar admission must not become a vector op: no gather/scatter and no
    # 64-bit vector element is produced.
    assert "vgather" not in after
    assert "vscatter" not in after


def test_int64_vector_access_still_rejected():
    """The scalar role must not leak into the element rule."""
    with pytest.raises(tvm.error.InternalError, match="8/16/32-bit"):
        _lower(int64_vector_kernel())
