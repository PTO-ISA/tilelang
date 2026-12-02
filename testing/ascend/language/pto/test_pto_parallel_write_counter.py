"""Multi-buffer write-counter access from a T.Parallel body (PTO-ISA/tilelang#66).

A ``(N, "write_counter")`` storage keeps its version counter in an ``int64``
``local.var``; the materialized access therefore selects its slot with
``Cast(int32, counter[0] % N)`` inside the vector body. The counter is a scalar
address selector, not a vector element, so it must pass verification while a
64-bit vector load/store/broadcast must not.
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

NUM_TOKENS = 64
H = 512
H_BLK = 512
CORES = 8


@contextmanager
def _capture_passes():
    """Capture the module Verify sees and the module Vectorize returns."""
    captured = {}
    originals = {}
    for name in ("VerifyParallelToPTO", "VectorizeParallelToPTO"):
        original = getattr(ascend_transform, name)
        originals[name] = original

        def factory(original=original, name=name):
            transform = original()

            def run(mod):
                captured[name + "_before"] = mod
                result = transform(mod)
                captured[name + "_after"] = result
                return result

            return run

        setattr(ascend_transform, name, factory)
    try:
        yield captured
    finally:
        for name, original in originals.items():
            setattr(ascend_transform, name, original)


def carry_kernel(mode=None):
    """Conditional write of a versioned UB buffer, read by the next access.

    ``mode=None`` keeps the plain version count; a string selects an explicit
    indexing mode. The write is guarded by ``pid % 2 == 0``, so the value must
    survive iterations without a write -- the carry semantics write_counter
    exists for.
    """

    @T.prim_func
    def kernel(
        x: T.Tensor((NUM_TOKENS, H), T.bfloat16),
        y: T.Tensor((NUM_TOKENS, H), T.bfloat16),
    ):
        with T.Kernel(CORES) as core_id:
            tmp_ub = T.alloc_shared((H_BLK,), T.bfloat16)
            ub = T.alloc_shared((H_BLK,), T.bfloat16)
            out_ub = T.alloc_shared((H_BLK,), T.bfloat16)
            T.annotate_buffer_versions(
                {
                    tmp_ub: 2,
                    ub: 2 if mode is None else (2, mode),
                    out_ub: 2,
                }
            )
            for pid in T.Persistent([NUM_TOKENS], CORES, core_id, group_size=1, num_stages=2):
                T.copy(x[pid, 0], tmp_ub)
                if pid % 2 == 0:
                    with T.SimdVF():
                        for i in T.Parallel(H_BLK):
                            ub[i] = tmp_ub[i]
                with T.SimdVF(lanes=128):
                    for i in T.Parallel(H_BLK):
                        out_ub[i] = ub[i]
                T.copy(out_ub, y[pid, 0])

    return kernel


def test_write_counter_index_compiles():
    """#66: the int64 counter is admitted as a scalar address selector."""
    cached = tilelang.is_cache_enabled()
    tilelang.disable_cache()
    try:
        with _capture_passes() as captured:
            lower(carry_kernel("write_counter"), target=normalize_pto_target("pto"))
    finally:
        if cached:
            tilelang.enable_cache()

    before = str(captured["VerifyParallelToPTO_before"])
    # The counter really is an int64 local.var and the slot selector keeps the
    # 64-bit modulo with an int32 cast after it (never before).
    assert "version_counter" in before
    assert 'scope="local.var"' in before or "scope='local.var'" in before
    assert "int64" in before
    assert "%" in before

    after = str(captured["VectorizeParallelToPTO_after"])
    # The versioned access stays a contiguous vector access: an indexed
    # (gather/scatter) lowering would mean the scalar selector was lost.
    assert "vgather" not in after
    assert "vscatter" not in after


def test_write_counter_keeps_carry_semantics():
    """The write is guarded; only the write advances the counter."""
    cached = tilelang.is_cache_enabled()
    tilelang.disable_cache()
    try:
        with _capture_passes() as captured:
            lower(carry_kernel("write_counter"), target=normalize_pto_target("pto"))
    finally:
        if cached:
            tilelang.enable_cache()

    before = str(captured["VerifyParallelToPTO_before"])
    advances = [line for line in before.splitlines() if "version_counter" in line and "+" in line and "int64(1)" in line]
    # The write guard owns the slot transition: the counter is reset to -1 once
    # and advanced by exactly one per owner-loop iteration.
    assert len(advances) == 1, before


def private_index_kernel():
    """A Parallel-private value selects a UB address -- must stay rejected."""

    @T.prim_func
    def kernel(A: T.Tensor((256,), "float32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((256,), "float32")
            c = T.alloc_shared((256,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    idx = T.alloc_var("int32", init=0)
                    idx = i % 7
                    c[i] = a[idx]
            T.copy(c, C)

    return kernel


def test_private_local_index_still_rejected():
    """Only outer-scope local storage may select an address."""
    with pytest.raises(tvm.error.InternalError, match="Parallel-private local value"):
        lower(private_index_kernel(), target=normalize_pto_target("pto"))


def int64_vector_kernel():
    """A 64-bit vector load/store has no element form and must stay rejected."""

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


def test_int64_vector_access_still_rejected():
    """The scalar admission must not leak into the vector element rule."""
    with pytest.raises(tvm.error.InternalError, match="8/16/32-bit"):
        lower(int64_vector_kernel(), target=normalize_pto_target("pto"))
