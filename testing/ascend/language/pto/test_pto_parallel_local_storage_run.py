"""A5 numerical checks for mutable one-lane and full-width locals."""

from contextlib import nullcontext

import pytest
import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from testing.ascend.language.pto.test_pto_parallel_local_storage import (
    OFFSET_CASES,
    bool_kernel,
    offset_kernel,
    vector_writeback_kernel,
    cycle_kernel,
    fp8_zero_kernel,
    lifetime_kernel,
    point_kernel,
    row_kernel,
    standalone_slot,
    tile_ops_kernel,
    vector_kernel,
)

pytestmark = pytest.mark.pto


@pytest.mark.parametrize("standalone,reset", [(False, False), (True, False), (True, True)])
def test_slot_lifetime(standalone, reset, monkeypatch):
    # The two allocation forms have identical DSL before the test's TIR edit.
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    with standalone_slot() if standalone else nullcontext():
        kernel = tilelang.compile(lifetime_kernel(reset), target="pto", out_idx=1)
    a = torch.ones(64, dtype=torch.int32)
    expected = torch.cat([a, a if standalone else 2 * a])
    assert torch.equal(kernel(a.npu()).cpu(), expected)


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("dims", [1, 4])
@pytest.mark.parametrize("site", ["before", "inside", "direct"])
def test_row_bind(array, dims, site):
    kernel = tilelang.compile(row_kernel(array, dims, site), target="pto", out_idx=1)
    a = torch.arange(128 * dims, dtype=torch.int32)
    for start in (0, 1):
        assert torch.equal(kernel(a.npu(), start, 1.0).cpu(), a.reshape(2, -1)[start])


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("case", OFFSET_CASES)
def test_bound_scalar_offset(array, case):
    kernel = tilelang.compile(offset_kernel(array, case), target="pto", out_idx=1)
    size = 128 if case in ("inner", "outer") else 64
    a = torch.arange(3 * size, dtype=torch.int32)
    for start in (0, 1):
        row = start + int(case in ("add", "compound", "nested"))
        assert torch.equal(kernel(a.npu(), start, 64).cpu(), a.reshape(3, size)[row])


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("dtype, bind", [("bfloat16", False), ("bfloat16", True), ("float16", False), ("float32", False)])
def test_single_iteration_vector_writeback(array, dtype, bind):
    kernel = tilelang.compile(vector_writeback_kernel(array, dtype, bind), target="pto", out_idx=1)
    a = torch.arange(128, dtype=getattr(torch, dtype))
    expected = a[:64].clone()
    expected[0] = a[64]
    assert torch.equal(kernel(a.npu()).cpu(), expected)


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_point_result(array, single):
    kernel = tilelang.compile(point_kernel(array, single), target="pto", out_idx=1)
    a = torch.arange(64, dtype=torch.float32) + 2
    expected = torch.full_like(a, 2 if single else 6)
    expected[0] = 6
    assert torch.equal(kernel(a.npu(), 3.0).cpu(), expected)


def test_loop_fixed_point():
    kernel = tilelang.compile(cycle_kernel(), target="pto", out_idx=0)
    for count in (0, 1, 3):
        for sign in (-1.0, 1.0):
            expected = max(count - 1, 0) if sign > 0 else 0
            assert torch.equal(kernel(count, sign).cpu(), torch.full((64,), expected, dtype=torch.int32))


@pytest.mark.parametrize("mode", ["snapshot", "copy", "mul", "mask", "cast"])
def test_vector_between_units(mode):
    kernel = tilelang.compile(vector_kernel(mode), target="pto", out_idx=1)
    a = torch.arange(128, dtype=torch.float32)
    if mode == "cast":
        a += 0.001
    x = torch.cat([a[64:100], a[36:64]])
    for alpha in (2.0, -2.0):
        expected = x
        if mode == "mul":
            expected = x * (alpha * 3)
        elif mode == "mask" and alpha > 0:
            expected = x + 1
        elif mode == "cast":
            expected = x.half().float()
        torch.testing.assert_close(kernel(a.npu(), alpha, 3.0).cpu(), expected, rtol=0, atol=0)


def _counter_kernel(array, loop, add):
    @T.prim_func
    def main(B: T.Tensor((64,), "int32"), n: T.int32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "int32")
            with T.SimdVF(lanes=64):
                if array:
                    row = T.alloc_local((1,), "int32")
                    row[0] = 2
                else:
                    row = T.alloc_var("int32", init=2)
                if loop == "for":
                    for j in T.serial(n):
                        if array:
                            row[0] = j + add
                        else:
                            row = j + add
                else:
                    k = T.alloc_var("int32", init=0)
                    while k < n:
                        if array:
                            row[0] = k + add
                        else:
                            row = k + add
                        k += 1
                for i in T.Parallel(64):
                    b[i] = row[0] if array else row
            T.copy(b, B)

    return main


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("loop", ["for", "while"])
@pytest.mark.parametrize("add", [0, 7])
def test_last_counter_value(array, loop, add):
    kernel = tilelang.compile(_counter_kernel(array, loop, add), target="pto", out_idx=0)
    for n in (0, 1, 3, 4, 5):
        assert torch.all(kernel(n).cpu() == (n - 1 + add if n else 2))


def test_sinkhorn_local_only_units():
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32"), n: T.int32):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                x = T.alloc_var("float32")
                y = T.alloc_local((1,), "float32")
                for i in T.Parallel(64):
                    x = a[i]
                for _ in T.serial(n):
                    for _i in T.Parallel(64):
                        y[0] = x * 2
                    for _j in T.Parallel(64):
                        x = y[0] + 1
                for i in T.Parallel(64):
                    b[i] = x
            T.copy(b, B)

    kernel = tilelang.compile(main, target="pto", out_idx=1)
    a = torch.arange(64, dtype=torch.float32)
    for n in (0, 1, 3):
        assert torch.equal(kernel(a.npu(), n).cpu(), (a + 1) * (2**n) - 1)


@pytest.mark.parametrize("tail", [63, 64])
def test_mask_condition_survives_slot_update(tail):
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32"), alpha: T.float32, enable: T.float32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "float32")
            T.copy(A, b)
            with T.SimdVF(lanes=64):
                s = T.alloc_var("float32", init=alpha)
                x = T.alloc_var("float32", init=10.0)
                if enable > 0:
                    if s > 0:
                        s = s - 2
                        for _i in T.Parallel(36):
                            x = 20.0
                        x = x + s
                    else:
                        x = x + 2
                for i in T.Parallel(tail):
                    b[i] = x
            T.copy(b, B)

    kernel = tilelang.compile(main, target="pto", out_idx=1)
    seed = torch.full((64,), -99.0)
    for alpha, enable, head, rest in [(1.0, 1.0, 19, 9), (-1.0, 1.0, 12, 12), (1.0, -1.0, 10, 10)]:
        expected = seed.clone()
        expected[:36], expected[36:tail] = head, rest
        assert torch.equal(kernel(seed.npu(), alpha, enable).cpu(), expected)


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("point", [True, False])
def test_fp8_zero_bits(dtype, point):
    kernel = tilelang.compile(fp8_zero_kernel(dtype, point), target="pto", out_idx=1)
    raw = torch.arange(1, 65, dtype=torch.uint8)
    assert torch.all(kernel(raw.view(getattr(torch, dtype)).npu()).cpu().view(torch.uint8) == 0)


@pytest.mark.parametrize("simd", [True, False])
def test_external_local_without_automatic_parallel(simd):
    dtype = "float32" if simd else "int32"

    @T.prim_func
    def main(A: T.Tensor((64,), dtype), B: T.Tensor((64,), dtype), n: T.int32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), dtype)
            T.copy(A, b)
            if simd:
                x = S.alloc_local((1,), "float32")
                with T.SimdVF(lanes=64):
                    x[0] = S.vdup(1.0, "float32")
                    S.vsts(b[0], x[0])
            else:
                x = T.alloc_local((1,), "int32")
                with T.SimdVF(lanes=64):
                    x[0] = n
                    b[0] = x[0]
            T.copy(b, B)

    kernel = tilelang.compile(main, target="pto", out_idx=1)
    a = torch.arange(64, dtype=getattr(torch, dtype))
    expected = torch.ones_like(a) if simd else a.clone()
    if not simd:
        expected[0] = 55
    assert torch.equal(kernel(a.npu(), 55).cpu(), expected)


@pytest.mark.parametrize("array", [True, False])
def test_scalar_bool_branch(array):
    kernel = tilelang.compile(bool_kernel(array, "scalar"), target="pto", out_idx=0)
    for n in (-1, 0, 1):
        assert torch.all(kernel(n, 1.0).cpu() == (2 if n > 0 else 0))


def test_scalar_array_carry():
    @T.prim_func
    def main(B: T.Tensor((64,), "int32"), n: T.int32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "int32")
            with T.SimdVF(lanes=64):
                row = T.alloc_local((1,), "int32")
                row[0] = 2
                for j in T.serial(n):
                    row[0] = row[0] + j
                for i in T.Parallel(64):
                    b[i] = row[0]
            T.copy(b, B)

    kernel = tilelang.compile(main, target="pto", out_idx=0)
    for n in (0, 1, 4):
        assert torch.all(kernel(n).cpu() == 2 + n * (n - 1) // 2)


def test_vmi_and_automatic_parallel_in_different_vfs():
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                mask = T.vmi.create_mask(64, size=64)
                value = T.vmi.vload(a[0], size=64)
                T.vmi.vstore(value, b[0], mask)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    a[i] = b[i] + 1
            T.copy(a, B)

    kernel = tilelang.compile(main, target="pto", out_idx=1)
    a = torch.arange(64, dtype=torch.float32)
    assert torch.equal(kernel(a.npu()).cpu(), a + 1)


def test_interleaved_fill_reduce_clear_and_locals():
    kernel = tilelang.compile(tile_ops_kernel(), target="pto", out_idx=0)
    for alpha in (1.0, -2.0):
        assert torch.all(kernel(alpha).cpu() == 6 * alpha + 1)
