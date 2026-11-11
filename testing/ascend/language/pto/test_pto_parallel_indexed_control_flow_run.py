"""NPU checks for branch and tail masks on indexed PTO accesses."""

import pytest
import torch

import tilelang
import tilelang.ascend.language as T
from test_pto_parallel_gather_scatter_run import _run, npu as _npu
from test_pto_parallel_indexed_control_flow import (
    b16_lazy_gather_kernel,
    float_predicate_offset,
    guarded_saved_index,
    region_guarded_gather,
)

npu = _npu


@pytest.mark.pto
def test_saved_chunk_predicate_in_gather_offset(npu):
    @T.prim_func
    def main(A: T.Tensor((256,), "int32"), I: T.Tensor((8,), "int32"), C: T.Tensor((256,), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "int32")
            idx = T.alloc_shared((8,), "int32")
            y = T.alloc_shared((256,), "int32")
            T.copy(A, x)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    p = T.bind(idx[0] > i // 128)
                    y[i] = x[i // 2 + T.Select(p, 1, 0)]
            T.copy(y, C)

    x = torch.arange(256, dtype=torch.int32)
    idx = torch.ones(8, dtype=torch.int32)
    offsets = torch.arange(256) // 2
    offsets[:128] += 1
    _run("saved_chunk_predicate", main, [x, idx, torch.full_like(x, -1)], x[offsets], npu)


@pytest.mark.pto
@pytest.mark.parametrize("flag,base", [(1.0, 64), (-1.0, 128)])
def test_float_predicate_offset_numerics(flag, base, npu):
    source = torch.arange(512, dtype=torch.float32)
    source[0] = flag
    index = (torch.arange(256, dtype=torch.int32) * 37 + 11) % 256
    output = torch.full((256,), -1.0)
    _run(f"float_predicate_offset_{base}", float_predicate_offset, [source, index, output], source[base + index], npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_b16_guarded_saved_index_numerics(kind, npu):
    source = torch.arange(512, dtype=torch.float16)
    index = torch.arange(256, dtype=torch.int32) * 2
    index[:5] = torch.tensor([-1, 0, 511, 512, 65536], dtype=torch.int32)
    output = torch.full_like(source, -1)
    expected = output.clone()
    active = torch.where((index >= 0) & (index < 512))[0]
    if kind == "gather":
        expected[active] = source[index[active]]
    else:
        expected[index[active]] = source[active]
    _run(f"guarded_saved_{kind}", guarded_saved_index(kind), [source, index, output], expected, npu)


@pytest.mark.pto
def test_2d_scatter_uses_active_lane_range_for_axis_selection(npu):
    @T.prim_func
    def main(A: T.Tensor((64,), "float16"), C: T.Tensor((65536,), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((64,), "float16")
            y = T.alloc_shared((65536,), "float16")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=64):
                for i, j in T.Parallel(64, 2):
                    if i < 32:
                        y[2048 * i + 2 * j] = x[i]
            T.copy(y, C)

    source = torch.arange(64, dtype=torch.float16)
    output = torch.full((65536,), -1, dtype=source.dtype)
    expected = output.clone()
    expected[::2048] = source[:32]
    expected[2::2048] = source[:32]
    _run("2d_scatter_active_range", main, [source, output], expected, npu)


@pytest.mark.pto
def test_b16_scatter_uses_each_branch_offset_range(npu):
    @T.prim_func
    def main(A: T.Tensor((128,), "float16"), C: T.Tensor((65536,), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float16")
            y = T.alloc_shared((65536,), "float16")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if i < 64:
                        y[1024 * i] = x[i]
                    else:
                        y[1024 * (127 - i) + 1] = x[i]
            T.copy(y, C)

    x = torch.arange(128, dtype=torch.float16)
    output = torch.full((65536,), -1, dtype=x.dtype)
    expected = output.clone()
    expected[0::1024] = x[:64]
    expected[1::1024] = x[64:].flip(0)
    _run("b16_scatter_branch_offset_ranges", main, [x, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("then_branch", [True, False])
def test_b16_lazy_gather_uses_arm_offset_range_numerics(npu, then_branch):
    x = torch.arange(256, dtype=torch.float16) - 108
    output = torch.full((2, 128), -999, dtype=x.dtype)
    expected = torch.stack((x[::2], x[:128]))
    _run(f"b16_lazy_gather_{then_branch}", b16_lazy_gather_kernel(then_branch), [x, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("dtype,index_dtype", [("float32", "int32"), ("float16", "int16")])
def test_nested_gather_condition_and_scatter_restore_tail_mask(dtype, index_dtype, npu):
    @T.prim_func
    def main(A: T.Tensor((256,), dtype), I: T.Tensor((256,), index_dtype), C: T.Tensor((2, 256), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((256,), dtype)
            idx = T.alloc_shared((256,), index_dtype)
            y = T.alloc_shared((256,), dtype)
            after = T.alloc_shared((256,), dtype)
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C[0, :], y)
            T.copy(C[1, :], after)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(173):
                    if i >= 19:
                        if x[idx[i]] > 0:
                            y[idx[i]] = x[idx[idx[i]]]
                        else:
                            y[idx[i]] = x[i]
                    after[idx[i]] = x[i]
            T.copy(y, C[0, :])
            T.copy(after, C[1, :])

    x = (torch.arange(256) - 117).to(getattr(torch, dtype))
    idx = (torch.arange(256) * 37 + 11) % 256
    output = torch.full((2, 256), -999, dtype=x.dtype)
    expected = output.clone()
    selected = idx[19:173]
    expected[0, selected] = torch.where(x[selected] > 0, x[idx[selected]], x[19:173])
    expected[1, idx[:173]] = x[:173]
    _run(f"nested_indexed_{dtype}", main, [x, idx.to(getattr(torch, index_dtype)), output], expected, npu)


@pytest.mark.pto
def test_select_index_and_serial_scatter(npu):
    @T.prim_func
    def main(A: T.Tensor((256,), "int32"), I: T.Tensor((256,), "int32"), C: T.Tensor((2, 256), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "int32")
            idx = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((2, 256), "int32")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(173):
                    for j in T.serial(2):
                        if i >= 130 + j:
                            k = T.Select(i < 150, idx[idx[i]], idx[i])
                            y[j, idx[i]] = T.Select(j == 0, x[k], x[255 - idx[i]])
            T.copy(y, C)

    x = torch.arange(256, dtype=torch.int32) + 500
    idx = (torch.arange(256) * 37 + 11) % 256
    output = torch.full((2, 256), -999, dtype=x.dtype)
    expected = output.clone()
    for j in range(2):
        for i in range(130 + j, 173):
            k = idx[idx[i]] if i < 150 else idx[i]
            expected[j, idx[i]] = x[k] if j == 0 else x[255 - idx[i]]
    _run("serial_select_index", main, [x, idx.int(), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("flag,base", [(1.0, 0), (-1.0, 128)])
def test_float_predicate_in_continuous_and_uniform_addresses(flag, base, npu):
    @T.prim_func
    def main(A: T.Tensor((512,), "float32"), C: T.Tensor((3, 256), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((512,), "float32")
            y = T.alloc_shared((3, 256), "float32")
            T.copy(A, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    y[0, i] = x[T.Select(x[0] > 0, 0, 128) + i]
                    y[1, i] = x[T.Select(x[0] > 0, 0, 128)]
                    saved = T.bind(T.Select(x[0] > 0, 0, 128))
                    y[2, i] = x[saved + i]
            T.copy(y, C)

    source = torch.arange(512, dtype=torch.float32)
    source[0] = flag
    row = source[base : base + 256]
    expected = torch.stack([row, source[base].expand(256), row])
    _run(f"float_predicate_base_{base}", main, [source, torch.empty_like(expected)], expected, npu)


@pytest.mark.pto
def test_region_guarded_b16_gather_numerics(npu):
    kernel = tilelang.compile(region_guarded_gather(), target="pto", out_idx=None)
    source = torch.arange(1024, dtype=torch.float16, device=npu)
    for k in (-1, 511, 512):
        output = torch.full((128,), -1.0, dtype=torch.float16, device=npu)
        kernel(source, output, k)
        expected = source.cpu()[k : k + 256 : 2] if k == 511 else torch.full((128,), -1.0, dtype=torch.float16)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
