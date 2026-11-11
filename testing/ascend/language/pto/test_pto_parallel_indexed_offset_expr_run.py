"""NPU verification of scalar coordinates inside full indexed offsets."""

import pytest
import torch

import tilelang
import tilelang.ascend.language as T
from test_pto_parallel_gather_scatter_run import _run, npu as _npu
from test_pto_parallel_indexed_offset_expr import (
    chunk_division_offset,
    nested_b16_rebased_gather_kernel,
    scalar_floor_coordinate_kernel,
    scalar_select_coordinate_cast_kernel,
)

npu = _npu


@pytest.mark.pto
@pytest.mark.parametrize("extent", [256, 150])
def test_scalar_select_cast_keeps_indexed_address_semantics(extent, npu):
    source = torch.arange(512, dtype=torch.float32) - 123
    index = (torch.arange(256, dtype=torch.int64) * 37 + 11) % 128
    index[0] = 0
    output = torch.full((256,), -777.0)
    expected = output.clone()
    offset = index[:extent] + 1
    expected[:extent] = source[offset]
    index[extent:] = -1
    _run(
        f"scalar_select_coordinate_cast_{extent}",
        scalar_select_coordinate_cast_kernel(extent),
        [source, index.to(torch.int32), output],
        expected,
        npu,
    )


@pytest.mark.pto
def test_nested_b16_rebased_gather_numerics(npu):
    source = torch.arange(70000, dtype=torch.int64) % 256
    index = (torch.arange(128, dtype=torch.int64) * 37 + 11) % 256
    expected = index.clone()
    for _ in range(14):
        expected = source[66000 + expected]
    output = torch.full((128,), 211, dtype=torch.uint16)
    _run(
        "nested_b16_rebased_gather",
        nested_b16_rebased_gather_kernel,
        [source.to(torch.uint16), index.to(torch.uint16), output],
        expected.to(torch.uint16),
        npu,
    )


@pytest.mark.pto
@pytest.mark.parametrize("per_chunk", [False, True])
def test_nested_scalar_truncmod_in_gather(per_chunk, npu):
    extent = 256 if per_chunk else 128

    @T.prim_func
    def main(A: T.Tensor((256,), "int32"), I: T.Tensor((extent,), "int32"), C: T.Tensor((extent,), "int32"), k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "int32")
            idx = T.alloc_shared((extent,), "int32")
            y = T.alloc_shared((extent,), "int32")
            T.copy(A, x)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(extent):
                    divisor = T.meta_var(3 + i // 128 if per_chunk else 3)
                    y[i] = x[idx[i] + T.truncmod(k, divisor)]
            T.copy(y, C)

    source = torch.arange(256, dtype=torch.int32)
    index = torch.arange(extent, dtype=torch.int32) % 128 + 8
    output = torch.empty_like(index, device=npu)
    kernel = tilelang.compile(main, target="pto", out_idx=None)
    kernel(source.to(npu), index.to(npu), output, -5)
    # -5 truncmod 3 is -2 and -5 truncmod 4 is -1.
    torch.testing.assert_close(output.cpu(), source[index.long() - 2 + torch.arange(extent) // 128])


@pytest.mark.pto
def test_scalar_floor_coordinate_gather_numerics(npu):
    # `bx % 2` stays one scalar coordinate per launch block and adds to the
    # loaded offsets; every block must gather with its own broadcast value.
    source = torch.arange(256, dtype=torch.float32) - 123
    index = (torch.arange(128, dtype=torch.int64) * 37 + 11) % 200
    output = torch.full((4, 256), -777.0)
    expected = output.clone()
    for bx in range(4):
        expected[bx, :128] = source[index + bx % 2]
    _run(
        "scalar_floor_coordinate_gather",
        scalar_floor_coordinate_kernel("gather"),
        [source, index.to(torch.int32), output],
        expected,
        npu,
    )


@pytest.mark.pto
def test_chunk_division_offset_numerics(npu):
    source = torch.arange(512, dtype=torch.int32) - 123
    columns = torch.arange(256)
    index = (columns * 37 + 11) % 256
    output = torch.full((4, 256), -777, dtype=torch.int32)
    expected = source[index + columns // 128].expand(4, 256).contiguous()
    _run("chunk_division_offset", chunk_division_offset, [source, index.to(torch.int32), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("saved", [False, True])
def test_float_to_int_vector_index(saved, npu):
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), I: T.Tensor((128,), "float32"), C: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "float32")
            idx = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((128,), "float32")
            T.copy(A, x)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if saved:
                        offset = T.bind(T.cast(idx[i], "int32"))
                        idx[i] = T.float32(0)
                        y[i] = x[offset]
                    else:
                        y[i] = x[T.cast(idx[i], "int32")]
            T.copy(y, C)

    source = torch.arange(256, dtype=torch.float32)
    index = (torch.arange(128) * 37) % 256 + 0.75
    _run(f"float_to_int_index_{saved}", main, [source, index, torch.empty(128)], source[index.long()], npu)
