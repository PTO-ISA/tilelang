"""NPU numerics for legal alternate vector axes."""

import pytest
import torch

import tilelang
import tilelang.ascend.language as T

from test_pto_parallel_candidate_legality import (
    auto_version_axis,
    auto_version_scatter,
    b16_row_gather,
    b16_view_gather,
    bound_view_origin_axis,
    byte_mul_axis,
    tail_version_slot_store_axis,
    fp8_cast_axis,
    guarded_store_alignment,
    manual_version_store_axis,
    misaligned_continuous_store_axis,
    outer_index_facts,
    padded_version_axis,
    row_stride_store_axis,
    runtime_float_computation_axis,
    scalar_control_axis,
    wide_predicate_axis,
)
from test_pto_parallel_gather_scatter_run import _run, npu as _npu

npu = _npu


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["extent", "min", "lazy"])
def test_scalar_control_axis_numerics(kind, npu):
    source = torch.arange(128 * 128, dtype=torch.int32).reshape(128, 128)
    output = torch.full((128, 8), -1, dtype=torch.int32)
    rows = torch.arange(128, dtype=torch.int32)
    if kind == "lazy":
        expected = source[torch.minimum(rows, 127 - rows), :8]
    else:
        expected = source[:, :8] + rows[:, None] + int(kind == "min")
    _run(f"scalar_control_axis_{kind}", scalar_control_axis(kind), [source, output], expected, npu)


@pytest.mark.pto
def test_b16_row_gather_with_legal_continuous_axis_numerics(npu):
    source = (torch.arange(128 * 128, dtype=torch.int64) % 113 - 56).reshape(128, 128).to(torch.float16)
    index = (torch.arange(128, dtype=torch.int64) * 37 + 11) % 128
    output = torch.full((128, 128), 211, dtype=torch.float16)
    expected = output.clone()
    expected[:, :2] = source[index, :2]
    _run("candidate_b16_row", b16_row_gather, [source, index.to(torch.int32), output], expected, npu)


@pytest.mark.pto
def test_b16_view_gather_on_inner_axis_numerics(npu):
    source = (torch.arange(512, dtype=torch.int64) % 113 - 56).to(torch.float16)
    index = (torch.arange(256, dtype=torch.int64) * 37 + 11) % 256
    output = torch.full((4, 256), 211, dtype=torch.float16)
    expected = source[32 + index].expand(4, 256).contiguous()
    _run("candidate_b16_view", b16_view_gather, [source, index.to(torch.uint16), output], expected, npu)


@pytest.mark.pto
def test_runtime_float_computation_axis_numerics(npu):
    byte_source = torch.arange(128, dtype=torch.uint8)
    float_source = torch.arange(128, dtype=torch.float32) - 16
    expected_bytes = torch.full((32, 128), 211, dtype=torch.uint8)
    expected_floats = torch.full((32, 128), -211, dtype=torch.float32)
    byte_output = expected_bytes.to(npu)
    float_output = expected_floats.to(npu)
    kernel = tilelang.compile(runtime_float_computation_axis, target="pto", out_idx=None)
    kernel(byte_source.to(npu), float_source.to(npu), byte_output, float_output)
    torch.npu.synchronize()
    expected_bytes[:, :4] = byte_source[:4]
    expected_floats[:, :4] = float_source[:4] + 1
    torch.testing.assert_close(byte_output.cpu(), expected_bytes, rtol=0, atol=0)
    torch.testing.assert_close(float_output.cpu(), expected_floats, rtol=0, atol=0)


@pytest.mark.pto
def test_byte_mul_axis_numerics(npu):
    source = ((torch.arange(256) % 79) - 39).to(torch.int8)
    output = torch.full((256, 32), 113, dtype=torch.int8)
    expected = output.clone()
    expected[:, :4] = source[:, None] * 3
    _run("byte_mul_axis", byte_mul_axis, [source, output], expected, npu)


@pytest.mark.pto
def test_fp8_cast_axis_numerics(npu):
    byte_source = torch.arange(128, dtype=torch.uint8)
    fp8_source = (torch.arange(128, dtype=torch.float32) % 16 - 7).to(torch.float8_e4m3fn)
    expected_bytes = torch.full((32, 128), 211, dtype=torch.uint8)
    expected_floats = torch.full((32, 128), -211, dtype=torch.float32)
    byte_output = expected_bytes.to(npu)
    float_output = expected_floats.to(npu)
    kernel = tilelang.compile(fp8_cast_axis, target="pto", out_idx=None)
    kernel(byte_source.to(npu), fp8_source.to(npu), byte_output, float_output)
    torch.npu.synchronize()
    expected_bytes[:, :4] = byte_source[:4]
    expected_floats[:, :4] = fp8_source[:4].to(torch.float32)
    torch.testing.assert_close(byte_output.cpu(), expected_bytes, rtol=0, atol=0)
    torch.testing.assert_close(float_output.cpu(), expected_floats, rtol=0, atol=0)


@pytest.mark.pto
def test_misaligned_continuous_store_uses_scatter_numerics(npu):
    source = (torch.arange(256) - 128).to(torch.int8)
    index = (torch.arange(256) * 37 + 11) % 256
    output = torch.full((4, 264), -211, dtype=torch.int32)
    expected = output.clone()
    expected[:, 1:257] = source[index].to(torch.int32)
    _run(
        "candidate_misaligned_continuous_store",
        misaligned_continuous_store_axis,
        [source, index.to(torch.uint16), output],
        expected,
        npu,
    )


@pytest.mark.pto
def test_mixed_row_alignment_uses_scatter_numerics(npu):
    source = torch.arange(128, dtype=torch.float32)
    output = torch.full((320,), -211, dtype=torch.float32)
    expected = output.clone()
    expected[:128] = source
    expected[129:257] = source
    _run("mixed_row_alignment", row_stride_store_axis(129), [source, output], expected, npu)


@pytest.mark.pto
def test_guarded_store_alignment_numerics(npu):
    y = torch.full((16, 16, 144), -3.0, dtype=torch.float32)
    z = torch.full((16, 128, 32), -5.0, dtype=torch.float32)
    dev_y, dev_z = y.to(npu), z.to(npu)
    for shift in (0, 8):
        y[shift, :, shift : shift + 128] = 1.0
        z[shift, :, shift : shift + 16] = 2.0

    kernel = tilelang.compile(guarded_store_alignment, target="pto", out_idx=None)
    kernel(dev_y, dev_z)
    torch.npu.synchronize()
    torch.testing.assert_close(dev_y.cpu(), y, rtol=0, atol=0)
    torch.testing.assert_close(dev_z.cpu(), z, rtol=0, atol=0)


@pytest.mark.pto
def test_bound_view_origin_axis_numerics(npu):
    source = (torch.arange(256) - 129).to(torch.float16)
    output = torch.full_like(source, -211)
    _run("bound_view_origin_axis", bound_view_origin_axis, [source, output], source, npu)


@pytest.mark.pto
@pytest.mark.parametrize("stride", [128, 129])
def test_manual_version_store_axis_numerics(stride, npu):
    source = torch.arange(128, dtype=torch.float32) - 37
    output = torch.full((2, 288), -211, dtype=torch.float32)
    expected = output.clone()
    expected[:, :128] = source
    expected[:, stride : stride + 128] = source
    _run("manual_version_store_axis", manual_version_store_axis(stride, 273, 2), [source, output], expected, npu)


@pytest.mark.pto
def test_continuous_tail_within_version_slot_numerics(npu):
    source = torch.arange(128, dtype=torch.float16)
    output = torch.full((2, 144), -211, dtype=torch.float16)
    expected = output.clone()
    expected[1, 96:98] = source[:2]
    expected[1, 112:114] = source[:2]
    _run("tail_version_slot_store_axis", tail_version_slot_store_axis, [source, output], expected, npu)


@pytest.mark.pto
def test_padded_version_axis_numerics(npu):
    source = torch.arange(2 * 264, dtype=torch.float32).reshape(2, 264)
    index = torch.zeros(128, dtype=torch.int32)
    index[:2] = torch.tensor([37, 256], dtype=torch.int32)
    output = torch.full((2, 128), -19, dtype=torch.float32)
    expected = output.clone()
    expected[:, :2] = source[torch.arange(2), index[:2].to(torch.int64)]
    _run("padded_version_axis", padded_version_axis, [source, index, output], expected, npu)


@pytest.mark.pto
def test_auto_version_axis_numerics(npu):
    source = (torch.arange(4 * 256).reshape(4, 256) % 197 - 98).to(torch.int16)
    index = (torch.arange(256) * 37 + torch.arange(4)[:, None] * 11) % 256
    output = torch.full((4, 4, 256), -211, dtype=torch.int32)
    expected = source.to(torch.int32).gather(1, index)[:, None, :].expand_as(output)
    _run("auto_version_axis", auto_version_axis, [source, index.to(torch.uint16), output], expected, npu)


@pytest.mark.pto
def test_auto_version_scatter_numerics(npu):
    source = (torch.arange(4 * 128).reshape(4, 128) - 211).to(torch.float16)
    output = torch.full((4, 128, 16), -651, dtype=torch.float16)
    expected = output.clone()
    expected[..., :2] = source[..., None]
    _run("auto_version_scatter", auto_version_scatter, [source, output], expected, npu)


@pytest.mark.pto
def test_wide_predicate_axis_numerics(npu):
    source = torch.arange(128, dtype=torch.float32)
    index = (torch.arange(128, dtype=torch.int64) - 60) * 2**32
    output = torch.full((4, 128), -1.0)
    expected = output.clone()
    expected[:, index > 0] = source[index > 0]
    _run("wide_predicate_axis", wide_predicate_axis, [source, index, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("transpose", [False, True], ids=["gather", "scalar-broadcast"])
def test_signed_index_bits_survive_axis_selection(transpose, npu):
    @T.prim_func
    def main(A: T.Tensor((4, 256), "float32"), I: T.Tensor((4, 128), "int8"), C: T.Tensor((4, 128, 128), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "float32")
            idx = T.alloc_shared((128,), "int8")
            y = T.alloc_shared((128, 128), "float32")
            T.annotate_buffer_versions({x: 2, idx: 2, y: 2})
            for t in T.Pipelined(4, num_stages=2):
                T.copy(A[t, :], x)
                T.copy(I[t, :], idx)
                with T.SimdVF(lanes=128):
                    for i, j in T.Parallel(128, 128):
                        if transpose:
                            y[j, i] = x[idx[j]]
                        else:
                            y[i, j] = x[idx[j]]
                T.copy(y, C[t, :, :])

    # High bits occur only in slot 1. Sign extension would read slot 0.
    source = torch.arange(4 * 256, dtype=torch.float32).reshape(4, 256)
    positions = torch.arange(128) + (torch.arange(4)[:, None] % 2) * 128
    output = torch.full((4, 128, 128), -1.0)
    expected = source.gather(1, positions)[:, None, :].expand_as(output)
    if transpose:
        expected = expected.transpose(1, 2)
    _run(f"signed_index_axis_{transpose}", main, [source, positions.to(torch.int8), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("mode", ["saved", "condition", "mixed", "else", "assume"])
def test_outer_index_facts_numerics(mode, npu):
    kernel = tilelang.compile(outer_index_facts(mode), target="pto", out_idx=None)
    source = torch.arange(1024, dtype=torch.float16)
    index = torch.full((32,), 255, dtype=torch.uint8)
    for k in [510] if mode in ("saved", "assume") else [-1, 510, 511, 512]:
        output = torch.full((4, 128), -1, dtype=source.dtype, device=npu)
        kernel(source.to(npu), index.to(npu), output, k)
        expected = torch.full((4, 128), -1, dtype=source.dtype)
        if 0 <= k < 512 and (mode != "mixed" or k % 2 == 0):
            offset = 255 if mode == "saved" else k
            expected[:] = source[offset : offset + 256 : 2]
            if mode == "condition":
                expected[2:] = source[:128]
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
