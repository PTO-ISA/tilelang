"""A5 checks for ordinary one-element floating-point math in a SIMD VF."""

import pytest
import tilelang
import torch

from testing.ascend.language.pto.test_pto_one_lane_masks import (
    RELATIONS,
    shared_condition,
    selected_float,
    inside_cast,
    CROSS_UNIT_CASES,
    cross_unit_cast,
    cast_kernel,
    comparison_kernel,
    masked_point,
    point_cast_store,
    nested_kernel,
    nested_cast_kernel,
    counters,
    converted_index,
)
from testing.ascend.language.pto.test_pto_parallel_vectorize_structure import (
    _chunk_uniform_float_kernel,
    _guarded_point_kernel,
    _runtime_uniform_float_kernel,
    _single_element_float_cast_kernel,
    _single_element_float_kernel,
)

pytestmark = pytest.mark.pto


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("offset", [0, 1, 127])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_single_element_numerics(parallel, offset, dtype):
    kernel = tilelang.compile(_single_element_float_kernel(parallel, offset, dtype), target="pto")
    td = getattr(torch, dtype)
    roots = (torch.arange(128) % 8 + 1).to(td)
    data = (roots.square() * 4).npu()
    expected = torch.full((128,), -77, dtype=td)
    out = expected.npu()
    expected[offset] = roots[offset]
    kernel(data, out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("offset", [0, 127])
def test_single_element_float_cast(offset):
    kernel = tilelang.compile(_single_element_float_cast_kernel(offset), target="pto")
    data = torch.arange(128, dtype=torch.float32).npu()
    expected = torch.full((128,), -77, dtype=torch.float16)
    out = expected.npu()
    expected[offset] = offset + 1
    kernel(data, out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_guarded_dynamic_point():
    kernel = tilelang.compile(_guarded_point_kernel(), target="pto")
    data = torch.full((128,), 36.0).npu()
    for k in (128, 127, 1, -1):
        expected = torch.full((128,), -77.0)
        out = expected.npu()
        if 0 <= k < 128:
            expected[k] = 3
        kernel(data, out, k)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("by_chunk", [False, True])
def test_broadcast_uniform_arithmetic(by_chunk):
    out = torch.empty((256,), dtype=torch.float32).npu()
    if by_chunk:
        kernel = tilelang.compile(_chunk_uniform_float_kernel(256, 128), target="pto")
        data = torch.arange(256, dtype=torch.float32).npu()
        expected = torch.repeat_interleave(torch.tensor([1.0, 129.0]), 128)
    else:
        kernel = tilelang.compile(_runtime_uniform_float_kernel(256, 128), target="pto")
        data = torch.tensor([36.0, 4.0]).npu()
        expected = torch.full((256,), 9.0)
    kernel(data, out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_scalar_row_and_boundary():
    from testing.ascend.language.pto.test_pto_simdvf_scalar_consumers import integer_row_kernel

    kernel = tilelang.compile(integer_row_kernel(), target="pto")
    data = torch.arange(512, dtype=torch.int32).reshape(4, 128)
    for step in (1, 2, 3):
        out = torch.empty_like(data).npu()
        kernel(data.npu(), out, step)
        torch.testing.assert_close(out.cpu(), data[torch.arange(4) // step], rtol=0, atol=0)


@pytest.mark.parametrize("offset", [0, 127])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("inner_guard", [True, False])
def test_point_branch_writeback(offset, dtype, inner_guard):
    kernel = tilelang.compile(masked_point(offset, dtype, inner_guard), target="pto")
    td = getattr(torch, dtype)
    x = torch.full((128,), 3, dtype=td).npu()
    for scale, flag in [(1.0, 1), (-1.0, 1), (1.0, 0)]:
        expected = torch.full((128,), -7, dtype=td)
        out = expected.npu()
        if scale > 0.5 and (not inner_guard or flag):
            expected[offset] = 6
        kernel(x, out, scale, flag)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("cmp", RELATIONS)
def test_comparison_tail(dtype, cmp):
    kernel = tilelang.compile(comparison_kernel(dtype, cmp, False), target="pto")
    for left, right in [
        (0.5, 1.0),
        (1.0, 1.0),
        (1.5, 1.0),
        (-0.0, 0.0),
        (float("nan"), 1.0),
        (1.0, float("nan")),
        (float("-inf"), float("inf")),
    ]:
        x = torch.zeros((128,), dtype=getattr(torch, dtype))
        x[0], x[1] = left, right
        expected = torch.full((256,), -7, dtype=torch.int32)
        out = expected.npu()
        expected[:129] = 11 if cmp(left, right) else 9
        kernel(x.npu(), out, 10)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["inline", "input", "output", "both"])
@pytest.mark.parametrize("sat", [False, True])
def test_point_cast_overflow(mode, sat):
    kernel = tilelang.compile(cast_kernel(mode, sat), target="pto")
    for sign in (1.0, -1.0):
        x = torch.full((128,), sign * 70000, dtype=torch.float32)
        out = torch.zeros((128,), dtype=torch.float16).npu()
        kernel(x.npu(), out)
        expected = torch.full_like(out.cpu(), sign * (65504 if sat else float("inf")))
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["parent", "serial", "guard", "convert", "bind", "mixed", "snapshot"])
def test_nested_masks(mode):
    kernel = tilelang.compile(nested_kernel(mode), target="pto")
    for alpha, k in [(4.0, 1), (1.0, -1), (4.0, 128), (4.0, 7)]:
        x = torch.arange(256, dtype=torch.float32) % 2 * 2 - 1
        if k == 7:
            x.fill_(-1)
        expected = torch.full_like(x, 1 if mode == "snapshot" else -7)
        out = expected.npu()
        scale = alpha * 0.25
        for i in range(129):
            if mode == "parent":
                if x[i] > 0:
                    expected[i] = 1 if scale > 0.5 else 2
            elif mode == "serial":
                for r in range(2):
                    if x[r] > 0:
                        expected[i] = x[r]
            elif mode == "guard":
                if 0 <= k < 128 and x[k] > 0:
                    expected[i] = 1
            elif mode == "convert":
                if int(scale) >= 1:
                    expected[i] = 1
            elif mode == "bind":
                expected[i] = 1 if scale > 0.5 and x[i] > 0 else 2
            elif mode == "mixed":
                if k > 0 and scale > x[i]:
                    expected[i] = 3
                elif x[i] > scale:
                    expected[i] = 4
            else:
                expected[i] = -1 if i < 128 else 2
        kernel(x.npu(), out, alpha, k)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("mid, step", [("float16", 2**-10), ("bfloat16", 2**-7)])
@pytest.mark.parametrize("rounding", ["rn", "rz"])
def test_nested_cast_snapshot(mid, step, rounding):
    kernel = tilelang.compile(nested_cast_kernel(mid, rounding), target="pto")
    for sign in (1.0, -1.0):
        x = torch.full((128,), sign * (1.0 + step * 0.75), dtype=torch.float32)
        out = torch.empty_like(x).npu()
        kernel(x.npu(), out)
        expected = torch.full_like(x, sign * (1.0 + (step if rounding == "rn" else 0)))
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("rounding, shifts", [("rp", (2, -1)), ("", (1, -1)), ("rm", (1, -2))])
@pytest.mark.parametrize("mode", ["readback", "alu"])
def test_point_index(mode, rounding, shifts):
    kernel = tilelang.compile(converted_index(mode, rounding), target="pto")
    x = torch.arange(1, 257, dtype=torch.float32)
    for alpha, shift in zip((1.25, -1.25), shifts):
        out = torch.zeros((128,), dtype=torch.float32).npu()
        kernel(x.npu(), out, alpha)
        expected = x.reshape(2, 128)[shift % 2] if mode == "readback" else torch.arange(128, dtype=torch.float32) + shift
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_update_between_units_on_device():
    kernel = tilelang.compile(counters(), target="pto")
    out = torch.zeros((256,), dtype=torch.int32).npu()
    kernel(out)
    torch.testing.assert_close(out.cpu(), torch.tensor([10, 11], dtype=torch.int32).repeat_interleave(128), rtol=0, atol=0)


@pytest.mark.parametrize("source", ["parameter", "load"])
@pytest.mark.parametrize("sat", [True, False])
def test_point_cast_store_overflow(source, sat):
    kernel = tilelang.compile(point_cast_store(source, sat), target="pto")
    x = torch.full((128,), 70000.0, dtype=torch.float32)
    expected = torch.full((128,), -17.0, dtype=torch.float16)
    y = expected.npu()
    kernel(x.npu(), y, -70000.0)
    expected[127] = (65504.0 if sat else float("inf")) * (-1 if source == "parameter" else 1)
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("lanes,n", CROSS_UNIT_CASES)
def test_cross_unit_cast_on_device(lanes, n):
    kernel = tilelang.compile(cross_unit_cast(lanes, n), target="pto")
    x = torch.full((2 * lanes,), -3.0, dtype=torch.float32)
    for alpha in (70000.0, -1.0):
        expected = torch.full_like(x, -7.0, dtype=torch.float16)
        out = expected.npu()
        expected[:n] = float("inf") if alpha > 0 else -3
        kernel(x.npu(), out, alpha)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "payload,index_dtype,as_unsigned,origin,target",
    [
        ("float32", "int8", False, 128, 127),
        ("float16", "int8", True, 32, 287),
        ("float16", "uint8", False, 32, 287),
    ],
)
def test_point_view_store(payload, index_dtype, as_unsigned, origin, target):
    from testing.ascend.language.pto.test_pto_simdvf_scalar_consumers import point_view_store

    kernel = tilelang.compile(point_view_store(payload, index_dtype, as_unsigned, origin), target="pto")
    x = torch.arange(512, dtype=getattr(torch, payload))
    indices = torch.full((256,), -1 if index_dtype == "int8" else 255, dtype=getattr(torch, index_dtype))
    expected = torch.full_like(x, -211)
    out = expected.npu()
    expected[target] = x[0]
    kernel(x.npu(), indices.npu(), out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("consumer", ["stride", "conditions"])
def test_scalar_readback(consumer):
    from testing.ascend.language.pto.test_pto_simdvf_scalar_consumers import scalar_readback_kernel

    kernel = tilelang.compile(scalar_readback_kernel(consumer), target="pto")
    x = torch.arange(1, 257, dtype=torch.float32)
    expected = torch.full_like(x, -88)
    out = expected.npu()
    if consumer == "stride":
        alpha = 127.25
        expected[128] = x[0]
    else:
        alpha = 1.25
        expected[:2] = x[:2]
    kernel(x.npu(), out, alpha)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("rounding,shifts", [("rp", (2, -1)), ("", (1, -1)), ("rm", (1, -2))])
def test_bound_cast_in_parallel(rounding, shifts):
    from testing.ascend.language.pto.test_pto_simdvf_scalar_consumers import bound_cast_kernel

    kernel = tilelang.compile(bound_cast_kernel(rounding), target="pto")
    x = torch.ones(128, dtype=torch.float32).npu()
    for alpha, shift in zip((1.25, -1.25), shifts):
        out = torch.zeros(128, dtype=torch.int32).npu()
        kernel(x, out, alpha)
        torch.testing.assert_close(out.cpu(), torch.arange(128, dtype=torch.int32) + shift, rtol=0, atol=0)


@pytest.mark.parametrize("lanes", [64, 128, 256])
@pytest.mark.parametrize("mode", ["float", "integer", "logic"])
def test_shared_condition_on_device(lanes, mode):
    kernel = tilelang.compile(shared_condition(lanes, mode), target="pto")
    for first in (0.75, 0.5, -0.25):
        x = torch.arange(1, lanes + 1, dtype=torch.float32)
        x[0] = first
        expected = torch.full_like(x, -88)
        out = expected.npu()
        # The integer case rounds up before comparing, so 0.5 selects the true arm.
        keep = first > 0 if mode == "integer" else first > 0.5
        expected[1::2] = x[1] + x[1::2] if keep else x[2] - x[1::2]
        kernel(x.npu(), out)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_native_condition_float_select_on_device():
    kernel = tilelang.compile(selected_float(), target="pto")
    x = torch.arange(1, 129, dtype=torch.float32)
    for n in (-1, 0, 1):
        out = torch.zeros_like(x).npu()
        kernel(x.npu(), out, n)
        torch.testing.assert_close(out.cpu(), x[0 if n > 0 else 1].expand(128), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["inline", "input", "result", "both"])
@pytest.mark.parametrize("sat", [False, True])
def test_inside_cast_on_device(mode, sat):
    kernel = tilelang.compile(inside_cast(mode, sat, "rn"), target="pto")
    for value in (70000.0, -70000.0, 1 + 3 / 4096):
        x = torch.zeros(128, dtype=torch.float32)
        x[0] = value
        out = torch.zeros(128, dtype=torch.float16).npu()
        kernel(x.npu(), out)
        expected = x[0].clamp(-65504, 65504) if sat else x[0]
        torch.testing.assert_close(out.cpu(), expected.half().expand(128), rtol=0, atol=0)
