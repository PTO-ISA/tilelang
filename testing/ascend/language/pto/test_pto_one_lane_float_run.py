"""A5 checks for ordinary one-element floating-point math in a SIMD VF."""

import pytest
import tilelang
import torch

from testing.ascend.language.pto.test_pto_parallel_vectorize_structure import (
    _chunk_uniform_float_kernel,
    _guarded_point_kernel,
    _runtime_uniform_float_kernel,
    _single_element_float_cast_kernel,
    _single_element_float_kernel,
)
from testing.ascend.language.pto.test_pto_simd_reducer import unsupported_kernel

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


@pytest.mark.parametrize("arithmetic", ["store", "bind"])
def test_post_reduce_one_lane(arithmetic):
    kernel = tilelang.compile(unsupported_kernel(arithmetic=arithmetic), target="pto")
    data = torch.full((128,), 32.0).npu()
    out = torch.empty_like(data)
    expected = data.cpu()
    expected[0] = 1
    kernel(data, out)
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


@pytest.mark.parametrize("consumer", ["alu", "gather", "readback", "inline_result", "inline_product"])
def test_signed_cast_consumers(consumer):
    from testing.ascend.language.pto.test_pto_simdvf_scalar_consumers import index_kernel

    kernel = tilelang.compile(index_kernel(consumer), target="pto")
    data = torch.arange(256, dtype=torch.float32)
    alphas = (-7.5, 14.0) if consumer == "inline_product" else (0.03125, 0.05)
    for alpha in alphas:
        if consumer == "inline_result":
            idx = 127
        elif consumer == "inline_product":
            idx = int(alpha * 0.25)
        else:
            idx = int(127 * alpha)
        expected = torch.full_like(data, -77.0)
        out = expected.npu()
        offsets = torch.arange(128) + idx
        if consumer == "readback":
            expected[:128] = data[(idx % 2) * 128 : (idx % 2 + 1) * 128]
        elif consumer in ("gather", "inline_result", "inline_product"):
            expected[:128] = data[offsets % 128]
        else:
            expected[:128] = offsets.float()
        kernel(data.npu(), out, alpha)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_scalar_row_and_boundary():
    from testing.ascend.language.pto.test_pto_simdvf_scalar_consumers import integer_row_kernel

    kernel = tilelang.compile(integer_row_kernel(), target="pto")
    data = torch.arange(512, dtype=torch.int32).reshape(4, 128)
    for step in (1, 2, 3):
        out = torch.empty_like(data).npu()
        kernel(data.npu(), out, step)
        torch.testing.assert_close(out.cpu(), data[torch.arange(4) // step], rtol=0, atol=0)


@pytest.mark.parametrize("rounding,shifts", [("rp", (2, -1)), ("", (1, -1)), ("rm", (1, -2))])
def test_bound_gather_rounding_run(rounding, shifts):
    from testing.ascend.language.pto.test_pto_simdvf_scalar_consumers import bound_gather_kernel

    kernel = tilelang.compile(bound_gather_kernel(rounding), target="pto")
    data = torch.arange(1, 129, dtype=torch.float32)
    for alpha, shift in zip((1.25, -1.25), shifts):
        out = torch.empty_like(data).npu()
        kernel(data.npu(), out, alpha)
        torch.testing.assert_close(out.cpu(), torch.roll(data, -shift), rtol=0, atol=0)
