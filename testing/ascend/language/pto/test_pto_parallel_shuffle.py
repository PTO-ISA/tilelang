"""Warp shuffles in the automatic PTO SIMD path."""

import re

import pytest
import torch

import tilelang
import tilelang.ascend.language as T
from testing.ascend._ir import nodes
from testing.ascend.language.pto.test_pto_parallel_gather_scatter import capture_passes, lower_case
from tilelang import tvm
from tilelang.ascend import transform
from tilelang.ascend.target import normalize_pto_target
from tilelang.engine.lower import lower

pytestmark = pytest.mark.pto


def _lower(func):
    target = normalize_pto_target("pto")
    with target:
        return lower(func, target=target).kernel_source


def _shuffle(op=T.shfl_sync, width=8, offset=2, mask=0xFFFFFFFF, n=64, lanes=64, dtype="float32", mode="plain", cols=4):
    size = (n + lanes - 1) // lanes * lanes

    @T.prim_func
    def main(A: T.Tensor((size,), dtype), B: T.Tensor((size,), dtype)):
        with T.Kernel(1):
            src = T.alloc_shared((size,), dtype)
            dst = T.alloc_shared((size,), dtype)
            T.copy(A, src)
            if mode == "conditional" or size != n:
                T.copy(A, dst)
            with T.SimdVF(lanes=lanes):
                if mode == "outside":
                    dst[0] = op(src[0], offset, width=width)
                elif mode == "2d":
                    for g, j in T.Parallel(n // cols, cols):
                        dst[cols * g + j] = op(src[cols * g + j], offset, width=width)
                else:
                    for i in T.Parallel(n):
                        if mode == "conditional":
                            if src[i] > 0:
                                dst[i] = op(src[i], offset, width=width)
                        elif mode == "select":
                            dst[i] = T.Select(src[i] > 0, op(src[i], offset, width=width), src[i])
                        elif mode == "if_then_else":
                            dst[i] = T.if_then_else(src[i] > 0, src[i], op(src[i], offset, width=width))
                        elif mode == "bound":
                            shuffled = T.bind(op(src[i], offset, width=width))
                            dst[i] = T.Select(src[i] > 0, shuffled, src[i])
                        elif mode == "uniform":
                            v = T.bind(op(src[0], offset, width=width))
                            dst[i] = v + src[i]
                        elif mode == "identity_src_lane":
                            lane = T.bind(i % width)
                            dst[i] = T.shfl_sync(src[i], lane, width=width) + 1
                        else:
                            dst[i] = op(src[i], offset, width=width, mask=mask)
            T.copy(dst, B)

    return main


@pytest.mark.parametrize(
    "kwargs,diagnostic",
    [
        (dict(width=0), "width"),
        (dict(op=T.shfl_xor, width=3), "width"),
        (dict(width=64), "width"),
        (dict(offset=1.5), "srcLane"),
        (dict(op=T.shfl_up, offset=1.5), "delta"),
        (dict(op=T.shfl_down, offset=0x1_0000_0001), "delta must be a scalar 8-, 16- or 32-bit integer"),
        (dict(offset=T.uint64(2)), "srcLane must be a scalar 8-, 16- or 32-bit integer"),
        (dict(op=T.shfl_xor, mask=0), "mask must be the uint32 constant 0xFFFFFFFF"),
        (dict(mask=T.uint64(0xFFFFFFFF)), "mask must be the uint32 constant 0xFFFFFFFF"),
        (dict(dtype="int64"), "8-, 16- or 32-bit"),
        (dict(mode="outside"), "shuffle position"),
        (dict(mode="conditional"), "conditional shuffle"),
        (dict(mode="select"), "conditional shuffle"),
        (dict(mode="if_then_else"), "conditional shuffle"),
    ],
)
def test_invalid_shuffle(kwargs, diagnostic):
    with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*{diagnostic}"):
        _lower(_shuffle(**kwargs))


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
@pytest.mark.parametrize("role,op", [("srcLane", T.shfl_sync), ("delta", T.shfl_down), ("width", T.shfl_sync)])
def test_invalid_runtime_shuffle_control(dtype, role, op):
    @T.prim_func
    def main(A: T.Tensor((64,), T.float32), B: T.Tensor((64,), T.float32), control: T.dtype(dtype)):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.float32)
            dst = T.alloc_shared((64,), T.float32)
            T.copy(A, src)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    if role == "width":
                        dst[i] = op(src[i], 2, width=control)
                    else:
                        dst[i] = op(src[i], control, width=8)
            T.copy(dst, B)

    with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*{role} must be a scalar 8-, 16- or 32-bit integer"):
        _lower(main)


def test_invalid_runtime_shuffle_mask():
    @T.prim_func
    def main(A: T.Tensor((64,), T.float32), B: T.Tensor((64,), T.float32), mask: T.uint32):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.float32)
            dst = T.alloc_shared((64,), T.float32)
            T.copy(A, src)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    dst[i] = T.shfl_sync(src[i], 2, width=8, mask=mask)
            T.copy(dst, B)

    with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*mask must be the uint32 constant 0xFFFFFFFF"):
        _lower(main)


@pytest.mark.parametrize("n", [64, 1], ids=["scalar", "one_lane_vmi"])
def test_uniform_shuffle_is_vector(n):
    kernel = tilelang.compile(_shuffle(mode="uniform", n=n), target="pto")
    source = kernel.get_kernel_source()
    assert "pto.vmi.vbrc(" in source
    assert ("group=1" in source) == (n == 1)
    assert "pto.vmi.vci(" not in source and "pto.vmi.vselr(" not in source
    assert "pto.vmi.vadd(" in source
    x = torch.arange(64, dtype=torch.float32) + 3
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    expected = x.clone()
    expected[:n] += x[0]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_one_iteration_uniform_integer_source():
    @T.prim_func
    def main(A: T.Tensor((64,), T.int32), B: T.Tensor((64,), T.int32)):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.int32)
            dst = T.alloc_shared((64,), T.int32)
            T.copy(A, src)
            T.copy(A, dst)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(1):
                    dst[i] = T.shfl_sync(src[0], 7, width=32) + 1
            T.copy(dst, B)

    kernel = tilelang.compile(main, target="pto")
    x = torch.arange(64, dtype=torch.int32) + 3
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    expected = x.clone()
    expected[0] += 1
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_select_consumes_unconditional_shuffle():
    source = _lower(_shuffle(mode="bound"))
    assert source.index("pto.vmi.vselr(") < source.index("pto.vmi.vsel(")


@pytest.mark.parametrize(
    "dtype,lanes",
    [
        ("float32", 128),
        ("int32", 256),
        ("uint32", 64),
        ("float16", 64),
        ("bfloat16", 128),
        ("int16", 256),
        ("uint16", 128),
        ("int8", 64),
        ("uint8", 256),
        ("float8_e4m3fn", 256),
        ("float8_e5m2", 128),
    ],
)
def test_shuffle_register_types(dtype, lanes):
    kernel = tilelang.compile(_shuffle(T.shfl_xor, width=32, offset=31, dtype=dtype, n=lanes, lanes=lanes), target="pto")
    # Preserve raw bytes, including NaNs, negative zero and the high bit.
    dt = getattr(torch, dtype)
    size = dt.itemsize
    raw = torch.arange(lanes * size).byte().reshape(-1, 32, size)
    x = raw.flatten().view(dt).npu()
    out = torch.empty_like(x)
    kernel(x, out)
    assert torch.equal(out.cpu().view(torch.uint8), raw.flip(1).flatten())


def test_width_one_shuffle_is_identity():
    source = _lower(_shuffle(width=1, offset=1))
    assert "pto.vmi.vci(" not in source and "pto.vmi.vselr(" not in source


def test_shuffle_identity_lane_expression():
    kernel = tilelang.compile(_shuffle(n=167, mode="identity_src_lane"), target="pto")
    source = kernel.get_kernel_source()
    assert "pto.vmi.vci(" not in source and "pto.vmi.vselr(" not in source
    x = torch.arange(192, dtype=torch.float32)
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    expected = x.clone()
    expected[:167] += 1
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_shuffle_index_generated_per_parallel():
    @T.prim_func
    def main(A: T.Tensor((64,), T.float32), B: T.Tensor((64,), T.float32)):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.float32)
            tmp = T.alloc_shared((64,), T.float32)
            dst = T.alloc_shared((64,), T.float32)
            T.copy(A, src)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    tmp[i] = T.shfl_xor(src[i], 1, width=8)
                for i in T.Parallel(64):
                    dst[i] = T.shfl_xor(tmp[i], 1, width=8)
            T.copy(dst, B)

    source = _lower(main)
    assert source.count("pto.vmi.vxor(") == 2
    assert source.count("pto.vmi.vselr(") == 2


@pytest.mark.parametrize("n", [32, 36])
def test_unroll_preserves_shuffle_loop_nest(n):
    func = _shuffle(n=n, mode="2d").with_attr("target", normalize_pto_target("pto"))
    mod = transform.UnrollLoopSkipVF()(tvm.IRModule({"main": func}))
    assert [int(loop.extent) for loop in nodes(mod, tvm.tirx.For) if loop.kind == tvm.tirx.ForKind.PARALLEL] == [4, n // 4]


@pytest.mark.parametrize("axis", ["inner", "outer", "fused"])
def test_shuffle_uses_selected_2d_layout(axis, monkeypatch):
    rows, cols = {"inner": (3, 36), "outer": (36, 3), "fused": (8, 8)}[axis]
    shape = (8, 8) if axis == "fused" else (3, 64)
    width = 16 if axis == "fused" else 8

    def make_kernel(shuffle):
        @T.prim_func
        def main(A: T.Tensor(shape, T.float32), B: T.Tensor(shape, T.float32)):
            with T.Kernel(1):
                src = T.alloc_shared(shape, T.float32)
                dst = T.alloc_shared(shape, T.float32)
                T.copy(A, src)
                T.copy(A, dst)
                with T.SimdVF(lanes=64):
                    for i, j in T.Parallel(rows, cols):
                        r = j if axis == "outer" else i
                        c = i if axis == "outer" else j
                        if shuffle:
                            src_lane = T.bind((i + 2 * j + 3) % width)
                            dst[r, c] = T.shfl_sync(src[r, c], src_lane, width=width)
                        else:
                            dst[r, c] = src[r, c] + 1
                T.copy(dst, B)

        return main

    def layout(captured):
        (fragment,) = [
            loop.annotations["pto_parallel_loop_layout"]
            for loop in nodes(captured["VerifyParallelToPTO_before"], tvm.tirx.For)
            if "pto_parallel_loop_layout" in loop.annotations
        ]
        return fragment

    _, baseline = lower_case(f"parallel_{axis}", make_kernel(False))
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    with capture_passes() as captured:
        kernel = tilelang.compile(make_kernel(True), target="pto")
    mapping = layout(captured)
    tvm.ir.assert_structural_equal(mapping, layout(baseline))
    probe = [0, 1] if axis == "outer" else [1, 0]
    assert int(tvm.arith.Analyzer().simplify(mapping.map_forward_thread(probe)[0])) == (cols if axis == "fused" else 0)

    r = torch.arange(shape[0])[:, None]
    c = torch.arange(cols if axis != "outer" else rows)[None, :]
    x = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
    expected = x.clone()
    if axis == "fused":
        source = ((r * cols + c) // width) * width + (r + 2 * c + 3) % width
        expected = x.flatten()[source]
    else:
        offset = (c + 2 * r + 3) if axis == "outer" else (r + 2 * c + 3)
        source = (c // width) * width + offset % width
        expected[:, : c.shape[1]] = x[r, source]
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("cols", [1, 32])
def test_shuffle_2d_single_axis_tail(cols):
    n, width = 32, 8
    kernel = tilelang.compile(_shuffle(n=n, mode="2d", cols=cols, width=width), target="pto")
    x = torch.arange((n + 63) // 64 * 64, dtype=torch.float32) - 20
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    expected = x.clone()
    lane = torch.arange(n)
    source = (lane // width) * width + 2
    expected[:n] = x[source]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_single_chunk_tail():
    func = _shuffle(T.shfl_sync, width=32, offset=7, lanes=64, n=36)
    kernel = tilelang.compile(func, target="pto")
    x = torch.arange(64, dtype=torch.float32)
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    expected = x.clone()
    expected[:32] = x[7]
    expected[32:36] = x[39]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_multichunk_tail():
    func = _shuffle(T.shfl_xor, width=32, offset=1, lanes=64, n=167)
    kernel = tilelang.compile(func, target="pto")
    x = torch.arange(192, dtype=torch.float32)
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    expected = x.clone()
    expected[:167] = x[torch.arange(167) ^ 1]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("bound", [False, True], ids=["direct", "bound"])
@pytest.mark.parametrize("dtype,index_dtype,lanes", [("float32", "int32", 64), ("float16", "uint16", 128)])
def test_shuffle_indexed_access(kind, bound, dtype, index_dtype, lanes):
    @T.prim_func
    def main(A: T.Tensor((lanes,), dtype), I: T.Tensor((lanes,), index_dtype), B: T.Tensor((lanes,), dtype)):
        with T.Kernel(1):
            src = T.alloc_shared((lanes,), dtype)
            indices = T.alloc_shared((lanes,), index_dtype)
            dst = T.alloc_shared((lanes,), dtype)
            T.copy(A, src)
            T.copy(I, indices)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(lanes):
                    if bound:
                        j = T.bind(T.shfl_xor(indices[i], 1, width=16))
                        indices[i] = T.Cast(index_dtype, i)
                        if kind == "gather":
                            dst[i] = src[j]
                        else:
                            dst[j] = src[i]
                    elif kind == "gather":
                        dst[i] = src[T.shfl_xor(indices[i], 1, width=16)]
                    else:
                        dst[T.shfl_xor(indices[i], 1, width=16)] = src[i]
            T.copy(dst, B)
            if bound:
                T.copy(indices, I)

    kernel = tilelang.compile(main, target="pto")
    source = kernel.get_kernel_source()
    (offsets,) = re.findall(r"(\w+) = pto\.vmi\.vselr\(", source)
    indexed_accesses = [line for line in source.splitlines() if f"pto.vmi.v{kind}(" in line]
    assert any(f", {offsets}, " in line for line in indexed_accesses)

    lane = torch.arange(lanes)
    perm = (lane * 37 + 11) % lanes
    shuffled = perm[lane ^ 1]
    x = lane.to(getattr(torch, dtype)) - 20
    indices = perm.to(getattr(torch, index_dtype)).npu()
    out = torch.empty_like(x).npu()
    kernel(x.npu(), indices, out)
    if kind == "gather":
        expected = x[shuffled]
    else:
        expected = torch.empty_like(x)
        expected[shuffled] = x
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    if bound:
        torch.testing.assert_close(indices.cpu().to(torch.int64), lane, rtol=0, atol=0)


def _reducer_shuffle(explicit_cast=False):
    rows = 1 if explicit_cast else 5

    @T.prim_func
    def main(A: T.Tensor((64,), T.float32), D: T.Tensor((64,), T.int16), B: T.Tensor((rows, 64), T.float32)):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.float32)
            data = T.alloc_shared((64,), T.int16)
            dst = T.alloc_shared((rows, 64), T.float32)
            T.copy(A, src)
            T.copy(D, data)
            with T.SimdVF(lanes=64):
                acc = T.alloc_reducer((1,), T.int16, op="max")
                result = T.alloc_local((1,), T.int16)
                T.reducer_init(acc)
                for i in T.Parallel(64):
                    T.reducer_update(acc[0], data[i])
                T.finalize_reducer(acc, result)
                for i in T.Parallel(64):
                    if explicit_cast:
                        dst[0, i] = T.shfl_sync(src[i], T.cast(result[0], T.int32), width=16)
                    else:
                        control = T.bind(result[0])
                        dst[0, i] = T.shfl_sync(src[i], result[0], width=16)
                        dst[1, i] = T.shfl_xor(src[i], control, width=16)
                        dst[2, i] = T.shfl_up(src[i], result[0], width=16)
                        dst[3, i] = T.shfl_down(src[i], control, width=16)
                        dst[4, i] = T.shfl_sync(src[i], 3, width=control)
            T.copy(dst, B)

    return main


def test_one_lane_shuffle_controls():
    kernel = tilelang.compile(_reducer_shuffle(), target="pto")
    lanes = torch.arange(64)
    src = lanes.float()
    src[3] = -0.0
    src.view(torch.int32)[8] = 0x7FC00001
    data = (lanes % 9).short()
    out = torch.empty((5, 64), dtype=torch.float32, device="npu")
    kernel(src.npu(), data.npu(), out)
    local = lanes % 16
    source_indices = (
        ("srcLane", lanes // 16 * 16 + 8),
        ("xor", lanes ^ 8),
        ("up", torch.where(local >= 8, lanes - 8, lanes)),
        ("down", torch.where(local < 8, lanes + 8, lanes)),
        ("width", lanes // 8 * 8 + 3),
    )
    actual_bits = out.cpu().view(torch.int32)
    source_bits = src.view(torch.int32)
    for row, (control, indices) in enumerate(source_indices):
        torch.testing.assert_close(actual_bits[row], source_bits[indices], rtol=0, atol=0, msg=f"{control} shuffle bits differ")


def test_explicit_cast_of_one_lane_shuffle_control_rejected():
    with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*casting a one-lane VMI value"):
        _lower(_reducer_shuffle(explicit_cast=True))


def test_runtime_shuffle_controls():
    @T.prim_func
    def main(
        A: T.Tensor((128,), "int32"),
        Offset: T.Tensor((128,), "int16"),
        Widths: T.Tensor((128,), "int16"),
        B: T.Tensor((8, 128), "int32"),
        width: T.int32,
    ):
        with T.Kernel(1):
            src = T.alloc_shared((128,), T.int32)
            offsets = T.alloc_shared((128,), T.int16)
            widths = T.alloc_shared((128,), T.int16)
            dst = T.alloc_shared((8, 128), T.int32)
            T.copy(A, src)
            T.copy(Offset, offsets)
            T.copy(Widths, widths)
            with T.SimdVF():
                for i in T.Parallel(128):
                    x = T.bind(src[i])
                    d = T.bind(offsets[i])
                    dst[0, i] = T.shfl_sync(x, d, width=width)
                    dst[1, i] = T.shfl_xor(x, T.Cast("int32", d) & (width - 1), width=width)
                    dst[2, i] = T.shfl_up(x, d, width=width)
                    dst[3, i] = T.shfl_down(x, d, width=width)
                    dst[4, i] = T.shfl_sync(x, d, width=widths[i])
                    dst[5, i] = T.shfl_xor(x, T.Cast("int32", d) & (T.Cast("int32", widths[i]) - 1), width=widths[i])
                    dst[6, i] = T.shfl_up(x, d, width=widths[i])
                    dst[7, i] = T.shfl_down(x, d, width=widths[i])
            T.copy(dst, B)

    kernel = tilelang.compile(main, target="pto")
    source = kernel.get_kernel_source()
    xor_indices = re.findall(r"(\w+) = pto\.vmi\.vxor\(", source)
    assert len(xor_indices) == 2
    for index in xor_indices:
        assert re.search(rf"pto\.vmi\.vselr\([^,]+, {index}\)", source)
    x = torch.arange(128, dtype=torch.int32)
    delta = (x * 7 % 137 - 4).short()
    legal_widths = (1, 2, 4, 8, 16, 32)
    mixed_widths = [legal_widths[i % len(legal_widths)] for i in range(x.numel())]
    x_npu, delta_npu = x.npu(), delta.npu()
    widths_npu = torch.tensor(mixed_widths, dtype=torch.int16, device="npu")
    out = torch.empty((8, 128), device="npu", dtype=torch.int32)

    def reference(lane_widths):
        expected = x.repeat(4, 1)
        for i, (d, width) in enumerate(zip(delta.tolist(), lane_widths)):
            base = i // width * width
            end = base + width
            expected[0, i] = base + d % width
            expected[1, i] = i ^ (d % width)
            if 0 <= d <= i - base:
                expected[2, i] = i - d
            if 0 <= d < end - i:
                expected[3, i] = i + d
        return expected

    expected_mixed = reference(mixed_widths)
    for width in legal_widths:
        kernel(x_npu, delta_npu, widths_npu, out, width)
        expected = torch.cat((reference([width] * x.numel()), expected_mixed))
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("lanes", [64, 128, 256])
def test_default_width_and_wrapping(lanes):
    @T.prim_func
    def main(A: T.Tensor((lanes,), "float32"), B: T.Tensor((lanes,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((lanes,), T.float32)
            dst = T.alloc_shared((lanes,), T.float32)
            T.copy(A, src)
            with T.SimdVF(lanes=lanes):
                for g, j in T.Parallel(lanes // 16, 16):
                    index = g * 16 + j
                    dst[index] = T.shfl_sync(src[index], -1)
            T.copy(dst, B)

    kernel = tilelang.compile(main, target="pto")
    x = torch.arange(lanes, dtype=torch.float32)
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    torch.testing.assert_close(out.cpu(), x[31::32].repeat_interleave(32), rtol=0, atol=0)


def test_serial_shuffle_contribution():
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((3, 8), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.float32)
            dst = T.alloc_shared((24,), T.float32)
            T.copy(A, src)
            with T.SimdVF(lanes=64):
                for step in T.serial(3):
                    acc = T.alloc_reducer((8,), T.float32, op="sum")
                    T.reducer_init(acc)
                    for g, j in T.Parallel(8, 8):
                        index = T.bind((8 * g + j + step) % 16)
                        T.reducer_update(acc[g], T.shfl_sync(src[8 * g + j], index, width=16))
                    T.finalize_reducer(acc, dst[step * 8 : step * 8 + 8])
            T.copy(dst, B)

    kernel = tilelang.compile(main, target="pto")
    x = torch.arange(64, dtype=torch.float32)
    out = torch.empty((3, 8), device="npu")
    kernel(x.npu(), out)
    expected = torch.stack([x.view(-1, 16).roll(-step, 1).view(-1, 8).sum(1) for step in range(3)])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_loaded_delta_snapshot():
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), I: T.Tensor((64,), "int32"), B: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.float32)
            idx = T.alloc_shared((64,), T.int32)
            dst = T.alloc_shared((64,), T.float32)
            T.copy(A, src)
            T.copy(I, idx)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    delta = T.bind(idx[i] % 8)
                    idx[i] = 0
                    dst[i] = T.shfl_down(src[i], delta, width=8)
            T.copy(dst, B)
            T.copy(idx, I)

    kernel = tilelang.compile(main, target="pto")
    x = torch.arange(64, dtype=torch.float32)
    indices = torch.arange(64, dtype=torch.int32) * 3 - 20
    saved = indices.npu()
    out = torch.empty_like(x).npu()
    kernel(x.npu(), saved, out)
    delta = indices % 8
    expected = torch.where((x % 8) + delta < 8, x + delta, x)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    assert not saved.cpu().any()


@pytest.mark.parametrize(
    "op,width,indices",
    [
        (T.shfl_sync, 8, [2] * 8),
        (T.shfl_sync, 16, [2] * 16),
        (T.shfl_xor, 8, [2, 3, 0, 1, 6, 7, 4, 5]),
        (T.shfl_down, 8, [2, 3, 4, 5, 6, 7, 6, 7]),
        (T.shfl_up, 8, [0, 1, 0, 1, 2, 3, 4, 5]),
    ],
)
def test_subgroup_shuffle(op, width, indices):
    kernel = tilelang.compile(_shuffle(op, width), target="pto")
    x = torch.arange(64, dtype=torch.float32)
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    expected = x.view(-1, width)[:, indices].flatten()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
