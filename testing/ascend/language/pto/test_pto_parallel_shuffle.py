"""Warp shuffles in the automatic PTO SIMD path."""

import re

import pytest
import torch

import tilelang
import tilelang.ascend.language as T
from testing.ascend._ir import calls, nodes
from testing.ascend.language.pto.test_pto_simd_reducer import _capture_stages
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
            if mode == "partial" or mode == "conditional" or size != n:
                T.copy(A, dst)
            with T.SimdVF(lanes=lanes):
                if mode == "outside":
                    dst[0] = op(src[0], offset, width=width)
                elif mode == "partial":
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
                        elif mode == "uninitialized":
                            x = T.alloc_local((1,), dtype)
                            dst[i] = op(x[0], offset, width=width)
                        elif mode == "uniform":
                            v = T.bind(op(src[0], offset, width=width))
                            dst[i] = v + src[i]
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
        (dict(dtype="int64"), "8-, 16- or 32-bit"),
        (dict(mode="outside"), "shuffle position"),
        (dict(mode="conditional"), "conditional shuffle"),
        (dict(mode="select"), "conditional shuffle"),
        (dict(mode="if_then_else"), "conditional shuffle"),
        (dict(mode="uninitialized"), "uninitialized"),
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


def test_uniform_shuffle_is_vector():
    source = _lower(_shuffle(mode="uniform"))
    assert "pto.vmi.vbrc(" in source and "pto.vmi.vselr(" in source
    assert "pto.vmi.vadd(" in source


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


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16, 32])
def test_all_shuffle_widths(width):
    for op in (T.shfl_sync, T.shfl_xor, T.shfl_up, T.shfl_down):
        assert "pto.vmi.vselr(" in _lower(_shuffle(op, width, offset=1))


@pytest.mark.parametrize("n", [32, 36])
def test_unroll_preserves_shuffle_loop_nest(n):
    func = _shuffle(n=n, mode="partial").with_attr("target", normalize_pto_target("pto"))
    mod = transform.UnrollLoopSkipVF()(tvm.IRModule({"main": func}))
    assert [int(loop.extent) for loop in nodes(mod, tvm.tirx.For) if loop.kind == tvm.tirx.ForKind.PARALLEL] == [4, n // 4]


@pytest.mark.parametrize("n,cols,width", [(32, 1, 8), (32, 4, 8), (36, 4, 8), (48, 16, 32), (45, 3, 16), (96, 6, 32)])
def test_shuffle_partial_2d(n, cols, width):
    kernel = tilelang.compile(_shuffle(n=n, mode="partial", cols=cols, width=width), target="pto")
    x = torch.arange((n + 63) // 64 * 64, dtype=torch.float32) - 20
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    expected = x.clone()
    lane = torch.arange(n)
    source = (lane // width) * width + 2
    expected[:n] = x[torch.where(source < n, source, lane)]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_multichunk_tail():
    func = _shuffle(T.shfl_xor, width=32, offset=1, mask=0, lanes=64, n=167)
    kernel = tilelang.compile(func, target="pto")
    x = torch.arange(192, dtype=torch.float32)
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    expected = x.clone()
    expected[:166] = x[:166].reshape(-1, 2).flip(1).flatten()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_runtime_shuffle_controls():
    @T.prim_func
    def main(
        A: T.Tensor((128,), "int32"),
        Offset: T.Tensor((128,), "int16"),
        Mask: T.Tensor((128,), "uint32"),
        B: T.Tensor((4, 128), "int32"),
        width: T.int32,
    ):
        with T.Kernel(1):
            src = T.alloc_shared((128,), T.int32)
            offsets = T.alloc_shared((128,), T.int16)
            masks = T.alloc_shared((128,), T.uint32)
            dst = T.alloc_shared((4, 128), T.int32)
            T.copy(A, src)
            T.copy(Offset, offsets)
            T.copy(Mask, masks)
            with T.SimdVF():
                for i in T.Parallel(128):
                    x = T.bind(src[i])
                    d = T.bind(offsets[i])
                    dst[0, i] = T.shfl_sync(x, d, width=width, mask=masks[i])
                    dst[1, i] = T.shfl_xor(x, d, width=width, mask=masks[i])
                    dst[2, i] = T.shfl_up(x, d, width=width, mask=masks[i])
                    dst[3, i] = T.shfl_down(x, d, width=width, mask=masks[i])
            T.copy(dst, B)

    kernel = tilelang.compile(main, target="pto")
    x = torch.arange(128, dtype=torch.int32)
    delta = (x * 7 % 137 - 4).short()
    mask = (x.to(torch.int64) * 0x01020304).to(torch.uint32)
    out = torch.empty((4, 128), device="npu", dtype=torch.int32)
    for width in (1, 2, 4, 8, 16, 32):
        kernel(x.npu(), delta.npu(), mask.npu(), out, width)
        expected = x.repeat(4, 1)
        for i, d in enumerate(delta.tolist()):
            base = i // width * width
            end = base + width
            expected[0, i] = base + d % width
            if 0 <= (i ^ d) < end:
                expected[1, i] = i ^ d
            if 0 <= d <= i - base:
                expected[2, i] = i - d
            if 0 <= d < end - i:
                expected[3, i] = i + d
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


def test_shuffle_index_reuse_ignores_masks_and_preserves_types():
    @T.prim_func
    def main(A: T.Tensor((128,), "float16"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((128,), T.float16)
            dst = T.alloc_shared((128,), T.float32)
            T.copy(A, src)
            with T.SimdVF():
                x = T.alloc_var(T.float16)
                for g, j in T.Parallel(8, 16):
                    x = T.shfl_xor(src[16 * g + j], 1, mask=0x0000FFFF)
                for i in T.Parallel(128):
                    y = T.shfl_xor(x, 1, mask=0xFFFF0000)
                    dst[i] = T.shfl_xor(T.Cast(T.float32, y), 1, mask=0xFFFF0000)
            T.copy(dst, B)

    assert _lower(main).count("pto.vmi.vxor(") == 2
    kernel = tilelang.compile(main, target="pto")
    x = torch.arange(128, dtype=torch.float16)
    out = torch.empty(128, dtype=torch.float32, device="npu")
    kernel(x.npu(), out)
    expected = x.reshape(-1, 2).flip(1).flatten().float()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def _conditional_initialization(initialized):
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.float32)
            dst = T.alloc_shared((64,), T.float32)
            T.copy(A, src)
            with T.SimdVF(lanes=64):
                x = T.alloc_local((1,), T.float32)
                if initialized:
                    for i in T.Parallel(64):
                        x[0] = src[i]
                for i in T.Parallel(64):
                    if src[i] > 0:
                        x[0] = -src[i]
                for _i in T.Parallel(64):
                    x[0] = T.shfl_xor(x[0], 1, width=8)
                for i in T.Parallel(64):
                    dst[i] = x[0]
            T.copy(dst, B)

    return main


def test_shuffle_requires_initialized_lanes():
    with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*conditional write"):
        _lower(_conditional_initialization(False))
    kernel = tilelang.compile(_conditional_initialization(True), target="pto")
    x = torch.arange(-32, 32, dtype=torch.float32)
    out = torch.empty_like(x).npu()
    kernel(x.npu(), out)
    torch.testing.assert_close(out.cpu(), -x.abs().view(-1, 2).flip(1).flatten(), rtol=0, atol=0)


def test_serial_shuffle_contribution():
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((3, 16), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.float32)
            dst = T.alloc_shared((48,), T.float32)
            T.copy(A, src)
            with T.SimdVF(lanes=64):
                for step in T.serial(3):
                    acc = T.alloc_reducer((16,), T.float32, op="sum")
                    T.reducer_init(acc)
                    for g, j in T.Parallel(16, 4):
                        index = T.bind((4 * g + j + step) % 8)
                        T.reducer_update(acc[g], T.shfl_sync(src[4 * g + j], index, width=8))
                    T.finalize_reducer(acc, dst[step * 16 : step * 16 + 16])
            T.copy(dst, B)

    kernel = tilelang.compile(main, target="pto")
    x = torch.arange(64, dtype=torch.float32)
    out = torch.empty((3, 16), device="npu")
    kernel(x.npu(), out)
    expected = torch.stack([x.view(-1, 8).roll(-step, 1).view(-1, 4).sum(1) for step in range(3)])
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


def _transpose(update):
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32"), C: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.float32)
            dst = T.alloc_shared((64,), T.float32)
            back = T.alloc_shared((64,), T.float32)
            T.copy(A, src)
            with T.SimdVF(lanes=64):
                x = T.alloc_var(T.float32)
                y = T.alloc_var(T.float32)
                for g, j in T.Parallel(16, 4):
                    x = src[g * 4 + j]
                    if update:
                        x = x + 1
                for g, j in T.Parallel(16, 4):
                    src_lane = T.bind(j * 4 + g % 4)
                    y = T.shfl_sync(x, src_lane, width=16)
                    dst[g * 4 + j] = y
                for i in T.Parallel(64):
                    if update:
                        y = y * 2
                    x = y
                    x = T.shfl_sync(x, 4 * (i % 4) + (i % 16) // 4, width=16)
                for g, j in T.Parallel(16, 4):
                    back[g * 4 + j] = x
            T.copy(dst, B)
            T.copy(back, C)

    return main


@pytest.mark.parametrize("update", [False, True])
def test_transpose_snapshots(update):
    kernel = tilelang.compile(_transpose(update), target="pto")
    source = kernel.get_kernel_source()
    indices = re.findall(r"pto\.vmi\.vselr\(\w+, (\w+)\)", source)
    assert len(indices) == 2 and indices[0] == indices[1]
    assert source.count("pto.vmi.vci(") == 1
    assert source.count("pto.vmi.vload(") == 1 and source.count("pto.vmi.vstore(") == 2
    t, r, c = torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij")
    x = (100 * t + 10 * r + c).float()
    dst = torch.empty(64, device="npu")
    back = torch.empty_like(dst)
    kernel(x.flatten().npu(), dst, back)
    value = x + 1 if update else x
    torch.testing.assert_close(dst.cpu(), value.transpose(1, 2).flatten(), rtol=0, atol=0)
    torch.testing.assert_close(dst.cpu()[1::16], value.flatten()[4::16], rtol=0, atol=0)
    torch.testing.assert_close(back.cpu(), (value * 2 if update else value).flatten(), rtol=0, atol=0)


def _sinkhorn(repeat, lanes=64):
    eps = 1e-6

    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32"), Sums: T.Tensor((16,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((lanes,), T.float32)
            dst = T.alloc_shared((lanes,), T.float32)
            maxima = T.alloc_shared((16,), T.float32)
            rows = T.alloc_shared((16,), T.float32)
            cols = T.alloc_shared((16,), T.float32)
            T.copy(A, src[:64])
            with T.SimdVF(lanes=lanes):
                x = T.alloc_var(T.float32)
                y = T.alloc_var(T.float32)
                maximum = T.alloc_reducer((16,), T.float32, op="max")
                T.reducer_init(maximum)
                for g, j in T.Parallel(16, 4):
                    x = src[g * 4 + j]
                    T.reducer_update(maximum[g], x)
                T.finalize_reducer(maximum, maxima)
                for g, _j in T.Parallel(16, 4):
                    x = T.exp(x - maxima[g])
                for step in T.serial(repeat):
                    row_sum = T.alloc_reducer((16,), T.float32, op="sum")
                    col_sum = T.alloc_reducer((16,), T.float32, op="sum")
                    T.reducer_init(row_sum)
                    for g, _j in T.Parallel(16, 4):
                        T.reducer_update(row_sum[g], x)
                    T.finalize_reducer(row_sum, rows)
                    for g, j in T.Parallel(16, 4):
                        denom = T.bind(rows[g])
                        x = T.Select(step == 0, x / denom + eps, x / (denom + eps))
                        y = T.shfl_sync(x, 4 * j + g % 4, width=16)
                    T.reducer_init(col_sum)
                    for g, _j in T.Parallel(16, 4):
                        T.reducer_update(col_sum[g], y)
                    T.finalize_reducer(col_sum, cols)
                    for g, j in T.Parallel(16, 4):
                        y = y / (cols[g] + eps)
                        x = T.shfl_sync(y, 4 * j + g % 4, width=16)
                for g, j in T.Parallel(16, 4):
                    dst[4 * g + j] = x
            T.copy(dst[:64], B)
            T.copy(cols, Sums)

    return main


@pytest.mark.parametrize("lanes", [64, 128, 256])
def test_sinkhorn_layout(lanes, monkeypatch):
    stages = _capture_stages(_sinkhorn(3, lanes=lanes), monkeypatch)
    before = stages["VectorizeParallelToPTO_before"]
    loops = [loop for loop in nodes(before, tvm.tirx.For) if "pto_parallel_loop_layout" in loop.annotations]
    assert len(loops) == 7
    for loop in loops:
        inner = loop.body
        assert isinstance(inner, tvm.tirx.For) and inner.kind == tvm.tirx.ForKind.PARALLEL
        assert (int(loop.extent), int(inner.extent)) == (16, 4)
        layout = loop.annotations["pto_parallel_loop_layout"]
        assert [int(extent) for extent in layout.get_input_shape()] == [lanes // 4, 4]
        analyzer = tvm.arith.Analyzer()
        analyzer.bind(loop.loop_var, tvm.ir.Range(0, 16))
        analyzer.bind(inner.loop_var, tvm.ir.Range(0, 4))
        coords = [loop.loop_var, inner.loop_var]
        assert analyzer.can_prove_equal(layout.map_forward_thread(coords)[0], loop.loop_var * 4 + inner.loop_var)
        assert analyzer.can_prove_equal(layout.map_forward_index(coords)[0], 0)
    after = stages["VectorizeParallelToPTO"]
    assert not calls(after, "tl.shfl_sync")
    for select in calls(after, "tl.vmi.vselr"):
        assert [str(a.dtype) for a in select.args] == [f"float32x{lanes}", f"int32x{lanes}"]
        assert str(select.dtype) == f"float32x{lanes}"


@pytest.mark.parametrize("repeat,lanes", [(1, 64), (3, 64), (3, 128), (3, 256)])
def test_sinkhorn(repeat, lanes):
    kernel = tilelang.compile(_sinkhorn(repeat, lanes), target="pto")
    x = torch.randn(4, 4, 4, generator=torch.Generator().manual_seed(42))
    out = torch.empty(64, device="npu")
    sums = torch.empty(16, device="npu")
    kernel(x.flatten().npu(), out, sums)
    eps = 1e-6
    expected = x.softmax(-1) + eps
    for step in range(repeat):
        if step:
            expected = expected / (expected.sum(-1, keepdim=True) + eps)
        denom = expected.sum(-2, keepdim=True)
        expected = expected / (denom + eps)
    torch.testing.assert_close(sums.cpu(), denom.flatten())
    torch.testing.assert_close(out.cpu(), expected.flatten())
