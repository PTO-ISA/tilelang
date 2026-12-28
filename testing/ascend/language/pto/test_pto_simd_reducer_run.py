"""Required device checks; missing NPU/PTOAS is a failure, never a skip."""

import pytest
import torch
import tilelang
from testing.ascend.language.pto.test_pto_simd_reducer import (
    _assert_multi_output_stages,
    _watch_stages,
    bf16_row_reducer,
    grouped_coefficient_kernel,
    integer_reducer_kernel,
    reducer_2d_consumer,
    reducer_after_serial,
    reducer_kernel,
    seed_snapshot_kernel,
)

pytestmark = pytest.mark.pto

CASES = [(128, 1), (128, 17), (128, 257), (128, 4096), (64, 129), (256, 513)]


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("op", ["sum", "max", "min"])
@pytest.mark.parametrize("lanes,n", CASES)
def test_reducer_numerics(dtype, op, lanes, n):
    assert hasattr(torch, "npu"), "NPU runtime is required"
    td = getattr(torch, dtype)
    p = (n + lanes - 1) // lanes * lanes
    cpu = torch.ones(p, dtype=td)
    if op == "max":
        cpu[:n] = -(torch.arange(n) % 13 + 1).to(td)
        cpu[max(0, n - 1)] = -0.5  # Unique extremum in the tail.
        cpu[n:] = 100
        expected = cpu[:n].max()
    elif op == "min":
        cpu[:n] = (torch.arange(n) % 13 + 1).to(td)
        cpu[0] = 0.5  # Unique extremum in the first chunk.
        cpu[n:] = -100
        expected = cpu[:n].min()
    else:
        # Different lane contributions; at most 4096 and exactly representable.
        cpu[:n] = (torch.arange(n) % 2).to(td) if n == 4096 else 1
        cpu[n:] = 37
        expected = cpu[:n].sum(dtype=torch.float64).to(td)
    kernel = tilelang.compile(reducer_kernel(n=n, lanes=lanes, dtype=dtype, op=op), target="pto")
    out = torch.full((p,), -123, dtype=td).npu()
    result = torch.full((lanes,), -123, dtype=td).npu()
    kernel(cpu.npu(), out, result)
    torch.testing.assert_close(result.cpu()[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(result.cpu()[1:], torch.full((lanes - 1,), -123, dtype=td), rtol=0, atol=0)
    expected_out = torch.full((p,), -123, dtype=td)
    expected_out[:n] = cpu[:n] * expected
    torch.testing.assert_close(out.cpu(), expected_out, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("n", [257, 4096])
def test_one_lane_division(dtype, n):
    td = getattr(torch, dtype)
    p = (n + 127) // 128 * 128
    a = torch.ones(p, dtype=td).npu()
    out = torch.full((p,), -123, dtype=td).npu()
    result = torch.full((128,), -123, dtype=td).npu()
    kernel = tilelang.compile(reducer_kernel(n=n, dtype=dtype, arithmetic=True), target="pto")
    kernel(a, out, result)
    torch.testing.assert_close(out.cpu()[:n], torch.full((n,), n / 4096, dtype=td), rtol=0, atol=0)
    torch.testing.assert_close(out.cpu()[n:], torch.full((p - n,), -123, dtype=td), rtol=0, atol=0)


@pytest.mark.parametrize("op", ["sum", "max", "min"])
@pytest.mark.parametrize("all_false", [False, True])
def test_conditional_and_seed(op, all_false):
    a = torch.full((384,), -2.0, dtype=torch.float32)
    if not all_false:
        a[::3] = 3
        a[256] = 11
    a[257:] = 91
    selected = a[:257][a[:257] > 0]
    if op == "sum":
        expected = selected.sum() + 7
    elif op == "max":
        expected = torch.cat((selected, torch.tensor([7.0]))).max()
    else:
        expected = torch.cat((selected, torch.tensor([7.0]))).min()
    kernel = tilelang.compile(reducer_kernel(op=op, seed=True, conditional=True), target="pto")
    out = torch.full((384,), -123.0).npu()
    result = torch.full((128,), -123.0).npu()
    kernel(a.npu(), out, result)
    torch.testing.assert_close(result.cpu()[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(out.cpu()[:257], a[:257] * expected, rtol=0, atol=0)
    torch.testing.assert_close(out.cpu()[257:], torch.full((127,), -123.0), rtol=0, atol=0)


@pytest.mark.parametrize("vmi_seed,repeat", [(False, 1), (True, 1), (False, 2)])
def test_seed_capture(vmi_seed, repeat):
    kernel = tilelang.compile(seed_snapshot_kernel(vmi_seed, repeat), target="pto", out_idx=-1)
    actual = kernel(torch.ones(384).npu()).cpu()
    expected = torch.tensor([258.0] if vmi_seed else ([264.0] if repeat == 1 else [264.0, 276.0]))
    torch.testing.assert_close(actual[:repeat], expected, rtol=0, atol=0)


def test_mixed_direct_reduce_numerics():
    from testing.ascend.language.pto.test_pto_simd_reducer import mixed_kernel

    kernel = tilelang.compile(mixed_kernel(), target="pto")
    a = torch.arange(256, dtype=torch.float32) % 7
    out = torch.empty(256).npu()
    result = torch.empty(128).npu()
    kernel(a.npu(), out, result)
    total = (a * 2).sum()
    torch.testing.assert_close(result.cpu()[0], total, rtol=0, atol=0)
    torch.testing.assert_close(out.cpu(), a * total + total, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("op", ["sum", "max", "min"])
def test_floating_inputs(dtype, op):
    td = getattr(torch, dtype)
    gen = torch.Generator().manual_seed(20261111)
    a = (torch.rand(384, generator=gen) * 0.5 + 0.25).to(td)
    valid = a[:257].to(torch.float64)
    expected = {"sum": valid.sum, "max": valid.max, "min": valid.min}[op]().to(td)
    a[257:] = 99 if op != "min" else -99
    kernel = tilelang.compile(reducer_kernel(dtype=dtype, op=op), target="pto")
    out = torch.full((384,), -123.0, dtype=td).npu()
    result = torch.full((128,), -123.0, dtype=td).npu()
    kernel(a.npu(), out, result)
    tolerance = 0.002 if dtype == "float16" else 0.000002
    torch.testing.assert_close(result.cpu()[0], expected, rtol=tolerance, atol=0)
    torch.testing.assert_close(out.cpu()[:257], a[:257] * expected, rtol=tolerance * 2, atol=0)
    torch.testing.assert_close(out.cpu()[257:], torch.full((127,), -123.0, dtype=td), rtol=0, atol=0)


def test_reducer_with_parallel_private_allocations():
    kernel = tilelang.compile(reducer_kernel(private=True), target="pto")
    a = torch.arange(384, dtype=torch.float32) % 7
    out = torch.full((384,), -123.0).npu()
    result = torch.full((128,), -123.0).npu()
    kernel(a.npu(), out, result)
    total = (a[:257] + 1).sum()
    expected = torch.full_like(a, -123.0)
    expected[:257] = a[:257] * total
    torch.testing.assert_close(result.cpu()[0], total, rtol=0, atol=0)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["while_direct", "while_alias", "ub_condition"])
def test_result_store_in_scalar_control_flow(mode):
    from testing.ascend.language.pto.test_pto_simd_reducer import result_consumer_kernel

    kernel = tilelang.compile(result_consumer_kernel(mode), target="pto")
    a = torch.arange(384, dtype=torch.float32) % 7
    out = torch.full_like(a, -123).npu()
    kernel(a.npu(), out)
    expected = torch.full_like(a, -123)
    expected[: 2 if mode == "ub_condition" else 1] = a[:257].sum()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["direct", "alias", "scaled", "add"])
def test_2d_reducer_consumer_numerics(mode):
    cpu = torch.arange(256, dtype=torch.float32).reshape(2, 128) - 100
    if mode == "scaled":
        expected = cpu * cpu.mean()
    elif mode == "add":
        expected = cpu + cpu.sum()
    else:
        expected = cpu.mean().expand_as(cpu)
    out = torch.full_like(cpu, float("nan")).npu()
    kernel = tilelang.compile(reducer_2d_consumer(mode), target="pto")
    kernel(cpu.npu(), out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_finalized_result_after_serial():
    cpu = torch.arange(512, dtype=torch.float32).reshape(2, 2, 128)
    out = torch.full_like(cpu[1], float("nan")).npu()
    kernel = tilelang.compile(reducer_after_serial(), target="pto")
    kernel(cpu.npu(), out)
    torch.testing.assert_close(out.cpu(), cpu[1].mean().expand_as(cpu[1]), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32"])
@pytest.mark.parametrize("op", ["sum", "min", "max"])
@pytest.mark.parametrize("lanes", [64, 128, 256])
def test_integer_reducer_numerics(dtype, op, lanes):
    import numpy as np

    n = 2 * lanes + 1
    size = 3 * lanes
    dt = np.dtype(dtype)
    limits = np.iinfo(dt)
    rng = np.random.default_rng(72)
    kernel = tilelang.compile(integer_reducer_kernel(dtype, op, lanes, n), target="pto")
    directed = np.full(size, 7, dtype=dt)
    random = rng.integers(limits.min + 1, limits.max, size=size, dtype=dt)
    if op == "sum":
        directed[0] = directed[-1] = limits.max  # Force wraparound, including the seed.
    else:
        # The tail wins in one input, the seed in the other. Padding is never active.
        extreme = limits.min if op == "min" else limits.max
        directed[n - 1] = extreme + 1 if op == "min" else extreme - 1
        directed[n:-1] = extreme
        random[-1] = extreme
    operation = {"sum": np.add, "min": np.minimum, "max": np.maximum}[op]
    for src in (directed, random):
        expected = operation.reduce(src[:n], dtype=dt, initial=src[-1])
        out = torch.zeros(lanes, dtype=getattr(torch, dtype)).npu()
        kernel(torch.from_numpy(src).npu(), out)
        np.testing.assert_array_equal(out.cpu().numpy(), np.full(lanes, expected, dtype=dt))


@pytest.mark.parametrize(
    "dtype,op,n",
    [
        ("int32", "sum", 256),
        ("uint32", "sum", 65),
        ("int16", "max", 1),
        ("uint16", "min", 17),
        ("int8", "min", 1),
        ("uint8", "max", 65),
    ],
)
def test_integer_reducer_unseeded_point(dtype, op, n):
    import numpy as np

    lanes = 128
    kernel = tilelang.compile(integer_reducer_kernel(dtype, op, lanes, n, seeded=False, uniform=True, point=True), target="pto")
    padded = (n + lanes - 1) // lanes * lanes
    value = -19 if dtype.startswith("int") else 193
    src = np.full(padded, value, dtype=dtype)
    out = torch.full((lanes,), 42, dtype=getattr(torch, dtype)).npu()
    kernel(torch.from_numpy(src).npu(), out)
    expected = np.full(lanes, 42, dtype=dtype)
    expected[0] = n * value if op == "sum" else value
    np.testing.assert_array_equal(out.cpu().numpy(), expected)


def _compile_row_reducer(monkeypatch, groups, width, lanes=128, op="sum"):
    from testing.ascend.language.pto.test_pto_simd_reducer import row_reducer

    func = row_reducer(groups, width, lanes, op=op)
    # Check the inner-axis, grouped and outer-axis plans during the device build.
    plans = {
        (3, 257, 128, "sum"): (128, 1, 3),
        (16, 32, 128, "sum"): (32, 4, 4),
        (130, 32, 128, "sum"): (1, 128, 2),
    }
    plan = plans.get((groups, width, lanes, op))
    if plan is None:
        return tilelang.compile(func, target="pto")
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    stages = _watch_stages(monkeypatch)
    kernel = tilelang.compile(func, target="pto")
    _assert_multi_output_stages(stages, groups, *plan)
    return kernel


@pytest.mark.parametrize("groups,width", [(3, 257), (5, 30), (130, 32)])
def test_multi_output_reducer(groups, width, monkeypatch):
    cpu = torch.arange(groups * width, dtype=torch.float32).reshape(groups, width) % 13
    src = cpu.T.contiguous() if groups >= 128 else cpu
    kernel = _compile_row_reducer(monkeypatch, groups, width)
    out = torch.full((groups,), float("nan")).npu()
    kernel(src.flatten().npu(), out)
    torch.testing.assert_close(out.cpu(), 2 * (cpu.sum(1) + 7), rtol=0, atol=0)


@pytest.mark.parametrize("groups,lanes,op", [(4, 128, "max"), (8, 128, "max"), (16, 64, "max"), (16, 128, "sum"), (16, 256, "min")])
def test_grouped_reducer(groups, lanes, op, monkeypatch):
    cpu = torch.arange(groups * 32, dtype=torch.float32).reshape(groups, 32) % 31
    cpu[::2] -= 64
    rows = torch.arange(1, groups, 2)
    cpu[rows, (rows * 7) % 32] = 64 + rows.float()
    kernel = _compile_row_reducer(monkeypatch, groups, 32, lanes, op)
    source = kernel.get_kernel_source()
    batch = lanes // 32
    collective = {"sum": "vcadd", "max": "vcmax", "min": "vcmin"}[op]
    assert any(f"pto.vmi.{collective}(" in line and f"group={batch}" in line for line in source.splitlines())
    assert any("pto.vmi.vstore(" in line and f"group={batch}" in line and "stride=1" in line for line in source.splitlines())
    out = torch.full((groups,), float("nan")).npu()
    kernel(cpu.flatten().npu(), out)
    expected = {"max": cpu.amax(1).clamp_min(7), "min": cpu.amin(1).clamp_max(7), "sum": cpu.sum(1) + 7}[op]
    torch.testing.assert_close(out.cpu(), 2 * expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "op,groups,width,lanes,expr,rounds,seed",
    [
        ("min", 8, 32, 256, "abs", 1, None),
        ("max", 8, 32, 256, "abs", 1, 0),
        *[
            (op, *case)
            for case in [
                (8, 16, 128, "plain", 1, None),
                (8, 16, 128, "abs", 1, None),
                (8, 16, 128, "cast", 1, None),
                (8, 8, 64, "affine", 1, 3),
                (16, 32, 128, "plain", 2, None),
                (4, 64, 128, "plain", 1, -3),
            ]
            for op in ("min", "max")
        ],
    ],
)
def test_bf16_grouped_extrema(op, groups, width, lanes, expr, rounds, seed):
    func = bf16_row_reducer(groups, width, lanes, op, expr=expr, seed=seed, rounds=rounds)
    kernel = tilelang.compile(func, target="pto", out_idx=-1)
    gen = torch.Generator().manual_seed(128)
    x = torch.randint(-40, 41, (rounds, groups, width), generator=gen).bfloat16()
    x[:, 0].fill_(-9)
    x[:, 0, 0] = -1
    x[:, 1].fill_(9)
    x[:, 1, -1] = 1
    x[0, 2, 0] = -100
    x[0, 2, -1] = 100
    if expr == "cast":
        x = x.float() + 0.03125
    actual = kernel(x.flatten().npu()).cpu()
    values = x.bfloat16()
    if expr == "abs":
        values = x.abs()
    elif expr == "affine":
        values = x * -2 + 1
    expected = (torch.amax if op == "max" else torch.amin)(values, dim=(0, 2))
    if seed is not None:
        expected = expected.clamp_min(seed) if op == "max" else expected.clamp_max(seed)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("op", ["min", "max"])
def test_bf16_extrema_special_values(op):
    kernel = tilelang.compile(bf16_row_reducer(8, 16, 128, op), target="pto", out_idx=-1)
    x = torch.zeros((8, 16), dtype=torch.bfloat16)
    x[0, 0] = -0.0
    x[1, :2] = torch.tensor([-float("inf"), float("inf")])
    x[2, :2] = torch.tensor([-torch.finfo(x.dtype).max, torch.finfo(x.dtype).max])
    x[3, :2] = torch.tensor([-32767, 1], dtype=torch.int16).view(torch.bfloat16)  # signed subnormals
    x[4].fill_(-float("inf"))
    x[5].fill_(float("inf"))
    x[6:, 0] = torch.tensor([0x7FC0, -64], dtype=torch.int16).view(torch.bfloat16)  # both NaN signs
    actual = kernel(x.flatten().npu()).cpu()
    expected = (torch.amax if op == "max" else torch.amin)(x.float(), dim=1).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert actual[0].signbit().item() == (op == "min")


@pytest.mark.parametrize("op", ["min", "max"])
def test_bf16_conditional_extrema_with_tail(op):
    kernel = tilelang.compile(reducer_kernel(257, 128, "bfloat16", op, seed=True, conditional=True), target="pto")
    for all_false in (False, True):
        x = torch.full((384,), -5, dtype=torch.bfloat16)
        if not all_false:
            x[0] = 6
            x[256] = 11 if op == "max" else 2
        x[257:] = 99 if op == "max" else 1
        out = torch.empty_like(x).npu()
        result = torch.empty(128, dtype=x.dtype).npu()
        kernel(x.npu(), out, result)
        expected = 7 if all_false else (11 if op == "max" else 2)
        assert result.cpu()[0].item() == expected
        torch.testing.assert_close(out.cpu()[:257], x[:257] * expected, rtol=0, atol=0)


def _assert_grouped_coefficient_read(source, lanes, batch):
    assert any("pto.vmi.vload(" in line and f"group={batch}, size={batch}, stride=1" in line for line in source.splitlines())
    assert any("pto.vmi.vbrc(" in line and f"group={batch}, size={lanes})" in line for line in source.splitlines())
    assert "pto.vmi.vgather(" not in source


@pytest.mark.parametrize(
    "layout,lanes,groups,width,rows,pitch",
    [
        ("flat", 128, 16, 32, 1, 16),
        ("2d", 128, 16, 32, 1, 16),
        ("2d", 64, 16, 32, 1, 16),
        ("flat", 128, 16, 16, 1, 16),
        ("2d", 128, 224, 32, 2, 256),
        ("2d_inner_serial", 128, 8, 32, 2, 8),
    ],
)
def test_grouped_coefficient_read(layout, lanes, groups, width, rows, pitch):
    from tilelang.ascend import language as T

    channels = groups * width
    size = rows * channels
    batch = lanes // width

    @T.prim_func
    def main(A: T.Tensor((size,), "float32"), C: T.Tensor((rows * pitch,), "float32"), Out: T.Tensor((size,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((size,), "float32")
            coeff = T.alloc_shared((rows * pitch,), "float32")
            dst = T.alloc_shared((size,), "float32")
            T.copy(A, x)
            T.copy(C, coeff)
            with T.SimdVF(lanes=lanes):
                if layout == "2d_inner_serial":
                    for g, j in T.Parallel(groups, width):
                        for row in T.serial(rows):
                            pos = row * channels + g * width + j
                            dst[pos] = x[pos] * coeff[row * pitch + g]
                else:
                    for row in T.serial(T.uint16(rows)):
                        if layout == "flat":
                            for i in T.Parallel(channels):
                                pos = row * channels + i
                                dst[pos] = x[pos] * coeff[row * pitch + i // width]
                        else:
                            for g, j in T.Parallel(groups, width):
                                pos = row * channels + g * width + j
                                dst[pos] = x[pos] * coeff[row * pitch + g]
            T.copy(dst, Out)

    kernel = tilelang.compile(main, target="pto")
    _assert_grouped_coefficient_read(kernel.get_kernel_source(), lanes, batch)
    x = torch.arange(size, dtype=torch.float32) - 2
    coeff = torch.arange(rows * pitch, dtype=torch.float32) - 7
    out = torch.empty_like(x).npu()
    kernel(x.npu(), coeff.npu(), out)
    active = coeff.view(rows, pitch)[:, :groups].reshape(-1)
    torch.testing.assert_close(out.cpu(), x * active.repeat_interleave(width), rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype,lanes,batch,out_dtype",
    [
        ("int8", 64, 2, "int8"),
        ("uint8", 256, 8, "uint8"),
        ("float16", 128, 8, "float16"),
        ("bfloat16", 256, 8, "bfloat16"),
        ("bfloat16", 256, 16, "bfloat16"),
        ("int16", 64, 4, "int16"),
        ("uint16", 256, 8, "uint8"),
        ("float32", 128, 16, "float32"),
        ("int32", 256, 8, "int32"),
        ("int32", 256, 32, "int32"),
        ("uint32", 256, 32, "uint32"),
    ],
)
def test_typed_grouped_coefficient_read(dtype, lanes, batch, out_dtype):
    kernel = tilelang.compile(grouped_coefficient_kernel(dtype, lanes, batch, out_dtype), target="pto")
    source = kernel.get_kernel_source()
    if batch in (16, 32):
        assert "pto.vmi.vgather(" in source
        assert not any("pto.vmi.vbrc(" in line and "group=" in line for line in source.splitlines())
    else:
        _assert_grouped_coefficient_read(source, lanes, batch)

    values = torch.arange(4 * batch).reshape(2, 2 * batch)
    values = (values + 128 if dtype.startswith("uint") else values - 33).to(getattr(torch, dtype))
    expected = values.to(getattr(torch, out_dtype)).repeat_interleave(lanes // batch, dim=1)
    out = torch.empty_like(expected).npu()
    kernel(values.npu(), out)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("flat,per_token_seed", [(False, False), (True, False), (False, True)], ids=["2d", "1d", "2d-token-seed"])
def test_per_token_quant(flat, per_token_seed):
    from testing.ascend.language.pto.test_pto_simd_reducer import per_token_quant

    groups, width, tokens = 8, 32, 3
    kernel = tilelang.compile(per_token_quant(groups, flat, tokens, per_token_seed), target="pto")
    source = kernel.get_kernel_source()
    assert "pto.vmi.vcmax" in source and "pto.vmi.vgather" not in source
    for op in ("vstore", "vload", "vbrc"):
        assert any(f"pto.vmi.{op}(" in line and "group=4" in line for line in source.splitlines())
    assert any("pto.vmi.vcvt(" in line and 'saturate="SAT"' in line and 'rounding="R"' in line for line in source.splitlines())
    # Decreasing token magnitudes exercise reuse; zero and tiny groups exercise the seed.
    values = torch.arange(groups * width).reshape(groups, width) % 31 - 15
    x = (values * torch.tensor([2.0, 1e-5, 0.5])[:, None, None]).to(torch.bfloat16)
    x[:, 4:, -1] = torch.tensor([32, 64, 128, 256]) * torch.tensor([2.0, 1e-5, 0.5])[:, None]
    x[:, 0] = 0
    x[1, 1] = 1e-5
    x[:, 1, 0] = torch.tensor([448, 1e-5, 2], dtype=x.dtype)
    x[:, 2, -1] = torch.tensor([-480, -2e-4, -3], dtype=x.dtype)
    x[2, 3, :5] = torch.tensor([448, 432, 1.0625, -1.0625, 1.1875], dtype=x.dtype)
    floor = torch.tensor([1e-4, 2e-4, 5e-5]) if per_token_seed else torch.full((tokens,), 1e-4)
    amax = torch.maximum(x.float().abs().amax(-1), floor[:, None])
    inv = torch.div(torch.full_like(amax, 448), amax)
    ref = (x.float() * inv.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    q = torch.empty((tokens, groups * width), dtype=torch.uint8).npu().view(torch.float8_e4m3fn)
    scale = torch.full((tokens, groups), float("nan"))
    if per_token_seed:
        scale[:, 0] = floor
    scale = scale.npu()
    kernel(x.reshape(tokens, -1).npu(), q, scale)
    torch.testing.assert_close(scale.cpu(), amax / 448, rtol=2e-6, atol=0)
    assert torch.equal(q.view(torch.uint8).cpu(), ref.view(torch.uint8).reshape_as(q))


@pytest.mark.parametrize("groups", [8, 130])
def test_reducer_region_guards(groups):
    from testing.ascend.language.pto.test_pto_simd_reducer import reducer_result_region

    x = (torch.arange(groups * 32).view(groups, 32) % 57 - 31).float()
    src = x.T.contiguous() if groups >= 128 else x
    kernel = tilelang.compile(reducer_result_region(groups, initialized=True), target="pto")
    for sentinel in (137, -931):
        expected = torch.arange(groups + 16).float() + sentinel
        out = expected.npu()
        expected[8:-8] = 2 * (x.sum(1) + 7)
        kernel(src.flatten().npu(), out)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_adjacent_result_slices_numerics():
    from testing.ascend.language.pto.test_pto_simd_reducer import reducer_result_slices

    x = torch.arange(256, dtype=torch.float32) - 37
    out = torch.full((24,), float("nan")).npu()
    kernel = tilelang.compile(reducer_result_slices(), target="pto")
    assert "pto.vmi.vcadd" in kernel.get_kernel_source()
    kernel(x.npu(), out)
    expected = torch.cat((x[:8], x.view(8, 32).sum(1), x[16:24]))
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("self_fill,prior_scalar", [(False, False), (True, False), (False, True)])
def test_local_fill_result_numerics(self_fill, prior_scalar):
    from testing.ascend.language.pto.test_pto_simd_reducer import local_fill_result

    x = torch.arange(256 if prior_scalar else 128, dtype=torch.float32) - 53
    out = torch.empty_like(x).npu()
    kernel = tilelang.compile(local_fill_result(self_fill, prior_scalar), target="pto")
    source = kernel.get_kernel_source()
    assert "pto.vmi.vcmax" in source
    assert "result_snapshot" in source
    assert "group=1" in source
    kernel(x.npu(), out)
    expected = x + x[:128].max()
    if prior_scalar:
        expected[:128] = x[:128] + 5
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("pointer", [False, True])
def test_vmi_store_before_finalize_numerics(pointer):
    from testing.ascend.language.pto.test_pto_simd_reducer import vmi_initialized_reducer_result

    x = (torch.arange(256) % 23 - 9).float()
    out = torch.full((9,), float("nan")).npu()
    kernel = tilelang.compile(vmi_initialized_reducer_result(pointer=pointer), target="pto")
    assert "pto.vmi.vstore" in kernel.get_kernel_source()
    kernel(x.npu(), out)
    expected = torch.cat((x.view(8, 32).sum(1), torch.tensor([5.0])))
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_mixed_reducer_producers():
    from testing.ascend.language.pto.test_pto_simd_reducer import mixed_reducer_producers

    x = (torch.arange(256).view(8, 32) % 19 - 12 + torch.arange(8)[:, None]).float()
    out = torch.empty(8).npu()
    kernel = tilelang.compile(mixed_reducer_producers(), target="pto")
    source = kernel.get_kernel_source().splitlines()
    for batch in (4, 8):
        assert any("pto.vmi.vcmax(" in line and f"group={batch}" in line for line in source)
    kernel(x.flatten().npu(), out)
    expected = x.amax(1).clamp_min(7) + x.flatten()[:128].view(8, 16).amax(1)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
