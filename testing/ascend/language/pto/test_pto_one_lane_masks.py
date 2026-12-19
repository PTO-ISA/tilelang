"""Point arithmetic, masked consumers and external scalar ownership on PTO."""

import operator

import pytest
import tilelang.ascend.language as T
from tilelang import tvm

from testing.ascend.language.pto.test_pto_parallel_vectorize_structure import _collect, _lower_capture, _vmi_calls

pytestmark = pytest.mark.pto


def lower_ops(kernel):
    mod, _ = _lower_capture(kernel)
    values = {b.var: b.value for b in _collect(mod, lambda n: isinstance(n, tvm.tirx.Bind))}
    return _vmi_calls(mod), values


def masked_point(offset, dtype, inner_guard):
    @T.prim_func
    def main(X: T.Tensor((128,), dtype), Y: T.Tensor((128,), dtype), alpha: T.float32, flag: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), dtype)
            y = T.alloc_shared((128,), dtype)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(1):
                    if alpha > T.float32(0.5):
                        if inner_guard:
                            if flag > 0:
                                y[i + offset] = x[i + offset] * T.Cast(dtype, 2)
                        else:
                            y[i + offset] = x[i + offset] * T.Cast(dtype, 2)
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("offset", [0, 127])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("inner_guard", [True, False])
def test_point_write_uses_branch_mask(offset, dtype, inner_guard):
    ops, values = lower_ops(masked_point(offset, dtype, inner_guard))
    (load,) = ops["tl.vmi.vload"]
    assert int(load.annotations["size"]) == 1
    (store,) = ops["tl.vmi.vscatter" if offset else "tl.vmi.vstore"]
    broadcast = values[store.args[0]]
    assert int(broadcast.annotations["group"]) == 1
    mul = values[broadcast.args[0]]
    assert mul.dtype.lanes == 1 and mul.op.name == "tl.vmi.vmul"
    assert values[store.args[-1]].op.name == "tl.vmi.vand"
    assert store.args[-1].dtype.lanes == 128


def comparison_kernel(dtype, cmp, reverse):
    @T.prim_func
    def main(X: T.Tensor((128,), dtype), Y: T.Tensor((256,), "int32"), k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), dtype)
            y = T.alloc_shared((256,), "int32")
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                scale = T.bind(x[0] * T.Cast(dtype, 0.5))
                limit = T.bind(x[1] * T.Cast(dtype, 0.5))
                for i in T.Parallel(129):
                    if cmp(limit, scale) if reverse else cmp(scale, limit):
                        plus = T.bind(k + 1)
                        y[i] = plus
                    else:
                        minus = T.bind(k - 1)
                        y[i] = minus
            T.copy(y, Y)

    return main


RELATIONS = [operator.lt, operator.le, operator.gt, operator.ge, operator.eq, operator.ne]


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("cmp", RELATIONS)
@pytest.mark.parametrize("reverse", [True, False])
def test_point_compare_then_else(dtype, cmp, reverse):
    ops, values = lower_ops(comparison_kernel(dtype, cmp, reverse))
    (compare,) = ops["tl.vmi.vcmp"]
    assert compare.dtype.lanes == 128
    for operand in compare.args[:2]:
        brc = values[operand]
        assert int(brc.annotations["group"]) == 1
        assert values[brc.args[0]].dtype.lanes == 1
    then, otherwise = ops["tl.vmi.vstore"]
    assert not then.args[-1].same_as(otherwise.args[-1])
    for store in (then, otherwise):
        assert values[store.args[-1]].args[0].same_as(compare.args[2])


def cast_kernel(mode, sat, lanes=128, rounding="rn", mid="float16"):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((lanes,), mid)):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((lanes,), mid)
            T.copy(X, x)
            with T.SimdVF(lanes=lanes):
                if mode in ("input", "both"):
                    source = T.bind(x[0])
                else:
                    source = x[0]
                if mode in ("output", "both"):
                    h = T.bind(T.cast(source, mid, round=rounding, sat=sat))
                else:
                    h = T.cast(source, mid, round=rounding, sat=sat)
                for i in T.Parallel(lanes):
                    y[i] = h
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("mode", ["inline", "input", "output", "both"])
@pytest.mark.parametrize("sat", [False, True])
@pytest.mark.parametrize("lanes", [64, 128, 256])
def test_cast_before_broadcast(mode, sat, lanes):
    ops, values = lower_ops(cast_kernel(mode, sat, lanes))
    (cast,) = ops["tl.vmi.vcvt"]
    assert cast.dtype.lanes == 1 and str(cast.annotations["rounding"].value) == "R"
    assert cast.annotations["saturate"].value == ("SAT" if sat else "NOSAT")
    (store,) = ops["tl.vmi.vstore"]
    assert values[store.args[0]].annotations["group"].value == 1


def slot_kernel(n, mode, dtype="int32"):
    @T.prim_func
    def main(Y: T.Tensor((128,), dtype), flag: T.int32, scale: T.float32):
        with T.Kernel(1):
            y = T.alloc_shared((128,), dtype)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                counter = T.alloc_var(dtype, init=10)
                for i in T.Parallel(n):
                    if mode == "constant":
                        counter = T.Cast(dtype, 1)
                    elif mode == "varying":
                        counter = T.cast(i, dtype)
                    elif mode == "serial":
                        for _j in T.serial(2):
                            counter = T.Cast(dtype, 1)
                    elif mode == "add":
                        counter += T.Cast(dtype, 1)
                    elif mode == "integer":
                        if flag > 0:
                            counter = T.Cast(dtype, 1)
                    elif mode == "float":
                        if scale > 0:
                            counter += T.Cast(dtype, 1)
                        else:
                            y[i] = counter
                    elif mode == "else":
                        if scale > 0:
                            y[i] = counter
                        else:
                            counter = T.Cast(dtype, 0)
                    y[i] = counter
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("n", [1, 128])
@pytest.mark.parametrize("dtype", ["int32", "float32"])
@pytest.mark.parametrize("mode", ["read", "constant", "varying", "add", "integer", "float", "else", "serial"])
def test_external_slot_read_only(n, dtype, mode):
    kernel = slot_kernel(n, mode, dtype)
    if mode == "read":
        _lower_capture(kernel)
    else:
        with pytest.raises(tvm.error.InternalError, match=r"VerifyParallelToPTO.*external ordinary storage write: counter.*read-only"):
            _lower_capture(kernel)


@pytest.mark.parametrize("n", [1, 128])
@pytest.mark.parametrize("write", [False, True])
def test_external_array_read_only(n, write):
    @T.prim_func
    def main(Y: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            y = T.alloc_shared((128,), "int32")
            with T.SimdVF(lanes=128):
                counter = T.alloc_local((1,), "int32")
                counter[0] = 10
                for i in T.Parallel(n):
                    if write:
                        counter[0] = 1
                    y[i] = counter[0]
            T.copy(y, Y)

    if write:
        with pytest.raises(tvm.error.InternalError, match=r"VerifyParallelToPTO.*counter.*read-only"):
            _lower_capture(main)
    else:
        _lower_capture(main)


def nested_kernel(mode):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), alpha: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "float32")
            y = T.alloc_shared((256,), "float32")
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                scale = T.bind(alpha * T.float32(0.25))
                for i in T.Parallel(129):
                    if mode == "parent":
                        if x[i] > 0:
                            if alpha * 0.25 > 0.5:
                                y[i] = 1.0
                            else:
                                y[i] = 2.0
                    elif mode == "serial":
                        for r in T.serial(2):
                            if x[r] > 0.0:
                                y[i] = x[r]
                    elif mode == "guard":
                        if k >= 0 and k < 128:  # noqa: SIM102 - guard the load with a real scalar branch
                            if x[k] > 0.0:
                                y[i] = 1.0
                    elif mode == "convert":
                        if T.cast(scale, T.int32) >= 1:
                            y[i] = 1.0
                    elif mode == "bind":
                        keep = T.bind(scale > 0.5)
                        if keep and x[i] > 0:
                            y[i] = 1.0
                        elif not keep or x[i] < 0:
                            y[i] = 2.0
                    elif mode == "mixed":
                        if k > 0 and scale > x[i]:
                            y[i] = 3.0
                        elif x[i] > scale:
                            y[i] = 4.0
                    else:
                        if y[0] > 0.0:
                            y[i] = -1.0
                        else:
                            y[i] = 2.0
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("mode", ["parent", "serial", "guard", "convert", "bind", "mixed", "snapshot"])
def test_branch_mask_sources(mode):
    mod, _ = _lower_capture(nested_kernel(mode))
    calls = _vmi_calls(mod)
    assert all(s.args[-1].dtype.lanes == 128 for s in calls["tl.vmi.vstore"])
    if mode == "guard":
        branches = _collect(mod, lambda n: isinstance(n, tvm.tirx.IfThenElse))
        guarded = []
        for branch in branches:
            tvm.tirx.stmt_functor.post_order_visit(branch.then_case, guarded.append)
        assert any(isinstance(n, tvm.tirx.BufferLoad) and n.buffer.name == "x" for n in guarded)
    if mode == "snapshot":
        assert len(calls.get("tl.vmi.vcmps", []) + calls.get("tl.vmi.vcmp", [])) == 1
    if mode == "convert":
        assert calls["tl.vmi.vcvt"][0].dtype.lanes == 1
        assert any("group" in b.annotations for b in calls["tl.vmi.vbrc"])


def nested_cast_kernel(mid, rounding):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.float32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                a = T.bind(x[0])
                x[0] = T.float32(100)
                h = T.bind(T.cast(T.cast(a, mid, round=rounding, sat=False), T.float32))
                for i in T.Parallel(128):
                    y[i] = h
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("mid", ["float16", "bfloat16"])
@pytest.mark.parametrize("rounding", ["rn", "rz"])
def test_nested_point_cast(mid, rounding):
    ops, _ = lower_ops(nested_cast_kernel(mid, rounding))
    narrow, widen = ops["tl.vmi.vcvt"]
    assert str(narrow.dtype) == mid and str(widen.dtype) == "float32"
    assert narrow.annotations["rounding"].value == ("R" if rounding == "rn" else "Z")
    assert narrow.annotations["saturate"].value == "NOSAT"
    assert "rounding" not in widen.annotations and "saturate" not in widen.annotations


def counters():
    @T.prim_func
    def main(Y: T.Tensor((256,), "int32")):
        with T.Kernel(1):
            y = T.alloc_shared((256,), "int32")
            with T.SimdVF(lanes=128):
                c = T.alloc_var("int32", init=10)
                for i in T.Parallel(128):
                    y[i] = c
                c += 1
                for i in T.Parallel(128):
                    y[128 + i] = c
            T.copy(y, Y)

    return main


def converted_index(mode, rounding=""):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((128,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "float32")
            y = T.alloc_shared((128,), "float32")
            saved = T.alloc_shared((1,), "int32")
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                idx = T.bind(T.cast(x[0] * alpha, "int32", round=rounding))
                if mode == "base":
                    for i in T.Parallel(128):
                        y[i] = x[i + idx]
                elif mode == "serial":
                    for r in T.serial(idx):
                        for i in T.Parallel(128):
                            y[i] = x[i + r]
                elif mode == "readback":
                    saved[0] = idx
                else:
                    for i in T.Parallel(128):
                        y[i] = T.cast(i + idx, "float32")
            if mode == "readback":
                with T.SimdVF(lanes=128):
                    row = T.bind(saved[0])
                    for i in T.Parallel(128):
                        y[i] = x[(row % 2) * 128 + i]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("mode", ["base", "serial", "readback", "alu"])
def test_cast_consumers(mode):
    if mode in ("base", "serial"):
        with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*reload it as a scalar of the same type"):
            _lower_capture(converted_index(mode))
    else:
        ops, _ = lower_ops(converted_index(mode))
        assert str(ops["tl.vmi.vcvt"][0].dtype) == "int32"
        if mode == "readback":
            assert len(ops["tl.vmi.vstore"][0].args) == 3
        else:
            assert any("group" in b.annotations for b in ops["tl.vmi.vbrc"])


def test_update_between_units():
    ops, _ = lower_ops(counters())
    assert len(ops["tl.vmi.vstore"]) == 2


@pytest.mark.parametrize("n", [1, 128])
def test_external_slot_view_write(n):
    @T.prim_func
    def main(Y: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            y = T.alloc_shared((128,), "int32")
            with T.SimdVF(lanes=128):
                counter = T.alloc_local((1,), "int32")
                counter[0] = 1
                alias = T.view(counter)
                for i in T.Parallel(n):
                    alias[0] = i
                    y[i] = counter[0]
            T.copy(y, Y)

    with pytest.raises(tvm.error.InternalError, match=r"VerifyParallelToPTO.*external ordinary storage write: alias.*read-only"):
        _lower_capture(main)


@pytest.mark.parametrize("write", [False, True])
def test_captured_scalar_between_units(write):
    @T.prim_func
    def main(Y: T.Tensor((256,), "int32")):
        with T.Kernel(1):
            counter = T.alloc_var("int32", init=10)
            y = T.alloc_shared((256,), "int32")
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    y[i] = counter
                if write:
                    counter += 1
                for i in T.Parallel(128):
                    y[128 + i] = counter
            T.copy(y, Y)

    if write:
        with pytest.raises(ValueError, match=r"TileLang Semantic Check.*counter.*outside the VF block"):
            _lower_capture(main)
    else:
        _lower_capture(main)


def point_cast_store(source, sat, invalid=False):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float16"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((128,), "float16")
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                if invalid:
                    y[127] = T.Cast("float16", x[0], annotations={"invalid": True})
                elif source == "parameter":
                    y[127] = T.cast(alpha, "float16", sat=sat)
                else:
                    y[127] = T.cast(x[0], "float16", sat=sat)
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("source", ["parameter", "load"])
@pytest.mark.parametrize("sat", [True, False])
def test_point_cast_store(source, sat):
    ops, values = lower_ops(point_cast_store(source, sat))
    (store,) = ops["tl.vmi.vstore"]
    assert len(store.args) == 3
    cast = values[store.args[0]]
    assert cast.dtype.lanes == 1 and cast.op.name == "tl.vmi.vcvt"
    assert cast.annotations["saturate"].value == ("SAT" if sat else "NOSAT")
    assert values[cast.args[0]].op.name == ("tl.vmi.vbrc" if source == "parameter" else "tl.vmi.vload")


def test_point_cast_rejects_unknown_annotation():
    with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*unknown cast annotation"):
        _lower_capture(point_cast_store("load", False, True))


@pytest.mark.parametrize("dtype", ["float16", "float32", "bfloat16"])
def test_point_unary_contract(dtype):
    @T.prim_func
    def main(X: T.Tensor((128,), dtype), Y: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((128,), dtype)
            y = T.alloc_shared((128,), dtype)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                y[0] = T.sqrt(x[0])
            T.copy(y, Y)

    if dtype == "bfloat16":
        with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*sqrt vectorization does not support bfloat16"):
            _lower_capture(main)
    else:
        ops, _ = lower_ops(main)
        assert ops["tl.vmi.vsqrt"][0].dtype.lanes == 1


@pytest.mark.parametrize("offset", [3, 65539])
def test_masked_point_offset_window(offset):
    @T.prim_func
    def main(Y: T.Tensor((65568,), "float16"), alpha: T.float32):
        with T.Kernel(1):
            y = T.alloc_shared((65568,), "float16")
            with T.SimdVF(lanes=128):
                for i in T.Parallel(1):
                    if alpha > 0:
                        y[i + offset] = T.float16(1)
            T.copy(y, Y)

    ops, values = lower_ops(main)
    (scatter,) = ops["tl.vmi.vscatter"]
    assert int(scatter.args[2]) == offset - 3
    assert int(values[scatter.args[3]].args[0]) == 3


@pytest.mark.parametrize("mode", ["offset", "bind"])
def test_external_scalar_address(mode):
    @T.prim_func
    def main(X: T.Tensor((256,), "int32"), Y: T.Tensor((128,), "int32"), row: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((128,), "int32")
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                counter = T.alloc_var("int32", init=row)
                for i in T.Parallel(128):
                    if mode == "bind":
                        following = T.bind(counter + 1)
                        y[i] = x[i] + following
                    else:
                        y[i] = x[(counter % 2) * 128 + i]
            T.copy(y, Y)

    ops, _ = lower_ops(main)
    assert len(ops["tl.vmi.vload"]) == 1


def cross_unit_cast(lanes, n):
    @T.prim_func
    def main(X: T.Tensor((2 * lanes,), "float32"), Y: T.Tensor((2 * lanes,), "float16"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((2 * lanes,), "float32")
            y = T.alloc_shared((2 * lanes,), "float16")
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(lanes + 1):
                    if alpha > 0:
                        x[i] = alpha
                h = T.bind(T.cast(x[lanes], "float16", sat=False))
                for j in T.Parallel(n):
                    y[j] = h
            T.copy(y, Y)

    return main


CROSS_UNIT_CASES = [(vl, length) for vl in (64, 128, 256) for length in (1, vl, vl + 1)]


@pytest.mark.parametrize("lanes,n", CROSS_UNIT_CASES)
def test_cross_unit_cast(lanes, n):
    ops, _ = lower_ops(cross_unit_cast(lanes, n))
    (cast,) = ops["tl.vmi.vcvt"]
    assert cast.dtype.lanes == 1 and cast.annotations["saturate"].value == "NOSAT"
    first, second = ops["tl.vmi.vstore"]
    if n == 1:
        assert len(second.args) == 3
    else:
        assert second.args[-1].dtype.lanes == lanes
        assert not first.args[-1].same_as(second.args[-1])


@pytest.mark.parametrize("write", [False, True])
def test_point_index_behind_bind_chain(write):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                row = T.bind(T.cast(alpha, "int32", round="rp"))
                for i in T.Parallel(128):
                    base = T.bind(row * 128)
                    offset = T.bind(base + i)
                    if write:
                        y[offset] = x[i]
                    else:
                        y[i] = x[offset]
            T.copy(y, Y)

    with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*reload it as a scalar of the same type"):
        _lower_capture(main)


def shared_condition(lanes, mode="float"):
    @T.prim_func
    def main(X: T.Tensor((lanes,), "float32"), Y: T.Tensor((lanes,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((lanes,), "float32")
            out = T.alloc_shared((lanes,), "float32")
            T.copy(X, a)
            T.copy(Y, out)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(lanes):
                    if i % 2 == 1:
                        if mode == "integer":
                            p = T.bind(T.cast(a[0], T.int32, round="rp") > 0)
                        elif mode == "logic":
                            p = T.bind((a[0] > 0.5) & ~(a[1] < 0.0))
                        else:
                            p = T.bind(a[0] > 0.5)
                        v = T.bind(T.Select(p, a[1], a[2]))
                        if p:
                            out[i] = v + a[i]
                        else:
                            out[i] = v - a[i]
            T.copy(out, Y)

    return main


@pytest.mark.parametrize("lanes", [64, 128, 256])
@pytest.mark.parametrize("mode", ["float", "integer", "logic"])
def test_shared_condition(lanes, mode):
    ops, defs = lower_ops(shared_condition(lanes, mode))
    comparisons = [c for op in ("tl.vmi.vcmps", "tl.vmi.vcmp") for c in ops.get(op, []) if c.dtype.lanes == 1]
    assert len(comparisons) == (2 if mode == "logic" else 1)
    for comparison in comparisons:
        mask = defs[comparison.args[2]]
        assert mask.op.name == "tl.vmi.create_mask" and int(mask.annotations["size"]) == int(mask.args[0]) == 1
    # The value select and the broadcast flag consume the same snapshot.
    value, flag = ops["tl.vmi.vsel"]
    assert value.args[0].same_as(flag.args[0])
    assert value.dtype.lanes == flag.dtype.lanes == value.args[0].dtype.lanes == 1
    (wide,) = [c for c in ops["tl.vmi.vbrc"] if c.args[0] in defs and defs[c.args[0]].same_as(flag)]
    assert wide.dtype.lanes == lanes and int(wide.annotations["group"]) == 1
    (use,) = [c for c in ops["tl.vmi.vcmps"] if c.args[0] in defs and defs[c.args[0]].same_as(wide)]
    assert defs[use.args[2]].op.name == "tl.vmi.vand"
    for store in ops["tl.vmi.vstore"]:
        assert defs[store.args[-1]].args[0].same_as(use.args[2])


def selected_float():
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32"), n: T.int32):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            out = T.alloc_shared((128,), "float32")
            T.copy(X, a)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    out[i] = T.Select(n > 0, a[0], a[1])
            T.copy(out, Y)

    return main


def test_native_condition_selects_float_in_vmi():
    ops, defs = lower_ops(selected_float())
    (select,) = ops["tl.vmi.vsel"]
    assert str(select.dtype) == "float32"
    count = defs[select.args[0]]
    assert count.op.name == "tl.vmi.create_mask" and int(count.annotations["size"]) == 1
    (store,) = ops["tl.vmi.vstore"]
    assert int(defs[store.args[0]].annotations["group"]) == 1


def inside_cast(mode, sat, rounding):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float16")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            out = T.alloc_shared((128,), "float16")
            T.copy(X, a)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if mode == "inline":
                        out[i] = T.cast(a[0], "float16", sat=sat, round=rounding)
                    elif mode == "input":
                        x = T.bind(a[0])
                        out[i] = T.cast(x, "float16", sat=sat, round=rounding)
                    elif mode == "result":
                        h = T.bind(T.cast(a[0], "float16", sat=sat, round=rounding))
                        out[i] = h
                    else:
                        x = T.bind(a[0])
                        h = T.bind(T.cast(x, "float16", sat=sat, round=rounding))
                        out[i] = h
            T.copy(out, Y)

    return main


@pytest.mark.parametrize("mode", ["inline", "input", "result", "both"])
@pytest.mark.parametrize("sat", [False, True])
@pytest.mark.parametrize("rounding", ["", "rn", "rz"])
def test_cast_in_parallel(mode, sat, rounding):
    ops, defs = lower_ops(inside_cast(mode, sat, rounding))
    (cast,) = ops["tl.vmi.vcvt"]
    assert str(cast.dtype) == "float16"
    assert cast.annotations["rounding"].value == ("Z" if rounding == "rz" else "R")
    assert cast.annotations["saturate"].value == ("SAT" if sat else "NOSAT")
    (store,) = ops["tl.vmi.vstore"]
    assert int(defs[store.args[0]].annotations["group"]) == 1


def test_point_reinterpret_before_broadcast():
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "uint32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            out = T.alloc_shared((128,), "uint32")
            T.copy(X, a)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    bits = T.bind(T.reinterpret(a[0] * T.float32(0.5), "uint32"))
                    out[i] = bits
            T.copy(out, Y)

    ops, defs = lower_ops(main)
    (view,) = ops["tl.vmi.vinterpret_cast"]
    assert str(view.args[0].dtype) == "float32" and str(view.dtype) == "uint32"
    (store,) = ops["tl.vmi.vstore"]
    brc = defs[store.args[0]]
    assert brc.op.name == "tl.vmi.vbrc" and int(brc.annotations["group"]) == 1
