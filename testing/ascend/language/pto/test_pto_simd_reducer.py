"""PTO reducer state, horizontal finalization and one-lane consumers."""

import pytest
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.engine.lower import lower

pytestmark = pytest.mark.pto


def reducer_kernel(
    n=257, lanes=128, dtype="float32", op="sum", seed=False, arithmetic=False, conditional=False, private=False, uniform=False
):
    padded = (n + lanes - 1) // lanes * lanes

    @T.prim_func
    def main(A: T.Tensor((padded,), dtype), Out: T.Tensor((padded,), dtype), Result: T.Tensor((lanes,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((padded,), dtype)
            b = T.alloc_shared((padded,), dtype)
            out = T.alloc_shared((lanes,), dtype)
            T.copy(A, a)
            T.copy(Out, b)
            T.copy(Result, out)
            with T.SimdVF(lanes=lanes):
                acc = T.alloc_reducer((1,), dtype, op=op)
                result = T.alloc_local((1,), dtype)
                if seed:
                    T.reducer_init(acc, T.Cast(dtype, 7))
                else:
                    T.reducer_init(acc)
                for i in T.Parallel(n):
                    if private:
                        value = T.alloc_var(dtype, init=T.Cast(dtype, 1))
                        scratch = T.alloc_local((1,), dtype)
                        scratch[0] = a[i] + value
                        T.reducer_update(acc[0], scratch[0])
                    elif conditional:
                        if a[i] > T.Cast(dtype, 0):
                            T.reducer_update(acc[0], a[i])
                    else:
                        T.reducer_update(acc[0], a[0 if uniform else i])
                T.finalize_reducer(acc, result)
                alias = result[0]
                out[0] = alias
                for i in T.Parallel(n):
                    if arithmetic:
                        b[i] = a[i] * (alias / T.Cast(dtype, 4096))
                    else:
                        b[i] = a[i] * alias
            T.copy(b, Out)
            T.copy(out, Result)

    return main


def result_consumer_kernel(mode, dtype="float32", op="sum", offset=0):
    cast_dtype = "float16" if dtype == "float32" else "float32"
    out_dtype = cast_dtype if mode.startswith("cast") else dtype

    @T.prim_func
    def main(A: T.Tensor((384,), dtype), Out: T.Tensor((384,), out_dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((384,), dtype)
            out = T.alloc_shared((384,), out_dtype)
            T.copy(A, a)
            T.copy(Out, out)
            with T.SimdVF(lanes=128):
                acc = T.alloc_reducer((1,), dtype, op=op)
                result = T.alloc_local((1,), dtype)
                T.reducer_init(acc)
                for i in T.Parallel(257):
                    T.reducer_update(acc[0], a[i])
                T.finalize_reducer(acc, result)
                alias = result[0]
                alias2 = alias
                if mode == "while_direct" or mode == "while_alias":
                    keep = T.alloc_var("bool", init=True)
                    while keep:
                        if mode == "while_alias":
                            out[0] = alias2
                        else:
                            out[0] = result[0]
                        keep = False
                elif mode == "if_result":
                    if result[0] > 0:
                        out[0] = T.Cast(dtype, 1)
                elif mode == "while_result":
                    while (alias2 > 0) & (a[0] > 0):
                        out[0] = T.Cast(dtype, 1)
                elif mode == "ub_condition":
                    out[0] = result[0]
                    if out[0] > 0:
                        out[1] = result[0]
                elif mode == "point" or mode == "point_alias":
                    for i in T.Parallel(1):
                        if mode == "point":
                            out[i + offset] = result[0]
                        else:
                            out[i + offset] = alias2
                elif mode == "cast_alias":
                    for i in T.Parallel(257):
                        out[i] = T.Cast(cast_dtype, alias2)
                else:
                    for i in T.Parallel(257):
                        out[i] = T.Cast(cast_dtype, result[0])
            T.copy(out, Out)

    return main


@pytest.mark.parametrize("mode", ["point", "point_alias"])
@pytest.mark.parametrize("dtype,op,horizontal_op", [("float32", "sum", "tl.vmi.vcadd"), ("uint32", "max", "tl.vmi.vcmax")])
def test_parallel_point_writeback(mode, dtype, op, horizontal_op, monkeypatch):
    from tilelang import tvm
    from testing.ascend._ir import calls, nodes

    after = _capture_stages(result_consumer_kernel(mode, dtype, op), monkeypatch)["VectorizeParallelToPTO"]
    (store,) = calls(after, "tl.vmi.vstore")
    value, ptr, offset = store.args
    analyzer = tvm.arith.Analyzer()
    for loop in nodes(after, tvm.tirx.For):
        analyzer.bind(loop.loop_var, tvm.ir.Range.from_min_extent(loop.min, loop.extent))
    assert analyzer.can_prove_equal(ptr.args[1], 1)
    assert analyzer.can_prove_equal(offset, 0)

    binds = {b.var: b.value for b in nodes(after, tvm.tirx.Bind)}
    while isinstance(value, tvm.tirx.Var):
        value = binds[value]
    (horizontal,) = calls(after, horizontal_op)
    assert str(horizontal.dtype) == dtype
    (write,) = [s for s in nodes(after, tvm.tirx.BufferStore) if s.buffer.same_as(value.buffer)]
    assert binds[write.value].same_as(horizontal)


def test_parallel_point_nonzero_uniform_offset(monkeypatch):
    from testing.ascend._ir import calls

    after = _capture_stages(result_consumer_kernel("point", "uint32", "max", offset=1), monkeypatch)["VectorizeParallelToPTO"]
    (store,) = calls(after, "tl.vmi.vstore")
    assert len(store.args) == 3 and store.args[0].dtype.lanes == int(store.args[1].args[1]) == 1
    assert not calls(after, "tl.vmi.vscatter")


def reducer_2d_consumer(mode):
    out_dtype = "float16" if mode == "cast" else "float32"

    @T.prim_func
    def main(A: T.Tensor((2, 128), "float32"), Out: T.Tensor((2, 128), out_dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((2, 128), "float32")
            out = T.alloc_shared((2, 128), out_dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                acc = T.alloc_reducer((1,), "float32", op="sum")
                result = T.alloc_local((1,), "float32")
                T.reducer_init(acc)
                for i, j in T.Parallel(2, 128):
                    T.reducer_update(acc[0], a[i, j])
                T.finalize_reducer(acc, result)
                alias = T.bind(result[0])
                for i, j in T.Parallel(2, 128):
                    if mode == "direct":
                        out[i, j] = result[0] / T.float32(256)
                    elif mode == "alias":
                        out[i, j] = alias / T.float32(256)
                    elif mode == "scaled":
                        out[i, j] = a[i, j] * (result[0] / T.float32(256))
                    elif mode == "uniform":
                        out[i, j] = a[0, 0] / T.float32(256)
                    elif mode == "cast":
                        inner_alias = T.bind(alias)
                        out[i, j] = T.Cast("float16", inner_alias)
                    else:
                        out[i, j] = a[i, j] + result[0]
            T.copy(out, Out)

    return main


def reducer_after_serial():
    @T.prim_func
    def main(A: T.Tensor((2, 2, 128), "float32"), Out: T.Tensor((2, 128), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((2, 2, 128), "float32")
            out = T.alloc_shared((2, 128), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                acc = T.alloc_reducer((1,), "float32", op="sum")
                result = T.alloc_local((1,), "float32")
                for k in T.serial(2):
                    T.reducer_init(acc)
                    for i, j in T.Parallel(2, 128):
                        T.reducer_update(acc[0], a[k, i, j])
                    T.finalize_reducer(acc, result)
                for i, j in T.Parallel(2, 128):
                    out[i, j] = result[0] / T.float32(256)
            T.copy(out, Out)

    return main


@pytest.mark.parametrize("mode", ["direct", "alias", "scaled", "add", "after_serial"])
def test_2d_reducer_consumer(mode, monkeypatch):
    from tilelang import tvm
    from testing.ascend._ir import calls, nodes

    kernel = reducer_after_serial() if mode == "after_serial" else reducer_2d_consumer(mode)
    mod = _capture_stages(kernel, monkeypatch)["VectorizeParallelToPTO"]
    binds = {b.var: b.value for b in nodes(mod, tvm.tirx.Bind)}
    (store,) = calls(mod, "tl.vmi.vstore")
    consumer = binds[store.args[0]]
    if mode in ("scaled", "add"):
        assert consumer.op.name == ("tl.vmi.vmul" if mode == "scaled" else "tl.vmi.vadd")
        consumer = binds[consumer.args[1]]
    assert consumer.op.name == "tl.vmi.vbrc"
    assert int(consumer.annotations["size"]) == 128 and int(consumer.annotations["group"]) == 1
    value = consumer.args[0]
    if mode != "add":
        div = binds[value]
        assert div.op.name == "tl.vmi.vdiv" and div.dtype.lanes == 1
        mask = binds[div.args[2]]
        assert mask.op.name == "tl.vmi.create_mask" and int(mask.annotations["size"]) == int(mask.args[0]) == 1
        value = div.args[0]
    while isinstance(value, tvm.tirx.Var):
        value = binds[value]
    writes = [s for s in nodes(mod, tvm.tirx.BufferStore) if s.buffer.same_as(value.buffer)]
    assert [binds[s.value].op.name for s in writes] == (["tl.vmi.vbrc", "tl.vmi.vcadd"] if mode == "after_serial" else ["tl.vmi.vcadd"])


def test_2d_reducer_uniform_data_arithmetic():
    assert "pto.vmi.vdiv(" in _lower(reducer_2d_consumer("uniform")).kernel_source


def test_2d_reducer_candidate_cast_rejection():
    with pytest.raises(Exception, match="PTO layout inference.*casting a one-lane VMI value"):
        _lower(reducer_2d_consumer("cast"))


@pytest.mark.parametrize("mode,wrapper", [("if_result", "If"), ("while_result", "While")])
def test_region_condition_requires_scalar(mode, wrapper):
    with pytest.raises(Exception, match=rf"VerifyParallelToPTO.*region-level {wrapper} condition.*depends on VMI value"):
        _lower(result_consumer_kernel(mode))


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("mode", ["cast_direct", "cast_alias"])
def test_one_lane_result_cast_rejected(dtype, mode):
    with pytest.raises(Exception, match="VerifyParallelToPTO.*casting a one-lane VMI value"):
        _lower(result_consumer_kernel(mode, dtype))


def _lower(f):
    target = normalize_pto_target("pto")
    with target:
        return lower(f, target=target)


@pytest.mark.parametrize("op", ["sum", "max", "min"])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_reducer_codegen(dtype, op):
    source = _lower(reducer_kernel(dtype=dtype, op=op)).kernel_source
    assert {"sum": "pto.vmi.vcadd", "max": "pto.vmi.vcmax", "min": "pto.vmi.vcmin"}[op] in source
    assert "group=1" in source
    assert "pto.vmi.vsel" in source


@pytest.mark.parametrize("seed", [False, True])
@pytest.mark.parametrize("dtype", ["int32", "uint32"])
@pytest.mark.parametrize("op", ["min", "max"])
def test_integer_extrema_reducer_codegen(seed, dtype, op, monkeypatch):
    from tilelang import tvm
    from testing.ascend._ir import calls, nodes

    kernel = reducer_kernel(n=65, lanes=64, dtype=dtype, op=op, seed=seed)
    after = _capture_stages(kernel, monkeypatch)["VectorizeParallelToPTO"]
    binds = nodes(after, tvm.tirx.Bind)
    (compare,) = calls(after, "tl.vmi.vcmp")
    assert [str(arg.dtype) for arg in compare.args[:2]] == [f"{dtype}x64"] * 2
    (horizontal,) = calls(after, "tl.vmi.vc" + op)
    assert str(horizontal.args[0].dtype) == f"{dtype}x64"
    assert int(horizontal.annotations["group"]) == 1
    result = next(bind.var for bind in binds if bind.value.same_as(horizontal))
    combines = calls(after, "tl.vmi.v" + op)
    if seed:
        (combine,) = combines
        assert combine.args[0].same_as(result)
        assert [str(arg.dtype) for arg in combine.args[:2]] == [dtype, dtype]
        seed_broadcast = next(bind.value for bind in binds if bind.var.same_as(combine.args[1]))
        assert seed_broadcast.op.name == "tl.vmi.vbrc"
        seed_load = next(bind.value for bind in binds if bind.var.same_as(seed_broadcast.args[0]))
        seed_store = next(store for store in nodes(after, tvm.tirx.BufferStore) if store.buffer.same_as(seed_load.buffer))
        assert int(seed_store.value) == 7
        result = next(bind.var for bind in binds if bind.value.same_as(combine))
    else:
        assert not combines
    assert any(store.value.same_as(result) for store in nodes(after, tvm.tirx.BufferStore))


@pytest.mark.parametrize("dtype", ["int32", "uint32"])
@pytest.mark.parametrize("op", ["min", "max"])
def test_integer_extrema_reducer_uniform_input(dtype, op):
    kernel = reducer_kernel(n=65, lanes=64, dtype=dtype, op=op, uniform=True)
    assert f"pto.vmi.vc{op}" in _lower(kernel).kernel_source


@pytest.mark.parametrize("lanes", [64, 128, 256])
def test_integer_reducer_single_input(lanes):
    kernel = reducer_kernel(n=1, lanes=lanes, dtype="uint32", op="max")
    assert "pto.vmi.vcmax" in _lower(kernel).kernel_source


def integer_reducer_consumer_kernel(mode):
    @T.prim_func
    def main(A: T.Tensor((64,), "uint32"), Out: T.Tensor((64,), "uint32")):
        with T.Kernel(1):
            src = T.alloc_shared((64,), "uint32")
            out = T.alloc_shared((64,), "uint32")
            T.copy(A, src)
            with T.SimdVF(lanes=64):
                acc = T.alloc_reducer((1,), "uint32", op="max")
                result = T.alloc_local((1,), "uint32")
                T.reducer_init(acc)
                for i in T.Parallel(64):
                    T.reducer_update(acc[0], src[i])
                T.finalize_reducer(acc, result)
                for i in T.Parallel(64):
                    if mode == "alias":
                        saved = T.bind(result[0])
                        out[i] = src[i] * saved
                    elif mode == "bitwise_alias":
                        saved = T.bind(result[0])
                        out[i] = src[i] | (saved & T.uint32(0x807FFFFF))
                    elif mode == "max_alias":
                        saved = T.bind(result[0])
                        out[i] = T.max(saved, T.uint32(7))
                    else:
                        out[i] = T.max(result[0], T.uint32(7))
            T.copy(out, Out)

    return main


@pytest.mark.parametrize("mode, operation", [("alias", "vmul"), ("max", "vsel"), ("max_alias", "vsel"), ("bitwise_alias", "vor")])
def test_integer_reducer_result_consumer(mode, operation, monkeypatch):
    from tilelang import tvm
    from testing.ascend._ir import calls, nodes

    after = _capture_stages(integer_reducer_consumer_kernel(mode), monkeypatch)["VectorizeParallelToPTO"]
    producers = {bind.var: bind.value for bind in nodes(after, tvm.tirx.Bind)}
    (horizontal,) = calls(after, "tl.vmi.vcmax")
    (finalize,) = [
        store for store in nodes(after, tvm.tirx.BufferStore) if store.value in producers and producers[store.value].same_as(horizontal)
    ]
    (output,) = calls(after, "tl.vmi.vstore")
    consumer = producers[output.args[0]]
    assert consumer.op.name == f"tl.vmi.{operation}"
    broadcast = producers[consumer.args[1]]
    assert broadcast.op.name == "tl.vmi.vbrc" and int(broadcast.annotations["group"]) == 1
    source = producers[broadcast.args[0]]
    if mode == "bitwise_alias":
        assert source.op.name == "tl.vmi.vand" and str(source.dtype) == "uint32"
        assert int(producers[source.args[2]].args[0]) == 1
        source = producers[source.args[0]]
    if mode.endswith("alias"):
        assert isinstance(source, tvm.tirx.Var)
        source = producers[source]
    assert isinstance(source, tvm.tirx.BufferLoad) and source.buffer.same_as(finalize.buffer)


def integer_reducer_kernel(dtype, op, lanes=128, n=257, seeded=True, uniform=False, point=False):
    padded = (n + lanes - 1) // lanes * lanes

    @T.prim_func
    def main(A: T.Tensor((padded,), dtype), Out: T.Tensor((lanes,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((padded,), dtype)
            out = T.alloc_shared((lanes,), dtype)
            T.copy(A, a)
            if point:
                T.copy(Out, out)
            with T.SimdVF(lanes=lanes):
                acc = T.alloc_reducer((1,), dtype, op=op)
                result = T.alloc_local((1,), dtype)
                if seeded:
                    T.reducer_init(acc, a[padded - 1])
                else:
                    T.reducer_init(acc)
                for i in T.Parallel(n):
                    T.reducer_update(acc[0], a[0 if uniform else i])
                T.finalize_reducer(acc, result)
                if point:
                    out[0] = result[0]
                else:
                    for i in T.Parallel(lanes):
                        out[i] = result[0]
            T.copy(out, Out)

    return main


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32"])
@pytest.mark.parametrize("op", ["sum", "min", "max"])
def test_integer_reducer_codegen(dtype, op):
    source = _lower(integer_reducer_kernel(dtype, op)).kernel_source
    if op == "sum":
        assert "pto.vmi.vadd(" in source and "pto.vmi.vcadd(" in source
        assert "reassoc=True" not in source
    else:
        assert f"pto.vmi.vc{op}(" in source


@pytest.mark.parametrize("op", ["bitand", "bitor", "bitxor"])
def test_unsupported_pto_reducer_op(op):
    with pytest.raises(Exception, match="PTO reducer requires sum/max/min"):
        _lower(integer_reducer_kernel("int32", op))


@pytest.mark.parametrize("dtype", ["bfloat16", "int64", "uint64"])
def test_unsupported_reducer_dtype(dtype):
    with pytest.raises(Exception, match="Unsupported PTO reducer accumulator dtype"):
        _lower(integer_reducer_kernel(dtype, "sum"))


def test_seed_and_one_lane_arithmetic():
    source = _lower(reducer_kernel(seed=True, arithmetic=True)).kernel_source
    assert "pto.vmi.vdiv" in source


@pytest.mark.parametrize("lanes", [64, 128, 256])
@pytest.mark.parametrize("extent", ["one", "short", "full", "tail"])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("op", ["sum", "max", "min"])
def test_reducer_layout_width(lanes, extent, dtype, op, monkeypatch):
    from tilelang import tvm
    from tilelang.layout.partial_fragment import PartialFragment
    from testing.ascend._ir import calls, nodes

    n = {"one": 1, "short": 17, "full": lanes, "tail": 2 * lanes + 1}[extent]
    stages = _capture_stages(reducer_kernel(n=n, lanes=lanes, dtype=dtype, op=op), monkeypatch)
    vf = next(b for b in nodes(stages["AscendLayoutInference"], tvm.tirx.SBlock) if b.name_hint == "SIMD_VF")
    (partial,) = [layout for buf, layout in vf.annotations["layout_map"].items() if "reducer" in buf.scope()]
    assert isinstance(partial, PartialFragment) and int(partial.combine_size) == lanes
    after = stages["VectorizeParallelToPTO"]
    producers = {b.var: b.value for b in nodes(after, tvm.tirx.Bind)}
    (horizontal,) = calls(after, {"sum": "tl.vmi.vcadd", "max": "tl.vmi.vcmax", "min": "tl.vmi.vcmin"}[op])
    mask = producers[horizontal.args[1]]
    assert mask.op.name == "tl.vmi.create_mask" and int(mask.args[0]) == lanes
    accumulator = producers[horizontal.args[0]].buffer
    writes = [store for store in nodes(after, tvm.tirx.BufferStore) if store.buffer.same_as(accumulator)]
    init = producers[writes[0].value]
    assert init.op.name == "tl.vmi.vbrc" and int(init.annotations["size"]) == lanes


def unsupported_kernel(updates=1, arithmetic="none", seed=False):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), Out: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                acc = T.alloc_reducer((1,), "float32", op="sum")
                result = T.alloc_local((1,), "float32")
                if arithmetic == "seed":
                    T.reducer_init(acc, a[0] + 1)
                elif seed:
                    T.reducer_init(acc, T.float32(7))
                else:
                    T.reducer_init(acc)
                if updates > 0:
                    for i in T.Parallel(128):
                        T.reducer_update(acc[0], a[i])
                        if updates > 1:
                            T.reducer_update(acc[0], a[i])
                T.finalize_reducer(acc, result)
                if arithmetic == "store":
                    a[0] = result[0] / 4096
                elif arithmetic == "bind":
                    scaled = T.bind(result[0] / 4096)
                    a[0] = scaled
                else:
                    a[0] = result[0]
            T.copy(a, Out)

    return main


@pytest.mark.parametrize("updates,seed", [(0, False), (0, True), (2, False)])
def test_update_count_diagnostic(updates, seed):
    with pytest.raises(Exception, match="exactly one static update"):
        _lower(unsupported_kernel(updates=updates, seed=seed))


@pytest.mark.parametrize("arithmetic", ["seed", "store", "bind"])
def test_region_one_lane_arithmetic(arithmetic, monkeypatch):
    from tilelang import tvm
    from testing.ascend._ir import calls, nodes

    mod = _capture_stages(unsupported_kernel(arithmetic=arithmetic), monkeypatch)["VectorizeParallelToPTO"]
    binds = {b.var: b.value for b in nodes(mod, tvm.tirx.Bind)}
    op_name = "vadd" if arithmetic == "seed" else "vdiv"
    ops = [op for op in calls(mod, "tl.vmi." + op_name) if op.dtype.lanes == 1]
    assert ops
    for op in ops:
        mask = binds[op.args[-1]]
        assert mask.op.name == "tl.vmi.create_mask" and int(mask.args[0]) == int(mask.annotations["size"]) == 1


@pytest.mark.parametrize("op", ["sum", "max", "min"])
def test_conditional_reducer(op):
    assert "pto.vmi.vcmp" in _lower(reducer_kernel(op=op, conditional=True)).kernel_source


def seed_snapshot_kernel(vmi_seed=False, repeat=1):
    @T.prim_func
    def main(A: T.Tensor((384,), "float32"), Result: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((384,), "float32")
            out = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                source = T.alloc_local((1,), "float32")
                result = T.alloc_local((1,), "float32")
                if vmi_seed:
                    first = T.alloc_reducer((1,), "float32", op="sum")
                    T.reducer_init(first)
                    for j in T.Parallel(1):
                        T.reducer_update(first[0], a[j])
                    T.finalize_reducer(first, source)
                else:
                    source[0] = T.float32(7)
                for epoch in T.serial(repeat):
                    acc = T.alloc_reducer((1,), "float32", op="sum")
                    T.reducer_init(acc, source[0])
                    source[0] = T.float32(19)
                    for i in T.Parallel(257):
                        T.reducer_update(acc[0], a[i])
                    T.finalize_reducer(acc, result)
                    out[epoch] = result[0]
            T.copy(out, Result)

    return main


@pytest.mark.parametrize("vmi_seed", [False, True])
def test_seed_snapshot_codegen(vmi_seed):
    source = _lower(seed_snapshot_kernel(vmi_seed)).kernel_source
    assert "pto.vmi.vcadd" in source


def test_repeated_epoch_codegen():
    assert "pto.vmi.vcadd" in _lower(seed_snapshot_kernel(repeat=2)).kernel_source


def mixed_kernel():
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), Out: T.Tensor((256,), "float32"), Result: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((256,), "float32")
            b = T.alloc_shared((256,), "float32")
            reduced = T.alloc_shared((1,), "float32")
            out = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    b[i] = a[i] * 2
                T.reduce_sum(b, reduced, dim=0)
                acc = T.alloc_reducer((1,), "float32", op="sum")
                result = T.alloc_local((1,), "float32")
                T.reducer_init(acc)
                for i in T.Parallel(256):
                    T.reducer_update(acc[0], b[i])
                T.finalize_reducer(acc, result)
                out[0] = result[0]
                for i in T.Parallel(256):
                    b[i] = a[i] * result[0] + reduced[0]
            T.copy(b, Out)
            T.copy(out, Result)

    return main


def test_mixed_direct_reduce():
    assert _lower(mixed_kernel()).kernel_source.count("pto.vmi.vcadd") == 2


def _capture_stages(f, monkeypatch):
    snapshots = _watch_stages(monkeypatch)
    _lower(f)
    return snapshots


def _watch_stages(monkeypatch):
    from tilelang import transform
    from tilelang.ascend import transform as ascend

    snapshots = {}
    for owner, name in [(ascend, "AscendLayoutInference"), (transform, "ReducerPlanAndMaterialize"), (ascend, "VectorizeParallelToPTO")]:
        if not hasattr(owner, name):
            continue
        original = getattr(owner, name)

        def factory(*args, _original=original, _name=name, **kwargs):
            run = _original(*args, **kwargs)

            def wrapped(mod):
                snapshots[_name + "_before"] = mod
                result = run(mod)
                snapshots[_name] = result
                return result

            return wrapped

        monkeypatch.setattr(owner, name, factory)
    return snapshots


@pytest.mark.parametrize("lanes", [64, 128, 256])
def test_finalize_dataflow(monkeypatch, lanes):
    from tilelang import tvm
    from testing.ascend._ir import calls, nodes

    s = _capture_stages(reducer_kernel(lanes=lanes, seed=True, arithmetic=True), monkeypatch)
    layout_vf = next(b for b in nodes(s["AscendLayoutInference"], tvm.tirx.SBlock) if b.name_hint == "SIMD_VF")
    layouts = layout_vf.annotations["layout_map"]
    partials = [(b, layout) for b, layout in layouts.items() if "reducer" in b.scope()]
    assert len(partials) == 1 and "PartialFragment" in str(type(partials[0][1]))
    assert not any(b.name == "result" for b in layouts)
    before = s["VectorizeParallelToPTO_before"]
    after = s["VectorizeParallelToPTO"]
    vf = next(b for b in nodes(before, tvm.tirx.SBlock) if b.name_hint == "SIMD_VF")
    states = vf.annotations["tl.pto.reducer_states"]
    assert len(states) == 1
    assert any(b.data.same_as(states[0]) and b.scope() == "local" for b in vf.alloc_buffers)
    final = calls(before, "tl.tileop.pto_finalize_reducer")
    assert len(final) == 1 and [int(x) for x in final[0].annotations["plan_steps"]] == [lanes, 1]
    assert not calls(after, "tl.tileop.pto_finalize_reducer")
    assert all("tl.pto.reducer_states" not in b.annotations for b in nodes(after, tvm.tirx.SBlock))
    binds = nodes(after, tvm.tirx.Bind)
    producer = {b.var: b.value for b in binds}
    horizontal = calls(after, "tl.vmi.vcadd")[0]
    mask = producer[horizontal.args[1]]
    assert mask.op.name == "tl.vmi.create_mask" and int(mask.args[0]) == lanes
    div = calls(after, "tl.vmi.vdiv")[0]
    one_mask = producer[div.args[2]]
    assert int(one_mask.annotations["size"]) == 1 and int(one_mask.args[0]) == 1
    div_var = next(b.var for b in binds if b.value.same_as(div))
    broadcast = next(c for c in calls(after, "tl.vmi.vbrc") if c.args[0].same_as(div_var))
    assert int(broadcast.annotations["group"]) == 1
    assert int(broadcast.annotations["size"]) == lanes
    one_stores = [c for c in calls(after, "tl.vmi.vstore") if len(c.args) == 3]
    assert len(one_stores) == 1 and int(one_stores[0].args[1].args[1]) == 1


@pytest.mark.parametrize(
    "damage,match",
    [
        ("missing", "missing from tl.pto.reducer_states"),
        ("foreign", "allocation"),
        ("odd_plan", "width/scale pairs"),
        ("unsupported_plan", "only plan_steps"),
        ("empty_plan", "only plan_steps"),
    ],
)
def test_materialized_contract_diagnostics(monkeypatch, damage, match):
    from tilelang import tvm
    from tilelang.ascend import transform as ascend
    from tvm.tirx.stmt_functor import ir_transform

    s = _capture_stages(reducer_kernel(), monkeypatch)
    mod = s["VectorizeParallelToPTO_before"]

    def rewrite(node):
        if isinstance(node, tvm.tirx.SBlock) and node.name_hint == "SIMD_VF":
            annotations = dict(node.annotations)
            if damage == "missing":
                annotations.pop("tl.pto.reducer_states")
            if damage == "foreign":
                annotations["tl.pto.reducer_states"] = [tvm.tirx.Var("foreign", "handle")]
            return tvm.tirx.SBlock(
                node.iter_vars,
                node.reads,
                node.writes,
                node.name_hint,
                node.body,
                node.init,
                node.alloc_buffers,
                node.match_buffers,
                annotations,
            )
        if isinstance(node, tvm.tirx.Call) and node.op.name == "tl.tileop.pto_finalize_reducer" and damage.endswith("plan"):
            annotations = dict(node.annotations)
            annotations["plan_steps"] = [
                tvm.tirx.IntImm("int32", x) for x in {"odd_plan": [128], "unsupported_plan": [64, 1], "empty_plan": []}[damage]
            ]
            return tvm.tirx.Call(node.dtype, node.op, node.args, annotations=annotations)

    changed = tvm.IRModule({g: f.with_body(ir_transform(f.body, None, rewrite)) for g, f in mod.functions.items()})
    with pytest.raises(Exception, match=match):
        ascend.VerifyParallelToPTO()(changed)


def test_plan_element_type_checked(monkeypatch):
    from tilelang import tvm
    from tilelang.ascend import transform as ascend
    from tvm.tirx.stmt_functor import ir_transform

    mod = _capture_stages(reducer_kernel(), monkeypatch)["VectorizeParallelToPTO_before"]

    def rewrite(node):
        if isinstance(node, tvm.tirx.Call) and node.op.name == "tl.tileop.pto_finalize_reducer":
            return tvm.tirx.Call(node.dtype, node.op, node.args, annotations={"plan_steps": ["invalid", "invalid"]})

    changed = tvm.IRModule({g: f.with_body(ir_transform(f.body, None, rewrite)) for g, f in mod.functions.items()})
    with pytest.raises(Exception, match="plan_steps must be IntImm"):
        ascend.VerifyParallelToPTO()(changed)


def test_handwritten_vmi_without_lanes_unchanged():
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            b = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            with T.SimdVF():
                value = T.vmi.vload(a[0], size=128)
                T.vmi.vstore(value, b[0])
            T.copy(b, B)

    assert "pto.vmi.vload" in _lower(main).kernel_source


@pytest.mark.parametrize(
    "damage,match",
    [
        ("offset", "single local slot"),
        ("overlap", "independent"),
        ("dtype", "dtype mismatch"),
        ("access", "access_mask"),
    ],
)
def test_finalize_regions_checked(monkeypatch, damage, match):
    from tilelang import tvm
    from tilelang.ascend import transform as ascend
    from testing.ascend._ir import region
    from tvm.tirx.stmt_functor import ir_transform

    mod = _capture_stages(reducer_kernel(), monkeypatch)["VectorizeParallelToPTO_before"]

    def rewrite(node):
        if isinstance(node, tvm.tirx.Call) and node.op.name == "tl.tileop.pto_finalize_reducer":
            args = list(node.args)
            acc = args[0].args[0].buffer
            dst = args[1].args[0].buffer
            if damage == "offset":
                args[1] = region(dst, 2, [1], [1])
            elif damage == "overlap":
                args[1] = region(acc, 2)
            elif damage == "dtype":
                bad = tvm.tirx.decl_buffer((1,), "float16", "bad", scope="local")
                args[1] = region(bad, 2)
            else:
                args[1] = region(dst, 1)
            return tvm.tirx.Call(node.dtype, node.op, args, annotations=node.annotations)

    changed = tvm.IRModule({g: f.with_body(ir_transform(f.body, None, rewrite)) for g, f in mod.functions.items()})
    with pytest.raises(Exception, match=match):
        ascend.VerifyParallelToPTO()(changed)


def row_reducer(groups, width, lanes=128, op="sum", seed=7):
    # Transpose the source for the outer-axis case so loads are contiguous.
    outer = groups >= lanes
    size = groups * width

    @T.prim_func
    def main(A: T.Tensor((size,), "float32"), Out: T.Tensor((groups,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((size,), "float32")
            result = T.alloc_shared((groups,), "float32")
            out = T.alloc_shared((groups,), "float32")
            T.copy(A, src)
            with T.SimdVF(lanes=lanes):
                acc = T.alloc_reducer((groups,), "float32", op=op)
                T.reducer_init(acc, T.float32(seed))
                for g, j in T.Parallel(groups, width):
                    T.reducer_update(acc[g], src[j * groups + g if outer else g * width + j])
                T.finalize_reducer(acc, result)
                for g in T.Parallel(groups):
                    out[g] = result[g] * T.float32(2)
            T.copy(out, Out)

    return main


def bf16_row_reducer(groups, width, lanes, op, *, expr="plain", seed=None, rounds=1):
    size = groups * width
    outer = groups >= lanes
    src_dtype = T.float32 if expr == "cast" else T.bfloat16

    @T.prim_func
    def main(X: T.Tensor((rounds * size,), src_dtype), Y: T.Tensor((groups,), T.bfloat16)):
        with T.Kernel(1):
            src = T.alloc_shared((rounds * size,), src_dtype)
            dst = T.alloc_shared((groups,), T.bfloat16)
            T.copy(X, src)
            with T.SimdVF(lanes=lanes):
                acc = T.alloc_reducer((groups,), T.bfloat16, op=op)
                if seed is None:
                    T.reducer_init(acc)
                else:
                    T.reducer_init(acc, T.bfloat16(seed))
                for t in T.serial(rounds):
                    for g, i in T.Parallel(groups, width):
                        x = src[t * size + (i * groups + g if outer else g * width + i)]
                        if expr == "abs":
                            T.reducer_update(acc[g], T.abs(x))
                        elif expr == "cast":
                            T.reducer_update(acc[g], T.Cast("bfloat16", x))
                        elif expr == "affine":
                            y = x * T.bfloat16(-2) + T.bfloat16(1)
                            T.reducer_update(acc[g], y)
                        else:
                            T.reducer_update(acc[g], x)
                T.finalize_reducer(acc, dst[:])
            T.copy(dst, Y)

    return main


@pytest.mark.parametrize("op", ["min", "max"])
@pytest.mark.parametrize(
    "groups,width,lanes,expr",
    [
        (8, 32, 256, "abs"),
        (8, 16, 128, "plain"),
        (8, 16, 128, "cast"),
        (8, 8, 64, "affine"),
        (16, 32, 128, "plain"),
        (4, 64, 128, "plain"),
    ],
)
def test_bf16_extrema_codegen(op, groups, width, lanes, expr, monkeypatch):
    from tilelang import tvm
    from testing.ascend._ir import calls, nodes

    stages = _watch_stages(monkeypatch)
    f = bf16_row_reducer(groups, width, lanes, op, expr=expr, seed=3)
    source = _lower(f).kernel_source
    after = stages["VectorizeParallelToPTO"]
    batch = lanes // width
    (horizontal,) = calls(after, f"tl.vmi.vc{op}")
    assert int(horizontal.annotations["group"]) == batch
    assert str(horizontal.args[0].dtype) == f"int16x{lanes}"
    assert str(horizontal.dtype) == f"int16x{batch}"
    (store,) = calls(after, "tl.vmi.vstore")
    assert int(store.annotations["group"]) == batch and int(store.annotations["stride"]) == 1
    binds = {b.var: b.value for b in nodes(after, tvm.tirx.Bind)}
    combine = binds[store.args[0]]
    assert combine.op.name == f"tl.vmi.v{op}" and str(combine.dtype) == f"bfloat16x{batch}"
    # The same signed transform must bracket the collective, with NaN
    # adjustment only on the input side. Follow the actual operand chain.
    def transform_input(result):
        xor = binds[result]
        assert xor.op.name == "tl.vmi.vxor"
        bits, flip, mask = xor.args
        select = binds[flip]
        assert select.op.name == "tl.vmi.vsel"
        negative, low15, zero = select.args
        compare = binds[negative]
        assert compare.op.name == "tl.vmi.vcmp" and compare.args[3].value == "lt"
        assert compare.args[0].same_as(bits) and compare.args[1].same_as(zero) and compare.args[2].same_as(mask)
        assert binds[low15].op.name == "tl.vmi.vbrc" and int(binds[low15].args[0]) == 0x7FFF
        assert binds[zero].op.name == "tl.vmi.vbrc" and int(binds[zero].args[0]) == 0
        return binds[bits]

    adjusted = binds[horizontal.args[0]]
    assert adjusted.op.name == "tl.vmi.vsel"
    assert transform_input(adjusted.args[2]).op.name == "tl.vmi.vinterpret_cast"
    restored = binds[combine.args[0]]
    assert restored.op.name == "tl.vmi.vinterpret_cast"
    assert transform_input(restored.args[0]).same_as(horizontal)
    casts = calls(after, "tl.vmi.vcvt")
    if expr == "cast":
        assert casts and all(str(c.dtype) == f"bfloat16x{lanes}" for c in casts)
    else:
        assert not casts and "pto.f32" not in source


@pytest.mark.parametrize("op", ["min", "max"])
def test_bf16_extrema_layouts(op):
    # Tail + conditional update into a single local result.
    source = _lower(reducer_kernel(n=257, dtype="bfloat16", op=op, conditional=True, seed=True)).kernel_source
    assert f"pto.vmi.vc{op}(" in source and "group=1" in source
    # Outer-axis reduction has no horizontal collective and needs no encoding.
    source = _lower(bf16_row_reducer(128, 3, 128, op, seed=3)).kernel_source
    assert f"pto.vmi.vc{op}(" not in source and "pto.vmi.vinterpret_cast(" not in source


def test_bf16_grouped_sum_rejected():
    with pytest.raises(Exception, match="Unsupported PTO reducer accumulator dtype bfloat16"):
        _lower(bf16_row_reducer(8, 32, 256, "sum"))


def grouped_coefficient_kernel(dtype, lanes, batch, out_dtype=None, tail=0):
    out_dtype = out_dtype or dtype
    width = lanes // batch

    @T.prim_func
    def main(C: T.Tensor((2, 2 * batch), dtype), Out: T.Tensor((2, 2 * lanes), out_dtype)):
        with T.Kernel(1):
            coeff = T.alloc_shared((2, 2 * batch), dtype)
            dst = T.alloc_shared((2, 2 * lanes), out_dtype)
            T.copy(C, coeff)
            if tail:
                T.copy(Out, dst)
            with T.SimdVF(lanes=lanes):
                for row in T.serial(2):
                    for chunk in T.serial(2):
                        for lane in T.Parallel(lanes - tail):
                            dst[row, chunk * lanes + lane] = T.Cast(out_dtype, coeff[row, chunk * batch + lane // width])
            T.copy(dst, Out)

    return main


@pytest.mark.parametrize(
    "dtype,lanes,batch,tail",
    [
        ("uint8", 128, 8, 0),
        ("float16", 64, 8, 0),
        ("bfloat16", 256, 16, 0),
        ("int32", 256, 32, 0),
        ("uint16", 256, 8, 1),
    ],
)
def test_grouped_coefficient_falls_back(dtype, lanes, batch, tail):
    source = _lower(grouped_coefficient_kernel(dtype, lanes, batch, tail=tail)).kernel_source
    assert "pto.vmi.vgather(" in source
    assert not any("pto.vmi.vbrc(" in line and "group=" in line for line in source.splitlines())


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_grouped_fp8_coefficient_requires_indexed_payload(dtype):
    with pytest.raises(Exception, match="indexed gather/scatter requires"):
        _lower(grouped_coefficient_kernel(dtype, 256, 8))


def test_grouped_reducer_falls_back_for_unsupported_batch():
    # Sixteen outputs fit one full chunk, but no 16-slot store is available.
    source = _lower(row_reducer(16, 8, op="max")).kernel_source
    # One output per active lane on the outer-axis fallback.
    assert "pto.vmi.create_mask(16, size=128)" in source
    assert "pto.vmi.vcmax" not in source and "group=16" not in source


def per_token_quant(groups, flat, tokens=3, per_token_seed=False):
    width = 32
    hidden = groups * width

    @T.prim_func
    def main(
        X: T.Tensor((tokens, hidden), "bfloat16"),
        Q: T.Tensor((tokens, hidden), "float8_e4m3fn"),
        Scale: T.Tensor((tokens, groups), "float32"),
    ):
        with T.Kernel(1):
            x = T.alloc_shared((hidden,), "bfloat16")
            q = T.alloc_shared((hidden,), "float8_e4m3fn")
            sf = T.alloc_shared((groups,), "float32")
            for token in T.serial(tokens):
                T.copy(X[token, :], x)
                if per_token_seed:
                    T.copy(Scale[token, :], sf)
                with T.SimdVF(lanes=128):
                    acc = T.alloc_reducer((groups,), "float32", op="max")
                    amax = T.alloc_shared((groups,), "float32")
                    inv = T.alloc_shared((groups,), "float32")
                    if per_token_seed:
                        T.reducer_init(acc, sf[0])
                    else:
                        T.reducer_init(acc, T.float32(1e-4))
                    for g, j in T.Parallel(groups, width):
                        val = T.Cast("float32", x[g * width + j])
                        T.reducer_update(acc[g], T.abs(val))
                    T.finalize_reducer(acc, amax)
                    for g in T.Parallel(groups):
                        value = amax[g]
                        inv[g] = T.float32(448) / value
                        sf[g] = value / T.float32(448)
                    if flat:
                        for i in T.Parallel(hidden):
                            q[i] = T.Cast("float8_e4m3fn", T.Cast("float32", x[i]) * inv[i // width])
                    else:
                        for g, j in T.Parallel(groups, width):
                            i = g * width + j
                            q[i] = T.Cast("float8_e4m3fn", T.Cast("float32", x[i]) * inv[g])
                T.copy(q, Q[token, :])
                T.copy(sf, Scale[token, :])

    return main


def local_fill_result(self_fill=False, prior_scalar=False):
    size = 256 if prior_scalar else 128

    @T.prim_func
    def main(A: T.Tensor((size,), "float32"), Out: T.Tensor((size,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((size,), "float32")
            dst = T.alloc_shared((size,), "float32")
            T.copy(A, src)
            with T.SimdVF(lanes=128):
                acc = T.alloc_reducer((1,), "float32", op="max")
                result = T.alloc_local((1,), "float32")
                bias = T.alloc_local((1,), "float32")
                if prior_scalar:
                    T.fill(bias, T.float32(5))
                    for i in T.Parallel(128):
                        dst[i] = src[i] + bias[0]
                T.reducer_init(acc)
                for i in T.Parallel(128):
                    T.reducer_update(acc[0], src[i])
                T.finalize_reducer(acc, result)
                if self_fill:
                    T.fill(result, result[0])
                else:
                    T.fill(bias, result[0])
                for i in T.Parallel(128):
                    idx = i + (128 if prior_scalar else 0)
                    dst[idx] = src[idx] + (result[0] if self_fill else bias[0])
            T.copy(dst, Out)

    return main


def test_local_fill_preserves_prior_scalar(monkeypatch):
    from tilelang import tvm
    from testing.ascend._ir import nodes

    stages = _capture_stages(local_fill_result(prior_scalar=True), monkeypatch)
    after = stages["VectorizeParallelToPTO"]
    vf = next(b for b in nodes(after, tvm.tirx.SBlock) if b.name_hint == "SIMD_VF")
    scalar = next(b for b in vf.alloc_buffers if b.name == "bias")
    vector = next(b for b in vf.alloc_buffers if b.name == "bias_v")
    assert scalar.scope() == "local" and vector.scope() == "local.var"
    loads = nodes(after, tvm.tirx.BufferLoad)
    assert any(load.buffer.data.same_as(scalar.data) for load in loads)
    assert any(load.buffer.data.same_as(vector.data) for load in loads)


def reducer_result_region(groups=8, early=False, initialized=False):
    width = 32
    size = groups * width
    # The result region is surrounded by eight guard elements on either side.
    total = groups + 16
    outer = groups >= 128

    @T.prim_func
    def main(A: T.Tensor((size,), "float32"), Out: T.Tensor((total,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((size,), "float32")
            result = T.alloc_shared((total,), "float32")
            T.copy(A, src)
            if initialized:
                T.copy(Out, result)
            with T.SimdVF(lanes=128):
                acc = T.alloc_reducer((groups,), "float32", op="sum")
                T.reducer_init(acc, T.float32(7))
                if early:
                    for g in T.Parallel(groups):
                        result[g + 8] = result[g + 8] * T.float32(2)
                for g, j in T.Parallel(groups, width):
                    T.reducer_update(acc[g], src[j * groups + g if outer else g * width + j])
                T.finalize_reducer(acc, result[8 : groups + 8])
                for g in T.Parallel(groups):
                    result[g + 8] = result[g + 8] * T.float32(2)
            T.copy(result, Out)

    return main


def test_initialized_ub_read_before_finalize():
    assert "pto.vmi.vload" in _lower(reducer_result_region(early=True, initialized=True)).kernel_source


@pytest.mark.parametrize("pitch", [8, 16])
def test_serial_finalize_slices(pitch):
    from tilelang import tvm

    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), Out: T.Tensor((16,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((256,), "float32")
            result = T.alloc_shared((16,), "float32")
            T.copy(A, src)
            with T.SimdVF(lanes=128):
                for t in T.serial(2):
                    acc = T.alloc_reducer((8,), "float32", op="sum")
                    T.reducer_init(acc)
                    for g, j in T.Parallel(8, 32):
                        T.reducer_update(acc[g], src[g * 32 + j])
                    T.finalize_reducer(acc, result[t * pitch : t * pitch + 8])
            T.copy(result, Out)

    if pitch == 8:
        assert "pto.vmi.vcadd" in _lower(main).kernel_source
    else:
        with pytest.raises(tvm.error.TVMError, match="in bounds"):
            _lower(main)


def reducer_result_slices():
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), Out: T.Tensor((24,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((256,), "float32")
            result = T.alloc_shared((24,), "float32")
            T.copy(A, src)
            T.copy(A[16:24], result[16:24])
            with T.SimdVF(lanes=128):
                slots = T.vmi.vload(src[0], size=8, group=8, stride=1)
                T.vmi.vstore(slots, result[0], group=8, stride=1)
            with T.SimdVF(lanes=128):
                acc = T.alloc_reducer((8,), "float32", op="sum")
                T.reducer_init(acc)
                for g, j in T.Parallel(8, 32):
                    T.reducer_update(acc[g], src[g * 32 + j])
                T.finalize_reducer(acc, result[8:16])
            T.copy(result, Out)

    return main


def vmi_initialized_reducer_result(read_index=7, pointer=False):
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), Out: T.Tensor((9,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((256,), "float32")
            result = T.alloc_shared((256,), "float32")
            probe = T.alloc_shared((1,), "float32")
            T.copy(A, src)
            with T.SimdVF(lanes=128):
                mask = T.vmi.create_mask(8, size=128)
                initial = T.vmi.vbrc(T.float32(5), size=128)
                if pointer:
                    address = T.access_ptr(result[0], "w", extent=256)
                    T.vmi.vstore(initial, address, 8, mask)
                else:
                    T.vmi.vstore(initial, result[8], mask)
            if read_index is not None:
                with T.SimdVF(lanes=128):
                    for i in T.Parallel(1):
                        probe[i] = result[8 + read_index]
            with T.SimdVF(lanes=128):
                acc = T.alloc_reducer((8,), "float32", op="sum")
                T.reducer_init(acc)
                for g, j in T.Parallel(8, 32):
                    T.reducer_update(acc[g], src[g * 32 + j])
                T.finalize_reducer(acc, result[8:16])
            T.copy(result[8:16], Out[:8])
            if read_index is not None:
                T.copy(probe, Out[8:9])

    return main


@pytest.mark.parametrize("pointer", [False, True])
def test_vmi_store_before_finalize(pointer):
    assert "pto.vmi.vstore" in _lower(vmi_initialized_reducer_result(None, pointer)).kernel_source


def test_multi_output_stage_contract(monkeypatch):
    stages = _capture_stages(row_reducer(8, 32), monkeypatch)
    _assert_multi_output_stages(stages, groups=8, combine=32, batch=4, slots=2)


def _assert_multi_output_stages(stages, groups, combine, batch, slots):
    from testing.ascend._ir import calls, nodes

    from tilelang import tvm

    tir = tvm.tirx
    vf = next(b for b in nodes(stages["AscendLayoutInference"], tir.SBlock) if b.name_hint == "SIMD_VF")
    (partial,) = [layout for b, layout in vf.annotations["layout_map"].items() if b.scope() == "local.reducer"]
    (finalize,) = calls(stages["ReducerPlanAndMaterialize"], "tl.tileop.pto_finalize_reducer")
    contribution = finalize.annotations["contribution_layout"]
    assert contribution.is_equal(partial)
    assert int(contribution.get_input_shape()[0]) == groups
    (acc,) = [b for block in nodes(stages["ReducerPlanAndMaterialize"], tir.SBlock) for b in block.alloc_buffers if b.name.endswith("_acc")]
    assert int(acc.shape[0]) == groups
    result = finalize.annotations["result_layout"]
    q, lane = tir.Var("q", "int32"), tir.Var("lane", "int32")
    assert [int(x) for x in result.get_input_shape()] == [slots, batch]
    analyzer = tvm.arith.Analyzer()
    analyzer.bind(lane, tvm.ir.Range(0, batch))
    assert analyzer.can_prove_equal(result.map_forward_index([q, lane])[0], q * batch + lane)
    assert [int(x) for x in finalize.annotations["plan_steps"]] == ([] if combine == 1 else [combine, 1])
    after = stages["VectorizeParallelToPTO"]
    assert not calls(after, "tl.tileop.pto_finalize_reducer")
    (vf,) = [b for b in nodes(after, tir.SBlock) if b.name_hint == "SIMD_VF"]
    (physical,) = [b for b in vf.alloc_buffers if "_acc_v" in b.name]
    assert int(physical.shape[0]) == slots and str(physical.dtype) == "float32x128"
    if combine == 1:
        assert not calls(after, "tl.vmi.vcadd")
        binds = {b.var: b.value for b in nodes(after, tir.Bind)}
        publish = next(c for c in calls(after, "tl.vmi.vstore") if len(c.args) == 4)
        seeded = binds[publish.args[0]]
        assert seeded.op.name == "tl.vmi.vadd"
        assert seeded.args[2].same_as(publish.args[3])
        mask = binds[publish.args[3]]
        assert int(mask.annotations["size"]) == 128
        extent = publish.args[1].args[1]
        assert analyzer.can_prove_equal(mask.args[0], extent)
        (slot,) = tir.analysis.undefined_vars(extent)
        for i in range(slots):
            actual = tir.stmt_functor.substitute(extent, {slot: tir.IntImm(slot.dtype, i)})
            assert int(analyzer.simplify(actual)) == min(batch, groups - i * batch)


def mixed_reducer_producers():
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), Out: T.Tensor((8,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((256,), "float32")
            first = T.alloc_shared((8,), "float32")
            second = T.alloc_shared((8,), "float32")
            dst = T.alloc_shared((8,), "float32")
            T.copy(A, src)
            with T.SimdVF(lanes=128):
                a = T.alloc_reducer((8,), "float32", op="max")
                b = T.alloc_reducer((8,), "float32", op="max")
                T.reducer_init(a, T.float32(7))
                T.reducer_init(b)
                for g, j in T.Parallel(8, 32):
                    T.reducer_update(a[g], src[g * 32 + j])
                T.finalize_reducer(a, first)
                for g, j in T.Parallel(8, 16):
                    T.reducer_update(b[g], src[g * 16 + j])
                T.finalize_reducer(b, second)
                for g in T.Parallel(8):
                    dst[g] = first[g] + second[g]
            T.copy(dst, Out)

    return main


@pytest.mark.parametrize("damage", ["contribution", "result", "missing"])
def test_multi_output_mapping_checked(monkeypatch, damage):
    from tilelang import tvm
    from tilelang.ascend import transform as ascend
    from tilelang.layout import Layout, PartialFragment
    from tvm.tirx.stmt_functor import ir_transform

    mod = _capture_stages(row_reducer(8, 32), monkeypatch)["VectorizeParallelToPTO_before"]

    def rewrite(node):
        if isinstance(node, tvm.tirx.Call) and node.op.name == "tl.tileop.pto_finalize_reducer":
            annotations = dict(node.annotations)
            if damage == "missing":
                annotations.pop("result_layout")
            elif damage == "result":
                annotations["result_layout"] = Layout([2, 4], lambda q, lane: q * 4 + 3 - lane)
            else:
                annotations["contribution_layout"] = PartialFragment(
                    [8],
                    forward_index_fn=lambda g: g // 4,
                    forward_thread_fn=lambda g, rep: g % 4 * 32 + 31 - rep,
                    replicate=32,
                    combine=32,
                )
            return tvm.tirx.Call(node.dtype, node.op, node.args, annotations=annotations)

    changed = tvm.IRModule({g: f.with_body(ir_transform(f.body, None, rewrite)) for g, f in mod.functions.items()})
    with pytest.raises(Exception, match="contribution|result mapping"):
        ascend.VerifyParallelToPTO()(changed)


def test_local_fill_scalar_cast():
    @T.prim_func
    def main(Out: T.Tensor((128,), "float32"), seed: T.int32):
        with T.Kernel(1):
            dst = T.alloc_shared((128,), "float32")
            with T.SimdVF(lanes=128):
                bias = T.alloc_local((1,), "float32")
                T.fill(bias, T.Cast("float32", seed))
                for i in T.Parallel(128):
                    dst[i] = bias[0]
            T.copy(dst, Out)

    assert "pto.vmi.vbrc" in _lower(main).kernel_source
