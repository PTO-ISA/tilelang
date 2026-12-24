"""Ordinary Parallel locals: ownership, mutable snapshots and admission."""

import pytest
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend import transform as ascend
from pto_parallel_test_utils import lower_capture
from tilelang.ascend.target import normalize_pto_target
from tilelang.engine.lower import lower
from testing.ascend._ir import nodes

pytestmark = pytest.mark.pto


def private_kernel(n=131, lanes=64, rows=1, column=False, dtype="int32"):
    p = (n + lanes - 1) // lanes * lanes

    @T.prim_func
    def main(A: T.Tensor((rows * p,), dtype), Seed: T.Tensor((rows * p,), dtype), Out: T.Tensor((rows * p,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((rows * p,), dtype)
            b = T.alloc_shared((rows * p,), dtype)
            T.copy(A, a)
            T.copy(Seed, b)
            with T.SimdVF(lanes=lanes):
                if rows == 1:
                    for i in T.Parallel(n):
                        acc = T.alloc_var(dtype, init=0)
                        tmp = T.alloc_local((1,), dtype)
                        other = T.alloc_local((1,), dtype)
                        acc = acc + a[i]
                        tmp[0] = acc
                        old = tmp[0]
                        tmp[0] = acc + T.Cast(dtype, 7)
                        other[0] = old * T.Cast(dtype, 2)
                        b[i] = other[0] + tmp[0]
                else:
                    for i, j in T.Parallel(n if column else rows, rows if column else n):
                        acc = T.alloc_var(dtype, init=0)
                        tmp = T.alloc_local((1,), dtype)
                        other = T.alloc_local((1,), dtype)
                        pos = j * p + i if column else i * p + j
                        acc = acc + a[pos]
                        tmp[0] = acc
                        old = tmp[0]
                        tmp[0] = acc + T.Cast(dtype, 7)
                        other[0] = old * T.Cast(dtype, 2)
                        b[pos] = other[0] + tmp[0]
            T.copy(b, Out)

    return main


def external_kernel(dtype="float32", mode=0):
    @T.prim_func
    def main(A: T.Tensor((192,), dtype), Out: T.Tensor((192,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((192,), dtype)
            b = T.alloc_shared((192,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                bias = T.alloc_local((1,), dtype)
                if mode == 0:
                    bias[0] = T.Cast(dtype, 3.1)
                elif mode == 1:
                    value = T.Cast(dtype, 3.1)
                    bias[0] = value
                else:
                    bias[0] = a[0]
                for i in T.Parallel(131):
                    tmp = T.alloc_local((1,), dtype)
                    tmp[0] = bias[0]
                    b[i] = tmp[0]
            T.copy(b, Out)

    return main


def _lower(f):
    target = normalize_pto_target("pto")
    with target:
        return lower(f, target=target)


def _assert_verify_rejects(kernel, reason, *, pass_configs=None):
    stages, error = lower_capture(kernel, expect_error=True, pass_configs=pass_configs)
    assert "verify_input" in stages and "verify_output" not in stages, error
    assert reason in str(error)


@pytest.mark.parametrize("column", [False, True])
def test_private_2d_layout(column):
    assert "pto.vmi.vstore" in _lower(private_kernel(rows=3, column=column)).kernel_source


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_external_array_keeps_scalar_type(dtype, mode):
    source = _lower(external_kernel(dtype, mode)).kernel_source
    assert "bias = [None] * 1" in source
    assert "bias[0] = pto." in source
    assert {"float32": "pto.f32", "float16": "pto.f16", "bfloat16": "pto.bf16"}[dtype] in source
    assert "pto.vmi.vbrc" in source


def rejected_kernel(kind, dtype="float32", shape=(1,)):
    @T.prim_func
    def main(A: T.Tensor((64,), dtype), Out: T.Tensor((64,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((64,), dtype)
            b = T.alloc_shared((64,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                ext = T.alloc_local((1,), dtype)
                ext[0] = a[0]
                for i in T.Parallel(64):
                    if kind == "var":
                        acc = T.alloc_var(dtype)
                        acc = a[i]
                        b[i] = acc
                    else:
                        tmp = T.alloc_local(shape, dtype)
                        if kind == "slot":
                            tmp[1] = a[i]
                        elif kind == "dynamic":
                            tmp[i] = a[i]
                        elif kind == "broadcast":
                            tmp[0] = ext[0]
                        elif len(shape) == 2:
                            tmp[0, 0] = a[i]
                        else:
                            tmp[0] = a[i]
                        if len(shape) == 2:
                            b[i] = tmp[0, 0]
                        else:
                            b[i] = tmp[0]
            T.copy(b, Out)

    return main


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_var_typed_zero(dtype):
    source = _lower(rejected_kernel("var", dtype)).kernel_source
    assert "pto.vmi.vbrc(pto.const(" in source
    assert "pto.vmi.vcvt" not in source


@pytest.mark.parametrize(
    "kind,shape,reason",
    [
        ("local", (2,), "requires shape"),
        ("local", (1, 1), "requires shape"),
        ("slot", (1,), "slot must be constant"),
        ("dynamic", (1,), "Local buffer.*indexed by T.Parallel"),
    ],
)
def test_ordinary_storage_rejects_invalid_access(kind, shape, reason):
    with pytest.raises(Exception, match=reason):
        _lower(rejected_kernel(kind, shape=shape))


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_array_copy_and_broadcast_admission(dtype):
    assert "pto.vmi.vload" in _lower(rejected_kernel("local", dtype)).kernel_source
    assert "group=1" in _lower(rejected_kernel("broadcast", dtype)).kernel_source


def test_singleton_private_store_uses_one_lane_mask():
    source = _lower(private_kernel(n=1)).kernel_source
    assert "pto.vmi.vstore" in source
    assert "pto.const(1, dtype=pto.si32)" in source
    assert "pto.vmi.create_mask(remaining, size=64)" in source


def test_direct_scalar_local_codegen_preserves_type():
    # No Parallel or promotion: this is also a regression for ordinary local arrays.
    tx = tvm.tirx
    build = tvm.ffi.get_global_func("target.build.tilelang_pto_without_compile")
    for dtype in ["float32", "float16", "bfloat16"]:
        buf = tx.decl_buffer((1,), dtype, name="bias", scope="local")
        value = tx.Var("value", dtype)
        body = tx.SeqStmt([tx.AllocBuffer(buf), tx.BufferStore(buf, tx.FloatImm(dtype, 3.1), [0]), tx.BufferStore(buf, value, [0])])
        target = normalize_pto_target("pto")
        f = tx.PrimFunc([value], body).with_attr("global_symbol", "main").with_attr("target", target)
        with target:
            source = build(tvm.IRModule({"main": f}), target).inspect_source()
        assert "bias = [None] * 1" in source
        assert "bias[0] = pto.const(" in source
        assert "bias[0] = pto.cast(value," in source


def cross_kernel(kind, n, branch=False):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), Out: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                if kind == "var":
                    x = T.alloc_var("float32", init=2.0)
                    for i in T.Parallel(n):
                        if n == 36:
                            x = 7.0
                        elif branch:
                            if a[i] > 0:
                                x = a[i]
                        else:
                            x = a[i]
                    for j in T.Parallel(64):
                        b[j] = x
                else:
                    tmp = T.alloc_local((1,), "float32")
                    tmp[0] = 2.0
                    for i in T.Parallel(n):
                        if n == 36:
                            tmp[0] = 7.0
                        elif branch:
                            if a[i] > 0:
                                tmp[0] = a[i]
                        else:
                            tmp[0] = a[i]
                    for j in T.Parallel(64):
                        b[j] = tmp[0]
            T.copy(b, Out)

    return main


def init_kernel(explicit):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), Out: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            b = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(128):
                    x = T.alloc_var("float32", init=0.0 if explicit else None)
                    x = x + a[i]
                    b[i] = x
            T.copy(b, Out)

    return main


@pytest.mark.parametrize("kind", ["var", "array"])
@pytest.mark.parametrize("branch", [False, True])
def test_cross_unit_storage(kind, branch):
    stages, _ = lower_capture(cross_kernel(kind, 100, branch))
    mod = stages["vectorize"]
    tx = tvm.tirx
    allocs = [a for a in nodes(mod, tx.AllocBuffer) if "tl.vmi.alloc_kind" in a.annotations]
    assert len(allocs) == 1 and allocs[0].annotations["tl.vmi.alloc_kind"] == "data"
    slot = allocs[0].buffer
    assert slot.dtype == "float32x64" and slot.scope() == "local.var"
    loops = [loop for loop in nodes(mod, tx.For) if loop.kind == tx.ForKind.SERIAL]
    assert len(loops) == 2
    writes = [s for s in nodes(loops[0], tx.BufferStore) if s.buffer.same_as(slot)]
    assert len(writes) == 1
    defs = {b.var: b.value for b in nodes(loops[0], tx.Bind)}
    update = defs[writes[0].value]
    assert update.op.name == "tl.vmi.vsel" and update.args[2].buffer.same_as(slot)
    assert defs[update.args[0]].op.name == ("tl.vmi.vand" if branch else "tl.vmi.create_mask")
    out = next(c for c in nodes(loops[1], tx.Call) if c.op.name == "tl.vmi.vstore")
    read = out.args[0]
    assert isinstance(read, tx.BufferLoad) and read.buffer.same_as(slot)


@pytest.mark.parametrize("explicit", [False, True])
def test_init_position(explicit):
    stages, _ = lower_capture(init_kernel(explicit))
    tx = tvm.tirx
    mod = stages["vectorize"]
    loop = nodes(mod, tx.For)[0]

    def writes(obj):
        return [s for s in nodes(obj, tx.BufferStore) if s.buffer.dtype == "float32x64"]

    assert len(writes(loop)) == 1 + int(explicit)
    assert len(writes(mod)) == 2 + int(explicit)


def lifecycle_kernel(case):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), Out: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            b = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            T.copy(A, b)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(100):
                    if case == "snapshot":
                        x = T.alloc_var("float32")
                        x = a[i]
                        old = x
                        if x > 0:
                            x = x - 100.0
                            x = x + 7.0
                        else:
                            x = x - 3.0
                        b[i] = old * 2.0 + x
                    elif case == "first_write":
                        tmp = T.alloc_local((1,), "float32")
                        if a[i] > 0:
                            tmp[0] = a[i] + 7.0
                        else:
                            tmp[0] = a[i] - 3.0
                        b[i] = tmp[0]
                    else:
                        for _ in T.serial(2):
                            x = T.alloc_var("float32", init=0.0 if case == "reset" else None)
                            x = x + a[i]
                            b[i] = x
            T.copy(b, Out)

    return main


def fp8_tail_kernel(dtype, use_select=False, separate=False):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), Out: T.Tensor((64,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((128,), dtype)
            b = T.alloc_shared((64,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                slot = T.alloc_local((1,), dtype)
                if separate:
                    for i in T.Parallel(64):
                        slot[0] = a[i]
                    for j in T.Parallel(3):
                        slot[0] = a[j + 64]
                elif use_select:
                    for i in T.Parallel(64):
                        slot[0] = a[i]
                        slot[0] = T.Select(i < 36, a[i + 64], slot[0])
                else:
                    for i in T.Parallel(100):
                        slot[0] = a[i]
                for i in T.Parallel(64):
                    b[i] = slot[0]
            T.copy(b, Out)

    return main


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("use_select,separate", [(False, False), (True, False), (False, True)])
def test_fp8_tail_preserves_type(dtype, use_select, separate):
    stages, _ = lower_capture(fp8_tail_kernel(dtype, use_select, separate))
    tx = tvm.tirx
    defs = {b.var: b.value for b in nodes(stages["vectorize"], tx.Bind)}
    store = [s for s in nodes(stages["vectorize"], tx.BufferStore) if s.buffer.dtype == dtype + "x64"][-1]
    merge = defs[store.value]
    assert merge.op.name == "tl.vmi.vsel" and merge.dtype == dtype + "x64"
    assert merge.args[2].buffer.same_as(store.buffer)


@pytest.mark.parametrize("kind", ["var", "array"])
def test_full_chunk_overwrite_needs_no_merge(kind):
    # PTODSL carries the last write. No synthetic read or merge is needed.
    stages, _ = lower_capture(cross_kernel(kind, 128))
    tx = tvm.tirx
    loops = nodes(stages["vectorize"], tx.For)
    assert len(loops) == 2 and int(loops[0].extent) == 2
    store = next(s for s in nodes(loops[0], tx.BufferStore) if s.buffer.dtype == "float32x64")
    assert next(b.value for b in nodes(loops[0], tx.Bind) if b.var.same_as(store.value)).op.name == "tl.vmi.vload"
    assert any(load.buffer.same_as(store.buffer) for load in nodes(loops[1], tx.BufferLoad))


@pytest.mark.parametrize("kind", ["var", "array"])
def test_only_explicitly_saved_local_is_bound(kind):
    # Both kernels save old, overwrite the slot, then use old and the current
    # slot in different operands. Only the source-level save needs a Bind.
    kernel = lifecycle_kernel("snapshot") if kind == "var" else private_kernel()
    stages, _ = lower_capture(kernel)
    tx = tvm.tirx
    (loop,) = nodes(stages["vectorize"], tx.For)
    seq = list(loop.body.seq)
    saves = [
        (i, s) for i, s in enumerate(seq) if isinstance(s, tx.Bind) and isinstance(s.value, tx.BufferLoad) and s.value.dtype.lanes == 64
    ]
    assert len(saves) == 1
    position, saved = saves[0]
    slot = saved.value.buffer
    writes = [i for i, s in enumerate(seq) if isinstance(s, tx.BufferStore) and s.buffer.same_as(slot)]
    assert len(writes) >= 2 and writes[0] < position < writes[1]
    defs = {b.var: b.value for b in nodes(loop, tx.Bind)}
    multiply = next(c for c in nodes(loop, tx.Call) if c.op.name == "tl.vmi.vmul")
    assert multiply.args[0].same_as(saved.var)
    store = next(c for c in nodes(loop, tx.Call) if c.op.name == "tl.vmi.vstore")
    current = defs[store.args[0]].args[1]
    assert isinstance(current, tx.BufferLoad) and current.buffer.same_as(slot)


@pytest.mark.parametrize("case", ["snapshot", "first_write", "serial", "reset"])
def test_local_lifetime(case):
    stages, _ = lower_capture(lifecycle_kernel(case))
    tx = tvm.tirx
    mod = stages["vectorize"]
    slots = [a.buffer for a in nodes(mod, tx.AllocBuffer) if "tl.vmi.alloc_kind" in a.annotations]
    assert len(slots) == 1
    writes = [s for s in nodes(mod, tx.BufferStore) if s.buffer.same_as(slots[0])]
    assert len(writes) == {"snapshot": 5, "first_write": 2, "serial": 2, "reset": 3}[case]
    if case != "first_write":
        # Check the actual initialization, not the earlier frontend warning.
        initial = next(b.value for b in nodes(mod, tx.Bind) if b.var.same_as(writes[0].value))
        assert initial.op.name == "tl.vmi.vbrc" and float(initial.args[0].value) == 0


def test_uninitialized_local_array_still_warns(capfd):
    @T.prim_func
    def main(Out: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "float32")
            with T.SimdVF(lanes=64):
                tmp = T.alloc_local((1,), "float32")
                for i in T.Parallel(64):
                    tmp[0] = tmp[0] + 1.0
                    b[i] = tmp[0]
            T.copy(b, Out)

    _lower(main)
    assert "`tmp` is read before anything writes it" in capfd.readouterr().err


def test_owner_survives_early_unroll():
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            for u in T.unroll(2, explicit=True):
                with T.SimdVF(lanes=64):
                    for i in T.Parallel(64):
                        tmp = T.alloc_local((1,), "float32")
                        tmp[0] = a[i] + T.Cast("float32", u)
                        b[i] = tmp[0]
            T.copy(b, B)

    stages, _ = lower_capture(main)
    slots = [a.buffer for a in nodes(stages["vectorize"], tvm.tirx.AllocBuffer) if "tl.vmi.alloc_kind" in a.annotations]
    assert len(slots) == 2
    assert not slots[0].data.same_as(slots[1].data)


@pytest.mark.parametrize("position", ["before", "inside", "between", "after", "read_only"])
def test_external_ordinary_array_is_read_only_throughout_vf(position):
    @T.prim_func
    def main(Out: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            b = T.alloc_shared((128,), "float32")
            tmp = T.alloc_local((1,), "float32")
            tmp[0] = 2.0
            with T.SimdVF(lanes=64):
                if position == "before":
                    tmp[0] = 7.0
                for i in T.Parallel(64):
                    if position == "inside":
                        tmp[0] = 7.0
                    b[i] = tmp[0]
                if position == "between":
                    tmp[0] = 7.0
                for i in T.Parallel(64):
                    b[i + 64] = tmp[0]
                if position == "after":
                    tmp[0] = 7.0
            T.copy(b, Out)

    if position == "read_only":
        _lower(main)
    else:
        _assert_verify_rejects(main, "external ordinary storage write")


@pytest.mark.parametrize("mode", ["read", "store", "alias", "copy", "fill"])
def test_captured_slot_in_scalar_vf(mode):
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), Out: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "int32")
            T.copy(A, b)
            tmp = T.alloc_local((1,), "int32")
            tmp[0] = 2
            with T.SimdVF(lanes=64):
                if mode == "store":
                    tmp[0] = 7
                elif mode == "alias":
                    view = T.view(tmp)
                    view[0] = 7
                elif mode == "copy":
                    T.copy(b[0:1], tmp)
                elif mode == "fill":
                    T.fill(tmp, 7)
                b[0] = tmp[0]
            T.copy(b, Out)

    if mode == "fill":
        # Direct T.fill is a UB-only tile operation even without T.Parallel.
        _assert_verify_rejects(main, "only UB")
    else:
        _lower(main)


def scalar_overwrite_kernel(dtype):
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), Out: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "int32")
            b = T.alloc_shared((128,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                slot = T.alloc_local((1,), dtype)
                slot[0] = T.Cast(dtype, 2)
                for i in T.Parallel(64):
                    b[i] = slot[0]
                for k in T.serial(a[0]):
                    if dtype == "int32":
                        slot[0] = k + 7
                    else:
                        slot[0] = 4.0
                for j in T.Parallel(64):
                    b[j + 64] = slot[0]
            T.copy(b, Out)

    return main


def test_dynamic_overwrite_checks_extent_once():
    stages, _ = lower_capture(scalar_overwrite_kernel("float32"))
    tx = tvm.tirx
    (vf,) = [block for block in nodes(stages["vectorize"], tx.SBlock) if block.name_hint == "SIMD_VF"]
    (branch,) = nodes(vf, tx.IfThenElse)
    (loop,) = nodes(branch, tx.For)
    assert isinstance(branch.condition, tx.GT) and int(branch.condition.b) == 0
    assert loop.extent.same_as(branch.condition.a)
    (bound,) = [b for b in nodes(vf, tx.Bind) if b.var.same_as(loop.extent)]
    assert isinstance(bound.value, tx.BufferLoad)
    assert len([load for load in nodes(vf, tx.BufferLoad) if load.buffer.same_as(bound.value.buffer)]) == 1


def slot_reference_kernel(mode):
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), Out: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "int32")
            T.copy(A, b)
            refs = []
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    tmp = T.alloc_local((1,), "int32")
                    tmp[0] = b[i]
                    refs.append(tmp)
                if mode == "direct":
                    for j in T.Parallel(64):
                        b[j] = tmp[0]
                elif mode == "same_vf":
                    for j in T.Parallel(64):
                        if refs[0][0] > 0:
                            b[j] = refs[0][0] + 2
                elif mode == "condition":
                    if refs[0][0] > 0:
                        for j in T.Parallel(64):
                            b[j] = refs[0][0]
                elif mode == "bound":
                    value = refs[0][0]
                    if value > 0:
                        for j in T.Parallel(64):
                            b[j] = value
            if mode == "other_vf":
                with T.SimdVF(lanes=64):
                    for k in T.Parallel(64):
                        b[k] = refs[0][0]
            T.copy(b, Out)

    return main


def test_slot_reference_scope():
    _lower(slot_reference_kernel("same_vf"))
    with pytest.raises(RuntimeError, match="outside its defining region"):
        slot_reference_kernel("direct")
    with pytest.raises(ValueError, match="outside its allocation scope"):
        _lower(slot_reference_kernel("other_vf"))


@pytest.mark.parametrize("mode", ["condition", "bound"])
def test_private_slot_cannot_guard_a_parallel(mode):
    _assert_verify_rejects(slot_reference_kernel(mode), "got MaskVL")


def test_external_default_var_is_initialized():
    @T.prim_func
    def main(Out: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "int32")
            x = T.alloc_var("int32")
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    b[i] = x
            T.copy(b, Out)

    source = _lower(main).kernel_source
    assert "x = pto.const(0, dtype=pto.si32)" in source


@pytest.mark.parametrize("case", ["bad_store", "dynamic_store", "dynamic_load", "bind", "init", "zero"])
def test_region_scalar_slot_checks(case):
    size = 2 if case in ("bind", "init") else 1

    @T.prim_func
    def main(Out: T.Tensor((64,), "float32"), flag: T.int32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "float32")
            if size == 2:
                # Initialize outside the VF so only the read can fail.
                tmp = T.alloc_local((2,), "float32")
                tmp[1] = 2.0
            with T.SimdVF(lanes=64):
                if size == 1:
                    tmp = T.alloc_local((1,), "float32")
                    tmp[0] = 2.0
                if case == "bad_store":
                    tmp[1] = 7.0
                elif case == "dynamic_store":
                    tmp[flag] = 7.0
                elif case == "zero":
                    tmp[flag - flag] = 7.0
                if case == "init":
                    x = T.alloc_var("float32", init=tmp[1])
                    for i in T.Parallel(64):
                        x = x + 1.0
                        b[i] = x
                else:
                    value = tmp[flag] if case == "dynamic_load" else tmp[size - 1]
                    for i in T.Parallel(64):
                        b[i] = value
            T.copy(b, Out)

    if case == "zero":
        _lower(main)
    else:
        reason = "requires shape" if size == 2 else "slot must be constant zero"
        _assert_verify_rejects(main, reason)


def float_initializer_kernel(case):
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), Out: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                if case == "array":
                    tmp = T.alloc_local((1,), "float32")
                    tmp[0] = a[0] + 1.0
                    for i in T.Parallel(64):
                        b[i] = tmp[0]
                else:
                    if case == "bind":
                        saved = a[0] + 1.0
                        x = T.alloc_var("float32", init=saved)
                    elif case == "direct":
                        x = T.alloc_var("float32", init=a[0] + 1.0)
                    elif case == "comparison":
                        x = T.alloc_var("float32", init=T.Select(a[0] > 0, a[0], 1.0))
                    elif case == "tanh":
                        x = T.alloc_var("float32", init=T.tanh(a[0]))
                    elif case == "int_select":
                        x = T.alloc_var("float32", init=T.Select(T.Cast("int32", a[0]) > 0, a[0], 1.0))
                    else:
                        x = T.alloc_var("float32", init=a[0])
                    for i in T.Parallel(36):
                        x = a[i]
                    for i in T.Parallel(64):
                        b[i] = x
            T.copy(b, Out)

    return main


def shared_initializer_kernel(guarded=False):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), Out: T.Tensor((256,), "float32"), count: T.int32):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            b = T.alloc_shared((256,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                seed = T.bind(a[0] + 1.0)
                x = T.alloc_var("float32")
                tmp = T.alloc_local((1,), "float32")
                if guarded:
                    if count > 0:
                        x = seed
                        tmp[0] = seed
                    else:
                        tmp[0] = seed
                        x = seed
                else:
                    x = seed
                    tmp[0] = seed
                for _ in T.serial(count):
                    for i in T.Parallel(67):
                        if a[i] > 0:
                            x = x + a[i]
                        else:
                            tmp[0] = tmp[0] - 1.0
                for j in T.Parallel(128):
                    b[j] = x
                    b[j + 128] = tmp[0]
            T.copy(b, Out)

    return main


@pytest.mark.parametrize("guarded", [False, True])
def test_shared_one_lane_initializer(guarded):
    stages, _ = lower_capture(shared_initializer_kernel(guarded))
    tx = tvm.tirx
    mod = stages["vectorize"]
    groups = [b for b in nodes(mod, tx.Bind) if "group" in getattr(b.value, "annotations", {})]
    assert len(groups) == (2 if guarded else 1)
    for broadcast in groups:
        assert broadcast.value.op.name == "tl.vmi.vbrc" and int(broadcast.value.annotations["group"]) == 1
        slots = [s.buffer.data for s in nodes(mod, tx.BufferStore) if s.value.same_as(broadcast.var)]
        assert len(slots) == 2 and not slots[0].same_as(slots[1])


def assert_point_initializer(kernel):
    # The private slot must receive the single valid element, repeated across
    # its full width. A scalar splat of a VMI register is invalid.
    stages, _ = lower_capture(kernel)
    mod = stages["vectorize"]
    tx = tvm.tirx
    defs = {b.var: b.value for b in nodes(mod, tx.Bind)}
    (broadcast,) = [
        defs[s.value]
        for s in nodes(mod, tx.BufferStore)
        if s.buffer.dtype.lanes == 64 and s.value in defs and "group" in getattr(defs[s.value], "annotations", {})
    ]
    assert broadcast.op.name == "tl.vmi.vbrc" and int(broadcast.annotations["group"]) == 1
    assert broadcast.args[0].dtype.lanes == 1


@pytest.mark.parametrize("case", ["direct", "bind", "array", "comparison", "tanh", "load", "int_select"])
def test_inter_unit_float_initializers(case):
    kernel = float_initializer_kernel(case)
    if case == "load":
        _lower(kernel)
    elif case == "array":
        assert "group=1" in _lower(kernel).kernel_source
    elif case == "tanh":
        _assert_verify_rejects(kernel, "unsupported Call `tirx.tanh`")
    else:
        assert_point_initializer(kernel)


def inter_unit_init_kernel(kind, src, dst):
    @T.prim_func
    def main(A: T.Tensor((64,), src), Out: T.Tensor((64,), dst)):
        with T.Kernel(1):
            a = T.alloc_shared((64,), src)
            b = T.alloc_shared((64,), dst)
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                if kind in ("array", "read_only"):
                    tmp = T.alloc_local((1,), dst)
                    tmp[0] = a[0] if src == dst else T.Cast(dst, a[0])
                    if kind == "array":
                        for i in T.Parallel(36):
                            tmp[0] = T.Cast(dst, a[i])
                    for i in T.Parallel(64):
                        b[i] = tmp[0]
                else:
                    if kind == "bind":
                        saved = T.Cast(dst, a[0])
                        x = T.alloc_var(dst, init=saved)
                    else:
                        x = T.alloc_var(dst, init=a[0] if src == dst else T.Cast(dst, a[0]))
                    for i in T.Parallel(36):
                        x = T.Cast(dst, a[i])
                    for i in T.Parallel(64):
                        b[i] = x
            T.copy(b, Out)

    return main


@pytest.mark.parametrize("kind", ["var", "array", "bind", "read_only"])
@pytest.mark.parametrize("other", ["float16", "bfloat16", "int32"])
@pytest.mark.parametrize("from_fp32", [False, True])
def test_inter_unit_cast(kind, other, from_fp32):
    src, dst = ("float32", other) if from_fp32 else (other, "float32")
    kernel = inter_unit_init_kernel(kind, src, dst)
    if kind == "read_only":
        assert "group=1" in _lower(kernel).kernel_source
    else:
        assert_point_initializer(kernel)


def inter_unit_select_kernel(lazy):
    select = T.if_then_else if lazy else T.Select

    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), Flag: T.Tensor((64,), "int32"), Out: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            flag = T.alloc_shared((64,), "int32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            T.copy(Flag, flag)
            with T.SimdVF(lanes=64):
                x = T.alloc_var("float32", init=select(flag[0] > 0, a[0], 1.0))
                for i in T.Parallel(36):
                    x = a[i]
                for i in T.Parallel(64):
                    b[i] = x
            T.copy(b, Out)

    return main


def test_inter_unit_float_select():
    assert_point_initializer(inter_unit_select_kernel(lazy=False))


def private_lazy_init_kernel(kind, dtype, case):
    @T.prim_func
    def main(A: T.Tensor((64,), dtype), Flag: T.Tensor((64,), "int32"), Out: T.Tensor((64,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((64,), dtype)
            flag = T.alloc_shared((64,), "int32")
            b = T.alloc_shared((64,), dtype)
            T.copy(A, a)
            T.copy(Flag, flag)
            with T.SimdVF(lanes=64):
                if kind == "var":
                    if case == "constants":
                        x = T.alloc_var(dtype, init=T.if_then_else(flag[0] > 0, T.Cast(dtype, 2.0), T.Cast(dtype, 3.0)))
                    elif case == "saved":
                        saved = a[0]
                        x = T.alloc_var(dtype, init=T.if_then_else(flag[0] > 0, saved, T.Cast(dtype, 1.0)))
                    else:
                        x = T.alloc_var(dtype, init=T.if_then_else(flag[0] > 0, a[1], T.if_then_else(flag[0] < 0, a[2], a[3])))
                    for i in T.Parallel(36):
                        x = a[i]
                    for j in T.Parallel(64):
                        b[j] = x
                else:
                    tmp = T.alloc_local((1,), dtype)
                    if case == "constants":
                        tmp[0] = T.if_then_else(flag[0] > 0, T.Cast(dtype, 2.0), T.Cast(dtype, 3.0))
                    elif case == "saved":
                        saved = a[0]
                        tmp[0] = T.if_then_else(flag[0] > 0, saved, T.Cast(dtype, 1.0))
                    else:
                        tmp[0] = T.if_then_else(flag[0] > 0, a[1], T.if_then_else(flag[0] < 0, a[2], a[3]))
                    for i in T.Parallel(36):
                        tmp[0] = a[i]
                    for j in T.Parallel(64):
                        b[j] = tmp[0]
            T.copy(b, Out)

    return main


@pytest.mark.parametrize("kind", ["var", "array"])
@pytest.mark.parametrize("case", ["constants", "saved", "nested"])
def test_private_lazy_init_broadcasts_inside_branches(kind, case):
    tx = tvm.tirx
    stages, _ = lower_capture(private_lazy_init_kernel(kind, "float32", case))
    mod = stages["vectorize"]
    assert not any(c.op.name == "tirx.if_then_else" for c in nodes(mod, tx.Call))
    branches = nodes(mod, tx.IfThenElse)
    assert len(branches) == (2 if case == "nested" else 1)
    if case == "nested":
        inner, outer = branches
        # Each UB load stays in the arm that guards it.
        for index, arm in enumerate((outer.then_case, inner.then_case, inner.else_case), start=1):
            (load,) = nodes(arm, tx.BufferLoad)
            assert int(load.indices[0]) == index
    writes = []
    for arm in (branches[-1].then_case, branches[-1].else_case):
        for store in nodes(arm, tx.BufferStore):
            value = next(b.value for b in nodes(arm, tx.Bind) if b.var.same_as(store.value))
            assert value.op.name == "tl.vmi.vbrc"
            writes.append(store.buffer)
    assert len(writes) == len(branches) + 1
    assert all(slot.same_as(writes[0]) for slot in writes)


def private_bits_kernel(kind, dtype, case):
    bits = "int32" if dtype == "float32" else "int16"
    other = "float16" if dtype == "bfloat16" else "bfloat16"

    def initial(a):
        if case == "chain":
            return T.if_then_else(a[0] > 0, T.reinterpret(dtype, T.reinterpret(other, a[1] + a[2])), T.Cast(dtype, 1.0))
        if case == "zero":
            return T.if_then_else(a[0] > 0, T.Cast(dtype, -0.0), T.Cast(dtype, 0.0))
        return T.if_then_else(a[0] > 0, T.reinterpret(dtype, a[1] + a[2]), T.Cast(dtype, 1.0))

    @T.prim_func
    def main(A: T.Tensor((64,), bits), Out: T.Tensor((64,), bits)):
        with T.Kernel(1):
            a = T.alloc_shared((64,), bits)
            b = T.alloc_shared((64,), bits)
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                if kind == "var":
                    if case == "chain_bind":
                        v = T.reinterpret(other, a[1] + a[2])
                        x = T.alloc_var(dtype, init=T.if_then_else(a[0] > 0, T.reinterpret(dtype, v), T.Cast(dtype, 1.0)))
                    elif case == "default":
                        x = T.alloc_var(dtype)
                        if a[0] > 0:
                            x = T.Cast(dtype, -0.0)
                    elif case == "slots":
                        neg = T.alloc_local((1,), dtype)
                        pos = T.alloc_local((1,), dtype)
                        neg[0] = T.Cast(dtype, -0.0)
                        pos[0] = T.Cast(dtype, 0.0)
                        x = T.alloc_var(dtype, init=T.if_then_else(a[0] > 0, neg[0], pos[0]))
                    else:
                        x = T.alloc_var(dtype, init=initial(a))
                    for i in T.Parallel(36):
                        x = T.reinterpret(dtype, a[i])
                    for j in T.Parallel(64):
                        b[j] = T.reinterpret(bits, x)
                else:
                    tmp = T.alloc_local((1,), dtype)
                    if case == "saved":
                        saved = T.reinterpret(dtype, a[1] + a[2])
                        for k in T.Parallel(64):
                            a[k] = a[k] + T.Cast(bits, 1)
                        tmp[0] = T.if_then_else(a[0] > 0, saved, T.reinterpret(dtype, a[1] + a[2]))
                    else:
                        tmp[0] = initial(a)
                    for i in T.Parallel(36):
                        tmp[0] = T.reinterpret(dtype, a[i])
                    for j in T.Parallel(64):
                        b[j] = T.reinterpret(bits, tmp[0])
            T.copy(b, Out)

    return main


@pytest.mark.parametrize("kind", ["var", "array"])
@pytest.mark.parametrize("dtype,case", [("bfloat16", "zero"), ("bfloat16", "sum"), ("float16", "sum"), ("float32", "sum")])
def test_private_float_initialization_broadcasts_bits(kind, dtype, case):
    tx = tvm.tirx
    stages, _ = lower_capture(private_bits_kernel(kind, dtype, case))
    (branch,) = nodes(stages["vectorize"], tx.IfThenElse)

    def broadcast_input(arm):
        (store,) = nodes(arm, tx.BufferStore)
        defs = {b.var: b.value for b in nodes(arm, tx.Bind)}
        cast = defs[store.value]
        assert cast.op.name == "tl.vmi.vinterpret_cast" and cast.dtype == dtype + "x64"
        broadcast = defs[cast.args[0]]
        assert broadcast.op.name == "tl.vmi.vbrc"
        assert broadcast.dtype == ("int32x64" if dtype == "float32" else "int16x64")
        return broadcast.args[0]

    value = broadcast_input(branch.then_case)
    if case == "zero":
        assert int(value) == -32768
        assert int(broadcast_input(branch.else_case)) == 0
    else:
        assert isinstance(value, tx.Add)
        assert [int(load.indices[0]) for load in nodes(value, tx.BufferLoad)] == [1, 2]
        assert not nodes(branch.else_case, tx.BufferLoad)


def test_scalar_float_branch_local_use_and_reset():
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), Out: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "int32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                s = T.alloc_var("float32", init=2.0)
                x = T.alloc_var("float32", init=1.0)
                if a[0] > 0:
                    s = 3.0
                    x = s
                s = 4.0
                for _i in T.Parallel(36):
                    x = s
                for j in T.Parallel(64):
                    b[j] = x
            T.copy(b, Out)

    lower_capture(main)


def float_join_kernel(case):
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), Out: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "int32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                if case == "bind":
                    saved = T.if_then_else(a[0] > 0, 2.0, 3.0)
                    x = T.alloc_var("float32", init=saved)
                    for _i in T.Parallel(36):
                        x = 7.0
                elif case == "statement":
                    x = T.alloc_var("float32", init=2.0)
                    if a[0] > 0:
                        x = 3.0
                else:
                    x = T.alloc_var("float32", init=T.if_then_else(a[0] > 0, 2.0, 3.0))
                for j in T.Parallel(64):
                    b[j] = x
            T.copy(b, Out)

    return main


@pytest.mark.parametrize("case", ["bind", "uniform", "statement"])
def test_scalar_float_join(case):
    kernel = float_join_kernel(case)
    if case == "bind":
        assert_point_initializer(kernel)
    elif case == "statement":
        source = _lower(kernel).kernel_source
        assert source.count("pto.vmi.vbrc(") == 1
        branch = source.index("if tl.as_logical_bool(")
        update = source.index("x = pto.const(", branch)
        assert update < source.index("pto.vmi.vbrc(x, size=64)")
        assert "pto.vmi.vsel" not in source
    else:
        assert "group=1" in _lower(kernel).kernel_source


@pytest.mark.parametrize("predicate", ["isnan", "isfinite"])
@pytest.mark.parametrize("position", ["direct", "bind", "nested"])
@pytest.mark.parametrize("force_inline", [False, True])
def test_inter_unit_float_predicate_rejected(predicate, position, force_inline):
    check = getattr(T, predicate)

    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), Out: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                x = T.alloc_var("float32", init=2.0)
                for i in T.Parallel(36):
                    x = a[i]
                if position == "direct":
                    if check(a[63]):
                        x = 7.0
                elif position == "bind":
                    bad = check(a[63])
                    if bad:
                        x = 7.0
                else:
                    x = T.if_then_else(check(a[63]), a[1], a[2])
                for j in T.Parallel(64):
                    b[j] = x
            T.copy(b, Out)

    _assert_verify_rejects(main, f"unsupported Call `tirx.{predicate}`", pass_configs={"tl.force_let_inline": force_inline})


def scalar_control_kernel(case):
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), Out: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            b = T.alloc_shared((64,), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                x = T.alloc_var("int32", init=2)
                for i in T.Parallel(36):
                    x = T.Cast("int32", a[i])
                if case == "reassign":
                    x = T.cast(a[0], "int32", round="rn")
                elif case == "bound":
                    for k in T.serial(T.Cast("int32", a[0])):
                        x = k
                elif case == "predicate":
                    if a[0] + a[1] > a[2]:
                        x = 7
                else:
                    positive = a[0] > 0
                    if positive:
                        x = 7
                for i in T.Parallel(64):
                    b[i] = x
            T.copy(b, Out)

    return main


@pytest.mark.parametrize("case", ["reassign", "bound", "predicate", "bind_predicate"])
def test_inter_unit_scalar_control(case):
    kernel = scalar_control_kernel(case)
    if case == "bound":
        _assert_verify_rejects(kernel, "serial loop extent requires a scalar")
    else:
        _lower(kernel)


def inter_unit_condition_kernel(kind, dtype):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), Out: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((128,), dtype)
            b = T.alloc_shared((128,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                if kind == "var":
                    x = T.alloc_var(dtype, init=2)
                    for i in T.Parallel(36):
                        x = a[i]
                    if a[0] > 0:
                        x = 7
                    for j in T.Parallel(128):
                        b[j] = x
                else:
                    tmp = T.alloc_local((1,), dtype)
                    tmp[0] = 2
                    for i in T.Parallel(36):
                        tmp[0] = a[i]
                    if a[0] > 0:
                        tmp[0] = 7
                    for j in T.Parallel(128):
                        b[j] = tmp[0]
            T.copy(b, Out)

    return main


@pytest.mark.parametrize("kind", ["var", "array"])
def test_direct_inter_unit_float_condition(kind):
    stages, _ = lower_capture(inter_unit_condition_kernel(kind, "float32"))
    calls = nodes(stages["vectorize"], tvm.tirx.Call)
    assert any(c.op.name == "tl.vmi.vcmps" and c.dtype.lanes == 1 for c in calls)
    assert any(c.op.name == "tl.vmi.vcmps" and c.dtype.lanes == 64 for c in calls)


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("consumer", ["store", "bind", "select"])
def test_fp8_scalar_broadcast_at_consumer(dtype, consumer):
    @T.prim_func
    def main(A: T.Tensor((64,), dtype), Out: T.Tensor((64,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((64,), dtype)
            b = T.alloc_shared((64,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                x = T.alloc_var(dtype)
                for i in T.Parallel(64):
                    if consumer == "store":
                        b[i] = x
                    elif consumer == "bind":
                        saved = x
                        b[i] = saved
                    else:
                        b[i] = T.Select(i < 32, a[i], x)
            T.copy(b, Out)

    assert "pto.vmi.vbrc" in _lower(main).kernel_source


@pytest.mark.parametrize(
    "case,diagnostic",
    [
        ("other_vf", "outside its SIMD_VF"),
        ("condition", "got MaskVL"),
        ("pointer", "private address escape"),
        ("view", "incompatible ordinary access view"),
    ],
)
def test_private_use_boundaries(case, diagnostic):
    # Insert uses at the Verify boundary so frontend simplification cannot
    # remove an illegal load, dead Bind or escaping pointer.
    tx = tvm.tirx
    stages, _ = lower_capture(cross_kernel("array", 100))
    func = stages["verify_input"]["main"]

    def post(vf):
        if vf.name_hint != "SIMD_VF":
            return None
        slot = next(b for b in vf.alloc_buffers if b.scope() == "local")
        read = tx.BufferLoad(slot, [0])
        if case == "other_vf":
            return tx.SeqStmt([vf, tx.SBlock([], [], [], "SIMD_VF", tx.Evaluate(read))])
        if case == "condition":
            use = tx.IfThenElse(read > 0, tx.Evaluate(1), None)
        elif case == "pointer":
            use = tx.Evaluate(tx.address_of(read))
        else:
            view = tx.decl_buffer((1,), "float32", scope="local", data=slot.data, elem_offset=1)
            use = tx.BufferStore(view, tx.const(1.0, "float32"), [0])
        return tx.SBlock([], [], [], "SIMD_VF", tx.SeqStmt([vf.body, use]), alloc_buffers=vf.alloc_buffers, annotations=vf.annotations)

    body = tx.stmt_functor.ir_transform(func.body, None, post, ["tirx.SBlock"])
    with pytest.raises(Exception, match=diagnostic):
        ascend.VerifyParallelToPTO()(tvm.IRModule({"main": func.with_body(body)}))


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_loop_carried_scalar_float_join(reset, dynamic):
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), Out: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "int32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                s = T.alloc_var("float32", init=2.0)
                x = T.alloc_var("float32", init=1.0)
                for t in T.serial(a[63] if dynamic else 2):
                    if reset:
                        s = 4.0
                    for _i in T.Parallel(36):
                        x = s
                    if a[t] > 0:
                        s = 3.0
                for j in T.Parallel(64):
                    b[j] = x
            T.copy(b, Out)

    source = _lower(main).kernel_source
    loop = source.index(" in range(")
    read = source.index("pto.vmi.vbrc(s, size=64)", loop)
    branch = source.index("if tl.as_logical_bool(", read)
    update = source.index("s = pto.const(", branch)
    assert update < source.index("pto.vmi.vstore(")
    assert ("s = pto.const(" in source[loop:read]) == reset
    assert "s = pto.const(float.fromhex('0x1p+1')" in source[:loop]


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_bound_register_initializes_one_lane_slot(dtype):
    @T.prim_func
    def main(A: T.Tensor((64,), dtype), Out: T.Tensor((64,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((64,), dtype)
            b = T.alloc_shared((64,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                ext = T.alloc_local((1,), dtype)
                saved = T.bind(a[0])
                ext[0] = saved
                for i in T.Parallel(64):
                    b[i] = a[i]
            T.copy(b, Out)

    assert "pto.vmi.vreg(1," in _lower(main).kernel_source


@pytest.mark.parametrize("case", ["var", "array", "saved_bits", "serial", "reset", "first_write"])
def test_force_inline_rejects_mutable_vf_locals(case):
    # LetInline precedes the PTO passes and can erase a saved read. Guard
    # against silently using a later write for both local and UB snapshots.
    if case == "array":
        kernel = private_kernel(n=64)
    elif case == "saved_bits":
        kernel = private_bits_kernel("array", "float32", "saved")
    else:
        kernel = lifecycle_kernel("snapshot" if case == "var" else case)
    _assert_verify_rejects(kernel, "tl.force_let_inline cannot preserve saved reads", pass_configs={"tl.force_let_inline": True})


def test_force_inline_allows_read_only_capture():
    @T.prim_func
    def main(B: T.Tensor((64,), "int32"), n: T.int32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "int32")
            x = T.alloc_var("int32", init=n)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    b[i] = x + i
            T.copy(b, B)

    stages, _ = lower_capture(main, pass_configs={"tl.force_let_inline": True})
    assert "vectorize" in stages
