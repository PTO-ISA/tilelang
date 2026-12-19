"""Consumers of scalar and one-lane values across Parallel units."""

import shutil
import subprocess

import pytest
import tilelang
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names, resolve_pto_options, run_ptoas

from testing.ascend.language.pto.test_pto_parallel_vectorize_structure import _collect, _lower_capture, _verify_boundary_capture, _vmi_calls

pytestmark = pytest.mark.pto


def integer_row_kernel():
    @T.prim_func
    def main(X: T.Tensor((4, 128), "int32"), Y: T.Tensor((4, 128), "int32"), step: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((4, 128), T.int32)
            y = T.alloc_shared((4, 128), T.int32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                row = T.alloc_var(T.int32, init=0)
                boundary = T.alloc_var(T.int32, init=step)
                for r in T.serial(4):
                    if r >= boundary:
                        row += 1
                        boundary += step
                    for i in T.Parallel(128):
                        y[r, i] = x[row, i]
            T.copy(y, Y)

    return main


def test_integer_row_uses_contiguous_load():
    mod, _ = _lower_capture(integer_row_kernel())
    ops = _vmi_calls(mod)
    assert len(ops["tl.vmi.vload"]) == 1 and "tl.vmi.vgather" not in ops
    assert "tl.vmi.vadd" not in ops


@pytest.mark.parametrize("use", ["direct", "bound", "inline", "scalar"])
def test_region_load_address(use):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32"), alpha: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.float32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                if use == "inline":
                    y[0] = x[T.cast(x[1] * alpha, T.int32)]
                elif use == "scalar":
                    y[0] = x[k] + 1.0
                else:
                    idx = T.bind(T.cast(x[1] * alpha, T.int32))
                    if use == "direct":
                        y[0] = x[idx]
                    else:
                        value = T.bind(x[idx])
                        for i in T.Parallel(128):
                            y[i] = x[i] + value
            T.copy(y, Y)

    if use == "scalar":
        _lower_capture(main)
    else:
        with pytest.raises(Exception, match="VerifyParallelToPTO.*region-level buffer address.*reload it as a scalar of the same type"):
            _lower_capture(main)


@pytest.mark.parametrize(
    "use,diagnostic",
    [
        ("store", "region-level buffer address"),
        ("store_mod", "region-level buffer address"),
        ("min", "serial loop min"),
        ("extent", "serial loop extent"),
        ("inner_min", "T.serial shell lower bound"),
        ("inner_extent", "T.serial shell extent"),
        ("inner_mod", "T.serial shell extent"),
        ("if", None),
        ("while", "region-level While condition"),
        ("integer_if", None),
        ("integer_while", None),
        ("integer", None),
        ("nested_integer", None),
    ],
)
def test_inline_scalar_consumers(use, diagnostic):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), alpha: T.float32, n: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                # Keep the cast inline and the rest of the VF free of float math.
                if use == "store":
                    y[T.cast(x[1] * alpha, T.int32, round="rp")] = x[0]
                if use == "store_mod":
                    y[T.cast(x[1] * alpha, T.int32, round="rm") % 4] = x[0]
                if use == "min":
                    for j in T.serial(T.cast(alpha, T.int32, round="rp"), 128):
                        y[j] = x[j]
                if use == "extent":
                    for j in T.serial(T.cast(x[1] * alpha, T.int32, round="rp")):
                        y[j] = x[j]
                if use == "inner_min":
                    for i in T.Parallel(128):
                        for j in T.serial(T.cast(alpha, T.int32, round="rp"), 2):
                            y[i] = x[128 * j + i]
                if use == "inner_extent":
                    for i in T.Parallel(128):
                        for j in T.serial(T.cast(alpha, T.int32, round="rp")):
                            y[i] = x[128 * j + i]
                if use == "inner_mod":
                    for i in T.Parallel(128):
                        for j in T.serial((T.cast(alpha, T.int32, round="rp") % 2) + 1):
                            y[i] = x[128 * j + i]
                if use == "if":
                    if T.cast(alpha, T.int32, round="rp") > 1:
                        y[0] = x[0]
                elif use == "while":
                    count = T.alloc_var(T.int32, init=0)
                    while count < T.cast(alpha, T.int32, round="rp") % 2 + 1:
                        y[count] = x[count]
                        count += 1
                elif use == "integer_if":
                    if n > 1:
                        y[0] = x[0]
                elif use == "integer_while":
                    count = T.alloc_var(T.int32, init=0)
                    while count < n % 2 + 1:
                        y[count] = x[count]
                        count += 1
                if use == "integer":
                    for j in T.serial(n):
                        y[j % 4] = x[j]
                if use == "nested_integer":
                    for i in T.Parallel(128):
                        for k in T.serial(n):
                            for j in T.serial(k + 1):
                                y[i] = x[128 * j + i]
            T.copy(y, Y)

    if diagnostic is None:
        _lower_capture(main)
    else:
        with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*{diagnostic}.*reload it as a scalar of the same type"):
            _lower_capture(main)


@pytest.mark.parametrize(
    "use",
    ["store", "load", "offset", "shape", "index", "stride", "if", "while", "serial", "integer", "unused"],
)
def test_region_view_address(use):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), alpha: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            idx = T.alloc_shared((256,), T.int32)
            T.copy(X, x)
            T.copy(Y, y)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                if use == "store":
                    dst = T.view(y, shape=(2, 128), strides=(T.cast(alpha, T.int32, round="rp"), 1))
                    dst[1, 0] = x[0]
                if use == "load":
                    src = T.view(x, shape=(2, 128), strides=(T.cast(alpha, T.int32, round="rp"), 1))
                    y[0] = src[1, 0]
                if use == "offset":
                    src = tvm.tirx.decl_buffer((128,), "float32", data=x.data, elem_offset=T.cast(alpha, T.int32, round="rp"))
                    y[0] = src[0]
                if use == "shape":
                    src = tvm.tirx.decl_buffer((2, T.cast(alpha, T.int32, round="rp")), "float32", data=x.data)
                    y[0] = src[1, 0]
                if use == "integer":
                    dst = T.view(y, shape=(2, 128), strides=(k, 1))
                    dst[1, 0] = x[0]
                if use in ("index", "stride", "if", "while", "serial", "unused"):
                    v = T.view(idx, shape=(2, 128), strides=(T.cast(alpha, T.int32, round="rp"), 1))
                    if use == "index":
                        y[v[1, 0] % 4] = x[0]
                        y[255] = x[255] + 1.0  # Force Verify even without the address scan.
                    if use == "stride":
                        dst = T.view(y, shape=(2, 128), strides=(v[1, 0], 1))
                        dst[1, 0] = x[0]
                    if use == "if":
                        if v[1, 0] > 0:
                            y[0] = x[0]
                    elif use == "while":
                        n = T.alloc_var(T.int32, init=0)
                        while n < v[1, 0]:
                            y[n] = x[n]
                            n += 1
                    if use == "serial":
                        for j in T.serial(v[1, 0]):
                            y[j] = x[j]
                    if use == "unused":
                        y[v[0, 1] % 4] = x[0] + 1.0
            T.copy(y, Y)

    if use in ("integer", "unused"):
        _lower_capture(main)
    else:
        with pytest.raises(
            tvm.error.InternalError, match="VerifyParallelToPTO.*region-level buffer address.*reload it as a scalar of the same type"
        ):
            _lower_capture(main)


@pytest.mark.parametrize("use", ["load", "store", "bind", "mod", "lane", "integer"])
def test_parallel_view_stride(use):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), alpha: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if use == "integer":
                        dst = T.view(y, shape=(2, 128), strides=(k * 8, 1))
                        dst[1, i] = x[i]
                    elif use == "load":
                        src = T.view(x, shape=(2, 128), strides=(T.cast(alpha, T.int32, round="rp"), 1))
                        y[i] = src[1, i]
                    else:
                        if use == "bind":
                            stride = T.bind(T.cast(x[0] * alpha, T.int32, round="rp"))
                        elif use == "mod":
                            stride = T.bind(T.cast(x[0] * alpha, T.int32, round="rp") % 2)
                        elif use == "lane":
                            stride = i
                        else:
                            stride = T.cast(alpha, T.int32, round="rp")
                        dst = T.view(y, shape=(2, 128), strides=(stride, 1))
                        dst[1, i] = x[i]
            T.copy(y, Y)

    if use == "integer":
        _lower_capture(main)
    else:
        message = "Parallel-local value" if use == "lane" else "reload it as a scalar of the same type"
        with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*address.*{message}"):
            _lower_capture(main)


def point_view_store(payload, index_dtype, as_unsigned, origin):
    @T.prim_func
    def main(X: T.Tensor((512,), payload), I: T.Tensor((256,), index_dtype), Y: T.Tensor((512,), payload)):
        with T.Kernel(1):
            x = T.alloc_shared((512,), payload)
            idx = T.alloc_shared((256,), index_dtype)
            y = T.alloc_shared((512,), payload)
            dst = tvm.tirx.decl_buffer((256,), payload, data=y.data, strides=(1,), elem_offset=origin, scope="shared.dyn")
            T.copy(X, x)
            T.copy(I, idx)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(1):
                    offset = T.bind(idx[0])
                    if as_unsigned:
                        offset = T.cast(offset, T.uint8)
                    dst[offset] = x[i]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("index_dtype", ["uint8", "int8"])
def test_point_store_uses_saved_byte_index(index_dtype):
    mod, _ = _lower_capture(point_view_store("float16", index_dtype, index_dtype == "int8", 32))
    ops = _vmi_calls(mod)
    (store,) = ops["tl.vmi.vstore"]
    value, ptr, offset = store.args
    start, extent, _ = ptr.args
    assert str(value.dtype) == "float16" and int(extent) == 1
    assert int(start.buffer.elem_offset) == 32 and int(offset) == 0
    assert isinstance(start.indices[0], tvm.tirx.Var) and str(start.indices[0].dtype) == "uint8"
    assert "tl.vmi.vscatter" not in ops


def scalar_readback_kernel(consumer):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            saved = T.alloc_shared((1,), T.int32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                saved[0] = T.cast(alpha, T.int32, round="rp")
            with T.SimdVF(lanes=128):
                if consumer == "stride":
                    stride = T.bind(saved[0])
                    dst = T.view(y, shape=(2, 128), strides=(stride, 1))
                    dst[1, 0] = x[0]
                else:
                    if saved[0] > 1:
                        y[0] = x[0]
                    n = T.alloc_var(T.int32, init=0)
                    while n < saved[0] % 2 + 1:
                        y[n + 1] = x[n + 1]
                        n += 1
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("consumer", ["stride", "conditions"])
def test_explicit_readback_for_scalar_use(consumer):
    mod, _ = _lower_capture(scalar_readback_kernel(consumer))
    ops = _vmi_calls(mod)
    (cast,) = ops["tl.vmi.vcvt"]
    assert str(cast.dtype) == "int32" and cast.annotations["rounding"].value == "C"
    (store,) = ops["tl.vmi.vstore"]
    assert len(store.args) == 3 and int(store.args[1].args[1]) == 1


def bound_cast_kernel(rounding):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "int32"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.int32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    idx = T.bind(T.cast(x[0] * alpha, T.int32, round=rounding))
                    y[i] = i + idx
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("rounding,mode", [("rp", "C"), ("", "Z"), ("rm", "F")])
def test_point_cast_bound_inside_parallel(rounding, mode):
    tir = tvm.tirx
    with _verify_boundary_capture() as before:
        mod, _ = _lower_capture(bound_cast_kernel(rounding))
    (loop,) = _collect(before["module"], lambda n: isinstance(n, tir.For) and n.kind == tir.ForKind.PARALLEL)
    binds = []
    tir.stmt_functor.post_order_visit(loop.body, lambda n: binds.append(n) if isinstance(n, tir.Bind) else None)
    assert any(isinstance(b.value, tir.Cast) and str(b.value.dtype) == "int32" for b in binds)

    defs = {b.var: b.value for b in _collect(mod, lambda n: isinstance(n, tir.Bind))}
    (add,) = _vmi_calls(mod)["tl.vmi.vadd"]
    broadcast = defs[add.args[1]]
    assert broadcast.op.name == "tl.vmi.vbrc" and str(broadcast.dtype) == "int32x128"
    assert int(broadcast.annotations["group"]) == 1
    cast = defs[defs[broadcast.args[0]]]
    assert cast.op.name == "tl.vmi.vcvt" and str(cast.dtype) == "int32"
    assert cast.annotations["rounding"].value == mode
    assert defs[cast.args[0]].op.name == "tl.vmi.vmul"


def _opaque_index(k):
    return tvm.tirx.call_extern("int32", "opaque_test", k)


@pytest.mark.parametrize("site", ["load", "store", "extent", "bind", "lazy"])
@pytest.mark.parametrize("nested", [False, True])
def test_mask_cannot_guard_scalar_effects(site, nested):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32"), a: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.float32)
            T.copy(X, x)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    y[i] = x[i]
                if a > 0.0:  # noqa: SIM102 - test scalar control inside a mask
                    if (k > 0) if nested else True:
                        if site == "load":
                            y[0] = x[_opaque_index(k)]
                        elif site == "store":
                            y[_opaque_index(k)] = a
                        elif site == "extent":
                            for j in T.serial(_opaque_index(k)):
                                y[j] = a
                        elif site == "bind":
                            idx = T.bind(_opaque_index(k))
                            y[idx] = a
                        else:
                            y[T.if_then_else(k > 0, _opaque_index(k), 0)] = a
            T.copy(y, Y)

    position = {"extent": "serial loop extent", "bind": "region expression"}.get(site, "buffer address")
    with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*{position}.*call_extern"):
        _lower_capture(main)


def _annotated_integer(kind, k):
    if kind == "bool":
        return T.cast(k > 0, T.int32, round="rp")
    if kind == "identity":
        return T.cast(k, T.int32, round="rp")
    if kind == "sat":
        return T.Cast("uint8", k, annotations={"sat": True})
    return T.cast(k, T.uint8, round="rp")


@pytest.mark.parametrize("site", ["value", "offset", "point", "extent", "inner_extent"])
@pytest.mark.parametrize(
    "kind,reason",
    [
        ("integer", "integer conversions do not accept a rounding mode"),
        ("identity", "identity cast does not accept a rounding mode"),
        ("bool", "bool-to-numeric Cast.*does not accept conversion options"),
        ("sat", "integer narrowing accepts only sat=False"),
    ],
)
def test_scalar_cast_options_are_checked_at_every_use(site, kind, reason):
    @T.prim_func
    def main(X: T.Tensor((256,), "int32"), Y: T.Tensor((256,), "int32"), k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.int32)
            y = T.alloc_shared((256,), T.int32)
            T.copy(X, x)
            with T.SimdVF(lanes=64):
                if site == "extent":
                    for _r in T.serial(T.cast(_annotated_integer(kind, k), T.int32)):
                        for i in T.Parallel(64):
                            y[i] = x[i]
                else:
                    for i in T.Parallel(64):
                        if site == "offset":
                            y[i] = x[i + T.cast(_annotated_integer(kind, k), T.int32)]
                        elif site == "value":
                            y[i] = T.cast(_annotated_integer(kind, k), T.int32)
                        elif site == "inner_extent":
                            for _j in T.serial(T.cast(_annotated_integer(kind, k), T.int32)):
                                y[i] = x[i]
                        else:
                            y[i] = x[i]
                    if site == "point":
                        y[_annotated_integer(kind, k)] = k
            T.copy(y, Y)

    with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*{reason}"):
        _lower_capture(main)


def lazy_offset_kernel(mode):
    threshold = int(mode == "gt1")
    write = mode in ("write", "guarded_write", "bad_write")
    read = mode in ("inline", "div", "nested", "varying", "load")

    @T.prim_func
    def main(X: T.Tensor((256,), "int32"), Y: T.Tensor((256,), "int32"), k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.int32)
            y = T.alloc_shared((256,), T.int32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=64):
                if mode == "gt0" or mode == "gt1":
                    n = T.bind(T.if_then_else(k > threshold, 3 // k, 0))
                    for j in T.serial(n):
                        for i in T.Parallel(64):
                            y[i + j * 64] = x[i]
                if mode == "stmt":  # noqa: SIM102 - keep the runtime branch separate from the test parameter
                    if k > 0:
                        for i in T.Parallel(64):
                            y[i] = x[i + 64 // k]
                if mode == "bind":
                    offset = T.bind(T.if_then_else(k > 0, 1, 0))
                    for i in T.Parallel(64):
                        y[i] = x[i + offset]
                if write:
                    for i in T.Parallel(64):
                        if mode == "write":
                            y[i + T.if_then_else(k > 0, 64, 0)] = x[i]
                        elif mode == "guarded_write":
                            y[i + T.if_then_else(k > 0, (8 // k) * 8, 0)] = x[i]
                        else:
                            y[i + T.if_then_else(k > 0, 8, 1)] = x[i]
                if read:
                    for i in T.Parallel(64):
                        if mode == "div":
                            y[i] = x[i + T.if_then_else(k > 0, 64 // k, 0)]
                        elif mode == "nested":
                            y[i] = x[i + T.if_then_else(k > 0, T.if_then_else(k > 1, 64 // (k - 1), 1), 0)]
                        elif mode == "varying":
                            y[i] = x[i + T.if_then_else(i > k, 1, 0)]
                        elif mode == "load":
                            y[i] = x[i + T.if_then_else(k > 0, x[k - 1], 0)]
                        else:
                            y[i] = x[i + T.if_then_else(k > 0, 1, 0)]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("mode", ["inline", "bind", "div"])
def test_lazy_scalar_offset_preserves_guard(mode):
    mod, _ = _lower_capture(lazy_offset_kernel(mode))
    (load,) = _vmi_calls(mod)["tl.vmi.vload"]
    index = load.args[0].args[0].indices[0]
    choice = index.value if isinstance(index, tvm.tirx.Cast) else index
    assert isinstance(choice, tvm.tirx.Call) and choice.op.name == "tirx.if_then_else"
    assert choice.args[0].dtype == "bool" and int(choice.args[2]) == 0
    if mode == "div":
        division = choice.args[1]
        assert isinstance(division, tvm.tirx.FloorDiv) and division.dtype == "int32"
    else:
        assert int(choice.args[1]) == 1


@pytest.mark.parametrize("mode,reason", [("varying", "lane-uniform scalar"), ("load", "loaded value")])
def test_lazy_offset_keeps_address_restrictions(mode, reason):
    with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*{reason}"):
        _lower_capture(lazy_offset_kernel(mode))


def test_lazy_store_requires_both_arms_aligned():
    with pytest.raises(tvm.error.InternalError, match="VerifyPTOCodegenLegality.*alignment"):
        _lower_capture(lazy_offset_kernel("bad_write"))


def test_vf_division_width_is_local_to_pto_indices():
    @T.prim_func
    def main(A: T.Tensor((1,), "int32"), n: T.int32, k: T.int32, m: T.int64):
        with T.attr("simdvf", "tl.simdvf_scope", 1):
            T.evaluate(A[n * 16 + n // k])
            T.evaluate(A[n * 16 + m // T.cast(k, T.int64)])
        T.evaluate(A[n * 16 + n // k])

    for target, width in [(normalize_pto_target("pto"), "int32"), (tvm.target.Target("ascend"), "int64")]:
        mod = tvm.IRModule.from_expr(main.with_attr("target", target))
        mod = tilelang.transform.FlattenBuffer()(mod)
        loads = _collect(mod, lambda node: isinstance(node, tvm.tirx.BufferLoad))
        divisions = _collect(mod, lambda node: isinstance(node, tvm.tirx.FloorDiv))
        assert [str(load.indices[0].dtype) for load in loads] == ["int64"] * 3
        assert [str(div.dtype) for div in divisions] == [width, "int64", "int64"]


def division_kernel(mode):
    @T.prim_func
    def main(X: T.Tensor((256,), "int32"), Y: T.Tensor((256,), "int32"), k: T.int32, n: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.int32)
            y = T.alloc_shared((256,), T.int32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=64):
                if mode == "plain":
                    for i in T.Parallel(64):
                        y[i] = x[i + (n + 1) // (k + 1)]
                if mode == "mixed":
                    for i in T.Parallel(64):
                        y[i] = x[i + (n + 1) // (k + 1)] + T.if_then_else(k > 0, 64 // k, 0)
                if mode == "add":
                    for i in T.Parallel(64):
                        y[i] = x[i + T.if_then_else(k != 0, n // k + 1, 0)]
                if mode == "ceil":
                    for i in T.Parallel(64):
                        y[i] = x[i + T.if_then_else(k > 0, (n + k - 1) // k, 0)]
                if mode == "store":
                    for i in T.Parallel(64):
                        y[i + T.if_then_else(k > 0, ((n + 2) // (k + 3) + 1) * 8, 0)] = x[i]
                if mode == "compound":
                    for _j in T.serial(T.if_then_else(k > 0, 3 // k, 0)):
                        for i in T.Parallel(64):
                            y[i] = x[i] + 64 % k
                if mode == "inner":
                    for i in T.Parallel(64):
                        for _j in T.serial(k):
                            y[i] = x[i] + 64 // k
                if mode in ("outer", "offset", "remainder"):
                    for _j in T.serial(k):
                        for i in T.Parallel(64):
                            if mode == "outer":
                                y[i] = x[i] + 64 // k
                            elif mode == "offset":
                                y[i] = x[i + 64 // k]
                            else:
                                y[i] = x[i] + 64 % k
            T.copy(y, Y)

    return main


def _check_device_division(kernel, tmp_path, guarded, expect_branch):
    # A correct scf.if and matching output can still hide an unconditional
    # DIV by zero on the scalar core. Check the final A5 object as well.
    source = tilelang.lower(kernel, target="pto", enable_device_compile=False).kernel_source
    arch, flags = resolve_pto_options(source)
    assert ("-cce-vf-hoist-para-max-num=0" in flags) == guarded
    pto = tmp_path / "kernel.pto"
    obj = tmp_path / "kernel.o"
    compile_ptodsl_to_pto(source, parse_pto_kernel_names(source), tmp_path / "kernel.py", pto)
    arithmetic = [line for line in pto.read_text().splitlines() if "pto.divi " in line or "pto.remi " in line]
    if guarded:
        assert arithmetic and all(line.endswith(": i32") for line in arithmetic), arithmetic
    run_ptoas(pto, obj, arch, flags)
    if not guarded:
        return
    if not shutil.which("llvm-objcopy") or not shutil.which("llvm-objdump"):
        pytest.skip("A5 disassembly needs the CANN LLVM tools")
    inner = tmp_path / "device.o"
    subprocess.run(["llvm-objcopy", f"--dump-section=__aicore_rel_binary={inner}", obj, tmp_path / "host.o"], check=True)
    asm = subprocess.check_output(["llvm-objdump", "-d", inner], text=True)
    scalar, _, vf = asm.partition(".vector.thread>:")
    assert vf and "DIV." not in scalar and "REM." not in scalar, asm
    if expect_branch:
        assert "SCBZI" in vf, asm


@pytest.mark.parametrize("mode", ["div", "nested", "gt0", "gt1", "stmt", "write", "guarded_write"])
def test_lazy_offset_device_code(mode, tmp_path, monkeypatch):
    monkeypatch.delenv("PTO_FLAGS", raising=False)
    _check_device_division(lazy_offset_kernel(mode), tmp_path, mode != "write", mode in ("div", "gt0", "gt1"))


@pytest.mark.parametrize("mode", ["plain", "mixed", "add", "ceil", "store", "outer", "inner", "offset", "remainder", "compound"])
def test_division_device_code(mode, tmp_path, monkeypatch):
    monkeypatch.delenv("PTO_FLAGS", raising=False)
    _check_device_division(division_kernel(mode), tmp_path, mode != "plain", mode != "plain")
    if mode == "remainder":
        # PTOAS may lift remsi out of scf.for. Its new location must
        # still be inside the nonempty-range check.
        vpto = tmp_path / "kernel.vpto"
        run_ptoas(tmp_path / "kernel.pto", vpto, "a5", ["--pto-backend=vpto", "--emit-vpto"])
        ir = vpto.read_text()
        body = ir.split("scf.if", 1)[1].split("}", 1)[0]
        assert "arith.remsi" in body, ir
    if mode == "compound":
        assert (tmp_path / "kernel.py").read_text().count("pto.div(3, k)") == 1


@pytest.mark.parametrize(
    "body,guarded",
    [
        ("x = (lambda r: (lambda q: q - r)(pto.div(n, k)))(n % k)", False),
        ("x = pto.select(k > 0, pto.div(n, k), 0)", False),
        ("x = tl.if_then_else(n % k, lambda: 1, lambda: 0)", False),
        ("x = tl.if_then_else(p, lambda: 0, lambda: (lambda q: q + 1)(pto.div(n, k)))", True),
        ("for j in range(0, 4, 1): x = pto.div(n, k)", False),
        ("for j in range(0, pto.div(n, k), 1): x = n", False),
        ("for j in range(0, k, 1): x = n % k", True),
        ("if p:\n        for j in range(0, pto.div(n, k), 1): x = n", True),
    ],
)
def test_division_execution_context(body, guarded, monkeypatch):
    monkeypatch.delenv("PTO_FLAGS", raising=False)
    _, flags = resolve_pto_options(f"with pto.vecscope():\n    {body}")
    assert ("-cce-vf-hoist-para-max-num=0" in flags) == guarded


def test_guarded_division_options(monkeypatch):
    source = "with pto.vecscope():\n    if k > 0:\n        x = 10 % k"
    flag = "-cce-vf-hoist-para-max-num=0"
    monkeypatch.setenv("PTO_FLAGS", f"--pto-backend=vpto -mllvm {flag}")
    assert resolve_pto_options(source)[1].count(flag) == 1
    monkeypatch.setenv("PTO_FLAGS", "-mllvm -cce-vf-hoist-para-max-num=8")
    with pytest.raises(ValueError, match="Guarded VF division"):
        resolve_pto_options(source)
    monkeypatch.delenv("PTO_FLAGS")
    assert flag in resolve_pto_options(source)[1]
    assert flag not in resolve_pto_options("with pto.vecscope():\n    x = pto.div(64, k)")[1]
    assert flag not in resolve_pto_options("if k > 0:\n    x = pto.div(64, k)")[1]
