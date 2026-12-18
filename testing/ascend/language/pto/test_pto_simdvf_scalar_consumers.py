"""Consumers of scalar and one-lane values across Parallel units."""

import pytest
from tilelang import tvm
from tilelang.ascend import language as T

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
        ("if", "region-level If condition"),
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
