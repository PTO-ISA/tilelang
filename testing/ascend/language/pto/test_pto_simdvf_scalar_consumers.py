"""Consumers of scalar and one-lane values across Parallel units."""

import pytest
from tilelang import tvm
from tilelang.ascend import language as T

from testing.ascend._ir import nodes
from testing.ascend.language.pto.test_pto_parallel_gather_scatter import binding_values, lower_case
from testing.ascend.language.pto.test_pto_parallel_vectorize_structure import _lower_capture, _vmi_calls

pytestmark = pytest.mark.pto


def index_kernel(consumer):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            saved = T.alloc_shared((1,), T.int32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                acc = T.alloc_reducer((1,), T.float32, op="max")
                result = T.alloc_local((1,), T.float32)
                T.reducer_init(acc)
                for i in T.Parallel(128):
                    T.reducer_update(acc[0], x[i])
                T.finalize_reducer(acc, result)
                if consumer == "inline_result":
                    for i in T.Parallel(128):
                        y[i] = x[(i + T.cast(result[0], T.int32)) % 128]
                elif consumer == "inline_product":
                    for i in T.Parallel(128):
                        y[i] = x[(i + T.cast(alpha * T.float32(0.25), T.int32)) % 128]
                else:
                    idx = T.bind(T.cast(result[0] * alpha, T.int32))
                    if consumer == "serial":
                        for r in T.serial(idx):
                            for i in T.Parallel(128):
                                y[i] = x[i + r]
                    elif consumer == "readback":
                        saved[0] = idx
                    else:
                        for i in T.Parallel(128):
                            if consumer == "base":
                                y[i] = x[i + idx]
                            elif consumer == "gather":
                                y[i] = x[(i + idx) % 128]
                            else:
                                y[i] = T.cast(i + idx, T.float32)
            if consumer == "readback":
                with T.SimdVF(lanes=128):
                    for i in T.Parallel(128):
                        y[i] = x[(saved[0] % 2) * 128 + i]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("consumer", ["alu", "gather", "readback", "base", "serial", "inline_result", "inline_product"])
def test_cast_result_consumers(consumer):
    reject = consumer in ("base", "serial")
    mod, error = _lower_capture(index_kernel(consumer), expect_error=reject)
    if reject:
        assert "VerifyParallelToPTO" in str(error) and "reload it as a scalar of the same type" in str(error)
        return
    ops = _vmi_calls(mod)
    converted = [c for c in ops["tl.vmi.vcvt"] if str(c.dtype) == "int32"]
    assert len(converted) == 1
    if consumer == "readback":
        assert any(len(s.args) == 3 and str(s.args[0].dtype) == "int32" for s in ops["tl.vmi.vstore"])
    else:
        assert any(b.args[0].dtype.lanes == 1 and str(b.dtype) == "int32x128" for b in ops["tl.vmi.vbrc"])
        assert bool(ops.get("tl.vmi.vgather")) == (consumer in ("gather", "inline_result", "inline_product"))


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


def bound_gather_kernel(rounding):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.float32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    # A UB load keeps this Bind from being inlined before Verify.
                    idx = T.bind(T.cast(x[0] * alpha, T.int32, round=rounding))
                    y[i] = x[(i + idx) % 128]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("rounding,mode", [("rp", "C"), ("", "Z"), ("rm", "F")])
def test_bound_gather_rounding(rounding, mode):
    _, stages = lower_case("bound_gather_" + mode, bound_gather_kernel(rounding))
    tir = tvm.tirx
    before = stages["VerifyParallelToPTO_before"]
    (loop,) = [loop for loop in nodes(before, tir.For) if loop.kind == tir.ForKind.PARALLEL]
    assert any(isinstance(b.value, tir.Cast) and str(b.value.dtype) == "int32" for b in nodes(loop.body, tir.Bind))
    mod = stages["VectorizeParallelToPTO_after"]
    bindings = binding_values(mod)
    (gather,) = _vmi_calls(mod)["tl.vmi.vgather"]
    offsets = bindings[gather.args[2]]
    add = bindings[offsets.args[0]]
    broadcast = bindings[add.args[1]]
    assert broadcast.op.name == "tl.vmi.vbrc" and str(broadcast.dtype) == "int32x128"
    cast = bindings[bindings[broadcast.args[0]]]
    assert cast.op.name == "tl.vmi.vcvt" and str(cast.dtype) == "int32"
    assert cast.annotations["rounding"].value == mode
    assert bindings[cast.args[0]].op.name == "tl.vmi.vmul"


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
