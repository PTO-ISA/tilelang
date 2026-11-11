"""Choose a lowerable vector axis before comparing costs."""

import pytest

from test_pto_parallel_gather_scatter import T, ascend_transform, assert_vector_axis, calls, lower_case, normalize_pto_target, tvm


def scalar_control_axis(kind):
    @T.prim_func
    def main(A: T.Tensor((128, 128), "int32"), C: T.Tensor((128, 8), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((128, 128), "int32")
            y = T.alloc_shared((128, 8), "int32")
            T.copy(A, x)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(128, 8):
                    if kind == "extent":
                        for t in T.serial(i + 1):
                            y[i, j] = x[t, j] + t
                    elif kind == "min":
                        for t in T.serial(i, i + 2):
                            y[i, j] = x[i, j] + t
                    else:
                        y[i, j] = T.if_then_else(i < 64, x[i, j], x[127 - i, j])
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["extent", "min", "lazy"])
def test_candidate_keeps_scalar_control_on_serial_axis(kind):
    # Vectorizing i would take fewer chunks but make the control lane-dependent.
    _, captured = lower_case(f"scalar_control_axis_{kind}", scalar_control_axis(kind))
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)


@T.prim_func
def b16_row_gather(A: T.Tensor((128, 128), "float16"), I: T.Tensor((128,), "int32"), C: T.Tensor((128, 128), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((128, 128), "float16")
        idx = T.alloc_shared((128,), "int32")
        y = T.alloc_shared((128, 128), "float16")
        T.copy(A, x)
        T.copy(I, idx)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(128, 2):
                y[i, j] = x[idx[i], j]
        T.copy(y, C)


@T.prim_func
def b16_view_gather(A: T.Tensor((512,), "float16"), I: T.Tensor((256,), "uint16"), C: T.Tensor((4, 256), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((512,), "float16")
        view = tvm.tirx.decl_buffer((256,), "float16", data=x.data, elem_offset=32, scope="shared.dyn")
        idx = T.alloc_shared((256,), "uint16")
        y = T.alloc_shared((4, 256), "float16")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j] = view[idx[j]]
        T.copy(y, C)


@T.prim_func
def padded_version_axis(A: T.Tensor((2, 264), "float32"), I: T.Tensor((128,), "int32"), C: T.Tensor((2, 128), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((2, 257), "float32")
        T.annotate_manual_multi_buffer(x)
        idx = T.alloc_shared((128,), "int32")
        y = T.alloc_shared((2, 128), "float32")
        T.copy(A[0, :257], x[0, :])
        T.copy(A[1, :257], x[1, :])
        T.copy(I, idx)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(2, 2):
                y[i, j] = x[j, idx[j]]
        T.copy(y, C)


@pytest.mark.pto
@pytest.mark.parametrize("auto_schedule", [False, True])
def test_candidate_keeps_padded_version_selector_uniform(auto_schedule):
    _, captured = lower_case("padded_version_axis", padded_version_axis, auto_schedule=auto_schedule)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)
    converted = captured["VectorizeParallelToPTO_after"]
    assert not calls(converted, "tl.vmi.vgather")
    assert len(calls(converted, "tl.vmi.vscatter")) == 1


@T.prim_func
def byte_offset_mul(A: T.Tensor((256,), "int32"), I: T.Tensor((256,), "uint8"), C: T.Tensor((4, 256), "int32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "int32")
        idx = T.alloc_shared((256,), "uint8")
        y = T.alloc_shared((4, 256), "int32")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j] = x[idx[j] * T.uint8(3)]
        T.copy(y, C)


@T.prim_func
def fp8_uniform_store(A: T.Tensor((128,), "float8_e4m3fn"), C: T.Tensor((128,), "float8_e4m3fn")):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "float8_e4m3fn")
        y = T.alloc_shared((128,), "float8_e4m3fn")
        T.copy(A, x)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, _j in T.Parallel(4, 128):
                y[i] = x[i]
        T.copy(y, C)


@T.prim_func
def mixed_width_view_gather(A: T.Tensor((256,), "int32"), I: T.Tensor((256,), "int32"), C: T.Tensor((4, 256), "float16")):
    with T.Kernel(1):
        raw = T.alloc_shared((256,), "int32")
        view = T.view(raw, shape=(512,), dtype="float16")
        idx = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((4, 256), "float16")
        T.copy(A, raw)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j] = view[idx[j]]
        T.copy(y, C)


@T.prim_func
def nested_gather_in_view_origin(
    A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), J: T.Tensor((256,), "uint16"), C: T.Tensor((4, 256), "float32")
):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float32")
        idx32 = T.alloc_shared((256,), "int32")
        idx16 = T.alloc_shared((256,), "uint16")
        y = T.alloc_shared((4, 256), "float32")
        T.copy(A, x)
        T.copy(I, idx32)
        T.copy(J, idx16)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                view = tvm.tirx.decl_buffer((1,), "float32", data=x.data, elem_offset=idx16[idx32[j]], scope="shared.dyn")
                y[i, j] = view[0]
        T.copy(y, C)


@pytest.mark.pto
@pytest.mark.parametrize(
    "kernel,axis,scatters",
    [
        (b16_row_gather, 1, 0),
        (byte_offset_mul, 0, 1),
        (fp8_uniform_store, 0, 0),
        (nested_gather_in_view_origin, 0, 1),
        (mixed_width_view_gather, 0, 1),
    ],
)
def test_candidate_rejects_unsupported_indexed_operation_before_ranking(kernel, axis, scatters):
    _, captured = lower_case(kernel.attrs["global_symbol"], kernel)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], axis)
    converted = captured["VectorizeParallelToPTO_after"]
    assert not calls(converted, "tl.vmi.vgather")
    assert len(calls(converted, "tl.vmi.vscatter")) == scatters
    assert not calls(converted, "tl.vmi.vcvt"), "choosing another axis must not truncate loaded offsets"


@pytest.mark.pto
def test_candidate_prefers_inner_axis_with_b16_view_gather():
    _, captured = lower_case("candidate_b16_view", b16_view_gather)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    converted = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(converted, "tl.vmi.vgather")
    assert int(gather.args[1]) == 32
    assert str(gather.args[2].dtype) == "uint16x128"
    assert not calls(converted, "tl.vmi.vscatter")
    assert not calls(converted, "tl.vmi.vcvt")


@T.prim_func
def runtime_float_computation_axis(
    A: T.Tensor((128,), "uint8"),
    B: T.Tensor((128,), "float32"),
    C: T.Tensor((32, 128), "uint8"),
    D: T.Tensor((32, 128), "float32"),
):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "uint8")
        b = T.alloc_shared((128,), "float32")
        y = T.alloc_shared((32, 128), "uint8")
        z = T.alloc_shared((32, 128), "float32")
        T.copy(A, x)
        T.copy(B, b)
        T.copy(C, y)
        T.copy(D, z)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(32, 4):
                y[i, j] = x[j]
                z[i, j] = b[j] + T.float32(1)
        T.copy(y, C)
        T.copy(z, D)


@pytest.mark.pto
def test_candidate_keeps_runtime_float_computation_vectorized():
    _, captured = lower_case("runtime_float_computation_axis", runtime_float_computation_axis)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    converted = captured["VectorizeParallelToPTO_after"]
    assert len(calls(converted, "tl.vmi.vadd")) == 1
    assert not calls(converted, "tl.vmi.vscatter")


@T.prim_func
def byte_mul_axis(A: T.Tensor((256,), "int8"), C: T.Tensor((256, 32), "int8")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "int8")
        y = T.alloc_shared((256, 32), "int8")
        T.copy(A, x)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[j, i] = x[j] * T.int8(3)
        T.copy(y, C)


@T.prim_func
def fp8_cast_axis(
    A: T.Tensor((128,), "uint8"),
    B: T.Tensor((128,), "float8_e4m3fn"),
    C: T.Tensor((32, 128), "uint8"),
    D: T.Tensor((32, 128), "float32"),
):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "uint8")
        b = T.alloc_shared((128,), "float8_e4m3fn")
        y = T.alloc_shared((32, 128), "uint8")
        z = T.alloc_shared((32, 128), "float32")
        T.copy(A, x)
        T.copy(B, b)
        T.copy(C, y)
        T.copy(D, z)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(32, 4):
                value = T.cast(b[j], "float32")
                y[i, j] = x[j]
                z[i, j] = value
        T.copy(y, C)
        T.copy(z, D)


@pytest.mark.pto
@pytest.mark.parametrize("kernel,axis", [(byte_mul_axis, 0), (fp8_cast_axis, 1)])
def test_candidate_checks_value_operations_before_ranking(kernel, axis):
    _, captured = lower_case(kernel.attrs["global_symbol"], kernel)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], axis)


@T.prim_func
def misaligned_continuous_store_axis(A: T.Tensor((256,), "int8"), I: T.Tensor((256,), "uint16"), C: T.Tensor((4, 264), "int32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "int8")
        idx = T.alloc_shared((256,), "uint16")
        y = T.alloc_shared((4, 264), "int32")
        T.copy(A, x)
        T.copy(I, idx)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j + 1] = T.cast(x[idx[j]], "int32")
        T.copy(y, C)


@pytest.mark.pto
def test_candidate_rejects_misaligned_continuous_store():
    _, captured = lower_case("misaligned_continuous_store_axis", misaligned_continuous_store_axis)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)
    converted = captured["VectorizeParallelToPTO_after"]
    assert not calls(converted, "tl.vmi.vgather")
    assert len(calls(converted, "tl.vmi.vscatter")) == 1


def row_stride_store_axis(stride):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), C: T.Tensor((320,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((320,), "float32")
            view = tvm.tirx.decl_buffer((2, 128), "float32", data=y.data, strides=(stride, 1), scope="shared.dyn")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(2, 128):
                    view[i, j] = x[j]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("stride,axis,scatters", [(129, 0, 1), (136, 1, 0)])
def test_candidate_checks_continuous_store_alignment_for_each_row(stride, axis, scatters):
    _, captured = lower_case("row_stride_store_axis", row_stride_store_axis(stride))
    assert_vector_axis(captured["VerifyParallelToPTO_before"], axis)
    assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vscatter")) == scatters


@T.prim_func
def guarded_store_alignment(Y: T.Tensor((16, 16, 144), "float32"), Z: T.Tensor((16, 128, 32), "float32")):
    with T.Kernel(16) as shift:
        y = T.alloc_shared((16, 144), "float32")
        z = T.alloc_shared((128, 32), "float32")
        T.copy(Y[shift, :, :], y)
        T.copy(Z[shift, :, :], z)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(16, 128):
                if shift % 8 == 0:
                    y[i, j + shift] = T.float32(1)
                    z[j, i + shift] = T.float32(2)
        T.copy(y, Y[shift, :, :])
        T.copy(z, Z[shift, :, :])


@pytest.mark.pto
def test_candidate_proves_continuous_store_alignment_under_scalar_guard():
    _, captured = lower_case("guarded_store_alignment", guarded_store_alignment)
    converted = captured["VectorizeParallelToPTO_after"]
    assert len(calls(converted, "tl.vmi.vstore")) == 1
    assert len(calls(converted, "tl.vmi.vscatter")) == 1


@T.prim_func
def bound_view_origin_axis(A: T.Tensor((256,), "float16"), C: T.Tensor((256,), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float16")
        y = T.alloc_shared((256,), "float16")
        T.copy(A, x)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(2, 128):
                start = i * 128
                view = tvm.tirx.decl_buffer((128,), "float16", data=y.data, elem_offset=start, scope="shared.dyn")
                view[j] = x[start + j]
        T.copy(y, C)


@pytest.mark.pto
def test_candidate_proves_alignment_through_view_origin_bind():
    _, captured = lower_case("bound_view_origin_axis", bound_view_origin_axis)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vstore")) == 1


def manual_version_store_axis(stride, slot_size, versions):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), C: T.Tensor((2, 288), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((2, slot_size), "float32")
            T.annotate_manual_multi_buffer({y: versions})
            T.copy(A, x)
            for v in T.serial(2):
                T.copy(C[v, :slot_size], y[v, :])
                with T.SimdVF(lanes=128):
                    for i, j in T.Parallel(2, 128):
                        y[v, i * stride + j] = x[j]
                T.copy(y[v, :], C[v, :slot_size])

    return main


@pytest.mark.pto
@pytest.mark.parametrize(
    "stride,slot_size,versions,axis,scatters", [(129, 273, 2, 0, 1), (129, 288, 1, 0, 1), (129, 288, 3, 0, 1), (128, 273, 2, 1, 0)]
)
def test_candidate_checks_alignment_inside_manual_slots(stride, slot_size, versions, axis, scatters):
    _, captured = lower_case("manual_version_store_axis", manual_version_store_axis(stride, slot_size, versions))
    assert_vector_axis(captured["VerifyParallelToPTO_before"], axis)
    assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vscatter")) == scatters
    assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vstore")) == 1 - scatters


@T.prim_func
def tail_version_slot_store_axis(A: T.Tensor((128,), "float16"), C: T.Tensor((2, 144), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "float16")
        y = T.alloc_shared((2, 129), "float16")
        T.annotate_manual_multi_buffer(y)
        T.copy(A, x)
        T.copy(C[1, :129], y[1, :])
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(2, 2):
                y[1, 96 + i * 16 + j] = x[j]
        T.copy(y[1, :], C[1, :129])


@pytest.mark.pto
@pytest.mark.parametrize("auto_schedule", [False, True])
def test_candidate_keeps_continuous_tail_within_version_slot(auto_schedule):
    # Only two lanes write, at [96,98) or [112,114) in the 129-element slot.
    _, captured = lower_case("tail_version_slot_store_axis", tail_version_slot_store_axis, auto_schedule=auto_schedule)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    converted = captured["VectorizeParallelToPTO_after"]
    assert len(calls(converted, "tl.vmi.vstore")) == 1
    assert not calls(converted, "tl.vmi.vscatter")


@pytest.mark.pto
@pytest.mark.parametrize(
    ("flat_view", "start", "width", "error"),
    [
        (False, 112, 2, None),
        (False, 128, 2, "crosses a 32-byte-aligned version slot: offset=128, extent=2"),
        (True, 128, 2, "crosses a 32-byte-aligned version slot: offset=128, extent=2"),
        (False, 127, 3, "crosses a 32-byte-aligned version slot: offset=127, extent=3"),
    ],
    ids=["in-slot-tail", "crossing", "flat-crossing", "misaligned-crossing"],
)
def test_store_span_in_padded_version_slot(flat_view, start, width, error):
    @T.prim_func
    def kernel(A: T.Tensor((128,), "float16"), C: T.Tensor((2, 144), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float16")
            y = T.alloc_shared((2, 129), "float16")
            T.annotate_manual_multi_buffer(y)
            flat = tvm.tirx.decl_buffer((258,), "float16", data=y.data, scope="shared.dyn")
            T.copy(A, x)
            T.copy(C[0, :129], y[0, :])
            with T.SimdVF(lanes=128):
                for j in T.Parallel(width):
                    if flat_view:
                        flat[start + j] = x[j]
                    else:
                        y[0, start + j] = x[j]
            T.copy(y[0, :], C[0, :129])

    if error:
        with pytest.raises(tvm.error.TVMError, match=error):
            lower_case("crossing_version_store", kernel)
    else:
        _, captured = lower_case("in_slot_store", kernel)
        assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vstore")) == 1


@T.prim_func
def no_b16_candidate(A: T.Tensor((256,), "float16"), I: T.Tensor((128, 128), "int32"), C: T.Tensor((128, 128), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float16")
        idx = T.alloc_shared((128, 128), "int32")
        y = T.alloc_shared((128, 128), "float16")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(128, 128):
                y[i, j] = x[idx[i, j]]
        T.copy(y, C)


@pytest.mark.pto
def test_rejected_candidates_report_each_axis_failure():
    with pytest.raises(Exception, match=r"inner \(j\).*implicit narrowing.*outer \(i\).*implicit narrowing"):
        lower_case("no_b16_candidate", no_b16_candidate)


@T.prim_func
def auto_version_axis(A: T.Tensor((4, 256), "int16"), I: T.Tensor((4, 256), "uint16"), C: T.Tensor((4, 4, 256), "int32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "int16")
        idx = T.alloc_shared((256,), "uint16")
        y = T.alloc_shared((4, 256), "int32")
        T.annotate_buffer_versions({x: 2, idx: 2, y: 2})
        for t in T.Pipelined(4, num_stages=2):
            T.copy(A[t, :], x)
            T.copy(I[t, :], idx)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(4, 256):
                    y[i, j] = T.cast(x[idx[j]], "int32")
            T.copy(y, C[t, :, :])


@pytest.mark.pto
def test_auto_versioning_preserves_inferred_axis_and_native_offset():
    _, captured = lower_case("auto_version_axis", auto_version_axis)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    assert_vector_axis(captured["VerifyParallelToPTO_after"], 1)
    converted = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(converted, "tl.vmi.vgather")
    assert str(gather.args[2].dtype) == "uint16x128"
    origin, extent, _ = gather.args[0].args
    assert [int(dim) for dim in origin.buffer.shape] == [2, 256]
    assert not isinstance(origin.indices[0], tvm.tirx.IntImm)
    assert int(origin.indices[1]) == 0
    assert int(extent) == 256


@T.prim_func
def auto_version_scatter(A: T.Tensor((4, 128), "float16"), C: T.Tensor((4, 128, 16), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "float16")
        y = T.alloc_shared((128, 16), "float16")
        T.annotate_buffer_versions({x: 2, y: 2})
        for t in T.Pipelined(4, num_stages=2):
            T.copy(A[t, :], x)
            T.copy(C[t, :, :], y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(128, 2):
                    y[i, j] = x[i]
            T.copy(y, C[t, :, :])


@pytest.mark.pto
def test_auto_versioning_keeps_coordinate_b16_scatter():
    _, captured = lower_case("auto_version_scatter", auto_version_scatter)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)
    (scatter,) = calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vscatter")
    assert str(scatter.args[3].dtype) == "uint16x128"
    origin, extent, _ = scatter.args[1].args
    assert [int(dim) for dim in origin.buffer.shape] == [2, 128, 16]
    assert not isinstance(origin.indices[0], tvm.tirx.IntImm)
    assert int(extent) == 128 * 16


@pytest.mark.pto
def test_empty_axis_reports_loop_extent_before_padding():
    @T.prim_func
    def main():
        with T.Kernel(1):
            y = T.alloc_shared((4, 128), "int32")
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(4, 0):
                    y[i, j] = 1

    target = normalize_pto_target("pto")
    with target, pytest.raises(Exception, match="positive compile-time constant loop extents, got 0 for loop j"):
        ascend_transform.AscendLayoutInference()(tvm.IRModule.from_expr(main.with_attr("target", target)))


@T.prim_func
def wide_predicate_axis(A: T.Tensor((128,), "float32"), I: T.Tensor((128,), "int64"), C: T.Tensor((4, 128), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "float32")
        idx = T.alloc_shared((128,), "int64")
        y = T.alloc_shared((4, 128), "float32")
        T.copy(A, x)
        T.copy(I, idx)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 128):
                if idx[j] > T.int64(0):
                    y[i, j] = x[j]
        T.copy(y, C)


@pytest.mark.pto
def test_candidate_keeps_int64_predicate_load_scalar():
    # Vectorizing j would be cheaper but requires an unsupported int64 vload.
    _, captured = lower_case("wide_predicate_axis", wide_predicate_axis)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)
    converted = captured["VectorizeParallelToPTO_after"]
    assert len(calls(converted, "tl.vmi.vscatter")) == 1
    assert not calls(converted, "tl.vmi.vload")


def outer_index_facts(mode):
    @T.prim_func
    def main(A: T.Tensor((1024,), "float16"), I: T.Tensor((32,), "uint8"), C: T.Tensor((4, 128), "float16"), k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((1024,), "float16")
            idx = T.alloc_shared((32,), "uint8")
            y = T.alloc_shared((4, 128), "float16")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            if mode == "assume":
                T.assume(k >= 0)
                T.assume(k < 512)
            if mode == "outside":
                start = T.bind(T.cast(idx[0], "int32"))
            with T.SimdVF(lanes=128):
                if mode == "saved":
                    start = T.bind(T.cast(idx[0], "int32"))
                    idx[0] = 0
                if mode == "assert":
                    assert k >= 0
                    assert k < 512
                if mode == "condition":
                    valid = T.bind(k >= 0 and k < 512)
                    if valid:
                        for i, j in T.Parallel(4, 128):
                            # Vectorizing i would make the lazy predicate a mask.
                            y[i, j] = T.if_then_else(i < 2, x[2 * j + k], x[j])
                if mode == "mixed":  # noqa: SIM102 - keep the runtime guard separate from the kernel variant
                    if k >= 0 and k < 512 and idx[0] > 0 and (k & 1) == 0:
                        for i, j in T.Parallel(4, 128):
                            y[i, j] = x[2 * j + k]
                if mode == "else":
                    if k < 0 or k >= 512:
                        T.evaluate(0)
                    else:
                        for i, j in T.Parallel(4, 128):
                            y[i, j] = x[2 * j + k]
                if mode in ("assume", "assert", "outside", "saved"):
                    for i, j in T.Parallel(4, 128):
                        y[i, j] = x[2 * j + (start if mode in ("outside", "saved") else k)]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("mode", ["assume", "assert", "outside", "saved", "condition", "mixed", "else"])
def test_outer_index_facts_select_inner_axis(mode):
    _, captured = lower_case(f"outer_index_{mode}", outer_index_facts(mode))
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    (gather,) = calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vgather")
    assert str(gather.args[2].dtype) == "uint16x128"


@pytest.mark.pto
def test_outer_assumption_proves_store_alignment():
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), C: T.Tensor((4, 160), "float32"), k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((4, 160), "float32")
            T.copy(A, x)
            T.copy(C, y)
            T.assume(k % 8 == 0)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(4, 128):
                    y[i, j + k] = x[j]
            T.copy(y, C)

    _, captured = lower_case("outer_aligned_store", main)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vstore")) == 1


@pytest.mark.pto
@pytest.mark.parametrize("mode", ["sibling", "disjunction", "fresh_load"])
def test_outer_index_facts_do_not_escape(mode):
    @T.prim_func
    def main(A: T.Tensor((1024,), "float16"), I: T.Tensor((8,), "int32"), C: T.Tensor((128,), "float16"), k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((1024,), "float16")
            idx = T.alloc_shared((8,), "int32")
            y = T.alloc_shared((128,), "float16")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                if mode == "sibling":
                    if k >= 0 and k < 512:
                        for i in T.Parallel(128):
                            y[i] = x[2 * i + k]
                    else:
                        for i in T.Parallel(128):
                            y[i] = x[2 * i + k]
                if mode == "disjunction":  # noqa: SIM102 - keep the runtime guard separate from the kernel variant
                    if (k >= 0 and k < 512) or idx[0] > 0:
                        for i in T.Parallel(128):
                            y[i] = x[2 * i + k]
                if mode == "fresh_load":
                    saved = T.bind(idx[0])
                    if saved >= 0 and saved < 512:
                        idx[0] = k
                        for i in T.Parallel(128):
                            y[i] = x[2 * i + idx[0]]
            T.copy(y, C)

    with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*implicit narrowing"):
        lower_case(f"unproved_outer_index_{mode}", main)
