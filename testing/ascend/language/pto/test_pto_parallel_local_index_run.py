"""Device acceptance for the multi-buffer write_counter slot counter.

The compile-side contract is asserted in ``test_pto_parallel_local_index.py``:
the versioned access carries an ``int64`` ``local.var`` counter and selects its
slot with ``Cast("int32", counter % versions)``. This module checks the runtime
meaning of that counter on hardware: only a write advances it, so an iteration
that skips the write reads the previously written version.

Four persistent iterations, a guarded write on the even ones, a read on every
iteration -> the output must be A, A, B, B.
"""

from __future__ import annotations

import pytest
import torch
import torch_npu  # noqa: F401

import tilelang
import tilelang.ascend.language as T

ITERATIONS = 4
BLOCK = 512
CORES = 1


@pytest.fixture(scope="module")
def npu():
    if not torch.npu.is_available():
        pytest.skip("NPU runtime unavailable")
    torch_npu.npu.set_compile_mode(jit_compile=False)
    return torch.device("npu")


def carry_kernel():
    """Versioned UB buffer written every other iteration, read every iteration."""

    @T.prim_func
    def main(
        x: T.Tensor((ITERATIONS, BLOCK), "float32"),
        y: T.Tensor((ITERATIONS, BLOCK), "float32"),
    ):
        with T.Kernel(CORES) as core:
            tmp = T.alloc_shared((BLOCK,), "float32")
            ub = T.alloc_shared((BLOCK,), "float32")
            out = T.alloc_shared((BLOCK,), "float32")
            T.annotate_buffer_versions(
                {
                    tmp: 2,
                    ub: (2, "write_counter"),
                    out: 2,
                }
            )
            for pid in T.Persistent([ITERATIONS], CORES, core, group_size=1, num_stages=2):
                T.copy(x[pid, 0], tmp)
                if pid % 2 == 0:
                    with T.SimdVF(lanes=128):
                        for i in T.Parallel(BLOCK):
                            ub[i] = tmp[i]
                with T.SimdVF(lanes=128):
                    for i in T.Parallel(BLOCK):
                        out[i] = ub[i]
                T.copy(out, y[pid, 0])

    return main


def test_write_counter_carries_skipped_iterations(npu):
    """A skipped write must expose the previous version, not stale memory."""

    kernel = tilelang.compile(carry_kernel(), target="pto", out_idx=-1)
    # Iterations 0 and 2 write; 1 and 3 must read the carried value back.
    x = torch.zeros((ITERATIONS, BLOCK), dtype=torch.float32)
    x[0] = 1.0
    x[2] = 3.0

    got = kernel(x.to(npu)).cpu()
    torch.npu.synchronize()

    expected = torch.empty_like(got)
    expected[0] = 1.0
    expected[1] = 1.0
    expected[2] = 3.0
    expected[3] = 3.0
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
