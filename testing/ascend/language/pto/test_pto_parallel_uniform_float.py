"""Runtime uniform floating values compute in VMI registers."""

import tilelang
import tilelang.testing
from tilelang.ascend import language as T


def uniform_float_kernel():
    @T.prim_func
    def main(a: T.Tensor((128,), "float32"), stats: T.Tensor((32,), "float32"), out: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            s = T.alloc_shared((32,), "float32")
            y = T.alloc_shared((128,), "float32")
            T.copy(a, x)
            T.copy(stats, s)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(128):
                    scale = s[0] * s[1]
                    magnitude = T.sqrt(T.abs(s[2]))
                    active = scale >= s[3]
                    y[i] = T.Select(active, x[i] * (scale / magnitude), T.float32(0.0))
            T.copy(y, out)

    return main


@tilelang.testing.requires_ascend
def test_uniform_float_data_run():
    import torch
    import torch_npu  # noqa: F401

    kernel = tilelang.compile(uniform_float_kernel(), target="pto")
    a = torch.arange(128, dtype=torch.float32).npu()
    out = torch.empty_like(a)
    for threshold in [5.0, 7.0]:
        stats = torch.zeros(32)
        stats[:4] = torch.tensor([2.0, 3.0, -4.0, threshold])
        kernel(a, stats.npu(), out)
        expected = a.cpu() * 3 if threshold == 5 else torch.zeros(128)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_fp32_div_exact():
    import torch

    @T.prim_func
    def main(a: T.Tensor((128,), "float32"), out: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            T.copy(a, x)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(128):
                    x[i] = T.div_exact(x[i], T.float32(3.0))
            T.copy(x, out)

    kernel = tilelang.compile(main, target="pto")
    assert 'precision="precision_0ulp_ftz_true"' in kernel.get_kernel_source()
    a = torch.arange(128, dtype=torch.float32)
    out = torch.empty_like(a).npu()
    kernel(a.npu(), out)
    torch.testing.assert_close(out.cpu(), a / 3, rtol=0, atol=0)
