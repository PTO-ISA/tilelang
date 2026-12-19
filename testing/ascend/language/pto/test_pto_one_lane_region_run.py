"""Ascend checks for values and masks that cross Parallel loop boundaries."""

import pytest
import tilelang
import torch

from testing.ascend.language.pto.test_pto_one_lane_region import (
    conditional_point,
    guarded_while,
    lazy_result,
    narrow_address,
    wrapped_units,
)

from testing.ascend.language.pto.test_pto_simdvf_scalar_consumers import division_kernel, lazy_offset_kernel

pytestmark = pytest.mark.pto


def test_round_up_then_read_back_address():
    kernel = tilelang.compile(narrow_address("reload"), target="pto")
    x = torch.arange(256, dtype=torch.float32)
    for a, start in [(127.25, 128), (1.25, 2), (8.0, 8)]:
        expected = torch.full_like(x, -88)
        out = expected.npu()
        kernel(x.npu(), out, a)
        expected[:64] = x[start : start + 64]
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("only_tail", [True, False])
def test_shared_condition_and_tail(only_tail):
    kernel = tilelang.compile(wrapped_units(False, only_tail), target="pto")
    x = torch.arange(256, dtype=torch.float32)
    for a in [3.75, 0.0, -3.75, float("nan")]:
        expected = torch.full_like(x, -88)
        out = expected.npu()
        kernel(x.npu(), out, a, 1)
        if a > 0:
            expected[:100] = x[:100] * (a * 2)
            if not only_tail:
                expected[128:] = x[:128]
        if not only_tail:
            expected[:64] = x[:64]
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind,pos", [("aligned", 128), ("unaligned", 129), ("dynamic", 149)])
def test_masked_update_preserves_snapshot(kind, pos):
    kernel = tilelang.compile(conditional_point(kind), target="pto")
    x = torch.arange(256, dtype=torch.int32) * 2
    for a, k in [(3.75, pos), (0.0, pos), (-3.75, pos), (3.75, 0)]:
        expected = torch.full_like(x, 23)
        out = expected.npu()
        kernel(x.npu(), out, a, k)
        after = 4 if a > 0 and k > 0 else 23
        expected[pos] = after
        expected[:64] = torch.arange(64) + x[after] + 23
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_while_reloads_condition():
    kernel = tilelang.compile(guarded_while("integer"), target="pto")
    x = torch.arange(256, dtype=torch.int32) + 2
    for k in (0, 1):
        expected = torch.full_like(x, -88)
        out = expected.npu()
        kernel(x.npu(), out, k, 1.0)
        expected[:128] = x[:128]
        if k:
            expected[0] = 0
        expected[128:192] = x[:64] + expected[0]
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_lazy_load_and_division():
    kernel = tilelang.compile(lazy_result("scalar"), target="pto")
    x = torch.arange(256, dtype=torch.float32) + 1
    for k in (0, 1, 4):
        expected = torch.full((256,), -88, dtype=torch.int32)
        out = expected.npu()
        kernel(x.npu(), out, k, 1.0)
        expected[:100] = k + torch.arange(100) // k if k else 0
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["inline", "bind", "div"])
def test_lazy_address_on_device(mode):
    kernel = tilelang.compile(lazy_offset_kernel(mode), target="pto")
    x = torch.arange(256, dtype=torch.int32)
    for k in (0, 1, 3, -1):
        offset = (64 // k if mode == "div" else 1) if k > 0 else 0
        expected = torch.full_like(x, -88)
        out = expected.npu()
        kernel(x.npu(), out, k)
        expected[:64] = x[offset : offset + 64]
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["gt0", "gt1", "write", "guarded_write", "nested"])
def test_lazy_destination_on_device(mode):
    kernel = tilelang.compile(lazy_offset_kernel(mode), target="pto")
    x = torch.arange(256, dtype=torch.int32)
    for k in (1, 3, -1, 0):
        expected = torch.full_like(x, -88)
        out = expected.npu()
        kernel(x.npu(), out, k)
        if mode in ("gt0", "gt1"):
            count = 3 // k if k > (0 if mode == "gt0" else 1) else 0
            expected[: count * 64] = x[:64].repeat(count)
        elif mode == "nested":
            offset = 64 // (k - 1) if k > 1 else int(k > 0)
            expected[:64] = x[offset : offset + 64]
        else:
            dest = (64 if mode == "write" else (8 // k) * 8) if k > 0 else 0
            expected[dest : dest + 64] = x[:64]
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["plain", "mixed", "add", "ceil", "store", "outer", "inner", "offset", "remainder", "compound"])
def test_division_on_device(mode):
    kernel = tilelang.compile(division_kernel(mode), target="pto")
    x = torch.arange(256, dtype=torch.int32) * 7 + 11
    n = 63
    for k in (0, 1, 3, 5):
        expected = torch.full_like(x, -88)
        out = expected.npu()
        kernel(x.npu(), out, k, n)
        if mode in ("plain", "mixed"):
            start = (n + 1) // (k + 1)
            expected[:64] = x[start : start + 64] + (64 // k if mode == "mixed" and k else 0)
        elif mode in ("add", "ceil"):
            start = (n // k + 1 if mode == "add" else (n + k - 1) // k) if k else 0
            expected[:64] = x[start : start + 64]
        elif mode == "store":
            start = ((n + 2) // (k + 3) + 1) * 8 if k else 0
            expected[start : start + 64] = x[:64]
        elif mode == "offset" and k:
            start = 64 // k
            expected[:64] = x[start : start + 64]
        elif k and (mode != "compound" or 3 // k):
            expected[:64] = x[:64] + (64 % k if mode in ("remainder", "compound") else 64 // k)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
