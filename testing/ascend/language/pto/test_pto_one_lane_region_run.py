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

pytestmark = pytest.mark.pto


class _ScalarRoundUpLost(AssertionError):
    """The standalone VF truncated both fractional offsets instead of rounding up."""


@pytest.mark.parametrize("dtype", ["int16", "int32"])
@pytest.mark.parametrize(
    "split",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.xfail(
                strict=True,
                raises=_ScalarRoundUpLost,
                reason="The scalar PTO cast in the first VF drops round=rp during code generation",
            ),
        ),
    ],
)
def test_round_up_then_read_back_address(dtype, split):
    kernel = tilelang.compile(narrow_address("reload", dtype, split), target="pto")
    x = torch.arange(256, dtype=torch.float32)
    truncated = []
    for a, start in [(127.25, 128), (1.25, 2), (8.0, 8)]:
        expected = torch.full_like(x, -88)
        out = expected.npu()
        kernel(x.npu(), out, a)
        expected[:64] = x[start : start + 64]
        actual = out.cpu()
        # Only the known scalar codegen failure is expected. Check the tail,
        # the integral input and any other wrong offset normally.
        if split and int(a) != start and torch.equal(actual[:64], x[int(a) : int(a) + 64]):
            torch.testing.assert_close(actual[64:], expected[64:], rtol=0, atol=0)
            truncated.append(a)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if truncated == [127.25, 1.25]:
        raise _ScalarRoundUpLost(f"round=rp was ignored for {truncated}")
    assert not truncated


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
    try:
        kernel = tilelang.compile(guarded_while("integer"), target="pto")
    except RuntimeError as exc:
        if "PTODSLAstRewriteError: ast_rewrite=True runtime while requires at least one loop-carried value" in str(exc):
            pytest.xfail("PTODSL requires a loop-carried variable for a UB-only while (hw-native-sys/PTOAS#1862)")
        raise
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
