"""Device numeric tests for PTO Parallel mask control flow.

One device compile per kernel pins a whole scenario family; the runtime inputs
are varied within the same compiled kernel.

* ``_build_1d_shapes``: then-only / if-else / divergent destinations / nested
  If / condition-source overwrite / branch Bind snapshot / explicit Select /
  boolean combine / Min / Max / infinity / scalar-vs-varying nesting / an
  arm-local RAW+WAW. Outputs are pre-initialised so a lane that must not be
  written keeps a visible sentinel.
* ``_build_serial_nests``: runtime ``T.serial`` inside an ``if`` (K=0/1/4), an
  ``if`` inside a runtime serial with per-iteration re-evaluation, an
  if-in-serial carried by UB state (a previously false lane can rejoin), and
  the two scalar/varying nesting directions.
* ``_build_tail``: a compact ``E = LANES + 1`` region with a tail chunk whose
  condition is all-false and has an else arm; sentinel values beyond ``E`` must
  stay untouched. Multiple units in one region.
* ``_build_2d``: two-dimensional multi-row unit with a non-divisible selected
  extent, a conditional and a following unconditional write; per-row
  ``remaining`` and the restored parent mask are exercised.
* ``_build_vl256``: a 256-lane branch mask with a short tail and an else arm;
  its padded output keeps an independent sentinel.
* ``_build_mixed_width_stores``: f32 conditions write f16/i8 and f16 conditions
  write f32, including a tail and inactive-lane sentinels. Shared-mask
  granularity support is tracked in https://github.com/hw-native-sys/PTOAS/issues/1766.

Every case initialises the destination UB before the unit, so an inactive lane
or a tail lane outside the logical extent is checked against a sentinel rather
than against whatever the allocator left behind.
"""

import contextlib
import os
import re
import sys
from functools import lru_cache

import numpy as np
import pytest
import torch

with contextlib.suppress(ImportError):
    # The CPU wheel has no `torch.npu`; the device image registers it here.
    import torch_npu  # noqa: F401

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ["TILELANG_DISABLE_DATA_RACE_CHECK"] = "1"

import tilelang
import tilelang.ascend.language as T
import tvm

pytestmark = pytest.mark.pto

E, LANES = 256, 64
K_MAX = 4
SENTINEL = np.float32(-5.0)
RTOL, ATOL = 1e-5, 1e-6


def _npu_available():
    if not hasattr(torch, "npu"):
        return False
    try:
        torch.randn(1, device=torch.device("npu"))
        torch.npu.synchronize()
        return True
    except Exception:  # noqa: BLE001
        return False


_NPU = _npu_available()
requires_npu = pytest.mark.skipif(not _NPU, reason="NPU runtime is unavailable")


def _dev():
    return torch.device("npu")


@lru_cache(maxsize=None)
def _compile_builder(builder):
    return tilelang.compile(builder(), target="pto")


def _tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array)).to(_dev())


def _check(got, want, tag):
    bad_mask = ~np.isclose(got, want, rtol=RTOL, atol=ATOL, equal_nan=True)
    bad = int(bad_mask.sum())
    assert bad == 0, f"{tag}: {bad}/{want.size} mismatched; first: {np.flatnonzero(bad_mask)[:5]}"


# ---------------------------------------------------------------------------
# Kernel 1: 1D branch shapes
# ---------------------------------------------------------------------------

R_THEN, R_ELSE, R_DIV_Y, R_DIV_Z, R_NESTED = 0, 1, 2, 3, 4
R_CO, R_BIND, R_SELECT, R_BOOL, R_MIN, R_MAX, R_INF = 5, 6, 7, 8, 9, 10, 11
R_SC_OUTER, R_SC_INNER, R_RAW_Y, R_RAW_Z = 12, 13, 14, 15
ROWS = 16


def _build_1d_shapes():
    @T.prim_func
    def main(
        X: T.Tensor((E,), "float32"),
        Z: T.Tensor((E,), "float32"),
        A: T.Tensor((E,), "float32"),
        B: T.Tensor((E,), "float32"),
        XC: T.Tensor((E,), "float32"),
        AB: T.Tensor((E,), "float32"),
        YINIT: T.Tensor((ROWS, E), "float32"),
        flag: T.bool,
        Y: T.Tensor((ROWS, E), "float32"),
        XOUT: T.Tensor((E,), "float32"),
        ABOUT: T.Tensor((E,), "float32"),
    ):
        with T.Kernel(1):
            x_ub = T.alloc_shared((E,), "float32")
            z_ub = T.alloc_shared((E,), "float32")
            a_ub = T.alloc_shared((E,), "float32")
            b_ub = T.alloc_shared((E,), "float32")
            xc_ub = T.alloc_shared((E,), "float32")
            ab_ub = T.alloc_shared((E,), "float32")
            y_ub = T.alloc_shared((ROWS, E), "float32")
            T.copy(X, x_ub)
            T.copy(Z, z_ub)
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            T.copy(XC, xc_ub)
            T.copy(AB, ab_ub)
            T.copy(YINIT, y_ub)
            with T.SimdVF(lanes=LANES):
                for i in T.Parallel(E):
                    # then-only: false lanes keep the sentinel.
                    if x_ub[i] > T.float32(0.0):
                        y_ub[R_THEN, i] = T.float32(1.0)
                    # if-else.
                    if x_ub[i] > T.float32(0.0):
                        y_ub[R_ELSE, i] = T.float32(1.0)
                    else:
                        y_ub[R_ELSE, i] = T.float32(2.0)
                    # divergent destinations from the same condition.
                    if x_ub[i] > T.float32(0.0):
                        y_ub[R_DIV_Y, i] = T.float32(3.0)
                    else:
                        y_ub[R_DIV_Z, i] = T.float32(4.0)
                    # nested If, then a write after the inner If.
                    if x_ub[i] > T.float32(0.0):
                        if z_ub[i] > T.float32(0.0):
                            y_ub[R_NESTED, i] = T.float32(5.0)
                        y_ub[R_NESTED, i] = T.float32(6.0)
                    # The condition source is overwritten in both arms: both
                    # writes must use the entry condition.
                    if xc_ub[i] > T.float32(0.0):
                        xc_ub[i] = T.float32(0.0)
                        y_ub[R_CO, i] = T.float32(1.0)
                    else:
                        xc_ub[i] = T.float32(-1.0)
                        y_ub[R_CO, i] = T.float32(2.0)
                    # A Bind inside each arm snapshots the source before the
                    # arm's own write; the two arms have independent scopes.
                    if x_ub[i] > T.float32(0.0):
                        t = ab_ub[i]
                        ab_ub[i] = T.float32(0.0)
                        y_ub[R_BIND, i] = t
                    else:
                        t = ab_ub[i]
                        ab_ub[i] = T.float32(-1.0)
                        y_ub[R_BIND, i] = t
                    # Explicit Select and a boolean combine.
                    y_ub[R_SELECT, i] = tvm.tirx.Select(x_ub[i] > T.float32(0.0), a_ub[i], b_ub[i])
                    y_ub[R_BOOL, i] = tvm.tirx.Select(
                        (x_ub[i] > T.float32(0.0)) & (z_ub[i] > T.float32(0.0)),
                        a_ub[i],
                        b_ub[i],
                    )
                    # Min / Max keep the source Select semantics.
                    y_ub[R_MIN, i] = T.min(a_ub[i], b_ub[i])
                    y_ub[R_MAX, i] = T.max(a_ub[i], b_ub[i])
                    # The infinity sentinel becomes a FloatImm constant.
                    y_ub[R_INF, i] = tvm.tirx.Select(
                        x_ub[i] > T.float32(0.0),
                        a_ub[i],
                        -T.infinity("float32"),
                    )
                    # scalar outer, varying inner.
                    if flag:  # noqa: SIM102 - the nesting is under test
                        if x_ub[i] > T.float32(0.0):
                            y_ub[R_SC_OUTER, i] = T.float32(8.0)
                    # varying outer, scalar inner.
                    if x_ub[i] > T.float32(0.0):  # noqa: SIM102 - the nesting is under test
                        if flag:
                            y_ub[R_SC_INNER, i] = T.float32(9.0)
                    # Arm-local RAW then WAW: the later store must keep source
                    # order and the read must observe the arm's own write.
                    if x_ub[i] > T.float32(0.0):
                        y_ub[R_RAW_Y, i] = a_ub[i]
                        y_ub[R_RAW_Z, i] = y_ub[R_RAW_Y, i] * T.float32(2.0)
                        y_ub[R_RAW_Y, i] = T.float32(3.0)
            T.copy(y_ub, Y)
            T.copy(xc_ub, XOUT)
            T.copy(ab_ub, ABOUT)

    return main


def _inputs_1d(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    z = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    a = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    b = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    return x, z, a, b


def _gold_1d(x, z, a, b, flag):
    yinit = np.full((ROWS, E), 7.0, dtype=np.float32)
    y = yinit.copy()
    y[R_THEN] = np.where(x > 0, 1.0, 7.0)
    y[R_ELSE] = np.where(x > 0, 1.0, 2.0)
    y[R_DIV_Y] = np.where(x > 0, 3.0, 7.0)
    y[R_DIV_Z] = np.where(x > 0, 7.0, 4.0)
    y[R_NESTED] = np.where(x > 0, 6.0, 7.0)
    y[R_CO] = np.where(x > 0, 1.0, 2.0)
    y[R_BIND] = a  # the entry values of `ab`, which is a copy of `a`
    y[R_SELECT] = np.where(x > 0, a, b)
    y[R_BOOL] = np.where((x > 0) & (z > 0), a, b)
    y[R_MIN] = np.where(a < b, a, b)
    y[R_MAX] = np.where(a > b, a, b)
    y[R_INF] = np.where(x > 0, a, np.float32(-np.inf))
    y[R_SC_OUTER] = np.where((x > 0) & flag, 8.0, 7.0)
    y[R_SC_INNER] = np.where((x > 0) & flag, 9.0, 7.0)
    y[R_RAW_Y] = np.where(x > 0, 3.0, 7.0)
    y[R_RAW_Z] = np.where(x > 0, a * 2.0, 7.0)
    xout = np.where(x > 0, np.float32(0.0), np.float32(-1.0))
    about = np.where(x > 0, np.float32(0.0), np.float32(-1.0))
    return y.astype(np.float32), xout.astype(np.float32), about.astype(np.float32)


def _run_1d(x, z, a, b, flag):
    kernel = _compile_builder(_build_1d_shapes)
    yinit = np.full((ROWS, E), 7.0, dtype=np.float32)
    y = np.zeros((ROWS, E), dtype=np.float32)
    xout = np.zeros(E, dtype=np.float32)
    about = np.zeros(E, dtype=np.float32)
    dev_y, dev_xout, dev_about = _tensor(y), _tensor(xout), _tensor(about)
    kernel(
        _tensor(x),
        _tensor(z),
        _tensor(a),
        _tensor(b),
        _tensor(x.copy()),
        _tensor(a.copy()),
        _tensor(yinit),
        bool(flag),
        dev_y,
        dev_xout,
        dev_about,
    )
    return dev_y.cpu().numpy(), dev_xout.cpu().numpy(), dev_about.cpu().numpy()


@requires_npu
@pytest.mark.parametrize("variant", ["interleaved", "all_true", "all_false"])
def test_1d_branch_shapes_numeric(variant):
    x, z, a, b = _inputs_1d(1)
    if variant == "all_true":
        x = np.abs(x) + 0.5
    elif variant == "all_false":
        x = -np.abs(x) - 0.5
    for flag in (True, False):
        got_y, got_xout, got_about = _run_1d(x, z, a, b, flag)
        want_y, want_xout, want_about = _gold_1d(x, z, a, b, flag)
        tag = f"{variant} flag={flag}"
        for row in range(ROWS):
            _check(got_y[row], want_y[row], f"{tag} row {row}")
        _check(got_xout, want_xout, f"{tag} condition-overwrite x")
        _check(got_about, want_about, f"{tag} branch-bind source")


@requires_npu
def test_1d_inactive_lanes_keep_the_sentinel_behind_a_polluter():
    """A 777.0 UB polluter before every run cannot leak into inactive lanes:
    the branch mask never writes them and no destination is read back."""
    x, z, a, b = _inputs_1d(2)

    @T.prim_func
    def polluter(Out: T.Tensor((E,), "float32")):
        with T.Kernel(1):
            buf = T.alloc_shared((E,), "float32")
            with T.SimdVF(lanes=LANES):
                for i in T.Parallel(E):
                    buf[i] = T.float32(777.0)
            T.copy(buf, Out)

    polluter_kernel = tilelang.compile(polluter, target="pto")
    for _ in range(2):
        polluter_kernel(_tensor(np.zeros(E, dtype=np.float32)))
        torch.npu.synchronize()
        got_y, _, _ = _run_1d(x, z, a, b, True)
        _check(got_y[R_THEN], np.where(x > 0, 1.0, 7.0), "polluted then-only")


# ---------------------------------------------------------------------------
# Kernel 2: serial / If nesting
# ---------------------------------------------------------------------------

S_SERIAL_IF, S_FIXED_COND, S_IF_SERIAL, S_STATE = 0, 1, 2, 3
S_SCALAR_OUTER, S_SCALAR_INNER = 4, 5
SERIAL_ROWS = 6


def _build_serial_nests():
    @T.prim_func
    def main(
        X: T.Tensor((E,), "float32"),
        Thresh: T.Tensor((K_MAX,), "float32"),
        YINIT: T.Tensor((SERIAL_ROWS, E), "float32"),
        iters: T.int32,
        flag: T.bool,
        Y: T.Tensor((SERIAL_ROWS, E), "float32"),
        XB: T.Tensor((E,), "float32"),
    ):
        with T.Kernel(1):
            x_ub = T.alloc_shared((E,), "float32")
            thr_ub = T.alloc_shared((K_MAX,), "float32")
            y_ub = T.alloc_shared((SERIAL_ROWS, E), "float32")
            xb_ub = T.alloc_shared((E,), "float32")
            T.copy(X, x_ub)
            T.copy(Thresh, thr_ub)
            T.copy(YINIT, y_ub)
            with T.SimdVF(lanes=LANES):
                for i in T.Parallel(E):
                    # Runtime serial inside an If: the outer condition is fixed.
                    y_ub[S_SERIAL_IF, i] = T.float32(0.0)
                    if x_ub[i] > T.float32(0.0):
                        for _k in T.serial(iters):
                            y_ub[S_SERIAL_IF, i] = y_ub[S_SERIAL_IF, i] + T.float32(1.0)
                    # Same shape, but the loop body overwrites the condition
                    # source. The entry mask must stay fixed: iters updates,
                    # then the source is zero for the remaining iterations.
                    xb_ub[i] = x_ub[i]
                    y_ub[S_FIXED_COND, i] = T.float32(0.0)
                    if xb_ub[i] > T.float32(0.0):
                        for _k in T.serial(iters):
                            y_ub[S_FIXED_COND, i] = y_ub[S_FIXED_COND, i] + T.float32(1.0)
                            xb_ub[i] = T.float32(0.0)
                    # If inside a runtime serial: the condition (over UB and the
                    # induction variable) is re-evaluated every iteration.
                    y_ub[S_IF_SERIAL, i] = T.float32(0.0)
                    for k in T.serial(iters):
                        if x_ub[i] > thr_ub[k]:
                            y_ub[S_IF_SERIAL, i] = y_ub[S_IF_SERIAL, i] + T.float32(1.0)
                    # If inside a serial carried by UB state: a lane that is
                    # false in one iteration can join a later one.
                    y_ub[S_STATE, i] = T.float32(0.0)
                    for _k in T.serial(iters):
                        if y_ub[S_STATE, i] < x_ub[i]:
                            y_ub[S_STATE, i] = y_ub[S_STATE, i] + T.float32(1.0)
                    # scalar/varying nesting, both directions.
                    if flag:  # noqa: SIM102 - the nesting is under test
                        if x_ub[i] > T.float32(0.0):
                            y_ub[S_SCALAR_OUTER, i] = T.float32(1.0)
                    if x_ub[i] > T.float32(0.0):  # noqa: SIM102 - the nesting is under test
                        if flag:
                            y_ub[S_SCALAR_INNER, i] = T.float32(2.0)
            T.copy(y_ub, Y)
            T.copy(xb_ub, XB)

    return main


def _gold_serial(x, thr, iters, flag):
    yinit = np.full((SERIAL_ROWS, E), 7.0, dtype=np.float32)
    y = yinit.copy()
    y[S_SERIAL_IF] = np.where(x > 0, np.float32(iters), 0.0)
    y[S_FIXED_COND] = np.where(x > 0, np.float32(iters), 0.0)
    counts = np.zeros(E, dtype=np.float32)
    for k in range(iters):
        counts += (x > thr[k]).astype(np.float32)
    y[S_IF_SERIAL] = counts
    state = np.zeros(E, dtype=np.float32)
    for _ in range(iters):
        state = np.where(state < x, state + 1.0, state)
    y[S_STATE] = state
    y[S_SCALAR_OUTER] = np.where((x > 0) & flag, 1.0, 7.0)
    y[S_SCALAR_INNER] = np.where((x > 0) & flag, 2.0, 7.0)
    xb = np.where((x > 0) & (iters > 0), np.float32(0.0), x)
    return y.astype(np.float32), xb.astype(np.float32)


def _run_serial(x, thr, iters, flag):
    kernel = _compile_builder(_build_serial_nests)
    yinit = np.full((SERIAL_ROWS, E), 7.0, dtype=np.float32)
    y = np.zeros((SERIAL_ROWS, E), dtype=np.float32)
    xb = np.zeros(E, dtype=np.float32)
    dev_y, dev_xb = _tensor(y), _tensor(xb)
    kernel(_tensor(x), _tensor(thr), _tensor(yinit), int(iters), bool(flag), dev_y, dev_xb)
    return dev_y.cpu().numpy(), dev_xb.cpu().numpy()


@requires_npu
@pytest.mark.parametrize("iters", [0, 1, 4])
def test_serial_if_nesting_numeric(iters):
    rng = np.random.default_rng(3)
    x = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    thr = np.linspace(-1.5, 1.5, K_MAX).astype(np.float32)
    for flag in (True, False):
        got_y, got_xb = _run_serial(x, thr, iters, flag)
        want_y, want_xb = _gold_serial(x, thr, iters, flag)
        tag = f"iters={iters} flag={flag}"
        for row in range(SERIAL_ROWS):
            _check(got_y[row], want_y[row], f"{tag} row {row}")
        _check(got_xb, want_xb, f"{tag} fixed condition source")


# ---------------------------------------------------------------------------
# Kernel 3: E = LANES + 1 tail, multiple units, sentinel outside E
# ---------------------------------------------------------------------------

TAIL_E, TAIL_LANES = 65, 64
TAIL_P = 128
T_ALL_FALSE, T_INTERLEAVED, T_PLAIN = 0, 1, 2
TAIL_ROWS = 3


def _build_tail():
    @T.prim_func
    def main(
        A: T.Tensor((TAIL_P,), "float32"),
        YINIT: T.Tensor((TAIL_ROWS, TAIL_P), "float32"),
        Y: T.Tensor((TAIL_ROWS, TAIL_P), "float32"),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((TAIL_P,), "float32")
            y_ub = T.alloc_shared((TAIL_ROWS, TAIL_P), "float32")
            T.copy(A, a_ub)
            T.copy(YINIT, y_ub)
            with T.SimdVF(lanes=TAIL_LANES):
                # All-false condition with an else: the tail chunk must write
                # only the last valid element.
                for i in T.Parallel(TAIL_E):
                    if a_ub[i] > T.float32(1000.0):
                        y_ub[T_ALL_FALSE, i] = T.float32(1.0)
                    else:
                        y_ub[T_ALL_FALSE, i] = T.float32(2.0)
                for i in T.Parallel(TAIL_E):
                    if a_ub[i] > T.float32(0.0):
                        y_ub[T_INTERLEAVED, i] = T.float32(3.0)
                    else:
                        y_ub[T_INTERLEAVED, i] = T.float32(4.0)
                for i in T.Parallel(TAIL_E):
                    y_ub[T_PLAIN, i] = a_ub[i] * T.float32(2.0)
            T.copy(y_ub, Y)

    return main


def _run_tail():
    rng = np.random.default_rng(4)
    a = rng.uniform(-2.0, 2.0, TAIL_P).astype(np.float32)
    a[TAIL_E:] = np.float32(9999.0)  # tail padding is a legal full read range
    yinit = np.full((TAIL_ROWS, TAIL_P), SENTINEL, dtype=np.float32)
    kernel = _compile_builder(_build_tail)
    y = np.zeros((TAIL_ROWS, TAIL_P), dtype=np.float32)
    dev_y = _tensor(y)
    kernel(_tensor(a), _tensor(yinit), dev_y)
    return a, dev_y.cpu().numpy()


@requires_npu
def test_tail_all_false_else_writes_only_the_last_valid_element():
    a, got = _run_tail()
    want = np.full((TAIL_ROWS, TAIL_P), SENTINEL, dtype=np.float32)
    want[T_ALL_FALSE, :TAIL_E] = 2.0
    want[T_INTERLEAVED, :TAIL_E] = np.where(a[:TAIL_E] > 0, 3.0, 4.0)
    want[T_PLAIN, :TAIL_E] = a[:TAIL_E] * np.float32(2.0)
    for row in range(TAIL_ROWS):
        _check(got[row], want[row], f"tail row {row}")
    assert got[T_ALL_FALSE, TAIL_E] == SENTINEL, "the tail sentinel past E must stay untouched"
    assert got[T_ALL_FALSE, TAIL_E - 1] == np.float32(2.0), "the last valid element must be written"


# ---------------------------------------------------------------------------
# Kernel 4: 2D multi-row unit with a non-divisible selected extent
# ---------------------------------------------------------------------------

M2, N2, LANES2 = 4, 150, 128
P2 = 256


def _build_2d():
    @T.prim_func
    def main(
        A: T.Tensor((M2, P2), "float32"),
        YINIT: T.Tensor((M2, P2), "float32"),
        Y1: T.Tensor((M2, P2), "float32"),
        Y2: T.Tensor((M2, P2), "float32"),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((M2, P2), "float32")
            y1_ub = T.alloc_shared((M2, P2), "float32")
            y2_ub = T.alloc_shared((M2, P2), "float32")
            T.copy(A, a_ub)
            T.copy(YINIT, y1_ub)
            T.copy(YINIT, y2_ub)
            with T.SimdVF(lanes=LANES2), T.Parallel(M2, N2) as (i, j):
                t = a_ub[i, j]
                if t > T.float32(0.0):
                    y1_ub[i, j] = t
                else:
                    y1_ub[i, j] = -t
                y2_ub[i, j] = t + T.float32(1.0)
            T.copy(y1_ub, Y1)
            T.copy(y2_ub, Y2)

    return main


@requires_npu
def test_2d_multrow_conditional_and_restored_mask_numeric():
    rng = np.random.default_rng(5)
    a = rng.uniform(-2.0, 2.0, (M2, P2)).astype(np.float32)
    a[:, N2:] = np.float32(9999.0)  # legal full read range for the padded tail
    yinit = np.full((M2, P2), SENTINEL, dtype=np.float32)
    kernel = _compile_builder(_build_2d)
    y1 = np.zeros((M2, P2), dtype=np.float32)
    y2 = np.zeros((M2, P2), dtype=np.float32)
    dev_y1, dev_y2 = _tensor(y1), _tensor(y2)
    kernel(_tensor(a), _tensor(yinit), dev_y1, dev_y2)
    got1 = dev_y1.cpu().numpy()
    got2 = dev_y2.cpu().numpy()

    want1 = yinit.copy()
    want2 = yinit.copy()
    want1[:, :N2] = np.abs(a[:, :N2])
    want2[:, :N2] = a[:, :N2] + np.float32(1.0)
    _check(got1, want1, "2d masked conditional")
    _check(got2, want2, "2d write after the If")
    assert np.all(got1[:, N2:] == SENTINEL), "the per-row tail sentinel must stay untouched"


# ---------------------------------------------------------------------------
# Kernel 5: extent shorter than one VL
# ---------------------------------------------------------------------------

SHORT_E, SHORT_LANES = 32, 64


def _build_short():
    @T.prim_func
    def main(
        A: T.Tensor((SHORT_LANES,), "float32"),
        YINIT: T.Tensor((SHORT_LANES,), "float32"),
        Y: T.Tensor((SHORT_LANES,), "float32"),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((SHORT_LANES,), "float32")
            y_ub = T.alloc_shared((SHORT_LANES,), "float32")
            T.copy(A, a_ub)
            T.copy(YINIT, y_ub)
            with T.SimdVF(lanes=SHORT_LANES):
                for i in T.Parallel(SHORT_E):
                    if a_ub[i] > T.float32(0.0):
                        y_ub[i] = T.float32(3.0)
                    else:
                        y_ub[i] = T.float32(4.0)
            T.copy(y_ub, Y)

    return main


@requires_npu
def test_extent_shorter_than_vl_keeps_tail_sentinel_numeric():
    rng = np.random.default_rng(7)
    a = rng.uniform(-2.0, 2.0, SHORT_LANES).astype(np.float32)
    yinit = np.full(SHORT_LANES, SENTINEL, dtype=np.float32)
    kernel = _compile_builder(_build_short)
    dev_y = _tensor(np.zeros(SHORT_LANES, dtype=np.float32))
    kernel(_tensor(a), _tensor(yinit), dev_y)
    got = dev_y.cpu().numpy()
    want = yinit.copy()
    want[:SHORT_E] = np.where(a[:SHORT_E] > 0, np.float32(3.0), np.float32(4.0))
    _check(got, want, "extent shorter than VL")
    assert np.all(got[SHORT_E:] == SENTINEL), "inactive lanes outside E must not be written"


# ---------------------------------------------------------------------------
# Kernel 6: VL=256 branch mask with a short tail
# ---------------------------------------------------------------------------

VL256, E256, P256 = 256, 257, 512


def _build_vl256():
    @T.prim_func
    def main(
        A: T.Tensor((P256,), "float32"),
        YINIT: T.Tensor((P256,), "float32"),
        Y: T.Tensor((P256,), "float32"),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((P256,), "float32")
            y_ub = T.alloc_shared((P256,), "float32")
            T.copy(A, a_ub)
            T.copy(YINIT, y_ub)
            with T.SimdVF(lanes=VL256):
                for i in T.Parallel(E256):
                    if a_ub[i] > T.float32(0.0):
                        y_ub[i] = T.float32(3.0)
                    else:
                        y_ub[i] = T.float32(4.0)
            T.copy(y_ub, Y)

    return main


@requires_npu
def test_vl256_branch_mask_and_tail_sentinel_numeric():
    rng = np.random.default_rng(6)
    a = rng.uniform(-2.0, 2.0, P256).astype(np.float32)
    a[E256:] = np.float32(9999.0)  # padded full-width load remains legal
    yinit = np.full(P256, SENTINEL, dtype=np.float32)
    kernel = _compile_builder(_build_vl256)
    dev_y = _tensor(np.zeros(P256, dtype=np.float32))
    kernel(_tensor(a), _tensor(yinit), dev_y)
    got = dev_y.cpu().numpy()
    want = yinit.copy()
    want[:E256] = np.where(a[:E256] > 0, np.float32(3.0), np.float32(4.0))
    _check(got, want, "VL=256 branch mask and tail")
    assert got[E256] == SENTINEL, "the first tail sentinel must remain unchanged"


# ---------------------------------------------------------------------------
# Kernel 7: branch masks shared by stores with different element widths
# ---------------------------------------------------------------------------

MIXED_E, MIXED_LANES, MIXED_P = 150, 128, 256


class _PTOASMaskGranularityConflict(RuntimeError):
    """The compile-time b16/b32 conflict tracked by PTOAS issue #1766."""


def _build_mixed_width_stores():
    @T.prim_func
    def main(
        A: T.Tensor((MIXED_P,), "float32"),
        B: T.Tensor((MIXED_P,), "float16"),
        INIT16: T.Tensor((MIXED_P,), "float16"),
        INIT8: T.Tensor((MIXED_P,), "int8"),
        INIT32: T.Tensor((MIXED_P,), "float32"),
        Y16: T.Tensor((MIXED_P,), "float16"),
        Y8: T.Tensor((MIXED_P,), "int8"),
        Y32: T.Tensor((MIXED_P,), "float32"),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((MIXED_P,), "float32")
            b = T.alloc_shared((MIXED_P,), "float16")
            y16 = T.alloc_shared((MIXED_P,), "float16")
            y8 = T.alloc_shared((MIXED_P,), "int8")
            y32 = T.alloc_shared((MIXED_P,), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.copy(INIT16, y16)
            T.copy(INIT8, y8)
            T.copy(INIT32, y32)
            with T.SimdVF(lanes=MIXED_LANES):
                for i in T.Parallel(MIXED_E):
                    if a[i] > T.float32(0.0):
                        y16[i] = T.float16(3.0)
                        y8[i] = T.int8(5)
                    else:
                        y16[i] = T.float16(4.0)
                    if b[i] > T.float16(0.0):
                        y32[i] = T.float32(6.0)
                    else:
                        y32[i] = T.float32(7.0)
            T.copy(y16, Y16)
            T.copy(y8, Y8)
            T.copy(y32, Y32)

    return main


@requires_npu
@pytest.mark.xfail(
    raises=_PTOASMaskGranularityConflict,
    strict=True,
    reason="PTOAS shared-mask granularity: https://github.com/hw-native-sys/PTOAS/issues/1766; remove when fixed",
)
def test_mixed_width_branch_stores_keep_inactive_and_tail_lanes():
    # Different lane patterns expose incorrect B8/B16/B32 predicate conversion,
    # including both halves of a logical VL128 and the second chunk's tail.
    indices = np.arange(MIXED_P)
    a = np.where(indices % 3 == 0, 1.0, -1.0).astype(np.float32)
    b = np.where(indices % 5 < 2, 1.0, -1.0).astype(np.float16)
    initial = [np.full(MIXED_P, -5, dtype=dtype) for dtype in (np.float16, np.int8, np.float32)]
    outputs = [_tensor(np.zeros_like(values)) for values in initial]
    try:
        kernel = _compile_builder(_build_mixed_width_stores)
    except RuntimeError as error:
        # Only the known compiler diagnostic is expected. Other compilation
        # errors and all execution/numeric failures must still fail this test.
        diagnostics = re.findall(r"(?m)^.*\berror: ([^\n]+)$", str(error))
        if diagnostics and all(
            re.fullmatch(r"VMI-LAYOUT-CONTRACT: conflicting mask granularities (?:b16 and b32|b32 and b16)", diagnostic)
            for diagnostic in diagnostics
        ):
            raise _PTOASMaskGranularityConflict(str(error)) from error
        raise
    kernel(_tensor(a), _tensor(b), *[_tensor(values) for values in initial], *outputs)
    expected = [values.copy() for values in initial]
    expected[0][:MIXED_E] = np.where(a[:MIXED_E] > 0, 3, 4)
    expected[1][:MIXED_E] = np.where(a[:MIXED_E] > 0, 5, -5)
    expected[2][:MIXED_E] = np.where(b[:MIXED_E] > 0, 6, 7)
    for output, want in zip(outputs, expected):
        np.testing.assert_array_equal(output.cpu().numpy(), want)
