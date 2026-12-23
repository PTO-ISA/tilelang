"""Pass-boundary capture for the automatic PTO Parallel tests."""

from contextlib import contextmanager
from unittest.mock import patch

import tvm
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.target import normalize_pto_target
from tilelang.engine.lower import lower


@contextmanager
def capture_parallel_stages():
    captured = {}

    def wrap(factory, before, after):
        def make_pass():
            transform = factory()

            def run(mod):
                captured[before] = mod
                result = transform(mod)
                captured[after] = result
                return result

            return run

        return make_pass

    verify = wrap(ascend_transform.VerifyParallelToPTO, "verify_input", "verify_output")
    vectorize = wrap(ascend_transform.VectorizeParallelToPTO, "vectorize_input", "vectorize")
    with patch.object(ascend_transform, "VerifyParallelToPTO", verify), patch.object(ascend_transform, "VectorizeParallelToPTO", vectorize):
        yield captured


def lower_capture(func, *, expect_error=False, pass_configs=None):
    target = normalize_pto_target("pto")
    with capture_parallel_stages() as captured:
        try:
            with target, tvm.transform.PassContext(config=pass_configs or {}):
                lower(func, target=target)
        except Exception as error:
            if not expect_error:
                raise
            return captured, error
    return captured, None


def compile_loop_overwrite(kernel, *, out_idx=-1, fixed_subscript=False):
    """Allow only the known PTODSL live-out diagnostics, never a numerical mismatch."""
    import pytest
    import tilelang

    try:
        return tilelang.compile(kernel, target="pto", out_idx=out_idx)
    except RuntimeError as exc:
        prefix = "PTODSLAstRewriteError: ast_rewrite=True runtime "
        if fixed_subscript:
            for reason in (
                "for-loops cannot expose last-iteration-only static subscript values yet",
                "while does not support static subscript carries yet",
            ):
                if prefix + reason in str(exc):
                    pytest.xfail(reason)
        if prefix + "for-loops cannot expose last-iteration-only values yet" in str(exc):
            pytest.xfail("PTODSL lacks runtime loop live-out support (hw-native-sys/PTOAS#1862)")
        raise
