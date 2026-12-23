"""Lower PTODSL kernels to MLIR text.

Usage: python <tilelang>/contrib/ptodsl_compile.py <src.ptodsl.py> <kernel-names.json> <out.pto>

Also runnable as ``python -m tilelang.contrib.ptodsl_compile``.
"""

import importlib.util
import json
import pathlib
import sys
import traceback
import types

# A script run puts this file's directory (tilelang/contrib) first on sys.path,
# where the contrib/ptodsl would shadow the ``ptodsl`` package imported by the generated source.
# Drop it again so module resolution still finds the real ``ptodsl`` package;
# with ``-m`` sys.path is already clean and the guard is a no-op.
_script_dir = str(pathlib.Path(__file__).resolve().parent)
if sys.path and sys.path[0] == _script_dir:
    sys.path.pop(0)

src_path = pathlib.Path(sys.argv[1])
kernel_names = json.loads(sys.argv[2])
out_path = pathlib.Path(sys.argv[3])
module_name = "_tilelang_ptodsl_compile"

# The generated source runs ``from ptodsl import pto`` and ``import tilelang.contrib.ptodsl as tl``.
# ``tilelang.contrib.ptodsl`` depends on ptodsl only.
# Preload ``tilelang`` and ``tilelang.contrib`` with ``__path__`` only, no ``__init__`` so that
# import skips ``tilelang/__init__.py`` and its torch/tvm import chain (which is time-consuming).
# Already-imported state (``-m``) is left untouched.
_tilelang_spec = importlib.util.find_spec("tilelang")
if "tilelang" not in sys.modules and _tilelang_spec is not None:
    _tilelang_root = pathlib.Path(_tilelang_spec.submodule_search_locations[0])
    _tilelang_pkg = types.ModuleType("tilelang")
    _tilelang_pkg.__path__ = [str(_tilelang_root)]
    _tilelang_contrib = types.ModuleType("tilelang.contrib")
    _tilelang_contrib.__path__ = [str(_tilelang_root / "contrib")]
    sys.modules["tilelang"] = _tilelang_pkg
    sys.modules["tilelang.contrib"] = _tilelang_contrib

try:
    spec = importlib.util.spec_from_file_location(module_name, src_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
except Exception:
    traceback.print_exc()
    sys.exit(2)


def _has_cross_iteration_copy(op, in_vf=False):
    """Find VF loops yielding the induction variable or another carry unchanged.

    Bisheng loop unrotation can replace these values with the next iteration's
    values, even clobbering the initial value when the loop does not execute.
    Inspect SSA uses, since both PTODSL and the user can introduce temporaries.
    """
    in_vf = in_vf or op.name == "pto.vecscope"
    if in_vf and op.name in ("scf.for", "scf.while") and len(op.results):
        is_for = op.name == "scf.for"
        body = op.regions[0 if is_for else 1].blocks[0]  # for body or while after-region
        args = list(body.arguments)
        carried = args[1:] if is_for else args  # induction variable precedes iter_args
        for dest, value in zip(carried, list(body.operations)[-1].operands):
            while getattr(value.owner, "name", None) == "builtin.unrealized_conversion_cast" and len(value.owner.operands) == 1:
                value = value.owner.operands[0]
            if value in args and value != dest:
                return True
    return any(
        _has_cross_iteration_copy(child.operation, in_vf) for region in op.regions for block in region.blocks for child in block.operations
    )


try:
    kernels = []
    for kernel_name in kernel_names:
        kernel = getattr(module, kernel_name)
        if not callable(getattr(kernel, "build", None)) or not callable(getattr(kernel, "compile", None)):
            raise TypeError(f"PTODSL entry `{kernel_name}` is not a compilable PTO kernel handle")
        kernels.append(kernel)

    if len(kernels) == 1:
        artifact = kernels[0].compile()
        pto_text = artifact.mlir_text()
        mlir_module = artifact.mlir_module() if "scf.for" in pto_text or "scf.while" in pto_text else None
    else:
        from ptodsl import pto

        merge_jit_modules = getattr(pto, "merge_jit_modules", None)
        if not callable(merge_jit_modules):
            raise RuntimeError("PTO multi-kernel JIT requires ptodsl.pto.merge_jit_modules from ptoas-vmi 0.1.4 or newer")
        mlir_module = merge_jit_modules(*kernels)
        pto_text = str(mlir_module)
    if mlir_module is not None and _has_cross_iteration_copy(mlir_module.operation):
        print("tilelang.pto.cross_iteration_copy")
    out_path.write_text(pto_text, encoding="utf-8")
except Exception:
    traceback.print_exc()
    sys.exit(3)
