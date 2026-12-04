"""Cross-platform tests verifying AR isolation and lazy loading for xgrammar.dlm."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from xgrammar import window_backends


def test_window_backends_resolve_returns_none_for_ar_models():
    assert window_backends.resolve("sglang", "llama") is None
    assert window_backends.resolve("vllm", "qwen2") is None
    assert window_backends.resolve("unknown_engine", "llada2_moe") is None


def test_import_xgrammar_and_ar_resolve_do_not_load_dlm():
    code = (
        "import sys, xgrammar\n"
        "from xgrammar import window_backends\n"
        "assert window_backends.resolve('sglang', 'qwen2') is None\n"
        "assert window_backends.resolve('vllm', 'llama') is None\n"
        "assert 'xgrammar.dlm' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_dlm_namespace_lazy_imports():
    code = (
        "import sys\n"
        "import xgrammar.dlm as dlm\n"
        "assert 'GrammarCompiler' in dlm.__all__\n"
        "assert 'BlockDecoder' in dlm.__all__\n"
        "assert 'xgrammar.dlm.compiler' not in sys.modules\n"
        "assert 'xgrammar.dlm._cuda' not in sys.modules\n"
        "try:\n"
        "    _ = dlm._nonexistent_export\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected AttributeError for unknown attribute')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.thread_unsafe
def test_missing_parameters_native_extension_reports_build_hint():
    from xgrammar.dlm.xgrammar_ext import stack_program

    stack_program._module.cache_clear()
    try:
        with patch.object(Path, "exists", return_value=False):
            with pytest.raises(RuntimeError, match="XGRAMMAR_BUILD_DLM=1"):
                stack_program._module()
    finally:
        stack_program._module.cache_clear()


def test_dlm_native_extensions_smoke_when_built():
    from xgrammar.dlm.xgrammar_ext import stack_program

    params_lib = Path(stack_program.__file__).with_name("_parameters.so")
    if not params_lib.exists():
        pytest.skip("DLM native extensions not built (XGRAMMAR_BUILD_DLM=OFF)")

    mod = stack_program._module()
    schema = '{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}'
    public_ast, lowered = mod["fixed_schema"](schema, 4)
    assert isinstance(public_ast, str) and len(public_ast) > 0
    assert len(lowered) == 6

    from xgrammar.dlm._impl.stack_compiler.native_v3 import _bindings

    assert _bindings.library is not None
