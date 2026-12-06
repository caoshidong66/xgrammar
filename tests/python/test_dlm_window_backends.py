"""Cross-platform tests verifying AR isolation and lazy loading for xgrammar.dlm."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import pytest

if find_spec("xgrammar.dlm") is None:
    pytest.skip("xgrammar was built without DLM", allow_module_level=True)

from xgrammar.dlm.window_backends import resolve


def test_window_backends_resolve_returns_none_for_ar_models():
    assert resolve("sglang", "llama") is None
    assert resolve("vllm", "qwen2") is None
    assert resolve("unknown_engine", "llada2_moe") is None


@pytest.mark.parametrize(
    ("engine", "model_type", "entry_point"),
    [
        ("sglang", "llada2_moe", "create_grammar_manager_backend"),
        ("vllm", "diffusion_gemma", "create_window_backend"),
    ],
)
def test_window_backends_resolve_supported_models(engine, model_type, entry_point):
    provider = resolve(engine, model_type)
    assert provider.__name__ == f"xgrammar.dlm.adapters.{engine}.window"
    assert callable(getattr(provider, entry_point))


def test_ar_import_and_unsupported_lookup_keep_the_runtime_lazy():
    code = (
        "import sys, xgrammar\n"
        "assert 'xgrammar.dlm' not in sys.modules\n"
        "from xgrammar.dlm.window_backends import resolve\n"
        "assert resolve('sglang', 'qwen2') is None and resolve('vllm', 'llama') is None\n"
        "assert 'xgrammar.dlm.compiler' not in sys.modules\n"
        "assert 'xgrammar.dlm._cuda' not in sys.modules\n"
        "assert 'xgrammar.dlm.adapters' not in sys.modules\n"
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
    assert params_lib.is_file()

    mod = stack_program._module()
    schema = '{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}'
    public_ast, lowered = mod["fixed_schema"](schema, 4)
    assert isinstance(public_ast, str) and len(public_ast) > 0
    assert len(lowered) == 6

    from xgrammar.dlm._impl.stack_compiler.native_v3 import _bindings

    assert _bindings.library is not None


@pytest.mark.thread_unsafe
def test_prewarm_lookup_survives_toolchain_removal(monkeypatch):
    import torch

    from xgrammar.dlm import _cuda_build

    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "9.0")
    monkeypatch.setenv("CUDA_HOME", "/builder/toolkit")
    monkeypatch.setenv("CXX", "/builder/g++")
    key = _cuda_build._cache_key()
    monkeypatch.delenv("CUDA_HOME")
    monkeypatch.delenv("CXX")
    assert _cuda_build._cache_key() == key
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.0")
    assert _cuda_build._cache_key() != key


@pytest.mark.thread_unsafe
def test_headless_prewarm_requires_a_target(monkeypatch):
    import torch

    from xgrammar.dlm import _cuda_build

    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="TORCH_CUDA_ARCH_LIST"):
        _cuda_build._cache_key()


def test_schema_and_ebnf_cross_the_native_boundary_in_both_directions():
    import torch

    import xgrammar as xgr
    from xgrammar.dlm import GrammarCompiler

    vocab = [bytes([i]) for i in range(128)] + [b"<eos>", b'{"a":1}', b'{"a":2}']
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[128])
    compiler = GrammarCompiler(info, horizon=2)
    try:
        schema = {
            "type": "object",
            "properties": {"a": {"const": 1}},
            "required": ["a"],
            "additionalProperties": False,
        }
        fixed = compiler.compile_json_schema(schema)
        ar_compiler = xgr.GrammarCompiler(info, max_threads=1)
        matcher = xgr.GrammarMatcher(ar_compiler.compile_grammar(fixed.grammar))
        assert not matcher.accept_token(130)
        assert matcher.accept_token(129) and matcher.accept_token(128) and matcher.is_terminated()
        original = xgr.Grammar.from_ebnf('root ::= "a"')
        for grammar, expected in ((fixed, 129), (compiler.compile_grammar(original), ord("a"))):
            dec = grammar.new_decoder()
            try:
                dec.prepare_block(2, require_complete=True)
                scores = torch.zeros((2, len(vocab)))
                scores[0, 130] = 100.0
                tokens = dec.solve(scores).tolist()
                assert tokens == [expected, 128]
                dec.commit(tokens)
                assert dec.complete
            finally:
                dec.close()
    finally:
        compiler.close()
