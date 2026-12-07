"""Cross-platform tests verifying AR isolation and lazy loading for xgrammar.dlm."""

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

if find_spec("xgrammar.dlm") is None:
    if os.environ.get("XGRAMMAR_BUILD_DLM", "").strip().upper() in ("1", "ON", "TRUE", "YES"):
        pytest.fail("XGRAMMAR_BUILD_DLM is enabled, but xgrammar.dlm was not installed")
    pytest.skip("xgrammar was built without DLM", allow_module_level=True)

from xgrammar.dlm._native_library import (
    find_parameters_library,
    find_stack_library,
    has_native_extensions,
    is_dlm_distribution_installed,
    require_parameters_library,
    require_stack_library,
)
from xgrammar.dlm.window_backends import resolve


def _dlm_build_expected():
    env = os.environ.get("XGRAMMAR_BUILD_DLM", "").strip().upper()
    if env in ("1", "ON", "TRUE", "YES"):
        return True
    if env in ("0", "OFF", "FALSE", "NO"):
        return False
    return (
        is_dlm_distribution_installed()
        or find_parameters_library() is not None
        or find_stack_library() is not None
    )


_requires_dlm_native = pytest.mark.skipif(
    not _dlm_build_expected(),
    reason="xgrammar editable checkout was built with XGRAMMAR_BUILD_DLM=OFF",
)


def test_window_backends_resolve_returns_none_for_ar_models():
    assert resolve("sglang", "llama") is None
    assert resolve("vllm", "qwen2") is None
    assert resolve("unknown_engine", "llada2_moe") is None


@pytest.mark.parametrize("observed", [False, True], ids=["vllm-0.28", "vllm-native-observations"])
def test_vllm_window_sampler_contract(observed):
    import torch

    from xgrammar.dlm.adapters.vllm.diffusion_gemma import DiffusionGemmaWindow

    canvas = torch.zeros((1, 3), dtype=torch.long)
    states = SimpleNamespace(
        canvas=canvas,
        argmax_canvas=canvas.clone(),
        step=torch.tensor([1]),
        is_encoder_phase=torch.tensor([False]),
        stability_threshold=2,
        max_denoising_steps=4,
    )
    sampler = SimpleNamespace(
        diffusion_states=states,
        canvas_length=3,
        vocab_size=4,
        req_states=SimpleNamespace(draft_tokens=canvas.clone()),
    )
    pending = {0: object()}
    if observed:
        sampler.discard_window_logprobs = lambda slot: pending.pop(slot, None)
    else:
        sampler._pending_logprobs = pending
    pieces = []
    tokenizer = Mock(pad_token_id=None, bos_token_id=None, unk_token_id=None)

    def encode(piece, **kwargs):
        pieces.append(piece)
        return [len(pieces) - 1]

    tokenizer.encode.side_effect = encode
    tokenizer.convert_ids_to_tokens.side_effect = pieces.__getitem__
    window = DiffusionGemmaWindow.from_sampler(tokenizer, sampler, "fast_map")
    window.discard_logprobs(0)
    assert not pending

    slots = torch.tensor([0])
    batch = SimpleNamespace(num_reqs=1, has_structured_output_reqs=False)
    with patch.object(window, "plan_tile") as plan_tile:
        window.plan(slots, batch, False if observed else -1)
        assert plan_tile.call_args.kwargs["can_defer_thought"]
        window.plan(slots, batch, True if observed else 0)
        assert not plan_tile.call_args.kwargs["can_defer_thought"]

    plan = Mock(slots=[0], mode="proposal", needs_proposal=True)
    tail = (slots, slots, torch.tensor([2]), canvas.clone(), slots.clone(), [2], [0])
    if observed:
        logits = torch.arange(8.0).reshape(2, 4)
        proposed, noise = canvas[:, :2], torch.tensor([[2, 3]])
        accepted = torch.tensor([[True, False]])
        window.publish(plan, logits, torch.tensor([2.0]), proposed, (noise, accepted), *tail)
        scores, log_probs, tokens, renoise, mask, denoise, converged = plan.finish.call_args.args[0]
        torch.testing.assert_close(scores, logits.reshape(1, 2, 4) / 2)
        torch.testing.assert_close(log_probs, scores.log_softmax(-1))
        assert tokens is proposed and renoise is noise and mask is accepted
        assert denoise.tolist() == [True] and converged.tolist() == [False]
        assert plan.finish.call_args.args[4].shape == (1, 2)
    else:
        scores = object()
        assert window.publish(plan, scores, *tail) is plan.finish.return_value
        assert plan.finish.call_args.args[0] is scores
        assert plan.finish.call_args.args[4] is canvas


@_requires_dlm_native
@pytest.mark.parametrize(
    ("engine", "model_type", "entry_point"),
    [
        ("sglang", "llada2_moe", "create_grammar_manager_backend"),
        ("vllm", "diffusion_gemma", "create_window_backend"),
    ],
)
def test_window_backends_resolve_supported_models(engine, model_type, entry_point):
    provider = resolve(engine, model_type)
    assert provider is not None
    assert provider.__name__ == f"xgrammar.dlm.adapters.{engine}.window"
    assert callable(getattr(provider, entry_point))


@pytest.mark.thread_unsafe
def test_unbuilt_editable_checkout_resolves_to_none():
    with patch("xgrammar.dlm._native_library.has_native_extensions", return_value=False):
        assert resolve("sglang", "llada2_moe") is None
        assert resolve("vllm", "diffusion_gemma") is None


@pytest.mark.thread_unsafe
def test_dlm_build_expected_never_skips_partial_or_recorded_dlm_install(monkeypatch):
    mod = sys.modules[__name__]
    monkeypatch.delenv("XGRAMMAR_BUILD_DLM", raising=False)

    monkeypatch.setattr(mod, "is_dlm_distribution_installed", lambda: True)
    monkeypatch.setattr(mod, "find_parameters_library", lambda: None)
    monkeypatch.setattr(mod, "find_stack_library", lambda: None)
    assert _dlm_build_expected() is True

    monkeypatch.setattr(mod, "is_dlm_distribution_installed", lambda: False)
    monkeypatch.setattr(mod, "find_parameters_library", lambda: Path("/tmp/_parameters.so"))
    assert _dlm_build_expected() is True

    monkeypatch.setattr(mod, "find_parameters_library", lambda: None)
    assert _dlm_build_expected() is False


@pytest.mark.thread_unsafe
def test_invalid_ns_native_library_is_rejected_by_resolve_and_loader(monkeypatch, tmp_path):
    missing = tmp_path / "missing_stack_native.so"
    monkeypatch.setenv("NS_NATIVE_LIBRARY", str(missing))
    assert find_stack_library() is None
    assert has_native_extensions() is False
    assert resolve("sglang", "llada2_moe") is None
    assert resolve("vllm", "diffusion_gemma") is None
    with pytest.raises(RuntimeError, match="NS_NATIVE_LIBRARY") as exc_info:
        require_stack_library()
    assert str(missing) in str(exc_info.value)

    monkeypatch.setenv("NS_NATIVE_LIBRARY", "nonexistent_xgr_dlm_soname_1954.so")
    assert find_stack_library() is None
    assert resolve("sglang", "llada2_moe") is None
    with pytest.raises(RuntimeError, match="nonexistent_xgr_dlm_soname_1954.so"):
        require_stack_library()


@pytest.mark.thread_unsafe
def test_relative_and_env_searched_ns_native_library_resolve_to_absolute_paths(
    monkeypatch, tmp_path
):
    import xgrammar.dlm._native_library as nl

    ext_dir = tmp_path / "ext"
    lib_dir = tmp_path / "libdir"
    cwd_dir = tmp_path / "workdir"
    for d in (ext_dir, lib_dir, cwd_dir):
        d.mkdir()
    params_file = ext_dir / "_parameters.so"
    rel_lib = cwd_dir / "librel_stack.so"
    ld_lib = lib_dir / "libenv_stack.so"
    for f in (params_file, rel_lib, ld_lib):
        f.write_bytes(b"stub")

    monkeypatch.setattr(nl, "library_dirs", lambda pkg, _f: (ext_dir,))

    # 1. Explicit relative "./librel_stack.so" must preserve "/" via absolute Path
    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("NS_NATIVE_LIBRARY", "./librel_stack.so")
    resolved_rel = find_stack_library()
    assert isinstance(resolved_rel, Path) and resolved_rel.is_absolute()
    assert resolved_rel == Path(os.path.abspath(rel_lib))
    assert require_stack_library() == resolved_rel
    assert resolve("sglang", "llada2_moe") is not None

    # 2. Bare library name found via LD_LIBRARY_PATH / DYLD_LIBRARY_PATH / PATH
    search_var = (
        "PATH"
        if sys.platform == "win32"
        else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
    )
    monkeypatch.setenv(search_var, str(lib_dir))
    monkeypatch.setenv("NS_NATIVE_LIBRARY", "libenv_stack.so")
    resolved_ld = find_stack_library()
    assert isinstance(resolved_ld, Path) and resolved_ld.is_absolute()
    assert resolved_ld == Path(os.path.abspath(ld_lib))
    assert require_stack_library() == resolved_ld
    assert resolve("sglang", "llada2_moe") is not None


@pytest.mark.thread_unsafe
def test_stack_library_prefers_modern_binary_over_stale_legacy_and_falls_back(
    monkeypatch, tmp_path
):
    import xgrammar.dlm._native_library as nl

    monkeypatch.delenv("NS_NATIVE_LIBRARY", raising=False)
    local_ext = tmp_path / "src" / "xgrammar_ext"
    local_stack = tmp_path / "src" / "native_v3"
    installed_ext = tmp_path / "platlib" / "xgrammar_ext"
    installed_stack = tmp_path / "platlib" / "native_v3"
    for d in (local_ext, local_stack, installed_ext, installed_stack):
        d.mkdir(parents=True)
    params_file = installed_ext / "_parameters.so"
    stale_local_legacy = local_stack / "libstack_native.so"
    modern_installed = installed_stack / "_stack_native.so"
    installed_legacy = installed_stack / "libstack_native.so"
    params_file.write_bytes(b"stub")
    stale_local_legacy.write_bytes(b"stale")
    modern_installed.write_bytes(b"modern")

    def fake_library_dirs(package, _module_file):
        if package == "xgrammar.dlm.xgrammar_ext":
            return (local_ext, installed_ext)
        return (local_stack, installed_stack)

    monkeypatch.setattr(nl, "library_dirs", fake_library_dirs)

    # Installed modern _stack_native.so must beat stale source-tree libstack_native.so
    assert find_parameters_library() == Path(os.path.abspath(params_file))
    assert require_parameters_library() == Path(os.path.abspath(params_file))
    assert find_stack_library() == Path(os.path.abspath(modern_installed))
    assert require_stack_library() == Path(os.path.abspath(modern_installed))
    assert has_native_extensions() is True
    assert resolve("sglang", "llada2_moe") is not None

    # When no modern _stack_native* exists anywhere, fallback finds installed libstack_native.so
    modern_installed.unlink()
    stale_local_legacy.unlink()
    installed_legacy.write_bytes(b"legacy")
    assert find_stack_library() == Path(os.path.abspath(installed_legacy))
    assert require_stack_library() == Path(os.path.abspath(installed_legacy))
    assert has_native_extensions() is True
    assert resolve("sglang", "llada2_moe") is not None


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
        with patch.object(Path, "is_file", return_value=False):
            with pytest.raises(RuntimeError, match="XGRAMMAR_BUILD_DLM=1"):
                stack_program._module()
    finally:
        stack_program._module.cache_clear()


@_requires_dlm_native
def test_dlm_native_extensions_smoke_when_built():
    from xgrammar.dlm.xgrammar_ext import stack_program

    assert find_parameters_library() is not None
    assert find_stack_library() is not None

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


@_requires_dlm_native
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
