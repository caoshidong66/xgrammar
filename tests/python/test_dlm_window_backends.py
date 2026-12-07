"""Cross-platform tests verifying AR isolation and lazy loading for xgrammar.dlm."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

if find_spec("xgrammar.dlm") is None:
    pytest.skip("xgrammar was built without DLM", allow_module_level=True)

from xgrammar.dlm._native_library import has_native_extensions, library_dirs
from xgrammar.dlm.window_backends import resolve

_requires_dlm_native = pytest.mark.skipif(
    not has_native_extensions(),
    reason="xgrammar editable checkout was built without XGRAMMAR_BUILD_DLM=ON",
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
    assert provider.__name__ == f"xgrammar.dlm.adapters.{engine}.window"
    assert callable(getattr(provider, entry_point))


@pytest.mark.thread_unsafe
def test_unbuilt_editable_checkout_resolves_to_none():
    with patch("xgrammar.dlm._native_library.has_native_extensions", return_value=False):
        assert resolve("sglang", "llada2_moe") is None
        assert resolve("vllm", "diffusion_gemma") is None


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


@_requires_dlm_native
def test_dlm_native_extensions_smoke_when_built():
    from xgrammar.dlm.xgrammar_ext import stack_program

    assert any(
        (d / "_parameters.so").is_file()
        for d in library_dirs(stack_program.__package__, stack_program.__file__)
    )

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
