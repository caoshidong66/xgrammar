"""Load and bind the DLM stack library on its first native operation."""

import ctypes as C
import os
from pathlib import Path

from ...._native_library import library_dirs

_native_dir = Path(__file__).parent
_installed = (
    binary
    for directory in library_dirs(__package__, __file__)
    for pattern in ("_stack_native*.so", "_stack_native*.pyd")
    for binary in sorted(directory.glob(pattern))
)
_env_library = os.environ.get("NS_NATIVE_LIBRARY")
_default_library = next(_installed, _native_dir / "libstack_native.so")
if _env_library is None and not _default_library.exists():
    raise RuntimeError(
        f"XGrammar DLM native stack library not found at {_default_library}. "
        "Build xgrammar from source with -Ccmake.define.XGRAMMAR_BUILD_DLM=ON "
        "(or XGRAMMAR_BUILD_DLM=1)."
    )
library = C.CDLL(_env_library if _env_library is not None else str(_default_library))
P, U, Z = C.c_void_p, C.c_uint32, C.c_size_t
SIGNATURES = {
    "ns_error": (C.c_char_p, []),
    "ns_program": (P, [P, Z, C.c_int]),
    "ns_program_delete": (None, [P]),
    "ns_program_dump": (P, [P]),
    "ns_vocab": (P, [P, Z]),
    "ns_vocab_delete": (None, [P]),
    "ns_token_program": (P, [P, P]),
    "ns_token_load": (P, [P, P, P, Z]),
    "ns_token_dump": (P, [P]),
    "ns_productivity_error": (C.c_char_p, [P]),
    "ns_token_delete": (None, [P]),
    "ns_bind_tokens": (P, [P, P]),
    "ns_template_graph": (P, [P, U]),
    "ns_template_delete": (None, [P]),
    "ns_bind_templates": (P, [P, P]),
    "ns_prepare_head": (P, [P, P, P, P, U, C.c_int, U, U]),
    "ns_head_delete": (None, [P]),
    "ns_head_start": (U, [P]),
    "ns_head_request": (P, [P]),
    "ns_head_window": (P, [P]),
    "ns_packed_graph_compact": (P, [P, P, C.POINTER(U), Z]),
    "ns_adaptive_window": (P, [P, P, U, U, C.c_int, U, U]),
    "ns_packed_members": (P, [P, P, C.POINTER(C.c_int64), Z]),
    "ns_budget_window": (P, [P, P, U, U, U, U, U]),
    "ns_exact_partial_window": (P, [P, P, U, U, U, U]),
    "ns_token_target": (U, [P, P, U, U]),
    "ns_session": (P, [P, U]),
    "ns_session_delete": (None, [P]),
    "ns_start": (U, [P]),
    "ns_state_productive": (C.c_int, [P, U]),
    "ns_advance": (U, [P, U, P, Z]),
    "ns_window": (P, [P, P, U, U, C.c_int, U, U]),
    "ns_lazy_window": (P, [P, P, U, U, C.c_int, U, U]),
    "ns_window_admits_proposal": (C.c_int, [P, C.POINTER(U), Z, C.POINTER(U), Z]),
    "ns_window_delete": (None, [P]),
    "ns_blob_data": (P, [P]),
    "ns_blob_size": (Z, [P]),
    "ns_blob_delete": (None, [P]),
}
for name, (result, args) in SIGNATURES.items():
    f = getattr(library, name)
    f.restype, f.argtypes = result, args
