"""Find CMake outputs installed alongside regular or editable Python sources."""

import ctypes as C
import os
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

_BUILD_HINT = (
    "Build xgrammar from source with -Ccmake.define.XGRAMMAR_BUILD_DLM=ON "
    "(or XGRAMMAR_BUILD_DLM=1)."
)
_DLM_ROOT = Path(__file__).parent
_PARAMETERS_PACKAGE = "xgrammar.dlm.xgrammar_ext"
_PARAMETERS_ANCHOR = _DLM_ROOT / "xgrammar_ext" / "stack_program.py"
_STACK_PACKAGE = "xgrammar.dlm._impl.stack_compiler.native_v3"
_STACK_ANCHOR = _DLM_ROOT / "_impl" / "stack_compiler" / "native_v3" / "_bindings.py"


def library_dirs(package, module_file):
    local = Path(module_file).parent
    yield local
    try:
        installed = Path(distribution("xgrammar").locate_file(package.replace(".", "/")))
    except PackageNotFoundError:
        return
    if installed != local:
        yield installed


def _is_explicit_path(spec):
    return (
        "/" in spec
        or os.sep in spec
        or (os.altsep is not None and os.altsep in spec)
        or spec.startswith("~")
    )


def _search_library_env_dirs(soname):
    if sys.platform == "win32":
        var_names = ("PATH",)
    elif sys.platform == "darwin":
        var_names = ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "LD_LIBRARY_PATH")
    else:
        var_names = ("LD_LIBRARY_PATH",)
    for var in var_names:
        for entry in os.environ.get(var, "").split(os.pathsep):
            if not entry:
                continue
            candidate = Path(entry).expanduser() / soname
            if candidate.is_file():
                return Path(os.path.abspath(candidate))
    return None


def find_parameters_library():
    """Return the resolved _parameters.so Path, or None if not built."""
    for directory in library_dirs(_PARAMETERS_PACKAGE, _PARAMETERS_ANCHOR):
        candidate = directory / "_parameters.so"
        if candidate.is_file():
            return Path(os.path.abspath(candidate))
    return None


def require_parameters_library():
    """Return the resolved _parameters.so Path, or raise an actionable RuntimeError."""
    found = find_parameters_library()
    if found is not None:
        return found
    searched = ", ".join(
        str(d / "_parameters.so") for d in library_dirs(_PARAMETERS_PACKAGE, _PARAMETERS_ANCHOR)
    )
    raise RuntimeError(
        f"XGrammar DLM native extension not found (searched: {searched}). {_BUILD_HINT}"
    )


def find_stack_library():
    """Return the resolved stack native library Path/soname, or None if missing/invalid."""
    env_library = os.environ.get("NS_NATIVE_LIBRARY")
    if env_library is not None:
        if not env_library:
            return None
        if _is_explicit_path(env_library):
            # Convert relative paths such as ./libfoo.so to absolute paths so
            # Path->str never strips a leading "./" before dlopen on Linux.
            candidate = Path(os.path.abspath(Path(env_library).expanduser()))
            return candidate if candidate.is_file() else None
        env_match = _search_library_env_dirs(env_library)
        if env_match is not None:
            return env_match
        try:
            C.CDLL(env_library)
        except OSError:
            return None
        return env_library

    dirs = tuple(library_dirs(_STACK_PACKAGE, _STACK_ANCHOR))
    # Prefer modern CMake outputs across all directories before falling back to
    # legacy libstack_native.so so a stale file in the source tree cannot win.
    for directory in dirs:
        for pattern in ("_stack_native*.so", "_stack_native*.pyd"):
            for binary in sorted(directory.glob(pattern)):
                if binary.is_file():
                    return Path(os.path.abspath(binary))
    for directory in dirs:
        legacy = directory / "libstack_native.so"
        if legacy.is_file():
            return Path(os.path.abspath(legacy))
    return None


def require_stack_library():
    """Return the resolved stack native library Path/soname, or raise RuntimeError."""
    env_library = os.environ.get("NS_NATIVE_LIBRARY")
    if env_library is not None:
        if not env_library:
            raise RuntimeError("NS_NATIVE_LIBRARY is set to an empty string.")
        if _is_explicit_path(env_library):
            candidate = Path(os.path.abspath(Path(env_library).expanduser()))
            if not candidate.is_file():
                raise RuntimeError(
                    f"NS_NATIVE_LIBRARY points to a missing or non-file path: {env_library!r} "
                    f"(resolved: {candidate})."
                )
            return candidate
        env_match = _search_library_env_dirs(env_library)
        if env_match is not None:
            return env_match
        try:
            C.CDLL(env_library)
        except OSError as exc:
            raise RuntimeError(
                f"NS_NATIVE_LIBRARY could not locate or load {env_library!r}: {exc}"
            ) from exc
        return env_library

    found = find_stack_library()
    if found is not None:
        return found
    searched = ", ".join(str(d) for d in library_dirs(_STACK_PACKAGE, _STACK_ANCHOR))
    raise RuntimeError(
        f"XGrammar DLM native stack library not found (searched: {searched}). {_BUILD_HINT}"
    )


def has_native_extensions():
    """Return True only when both DLM native libraries resolve to loadable targets."""
    return find_parameters_library() is not None and find_stack_library() is not None


def is_dlm_distribution_installed():
    """Return True when the installed xgrammar distribution recorded DLM files (DLM=ON build)."""
    try:
        dist = distribution("xgrammar")
    except PackageNotFoundError:
        return False
    files = dist.files or ()
    if any(str(f).replace("\\", "/").startswith("xgrammar/dlm/") for f in files):
        return True
    installed_dlm = Path(dist.locate_file("xgrammar/dlm"))
    return installed_dlm != _DLM_ROOT and installed_dlm.is_dir()
