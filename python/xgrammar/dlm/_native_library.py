"""Find CMake outputs installed alongside regular or editable Python sources."""

import os
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


def library_dirs(package, module_file):
    local = Path(module_file).parent
    yield local
    try:
        installed = Path(distribution("xgrammar").locate_file(package.replace(".", "/")))
    except PackageNotFoundError:
        return
    if installed != local:
        yield installed


def has_native_extensions():
    """Return True only when both CMake-built DLM native libraries are present."""
    dlm_root = Path(__file__).parent
    params_anchor = dlm_root / "xgrammar_ext" / "stack_program.py"
    if not any(
        (d / "_parameters.so").is_file()
        for d in library_dirs("xgrammar.dlm.xgrammar_ext", params_anchor)
    ):
        return False
    if os.environ.get("NS_NATIVE_LIBRARY"):
        return True
    stack_anchor = dlm_root / "_impl" / "stack_compiler" / "native_v3" / "_bindings.py"
    for directory in library_dirs("xgrammar.dlm._impl.stack_compiler.native_v3", stack_anchor):
        if (directory / "libstack_native.so").is_file():
            return True
        if any(directory.glob("_stack_native*.so")) or any(directory.glob("_stack_native*.pyd")):
            return True
    return False
