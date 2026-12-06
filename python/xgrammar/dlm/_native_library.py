"""Find CMake outputs installed alongside regular or editable Python sources."""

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
