"""Locate the shared and backend-specific C++ headers that kernels compile in."""

import hashlib
import re
from pathlib import Path

from tileops._utils.device import current_accelerator_type

__all__ = ["csrc_include", "csrc_path"]

_CSRC = Path(__file__).resolve().parent / "csrc"
_MUSA_CSRC = _CSRC.parent / "musa" / "csrc"


def csrc_path(name: str, *, backend: str | None = None) -> str:
    """Return the absolute path of ``name``, preferring a MUSA override on MUSA."""
    if backend is None:
        backend = current_accelerator_type()
    if backend == "musa" and (override := _MUSA_CSRC / name).is_file():
        return str(override)
    return str(_CSRC / name)


def _csrc_digest(paths: list[Path]) -> str:
    """Hash the name and content of ``names`` and of every csrc file they reach through
    quoted includes.

    A quoted include, the form one csrc header uses to pull in another, resolves against the
    including file's directory. Files outside the csrc directories and system headers are not
    followed.
    """
    quoted_include = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
    roots = (_CSRC.resolve(), _MUSA_CSRC.resolve())
    seen: set[Path] = set()
    pending = paths.copy()
    while pending:
        path = pending.pop().resolve()
        if (
            path in seen
            or not path.is_file()
            or not any(path.is_relative_to(root) for root in roots)
        ):
            continue
        seen.add(path)
        for target in quoted_include.findall(path.read_text(errors="replace")):
            pending.append(path.parent / target)
    digest = hashlib.sha256()
    for path in sorted(seen):
        digest.update(path.relative_to(_CSRC.parent).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def csrc_include(*names: str, backend: str | None = None) -> list[str]:
    """Return compiler flags that pre-include ``names`` for the selected backend.

    TileLang keys its caches on the flag strings, not the files they name, so the trailing
    ``-D`` define carries a hash of ``names`` and every csrc header they include: editing
    one of them changes the flags. Builders keep their flags for the life of a process.

    Args:
        names: Kernel header file names, included in order.
        backend: Header backend; defaults to the process's accelerator.

    Returns:
        ``["-include", <path>, ..., "-DTILEOPS_CSRC_SHA256=<hash>"]``.
    """
    paths = [Path(csrc_path(name, backend=backend)) for name in names]
    flags = [flag for path in paths for flag in ("-include", str(path))]
    return [*flags, f"-DTILEOPS_CSRC_SHA256={_csrc_digest(paths)}"]
