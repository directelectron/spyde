"""
error_details.py — what an error message carries so a user can copy it whole.

Every error the backend shows goes out as ``{"type": "error", "text": …,
"details": …}``. ``details`` is the formatted traceback of the exception being
handled (when there is one) followed by a short block of versions: the two
things a maintainer asks for first. The renderer shows the text, keeps the
details behind a disclosure, and copies both.

The details hold nothing the user did not already have on screen apart from
the traceback's own file paths and the versions: no file contents, no data.
"""
from __future__ import annotations

import functools
import platform
import sys
import traceback
from importlib import metadata

from de_shell import ipc

# The IPC line must stay bounded. The end of a traceback (the raising frame and
# the exception) is what matters, so a long one keeps its tail.
TRACEBACK_CAP = 8000
_TRUNCATION_MARK = "… (traceback truncated)\n"

# (label, distribution name) — the packages a SpyDE problem usually turns on.
_PACKAGES = (
    ("SpyDE", "spyde"),
    ("numpy", "numpy"),
    ("hyperspy", "hyperspy"),
    ("pyxem", "pyxem"),
    ("torch", "torch"),
    ("anyplotlib", "anyplotlib"),
    ("de-shell", "de-shell"),
)


def _distribution_version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "not installed"


@functools.cache
def _static_versions() -> tuple[str, ...]:
    """The versions that cannot change while the process runs, read once from
    package metadata (no package is imported to learn its version)."""
    lines = [f"{label}: {_distribution_version(name)}" for label, name in _PACKAGES]
    lines.append(f"Python: {sys.version.split()[0]} ({platform.python_implementation()})")
    lines.append(f"OS: {platform.platform()}")
    return tuple(lines)


def _torch_cuda() -> str | None:
    """CUDA as torch sees it, only when torch is already imported: importing it
    here would cost seconds on the error path."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        return f"torch CUDA: {torch.version.cuda or 'none'}, available: {torch.cuda.is_available()}"
    except Exception:
        return None


def versions_text() -> str:
    """The versions block: one ``name: version`` line each."""
    lines = list(_static_versions())
    cuda = _torch_cuda()
    if cuda:
        lines.insert(len(_PACKAGES), cuda)
    return "\n".join(lines)


def traceback_text(exception: BaseException) -> str:
    """The formatted traceback of ``exception``, capped at ``TRACEBACK_CAP``."""
    text = "".join(traceback.format_exception(type(exception), exception,
                                              exception.__traceback__))
    if len(text) <= TRACEBACK_CAP:
        return text
    return _TRUNCATION_MARK + text[-(TRACEBACK_CAP - len(_TRUNCATION_MARK)):]


def error_details(exception: BaseException | None = None) -> str:
    """Traceback (of ``exception``, else of the exception being handled, if
    any) and the versions block, as plain text."""
    if exception is None:
        exception = sys.exception()
    parts = [traceback_text(exception)] if exception is not None else []
    parts.append(versions_text())
    return "\n".join(parts)


def emit_error(text: str, exception: BaseException | None = None) -> None:
    """Show ``text`` as an error, with its details for the Copy button.

    Called inside an ``except`` block it picks up the exception being handled
    by itself; pass ``exception`` when reporting one caught elsewhere (a
    worker's error callback)."""
    ipc.emit({"type": "error", "text": text, "details": error_details(exception)})
