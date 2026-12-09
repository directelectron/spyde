"""The ``eels`` extra: whether exspy is installed, and the error when it is not.

Its own module because both the composition models and the single-edge picker
need it, and neither should import the other to get it.
"""
from __future__ import annotations


class MissingExtra(RuntimeError):
    """Raised when the ``eels`` extra is needed but not installed."""


def require_exspy() -> None:
    try:
        import exspy  # noqa: F401
    except ImportError as e:
        raise MissingExtra(
            'EELS/EDS models need exspy — install with: pip install exspy'
        ) from e
