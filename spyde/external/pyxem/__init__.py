"""
spyde.external.pyxem — patches to pyxem (``pyxem`` from PyPI, pinned in
pyproject.toml).

Each module here documents WHAT / WHY / WHEN-TO-REMOVE and exposes an idempotent,
guarded ``apply()``. Importing this package self-registers those ``apply()``
callables with :mod:`spyde.external`.

Modules:
* :mod:`~spyde.external.pyxem.torch_template_matching` — pyxem's GPU polar
  unwrapping and template matching on PyTorch instead of CuPy and numba.cuda.
"""
from __future__ import annotations

from spyde.external import register
from spyde.external.pyxem.torch_template_matching import apply as _apply_torch_template_matching

register("pyxem", _apply_torch_template_matching)

__all__ = ["_apply_torch_template_matching"]
