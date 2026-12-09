"""
spyde.external.pyxem — patches to pyxem (``pyxem`` from PyPI, pinned in
pyproject.toml).

Each module here documents WHAT / WHY / WHEN-TO-REMOVE and exposes an idempotent,
guarded ``apply()``. Importing this package self-registers those ``apply()``
callables with :mod:`spyde.external`.

Modules:
* :mod:`~spyde.external.pyxem.torch_template_matching` — pyxem's GPU polar
  unwrapping and template matching on PyTorch instead of CuPy and numba.cuda.
* :mod:`~spyde.external.pyxem.affine_copy` — pyxem's polar geometry reads the
  stored calibration affine without flipping it in place.
"""
from __future__ import annotations

from spyde.external import register
from spyde.external.pyxem.affine_copy import apply as _apply_affine_copy
from spyde.external.pyxem.torch_template_matching import apply as _apply_torch_template_matching

register("pyxem", _apply_torch_template_matching)
register("pyxem", _apply_affine_copy)

__all__ = ["_apply_affine_copy", "_apply_torch_template_matching"]
