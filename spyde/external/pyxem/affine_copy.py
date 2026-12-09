"""
Patch: pyxem's polar geometry reads the stored calibration affine without
changing it.

WHAT
----
Wraps ``pyxem.utils._azimuthal_integrations._get_control_points`` (also bound
by name in ``pyxem.utils.calibration``, which ``Calibration.get_slices2d`` and
so every azimuthal integration calls) so it works on a copy of the ``affine``
it is given.

WHY
---
pyxem 0.21 negates the affine's off-diagonal IN PLACE before using it
(``affine[0, 1] = -affine[0, 1]``), and ``Calibration.get_slices2d`` passes the
array stored in the signal's metadata. Every integration therefore flipped the
stored ellipse to its mirror image: a tilted elliptical-distortion correction
was right on one integration and wrong on the next, and anything that cached
geometry by the stored affine alternated between the two.

WHEN TO REMOVE
--------------
When pyxem copies the affine in ``_get_control_points`` (or stops mutating
it). Test: integrate a signal with a non-symmetric ``calibration.affine`` an
odd number of times and check the stored affine is unchanged —
``test_orientation_compute.TestTheStoredAffineSurvivesIntegration``.
"""
from __future__ import annotations

import functools
import importlib
import logging

import numpy as np

log = logging.getLogger(__name__)

_NAME = "_get_control_points"
_HOME = "pyxem.utils._azimuthal_integrations"
_BINDERS = ("pyxem.utils.calibration",)
_ORIGINAL_ATTRIBUTE = "_spyde_original"


def _copying(original):
    @functools.wraps(original)
    def _get_control_points(npt, npt_azim, radial_range, azimuthal_range, affine):
        if affine is not None:
            affine = np.array(affine, dtype=float, copy=True)
        return original(npt, npt_azim, radial_range, azimuthal_range, affine)

    setattr(_get_control_points, _ORIGINAL_ATTRIBUTE, original)
    return _get_control_points


def apply() -> bool:
    """Bind the copying wrapper into pyxem (idempotent, defensive)."""
    try:
        modules = [importlib.import_module(name) for name in (_HOME, *_BINDERS)]
    except ImportError as e:
        log.warning("spyde.external.pyxem: pyxem not importable, affine-copy patch "
                    "skipped: %s", e)
        return False
    current = getattr(modules[0], _NAME, None)
    if current is None:
        log.warning("spyde.external.pyxem: pyxem has no %s.%s; patch skipped", _HOME, _NAME)
        return False
    if getattr(current, _ORIGINAL_ATTRIBUTE, None) is not None:
        wrapper = current
    else:
        wrapper = _copying(current)
    original = getattr(wrapper, _ORIGINAL_ATTRIBUTE)
    for module in modules:
        bound = getattr(module, _NAME, None)
        if bound is not original and bound is not wrapper:
            log.warning("spyde.external.pyxem: %s.%s is not pyxem's; patch skipped",
                        module.__name__, _NAME)
            return False
    for module in modules:
        setattr(module, _NAME, wrapper)
    return True
