"""Where a diffraction pattern's calibration correction is kept.

A pattern's elliptical distortion is kept where pyxem keeps it, as the
dataset's ``General.affine_transformation`` (``signal.calibration.affine``),
which azimuthal integration and so template orientation mapping already
apply. pyxem's 3x3 is in (row, column) order with its off-diagonal negated,
and maps where a reflection belongs to where it is recorded; the conversions
here are to and from the (kx, ky) ``measured = M @ true`` the vector fit
works in. The isotropic part of a correction is not stored there but in the
axis scales, which is what the scale means.
"""
from __future__ import annotations

import numpy as np


def vectors_source(tree):
    """The dataset the vectors on *tree* were found on — where a corrected
    calibration is read from and written to."""
    return getattr(tree, "vectors_source", None) or tree

AFFINE_KEY = "General.affine_transformation"

def affine_from_distortion(distortion) -> np.ndarray:
    """pyxem's 3x3 for a ``(2, 2)`` (kx, ky) distortion."""
    m = np.asarray(distortion, float)
    return np.array([[m[1, 1], -m[0, 1], 0.0],
                     [-m[1, 0], m[0, 0], 0.0],
                     [0.0, 0.0, 1.0]])

def distortion_from_affine(affine) -> np.ndarray:
    """The ``(2, 2)`` (kx, ky) distortion a pyxem 3x3 describes; the
    identity for none."""
    if affine is None:
        return np.eye(2)
    a = np.asarray(affine, float)
    return np.array([[a[1, 1], -a[0, 1]],
                     [-a[1, 0], a[0, 0]]])

def stored_correction(vectors, tree) -> np.ndarray:
    """``(2, 2)`` that brings *vectors* to the dataset's current calibration.

    The peak finder does not apply the stored distortion, so its inverse is
    always owed. And the vectors keep the pixel scale they were found with
    (``found_pixel_scale``), so a scale corrected since — by Apply — is owed
    too: re-running on the same vectors starts from the corrected pattern
    rather than solving the same correction again.
    """
    if tree is None:
        return np.eye(2)
    from spyde.metadata_extract import _displayed_signal
    from spyde.reciprocal_units import inverse_angstrom_per_pixel
    signal = _displayed_signal(vectors_source(tree))
    axes = list(signal.axes_manager.signal_axes)[:2]
    found = getattr(vectors, "found_pixel_scale", None)
    scale = np.eye(2)
    if found is not None and len(axes) == 2:
        now = [inverse_angstrom_per_pixel(axis, signal) for axis in axes]
        if all(value is not None for value in now) and all(found):
            scale = np.diag([now[0] / found[0], now[1] / found[1]])
    ellipse = distortion_from_affine(signal.metadata.get_item(AFFINE_KEY, None))
    return np.linalg.inv(ellipse) @ scale

def apply_distortion_to_dataset(session, source_tree, distortion) -> None:
    """Correct *source_tree* for *distortion* (``measured = D @ true``, on
    top of whatever the dataset already stores).

    The isotropic part divides both axis scales alike, through the axes
    table's own edit — which keeps the origin pixel and recalibrates every
    plot of the tree. The rest, a unit-mean ellipse, is composed into the
    stored calibration affine, where azimuthal integration applies it and
    the vector fit reads it back (:func:`stored_correction`). An ellipse is
    never written into the axis scales: its axes lie at any angle.
    """
    from spyde.actions.pattern_distortion import (
        ellipse_parameters,
        symmetric_part,
    )
    from spyde.metadata_extract import _displayed_signal
    distortion = symmetric_part(distortion)
    scale, _ellipticity, _angle = ellipse_parameters(distortion)
    ellipse = distortion / scale

    signal = _displayed_signal(source_tree)
    plot = next((p for p in session._plots
                 if not getattr(p, "is_navigator", False)
                 and getattr(p, "signal_tree", None) is source_tree), None)
    if plot is None:
        raise RuntimeError("the dataset has no open signal window")
    every_axis = list(signal.axes_manager._axes)
    for axis in list(signal.axes_manager.signal_axes)[:2]:
        index = next(i for i, each in enumerate(every_axis) if each is axis)
        session._set_axis(plot, {"index": index, "field": "scale",
                                 "value": float(axis.scale) / scale})

    stored = distortion_from_affine(signal.metadata.get_item(AFFINE_KEY, None))
    combined = symmetric_part(stored @ ellipse)
    combined = combined / ellipse_parameters(combined)[0]
    affine = affine_from_distortion(combined)
    # Every node of the tree, so a binned or cropped view integrates the same.
    for node in tree_signals(source_tree):
        node.metadata.set_item(AFFINE_KEY, affine.copy())
    session._emit_metadata(source_tree)

def tree_signals(tree) -> list:
    """The root and every node of *tree* still showing the same pattern —
    signal axes in the root's units, not an integration's radius and angle,
    and a dataset rather than an overlay drawn on one."""
    from hyperspy.signal import BaseSignal

    def units(signal):
        return [getattr(axis, "units", "") for axis in signal.axes_manager.signal_axes]

    signals = [tree.root]
    walk = getattr(tree, "walk", None)
    for node in (walk() if walk is not None else []):
        signal = getattr(node, "signal", None)
        if isinstance(signal, BaseSignal) and signal is not tree.root                 and units(signal) == units(tree.root):
            signals.append(signal)
    return signals
