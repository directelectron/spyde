"""Where a diffraction pattern's calibration correction is kept.

A pattern's elliptical distortion is kept where pyxem keeps it, as the
dataset's ``General.affine_transformation`` (``signal.calibration.affine``),
which azimuthal integration and so template orientation mapping already
apply. pyxem's 3x3 is in (row, column) order with its off-diagonal negated,
and maps where a reflection belongs to where it is recorded; the conversions
here are to and from the (kx, ky) ``measured = M @ true`` the vector fit
works in. The isotropic part of a correction is not stored there but in the
dataset's Å⁻¹ calibration, which is what the scale means.
"""
from __future__ import annotations

import weakref

import numpy as np

AFFINE_KEY = "General.affine_transformation"


def remember_source(vectors_tree, source_tree) -> None:
    """Note, weakly, the dataset *vectors_tree*'s vectors were found on: a
    correction is written back to it, but holding it must not keep a closed
    dataset alive."""
    vectors_tree.vectors_source = weakref.ref(source_tree)


def vectors_source(tree):
    """The dataset the vectors on *tree* were found on while it is open, or
    None — closed since, or never known (vectors opened from a file)."""
    reference = getattr(tree, "vectors_source", None) if tree is not None else None
    source = reference() if isinstance(reference, weakref.ref) else None
    if source is None or getattr(source, "_spyde_closed", False):
        return None
    return source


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


def found_pixel_scales(vectors) -> list[float] | None:
    """Å⁻¹ per pixel along each detector axis when *vectors* were found:
    the Å⁻¹ per unit Find recorded, times the pixel size of the axes it
    froze. None for vectors that recorded none."""
    per_unit = getattr(vectors, "inverse_angstrom_per_unit", None)
    axes = list(getattr(vectors, "sig_axes", None) or [])[:2]
    if per_unit is None or len(axes) < 2:
        return None
    scales = [float(per_unit) * float(axis.scale) for axis in axes]
    return scales if all(np.isfinite(s) and s > 0 for s in scales) else None


def stored_correction(vectors, tree) -> np.ndarray:
    """``(2, 2)`` that brings *vectors* to the dataset's current calibration.

    The peak finder does not apply the stored distortion, so its inverse is
    always owed. And a calibration corrected since the vectors were found —
    by Apply — is owed too: a re-run on the same vectors starts from the
    corrected pattern instead of solving the same correction again. Read
    off the source dataset while it is open, else off the vectors' own
    window, which carries the calibration they were found with.
    """
    if tree is None:
        return np.eye(2)
    from spyde.metadata_extract import _displayed_signal
    from spyde.reciprocal_units import inverse_angstrom_scales

    signal = _displayed_signal(vectors_source(tree) or tree)
    scale = np.eye(2)
    found = found_pixel_scales(vectors)
    now = inverse_angstrom_scales(signal)
    if found is not None and now is not None and len(now) >= 2:
        scale = np.diag([now[0] / found[0], now[1] / found[1]])
    ellipse = distortion_from_affine(signal.metadata.get_item(AFFINE_KEY, None))
    return np.linalg.inv(ellipse) @ scale


def apply_distortion_to_dataset(session, source_tree, distortion) -> None:
    """Correct *source_tree* for *distortion* (``measured = D @ true``,
    measured on vectors already corrected by :func:`stored_correction`).

    The isotropic part divides the dataset's Å⁻¹ calibration on both axes
    alike, whatever unit the detector is shown in: shown in a reciprocal
    unit, through the axes table's own edit (which keeps the origin pixel and
    recalibrates every plot); shown in pixels, in the calibration the units
    toggle keeps for that case. The rest is composed whole — rotation and
    all — into the stored calibration affine, where azimuthal integration
    applies it and the vector fit reads it back, so the two always agree. An
    ellipse is never written into the axis scales: its axes lie at any angle.
    """
    from spyde.actions.pattern_distortion import ellipse_parameters, symmetric_part
    from spyde.metadata_extract import _displayed_signal

    distortion = np.asarray(distortion, float)
    scale, _ellipticity, _angle = ellipse_parameters(symmetric_part(distortion))
    _divide_calibration(session, source_tree, scale)

    signal = _displayed_signal(source_tree)
    existing = signal.metadata.get_item(AFFINE_KEY, None)
    combined = distortion_from_affine(existing) @ (distortion / scale)
    if existing is None and np.allclose(combined, np.eye(2), atol=1e-6):
        session._emit_metadata(source_tree)
        return
    affine = affine_from_distortion(combined)
    # Every node of the tree, so a binned or cropped view integrates the same.
    for node in tree_signals(source_tree):
        node.metadata.set_item(AFFINE_KEY, affine.copy())
    session._emit_metadata(source_tree)


def _divide_calibration(session, source_tree, scale: float) -> None:
    """Divide *source_tree*'s Å⁻¹ per pixel by *scale* on both detector axes."""
    from spyde.metadata_extract import _displayed_signal
    from spyde.reciprocal_units import (
        PIXELS,
        _stash_scales,
        _stashed_scales,
        parse_unit,
    )

    signal = _displayed_signal(source_tree)
    axes = list(signal.axes_manager.signal_axes)[:2]
    shown_in_pixels = all(parse_unit(getattr(axis, "units", "")) == PIXELS
                          and float(axis.scale) == 1.0 for axis in axes)
    for node in tree_signals(source_tree):
        stashed = _stashed_scales(node)
        if stashed:
            _stash_scales(node, [float(s) / scale for s in stashed])
    if shown_in_pixels:
        session._recalibrate(source_tree)
        return
    plot = next((p for p in session._plots
                 if not getattr(p, "is_navigator", False)
                 and getattr(p, "signal_tree", None) is source_tree), None)
    if plot is None:
        raise RuntimeError("the dataset has no open signal window")
    every_axis = list(signal.axes_manager._axes)
    for axis in axes:
        index = next(i for i, each in enumerate(every_axis) if each is axis)
        session._set_axis(plot, {"index": index, "field": "scale",
                                 "value": float(axis.scale) / scale})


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
        if (isinstance(signal, BaseSignal) and signal is not tree.root
                and units(signal) == units(tree.root)):
            signals.append(signal)
    return signals
