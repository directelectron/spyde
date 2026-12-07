"""
diffraction_spots.py — kinematic diffraction spots that know their indices,
and which of them get a label.

The spots are de_ebsd's (:mod:`de_ebsd.pipeline.ebsd.spots`): the same
reflections, the same excitation error, the same screen. That module returns
only where each spot lands; a label also needs to know WHICH reflection it is,
so the projection is repeated here with the indices carried through.
``test_phase_viewer`` pins the two to the same pixels and weights.

A pattern near a zone axis lights dozens of spots, most of them weak and
crowded into rings, so labelling every one would bury the pattern. Only the
strongest are labelled, and never two on top of each other
(:func:`choose_labels`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The most spots labelled at once, strongest first.
LABEL_COUNT = 12
#: A spot is labelled only if it is at least this fraction of the strongest
#: diffracted spot on the screen; fainter ones would label noise.
LABEL_MIN_FRACTION = 0.1
#: Labels closer than this many preview pixels to a stronger labelled spot are
#: dropped; at the pane's scale it is about one label's width.
LABEL_SPACING = 14.0


@dataclass
class IndexedReflections:
    """de_ebsd's :class:`~de_ebsd.pipeline.ebsd.spots.Reflections` with the
    Miller indices kept: ``hkl[i]`` is the reflection at ``g[i]``."""

    g: np.ndarray            # (N, 3) crystal-frame reciprocal vectors, Å⁻¹
    intensity: np.ndarray    # (N,) |F|², normalised to 1
    hkl: np.ndarray          # (N, 3) integer Miller indices
    hexagonal: bool          # label in four-index Miller–Bravais form


def is_hexagonal(phase) -> bool:
    """Whether *phase* is on hexagonal axes (a = b, γ = 120°), where the
    four-index ``hkil`` form shows the six-fold symmetry the three-index form
    hides. Trigonal phases on hexagonal axes count; a rhombohedral setting
    does not."""
    lattice = phase.structure.lattice
    return bool(np.isclose(lattice.a, lattice.b, rtol=1e-4)
                and np.isclose(lattice.gamma, 120.0, atol=1e-3))


def indexed_reflections(phase, *, min_dspacing: float = 0.8) -> IndexedReflections:
    """Every reflection of *phase* out to *min_dspacing* (Å), ±g separately —
    :func:`~de_ebsd.pipeline.ebsd.spots.reflections_from_phase` with the
    indices kept."""
    from diffsims.crystallography import ReciprocalLatticeVector

    vectors = ReciprocalLatticeVector.from_min_dspacing(
        phase, min_dspacing=float(min_dspacing))
    vectors.sanitise_phase()
    vectors.calculate_structure_factor()
    intensity = np.abs(np.asarray(vectors.structure_factor)) ** 2
    g = np.asarray(vectors.data, float).reshape(-1, 3)
    hkl = np.rint(np.asarray(vectors.hkl, float).reshape(-1, 3)).astype(int)
    keep = np.isfinite(intensity) & (intensity > 1e-6 * max(float(intensity.max()), 1e-12))
    intensity = intensity[keep]
    return IndexedReflections(g[keep], intensity / max(float(intensity.max()), 1e-12),
                              hkl[keep], is_hexagonal(phase))


def indexed_spots(reflections: IndexedReflections, rotation: np.ndarray,
                  to_sample: np.ndarray, wavelength: float, extent: tuple,
                  shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(pixels, weights, hkl)`` of the spots on a flat screen.

    Exactly :func:`~de_ebsd.pipeline.ebsd.spots.spot_pixels` — the direct
    beam first, then the excited reflections in order — plus each spot's
    indices; the direct beam's are ``000``.
    """
    from de_ebsd.pipeline.ebsd.spots import RELROD

    rows, cols = int(shape[0]), int(shape[1])
    k0 = np.array([0.0, 0.0, 1.0 / wavelength])
    k = k0 + (reflections.g @ np.asarray(rotation).T) @ np.asarray(to_sample)
    excitation = np.linalg.norm(k, axis=1) - 1.0 / wavelength
    weights = reflections.intensity * np.exp(-(excitation / RELROD) ** 2)
    forward = k[:, 2] > 0
    depth = np.where(forward, k[:, 2], 1.0)
    gx = np.where(forward, k[:, 0] / depth, np.nan)
    gy = np.where(forward, k[:, 1] / depth, np.nan)
    x0, x1, y0, y1 = extent
    col = (gx - x0) / (x1 - x0) * (cols - 1)
    row = (y1 - gy) / (y1 - y0) * (rows - 1)
    on_screen = (forward & (weights > 0.02) & (col >= 0) & (col <= cols - 1)
                 & (row >= 0) & (row <= rows - 1))
    centre = np.array([[(0 - x0) / (x1 - x0) * (cols - 1),
                        (y1 - 0) / (y1 - y0) * (rows - 1)]])
    return (np.vstack([centre, np.stack([col, row], axis=1)[on_screen]]),
            np.concatenate([[1.0], weights[on_screen]]),
            np.vstack([np.zeros((1, 3), int), reflections.hkl[on_screen]]))


def choose_labels(pixels: np.ndarray, weights: np.ndarray, *,
                  count: int = LABEL_COUNT, min_fraction: float = LABEL_MIN_FRACTION,
                  spacing: float = LABEL_SPACING) -> np.ndarray:
    """Indices into *pixels* of the spots to label, strongest first.

    The direct beam (row 0, :func:`indexed_spots`) is never labelled: it is
    the pattern's centre, not a reflection. Of the rest, a spot is labelled
    when it is at least *min_fraction* of the strongest, it is no nearer than
    *spacing* pixels to a stronger labelled spot, and fewer than *count* are
    labelled already.
    """
    if len(weights) < 2:
        return np.empty(0, int)
    candidates = 1 + np.argsort(-weights[1:], kind="stable")
    floor = min_fraction * float(weights[candidates[0]])
    chosen: list[int] = []
    for index in candidates:
        if len(chosen) == count or weights[index] < floor:
            break
        if chosen and np.min(np.hypot(*(pixels[chosen] - pixels[index]).T)) < spacing:
            continue
        chosen.append(int(index))
    return np.asarray(chosen, int)


def miller_label(hkl, hexagonal: bool = False) -> str:
    """``(1, -1, 0)`` → ``"11̅0"``; with *hexagonal*, the Miller–Bravais
    ``hkil`` (``i = −(h + k)``). A negative index takes an overbar, the
    crystallographic convention; indices run together unless one has two
    digits, when they are spaced so ``1 12`` cannot read as ``11 2``."""
    h, k, l = (int(v) for v in hkl)
    indices = (h, k, -(h + k), l) if hexagonal else (h, k, l)
    # The combining overline marks one character, so a two-digit index takes
    # it on each digit.
    parts = ["".join(digit + "̅" for digit in str(abs(v))) if v < 0 else str(v)
             for v in indices]
    separator = " " if any(abs(v) > 9 for v in indices) else ""
    return separator.join(parts)
