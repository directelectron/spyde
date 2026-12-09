"""The elliptical distortion of a diffraction pattern, as numbers.

Projector lenses leave a pattern a few percent elliptical and off-scale. Here
is the algebra of that: a symmetric 2x2 ``measured = D @ true`` and its mean
scale, ellipticity and angle; the least-squares fit of one to paired spots;
and the record of what a whole-field solve did. No arrays of a scan, no
torch: the solve that pairs the spots is the matcher's
(``vector_orientation_quantem.pattern_distortion``), and where a correction is
stored is ``spyde.pattern_calibration``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PatternDistortion:
    """The elliptical distortion of the diffraction pattern, solved from
    every paired peak of a fitted scan at once.

    ``stretch`` is the symmetric ``(2, 2)`` mapping true reciprocal vectors to
    measured ones, ``measured = stretch @ true``, in the vectors' own
    ``(kx, ky)`` frame. It is a mean ``scale`` (1.018: every vector reads
    1.8 % long) times an ellipse of ``ellipticity`` (major over minor axis,
    minus one) whose major axis lies ``angle_deg`` from +kx toward +ky.
    Rotation is the fits' own business, one per position, so none is solved
    here. ``radial_scale`` is the mean scale from lengths alone, which no
    ellipse can bias.
    """

    stretch: np.ndarray
    scale: float
    radial_scale: float
    ellipticity: float
    angle_deg: float
    #: The mean scale each phase gives on its own, library order; NaN for a
    #: phase with no positions.
    phase_scales: list
    pairs: int
    #: Each phase's own stretch, ``(2, 2)``, or None where its pairs did not
    #: span the plane. The comparison that says the phases agree: their
    #: radial scales alone differ under an ellipse, because each phase's
    #: reflections sample different directions of it.
    phase_stretches: list = None

    def phases_agree(self, tolerance: float = 0.01) -> Optional[bool]:
        """Whether every phase that could be solved alone gives the pooled
        stretch to within *tolerance*; None with fewer than two."""
        solved = [m for m in (self.phase_stretches or []) if m is not None]
        if len(solved) < 2:
            return None
        return all(float(np.abs(m - self.stretch).max()) <= tolerance for m in solved)

    def correction(self) -> np.ndarray:
        """``(2, 2)`` to apply to measured vectors so they read true."""
        return np.linalg.inv(self.stretch)

def ellipse_parameters(stretch) -> tuple:
    """``(scale, ellipticity, angle_deg)`` of a symmetric ``(2, 2)``: the mean
    of its principal stretches, their ratio minus one, and the major axis's
    angle from +kx toward +ky in ``[0, 180)``."""
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(stretch, float))
    major = eigenvectors[:, 1]
    return (float(eigenvalues.mean()),
            float(eigenvalues[1] / eigenvalues[0] - 1.0),
            float(np.degrees(np.arctan2(major[1], major[0])) % 180.0))

def ellipse_matrix(scale: float, ellipticity: float, angle_deg: float) -> np.ndarray:
    """The symmetric ``(2, 2)`` that :func:`ellipse_parameters` describes."""
    angle = np.radians(angle_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    minor = 2.0 * scale / (2.0 + ellipticity)
    return rotation @ np.diag([minor * (1.0 + ellipticity), minor]) @ rotation.T

def symmetric_part(matrix) -> np.ndarray:
    """The symmetric factor ``S`` of ``matrix = R S`` (polar decomposition):
    the distortion with any rotation taken out."""
    _u, singular, vh = np.linalg.svd(np.asarray(matrix, float))
    return (vh.T * singular) @ vh

def symmetric_fit(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """The symmetric ``S`` minimising ``sum w |t - S s|²``, from
    ``m1 = sum w t sᵀ`` and ``m2 = sum w s sᵀ`` — three unknowns, so no
    rotation is fitted into it."""
    xx, yy, xy = m2[0, 0], m2[1, 1], m2[0, 1]
    normal = np.array([[xx, 0.0, xy], [0.0, yy, xy], [xy, xy, xx + yy]])
    a, b, c = np.linalg.solve(normal, [m1[0, 0], m1[1, 1], m1[0, 1] + m1[1, 0]])
    return np.array([[a, c], [c, b]])

@dataclass
class DistortionSolve:
    """What the distortion solve did to a whole-field fit.

    ``prior`` is the correction the vectors were given before the fit (the
    dataset's stored calibration, see ``stored_correction`` in
    ``vector_orientation_om``) and ``correction`` what the solve found on top
    of it — the identity when nothing more was needed. ``passes`` holds one
    summary per fit; the first is the scan as it came in.
    """

    correction: np.ndarray
    passes: list
    prior: np.ndarray = None
    #: Whether the last refit left less than the convergence tolerance. A
    #: solve that ran out of refits is reported as such, not as solved.
    converged: bool = True
    #: Whether the distortion is one optics could have made (see
    #: :func:`within_bounds`). One that is not was not applied to the fit.
    plausible: bool = True
    #: What the solve wanted when it was out of bounds, for the warning.
    rejected: Optional[np.ndarray] = None
    #: Set once the correction has been written to the dataset: a second
    #: Apply would compound it.
    written: bool = False

    @property
    def applied(self) -> bool:
        return not np.allclose(self.correction, np.eye(2))

    @property
    def solved(self) -> bool:
        """Whether there is a correction to offer: found, converged, plausible."""
        return self.applied and self.converged and self.plausible

    @property
    def distortion(self) -> np.ndarray:
        """The symmetric distortion the solve removed, ``measured = D @ true``."""
        return symmetric_part(np.linalg.inv(self.correction))

    @property
    def total_correction(self) -> np.ndarray:
        """Everything applied to the vectors as found: prior, then solve."""
        prior = np.eye(2) if self.prior is None else np.asarray(self.prior)
        return np.asarray(self.correction) @ prior

    def parameters(self) -> tuple:
        """``(scale, ellipticity, angle_deg)`` of :attr:`distortion`."""
        return ellipse_parameters(self.distortion)

def distortion_note(distortion) -> str:
    """``"3.1 % elliptical at 177°, 1.8 % over-scaled"``, in words."""
    scale, ellipticity, angle = ellipse_parameters(symmetric_part(distortion))
    sense = "over" if scale >= 1.0 else "under"
    shape = (f"{100 * ellipticity:.1f} % elliptical at {angle:.0f}°"
             if ellipticity >= NO_ELLIPTICITY else "no ellipticity")
    return f"{shape}, {100 * abs(scale - 1):.1f} % {sense}-scaled"


#: Below this the angle of an ellipse means nothing; it is reported as none.
NO_ELLIPTICITY = 0.0005
#: The largest scale error and ellipticity taken for the optics'. A camera
#: length is rarely off by more than a few percent, and projector lenses
#: leave a pattern a few percent elliptical — the layered Cu-Nb scan this was
#: built on is 1.9 % over-scaled and 6.2 % elliptical, comfortably inside. A
#: solve past either bound is likelier a wrong lattice parameter in a CIF, a
#: wrong phase, or a film strained throughout, and writing it into the
#: calibration would bake that error into every later measurement.
MAX_SCALE_ERROR = 0.05
MAX_ELLIPTICITY = 0.12


def within_bounds(distortion) -> bool:
    """Whether *distortion* is one the optics could have made."""
    scale, ellipticity, _angle = ellipse_parameters(symmetric_part(distortion))
    return abs(scale - 1.0) <= MAX_SCALE_ERROR and ellipticity <= MAX_ELLIPTICITY
