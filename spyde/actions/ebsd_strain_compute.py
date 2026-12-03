"""HR-EBSD strain of a recorded scan against a reference area, on de-ebsd.

The reference is the frames of an area of the scan summed: a single point's
pattern is too noisy to fit every other point against (de-ebsd measured 9
points' electrons giving outliers and 25 none), and neighboring points of a
strain-free region see the same lattice. Every point is then fitted against it
over the whole pattern (de-ebsd's ``StrainReference``), each at its own pattern
center when the center's drift across the scan is on.

The pattern center across the scan is Autopilot's: the center at the field's
middle, moved as kikuchipy extrapolates it, x along a row and y down the
columns. Its sign is the one Autopilot and the 11-2026 Si-indent maps used;
see :func:`center_plane`.

The strain is de-ebsd's: deviatoric, relative to the reference, in the sample
frame, NaN where the fit was refused or the point is outside the reference's
grain.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

#: The components shown, as Autopilot shows them: the deviatoric strain in the
#: sample frame (z the surface normal) and its von Mises equivalent.
STRAIN_COMPONENTS = {
    "xx": (0, 0), "yy": (1, 1), "zz": (2, 2),
    "xy": (0, 1), "xz": (0, 2), "yz": (1, 2),
}
#: Frames read and fitted at once. A 2048 x 2048 frame is 16 MB as float, so a
#: batch is a quarter of a GB on the host before it is binned on the device.
FIT_FRAMES = 16
#: Frames the fixed pixel pattern is estimated from, spread over the scan. On
#: the Si indent, 64 left the far field's strain up to 7.6e-5 from the
#: 11-2026 maps (made with 128 frames of two quiet rows); 128 spread frames
#: came within the fit's own 2-4e-5, as close as those two rows did.
FIXED_PATTERN_FRAMES = 128


@dataclass(frozen=True)
class Geometry:
    """What the fit needs of the microscope, in de-ebsd's (Bruker) pattern
    center convention. *screen_um* is the screen's (width, height) and
    *step_um* the scan step: both are needed only for the center's drift."""

    pattern_center: tuple[float, float, float]
    sample_tilt: float = 70.0
    detector_tilt: float = 0.0
    azimuthal: float = 0.0
    twist: float = 0.0
    screen_um: tuple[float, float] | None = None
    step_um: float | None = None

    def detector(self, shape, pattern_center=None):
        from de_ebsd import EBSDDetector

        return EBSDDetector(
            shape=tuple(int(v) for v in shape),
            pattern_center=tuple(float(v) for v in (
                self.pattern_center if pattern_center is None else pattern_center)),
            sample_tilt=float(self.sample_tilt), tilt=float(self.detector_tilt),
            azimuthal=float(self.azimuthal), twist=float(self.twist))

    @property
    def drifts(self) -> bool:
        return bool(self.screen_um) and bool(self.step_um)


def center_plane(geometry: Geometry, nav_shape, rows, columns) -> np.ndarray:
    """``(N, 3)`` the pattern center with the beam at scan points (*rows*,
    *columns*): *geometry*'s center at the field's middle, moved as Autopilot
    (``ebsd_screen.analysis.geometric_plane``) moves it. With alpha = 90 degrees
    - sample tilt + detector tilt, pcx falls by x / width, pcy by y cos(alpha) /
    height and pcz by y sin(alpha) / height, x and y the beam's offset from the
    middle along a row and down the columns. Every point at the one center when
    the screen or the step is not known."""
    rows = np.asarray(rows, float).reshape(-1)
    columns = np.asarray(columns, float).reshape(-1)
    center = np.asarray(geometry.pattern_center, float)
    if not geometry.drifts:
        return np.broadcast_to(center, (len(rows), 3)).copy()
    width, height = (float(v) for v in geometry.screen_um)
    alpha = np.radians(90.0 - float(geometry.sample_tilt) + float(geometry.detector_tilt))
    x = (columns - (nav_shape[1] - 1) / 2.0) * float(geometry.step_um)
    y = (rows - (nav_shape[0] - 1) / 2.0) * float(geometry.step_um)
    return np.stack([center[0] - x / width,
                     center[1] - y * np.cos(alpha) / height,
                     center[2] - y * np.sin(alpha) / height], axis=1)


def read_frames(data, points) -> np.ndarray:
    """``(N, H, W)`` the frames of *data* ``(ny, nx, H, W)`` (numpy or lazy) at
    *points* ``(N, 2)`` (row, column), in their order. Neighboring points of a
    row are read as one slice: a lazy scan stores several frames per chunk, and
    reading them one at a time decodes each chunk once per frame. Never more
    than the points asked for: a whole row of a lazy scan is a multi-GB read."""
    points = np.asarray(points, int).reshape(-1, 2)
    frames = [None] * len(points)
    start = 0
    while start < len(points):
        row, first = points[start]
        end = start + 1
        while (end < len(points) and points[end, 0] == row
               and points[end, 1] == first + (end - start)):
            end += 1
        run = data[int(row), int(first):int(first) + (end - start)]
        run = np.asarray(run.compute() if hasattr(run, "compute") else run)
        frames[start:end] = list(run)
        start = end
    return np.stack(frames)


def fixed_pattern_from_scan(data, nav_shape, *, frames: int = FIXED_PATTERN_FRAMES,
                            exclude=(), device="cuda") -> np.ndarray:
    """The camera's fixed pixel pattern (de-ebsd's ``fixed_pattern``) from
    *frames* points spread over the scan, read a few at a time, skipping the
    points in *exclude* (the reference's: its own frames would be divided by a
    pattern made from them)."""
    from de_ebsd.index.live.reference import fixed_pattern

    ny, nx = nav_shape
    skip = {tuple(int(v) for v in point) for point in np.asarray(exclude, int).reshape(-1, 2)}
    flat = np.linspace(0, ny * nx - 1, min(frames + len(skip), ny * nx)).round().astype(int)
    points = [divmod(int(i), nx) for i in flat]
    points = [p for p in points if p not in skip][:frames]
    pieces = (read_frames(data, points[lo:lo + 8]) for lo in range(0, len(points), 8))
    return fixed_pattern(pieces, device=device)


def divided(frames, pattern) -> np.ndarray:
    """*frames* with the camera's fixed pixel pattern divided out."""
    frames = np.asarray(frames, np.float32)
    return frames if pattern is None else frames / (1.0 + pattern)


def build_reference(data, nav_shape, points, geometry: Geometry, *, pattern=None,
                    rotation=None, symmetry=None, phase=None, most: int = 1024,
                    device="cuda"):
    """de-ebsd's ``StrainReference`` from the frames at *points* ``(N, 2)``
    summed, at the pattern center of the area's middle. *rotation*, *symmetry*
    and *phase* are the reference's orientation (sample to crystal), its
    point group's operators and its phase: with them each point is seeded from
    its own orientation and only the reference's grain is fitted."""
    from de_ebsd.index.live.reference import StrainReference

    points = np.asarray(points, int).reshape(-1, 2)
    total = None
    for lo in range(0, len(points), FIT_FRAMES):
        frames = divided(read_frames(data, points[lo:lo + FIT_FRAMES]), pattern).sum(0)
        total = frames if total is None else total + frames
    middle = points.mean(0)
    center = center_plane(geometry, nav_shape, [middle[0]], [middle[1]])[0]
    return StrainReference(total, geometry.detector(total.shape, center),
                           rotation=rotation, symmetry=symmetry, phase=phase,
                           most=most, device=device)


@dataclass
class StrainMaps:
    """Every point's fit: ``strain`` ``(ny, nx, 3, 3)``, ``rotation_vector``
    ``(ny, nx, 3)`` (radians) and ``score`` ``(ny, nx)``, NaN where not fitted."""

    strain: np.ndarray
    rotation_vector: np.ndarray
    score: np.ndarray

    @classmethod
    def empty(cls, nav_shape):
        ny, nx = nav_shape
        return cls(np.full((ny, nx, 3, 3), np.nan, np.float32),
                   np.full((ny, nx, 3), np.nan, np.float32),
                   np.full((ny, nx), np.nan, np.float32))

    def maps(self) -> dict:
        """Each component's map, the effective (von Mises) strain
        sqrt(2/3 e:e), the rotation's angle in degrees and the fit's score."""
        maps = {name: self.strain[..., i, j] for name, (i, j) in STRAIN_COMPONENTS.items()}
        maps["effective"] = np.sqrt(2.0 / 3.0 * (self.strain ** 2).sum((-2, -1)))
        maps["rotation"] = np.degrees(np.linalg.norm(self.rotation_vector, axis=-1))
        maps["score"] = self.score
        return maps


def fit_scan(data, nav_shape, reference, geometry: Geometry, *, points=None,
             pattern=None, rotations=None, phases=None, grain_deg=None,
             out: StrainMaps | None = None, progress=None, stopped=None) -> StrainMaps:
    """Fit the scan's points (every one, or *points* ``(N, 2)``) against
    *reference*, :data:`FIT_FRAMES` at a time, into *out*. With *rotations*
    ``(ny, nx, 3, 3)`` and *phases* ``(ny, nx)`` each point is seeded from its
    orientation and only the reference's grain (*grain_deg*, de-ebsd's
    ``GRAIN_DEG`` by default) is fitted. *progress* ``(done, total)`` is called
    after each batch and *stopped* ``()`` checked before it; the maps fill in
    as it goes, so a caller can show them."""
    from de_ebsd.index.live.reference import GRAIN_DEG

    ny, nx = nav_shape
    out = StrainMaps.empty(nav_shape) if out is None else out
    if points is None:
        points = np.stack(np.divmod(np.arange(ny * nx), nx), axis=1)
    points = np.asarray(points, int).reshape(-1, 2)
    for lo in range(0, len(points), FIT_FRAMES):
        if stopped is not None and stopped():
            break
        batch = points[lo:lo + FIT_FRAMES]
        rows, columns = batch[:, 0], batch[:, 1]
        frames = divided(read_frames(data, batch), pattern)
        centers = center_plane(geometry, nav_shape, rows, columns) if geometry.drifts else None
        if rotations is None:
            found = reference.fit(frames, pattern_centers=centers)
        else:
            found = reference.fit_grain(
                frames, np.asarray(phases)[rows, columns], np.asarray(rotations)[rows, columns],
                pattern_centers=centers,
                grain_deg=GRAIN_DEG if grain_deg is None else float(grain_deg))
        out.strain[rows, columns] = found.strain.float().cpu().numpy()
        out.rotation_vector[rows, columns] = found.rotation_vector.float().cpu().numpy()
        out.score[rows, columns] = found.score.float().cpu().numpy()
        if progress is not None:
            progress(min(lo + FIT_FRAMES, len(points)), len(points))
    return out
