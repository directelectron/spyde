"""HR-EBSD strain of a recorded scan against a reference area, on de-ebsd.

The reference is the frames of an area of the scan summed: a single point's
pattern is too noisy to fit every other point against (de-ebsd measured 9
points' electrons giving outliers and 25 none), and neighboring points of a
strain-free region see the same lattice. Every point is then fitted against it
over the whole pattern (de-ebsd's ``StrainReference``), each at its own pattern
center when the center's drift across the scan is on.

Everything reads the scan the way EBSD indexing does: a lazy array chunked over
the scan with whole patterns (``ebsd_action._lazy_scan``), one ``map_blocks``
graph whose chunks are fitted as they are read (:func:`strain_graph`), streamed
chunk by chunk (``ebsd_action._compute_nav_chunks``). No more than a chunk of
patterns is ever in memory.

The pattern center across the scan is Autopilot's: the center at the field's
middle, moved as kikuchipy extrapolates it, x along a row and y down the
columns (:func:`center_plane`).

The strain is de-ebsd's: deviatoric, relative to the reference, in the sample
frame, NaN where the fit was refused or the point is outside the reference's
grain.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

#: The components shown, as Autopilot shows them: the deviatoric strain in the
#: sample frame (z the surface normal) and its von Mises equivalent.
STRAIN_COMPONENTS = {
    "xx": (0, 0), "yy": (1, 1), "zz": (2, 2),
    "xy": (0, 1), "xz": (0, 2), "yz": (1, 2),
}
#: Frames the fixed pixel pattern is estimated from, spread over the scan. On
#: the Si indent, 64 left the far field's strain up to 7.6e-5 from the
#: 11-2026 maps (made with 128 frames of two quiet rows); 128 spread frames
#: came within the fit's own 2-4e-5, as close as those two rows did.
FIXED_PATTERN_FRAMES = 128
#: Frames of a selection computed at once: a 2048 x 2048 frame is 16 MB as float.
SELECTION_FRAMES = 16
#: What one point's fit packs into the graph's output: the strain's nine
#: numbers, the rotation vector's three and the score.
PACKED = 13
#: Chunks are read and decoded in parallel, but their fits share the one
#: reference on the device, so they take turns: the GPU would serialise them
#: anyway, and two at once would each hold their batch's memory.
_FIT_LOCK = threading.Lock()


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

        center = self.pattern_center if pattern_center is None else pattern_center
        return EBSDDetector(
            shape=tuple(int(v) for v in shape),
            pattern_center=tuple(float(v) for v in center),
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


def divided(frames, pattern):
    """*frames* as float, with the camera's fixed pixel pattern divided out."""
    frames = frames.astype(np.float32)
    return frames if pattern is None else frames / (1.0 + pattern)


def _selection(scan, points):
    """The lazy ``(N, H, W)`` frames of *scan* at *points* ``(N, 2)``."""
    points = np.asarray(points, int).reshape(-1, 2)
    return scan.vindex[points[:, 0], points[:, 1]]


def fixed_pattern_from_scan(scan, nav_shape, *, frames: int = FIXED_PATTERN_FRAMES,
                            exclude=(), device="cuda") -> np.ndarray:
    """The camera's fixed pixel pattern (de-ebsd's ``fixed_pattern``) from
    *frames* points spread over the scan, :data:`SELECTION_FRAMES` read at a
    time, skipping *exclude* (the reference's points, whose own frames would
    otherwise be divided by a pattern made from them)."""
    from de_ebsd.index.live.reference import fixed_pattern

    ny, nx = nav_shape
    skip = {tuple(int(v) for v in point) for point in np.asarray(exclude, int).reshape(-1, 2)}
    flat = np.linspace(0, ny * nx - 1, min(frames + len(skip), ny * nx)).round().astype(int)
    points = [p for p in (divmod(int(i), nx) for i in flat) if p not in skip][:frames]
    selection = _selection(scan, points)
    pieces = (selection[start:start + SELECTION_FRAMES].compute(scheduler="threads")
              for start in range(0, len(points), SELECTION_FRAMES))
    return fixed_pattern(pieces, device=device)


def reference_sum(scan, points, pattern=None) -> np.ndarray:
    """``(H, W)`` the frames at *points* summed, the fixed pattern divided out
    of each: a dask reduction, so the area is never held whole."""
    selection = divided(_selection(scan, points), pattern)
    return np.asarray(selection.sum(axis=0).compute(scheduler="threads"), np.float32)


def build_reference(total, geometry: Geometry, nav_shape, points, *, rotation=None,
                    symmetry=None, phase=None, most: int = 1024, device="cuda"):
    """de-ebsd's ``StrainReference`` from the area's summed frames *total*, at
    the pattern center of the area's middle. *rotation*, *symmetry* and
    *phase* are the reference's orientation (sample to crystal), its point
    group's operators and its phase: with them each point is seeded from its
    own orientation and only the reference's grain is fitted."""
    from de_ebsd.index.live.reference import StrainReference

    middle = np.asarray(points, float).reshape(-1, 2).mean(0)
    center = center_plane(geometry, nav_shape, [middle[0]], [middle[1]])[0]
    return StrainReference(total, geometry.detector(np.shape(total), center),
                           rotation=rotation, symmetry=symmetry, phase=phase,
                           most=most, device=device)


def _strain_chunk(block, block_info=None, *, reference, geometry, nav_shape,
                  pattern, rotations, phases, grain_deg):
    """One chunk of the scan fitted: ``(by, bx, PACKED)``. The chunk's place
    in the scan (``block_info``) gives each point its pattern center and its
    orientation."""
    by, bx = block.shape[:2]
    out = np.full((by, bx, PACKED), np.nan, np.float32)
    if by == 0 or bx == 0:
        return out
    (y0, y1), (x0, x1) = block_info[0]["array-location"][:2]
    rows, columns = (axis.ravel() for axis in np.mgrid[y0:y1, x0:x1])
    frames = divided(np.asarray(block), pattern).reshape(by * bx, *block.shape[2:])
    centers = center_plane(geometry, nav_shape, rows, columns) if geometry.drifts else None
    with _FIT_LOCK:
        if rotations is None:
            found = reference.fit(frames, pattern_centers=centers)
        else:
            found = reference.fit_grain(frames, phases[rows, columns], rotations[rows, columns],
                                        pattern_centers=centers, grain_deg=grain_deg)
        out[..., :9] = found.strain.float().cpu().numpy().reshape(by, bx, 9)
        out[..., 9:12] = found.rotation_vector.float().cpu().numpy().reshape(by, bx, 3)
        out[..., 12] = found.score.float().cpu().numpy().reshape(by, bx)
    return out


def strain_graph(scan, reference, geometry: Geometry, nav_shape, *, pattern=None,
                 rotations=None, phases=None, grain_deg=None):
    """The lazy fit of every point of *scan* (``(ny, nx, H, W)``, chunked over
    the scan with whole patterns) against *reference*: ``(ny, nx, PACKED)``,
    one ``map_blocks`` chunk per scan chunk. With *rotations* ``(ny, nx, 3, 3)``
    and *phases* ``(ny, nx)`` each point is seeded from its orientation and
    only the reference's grain (*grain_deg*, de-ebsd's ``GRAIN_DEG`` by default)
    is fitted."""
    import uuid

    from de_ebsd.index.live.reference import GRAIN_DEG

    # Named, so dask does not hash the arguments to name the graph: hashing
    # pickles them, and pickling the reference's CUDA texture object kills the
    # process (an access violation, not an exception).
    return scan.map_blocks(
        _strain_chunk, name=f"ebsd-strain-{uuid.uuid4().hex}",
        dtype=np.float32, drop_axis=[2, 3], new_axis=[2],
        chunks=scan.chunks[:2] + ((PACKED,),),
        reference=reference, geometry=geometry, nav_shape=tuple(nav_shape),
        pattern=pattern, rotations=rotations, phases=phases,
        grain_deg=GRAIN_DEG if grain_deg is None else float(grain_deg))


@dataclass
class StrainMaps:
    """Every point's fit: ``strain`` ``(ny, nx, 3, 3)``, ``rotation_vector``
    ``(ny, nx, 3)`` (radians) and ``score`` ``(ny, nx)``, NaN where not fitted."""

    strain: np.ndarray
    rotation_vector: np.ndarray
    score: np.ndarray

    @classmethod
    def empty(cls, nav_shape):
        return cls.from_packed(np.full(tuple(nav_shape) + (PACKED,), np.nan, np.float32))

    @classmethod
    def from_packed(cls, packed):
        packed = np.asarray(packed, np.float32)
        return cls(packed[..., :9].reshape(packed.shape[:2] + (3, 3)).copy(),
                   packed[..., 9:12].copy(), packed[..., 12].copy())

    def place(self, packed_chunk, nav_slice) -> None:
        """Write one fitted chunk into the maps."""
        chunk = StrainMaps.from_packed(packed_chunk)
        self.strain[nav_slice] = chunk.strain
        self.rotation_vector[nav_slice] = chunk.rotation_vector
        self.score[nav_slice] = chunk.score

    def maps(self) -> dict:
        """Each component's map, the effective (von Mises) strain
        sqrt(2/3 e:e), the rotation's angle in degrees and the fit's score."""
        maps = {name: self.strain[..., i, j] for name, (i, j) in STRAIN_COMPONENTS.items()}
        maps["effective"] = np.sqrt(2.0 / 3.0 * (self.strain ** 2).sum((-2, -1)))
        maps["rotation"] = np.degrees(np.linalg.norm(self.rotation_vector, axis=-1))
        maps["score"] = self.score
        return maps
