"""
orientation_map.py — SpyDEOrientationMap: standalone container for batch
orientation-mapping results.

Same philosophy as SpyDEDiffractionVectors: a small, self-contained result
(a few MB for a 256x256 scan) that can be saved, reloaded and fully
visualised — orientation map, IPF positions, in-plane rotation — without
the raw dataset or the simulation library.  Orientations are stored as
resolved quaternions (template rotation ⊗ in-plane rotation), so no library
lookup is ever needed after compute.

No Qt imports here — this module is used on dask workers and in tests.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

_DIRECTIONS = ("x", "y", "z")


def _direction_vector(direction: str):
    from orix.vector import Vector3d
    d = str(direction).lower()
    if d == "x":
        return Vector3d.xvector()
    if d == "y":
        return Vector3d.yvector()
    return Vector3d.zvector()


def ipf_rgb(quats, phase, direction: str = "z") -> np.ndarray:
    """(N, 3) uint8 IPF colours of (N, 4) orix-convention quaternions, all of
    one orix *phase*, for the sample *direction*."""
    from orix.plot import IPFColorKeyTSL
    from orix.quaternion import Orientation, Rotation

    key = IPFColorKeyTSL(phase.point_group.laue,
                         direction=_direction_vector(direction))
    orientations = Orientation(Rotation(np.asarray(quats, float)),
                               symmetry=phase.point_group)
    return np.clip(key.orientation2color(orientations) * 255.0,
                   0, 255).astype(np.uint8)


#: The IPF colour of a position nothing matched, and how dark the least
#: confident matched position is drawn.
UNFIT_RGB = (0x55, 0x58, 0x60)
CONFIDENCE_FLOOR = 0.25


def confidence_weighted(rgb, score, floor: float = CONFIDENCE_FLOOR) -> np.ndarray:
    """Scale an ``(ny, nx, 3)`` colour map by a per-position *score*.

    A score at or above the map's own 98th percentile draws at full colour and
    lower ones darken linearly to *floor*, so a scan whose best correlation
    is 0.6 is not uniformly dim. A score of zero or less means nothing was
    matched there, and the position is grey rather than dark: dark still
    reads as an orientation."""
    rgb = np.asarray(rgb)
    score = np.nan_to_num(np.asarray(score, float))
    matched = score > 0
    out = np.empty_like(rgb)
    out[...] = UNFIT_RGB
    if not matched.any():
        return out
    top = float(np.percentile(score[matched], 98))
    relative = np.clip(score / top, 0.0, 1.0) if top > 0 else np.ones_like(score)
    weight = floor + (1.0 - floor) * relative
    scaled = np.clip(rgb.astype(float) * weight[..., None], 0, 255).astype(np.uint8)
    out[matched] = scaled[matched]
    return out


def orix_phase_from_dict(meta: dict):
    """Rebuild a minimal orix Phase from {'name', 'point_group'}."""
    from orix.crystal_map import Phase
    return Phase(name=meta.get("name", "phase"),
                 point_group=meta.get("point_group", "m-3m"))


def phase_to_dict(phase) -> dict:
    """Serialise the parts of an orix Phase the container needs."""
    pg = getattr(phase, "point_group", None)
    return {
        "name": str(getattr(phase, "name", "phase")),
        "point_group": str(getattr(pg, "name", "m-3m")),
    }


def ipf_xy_for_rotations(rotations, phase, direction: str = "z"):
    """
    Stereographic (x, y) of rotation * direction folded into the fundamental
    sector.  Vectorised: `rotations` may hold any number of orientations.

    Returns (x, y) float arrays of the broadcast shape.
    """
    from orix.projections import StereographicProjection
    vec = rotations * _direction_vector(direction)
    vec = vec.in_fundamental_sector(phase.point_group)
    x, y = StereographicProjection().vector2xy(vec)
    return np.atleast_1d(np.asarray(x, dtype=float)), \
        np.atleast_1d(np.asarray(y, dtype=float))


def ipf_triangle_xy(phase, label_offset: float = 0.25):
    """(xy_edges, label_xy, label_texts) outlining the fundamental sector.

    Same output as the refine-step helper in actions/pyxem.py — kept here so
    GUI code and tests can use it without importing Qt-heavy modules. Each
    label sits ``label_offset`` of its distance from the sector's centre
    further out than its corner.

    Point group 1 has no fundamental sector: orix gives it no edges and no
    corners, and every caller takes the min and max of the outline to size
    its panel. Its sector is the whole sphere, drawn as the upper hemisphere
    (the unit circle in the stereographic projection), with no corner labels.
    """
    from orix.projections import StereographicProjection
    from pyxem.signals.indexation_results import (
        _closed_edges_in_hemisphere, _get_ipf_axes_labels,
    )
    s = StereographicProjection()
    sector = phase.point_group.fundamental_sector
    if sector.edges.size == 0:
        angle = np.linspace(0.0, 2.0 * np.pi, 361)
        return (np.vstack((np.cos(angle), np.sin(angle))).T, np.empty((0, 2)), [])
    edges = _closed_edges_in_hemisphere(sector.edges, sector)
    ex, ey = s.vector2xy(edges)
    xy_edges = np.vstack((np.atleast_1d(ex), np.atleast_1d(ey))).T.astype(float)
    labels, label_xy = [], np.empty((0, 2))
    if sector.vertices.size:
        try:
            raw_labels = _get_ipf_axes_labels(sector.vertices,
                                              symmetry=phase.point_group)
            labels = [str(lbl).replace("$", "") for lbl in raw_labels]
            lx, ly = s.vector2xy(sector.vertices)
            lx = np.atleast_1d(np.array(lx, dtype=float))
            ly = np.atleast_1d(np.array(ly, dtype=float))
            cx, cy = float(np.mean(lx)), float(np.mean(ly))
            label_xy = np.vstack([lx + label_offset * (lx - cx),
                                  ly + label_offset * (ly - cy)]).T
        except Exception:
            labels, label_xy = [], np.empty((0, 2))
    return xy_edges, label_xy, labels


@dataclass
class SpyDEOrientationMap:
    """
    Batch orientation-mapping result for a 2D scan.

    quats     : (ny, nx, n_best, 4) float32 — resolved orientations
                (w, x, y, z), best-first along n_best.
    corr      : (ny, nx, n_best) float32 — correlation scores.
    phase_idx : (ny, nx, n_best) int16 — index into `phases`.
    mirror    : (ny, nx, n_best) int8 — template mirror factor (+1/-1).
    phases    : list of {'name', 'point_group'} dicts (see phase_to_dict).
    nav_axes  : axis records duck-typing .scale/.offset/.units/.name
                (hyperspy axes or _AxisLite), or None.
    params    : compute parameters for provenance.
    """

    quats: np.ndarray
    corr: np.ndarray
    phase_idx: np.ndarray
    mirror: np.ndarray
    phases: List[dict]
    nav_axes: object = None
    params: dict = field(default_factory=dict)
    # Provenance record ({"action", "params", "spyde_version"}) — same dict
    # convention as commit._stamp_provenance (script/app interchangeable).
    provenance: Optional[dict] = field(default=None)
    #: Draw the IPF maps by confidence: each position's colour scaled by its
    #: correlation, and grey where nothing matched. The vector matcher's
    #: correlation is a cosine similarity comparable across positions, so it
    #: is a confidence; the dense matcher's is not normalised that way and
    #: keeps the flat map.
    display_confidence: bool = False
    _phase_cache: dict = field(default_factory=dict, repr=False)

    # ── Basic properties ──────────────────────────────────────────────────────

    @property
    def nav_shape(self) -> tuple:
        return tuple(self.quats.shape[:2])

    @property
    def n_best(self) -> int:
        return int(self.quats.shape[2])

    @property
    def n_phases(self) -> int:
        return len(self.phases)

    def orix_phase(self, i: int = 0):
        """Cached orix Phase for phase index i."""
        if i not in self._phase_cache:
            self._phase_cache[i] = orix_phase_from_dict(self.phases[i])
        return self._phase_cache[i]

    def _rotations(self, sel):
        from orix.quaternion import Rotation
        return Rotation(self.quats[sel])

    # ── Navigator images ──────────────────────────────────────────────────────

    def ipf_color_map(self, direction: str = "z", confidence=None) -> np.ndarray:
        """(ny, nx, 3) uint8 IPF color map (best match per position).

        Multi-phase: each position is colored by its matched phase's color
        key — same direction for all phases.

        With *confidence* (default: :attr:`display_confidence`) a position's
        colour is scaled by its correlation and a position with none is the
        unfit grey — see :func:`confidence_weighted`. Without it an amorphous
        region, whose best match is as good as any, paints as loudly as a
        grain, and a position nothing matched paints as the identity
        orientation (pure red in IPF-X).
        """
        ny, nx = self.nav_shape
        rgb = np.zeros((ny, nx, 3), dtype=np.uint8)
        best_phase = self.phase_idx[..., 0]
        for i in range(self.n_phases):
            mask = best_phase == i
            if not mask.any():
                continue
            rgb[mask] = ipf_rgb(self.quats[mask, 0], self.orix_phase(i), direction)
        if confidence is None:
            confidence = self.display_confidence
        if confidence:
            rgb = confidence_weighted(rgb, np.asarray(self.corr[..., 0], float))
        return rgb

    def ipf_sphere_points(self, direction: str = "z", max_points: int = 1_000_000):
        """Per-position reduced crystal directions ON THE UNIT SPHERE + their IPF
        colour, for the 3-D IPF explorer (anyplotlib ``scatter3d``).

        Returns ``(xyz (M, 3) float32, rgb (M, 3) uint8)`` for the best match at
        every position: ``xyz`` is ``(rotation · direction)`` folded into the
        point group's fundamental sector (the same point the 2-D IPF shows, but
        kept in 3-D), ``rgb`` is the matching IPF colour. The WebGPU instanced
        scatter path (``scatter3d(..., gpu=True)``) renders comfortably up to
        ~1M points, so every nav pixel is kept by default; only a scan bigger
        than ``max_points`` (a safety ceiling, not the interactive budget) is
        uniformly subsampled.
        """
        from orix.plot import IPFColorKeyTSL
        from orix.quaternion import Orientation, Rotation

        best_phase = self.phase_idx[..., 0].reshape(-1)
        best_q = self.quats[..., 0, :].reshape(-1, 4)
        d = _direction_vector(direction)
        xyz = np.full((best_q.shape[0], 3), np.nan, dtype=np.float32)
        rgb = np.zeros((best_q.shape[0], 3), dtype=np.uint8)
        for i in range(self.n_phases):
            mask = best_phase == i
            if not mask.any():
                continue
            pg = self.orix_phase(i).point_group
            rot = Rotation(best_q[mask])
            v = (rot * d).in_fundamental_sector(pg)
            xyz[mask] = np.asarray(v.data, dtype=np.float32)
            key = IPFColorKeyTSL(pg.laue, direction=d)
            colors = key.orientation2color(Orientation(rot, symmetry=pg))
            rgb[mask] = np.clip(colors * 255.0, 0, 255).astype(np.uint8)

        valid = np.isfinite(xyz).all(axis=1)
        xyz, rgb = xyz[valid], rgb[valid]
        if len(xyz) > max_points:
            stride = int(np.ceil(len(xyz) / max_points))
            xyz, rgb = xyz[::stride], rgb[::stride]
        return xyz, rgb

    def correlation_map(self) -> np.ndarray:
        """(ny, nx) float32 best-match correlation."""
        return np.ascontiguousarray(self.corr[..., 0])

    def phase_map(self) -> np.ndarray:
        """(ny, nx) int16 best-match phase index."""
        return np.ascontiguousarray(self.phase_idx[..., 0])

    # ── IPF coordinates (2D stereographic) ────────────────────────────────────

    def ipf_xy(self, iy: int, ix: int, direction: str = "z"):
        """
        IPF positions of all n_best candidates at one scan position.

        Returns (xy (n_best, 2) float, phase_idx (n_best,) int, corr (n_best,)).
        Candidates of different phases project into their own phase's sector.
        """
        pidx = self.phase_idx[iy, ix].astype(int)
        out = np.zeros((self.n_best, 2), dtype=float)
        for i in np.unique(pidx):
            sel = pidx == i
            rot = self._rotations((iy, ix, sel))
            x, y = ipf_xy_for_rotations(rot, self.orix_phase(int(i)), direction)
            out[sel, 0] = x
            out[sel, 1] = y
        return out, pidx, self.corr[iy, ix].copy()

    def ipf_xy_roi(self, ys, xs, phase: int = 0, best_only: bool = True,
                   direction: str = "z", max_points: int = 50_000):
        """
        IPF positions for every position inside a navigation ROI.

        ys, xs : slices (Integrate-mode region)
        best_only : only the best candidate per position (False = all n_best,
            the 'heat map' mode)
        Returns (xy (M, 2), corr (M,)) for candidates matching `phase`,
        uniformly subsampled to at most max_points.
        """
        q = self.quats[ys, xs]
        c = self.corr[ys, xs]
        p = self.phase_idx[ys, xs]
        if best_only:
            q, c, p = q[..., :1, :], c[..., :1], p[..., :1]
        q = q.reshape(-1, 4)
        c = c.reshape(-1)
        p = p.reshape(-1)
        sel = p == phase
        q, c = q[sel], c[sel]
        if len(q) == 0:
            return np.empty((0, 2)), np.empty((0,))
        if len(q) > max_points:
            stride = int(np.ceil(len(q) / max_points))
            q, c = q[::stride], c[::stride]
        from orix.quaternion import Rotation
        x, y = ipf_xy_for_rotations(Rotation(q), self.orix_phase(phase),
                                    direction)
        return np.stack([x, y], axis=1), c

    # ── 3D IPF (beam direction + in-plane tangent) ────────────────────────────

    def ipf_xyz(self, iy: int, ix: int, n: int = 0, direction: str = "z"):
        """
        Full-orientation glyph data for the 3D view at one position.

        Returns (v (3,), tangent (3,), phase_idx int):
        v       — rotation * direction folded into the fundamental sector
                  (unit vector — the point on the sphere, same as the 2D IPF)
        tangent — the in-plane reference direction folded by the SAME
                  symmetry operation and projected onto the tangent plane at
                  v.  This is the information the 2D IPF discards: two
                  orientations with equal v but different in-plane rotation
                  get different tangents.
        """
        from orix.quaternion import Rotation
        from orix.vector import Vector3d

        rot = Rotation(self.quats[iy, ix, n])
        pidx = int(self.phase_idx[iy, ix, n])
        pg = self.orix_phase(pidx).point_group

        d = _direction_vector(direction)
        # In-plane reference: any direction orthogonal to d
        ref = Vector3d.xvector() if str(direction).lower() != "x" \
            else Vector3d.yvector()

        v = rot * d
        u = rot * ref
        v_fs = v.in_fundamental_sector(pg)

        # Find the symmetry operation that folded v into the sector and apply
        # the same one to u, so the tangent is consistent with the point.
        sym_v = (pg.outer(v)).unit
        target = v_fs.unit.data.ravel()
        diffs = np.linalg.norm(sym_v.data.reshape(-1, 3) - target, axis=1)
        op = pg[int(np.argmin(diffs))]
        u_fs = (op * u).unit

        v_arr = v_fs.unit.data.ravel()
        u_arr = u_fs.data.ravel()
        tangent = u_arr - np.dot(u_arr, v_arr) * v_arr
        norm = np.linalg.norm(tangent)
        if norm > 1e-9:
            tangent = tangent / norm
        return v_arr.astype(float), tangent.astype(float), pidx

    # ── Save / load ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Compressed .npz — small, self-contained, no library needed."""
        axes_meta = []
        for ax in (self.nav_axes or []):
            axes_meta.append(dict(
                scale=float(getattr(ax, "scale", 1.0)),
                offset=float(getattr(ax, "offset", 0.0)),
                size=int(getattr(ax, "size", 0)),
                units=str(getattr(ax, "units", "") or ""),
                name=str(getattr(ax, "name", "") or ""),
            ))
        meta = dict(phases=self.phases, params=self.params,
                    nav_axes=axes_meta)
        np.savez_compressed(
            path,
            quats=self.quats,
            corr=self.corr,
            phase_idx=self.phase_idx,
            mirror=self.mirror,
            meta_json=np.frombuffer(
                json.dumps(meta, default=str).encode("utf-8"), dtype=np.uint8
            ),
        )

    @classmethod
    def load(cls, path: str) -> "SpyDEOrientationMap":
        from spyde.signals.diffraction_vectors import _AxisLite
        with np.load(path) as z:
            quats = z["quats"].astype(np.float32)
            corr = z["corr"].astype(np.float32)
            phase_idx = z["phase_idx"].astype(np.int16)
            mirror = z["mirror"].astype(np.int8)
            meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
        nav_axes = [_AxisLite(**a) for a in meta.get("nav_axes", [])] or None
        return cls(
            quats=quats, corr=corr, phase_idx=phase_idx, mirror=mirror,
            phases=list(meta.get("phases", [])),
            nav_axes=nav_axes,
            params=meta.get("params", {}) or {},
        )

# ─────────────────────────────────────────────────────────────────────────
# Vector orientation mapping
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class VectorOrientationResult:
    """Per-position orientation + strain maps from a vector-OM run."""
    quats: np.ndarray           # (ny, nx, 4) float32
    phase_idx: np.ndarray       # (ny, nx) int16
    theta: np.ndarray           # (ny, nx) float32 (rad)
    strain: np.ndarray          # (ny, nx, 3) float32 [exx, eyy, exy]
    residual: np.ndarray        # (ny, nx) float32
    friedel_asym: np.ndarray    # (ny, nx) float32
    n_matched: np.ndarray       # (ny, nx) int16
    coarse_score: np.ndarray    # (ny, nx) float32
    phases_meta: list
    nav_shape: tuple
    params: dict = field(default_factory=dict)
    # Provenance record ({"action", "params", "spyde_version"}) — same dict
    # convention as commit._stamp_provenance (script/app interchangeable).
    provenance: Optional[dict] = None

    def strain_map(self, component: str = "exx") -> np.ndarray:
        idx = {"exx": 0, "eyy": 1, "exy": 2}[component]
        return self.strain[..., idx]

    def dilatation_map(self) -> np.ndarray:
        return self.strain[..., 0] + self.strain[..., 1]

    def shear_map(self) -> np.ndarray:
        return self.strain[..., 2]

    def smoothed_strain(self, method: str = "tv", weight: float = 0.03,
                        size: int = 3) -> np.ndarray:
        """(ny, nx, 3) edge-preserving denoised strain field.

        The per-pattern strain has a ~0.02 noise floor (peak-finding limited).
        Neighbouring positions share the true strain, so field-level denoising
        recovers it. Benchmarked (harness: ``spyde/tests/benchmark_vector_orientation.py``):

          - ``method="tv"`` (default) — total-variation (Chambolle). Most robust;
            the gap over the raw fit *widens* with noise/dropout (6x better at
            high noise) because its piecewise-constant prior matches grains.
            ``weight`` ≈ λ, higher = smoother.
          - ``method="median"`` — median filter of ``size``. Good at low noise,
            plateaus as noise rises. No skimage dependency.

        Per-pattern re-fitting with smoothed seeds (iterated / joint) was tried
        and is WORSE — the affine re-absorbs noise, undoing the smoothing. So
        this is strictly a post-process; the raw ``strain`` is always kept.
        NaNs (unfit positions) are preserved.
        """
        comp_nan = [np.isnan(self.strain[..., c]) for c in range(3)]
        if method == "tv":
            try:
                from skimage.restoration import denoise_tv_chambolle
                out = np.empty_like(self.strain)
                for c in range(self.strain.shape[-1]):
                    comp = self.strain[..., c].astype(float)
                    fill = np.nanmedian(comp) if np.isnan(comp).any() else 0.0
                    filled = np.where(np.isnan(comp), fill, comp)
                    out[..., c] = denoise_tv_chambolle(filled, weight=weight)
                    out[..., c][comp_nan[c]] = np.nan
                return out
            except Exception:
                method = "median"  # skimage missing → fall back
        from scipy.ndimage import median_filter
        out = np.empty_like(self.strain)
        for c in range(self.strain.shape[-1]):
            comp = self.strain[..., c]
            filled = np.where(np.isnan(comp), np.nanmedian(comp), comp)
            out[..., c] = median_filter(filled, size=size)
            out[..., c][comp_nan[c]] = np.nan
        return out

    def to_orientation_map(self):
        """Wrap as a SpyDEOrientationMap (n_best=1) for IPF/correlation maps,
        save/load, and the existing orientation-map machinery. The vector path's
        strain stays on this result object; the OM container handles orientation."""
        ny, nx = self.nav_shape
        return SpyDEOrientationMap(
            quats=self.quats[:, :, np.newaxis, :],
            corr=self.coarse_score[:, :, np.newaxis].astype(np.float32),
            phase_idx=self.phase_idx[:, :, np.newaxis].astype(np.int16),
            mirror=np.ones((ny, nx, 1), np.int8),
            phases=self.phases_meta,
            params=dict(self.params),
            display_confidence=True,
        )

    def ipf_color_map(self, direction: str = "z") -> np.ndarray:
        """(ny, nx, 3) uint8 IPF color map of the best orientation per position."""
        return self.to_orientation_map().ipf_color_map(direction)


# ─────────────────────────────────────────────────────────────────────────
# Orientation files (EDAX .ang, Oxford/Bruker .ctf)
# ─────────────────────────────────────────────────────────────────────────

#: The quality columns of an orientation file, by the name orix gives each,
#: and the label each is shown under, in the order they are shown.
QUALITY_COLUMNS = (
    ("ci", "CI"), ("iq", "IQ"), ("fit", "Fit"),
    ("MAD", "MAD"), ("BC", "BC"), ("BS", "BS"),
)


@dataclass
class OrientationFile:
    """What an orientation file holds, on a square grid."""

    orientation_map: SpyDEOrientationMap
    #: ``(rows, columns)`` int16 — index into ``orientation_map.phases``; -1
    #: where the file has no indexed point.
    phase_index: np.ndarray
    #: A data-free signal whose navigation axes are the grid, in the file's
    #: step and units (:func:`grid_signal`).
    grid: object
    #: ``[(label, (rows, columns) float32)]`` — NaN where nothing was measured.
    quality: list = field(default_factory=list)
    hexagonal: bool = False


def grid_signal(shape, steps, units: str, title: str = ""):
    """A data-free signal whose navigation axes are a ``(rows, columns)``
    grid at ``(x, y)`` *steps*, so a map drawn over it reads in the file's
    units with a scale bar."""
    import hyperspy.api as hs

    signal = hs.signals.BaseSignal(np.zeros(shape, np.uint8)).T
    for axis, name, step in zip(signal.axes_manager.navigation_axes, ("x", "y"), steps):
        axis.scale, axis.units, axis.name = float(step), units, name
    signal.metadata.General.title = title
    return signal


def _orientation_file_index(path, crystal_map):
    """``(index, steps, hexagonal)``: for each square-grid point the index of
    the file's point shown there (-1 for none), and the grid's ``(x, y)``
    step. A hexagonal scan is resampled exactly as its pattern file is
    (:func:`spyde.external.rsciio_edax._grid.hexagonal_square_index`)."""
    from spyde.external.rsciio_edax._grid import (
        hexagonal_square_index, read_grid, square_grid_index,
    )

    recorded = read_grid(path)
    x = np.asarray(crystal_map.x, float)
    y = crystal_map.y
    y = np.zeros_like(x) if y is None else np.asarray(y, float)
    if recorded is not None and recorded.hexagonal:
        if recorded.n_points != len(x):
            raise ValueError(f"its header gives a hexagonal grid of {recorded.n_points} "
                             f"points, but it holds {len(x)}")
        index = hexagonal_square_index(recorded.rows, recorded.columns_odd,
                                       recorded.columns_even)
        return index, (recorded.x_step, recorded.x_step), True
    x_step = recorded.x_step if recorded is not None else float(crystal_map.dx)
    y_step = recorded.y_step if recorded is not None else float(crystal_map.dy)
    return square_grid_index(x, y, x_step, y_step), (x_step, y_step), False


def read_orientation_file(path: str) -> OrientationFile:
    """Read an ``.ang`` or ``.ctf`` onto a square grid.

    The phases are the header's, each colored by its point group's Laue
    group like every orientation map. The Euler angles are taken as written:
    EDAX's maps colored this way match OIM's own IPF exports."""
    import os

    from orix import io as orix_io
    from orix.quaternion import Rotation

    try:
        crystal_map = orix_io.load(path)
    except Exception as e:
        raise ValueError(f"could not read its orientation table ({e})") from e

    index, steps, hexagonal = _orientation_file_index(path, crystal_map)
    measured = index >= 0
    take = np.where(measured, index, 0)
    rows, columns = index.shape

    phases, phase_of_id = [], {}
    for phase_id, phase in crystal_map.phases:
        if int(phase_id) < 0:
            continue
        point_group = phase.point_group
        phase_of_id[int(phase_id)] = len(phases)
        phases.append({"name": str(phase.name or f"phase {phase_id}"),
                       "point_group": point_group.name if point_group is not None else "1"})
    if not phases:
        raise ValueError("the file names no phase")
    ids = np.asarray(crystal_map.phase_id, int)
    phase_per_point = np.array([phase_of_id.get(int(i), -1) for i in ids], np.int16)
    phase_index = np.where(measured, phase_per_point[take], -1).astype(np.int16)

    quats = np.asarray(crystal_map.rotations.data, np.float32)[take]
    quats = quats.reshape(rows, columns, 1, 4)
    quats[~measured] = Rotation.identity().data.astype(np.float32)

    quality = []
    for column, label in QUALITY_COLUMNS:
        values = crystal_map.prop.get(column)
        if values is None:
            continue
        values = np.asarray(values, np.float32)
        if values.size == 0 or np.all(values == values[0]):
            continue                  # a constant column draws a blank chip
        quality.append((label, np.where(measured, values[take], np.nan).astype(np.float32)))

    title = os.path.splitext(os.path.basename(path))[0]
    grid = grid_signal((rows, columns), steps, str(crystal_map.scan_unit or "um"), title)
    confidence = next((m for label, m in quality if label == "CI"), None)
    corr = (np.nan_to_num(confidence) if confidence is not None
            else (phase_index >= 0).astype(np.float32))
    orientation_map = SpyDEOrientationMap(
        quats=quats,
        corr=corr.reshape(rows, columns, 1).astype(np.float32),
        phase_idx=phase_index.reshape(rows, columns, 1),
        mirror=np.ones((rows, columns, 1), np.int8),
        phases=phases,
        nav_axes=list(grid.axes_manager.navigation_axes),
        params={"action": "Open orientation file", "file": os.path.basename(path),
                "hexagonal_grid": hexagonal},
    )
    return OrientationFile(orientation_map, phase_index, grid, quality, hexagonal)
