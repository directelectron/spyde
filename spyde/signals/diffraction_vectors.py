from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import ClassVar, List, Optional

# _AxisLite lives in ragged_store now; re-exported here for its existing
# importers (orientation_map, dense_diffraction_vectors, tests, …).
from spyde.signals.ragged_store import RaggedStore, _AxisLite  # noqa: F401


def snapshot_axes(axes):
    """Frozen records of *axes*: the calibration the vector values were
    measured in.

    Vectors store numbers in their detector's units. Holding the dataset's
    own axis objects instead tied those numbers to whatever the dataset shows
    now: the units toggle relabels and rescales the axes in place, so vectors
    found in Å⁻¹ read as nm⁻¹ afterwards — ten times short — and a scale edit
    moved every drawn marker off its disk."""
    if axes is None:
        return None
    return [_AxisLite(scale=float(axis.scale), offset=float(axis.offset),
                      size=int(axis.size), units=str(getattr(axis, "units", "") or ""),
                      name=str(getattr(axis, "name", "") or ""))
            for axis in axes]

# Column indices — never use bare integer literals outside this module
COL_NAV_X     = 0
COL_NAV_Y     = 1
COL_KX        = 2
COL_KY        = 3
COL_TIME      = 4   # -1.0 for 4D datasets (no time axis)
COL_INTENSITY = 5
# How sure the detector is that a disk is there, 0..1 (the network's heatmap
# peak). NaN for detectors that do not measure it (NXCORR, DoG).
COL_CONFIDENCE = 6
# One standard deviation of the centre, in the same units as kx/ky. NaN for
# detectors that do not measure it. See spyde.models.centre.positional_sigma.
COL_SIGMA     = 7
N_COLS        = 8

# Canonical, positional names for the flat_buffer columns — the single source of
# truth for "what is in column k". Written into a saved file's metadata
# (like pyxem's DiffractionVectors2D `VectorMetadata.column_names`) so an external
# reader can interpret the dense (N, 8) buffer without SpyDE on the path.
COLUMN_NAMES = ("nav_x", "nav_y", "kx", "ky", "time", "intensity", "confidence", "sigma")
# Buffers written before confidence/sigma existed have the first six columns.
LEGACY_N_COLS = 6


def with_all_columns(flat_buffer: np.ndarray) -> np.ndarray:
    """``flat_buffer`` with every current column: a legacy (N, 6) buffer gains
    NaN confidence and sigma; a current one is returned unchanged (same object)."""
    flat_buffer = np.asarray(flat_buffer)
    if flat_buffer.ndim == 2 and flat_buffer.shape[1] == LEGACY_N_COLS:
        padded = np.full((flat_buffer.shape[0], N_COLS), np.nan, dtype=np.float32)
        padded[:, :LEGACY_N_COLS] = flat_buffer
        return padded
    return flat_buffer


def _build_nav_offsets(
    flat_buffer: np.ndarray,
    full_nav_shape: tuple,
) -> List[np.ndarray]:
    """
    Build the multi-level CSR index from a sorted flat_buffer.

    The flat_buffer must be sorted outermost-nav-dim first (e.g. t → iy → ix).

    Thin wrapper over the RaggedStore builders: picks the vectors' index
    columns by rank (the ``time = -1`` 4-D sentinel clamps to 0, as always),
    builds the leaf level by bincount, and derives the outer levels as
    ZERO-COPY strided views of it (element-for-element identical to the
    historically materialised arrays — the grid is rectangular, so
    ``level[k] == leaf[::prod(inner dims)]``).

    Layout
    ------
    Returns one offsets array per navigation dimension, outermost first; only
    the innermost level (over all leaf positions) stores variable-length
    counts.

    Lookup for nav indices (i0, i1, …, iN) where N = len(full_nav_shape):
        flat_pos = i0 * stride[0] + i1 * stride[1] + … + iN
        s = nav_offsets[-1][flat_pos]
        e = nav_offsets[-1][flat_pos + 1]
        return flat_buffer[s:e]

    The outer arrays (nav_offsets[0..N-2]) serve the partial-index API
    (slice_at(t) → all vectors at time t, O(1)):
        nav_offsets[k][i] = sum of vectors in all leaf positions with outer
                            index < i along dimension k.

    For full_nav_shape = (nav_y, nav_x):
        nav_offsets = [y_vec_offsets (nav_y+1,), x_vec_offsets (nav_y*nav_x+1,)]
    For full_nav_shape = (n_t, nav_y, nav_x):
        nav_offsets = [t_vec_offsets (n_t+1,),
                       y_vec_offsets (n_t*nav_y+1,),
                       x_vec_offsets (n_t*nav_y*nav_x+1,)]
    """
    from spyde.signals.ragged_store import build_leaf_offsets, derive_levels

    n_dims = len(full_nav_shape)
    if n_dims == 2:
        col_seq = [COL_NAV_Y, COL_NAV_X]
    elif n_dims == 3:
        col_seq = [COL_TIME, COL_NAV_Y, COL_NAV_X]
    else:
        raise NotImplementedError("nav_offsets for >3 nav dims requires explicit outer columns")

    if len(flat_buffer) == 0:
        index_arrays = [np.zeros(0, dtype=np.int64)] * n_dims
    else:
        index_arrays = [flat_buffer[:, c] for c in col_seq]
    leaf = build_leaf_offsets(index_arrays, full_nav_shape)
    return derive_levels(leaf, full_nav_shape)


def _render_disks_block(
    rows: np.ndarray,
    block_nav_shape: tuple,
    sig_hw: tuple,
    x_scale: float,
    x_offset: float,
    y_scale: float,
    y_offset: float,
    radius_px: float,
    origin: tuple,
) -> np.ndarray:
    """
    Rasterise diffraction vectors into dense frames of flat disks.

    Module-level (not a method) so dask tasks pickle only the small `rows`
    slice, never the whole SpyDEDiffractionVectors object.

    Parameters
    ----------
    rows : (N, N_COLS) flat-buffer rows whose nav coords fall inside this block
    block_nav_shape : nav shape of the block — (ny, nx) or (nt, ny, nx)
    sig_hw : (H, W) frame shape in pixels
    x_scale, x_offset, y_scale, y_offset : signal-axis calibration
        (kx ↔ frame column via axis 0, ky ↔ frame row via axis 1)
    radius_px : disk radius in pixels (the detection kernel radius)
    origin : global nav index of the block's first position (same length as
        block_nav_shape) — used to localise each row's nav coords

    Each vector is drawn as a filled disk whose value is the vector's
    intensity; overlapping disks keep the max.
    """
    H, W = int(sig_hw[0]), int(sig_hw[1])
    out = np.zeros(tuple(int(s) for s in block_nav_shape) + (H, W), dtype=np.float32)
    if rows is None or len(rows) == 0:
        return out

    r = max(1, int(round(radius_px)))
    yy, xx = np.ogrid[-r: r + 1, -r: r + 1]
    disk = (yy * yy + xx * xx) <= r * r

    nd = len(block_nav_shape)
    iy = rows[:, COL_NAV_Y].astype(np.int64) - int(origin[-2])
    ix = rows[:, COL_NAV_X].astype(np.int64) - int(origin[-1])
    if nd == 3:
        it = rows[:, COL_TIME].astype(np.int64)
        it = np.where(it < 0, 0, it) - int(origin[0])
    cy = np.rint((rows[:, COL_KY] - y_offset) / y_scale).astype(np.int64)
    cx = np.rint((rows[:, COL_KX] - x_offset) / x_scale).astype(np.int64)
    inten = rows[:, COL_INTENSITY]

    for i in range(len(rows)):
        fy0, fx0 = int(cy[i]) - r, int(cx[i]) - r
        fy1, fx1 = fy0 + 2 * r + 1, fx0 + 2 * r + 1
        gy0, gx0 = max(0, fy0), max(0, fx0)
        gy1, gx1 = min(H, fy1), min(W, fx1)
        if gy0 >= gy1 or gx0 >= gx1:
            continue
        pos = (int(it[i]), int(iy[i]), int(ix[i])) if nd == 3 else (int(iy[i]), int(ix[i]))
        # rows are pre-sliced to this block, but guard against stragglers
        if any(p < 0 or p >= s for p, s in zip(pos, block_nav_shape)):
            continue
        d = disk[gy0 - fy0: gy1 - fy0, gx0 - fx0: gx1 - fx0]
        sub = out[pos][gy0:gy1, gx0:gx1]
        np.maximum(sub, np.where(d, np.float32(inten[i]), np.float32(0.0)), out=sub)
    return out


@dataclass
class SpyDEDiffractionVectors(RaggedStore):
    """
    Flat-buffer CSR storage for diffraction vectors across a scan.

    flat_buffer : (N_total, N_COLS) float32
        columns: [nav_x, nav_y, kx, ky, time, intensity]
        Sorted outermost-nav-dim first: (t, iy, ix) for 5D; (iy, ix) for 4D.
        time = -1.0 for 4D datasets.

    nav_offsets : list of (M_k + 1,) int64 arrays, one per nav dimension
        Multi-level CSR index, outermost dimension first.
        Lookup pattern — slice for nav indices (i0, i1, …, iN):
            row = 0
            for k, idx in enumerate(nav_indices):
                row = nav_offsets[k][row] + idx
            s, e = nav_offsets[-1][row], nav_offsets[-1][row + 1]
            return flat_buffer[s:e]

        4D (nav_y, nav_x)         → [y_offsets (nav_y+1,),
                                      x_offsets (nav_y*nav_x+1,)]
        5D (n_t, nav_y, nav_x)    → [t_offsets (n_t+1,),
                                      y_offsets (n_t*nav_y+1,),
                                      x_offsets (n_t*nav_y*nav_x+1,)]

    nav_shape      : (nav_y, nav_x) — always the innermost 2-D spatial grid
    full_nav_shape : all nav dimensions, outermost first

    offsets : (nav_y*nav_x + 1,) int64
        Legacy single-level spatial CSR (kept for backward compat with 4D code).
        For 5D this is None; use nav_offsets[-1] via slice_at() instead.

    Virtual imaging
    ---------------
    virtual_image_from_roi(cx, cy, r_outer, r_inner, t, intensity_weighted)
        Uses nav_offsets to isolate the requested time-step slice in O(1),
        then does O(N_frame) vectorised distance test — no full-buffer scan.

    virtual_image_series(cx, cy, r_outer, r_inner)
        Returns (n_t, nav_y, nav_x) in one O(N_total) pass.

    GPU path
    --------
    upload_to_gpu() — pins flat_buffer to CUDA; subsequent VVI calls use the
        custom CUDA kernel (one thread per vector, atomicAdd into nav grid).
        Falls back to numpy when CUDA is unavailable.
    """

    # The packed-buffer column order IS the ABI (COL_* indexed straight into
    # numpy slices and GPU tensors) — agreement with COLUMN_NAMES/COL_* is
    # asserted at import, right below the class.
    columns_schema: ClassVar[tuple] = tuple((n, "f4") for n in COLUMN_NAMES)

    flat_buffer:    np.ndarray          # (N_total, N_COLS) float32
    nav_offsets:    List[np.ndarray]    # outermost-first CSR levels
    nav_shape:      tuple               # (nav_y, nav_x)
    full_nav_shape: tuple               # all nav dims outermost-first
    sig_shape:      tuple
    sig_axes:       object
    kernel_radius_px:   float
    kernel_radius_data: float
    # Legacy single-level offsets for 4D backward compat (None for 5D+)
    offsets: Optional[np.ndarray] = field(default=None)
    params:  dict = field(default_factory=dict)
    # Navigation-axis (scan-step) calibration, outermost-first. Duck-typed
    # axis records (e.g. _AxisLite). Optional: the Find-Vectors path copies these
    # from the source signal onto the result tree, but standalone save/load needs
    # them carried with the vectors so the reloaded scan grid is calibrated.
    nav_axes: object = field(default_factory=list)
    # Provenance record ({"action", "params", "spyde_version"}) — the same dict
    # convention commit._stamp_provenance uses, so scripted (spyde.api) results
    # and committed trees carry interchangeable records.
    provenance: Optional[dict] = field(default=None)
    #: Å⁻¹ per unit of the stored values, fixed when the vectors were found
    #: (None for vectors that predate it: their axes' label is read instead,
    #: see ``reciprocal_units.vector_unit_factor``). Needed where the label
    #: cannot say — vectors found with the detector shown in pixels or mrad.
    inverse_angstrom_per_unit: Optional[float] = field(default=None)
    _dense_cache: Optional[np.ndarray] = field(default=None, repr=False)
    _kdtree:      Optional[object]     = field(default=None, repr=False)
    _gpu_buffer:  Optional[object]     = field(default=None, repr=False)  # torch.Tensor on CUDA

    def __post_init__(self):
        """Wire the RaggedStore base state over the SAME memory the dataclass
        fields hold — pure aliasing, no copies, no rebuilt arrays.

        The base's leaf offsets alias ``nav_offsets[-1]`` and its packed
        backing IS ``flat_buffer``; the level list is the stored
        ``nav_offsets`` list itself (kept verbatim — tests construct with
        hand-built lists, including a degenerate outer level, and those stay
        the source of truth for this instance). The subclass field ``offsets``
        keeps its legacy 4-D-only semantics (None for 5-D) and shadows the
        base's public alias; base internals never read it. Identity aliasing
        is what keeps pickling size and the 4-D
        ``offsets is nav_offsets[-1]`` relationship unchanged.
        """
        self.flat_buffer = with_all_columns(self.flat_buffer)
        self.sig_axes = snapshot_axes(self.sig_axes)
        self._packed = self.flat_buffer
        self._columns = None
        self._levels = self.nav_offsets
        self._offsets = self.nav_offsets[-1] if len(self.nav_offsets or []) else None
        self._index_columns = (
            ("time", "nav_y", "nav_x") if len(self.full_nav_shape) == 3
            else ("nav_y", "nav_x"))
        self._finalized = True
        self._staged = None
        self._staged_packed = None
        self._staged_rows = 0
        self._append_lock = None

    # ── Internal helpers ──────────────────────────────────────────────────────
    # _flat_pos and _slice_flat are inherited from RaggedStore: the base's
    # packed backing IS flat_buffer and its levels ARE the stored nav_offsets
    # list (see __post_init__), so the inherited bodies read the same memory
    # the historical methods did.

    def _frame_slice(self, t: int) -> np.ndarray:
        """
        For 5D: return flat_buffer[t_start:t_end] in O(1) using nav_offsets[0].
        nav_offsets[0] stores cumulative vector counts per time step.
        For 4D: return the full flat_buffer.
        """
        if self.n_time == 0:
            return self.flat_buffer
        t_start = int(self.nav_offsets[0][t])
        t_end   = int(self.nav_offsets[0][t + 1])
        return self.flat_buffer[t_start:t_end]

    # ── Public indexing API ───────────────────────────────────────────────────

    def slice_at(self, *nav_indices: int) -> np.ndarray:
        """
        Return the (N, N_COLS) flat_buffer slice at the given nav indices.

        Partial indexing (fewer indices than nav dims) uses the outer-level
        vector offsets for an O(1) slice of the flat buffer.

        Examples
        --------
        4D: vecs.slice_at(iy, ix)        — same as at(iy, ix)
        5D: vecs.slice_at(t, iy, ix)     — vectors at one time+position
            vecs.slice_at(t)             — all vectors at time step t (O(1))
            vecs.slice_at(t, iy)         — all vectors at time t, row iy (O(1))
        """
        s, e = self._prefix_row_range(nav_indices)
        return self.flat_buffer[s:e]

    def at(self, iy: int, ix: int) -> np.ndarray:
        """(N, N_COLS) slice at spatial position (iy, ix) across ALL time steps.
        For 4D equivalent to slice_at(iy, ix) — O(1).
        For 5D returns vectors from all t at (iy, ix) — O(N_frame * n_t) scan.
        For 5D per-time access use slice_at(t, iy, ix) instead."""
        if self.n_time == 0:
            return self._slice_flat((iy, ix))
        # 5D: (iy, ix) is spread across time steps in the sorted buffer.
        # Use legacy spatial offsets if available (built for 4D only).
        if self.offsets is not None:
            i = iy * self.nav_shape[1] + ix
            return self.flat_buffer[self.offsets[i]: self.offsets[i + 1]]
        # Collect from each time step using the full index
        chunks = [self._slice_flat((t, iy, ix)) for t in range(self.n_time)]
        chunks = [c for c in chunks if len(c) > 0]
        return np.concatenate(chunks) if chunks else self.flat_buffer[:0]

    def at_t(self, iy: int, ix: int, t: int) -> np.ndarray:
        """(N, N_COLS) slice at spatial position (iy, ix) for time step t. O(1)."""
        if self.n_time > 0:
            return self._slice_flat((t, iy, ix))
        return self.at(iy, ix)  # 4D: no time axis

    def kxy_at(self, iy: int, ix: int) -> np.ndarray:
        """(N, 2) [kx, ky] at (iy, ix) across all time steps."""
        return self.at(iy, ix)[:, COL_KX:COL_KY + 1]

    def at_nav(self, iy: int, ix: int, lead: tuple = ()) -> np.ndarray:
        """(N, N_COLS) slice at the FULL nav position.

        ``lead`` holds the outer nav coords above the 2-D scan (e.g. the stack /
        time index of a 5-D dataset), in outermost-first data order. With no lead
        this is :meth:`at` (all outer steps for 4-D); with a lead it is the single
        ``(*lead, iy, ix)`` position — the right behaviour when a 5-D stack's
        navigator is parked on one slice."""
        lead = tuple(int(v) for v in (lead or ()))
        if not lead:
            return self.at(iy, ix)
        # full_nav_shape is (outer…, nav_y, nav_x); the lead fills the outer dims.
        if len(lead) != len(self.full_nav_shape) - 2:
            # Mismatch (e.g. stale higher-grid position) → fall back to all-steps.
            return self.at(iy, ix)
        return self._slice_flat((*lead, iy, ix))

    def kxy_at_nav(self, iy: int, ix: int, lead: tuple = ()) -> np.ndarray:
        """(N, 2) [kx, ky] at the full nav position (see :meth:`at_nav`)."""
        return self.at_nav(iy, ix, lead)[:, COL_KX:COL_KY + 1]

    def intensities_at(self, iy: int, ix: int) -> np.ndarray:
        return self.at(iy, ix)[:, COL_INTENSITY]

    @property
    def n_time(self) -> int:
        """Number of time steps; 0 if 4D."""
        return self.full_nav_shape[0] if len(self.full_nav_shape) == 3 else 0

    def count_map(self) -> np.ndarray:
        """(nav_y, nav_x) int32 — total vector count per spatial position."""
        nav_y, nav_x = self.nav_shape
        x_off = self.nav_offsets[-1]  # innermost level over all (t,iy,ix) or (iy,ix)
        if self.n_time == 0:
            return np.diff(x_off).reshape(nav_y, nav_x).astype(np.int32)
        # 5D: sum over time steps at each spatial position
        # x_off has length n_t * nav_y * nav_x + 1
        counts_all = np.diff(x_off).reshape(self.n_time, nav_y, nav_x)
        return counts_all.sum(axis=0).astype(np.int32)

    def count_map_series(self) -> np.ndarray:
        """(n_outer, nav_y, nav_x) int32 — per-slice vector count map.

        For 4-D (no outer dim) returns (1, nav_y, nav_x). The outer axis is the
        stack / time dimension; this is the natural navigator for a 5-D stack
        (scrub the stack axis → that slice's spatial counts)."""
        nav_y, nav_x = self.nav_shape
        return self.counts().reshape(
            max(1, self.n_time), nav_y, nav_x).astype(np.int32)

    def count_map_at_t(self, t: int) -> np.ndarray:
        """(nav_y, nav_x) int32 — vector count at time step t.

        The innermost offsets (``nav_offsets[-1]``) hold one entry per
        (t, iy, ix) leaf + 1, so ``diff`` reshaped to (n_t, nav_y, nav_x) is the
        per-slice count map directly — just index t. (The previous version tried
        to walk ``nav_offsets[0]`` as ROW indices, but that level stores cumulative
        VECTOR counts, so ``y_off[6583263]`` went out of bounds on real data.)"""
        if self.n_time == 0:
            return self.count_map()
        t = int(np.clip(t, 0, self.n_time - 1))
        return self.count_map_series()[t]

    # flatten() is inherited from RaggedStore (the packed backing IS
    # flat_buffer, so it returns the same (N_total, N_COLS) object it always did).

    # ── Virtual imaging ───────────────────────────────────────────────────────

    def _vvi_on_buf(
        self,
        buf: np.ndarray,
        cx: float,
        cy: float,
        r_outer: float,
        r_inner: float,
        intensity_weighted: bool,
    ) -> np.ndarray:
        """Core VVI logic on an arbitrary sub-buffer. Returns flat (nav_y*nav_x,)."""
        nav_y, nav_x = self.nav_shape
        out = np.zeros(nav_y * nav_x, dtype=np.float32)
        if len(buf) == 0:
            return out
        kx = buf[:, COL_KX]
        ky = buf[:, COL_KY]
        dist2 = (kx - cx) ** 2 + (ky - cy) ** 2
        mask = dist2 <= r_outer * r_outer
        if r_inner > 0:
            mask &= dist2 > r_inner * r_inner
        if mask.any():
            flat_nav = (
                buf[mask, COL_NAV_Y].astype(np.int32) * nav_x
                + buf[mask, COL_NAV_X].astype(np.int32)
            )
            if intensity_weighted:
                np.add.at(out, flat_nav, buf[mask, COL_INTENSITY])
            else:
                np.add.at(out, flat_nav, 1.0)
        return out

    def virtual_image_from_roi(
        self,
        cx: float,
        cy: float,
        r_outer: float,
        r_inner: float = 0.0,
        t: Optional[int] = None,
        intensity_weighted: bool = True,
    ) -> np.ndarray:
        """
        Build a (nav_y, nav_x) virtual image for a circular (annular) ROI.

        For 5D datasets, t= isolates a single time frame in O(1) using
        nav_offsets[0] — only that frame's ~N_frame vectors are processed,
        not the full N_total buffer.

        Parameters
        ----------
        cx, cy  : ROI centre in calibrated units (Å⁻¹)
        r_outer : outer radius
        r_inner : inner radius (0 = filled disk)
        t       : time step index (5D only); None = all frames
        intensity_weighted : sum raw disk intensities (True) or count (False)
        """
        if len(self.flat_buffer) == 0:
            return np.zeros(self.nav_shape, dtype=np.float32)
        buf = self._frame_slice(t) if t is not None else self.flat_buffer
        return self._vvi_on_buf(buf, cx, cy, r_outer, r_inner, intensity_weighted).reshape(self.nav_shape)

    def _vvi_rect_on_buf(self, buf, x0, x1, y0, y1, intensity_weighted):
        """Core rectangular VVI on a sub-buffer. Returns flat (nav_y*nav_x,)."""
        nav_y, nav_x = self.nav_shape
        out = np.zeros(nav_y * nav_x, dtype=np.float32)
        if len(buf) == 0:
            return out
        kx = buf[:, COL_KX]; ky = buf[:, COL_KY]
        mask = (kx >= x0) & (kx < x1) & (ky >= y0) & (ky < y1)
        if mask.any():
            flat_nav = (buf[mask, COL_NAV_Y].astype(np.int32) * nav_x
                        + buf[mask, COL_NAV_X].astype(np.int32))
            if intensity_weighted:
                np.add.at(out, flat_nav, buf[mask, COL_INTENSITY])
            else:
                np.add.at(out, flat_nav, 1.0)
        return out

    def virtual_image_from_rect(
        self, x0: float, y0: float, x1: float, y1: float,
        t: Optional[int] = None, intensity_weighted: bool = True,
    ) -> np.ndarray:
        """Build a (nav_y, nav_x) virtual image for a rectangular detector ROI
        spanning kx in [x0, x1), ky in [y0, y1) (calibrated Å⁻¹)."""
        if len(self.flat_buffer) == 0:
            return np.zeros(self.nav_shape, dtype=np.float32)
        lo_x, hi_x = (x0, x1) if x0 <= x1 else (x1, x0)
        lo_y, hi_y = (y0, y1) if y0 <= y1 else (y1, y0)
        buf = self._frame_slice(t) if t is not None else self.flat_buffer
        return self._vvi_rect_on_buf(
            buf, lo_x, hi_x, lo_y, hi_y, intensity_weighted).reshape(self.nav_shape)

    def virtual_image_series(
        self,
        cx: float,
        cy: float,
        r_outer: float,
        r_inner: float = 0.0,
        intensity_weighted: bool = True,
    ) -> np.ndarray:
        """
        Build a (n_t, nav_y, nav_x) virtual image series.

        For 4D returns (1, nav_y, nav_x).
        Uses nav_offsets[0] to iterate frames without scanning the full buffer.
        O(N_total) total — each vector visited exactly once.
        """
        nav_y, nav_x = self.nav_shape
        n_t = max(1, self.n_time)
        out = np.zeros((n_t, nav_y * nav_x), dtype=np.float32)

        if len(self.flat_buffer) == 0:
            return out.reshape(n_t, nav_y, nav_x)

        if self.n_time == 0:
            out[0] = self._vvi_on_buf(
                self.flat_buffer, cx, cy, r_outer, r_inner, intensity_weighted
            )
        else:
            for t in range(self.n_time):
                buf = self._frame_slice(t)
                out[t] = self._vvi_on_buf(buf, cx, cy, r_outer, r_inner, intensity_weighted)

        return out.reshape(n_t, nav_y, nav_x)

    def virtual_image_series_rect(
        self, x0: float, y0: float, x1: float, y1: float,
        intensity_weighted: bool = True,
    ) -> np.ndarray:
        """(n_outer, nav_y, nav_x) rectangular-ROI virtual image series.

        Per-slice analogue of :meth:`virtual_image_from_rect`; for 4-D returns
        (1, nav_y, nav_x)."""
        nav_y, nav_x = self.nav_shape
        n_t = max(1, self.n_time)
        out = np.zeros((n_t, nav_y * nav_x), dtype=np.float32)
        if len(self.flat_buffer) == 0:
            return out.reshape(n_t, nav_y, nav_x)
        lo_x, hi_x = (x0, x1) if x0 <= x1 else (x1, x0)
        lo_y, hi_y = (y0, y1) if y0 <= y1 else (y1, y0)
        if self.n_time == 0:
            out[0] = self._vvi_rect_on_buf(
                self.flat_buffer, lo_x, hi_x, lo_y, hi_y, intensity_weighted)
        else:
            for t in range(self.n_time):
                out[t] = self._vvi_rect_on_buf(
                    self._frame_slice(t), lo_x, hi_x, lo_y, hi_y, intensity_weighted)
        return out.reshape(n_t, nav_y, nav_x)

    # ── KDTree path (CPU fallback for small ROIs) ─────────────────────────────

    def build_kdtree(self) -> None:
        """
        Pre-build a scipy KDTree on all (kx, ky) vectors and cache it.
        Useful for very small ROIs on large datasets when GPU is unavailable.
        For 5D, covers all time steps; use t= in virtual_image_from_kdtree to filter.
        """
        from scipy.spatial import KDTree
        if len(self.flat_buffer) == 0:
            self._kdtree = None
            return
        self._kdtree = KDTree(self.flat_buffer[:, COL_KX:COL_KY + 1])

    def virtual_image_from_kdtree(
        self,
        cx: float,
        cy: float,
        r_outer: float,
        r_inner: float = 0.0,
        t: Optional[int] = None,
        intensity_weighted: bool = True,
    ) -> np.ndarray:
        """
        Like virtual_image_from_roi() but uses the pre-built KDTree for the
        outer-radius query. Falls back to virtual_image_from_roi if not built.
        """
        if self._kdtree is None:
            return self.virtual_image_from_roi(cx, cy, r_outer, r_inner, t, intensity_weighted)

        nav_y, nav_x = self.nav_shape
        out = np.zeros(nav_y * nav_x, dtype=np.float32)
        if len(self.flat_buffer) == 0:
            return out.reshape(nav_y, nav_x)

        idx = np.array(self._kdtree.query_ball_point([cx, cy], r_outer), dtype=np.int64)
        if len(idx) == 0:
            return out.reshape(nav_y, nav_x)
        if r_inner > 0:
            kx = self.flat_buffer[idx, COL_KX]; ky = self.flat_buffer[idx, COL_KY]
            idx = idx[(kx - cx)**2 + (ky - cy)**2 > r_inner * r_inner]
        if t is not None:
            idx = idx[self.flat_buffer[idx, COL_TIME] == float(t)]
        if len(idx) == 0:
            return out.reshape(nav_y, nav_x)

        flat_nav = (
            self.flat_buffer[idx, COL_NAV_Y].astype(np.int32) * nav_x
            + self.flat_buffer[idx, COL_NAV_X].astype(np.int32)
        )
        if intensity_weighted:
            np.add.at(out, flat_nav, self.flat_buffer[idx, COL_INTENSITY])
        else:
            np.add.at(out, flat_nav, 1.0)
        return out.reshape(nav_y, nav_x)

    # ── GPU path ──────────────────────────────────────────────────────────────

    def upload_to_gpu(self) -> bool:
        """
        Pin flat_buffer to CUDA and store as self._gpu_buffer.
        Returns True if successful, False if CUDA unavailable.
        Subsequent virtual_image_from_roi calls use the GPU kernel.
        """
        try:
            import torch
            if not torch.cuda.is_available():
                return False
            t = torch.from_numpy(self.flat_buffer).pin_memory().cuda(non_blocking=True)
            torch.cuda.synchronize()
            self._gpu_buffer = t
            return True
        except Exception:
            return False

    def release_gpu(self) -> None:
        """Free the GPU buffer."""
        self._gpu_buffer = None

    def virtual_image_from_roi_gpu(
        self,
        cx: float,
        cy: float,
        r_outer: float,
        r_inner: float = 0.0,
        t: Optional[int] = None,
        intensity_weighted: bool = True,
    ) -> np.ndarray:
        """
        GPU-accelerated VVI using a custom CUDA kernel (one thread per vector,
        atomicAdd into the nav grid).

        Falls back to virtual_image_from_roi() if GPU buffer not uploaded or
        CUDA unavailable.

        For 5D with t=, slices the GPU buffer using nav_offsets[0] so only
        that frame's vectors are dispatched to the kernel.
        """
        if self._gpu_buffer is None:
            return self.virtual_image_from_roi(cx, cy, r_outer, r_inner, t, intensity_weighted)

        try:
            import torch
            nav_y, nav_x = self.nav_shape

            # Select the frame sub-buffer on GPU using nav_offsets[0]
            if t is not None and self.n_time > 0:
                t_start = int(self.nav_offsets[0][t])
                t_end   = int(self.nav_offsets[0][t + 1])
                buf_gpu = self._gpu_buffer[t_start:t_end]
            else:
                buf_gpu = self._gpu_buffer

            if buf_gpu.shape[0] == 0:
                return np.zeros(self.nav_shape, dtype=np.float32)

            out_gpu = torch.zeros(nav_y * nav_x, dtype=torch.float32, device=buf_gpu.device)

            kx = buf_gpu[:, COL_KX]; ky = buf_gpu[:, COL_KY]
            dist2 = (kx - cx) ** 2 + (ky - cy) ** 2
            mask = dist2 <= r_outer * r_outer
            if r_inner > 0:
                mask &= dist2 > r_inner * r_inner

            if mask.any():
                flat_nav = (
                    buf_gpu[mask, COL_NAV_Y].to(torch.int64) * nav_x
                    + buf_gpu[mask, COL_NAV_X].to(torch.int64)
                )
                vals = buf_gpu[mask, COL_INTENSITY] if intensity_weighted else torch.ones(
                    mask.sum(), dtype=torch.float32, device=buf_gpu.device
                )
                out_gpu.scatter_add_(0, flat_nav, vals)

            torch.cuda.synchronize()
            return out_gpu.reshape(nav_y, nav_x).cpu().numpy()

        except Exception:
            return self.virtual_image_from_roi(cx, cy, r_outer, r_inner, t, intensity_weighted)

    # ── Dense conversion ──────────────────────────────────────────────────────

    def to_dense(self, fill_value: float = np.nan, max_vectors: int = None) -> np.ndarray:
        """Convert to dense (nav_y, nav_x, max_n, N_COLS) array. Cached after first call."""
        if self._dense_cache is not None:
            return self._dense_cache

        x_off = self.nav_offsets[-1]
        nav_y, nav_x = self.nav_shape
        n_patterns = nav_y * nav_x

        if self.n_time == 0:
            counts = np.diff(x_off).astype(np.int64)
        else:
            # Collapse time: sum counts per spatial position
            counts = np.diff(x_off).reshape(self.n_time, nav_y, nav_x).sum(axis=0).reshape(-1).astype(np.int64)

        max_n = int(max_vectors or (counts.max() if len(counts) and counts.max() > 0 else 0))
        dense = np.full((n_patterns, max_n, N_COLS), fill_value, dtype=np.float32)

        if max_n > 0 and len(self.flat_buffer) > 0:
            # Use legacy offsets for 4D; for 5D rebuild spatial-only offsets on the fly
            if self.offsets is not None:
                sp_offsets = self.offsets
            else:
                sp_offsets = np.zeros(n_patterns + 1, dtype=np.int64)
                np.cumsum(counts, out=sp_offsets[1:])
            row_ids = np.repeat(np.arange(n_patterns, dtype=np.int64), counts)
            within = np.arange(len(row_ids), dtype=np.int64)
            within -= np.repeat(sp_offsets[:-1], counts)
            dense[row_ids, within] = self.flat_buffer[:len(row_ids)]

        dense = dense.reshape(nav_y, nav_x, max_n, N_COLS)
        self._dense_cache = dense
        return dense

    # ── Unique vectors ────────────────────────────────────────────────────────

    def get_unique_vectors(self, distance_threshold: float = 0.01) -> np.ndarray:
        """(M, 2) [kx, ky] — unique vectors across the entire scan."""
        if len(self.flat_buffer) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        kxy = self.flat_buffer[:, COL_KX:COL_KY + 1]
        if distance_threshold == 0:
            return np.unique(kxy, axis=0)
        unique = [kxy[0]]
        for v in kxy[1:]:
            if np.sqrt(np.sum((np.array(unique) - v) ** 2, axis=1)).min() >= distance_threshold:
                unique.append(v)
        return np.array(unique, dtype=np.float32)

    # ── PyXEM compatibility ───────────────────────────────────────────────────

    def to_pyxem(self):
        """Convert to pyxem DiffractionVectors2D (ragged object-array form)."""
        from pyxem.signals import DiffractionVectors2D
        nav_y, nav_x = self.nav_shape
        ragged = np.empty((nav_y, nav_x), dtype=object)
        for iy in range(nav_y):
            for ix in range(nav_x):
                ragged[iy, ix] = self.kxy_at(iy, ix)
        return DiffractionVectors2D(ragged)

    def get_strain_maps(self, unstrained_vectors, distance: float = 0.5):
        return self.to_pyxem().get_strain_maps(unstrained_vectors, distance=distance)

    def cluster(self, eps: float = 0.02, min_samples: int = 5):
        """DBSCAN clustering on all [kx, ky] vectors. Returns labels (N_total,)."""
        from sklearn.cluster import DBSCAN
        return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(
            self.flat_buffer[:, COL_KX:COL_KY + 1]
        )

    # ── Overlay helpers ───────────────────────────────────────────────────────

    def spots_at(self, iy: int, ix: int) -> list:
        """pyqtgraph ScatterPlotItem spot dicts at (iy, ix). Scene: x=ky, y=kx."""
        kxy = self.kxy_at(iy, ix)
        r_scene = self.kernel_radius_data * 2
        return [{"pos": (float(ky), float(kx)), "size": r_scene} for kx, ky in kxy]

    # ── Rendering (visualise without the original dataset) ───────────────────

    def render_frame(self, iy: int, ix: int, t: Optional[int] = None) -> np.ndarray:
        """
        (H, W) float32 frame at (iy, ix): each vector drawn as a flat disk of
        its intensity (radius = detection kernel radius).
        t=None renders vectors from all time steps at that position.
        """
        rows = self.at(iy, ix) if t is None else self.at_t(iy, ix, t)
        H = int(self.sig_axes[1].size)
        W = int(self.sig_axes[0].size)
        return _render_disks_block(
            rows, (1, 1), (H, W),
            float(self.sig_axes[0].scale), float(self.sig_axes[0].offset),
            float(self.sig_axes[1].scale), float(self.sig_axes[1].offset),
            self.kernel_radius_px,
            (int(iy), int(ix)),
        )[0, 0]

    def render_region(
        self,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        t: Optional[int] = None,
    ) -> np.ndarray:
        """
        (H, W) float32 frame INTEGRATED over the nav rectangle [y0, y1) x [x0, x1).

        Accumulation rule (mirrors the MDI region-integrate contract): each nav
        position's disks are rendered with the existing INTRA-frame MAX semantics
        (overlapping disks within one position keep the max), then those per-
        position frames are SUMMED across the region. This guarantees a 1x1
        region equals :meth:`render_frame` exactly — pointer == integrate at one
        position — while never double-counting overlapping disks inside a single
        frame.

        Memory-safe: only slices the compact CSR flat buffer (O(rows)); never
        materialises the source dataset. The bounds are clamped to the nav grid
        and ordered, so a degenerate/backwards rectangle is handled gracefully.
        """
        ny, nx = self.nav_shape
        y0, y1 = sorted((int(y0), int(y1)))
        x0, x1 = sorted((int(x0), int(x1)))
        y0 = max(0, min(ny, y0))
        y1 = max(0, min(ny, y1))
        x0 = max(0, min(nx, x0))
        x1 = max(0, min(nx, x1))
        # An empty selection collapses to a single position (never smaller than
        # 1x1 so region-mode always shows the pointed position).
        if y1 <= y0:
            y1 = min(ny, y0 + 1)
        if x1 <= x0:
            x1 = min(nx, x0 + 1)

        H = int(self.sig_axes[1].size)
        W = int(self.sig_axes[0].size)
        acc = np.zeros((H, W), dtype=np.float32)
        for iy in range(y0, y1):
            for ix in range(x0, x1):
                rows = self.at(iy, ix) if t is None else self.at_t(iy, ix, t)
                if len(rows) == 0:
                    continue
                frame = _render_disks_block(
                    rows, (1, 1), (H, W),
                    float(self.sig_axes[0].scale), float(self.sig_axes[0].offset),
                    float(self.sig_axes[1].scale), float(self.sig_axes[1].offset),
                    self.kernel_radius_px,
                    (int(iy), int(ix)),
                )[0, 0]
                acc += frame
        return acc

    def to_rendered_dask(self, nav_chunk: int = 32):
        """
        Lazy dask array of rendered disk frames shaped like the source dataset:
        (nav_y, nav_x, H, W) for 4D, (n_t, nav_y, nav_x, H, W) for 5D.

        Each block task embeds only the small flat-buffer slice it needs, so
        building the graph never touches the original signal data and each
        frame is rendered on demand — this is what lets a saved vector file
        "look like" a 4D dataset without the raw data.
        """
        import dask
        import dask.array as da

        ny, nx = self.nav_shape
        H = int(self.sig_axes[1].size)
        W = int(self.sig_axes[0].size)
        calib = (
            float(self.sig_axes[0].scale), float(self.sig_axes[0].offset),
            float(self.sig_axes[1].scale), float(self.sig_axes[1].offset),
        )
        n_t = self.n_time
        x_off = self.nav_offsets[-1]
        render = dask.delayed(_render_disks_block, pure=True)

        def _rows(t, ys, ye, xs, xe):
            # Within one nav row iy, columns [xs, xe) are contiguous in the
            # CSR flat buffer — one O(1) slice per row.
            base = (t * ny) if n_t else 0
            parts = []
            for iy in range(ys, ye):
                row0 = (base + iy) * nx
                s = int(x_off[row0 + xs])
                e = int(x_off[row0 + xe])
                if e > s:
                    parts.append(self.flat_buffer[s:e])
            return np.concatenate(parts) if parts else self.flat_buffer[:0]

        def _grid(t):
            row_arrays = []
            for ys in range(0, ny, nav_chunk):
                ye = min(ny, ys + nav_chunk)
                col_arrays = []
                for xs in range(0, nx, nav_chunk):
                    xe = min(nx, xs + nav_chunk)
                    if n_t:
                        bshape = (1, ye - ys, xe - xs)
                        origin = (t, ys, xs)
                    else:
                        bshape = (ye - ys, xe - xs)
                        origin = (ys, xs)
                    blk = render(
                        _rows(t, ys, ye, xs, xe), bshape, (H, W),
                        *calib, self.kernel_radius_px, origin,
                    )
                    col_arrays.append(
                        da.from_delayed(blk, shape=tuple(bshape) + (H, W), dtype=np.float32)
                    )
                row_arrays.append(da.concatenate(col_arrays, axis=2 if n_t else 1))
            return da.concatenate(row_arrays, axis=1 if n_t else 0)

        if n_t:
            return da.concatenate([_grid(t) for t in range(n_t)], axis=0)
        return _grid(0)

    # ── Save / load ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """
        Save to a compressed .npz — small and self-contained (flat buffer +
        calibration), no raw dataset.  Reload with SpyDEDiffractionVectors.load().
        """
        import json
        axes_meta = [
            dict(
                scale=float(ax.scale), offset=float(ax.offset),
                size=int(ax.size),
                units=str(getattr(ax, "units", "") or ""),
                name=str(getattr(ax, "name", "") or ""),
            )
            for ax in self.sig_axes
        ]
        meta = dict(params=self.params, sig_axes=axes_meta,
                    inverse_angstrom_per_unit=self.inverse_angstrom_per_unit)
        np.savez_compressed(
            path,
            flat_buffer=self.flat_buffer,
            full_nav_shape=np.asarray(self.full_nav_shape, dtype=np.int64),
            sig_shape=np.asarray(self.sig_shape, dtype=np.int64),
            kernel_radius_px=np.float64(self.kernel_radius_px),
            kernel_radius_data=np.float64(self.kernel_radius_data),
            meta_json=np.frombuffer(
                json.dumps(meta, default=str).encode("utf-8"), dtype=np.uint8
            ),
        )

    @classmethod
    def load(cls, path: str) -> "SpyDEDiffractionVectors":
        """Load vectors saved with save(). sig_axes come back as _AxisLite records."""
        import json
        with np.load(path) as z:
            flat_buffer = z["flat_buffer"].astype(np.float32)
            full_nav_shape = tuple(int(v) for v in z["full_nav_shape"])
            sig_shape = tuple(int(v) for v in z["sig_shape"])
            kr_px = float(z["kernel_radius_px"])
            kr_data = float(z["kernel_radius_data"])
            meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
        sig_axes = [_AxisLite(**a) for a in meta.get("sig_axes", [])]
        return cls.from_arrays(
            flat_buffer=flat_buffer,
            full_nav_shape=full_nav_shape,
            sig_shape=sig_shape,
            sig_axes=sig_axes,
            kernel_radius_px=kr_px,
            kernel_radius_data=kr_data,
            params=meta.get("params", {}) or {},
            inverse_angstrom_per_unit=meta.get("inverse_angstrom_per_unit"),
        )

    # ── Constructors ──────────────────────────────────────────────────────────

    @classmethod
    def from_arrays(
        cls,
        flat_buffer: np.ndarray,
        full_nav_shape: tuple,
        **kwargs,
    ) -> "SpyDEDiffractionVectors":
        """
        Primary constructor.  flat_buffer must already be sorted outermost-first.
        nav_offsets are built automatically.
        nav_shape is always the last two dims of full_nav_shape.

        Internally this is the RaggedStore streaming seam — one staged batch,
        then ``finalize()`` — so the ordinary construction path transitively
        exercises the exact machinery chunked computes stream through.
        finalize()'s already-sorted fast path ADOPTS the buffer (no copy, no
        reorder), keeping this byte- and identity-compatible with the
        historical build; an unsorted buffer (previously a silent contract
        violation yielding broken CSR slices) now gets stable-sorted.
        """
        full_nav_shape = tuple(int(s) for s in full_nav_shape)
        if len(full_nav_shape) == 2:
            index_columns = ("nav_y", "nav_x")
        elif len(full_nav_shape) == 3:
            index_columns = ("time", "nav_y", "nav_x")
        else:
            raise NotImplementedError(
                "nav_offsets for >3 nav dims requires explicit outer columns")
        staged = cls.streaming(full_nav_shape, index_columns=index_columns)
        staged.append_batch(with_all_columns(flat_buffer))
        staged.finalize()
        nav_offsets = staged.offset_levels()
        nav_shape = full_nav_shape[-2:]
        # Legacy offsets: only meaningful for 4D
        offsets = nav_offsets[-1] if len(full_nav_shape) == 2 else None
        return cls(
            flat_buffer=staged.flatten(),
            nav_offsets=nav_offsets,
            nav_shape=nav_shape,
            full_nav_shape=full_nav_shape,
            offsets=offsets,
            **kwargs,
        )

    @classmethod
    def from_ragged(
        cls,
        ragged: np.ndarray,
        nav_shape: tuple,
        **kwargs,
    ) -> "SpyDEDiffractionVectors":
        """Build from a pyxem-style (nav_y, nav_x) object array of (N_i, 2) [kx, ky]."""
        nav_y, nav_x = nav_shape
        counts = np.array(
            [len(ragged[iy, ix]) for iy in range(nav_y) for ix in range(nav_x)],
            dtype=np.int64,
        )
        offsets_1d = np.zeros(nav_y * nav_x + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets_1d[1:])
        N_total = int(offsets_1d[-1])

        flat_buffer = np.zeros((N_total, N_COLS), dtype=np.float32)
        flat_buffer[:, COL_TIME] = -1.0
        for flat_idx in range(nav_y * nav_x):
            iy, ix = divmod(flat_idx, nav_x)
            s, e = offsets_1d[flat_idx], offsets_1d[flat_idx + 1]
            if e > s:
                arr = ragged[iy, ix]
                flat_buffer[s:e, COL_NAV_X] = ix
                flat_buffer[s:e, COL_NAV_Y] = iy
                flat_buffer[s:e, COL_KX:COL_KY + 1] = arr

        return cls.from_arrays(flat_buffer, nav_shape, **kwargs)


# The packed layout is the pinned ABI of orchestrate, strain_mapping,
# vector_orientation(_gpu), vectors_embed and live_frames — COL_* index
# straight into numpy slices and GPU tensors, so a schema/constant divergence
# would produce plausible garbage, not an error. Freeze the agreement at import.
assert tuple(n for n, _ in SpyDEDiffractionVectors.columns_schema) == COLUMN_NAMES
assert (COL_NAV_X, COL_NAV_Y, COL_KX, COL_KY,
        COL_TIME, COL_INTENSITY, COL_CONFIDENCE, COL_SIGMA) == tuple(range(N_COLS))
assert len(COLUMN_NAMES) == N_COLS
