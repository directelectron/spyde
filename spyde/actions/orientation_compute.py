"""
orientation_compute.py — batch orientation mapping compute for SpyDE.

Chunked template matching over a 4D-STEM scan, following the find_vectors
batch architecture (storage-aligned chunks, GPU/CPU lane dispatch, live shm
preview) but simpler: patterns are independent, so there are no ghost zones
and no rechunk shuffles.

The live preview buffer holds the IPF **RGB** maps for all three sample
directions stacked channel-wise — (nav_y, nav_x, 9) = X RGB | Y RGB | Z RGB —
so the GUI can paint the X/Y/Z orientation maps in chunk by chunk.

No Qt imports in this module: the chunk function runs on dask workers and
everything here is unit-testable headless.
"""
from __future__ import annotations

import functools
import logging
import threading
import time
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# pyxem's numba template matcher (``_mixed_matching_lib_to_polar`` /
# ``_slice_radial_integrate`` / ``get_slices2d``) uses a workqueue layer that is
# NOT thread-safe under concurrent calls — running two matches at once segfaults.
# Several callers run on different threads at once (the live refine spot overlay,
# the live IPF correlation heatmap, and the whole-field compute), so EVERY pyxem
# matcher call must serialise through this one global lock.
PYXEM_LOCK = threading.RLock()

from spyde.signals.orientation_map import (
    SpyDEOrientationMap, phase_to_dict,
)

# pyxem OrientationMap column convention, used throughout:
COL_LIB_IDX = 0   # global template index
COL_CORR = 1      # correlation score
COL_ANGLE = 2     # in-plane rotation, degrees in [-180, 180)
COL_MIRROR = 3    # +-1 template mirror factor


# ─────────────────────────────────────────────────────────────────────────────
# Library / cache helpers (pure — shared with the GUI caret)
# ─────────────────────────────────────────────────────────────────────────────

def generate_library_from_phases(phases, accelerating_voltage, resolution,
                                 minimum_intensity, reciprocal_radius,
                                 max_excitation_error=0.1):
    """Generate a diffsims Simulation2D library from orix Phase objects."""
    from diffsims.generators.simulation_generator import SimulationGenerator
    from orix.sampling import get_sample_reduced_fundamental

    generator = SimulationGenerator(
        accelerating_voltage, minimum_intensity=minimum_intensity
    )
    rotations = [
        get_sample_reduced_fundamental(
            resolution=resolution, point_group=phase.point_group
        )
        for phase in phases
    ]
    return generator.calculate_diffraction2d(
        phases if len(phases) > 1 else phases[0],
        rotation=rotations if len(rotations) > 1 else rotations[0],
        max_excitation_error=max_excitation_error,
        reciprocal_radius=reciprocal_radius,
        with_direct_beam=False,
    )


def polar_radial_range(signal, radial_range) -> tuple[float, float]:
    """A pyxem radial range re-expressed in Å⁻¹.

    ``calibration.get_slices2d`` measures the polar grid in the detector's own
    axis units. Simulated templates are always in Å⁻¹, so the two only line up
    once the range is converted — for a scan calibrated in nm⁻¹ the difference
    is a factor of ten, which places every simulated ring on the wrong bin
    without raising anything.
    """
    from spyde.reciprocal_units import axis_unit_factor

    factor = axis_unit_factor(signal)
    if factor is None:
        raise ValueError(
            "This dataset's detector axes carry no reciprocal calibration, so "
            "simulated templates cannot be matched against it. Set the detector "
            "scale in the Plot Control dock (or a beam energy, for mrad axes).")
    return float(radial_range[0]) * factor, float(radial_range[1]) * factor


def build_matching_cache(signal, sim) -> dict:
    """
    Pre-compute polar slices and templates (geometry- and library-dependent
    only).  Identical maths to the refine-step cache in actions/pyxem.py.
    """
    from pyxem.utils.indexation_utils import (
        _get_integrated_polar_templates, _norm_rows,
    )

    NR, NA = 100, 360
    with PYXEM_LOCK:        # pyxem geometry + template build is not thread-safe
        slices, factors, factors_slice, radial_range = \
            signal.calibration.get_slices2d(NR, NA)

        # The radial range comes back in whatever unit the detector axes are
        # labelled, and the templates below are in Å⁻¹. Convert, or every ring
        # is placed on the wrong radial bin — silently, since both are just
        # floats. The slices and factors are pixel geometry and need nothing.
        r0, r1 = polar_radial_range(signal, radial_range)
        radial_axis = r0 + (r1 - r0) / NR * np.arange(NR)
        azim_axis = np.linspace(-np.pi, np.pi, NA, endpoint=False)

        r_templates, theta_templates, intensities_templates = \
            sim.polar_flatten_simulations(
                radial_axes=radial_axis, azimuthal_axes=azim_axis,
            )
        integrated = _get_integrated_polar_templates(
            NR, r_templates, intensities_templates, True
        )
    intensities_raw = intensities_templates.copy().astype(float)
    intensities_norm = _norm_rows(intensities_raw.copy())

    return {
        "slices": slices,
        "factors": factors,
        "factors_slice": factors_slice,
        "r_templates": r_templates,
        "theta_templates": theta_templates,
        "intensities_norm": intensities_norm,
        "intensities_raw": intensities_raw,
        "integrated": integrated,
        "NR": NR, "NA": NA,
    }


def template_tables(sim):
    """
    (template_quats (n_templates, 4) float64, template_phase (n_templates,)
    int16) flattened in the same phase-major order as
    polar_flatten_simulations / sim.get_simulation.
    """
    rots = sim.rotations
    # Multiphase sims store rotations as a numpy OBJECT array of per-phase
    # orix Rotation instances; single-phase sims store the Rotation directly.
    if isinstance(rots, np.ndarray) and rots.dtype == object:
        rot_list = list(rots.flat)
    elif isinstance(rots, (list, tuple)):
        rot_list = list(rots)
    else:
        rot_list = [rots]
    quats = np.concatenate(
        [np.atleast_2d(r.data) for r in rot_list], axis=0
    ).astype(np.float64)
    phase_of = np.concatenate([
        np.full(int(np.atleast_2d(r.data).shape[0]), i, dtype=np.int16)
        for i, r in enumerate(rot_list)
    ])
    return quats, phase_of


def sim_phases_list(sim):
    """Phases of a simulation as a list (single-phase sims store a scalar)."""
    phases = sim.phases
    if hasattr(phases, "__len__") and not hasattr(phases, "point_group"):
        return list(phases)
    return [phases]


def _pyxem_template_arrays(sim):
    """Per-template stacked arrays for ``vectors_from_orientation_map``, built
    once per ``sim`` (cached on the sim object). Mirrors
    ``OrientationMap.get_simulation_arrays``: object arrays of each template's
    ``data`` / ``hkl`` / ``intensity`` plus the phase-dict list and phase index.

    Returns ``None`` if the phase has no space group (``phase2dict`` can't run),
    so the caller can fall back to the inlined 2-D transform."""
    cached = getattr(sim, "_spyde_pyxem_arrays", None)
    if cached is not None:
        return cached
    from pyxem.utils.indexation_utils import phase2dict
    # One row per TEMPLATE, across every phase: a multi-phase library's
    # `rotations` holds one entry per phase, so its size counts phases.
    _quaternions, phase_of = template_tables(sim)
    n = int(phase_of.shape[0])
    phases = list(sim_phases_list(sim))
    try:
        phases_dicts = [phase2dict(p) for p in phases]
    except Exception:
        sim._spyde_pyxem_arrays = None
        return None
    data = np.empty(n, dtype=object)
    hkl = np.empty(n, dtype=object)
    inten = np.empty(n, dtype=object)
    for k in range(n):
        dv = sim.get_simulation(k)[2]
        data[k] = np.asarray(dv.data)
        h = getattr(dv, "hkl", None)
        hkl[k] = np.asarray(h) if h is not None else np.zeros((len(dv.data), 3))
        inten[k] = np.asarray(dv.intensity, float)
    phase_index = phase_of.astype(int)
    out = (data, hkl, inten, phases_dicts, phase_index)
    sim._spyde_pyxem_arrays = out
    return out


def _template_spots_pyxem(sim, lib_idx, angle_deg, mirror):
    """Displayed (kx, ky) spots for one matched template via pyxem's exact
    ``vectors_from_orientation_map`` (3-D crystal rotation). Returns ``None`` if
    the reference can't be built (no space group) so the caller falls back."""
    arrays = _pyxem_template_arrays(sim)
    if arrays is None:
        return None
    from pyxem.signals.indexation_results import vectors_from_orientation_map
    data, hkl, inten, phases_dicts, phase_index = arrays
    # pyxem result row layout: [lib_index, correlation, in_plane_deg, mirror].
    row = np.array([[int(lib_idx), 1.0, float(angle_deg), float(mirror)]])
    with PYXEM_LOCK:        # orix Rotation / phase build is not thread-safe
        vec = vectors_from_orientation_map(
            row, data, phases_dicts, phase_index, hkl, inten,
            n_best_index=0, return_object=True,
        )
    return np.asarray(vec.data[:, :2], dtype=float)


def best_match_spots(pattern_data, sim, matching_cache, *, gamma: float = 0.5,
                     max_radius: float | None = None,
                     normalize_templates: bool = True,
                     scale_override: float | None = None,
                     original_scale: float | None = None,
                     min_intensity: float = 0.0) -> np.ndarray:
    """Simulated diffraction spots (Å⁻¹, centred on the direct beam) for the
    best-matching template of a SINGLE pattern.

    Qt-free port of ``actions.pyxem._get_best_fit_spots`` fast path (the matching
    cache makes it ~5 ms/call) — used to overlay the matched template on the live
    diffraction pattern as the navigator moves. Returns an ``(N, 2)`` array of
    ``[kx, ky]`` spot coordinates; the same flip/rotate/mirror as
    ``vectors_from_orientation_map`` so the spots line up with the data.

    Refine knobs (Qt "3 Refine" tab): ``scale_override`` rescales the template
    coords by ``scale_override/original_scale`` (correct a miscalibrated camera
    length); ``min_intensity`` (0–1, fraction of the brightest spot) drops faint
    spots.
    """
    from pyxem.utils.indexation_utils import _mixed_matching_lib_to_polar
    from pyxem.utils._azimuthal_integrations import _slice_radial_integrate

    slices = matching_cache["slices"]
    factors = matching_cache["factors"]
    factors_slice = matching_cache["factors_slice"]
    r_tmpl = matching_cache["r_templates"]
    theta_tmpl = matching_cache["theta_templates"]
    int_norm = matching_cache["intensities_norm"]
    integrated = matching_cache["integrated"]
    NR, NA = matching_cache["NR"], matching_cache["NA"]

    pattern_data = np.asarray(pattern_data, dtype=float)
    int_templates = int_norm if normalize_templates else matching_cache["intensities_raw"]
    with PYXEM_LOCK:        # serialise pyxem's numba matcher (not thread-safe)
        polar = _slice_radial_integrate(
            pattern_data, factors, factors_slice, slices, NR, NA, mean=True
        )
        polar = np.nan_to_num(polar ** gamma).T.astype(float)   # (NA, NR)
        result = _mixed_matching_lib_to_polar(
            polar,
            integrated_templates=integrated,
            r_templates=r_tmpl,
            theta_templates=theta_tmpl,
            intensities_templates=int_templates,
            n_keep=None, frac_keep=1.0, n_best=integrated.shape[0], transpose=False,
        )
    row = result[0]                       # best match (sorted desc by corr)
    lib_idx = int(row[0])
    rot_idx = int(row[2])
    mirror = float(row[3])

    _rot, _phase_idx, coords_dv = sim.get_simulation(lib_idx)
    inten = np.array(coords_dv.intensity, dtype=float)

    # Generate the displayed spots via pyxem's AUTHORITATIVE transform
    # (vectors_from_orientation_map), which rotates the template as a 3-D CRYSTAL
    # rotation (`~rotation * vectors.to_miller()`) — NOT a planar 2-D rotation.
    # A hand-rolled 2-D rotation port agrees with it only for special angles; for
    # a general in-plane rotation the two diverge (an x- or y-mirror, depending
    # on the orientation), which rendered the green matched-template overlay as
    # the left-right MIRROR of the real diffraction spots (reported 2026-06-23).
    angle_deg = rot_idx / NA * 360.0 - 180.0
    coords = _template_spots_pyxem(sim, lib_idx, angle_deg, mirror)
    if coords is None:
        # Phase lacks a space group (phase2dict can't run) → fall back to the
        # 2-D port. Pyxem's display convention, inlined: flip y, rotate by
        # mirror*angle, negate, mirror*y.
        raw = coords_dv.data[:, :2].copy().astype(float)
        a = np.deg2rad(mirror * angle_deg)
        cos_a, sin_a = np.cos(a), np.sin(a)
        rx = raw[:, 0]; ry = -raw[:, 1]
        kx = rx * cos_a - ry * sin_a
        ky = rx * sin_a + ry * cos_a
        kx, ky = -kx, -ky
        ky = mirror * ky
        coords = np.stack([kx, ky], axis=1)

    # Scale refine: rescale template coords to where spots actually land.
    if scale_override and original_scale:
        coords = coords * (float(scale_override) / float(original_scale))

    # Min-intensity refine: drop spots fainter than a fraction of the brightest.
    # vectors_from_orientation_map keeps the template's spot order, so `inten`
    # (template-order intensities) aligns with `coords` row-for-row; guard on the
    # count in case a future pyxem ever culls spots.
    if min_intensity > 0.0 and len(inten) == len(coords) > 0:
        imax = float(inten.max()) or 1.0
        keep = (inten / imax) >= float(min_intensity)
        coords = coords[keep]
        inten = inten[keep]

    if max_radius is not None and len(coords) > 0:
        keep = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2) <= max_radius
        coords = coords[keep]
        inten = inten[keep]
    return coords


def resolve_quaternions(result4: np.ndarray, template_quats: np.ndarray
                        ) -> np.ndarray:
    """
    Resolve [lib_idx, corr, angle_deg, mirror] rows into full orientation
    quaternions, replicating pyxem's rotation_from_orientation_map exactly:
    euler(template) * mirror, then euler[0] <- in-plane angle.

    result4 : (..., 4) — any leading shape
    Returns (..., 4) float32 quaternions (w, x, y, z).
    """
    from orix.quaternion import Orientation

    flat = result4.reshape(-1, 4)
    idx = np.clip(flat[:, COL_LIB_IDX].astype(int), 0,
                  len(template_quats) - 1)
    ori = template_quats[idx]
    euler = Orientation(ori).to_euler(degrees=True) \
        * flat[:, COL_MIRROR][..., np.newaxis]
    euler[:, 0] = flat[:, COL_ANGLE]
    quats = Orientation.from_euler(euler, degrees=True).data
    return quats.reshape(result4.shape[:-1] + (4,)).astype(np.float32)


def _chunk_ipf_rgb(result4: np.ndarray, template_quats: np.ndarray,
                   template_phase: np.ndarray, phases_meta: list,
                   direction: str = "z") -> np.ndarray:
    """(ny, nx, 3) uint8 IPF colors for a chunk's best matches."""
    best = result4[..., 0, :]
    quats = resolve_quaternions(best, template_quats)
    pidx = template_phase[
        np.clip(best[..., COL_LIB_IDX].astype(int), 0,
                len(template_phase) - 1)
    ]
    om = SpyDEOrientationMap(
        quats=quats[..., np.newaxis, :],
        corr=best[..., COL_CORR][..., np.newaxis].astype(np.float32),
        phase_idx=pidx[..., np.newaxis].astype(np.int16),
        mirror=best[..., COL_MIRROR][..., np.newaxis].astype(np.int8),
        phases=phases_meta,
    )
    return om.ipf_color_map(direction)


# ─────────────────────────────────────────────────────────────────────────────
# GPU matching (pyxem's own CUDA kernels, on CuPy arrays)
# ─────────────────────────────────────────────────────────────────────────────

# pyxem's GPU matcher is two numba.cuda kernels (the radial integration and the
# template correlation) fed CuPy arrays, so it needs both. Probed once per
# process: a failed CUDA initialisation does not fix itself mid-run.
_gpu_matching_state: dict = {"checked": False, "ok": False}
_gpu_matching_lock = threading.Lock()

# Detector dtypes uploaded as they are: the radial-integration kernel multiplies
# every pixel by a float64 weight, so integers and float32 widen exactly on the
# device, and 16-bit frames cross the bus at a quarter of the float64 size.
_GPU_UPLOAD_DTYPES = {
    np.dtype(t) for t in (np.uint8, np.int8, np.uint16, np.int16, np.uint32,
                          np.int32, np.float32, np.float64)
}


def gpu_matching_available() -> bool:
    """True when pyxem's GPU template matcher can run in this process: CuPy
    with a CUDA device, and numba.cuda for pyxem's kernels (``is_available``
    is False without libNVVM, which only a CUDA toolkit provides)."""
    with _gpu_matching_lock:
        if not _gpu_matching_state["checked"]:
            ok = False
            try:
                import cupy
                from numba import cuda
                ok = cupy.cuda.runtime.getDeviceCount() > 0 and cuda.is_available()
            except Exception as e:
                log.debug("[orientation] GPU matching unavailable: %s", e)
            _gpu_matching_state["ok"] = bool(ok)
            _gpu_matching_state["checked"] = True
        return _gpu_matching_state["ok"]


def _gpu_lane_allowed() -> bool:
    """Whether THIS chunk task matches on the GPU — the same per-worker policy
    (SPYDE_FV_GPU, default "one") that find_vectors' chunks and the lane split
    in ``compute_dispatch.split_workers_for_gpu`` use, so the worker the
    dispatcher treats as the GPU lane is the one that actually uses the GPU."""
    from spyde.actions.find_vectors.gpu_runtime import _gpu_task_allowed
    # Policy first: a CPU-lane worker never imports CuPy or touches the device.
    return _gpu_task_allowed() and gpu_matching_available()


def _slice_weight_totals(factors, factors_slice) -> np.ndarray:
    """Total weight of each polar bin — the denominator of pyxem's ``mean=True``
    radial integration, which its GPU kernel does not offer."""
    edges = np.concatenate(([0.0], np.cumsum(np.asarray(factors, dtype=float))))
    factors_slice = np.asarray(factors_slice)
    return edges[factors_slice[:, 1]] - edges[factors_slice[:, 0]]


def _match_patterns_gpu(block, cache, integrated, r_tmpl, theta_tmpl,
                        int_templates, gamma, k) -> np.ndarray:
    """pyxem's matcher on the GPU for every pattern of a (ny, nx, KY, KX) block.

    Returns (ny, nx, k, 4) float64 rows exactly as ``_mixed_matching_lib_to_polar``
    gives them on the CPU (in-plane angle still a bin index).

    The whole chunk crosses to the device once and pyxem's radial integration
    kernel runs batched over it. pyxem's correlation kernel takes one polar image
    per launch, so it is launched once per pattern; everything around it — the
    best in-plane shift, mirror against direct, the n best templates — is
    ``_mixed_matching_lib_to_polar``'s selection done for a batch of patterns at
    a time. Calling that function per pattern instead costs ~4 ms of host work
    per pattern (measured), more than the kernel itself.

    No ``PYXEM_LOCK``: that lock guards numba's CPU threading layer, and nothing
    here runs a CPU ``parallel=True`` kernel — both pyxem kernels are numba.cuda,
    and numba compiles them under its own compiler lock.
    """
    import cupy as cp
    from pyxem.utils._azimuthal_integrations import _slice_radial_integrate_cupy
    from spyde.actions.find_vectors.gpu_runtime import _gpu_slots

    NR, NA = cache["NR"], cache["NA"]
    ny, nx = block.shape[0], block.shape[1]
    n = ny * nx
    frames = np.asarray(block).reshape((n,) + tuple(block.shape[2:]))
    if frames.dtype not in _GPU_UPLOAD_DTYPES or not frames.dtype.isnative:
        frames = frames.astype(np.float64)
    totals = _slice_weight_totals(cache["factors"], cache["factors_slice"])

    # Bounds how many chunks hold device memory at once (SPYDE_FV_GPU_CONC),
    # shared with find_vectors so the two never oversubscribe one card.
    with _gpu_slots():
        frames_d = cp.asarray(frames)
        sums = _slice_radial_integrate_cupy(
            frames_d, cp.asarray(cache["factors"]),
            cp.asarray(cache["factors_slice"]), cp.asarray(cache["slices"]),
            None, NR, NA,
        )                                                   # (n, NR, NA)
        del frames_d
        totals_d = cp.asarray(totals.reshape(NR, NA))
        polar = cp.where(totals_d > 0,
                         sums / cp.where(totals_d > 0, totals_d, 1.0), 0.0)
        del sums
        polar = cp.nan_to_num(polar ** gamma)
        polar = cp.ascontiguousarray(polar.transpose(0, 2, 1))   # (n, NA, NR)

        rows = _correlate_and_select_gpu(polar, r_tmpl, theta_tmpl,
                                         int_templates, k)
    return rows.reshape(ny, nx, k, 4)


# Device memory for one batch of correlation tables (direct + mirror, float32,
# templates x in-plane bins per pattern). The batch only amortises the
# selection's kernel launches, so a modest budget already saturates it.
_GPU_CORRELATION_BUDGET = 256 * 2**20


def _correlate_and_select_gpu(polar, r_tmpl, theta_tmpl, int_templates, k):
    """pyxem's correlation kernel per polar image, then pyxem's selection
    (``_match_polar_to_polar_library_gpu`` + ``_mixed_matching_lib_to_polar``
    with ``frac_keep=1``) over a batch of images at once.

    polar : (n, NA, NR) CuPy. Returns (n, k, 4) NumPy float64 rows
    [template, correlation, in-plane bin, mirror ±1].
    """
    import cupy as cp
    from numba import cuda
    from pyxem.utils.cuda_utils import _correlate_polar_image_to_library_gpu, TPB

    n, n_shifts = polar.shape[0], polar.shape[1]
    n_templates = r_tmpl.shape[0]
    batch = int(max(1, min(n, _GPU_CORRELATION_BUDGET
                           // (2 * 4 * n_templates * n_shifts))))
    correlation = cp.empty((batch, n_templates, n_shifts), dtype=cp.float32)
    correlation_m = cp.empty_like(correlation)
    # Wrapped once: numba converts (and synchronises on) a CuPy argument at
    # every launch, which costs more than the launch itself.
    polar_nb, r_nb, theta_nb, int_nb, corr_nb, corr_m_nb = (
        cuda.as_cuda_array(a) for a in (
            polar, cp.asarray(r_tmpl), cp.asarray(theta_tmpl),
            cp.asarray(int_templates), correlation, correlation_m))
    grid = (n_templates, int(np.ceil(n_shifts / TPB)))

    rows = cp.empty((n, k, 4), dtype=cp.float64)
    for start in range(0, n, batch):
        size = min(batch, n - start)
        for j in range(size):
            _correlate_polar_image_to_library_gpu[grid, (1, TPB)](
                polar_nb[start + j], r_nb, theta_nb, int_nb,
                corr_nb[j], corr_m_nb[j])
        c, cm = correlation[:size], correlation_m[:size]
        shift = cp.argmax(c, axis=2)                       # (size, templates)
        shift_m = cp.argmax(cm, axis=2)
        best = cp.take_along_axis(c, shift[..., None], axis=2)[..., 0]
        best_m = cp.take_along_axis(cm, shift_m[..., None], axis=2)[..., 0]
        direct = best >= best_m                            # pyxem: ties go direct
        cors = cp.where(direct, best, best_m)
        angles = cp.where(direct, shift, shift_m)
        if k == 1:
            order = cp.argmax(cors, axis=1)[:, None]
        else:
            order = cp.argsort(-cors, axis=1)[:, :k]
        out = rows[start:start + size]
        out[..., 0] = order
        out[..., 1] = cp.take_along_axis(cors, order, axis=1)
        out[..., 2] = cp.take_along_axis(angles, order, axis=1)
        out[..., 3] = cp.where(cp.take_along_axis(direct, order, axis=1), 1.0, -1.0)
    return cp.asnumpy(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Chunk function (runs on workers)
# ─────────────────────────────────────────────────────────────────────────────

def _match_chunk(
    block: np.ndarray,
    cache: dict,
    block_info=None,
    n_best: int = 5,
    gamma: float = 0.5,
    normalize_templates: bool = True,
    rot_mask=None,
    template_quats=None,
    template_phase=None,
    phases_meta=None,
    shm_name: str = None,
    nav_2d_shape: tuple = None,
) -> np.ndarray:
    """
    Template-match every pattern in a (ny, nx, KY, KX) block.

    Returns (ny, nx, n_best, 4) float32 rows [lib_idx, corr, angle_deg,
    mirror] (pyxem OrientationMap layout, angle already in degrees).

    On the GPU lane (see ``_gpu_lane_allowed``) the chunk goes through pyxem's
    CUDA matcher; everywhere else, and if the device fails, through pyxem's
    numba CPU matcher one pattern at a time under ``PYXEM_LOCK``.

    When shm_name is set, also writes this block's IPF RGB for the X, Y and
    Z directions into the live (nav_y, nav_x, 9) shared-memory buffer at the
    block's location so the GUI sees all three orientation maps paint in.
    """
    # Zero-size blocks: dask meta inference calls chunk fns on empty arrays
    # in the CLIENT process — return the right structure, do no work.
    if block.size == 0:
        return np.empty((0, 0, n_best, 4), dtype=np.float32)

    from pyxem.utils.indexation_utils import _mixed_matching_lib_to_polar
    from pyxem.utils._azimuthal_integrations import _slice_radial_integrate

    slices = cache["slices"]
    factors = cache["factors"]
    factors_slice = cache["factors_slice"]
    r_tmpl = cache["r_templates"]
    theta_tmpl = cache["theta_templates"]
    integrated = cache["integrated"]
    int_templates = (cache["intensities_norm"] if normalize_templates
                     else cache["intensities_raw"])
    NR, NA = cache["NR"], cache["NA"]

    if rot_mask is not None and np.asarray(rot_mask).any():
        mask_idx = np.where(np.asarray(rot_mask))[0]
        integrated = integrated[mask_idx]
        r_tmpl = r_tmpl[mask_idx]
        theta_tmpl = theta_tmpl[mask_idx]
        int_templates = int_templates[mask_idx]
    else:
        mask_idx = None

    n_templates = integrated.shape[0]
    k = min(int(n_best), n_templates)

    ny, nx = block.shape[0], block.shape[1]
    out = np.zeros((ny, nx, int(n_best), 4), dtype=np.float32)
    out[..., COL_MIRROR] = 1.0

    rows = None
    if _gpu_lane_allowed():
        try:
            rows = _match_patterns_gpu(
                block, cache, integrated, r_tmpl, theta_tmpl, int_templates,
                gamma, k,
            )
        except Exception as e:
            # A device failure (out of memory, a lost context) must not lose
            # the chunk: the CPU matcher gives the same answer, only slower.
            log.warning("[orientation] GPU matching failed (%s: %s); "
                        "matching this chunk on the CPU", type(e).__name__, e)
    if rows is None:
        rows = np.empty((ny, nx, k, 4))
        for iy in range(ny):
            for ix in range(nx):
                pattern = np.asarray(block[iy, ix], dtype=float)
                with PYXEM_LOCK:        # serialise pyxem's numba matcher (not thread-safe)
                    polar = _slice_radial_integrate(
                        pattern, factors, factors_slice, slices, NR, NA, mean=True
                    )
                    polar = np.nan_to_num(polar ** gamma).T.astype(float)
                    result = _mixed_matching_lib_to_polar(
                        polar,
                        integrated_templates=integrated,
                        r_templates=r_tmpl,
                        theta_templates=theta_tmpl,
                        intensities_templates=int_templates,
                        n_keep=None, frac_keep=1.0, n_best=k, transpose=False,
                    )
                rows[iy, ix] = np.atleast_2d(result)[:k]

    lib = rows[..., 0].astype(int)
    if mask_idx is not None:
        lib = mask_idx[lib]
    out[:, :, :k, COL_LIB_IDX] = lib
    out[:, :, :k, COL_CORR] = rows[..., 1]
    out[:, :, :k, COL_ANGLE] = rows[..., 2] / NA * 360.0 - 180.0
    out[:, :, :k, COL_MIRROR] = rows[..., 3]

    # ── Live IPF RGB preview (X | Y | Z stacked channel-wise) ────────────────
    if shm_name is not None and block_info and 0 in block_info:
        try:
            loc = block_info[0]["array-location"]
            ys, xs = loc[0], loc[1]
            from multiprocessing import shared_memory as _shm_mod
            shm = _shm_mod.SharedMemory(name=shm_name, create=False)
            try:
                buf = np.ndarray(tuple(nav_2d_shape) + (9,),
                                 dtype=np.float32, buffer=shm.buf)
                for di, direction in enumerate(("x", "y", "z")):
                    rgb = _chunk_ipf_rgb(out, template_quats, template_phase,
                                         phases_meta, direction)
                    buf[ys[0]:ys[1], xs[0]:xs[1], 3 * di:3 * di + 3] = \
                        rgb.astype(np.float32)
                del buf
            finally:
                shm.close()
        except Exception as e:
            log.debug("live IPF preview shm write failed: %s", e)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Batch driver
# ─────────────────────────────────────────────────────────────────────────────

def _do_compute_orientations(
    signal,
    sim,
    params: dict,
    main_window=None,
    signal_tree=None,
    shm_name: Optional[str] = None,
    stopped_flag=None,
    cache: Optional[dict] = None,
    client=None,
) -> Optional[SpyDEOrientationMap]:
    """
    Batch orientation mapping over a (nav_y, nav_x, KY, KX) signal.

    params: n_best (int), gamma (float), normalize_templates (bool),
            rot_mask (bool array over templates | None).

    Same submission strategy as find_vectors: GPU/CPU lane dispatch when a
    distributed client with a designated GPU worker is reachable, single
    future otherwise, local scheduler without a client (tests).  NEVER
    computes the full dataset (per-chunk slices only).

    An explicit ``client=`` wins over the in-app main_window/signal_tree
    lookups (the spyde.api / script path).
    """
    import dask.array as da

    tic = time.time()
    nav_dim = signal.axes_manager.navigation_dimension
    if nav_dim != 2:
        raise NotImplementedError(
            "Orientation mapping currently supports 2D navigation only"
        )
    sig_dim = signal.axes_manager.signal_dimension

    if cache is None:
        cache = build_matching_cache(signal, sim)
    template_quats, template_phase = template_tables(sim)
    phases_meta = [phase_to_dict(p) for p in sim_phases_list(sim)]

    n_best = int(params.get("n_best", 5))
    gamma = float(params.get("gamma", 0.5))
    normalize_templates = bool(params.get("normalize_templates", True))
    rot_mask = params.get("rot_mask")

    raw = signal.data
    nav_shape = tuple(raw.shape[:nav_dim])

    # ── Chunked dask array: storage-aligned, no ghosts needed ────────────────
    if isinstance(raw, np.ndarray):
        frame_mb = raw.shape[-2] * raw.shape[-1] * 4 / 1e6
        target = max(4, int(np.sqrt(96.0 / max(frame_mb, 1e-3))))
        chunks = (min(target, nav_shape[0]), min(target, nav_shape[1])) \
            + raw.shape[nav_dim:]
        da_data = da.from_array(raw, chunks=chunks)
    else:
        sig_ok = all(len(c) == 1 for c in raw.chunks[nav_dim:])
        if sig_ok:
            da_data = raw
        else:
            da_data = raw.rechunk(
                raw.chunks[:nav_dim] + tuple(raw.shape[nav_dim:])
            )

    # ── Client / lanes (shared helpers; same env policy as find_vectors) ─────
    if client is None and signal_tree is not None:
        client = getattr(signal_tree, "client", None)
    if client is None and main_window is not None:
        client = getattr(getattr(main_window, "dask_manager", None),
                         "client", None)

    chunk_fn = functools.partial(
        _match_chunk,
        n_best=n_best,
        gamma=gamma,
        normalize_templates=normalize_templates,
        rot_mask=rot_mask,
        template_quats=template_quats,
        template_phase=template_phase,
        phases_meta=phases_meta,
        shm_name=shm_name,
        nav_2d_shape=tuple(nav_shape),
    )

    sig_axes_idx = list(range(nav_dim, nav_dim + sig_dim))

    def _build(cache_obj):
        # The big read-only matching cache is passed as a map_blocks arg; when
        # distributed it's a scattered Future (shared once), else the inline dict.
        return da.map_blocks(
            chunk_fn, da_data, cache_obj, dtype=np.float32,
            drop_axis=sig_axes_idx, new_axis=[nav_dim, nav_dim + 1],
            chunks=da_data.chunks[:nav_dim] + ((n_best,), (4,)),
            meta=np.empty((0,) * (nav_dim + 2), dtype=np.float32),
        )

    log.debug("[orientation] graph built in %.1f s (%d templates, n_best=%d)",
              time.time() - tic, len(template_quats), n_best)
    if stopped_flag is not None and stopped_flag[0]:
        return None

    def _threaded():
        # Pin the threaded scheduler: a bare .compute() silently runs on any
        # ambient distributed Client (dask makes a live Client the global
        # default), changing where — and with what thread count — the matcher's
        # parallel tie-breaking executes. Also the resilient in-process fallback.
        return _build(cache).compute(scheduler="threads")

    # ── Submit ────────────────────────────────────────────────────────────────
    tic = time.time()
    result4 = None
    if client is not None:
        # Scatter the cache (broadcast) so it isn't pickled into every task.
        try:
            cache_arg = client.scatter(cache, broadcast=True)
        except Exception:
            cache_arg = cache
        try:
            from spyde.compute_dispatch import split_workers_for_gpu, dispatch_chunks
            # Split lanes only when the GPU worker will really match on the GPU
            # (_match_chunk's _gpu_lane_allowed); a "GPU lane" running the CPU
            # matcher just starves the other workers of chunks.
            gpu_addrs, cpu_addrs = (split_workers_for_gpu(client)
                                    if gpu_matching_available() else ([], []))
            if gpu_addrs and cpu_addrs:
                result4 = dispatch_chunks(
                    client, _build(cache_arg), nav_dim, gpu_addrs, cpu_addrs,
                    stopped_flag=stopped_flag, fill_value=0.0, label="orientation",
                )
                if result4 is None:
                    return None
            else:
                future = client.compute(_build(cache_arg))
                while not future.done():
                    if stopped_flag is not None and stopped_flag[0]:
                        try:
                            future.cancel()
                        except Exception as e:
                            log.debug("cancelling orientation compute future failed: %s", e)
                        return None
                    time.sleep(0.1)
                result4 = future.result()
        except Exception as e:
            # A worker dying mid-compute loses the scattered cache and cancels the
            # graph (FutureCancelledError / KilledWorker). Recover by recomputing
            # in-process on the threaded scheduler — slower, but it always finishes.
            if stopped_flag is not None and stopped_flag[0]:
                return None
            log.warning("[orientation] distributed compute failed (%s: %s); "
                        "falling back to in-process threaded compute…",
                        type(e).__name__, e)
            result4 = _threaded()
    else:
        result4 = _threaded()
    log.debug("[orientation] matched %d patterns in %.1f s",
              nav_shape[0] * nav_shape[1], time.time() - tic)

    if stopped_flag is not None and stopped_flag[0]:
        return None

    # ── Resolve quaternions and build the container ──────────────────────────
    quats = resolve_quaternions(result4, template_quats)
    lib = np.clip(result4[..., COL_LIB_IDX].astype(int), 0,
                  len(template_phase) - 1)
    om = SpyDEOrientationMap(
        quats=quats,
        corr=result4[..., COL_CORR].astype(np.float32),
        phase_idx=template_phase[lib].astype(np.int16),
        mirror=result4[..., COL_MIRROR].astype(np.int8),
        phases=phases_meta,
        nav_axes=list(signal.axes_manager.navigation_axes),
        params=dict(params),
    )

    # Final authoritative shm write (covers any chunk whose live write failed)
    if shm_name is not None:
        try:
            from multiprocessing import shared_memory as _shm_mod
            shm = _shm_mod.SharedMemory(name=shm_name, create=False)
            try:
                buf = np.ndarray(tuple(nav_shape) + (9,), dtype=np.float32,
                                 buffer=shm.buf)
                for di, direction in enumerate(("x", "y", "z")):
                    buf[..., 3 * di:3 * di + 3] = \
                        om.ipf_color_map(direction).astype(np.float32)
                del buf
            finally:
                shm.close()
        except Exception as e:
            log.debug("final IPF preview shm write failed: %s", e)

    return om
