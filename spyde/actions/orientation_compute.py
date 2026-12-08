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

# Held by a chunk for its whole CPU match (see _match_chunk).
_CPU_CHUNK_LOCK = threading.Lock()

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
    # An empty rotation set makes diffsims reduce over nothing deep inside
    # the simulation; name the phase instead.
    for phase, rotation in zip(phases, rotations):
        if rotation.size == 0:
            raise ValueError(
                f"no orientations to simulate for phase {phase.name!r} "
                f"(point group {phase.point_group.name}) at {resolution}° resolution")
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


_POLAR_GEOMETRY: "OrderedDict" = None
_POLAR_GEOMETRY_SIZE = 4


def _polar_geometry_key(signal, npt_rad, npt_azim):
    """What ``calibration.get_slices2d`` depends on: the signal axes' pixel
    positions and the detector's affine transformation."""
    import hashlib
    digest = hashlib.blake2b(digest_size=16)
    for axis in signal.axes_manager.signal_axes:
        digest.update(np.ascontiguousarray(axis.axis, dtype=np.float64).tobytes())
        digest.update(b"|")
    affine = signal.metadata.get_item("General.affine_transformation")
    digest.update(repr(None if affine is None else np.asarray(affine).tolist()).encode())
    return digest.hexdigest(), int(npt_rad), int(npt_azim)


def _slices_with_affine_kept(signal, npt_rad, npt_azim):
    """``get_slices2d`` on a copy of the stored affine.

    pyxem negates the affine's off-diagonal in place while it builds the
    slices, so the stored calibration flipped on every call: a tilted ellipse
    came back mirrored every second integration, and this cache alternated
    between the right geometry and the wrong one.
    """
    affine = signal.metadata.get_item("General.affine_transformation", None)
    if affine is None:
        return signal.calibration.get_slices2d(npt_rad, npt_azim)
    signal.metadata.set_item("General.affine_transformation",
                             np.array(affine, dtype=float, copy=True))
    try:
        return signal.calibration.get_slices2d(npt_rad, npt_azim)
    finally:
        signal.metadata.set_item("General.affine_transformation", affine)


def polar_geometry(signal, npt_rad, npt_azim):
    """``signal.calibration.get_slices2d(npt_rad, npt_azim)``, remembered per
    detector geometry.

    pyxem builds it in Python, polygon by polygon: 15 s for a 256x256 detector,
    and every library, refine overlay and map compute on the same scan needs
    the same one. Callers only read the arrays.
    """
    global _POLAR_GEOMETRY
    from collections import OrderedDict
    key = _polar_geometry_key(signal, npt_rad, npt_azim)
    with PYXEM_LOCK:        # pyxem's geometry build is not thread-safe
        if _POLAR_GEOMETRY is None:
            _POLAR_GEOMETRY = OrderedDict()
        hit = _POLAR_GEOMETRY.get(key)
        if hit is not None:
            _POLAR_GEOMETRY.move_to_end(key)
            return hit
        geometry = _slices_with_affine_kept(signal, npt_rad, npt_azim)
        _POLAR_GEOMETRY[key] = geometry
        while len(_POLAR_GEOMETRY) > _POLAR_GEOMETRY_SIZE:
            _POLAR_GEOMETRY.popitem(last=False)
        return geometry


def build_matching_cache(signal, sim) -> dict:
    """
    Pre-compute polar slices and templates (geometry- and library-dependent
    only).  Identical maths to the refine-step cache in actions/pyxem.py.
    """
    from pyxem.utils.indexation_utils import (
        _get_integrated_polar_templates, _norm_rows,
    )

    NR, NA = 100, 360
    slices, factors, factors_slice, radial_range = polar_geometry(signal, NR, NA)
    with PYXEM_LOCK:        # pyxem template build is not thread-safe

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
# GPU matching (pyxem's matcher on torch, spyde.external.pyxem)
# ─────────────────────────────────────────────────────────────────────────────

# Probed once per process: a failed CUDA initialisation does not fix itself
# mid-run.
_gpu_matching_state: dict = {"checked": False, "ok": False}
_gpu_matching_lock = threading.Lock()


def gpu_matching_available() -> bool:
    """True when torch has a CUDA device in this process, so pyxem's matcher can
    run on the GPU through :mod:`spyde.external.pyxem.torch_template_matching`."""
    with _gpu_matching_lock:
        if not _gpu_matching_state["checked"]:
            ok = False
            try:
                from spyde.external.pyxem.torch_template_matching import cuda_device
                ok = cuda_device() is not None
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
    # Policy first: a CPU-lane worker never asks torch about CUDA.
    return _gpu_task_allowed() and gpu_matching_available()


def _match_patterns_gpu(block, cache, integrated, r_tmpl, theta_tmpl,
                        int_templates, gamma, k) -> np.ndarray:
    """pyxem's matcher on the GPU for every pattern of a (ny, nx, KY, KX) block.

    Returns (ny, nx, k, 4) float64 rows exactly as ``_mixed_matching_lib_to_polar``
    gives them on the CPU (in-plane angle still a bin index).

    No ``PYXEM_LOCK``: that lock guards numba's CPU threading layer, and the
    torch path runs no numba code.
    """
    from spyde.actions.find_vectors.gpu_runtime import _gpu_slots
    from spyde.device_lock import accelerator_lock
    from spyde.external.pyxem.torch_template_matching import (
        cuda_device, index_cartesian_patterns,
    )

    ny, nx = block.shape[0], block.shape[1]
    frames = np.asarray(block).reshape((ny * nx,) + tuple(block.shape[2:]))
    device = cuda_device()
    # Bounds how many chunks hold device memory at once (SPYDE_FV_GPU_CONC),
    # shared with find_vectors so the two never oversubscribe one card.
    with _gpu_slots(), accelerator_lock(device):
        rows = index_cartesian_patterns(
            frames, cache["factors"], cache["factors_slice"], cache["slices"],
            cache["NR"], cache["NA"], integrated, r_tmpl, theta_tmpl, int_templates,
            None, 1.0, k, gamma=gamma, device=device,
        )
    return rows.reshape(ny, nx, k, 4)


def _limit_numba_threads() -> None:
    """On a dask worker, run pyxem's parallel numba matcher on the worker's
    own thread count, not every core of the machine.

    Every CPU worker matches at once, and numba's default is all cores per
    process: eight workers ran ~400 threads on 48 cores, which starved the GPU
    lane's host thread (its chunks took 6x longer) and overran the cores the
    cluster was sized to leave for the app. The setting is per calling thread."""
    try:
        from distributed import get_worker
        threads = int(get_worker().state.nthreads)
    except Exception:
        return                      # not on a worker: keep numba's default
    try:
        import numba
        numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
    except Exception as e:
        log.debug("[orientation] numba thread limit not applied: %s", e)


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
    matcher on torch (``spyde.external.pyxem``), batched; everywhere else, and
    if the device fails, through pyxem's numba CPU matcher one pattern at a
    time under ``PYXEM_LOCK``.

    When shm_name is set, also writes this block's IPF RGB for the X, Y and
    Z directions into the live (nav_y, nav_x, 9) shared-memory buffer at the
    block's location so the GUI sees all three orientation maps paint in.
    """
    # Zero-size blocks: dask meta inference calls chunk fns on empty arrays
    # in the CLIENT process — return the right structure, do no work.
    if block.size == 0:
        return np.empty((0, 0, n_best, 4), dtype=np.float32)

    from spyde.external.pyxem.torch_template_matching import pyxem_original

    # pyxem's own numba functions, even where spyde.external has bound the
    # torch stand-ins into pyxem: this is the CPU lane and the GPU's fallback.
    _mixed_matching_lib_to_polar = pyxem_original("_mixed_matching_lib_to_polar")
    _slice_radial_integrate = pyxem_original("_slice_radial_integrate")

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
        # One chunk at a time per process, start to finish: two chunks taking
        # turns pattern by pattern on PYXEM_LOCK both finish late, while in
        # turn the second is simply next, its data already loaded.
        with _CPU_CHUNK_LOCK:
            _limit_numba_threads()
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


def _warm_chunk(chunk_fn, cache, sig_shape, dtype):
    """Run ``chunk_fn`` once on a one-pattern block, on the path this worker
    will take: numba compiles the CPU matcher (seconds, once per process), or
    torch brings up CUDA and uploads the template library. A failure is left
    for the real chunks to meet, which fall back or raise as they always do."""
    rng = np.random.default_rng(0)
    block = rng.random((1, 1) + tuple(sig_shape)).astype(dtype, copy=False)
    try:
        chunk_fn(block, cache)
    except Exception as e:
        log.debug("[orientation] matcher warmup failed: %s", e)
    return True


def _warm_workers(client, chunk_fn, cache_arg, sig_shape, dtype, stopped_flag,
                  timeout_s: float = 180.0) -> bool:
    """Warm every worker's matcher before any chunk is timed or placed.

    Each worker otherwise pays its warmup inside its first chunk: the GPU lane
    looks slow for its first chunk and the CPU workers sit compiling, which is
    the slow start. Pinned to each worker so every process is warmed, run as
    tasks so warmup happens on the task threads the chunks use. Returns False
    when stopped."""
    from spyde.compute_dispatch import reliable_sleep
    try:
        workers = list(client.scheduler_info(n_workers=-1)["workers"])
    except Exception as e:
        log.debug("[orientation] no worker list for warmup: %s", e)
        return True
    futures = [
        client.submit(_warm_chunk, chunk_fn, cache_arg, tuple(sig_shape), dtype,
                      workers=[address], allow_other_workers=False, pure=False)
        for address in workers
    ]
    deadline = time.time() + timeout_s
    try:
        while not all(f.done() for f in futures):
            if stopped_flag is not None and stopped_flag[0]:
                return False
            if time.time() > deadline:
                log.warning("[orientation] matcher warmup still running after "
                            "%.0f s; dispatching anyway", timeout_s)
                break
            reliable_sleep(0.05)
    finally:
        for f in futures:
            try:
                f.release()
            except Exception as e:
                log.debug("releasing a warmup future failed: %s", e)
    return True


# Nav side of a chunk: 256 patterns, one torch batch. Small enough that a CPU
# worker finishes one in a few seconds, so the end of a run waits on at most
# one short CPU chunk; a stored 32x32 chunk was 1024 patterns, ~30 s on a CPU
# worker, while the GPU sat idle.
_CHUNK_SIDE = 16


def _nav_chunk_side(frame_pixels: int) -> int:
    """Nav side of a chunk: ``_CHUNK_SIDE``, smaller for big frames so a chunk
    stays inside a ~96 MB float32 budget."""
    frame_mb = frame_pixels * 4 / 1e6
    return int(min(_CHUNK_SIDE, max(4, np.sqrt(96.0 / max(frame_mb, 1e-3)))))


def _split_chunks(chunks, target: int) -> tuple:
    """Each chunk split into near-equal pieces of at most ``target``."""
    out = []
    for size in chunks:
        pieces = max(1, -(-int(size) // int(target)))
        base, extra = divmod(int(size), pieces)
        out.extend(base + (1 if i < extra else 0) for i in range(pieces))
    return tuple(out)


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
    target = _nav_chunk_side(raw.shape[-2] * raw.shape[-1])
    if isinstance(raw, np.ndarray):
        chunks = (min(target, nav_shape[0]), min(target, nav_shape[1])) \
            + raw.shape[nav_dim:]
        da_data = da.from_array(raw, chunks=chunks)
    else:
        # Stored chunks are only ever SPLIT, never merged or shifted, so each
        # chunk still reads exactly one stored chunk.
        nav_chunks = tuple(_split_chunks(c, target) for c in raw.chunks[:nav_dim])
        sig_ok = all(len(c) == 1 for c in raw.chunks[nav_dim:])
        if sig_ok and nav_chunks == tuple(raw.chunks[:nav_dim]):
            da_data = raw
        else:
            da_data = raw.rechunk(nav_chunks + tuple(raw.shape[nav_dim:]))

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
        # As ONE object under a key of its own: scattering the dict itself names
        # the cluster data after the dict's keys ('factors', 'NA', ...), so a
        # second run on the same client collided with the first and lost its
        # dependencies.
        try:
            [cache_arg] = client.scatter([cache], broadcast=True, hash=False)
        except Exception:
            cache_arg = cache
        try:
            from spyde.compute_dispatch import split_workers_for_gpu, dispatch_chunks
            # Split lanes only when the GPU worker will really match on the GPU
            # (_match_chunk's _gpu_lane_allowed); a "GPU lane" running the CPU
            # matcher just starves the other workers of chunks.
            gpu_addrs, cpu_addrs = (split_workers_for_gpu(client)
                                    if gpu_matching_available() else ([], []))
            if not _warm_workers(client, chunk_fn, cache_arg,
                                 da_data.shape[nav_dim:], da_data.dtype, stopped_flag):
                return None
            if gpu_addrs and cpu_addrs:
                info = client.scheduler_info(n_workers=-1)["workers"]
                gpu_threads = sum(int(info[a].get("nthreads", 1))
                                  for a in gpu_addrs if a in info)
                result4 = dispatch_chunks(
                    client, _build(cache_arg), nav_dim, gpu_addrs, cpu_addrs,
                    stopped_flag=stopped_flag, fill_value=0.0, label="orientation",
                    # PYXEM_LOCK: a CPU worker matches one chunk at a time;
                    # the second is its next chunk, already loaded.
                    cpu_slots_per_worker=2,
                    gpu_cap=max(1, gpu_threads),
                    tail_to_gpu=True,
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
