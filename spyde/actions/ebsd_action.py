"""
ebsd_action.py — the staged "EBSD Indexing" wizard.

**This is the 4D-STEM orientation wizard, with bands instead of spots.** The
workflow is deliberately the same one, stage for stage, because it is the same
job: pick a crystal, build a library of simulated patterns, watch the match
under the crosshair until the parameters are right, then run the whole field
and get an IPF map.

    Orientation Mapping (4D-STEM)      EBSD Indexing (here)
    ------------------------------     -------------------------------------
    1 Load     .cif + voltage          1 Load     .cif + voltage + detector PC
    2 Library  angle res -> diffsims   2 Library  angle step -> simulated
               template library                   pattern dictionary
    3 Refine   matched template's      3 Refine   matched orientation's Kikuchi
               SPOTS on the live DP               BANDS on the live pattern
    4 Run      whole-field match ->    4 Run      whole-field index (+ optional
               IPF-Z map                          refinement) -> IPF-Z map

Everything downstream of the fit is literally shared code: the result is packed
into a :class:`~spyde.signals.orientation_map.SpyDEOrientationMap`, so the IPF
colouring, the 3-D IPF explorer, the point selector and the direction toggle
built for 4D-STEM all work here untouched. That reuse is the reason the
display half of this module is small.

The compute lives in :mod:`de_ebsd.pipeline.ebsd` (dictionary indexing, refinement,
preprocessing, band geometry); this module is only the interactive wiring.
"""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

from spyde.actions.context import src_plot_tree as _src_plot_tree
from de_shell.actions.wizard import WizardController
from de_shell.ipc import emit, emit_progress, emit_status
from spyde.backend.error_details import emit_error

log = logging.getLogger(__name__)

DEFAULTS = dict(
    cif_path="",
    space_group=225,
    accelerating_voltage=20.0,
    min_dspacing=0.7,
    pc_x=0.5, pc_y=0.5, pc_z=0.55,
    step_deg=4.0,
    background="dynamic",
    background_sigma=8.0,
    n_bands=12,
    show_zone_axes=False,
    keep=4,
    refine=True,
    refine_steps=120,
)

#: Live-preview dictionaries above this many entries make each navigator move
#: cost more than a frame, so the Refine tab stops feeling live. The step size
#: is the user's lever; this only decides when to warn them.
_LIVE_DICT_WARN = 200_000


class EbsdWizard(WizardController):
    """Owns the EBSD wizard state: the phase and its reflectors, the simulated
    dictionary (resident on the compute device for the live match), the band
    overlay on the pattern plot, and the background correction that both the
    live match and the whole-field run must apply identically."""

    key = "ebsd"

    #: Declared parameter schema — one source of truth for every host (the
    #: Electron caret mirrors these; see registry._WIZARD_SCHEMAS).
    parameters = {
        "cif_path": {
            "name": "Crystal (.cif)", "type": "file", "default": "",
            "extensions": [".cif"], "tab": "Load",
        },
        "space_group": {
            "name": "Space group", "type": "int", "default": 225,
            "min": 1, "max": 230, "tab": "Load",
        },
        "accelerating_voltage": {
            "name": "Voltage (kV)", "type": "float", "default": 20.0,
            "min": 1.0, "max": 50.0, "step": 1.0, "tab": "Load",
        },
        "pc_x": {
            "name": "PC x", "type": "float", "default": 0.5,
            "min": 0.0, "max": 1.0, "step": 0.005, "tab": "Load",
        },
        "pc_y": {
            "name": "PC y", "type": "float", "default": 0.5,
            "min": 0.0, "max": 1.0, "step": 0.005, "tab": "Load",
        },
        "pc_z": {
            "name": "Detector distance", "type": "float", "default": 0.55,
            "min": 0.05, "max": 2.0, "step": 0.005, "tab": "Load",
        },
        "step_deg": {
            "name": "Angle step (°)", "type": "float", "default": 4.0,
            "min": 0.5, "max": 15.0, "step": 0.5, "tab": "Library",
        },
        "min_dspacing": {
            "name": "Min d-spacing (Å)", "type": "float", "default": 0.7,
            "min": 0.3, "max": 3.0, "step": 0.05, "tab": "Library",
        },
        "background": {
            "name": "Background", "type": "enum", "default": "dynamic",
            "choices": ["dynamic", "static", "both", "none"], "tab": "Library",
        },
        "background_sigma": {
            "name": "Background σ (px)", "type": "float", "default": 8.0,
            "min": 1.0, "max": 40.0, "step": 0.5, "tab": "Library",
        },
        "n_bands": {
            "name": "Bands drawn", "type": "int", "default": 12,
            "min": 1, "max": 80, "tab": "Refine",
        },
        "show_zone_axes": {
            "name": "Zone axes", "type": "bool", "default": False,
            "tab": "Refine",
        },
        "keep": {
            "name": "N best", "type": "int", "default": 4,
            "min": 1, "max": 20, "tab": "Run",
        },
        "refine": {
            "name": "Refine orientations", "type": "bool", "default": True,
            "tab": "Run",
        },
        "refine_steps": {
            "name": "Refine steps", "type": "int", "default": 120,
            "min": 10, "max": 600, "step": 10, "tab": "Run",
        },
    }

    def __init__(self, session, tree, *, phase, reflectors, indexer, euler,
                 detector, pc, background, background_sigma, static_ref,
                 voltage, geometry=None, overlay=None):
        super().__init__(session, tree)
        self.phase = phase
        self.reflectors = reflectors
        self.indexer = indexer            # SinglePatternIndexer (resident)
        self.euler = euler                # (D, 3) the dictionary's orientations
        self.detector = detector
        self.pc = pc
        # The detector's angles relative to the sample, as keyword arguments
        # of the de_ebsd.pipeline.ebsd simulators (_resolve_geometry).
        self.geometry = dict(geometry or _resolve_geometry(None))
        self.background = background
        self.background_sigma = float(background_sigma)
        self.static_ref = static_ref
        self.voltage = float(voltage)
        self.overlay = overlay
        self.refine: dict = {}

    # ── the background correction, applied identically everywhere ─────────────
    @property
    def sim_sigma(self):
        """The high-pass the SIMULATED patterns must also get.

        Both sides of a cross-correlation have to go through the same filter.
        The ``dynamic`` pass is a high-pass and applies to both; the ``static``
        pass subtracts a detector artefact that simulated patterns do not have,
        so it applies to the experimental side only.
        """
        return (self.background_sigma if self.background in ("dynamic", "both")
                else None)

    def correct(self, patterns):
        """Apply the wizard's background correction to one pattern or a stack.

        The live match and the whole-field run MUST correct the same way: NCC
        is invariant to gain and offset but not to a spatial gradient, so a
        pattern corrected differently from the dictionary's expectations scores
        differently, and the crosshair preview would stop predicting the map
        (:mod:`de_ebsd.pipeline.ebsd.preprocess`).
        """
        # float32 throughout: every consumer (the matmul, the refinement, the
        # background pass) computes in float32, so a float64 copy here only
        # doubled the memory of every block for digits that are discarded.
        if self.background in (None, "none"):
            return np.asarray(patterns, np.float32)
        from de_ebsd.pipeline.ebsd.preprocess import remove_background
        arr = np.asarray(patterns, np.float32)
        single = arr.ndim == 2
        if single:
            arr = arr[None]
        out = remove_background(arr, method=self.background,
                                sigma=self.background_sigma,
                                static_reference=self.static_ref)
        return out[0] if single else out

    def remove(self) -> None:
        if self._closed:
            return
        self._closed = True
        from spyde.actions.vector_overlay import remove_overlay_node
        remove_overlay_node(self.tree, self.overlay)
        self.overlay = None
        self.indexer = None
        if getattr(self.tree, "_ebsd_wizard", None) is self:
            self.tree._ebsd_wizard = None


def ebsd_indexing(ctx, action_name: str = "EBSD Indexing", **kwargs):
    """Parent toolbar action — a no-op; the Electron toolbar opens the staged
    EBSD wizard (which drives the ``ebsd_*`` handlers) instead."""
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _detector_shape(signal) -> tuple[int, int]:
    """``(dy, dx)`` of one pattern."""
    axes = signal.axes_manager.signal_axes
    return (int(axes[1].size), int(axes[0].size))


def _resolve_pc(signal, payload) -> tuple[float, float, float]:
    """The projection centre: explicit payload values win, else the one the
    scan records (:func:`spyde.actions.pattern_center.read`, which Plot Control
    edits), else the default."""
    from spyde.actions import pattern_center

    base = list(pattern_center.read(signal))
    for i, key in enumerate(("pc_x", "pc_y", "pc_z")):
        if payload.get(key) is not None:
            base[i] = float(payload[key])
    return tuple(base)


def _resolve_geometry(signal) -> dict:
    """The detector's orientation relative to the sample, in degrees, as the
    keyword arguments every ``de_ebsd.pipeline.ebsd`` simulator takes.

    Read from the microscope set-up the phase viewer edits
    (:func:`de_ebsd.pipeline.ebsd.microscope.read_setup`: metadata, then the detector
    recorded with the scan, then the EBSD defaults), so the dictionary, the
    drawn bands and the viewer all see the same geometry.
    """
    from de_ebsd.pipeline.ebsd.bands import DETECTOR_TILT, SAMPLE_TILT
    from de_ebsd.pipeline.ebsd.microscope import read_setup

    geometry = {"sample_tilt": SAMPLE_TILT, "detector_tilt": DETECTOR_TILT,
                "azimuthal": 0.0, "twist": 0.0}
    if signal is None:
        return geometry
    try:
        setup = read_setup(signal)
    except Exception as e:
        log.debug("no microscope set-up on the scan (%s); EBSD defaults", e)
        return geometry
    if setup.microscope != "SEM":
        return geometry
    return {key: float(setup[key]) for key in geometry}


def _nav_shape(signal) -> tuple[int, int]:
    nav = signal.axes_manager.navigation_shape       # (x, y) in hyperspy order
    return (int(nav[1]), int(nav[0]))


#: Target bytes per navigation chunk (float32) when the scan arrives EAGER and
#: has to be given a chunking of its own. A lazy signal keeps the chunking it
#: was loaded with.
NAV_BLOCK_BYTES = 256 << 20        # 256 MiB


def _nav_block_rows(signal, budget_bytes: int | None = None) -> int:
    """Navigation rows per chunk for a scan that has no chunking yet."""
    ny, nx = _nav_shape(signal)
    dy, dx = _detector_shape(signal)
    per_row = max(1, nx * dy * dx * 4)
    budget = int(budget_bytes if budget_bytes is not None else NAV_BLOCK_BYTES)
    return int(max(1, min(budget // per_row, ny)))


def _lazy_scan(signal):
    """The scan as a dask array chunked over NAVIGATION, patterns whole.

    **Never materialise the scan** (CLAUDE.md's memory-safety rule): at float32
    a 512x512 map of 60x60 patterns is 3.8 GB, and a real detector is far
    bigger than 60x60. kikuchipy indexes over a chunked dask array for exactly
    this reason and so does everything below — every stage is per-pattern
    (correction, indexing, refinement) or needs only the four nearest
    neighbours (the ADP map), so it is embarrassingly parallel over navigation
    chunks and nothing ever needs more than a chunk resident.

    Chunking is hyperspy's own ``LazySignal.rechunk``, which is what
    ``BaseSignal.map`` uses to prepare its input — it takes navigation and
    signal chunks separately off the axes manager, so this does not have to
    know which array axes are which:

    * ``sig_chunks=-1`` — a chunk holds WHOLE patterns. A chunk holding part
      of one makes every read useless (the storage-alignment argument from the
      live-display notes) and is the one case where merging is worth the
      shuffle. EBSD readers do not normally split the detector, hence the
      warning when one has.
    * ``nav_chunks=None`` for an already-lazy signal — keep the chunking it was
      loaded with rather than reshuffling a multi-GB array to a theoretical
      optimum. An eager one gets a nav chunking sized by the byte budget;
      its patterns are already in RAM, so that buys parallelism, not memory.

    ``inplace=False`` throughout: this must not repoint the live signal's own
    chunking, which the navigator reads through.
    """
    lazy = signal if getattr(signal, "_lazy", False) else signal.as_lazy()
    chunks = getattr(lazy.data, "chunks", None)
    sig_split = chunks and any(len(c) > 1 for c in chunks[-2:])
    if sig_split:
        log.warning("EBSD patterns are split across chunks %s — merging the "
                    "signal axes so a chunk holds whole patterns",
                    tuple(chunks[-2:]))
    # Array order: (ny, nx) rows-first, matching signal.data.
    nav_chunks = None if getattr(signal, "_lazy", False) else (
        _nav_block_rows(signal), -1)
    return lazy.rechunk(nav_chunks=nav_chunks, sig_chunks=-1,
                        inplace=False).data


def _scan_mean(scan) -> np.ndarray:
    """The mean pattern over the whole scan, as a dask reduction.

    This is the ``static`` background reference (what a flat-field image
    approximates) — a whole-scan reduction, which is exactly the kind of thing
    that invites reading the whole scan. dask streams it chunk by chunk.
    """
    return np.asarray(scan.mean(axis=(0, 1)).compute(scheduler="threads"),
                      np.float32)


def _phase_for(payload, signal):
    """The orix Phase to index with: a .cif if one was chosen, else a bare
    space-group phase (which still gives the right IPF colour key, just a
    generic cubic band set)."""
    from orix.crystal_map import Phase
    cif = payload.get("cif_path") or ""
    if cif:
        from spyde.crystal_phase import phase_from_cif
        return phase_from_cif(cif)
    sg = int(payload.get("space_group") or DEFAULTS["space_group"])
    return Phase(name="phase", space_group=sg)


def _emit_match(window_id, euler, score) -> None:
    """Stream the live single-pattern match to the caret's Refine tab."""
    emit({"type": "ebsd_match", "window_id": window_id, "ok": True,
          "phi1": float(np.rad2deg(euler[0])), "Phi": float(np.rad2deg(euler[1])),
          "phi2": float(np.rad2deg(euler[2])), "score": float(score)})


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — "Build Dictionary" (the analogue of om_generate_library)
# ─────────────────────────────────────────────────────────────────────────────

def ebsd_build_dictionary(session, plot, payload) -> None:
    """Sample orientation space, simulate a pattern for each, and switch on the
    LIVE band overlay: from here the matched orientation's Kikuchi bands are
    drawn on whatever pattern the navigator is sitting on."""
    src, tree = _src_plot_tree(session, plot)
    if src is None or tree is None:
        emit_error("Build Dictionary: no active dataset")
        return
    root = tree.root
    if root.axes_manager.signal_dimension != 2 or \
            root.axes_manager.navigation_dimension != 2:
        emit_error("EBSD Indexing needs a 2-D scan of 2-D patterns")
        return

    step = float(payload.get("step_deg", DEFAULTS["step_deg"]))
    voltage = float(payload.get("accelerating_voltage",
                                DEFAULTS["accelerating_voltage"]))
    min_d = float(payload.get("min_dspacing", DEFAULTS["min_dspacing"]))
    background = str(payload.get("background", DEFAULTS["background"]))
    bg_sigma = float(payload.get("background_sigma", DEFAULTS["background_sigma"]))
    n_bands = int(payload.get("n_bands", DEFAULTS["n_bands"]))
    zone_axes = bool(payload.get("show_zone_axes", DEFAULTS["show_zone_axes"]))
    pc = _resolve_pc(root, payload)
    geometry = _resolve_geometry(root)
    detector = _detector_shape(root)
    window_id = getattr(src, "window_id", None) or payload.get("window_id")

    emit_status("EBSD: building the pattern dictionary…")

    def _work():
        try:
            from de_ebsd.pipeline.ebsd.bands import cubic_reflectors, reflectors_from_phase
            from de_ebsd.pipeline.ebsd.indexing import (
                SinglePatternIndexer, sample_orientations, simulate_dictionary,
            )

            phase = _phase_for(payload, root)
            try:
                reflectors = reflectors_from_phase(
                    phase, min_dspacing=min_d, voltage_kv=voltage)
            except Exception as e:
                log.debug("reflectors from phase failed (%s); generic cubic", e)
                reflectors = cubic_reflectors()

            # Sample the PHASE's fundamental zone: every distinct orientation
            # once. Falls back to an Euler grid if the phase has no usable
            # point group (sample_orientations owns that decision).
            euler = sample_orientations(
                step, point_group=getattr(phase, "point_group", None))
            n = len(euler)
            if n > _LIVE_DICT_WARN:
                emit_status(f"EBSD: {n:,} orientations at {step}° — the live "
                            f"preview will lag; raise the angle step to speed "
                            f"it up")
            emit_status(f"EBSD: simulating {n:,} patterns "
                        f"({len(reflectors)} reflectors)…")

            def _progress(done, total):
                if total:
                    emit_status(f"EBSD: simulating dictionary… "
                                f"{int(100 * done / total)}%")

            # The dictionary is high-passed as it is simulated, with the same
            # sigma the experimental patterns get — both sides of an NCC have
            # to come through the same filter (see EbsdWizard.sim_sigma).
            sim_sigma = (bg_sigma if background in ("dynamic", "both") else None)
            dic = simulate_dictionary(euler, detector, pc,
                                      reflectors=reflectors,
                                      background_sigma=sim_sigma,
                                      progress=_progress, **geometry)
            if dic is None:
                return
            indexer = SinglePatternIndexer(dic, euler)

            # The static reference for background correction is the scan mean;
            # computed once here (streamed, never the whole scan at once), not
            # per preview frame.
            static_ref = None
            if background in ("static", "both"):
                static_ref = _scan_mean(_lazy_scan(root))

            # A rebuilt dictionary replaces the previous wizard wholesale, so
            # its overlay tears down with it rather than stacking a second set
            # of lines on the pattern.
            old = getattr(tree, "_ebsd_wizard", None)
            if old is not None and hasattr(old, "remove"):
                try:
                    old.remove()
                except Exception as e:
                    log.debug("removing prior EBSD wizard failed: %s", e)

            wiz = EbsdWizard(
                session, tree, phase=phase, reflectors=reflectors,
                indexer=indexer, euler=euler, detector=detector, pc=pc,
                background=background, background_sigma=bg_sigma,
                static_ref=static_ref, voltage=voltage, geometry=geometry,
            )
            from spyde.actions.ebsd_overlay import attach_ebsd_band_overlay
            wiz.overlay = attach_ebsd_band_overlay(
                root, indexer, reflectors, tree,
                detector=detector, pc=pc, geometry=geometry,
                correct=wiz.correct, n_bands=n_bands, show_zone_axes=zone_axes,
                on_match=lambda e, s: _emit_match(window_id, e, s),
            )
            # Published only once it is COMPLETE: `tree._ebsd_wizard` is what
            # every other stage tests for, and a refine or an overlay toggle
            # arriving while the overlay was still attaching would find None
            # and silently do nothing.
            tree._ebsd_wizard = wiz

            emit_status(f"EBSD: dictionary ready ({n:,} orientations) — "
                        f"move the crosshair to check the bands")
            emit({"type": "ebsd_dictionary_ready", "window_id": window_id,
                  "n_orientations": int(n), "n_reflectors": int(len(reflectors)),
                  "pc": [float(v) for v in pc]})
        except Exception as e:
            emit_error(f"Build Dictionary failed: {e}")
            log.exception("Build Dictionary failed")

    from spyde.actions.lifecycle import run_on_worker
    run_on_worker(session, _work, name="ebsd-build-dictionary")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — "Refine" (the analogue of om_refine)
# ─────────────────────────────────────────────────────────────────────────────

def ebsd_refine(session, plot, payload) -> None:
    """Live-update the band-overlay knobs — how many bands to draw, whether to
    mark the zone axes, and the projection centre — and redraw at the current
    crosshair position.

    The PC belongs here rather than only on the Load tab because it is the one
    parameter you cannot set from first principles: you nudge it until the
    drawn lines sit on the bands, which is only possible with the overlay live
    in front of you.
    """
    src, tree = _src_plot_tree(session, plot)
    wiz = getattr(tree, "_ebsd_wizard", None) if tree is not None else None
    if wiz is None or wiz.overlay is None:
        return
    params: dict = {}
    if payload.get("n_bands") is not None:
        params["n_bands"] = int(payload["n_bands"])
    if payload.get("show_zone_axes") is not None:
        params["show_zone_axes"] = bool(payload["show_zone_axes"])
    if any(payload.get(k) is not None for k in ("pc_x", "pc_y", "pc_z")):
        pc = _resolve_pc(tree.root, {**{"pc_x": wiz.pc[0], "pc_y": wiz.pc[1],
                                        "pc_z": wiz.pc[2]}, **payload})
        wiz.pc = pc
        params["pc"] = pc
        # Recorded on the scan, so Plot Control's row and the strain wizard
        # read the pattern center the bands were just lined up with.
        from spyde.actions import pattern_center
        pattern_center.write_tree(tree, dict(zip(pattern_center.FIELDS, pc)))
        emit_axes = getattr(session, "_emit_axes", None)
        if emit_axes is not None:
            emit_axes(tree)

    def _work():
        from spyde.actions.ebsd_overlay import set_ebsd_refine_params
        try:
            set_ebsd_refine_params(tree, wiz.overlay, **params)
            wiz.refine = dict(payload)
        except Exception as e:
            log.debug("ebsd_refine failed: %s", e)

    from spyde.actions.lifecycle import run_on_worker
    run_on_worker(session, _work, name="ebsd-refine")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — "Index Map" (the analogue of om_run)
# ─────────────────────────────────────────────────────────────────────────────

def ebsd_run(session, plot, payload) -> None:
    """Index every pattern in the scan against the built dictionary, optionally
    refine each orientation off its dictionary entry, and open the IPF-Z map."""
    src, tree = _src_plot_tree(session, plot)
    wiz = getattr(tree, "_ebsd_wizard", None) if tree is not None else None
    if wiz is None or wiz.indexer is None:
        emit_error("Index Map: build the dictionary first")
        return
    keep = int(payload.get("keep", DEFAULTS["keep"]))
    do_refine = bool(payload.get("refine", DEFAULTS["refine"]))
    steps = int(payload.get("refine_steps", DEFAULTS["refine_steps"]))
    emit_status("EBSD: indexing the scan…")

    # torch's CUDA autograd backward segfaults the first time it runs on a
    # thread whose engine was never initialised; the refinement runs on the
    # worker, so warm the engine here on the dispatch thread first (the same
    # fix vector-orientation mapping needed — CLAUDE.md, GPU Computing).
    if do_refine:
        try:
            from spyde.torch_device import warmup_autograd
            warmup_autograd()
        except Exception as e:
            log.debug("CUDA autograd warmup failed: %s", e)

    def _work():
        try:
            _run_indexing(session, tree, wiz, keep=keep, refine=do_refine,
                          steps=steps)
        except Exception as e:
            emit_error(f"Index Map failed: {e}")
            log.exception("Index Map failed")

    from spyde.actions.lifecycle import run_on_worker
    run_on_worker(session, _work, name="ebsd-run")


# Refinement takes this lock: a second EBSD run (another scan's wizard) would
# otherwise run torch's CUDA backward from two threads at once, which is not
# something to do on Windows (CLAUDE.md, GPU Computing). It costs nothing real —
# the GPU serialises those kernels anyway.
_REFINE_LOCK = threading.Lock()


def _compute_nav_chunks(lazy, stopped, *, on_chunk=None, label="computing"):
    """Compute a nav-chunked lazy array chunk-by-chunk, in parallel.

    Chunks are independent, so they go to a thread pool and land as they
    finish — which is both the parallelism and the progressive fill. dask's
    threaded scheduler is used deliberately rather than the session's compute
    backend: the dictionary is a torch tensor resident on the LOCAL device, so
    shipping these tasks to distributed workers would mean shipping it too.

    ONLY for a graph built with ``map_blocks``, where a nav-chunk slice selects
    exactly one block. Slicing a ``map_overlap`` result this way re-derives the
    halo per slice and does not line up — compute those whole (see
    :func:`_adp_graph`, whose output is one small map either way).

    Returns the assembled array, or None if cancelled.
    """
    import itertools
    from concurrent.futures import ThreadPoolExecutor, as_completed

    nav_chunks = lazy.chunks[:2]
    spans = []
    for axis in nav_chunks:
        pos, start = [], 0
        for size in axis:
            pos.append((start, size))
            start += size
        spans.append(pos)
    blocks = list(itertools.product(*spans))
    out = np.zeros(lazy.shape, lazy.dtype)

    workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    done = 0
    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="ebsd-chunk") as pool:
        futures = {}
        for (y0, hy), (x0, wx) in blocks:
            sl = (slice(y0, y0 + hy), slice(x0, x0 + wx))
            full = sl + (slice(None),) * (lazy.ndim - 2)
            futures[pool.submit(lazy[full].compute, scheduler="threads")] = sl
        for fut in as_completed(futures):
            sl = futures[fut]
            if stopped[0]:
                for f in futures:
                    f.cancel()
                return None
            chunk = fut.result()
            out[sl] = chunk
            done += 1
            emit_status(f"EBSD: {label}… {int(100 * done / max(len(blocks), 1))}%")
            if on_chunk is not None:
                try:
                    on_chunk(chunk, sl)
                except Exception as e:
                    log.debug("EBSD chunk callback failed: %s", e)
    return None if stopped[0] else out


#: Float32 bytes of patterns in one block: the frame-memory rule's ~64 MB
#: buffer. Two blocks are ever in host memory (one indexing, one loading).
BLOCK_BYTES = 64 << 20

#: Elements of one ``(patterns, reflectors, pixels)`` refinement intermediate.
#: Autograd keeps several of them per step, so a whole block refined at once
#: would need gigabytes of device memory (4096 patterns of 60x60 against 13
#: reflectors already took 3.9 GB); refined in batches of this size it stays a
#: few hundred MB whatever the block.
_REFINE_ELEMENTS = 1 << 25

#: Refinement steps between stop checks.
_REFINE_YIELD_EVERY = 4


class _Stopped(BaseException):
    """Raised from the refinement's yield hook to abandon it mid-batch.

    A BaseException because ``refine_orientations`` swallows an ``Exception``
    from the hook (a failing UI callback must not kill a refinement); a stop is
    the one thing that has to get out."""


def _scan_source(signal):
    """The scan as something a block can be sliced from without reading the
    rest: the eager array itself (a block is a view), or the lazy dask array
    with its stored navigation chunking untouched.

    The one rechunk is along the SIGNAL axes, when a reader split a pattern
    across chunks: a block must hold whole patterns, and merging those chunks
    is the only way to get them.
    """
    data = signal.data
    if not getattr(signal, "_lazy", False):
        return np.asarray(data)
    if any(len(c) > 1 for c in data.chunks[-2:]):
        log.warning("EBSD patterns are split across chunks %s — merging the "
                    "signal axes so a block holds whole patterns",
                    tuple(data.chunks[-2:]))
        data = data.rechunk(data.chunks[:-2] + tuple(data.shape[-2:]))
    return data


def _split_sizes(size: int, most: int) -> list[int]:
    """*size* split into near-equal pieces of at most *most*."""
    pieces = max(1, -(-int(size) // max(1, int(most))))
    base, extra = divmod(int(size), pieces)
    return [base + (1 if i < extra else 0) for i in range(pieces)]


def _block_plan(nav_chunks, pattern_pixels: int,
                budget_bytes: int | None = None) -> list[tuple[slice, slice]]:
    """The navigation blocks a scan is indexed in, in order.

    Storage-aligned: a stored chunk is only ever SPLIT, never merged or
    shifted, so a block reads from exactly one stored chunk. A stored chunk
    whose patterns fit the budget is one block; a bigger one is cut into bands
    of whole stored rows (the map fills top to bottom), and a single row
    bigger than the budget into pieces of that row. An eager scan is one
    stored chunk.
    """
    budget = int(budget_bytes if budget_bytes is not None else BLOCK_BYTES)
    most = max(1, budget // max(1, int(pattern_pixels) * 4))
    row_chunks, col_chunks = (tuple(int(c) for c in axis) for axis in nav_chunks)
    blocks = []
    y0 = 0
    for height in row_chunks:
        x0 = 0
        for width in col_chunks:
            if width <= most:
                rows, cols = _split_sizes(height, most // width), [width]
            else:
                rows, cols = [1] * height, _split_sizes(width, most)
            y = y0
            for h in rows:
                x = x0
                for w in cols:
                    blocks.append((slice(y, y + h), slice(x, x + w)))
                    x += w
                y += h
            x0 += width
        y0 += height
    return blocks


def _read_block(source, nav_slice) -> np.ndarray:
    """One block's patterns as float32 — the one host copy a block makes.

    The synchronous scheduler on purpose: a block is (part of) one stored
    chunk, so there is nothing for a thread pool to run in parallel, and this
    already runs on the loader thread."""
    block = source[nav_slice]
    if hasattr(block, "compute"):
        block = block.compute(scheduler="sync")
    return np.asarray(block, np.float32)


class _AdpStitcher:
    """The average-dot-product map, assembled block by block.

    The ADP compares each position with its four neighbours, so it is the one
    quantity a block cannot finish alone. It is a sum over neighbour PAIRS, so
    the pairs inside a block are computed with the block, and the pairs that
    straddle two blocks from the edge patterns each block leaves behind: no
    second pass over the scan, and no halo read across a stored chunk
    boundary. An edge is dropped once every neighbour of its block has used it,
    so what is held is about one band of edge rows.

    Same normalisation and the same arithmetic as
    ``de_ebsd.pipeline.ebsd.preprocess.average_dot_product_map``.
    """

    def __init__(self, nav_shape, blocks, device):
        ny, nx = nav_shape
        self.nav_shape = (ny, nx)
        self.blocks = list(blocks)
        self.device = device
        self.horizontal = np.full((ny, max(nx - 1, 0)), np.nan, np.float32)
        self.vertical = np.full((max(ny - 1, 0), nx), np.nan, np.float32)
        self.edges: dict[int, dict] = {}
        self.done: set[int] = set()
        # Blocks sharing an edge, looked up by the coordinate the edge sits on
        # so a scan of many small stored chunks is not a pairwise sweep.
        by_x, by_y = {}, {}
        for i, (ys, xs) in enumerate(self.blocks):
            by_x.setdefault(xs.start, []).append(i)
            by_y.setdefault(ys.start, []).append(i)
        self.neighbours = {i: [] for i in range(len(self.blocks))}
        for i, (ys, xs) in enumerate(self.blocks):
            for j in by_x.get(xs.stop, ()):            # to the right
                other = self.blocks[j][0]
                if ys.start < other.stop and other.start < ys.stop:
                    self.neighbours[i].append(j)
                    self.neighbours[j].append(i)
            for j in by_y.get(ys.stop, ()):            # below
                other = self.blocks[j][1]
                if xs.start < other.stop and other.start < xs.stop:
                    self.neighbours[i].append(j)
                    self.neighbours[j].append(i)

    def add(self, index: int, corrected: np.ndarray) -> None:
        """Fold in one block's background-corrected patterns."""
        import torch
        from de_ebsd.pipeline.ebsd._device import resolve_dtype
        from spyde.device_lock import accelerator_lock

        ys, xs = self.blocks[index]
        by, bx = corrected.shape[:2]
        tdtype = getattr(torch, resolve_dtype(self.device, "float32"))
        with accelerator_lock(self.device):
            t = torch.as_tensor(corrected.reshape(by, bx, -1), dtype=tdtype,
                                device=self.device)
            t = t - t.mean(-1, keepdim=True)
            t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            if bx > 1:
                self.horizontal[ys, xs.start:xs.stop - 1] = \
                    (t[:, :-1] * t[:, 1:]).sum(-1).cpu().numpy()
            if by > 1:
                self.vertical[ys.start:ys.stop - 1, xs] = \
                    (t[:-1] * t[1:]).sum(-1).cpu().numpy()
            self.edges[index] = {
                "top": t[0].cpu().numpy(), "bottom": t[-1].cpu().numpy(),
                "left": t[:, 0].cpu().numpy(), "right": t[:, -1].cpu().numpy(),
            }
        self.done.add(index)
        for other in self.neighbours[index]:
            if other in self.done:
                self._pair(index, other)
        for block in [index] + self.neighbours[index]:
            if block in self.edges and all(n in self.done
                                           for n in self.neighbours[block]):
                del self.edges[block]

    def _pair(self, a: int, b: int) -> None:
        """The dot products across the boundary between two finished blocks."""
        (ya, xa), (yb, xb) = self.blocks[a], self.blocks[b]
        if xb.start == xa.stop or xa.start == xb.stop:          # side by side
            if xa.start == xb.stop:
                a, b, (ya, xa), (yb, xb) = b, a, (yb, xb), (ya, xa)
            y0, y1 = max(ya.start, yb.start), min(ya.stop, yb.stop)
            right = self.edges[a]["right"][y0 - ya.start:y1 - ya.start]
            left = self.edges[b]["left"][y0 - yb.start:y1 - yb.start]
            self.horizontal[y0:y1, xa.stop - 1] = (right * left).sum(-1)
        else:                                                    # one above
            if ya.start == yb.stop:
                a, b, (ya, xa), (yb, xb) = b, a, (yb, xb), (ya, xa)
            x0, x1 = max(xa.start, xb.start), min(xa.stop, xb.stop)
            bottom = self.edges[a]["bottom"][x0 - xa.start:x1 - xa.start]
            top = self.edges[b]["top"][x0 - xb.start:x1 - xb.start]
            self.vertical[ya.stop - 1, x0:x1] = (bottom * top).sum(-1)

    def result(self) -> np.ndarray | None:
        """The map, once every block is in; None before."""
        if len(self.done) < len(self.blocks):
            return None
        ny, nx = self.nav_shape
        total = np.zeros((ny, nx), np.float32)
        count = np.zeros((ny, nx), np.float32)
        total[:, 1:] += self.horizontal
        total[:, :-1] += self.horizontal
        total[1:, :] += self.vertical
        total[:-1, :] += self.vertical
        count[:, 1:] += 1.0
        count[:, :-1] += 1.0
        count[1:, :] += 1.0
        count[:-1, :] += 1.0
        return total / np.maximum(count, 1.0)


class _IndexFill:
    """What a run has produced so far: every position's orientation, score and
    dictionary matches, which positions are done, and the ADP map."""

    def __init__(self, nav_shape, keep):
        ny, nx = nav_shape
        self.euler = np.zeros((ny, nx, 3), np.float64)
        self.score = np.zeros((ny, nx), np.float32)
        self.indices = np.zeros((ny, nx, keep), np.int64)
        self.done = np.zeros((ny, nx), bool)
        self.adp = None

    @property
    def complete(self) -> bool:
        return bool(self.done.all())


def _refine_batch(wiz) -> int:
    """Patterns per refinement batch, from the device-memory budget."""
    pixels = int(np.prod(wiz.detector))
    bands = max(1, len(getattr(wiz.reflectors, "normals", ())))
    return max(1, _REFINE_ELEMENTS // (pixels * bands))


def _index_blocks(source, blocks, wiz, *, keep, refine, steps, stopped,
                  on_block=None, on_progress=None) -> _IndexFill:
    """Index (and optionally refine) the scan block by block.

    A loader thread reads the next block while this thread corrects, indexes
    and refines the current one on the device, so at most two blocks are in
    host memory and the read hides behind the GPU. Each block goes to
    *on_block* ``(nav_slice, euler)`` as soon as it is indexed and again after
    every refinement batch, so the map fills in at matmul speed and then
    sharpens; the position count goes to *on_progress* ``(done, total)``.

    The stop flag is polled between blocks, between the indexer's tiles and
    every few refinement steps. A stop keeps every finished block; the one in
    hand is dropped, so nothing half-refined is reported as done.
    """
    from concurrent.futures import ThreadPoolExecutor
    from de_ebsd.pipeline.ebsd.indexing import dictionary_index

    ny = max(b[0].stop for b in blocks)
    nx = max(b[1].stop for b in blocks)
    fill = _IndexFill((ny, nx), keep)
    device = getattr(wiz.indexer, "device", None)
    if device is None:
        from de_ebsd.pipeline.ebsd._device import default_device
        device = default_device()
    adp = _AdpStitcher((ny, nx), blocks, device)
    total, finished = ny * nx, 0

    simulator, batch = None, 0
    if refine:
        from de_ebsd.pipeline.ebsd.refine import BandSimulator
        # Built once for the run, not per block: it uploads the detector
        # directions and the reflectors to the device.
        simulator = BandSimulator(wiz.detector, wiz.pc, reflectors=wiz.reflectors,
                                  background_sigma=wiz.sim_sigma, device=device,
                                  **wiz.geometry)
        batch = _refine_batch(wiz)

    def _check_stop():
        if stopped[0]:
            raise _Stopped()

    def _report(nav_slice, euler):
        if on_block is not None:
            try:
                on_block(nav_slice, euler)
            except Exception as e:
                log.debug("EBSD block callback failed: %s", e)

    loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ebsd-read")
    try:
        pending = loader.submit(_read_block, source, blocks[0]) if blocks else None
        for index, nav_slice in enumerate(blocks):
            if stopped[0]:
                break
            raw = pending.result()
            # The ring: the next block loads while this one is on the device.
            pending = (loader.submit(_read_block, source, blocks[index + 1])
                       if index + 1 < len(blocks) else None)
            by, bx = raw.shape[:2]

            corrected = wiz.correct(raw)
            del raw
            found = dictionary_index(corrected, wiz.indexer, keep=keep,
                                     stopped_flag=stopped)
            if found is None:
                break
            euler = np.asarray(wiz.euler)[found.best].reshape(by, bx, 3)
            score = found.best_score.reshape(by, bx)

            if refine:
                _report(nav_slice, euler)        # the indexed answer, at once
                flat = corrected.reshape(by * bx, *corrected.shape[2:])
                start = euler.reshape(-1, 3)
                refined_euler = start.copy()      # indexed until refined
                refined_score = np.empty(by * bx, np.float32)
                try:
                    from de_ebsd.pipeline.ebsd.refine import refine_orientations
                    for lo in range(0, by * bx, batch):
                        _check_stop()
                        hi = min(by * bx, lo + batch)
                        with _REFINE_LOCK:
                            refined = refine_orientations(
                                flat[lo:hi], start[lo:hi], simulator=simulator,
                                device=device, steps=steps,
                                on_yield=_check_stop,
                                yield_every=_REFINE_YIELD_EVERY)
                        refined_euler[lo:hi] = refined.euler
                        refined_score[lo:hi] = refined.score
                        # The block sharpens batch by batch on the map.
                        _report(nav_slice, refined_euler.reshape(by, bx, 3))
                        if on_progress is not None:
                            on_progress(finished + hi, total)
                except _Stopped:
                    break
                euler = refined_euler.reshape(by, bx, 3)
                score = refined_score.reshape(by, bx)

            if adp is not None:
                try:
                    adp.add(index, corrected)
                except Exception as e:
                    # A quality map, not the result: the run goes on without it.
                    log.debug("EBSD ADP map failed: %s", e)
                    adp = None
            del corrected
            fill.euler[nav_slice] = euler
            fill.score[nav_slice] = score
            fill.indices[nav_slice] = found.indices.reshape(by, bx, -1)
            fill.done[nav_slice] = True
            finished += by * bx
            if not refine:                       # refined: already shown
                _report(nav_slice, euler)
            if on_progress is not None:
                on_progress(finished, total)
    finally:
        # Never waits on a read that nobody will use: a stop leaves at most the
        # one prefetched block, which is dropped.
        loader.shutdown(wait=False, cancel_futures=True)

    fill.adp = adp.result() if adp is not None else None
    return fill


def _run_indexing(session, tree, wiz, *, keep, refine, steps):
    """Whole-field index (+ optional refine) → the IPF window. Synchronous;
    call from a worker."""
    from de_ebsd.pipeline.ebsd.crystal_map import orientation_similarity_map

    root = tree.root
    ny, nx = _nav_shape(root)
    source = _scan_source(root)
    # A lazy scan's stored chunking; an eager one is a single stored chunk.
    nav_chunks = (((ny,), (nx,)) if isinstance(source, np.ndarray)
                  else source.chunks[:2])
    blocks = _block_plan(nav_chunks, int(np.prod(_detector_shape(root))))

    ipf_tree = _open_ipf_window(session, root, ny, nx)
    # Closing EITHER the source or the result window stops the run — an index
    # of a large scan is long enough that "close it and it keeps going" reads
    # as a hang.
    stopped = [False]
    trees = {id(tree): tree, id(ipf_tree): ipf_tree}
    for t in trees.values():
        if t is not None and hasattr(t, "register_cancel"):
            t.register_cancel(flag=stopped)

    label = "EBSD: refining" if refine else "EBSD: indexing"

    def _progress(done, total):
        emit_progress(int(done), int(total), "EBSD indexing")
        emit_status(f"{label}… {int(100 * done / max(total, 1))}%")

    try:
        painter = _ProgressivePainter(session, ipf_tree, wiz, (ny, nx), wiz.euler)
        fill = _index_blocks(source, blocks, wiz, keep=keep, refine=refine,
                             steps=steps, stopped=stopped,
                             on_block=lambda sl, eul: painter.paint(eul, sl),
                             on_progress=_progress)
    finally:
        for t in trees.values():
            if t is not None and hasattr(t, "unregister_cancel"):
                t.unregister_cancel(flag=stopped)
        # Every exit of the fill — including a cancel or a failure — releases
        # the window; the finalize below adds its quality views as nodes,
        # which a locked tree would refuse.
        from spyde.actions.lifecycle import unlock_tree
        unlock_tree(ipf_tree)

    if not fill.complete:
        _keep_partial(session, ipf_tree, wiz, root, fill)
        return None

    om = _orientation_map(fill.euler, fill.score, wiz, root)
    # A neighbour comparison over the FULL map, so it runs once at the end —
    # on the accumulated indices, which are small.
    indices = fill.indices.reshape(ny * nx, -1)
    osm = orientation_similarity_map(indices, (ny, nx)) if keep > 1 else None
    tree.orientation_map = om

    _finalize_ipf_window(session, ipf_tree, om, score=fill.score, osm=osm,
                         adp=fill.adp)
    emit_status(f"EBSD orientation map complete (mean NCC "
                f"{float(np.nanmean(fill.score)):.3f})")
    return om


def _keep_partial(session, ipf_tree, wiz, root, fill) -> None:
    """A stopped run keeps what it finished, in the result window if that is
    still open: the IPF map of the finished positions (the rest grey, the
    colour of "nothing matched"), its NCC view, and the partial orientation
    map on the window. It is NOT published as the scan's orientation map —
    downstream steps read that as a whole field."""
    from spyde.signals.orientation_map import UNFIT_RGB

    n_done, total = int(fill.done.sum()), int(fill.done.size)
    if getattr(ipf_tree, "_spyde_closed", False) or n_done == 0:
        emit_status("EBSD indexing stopped")
        return
    om = _orientation_map(fill.euler, np.where(fill.done, fill.score, 0.0), wiz, root)
    om.params["complete"] = False
    ipf_tree.orientation_map = om
    rgb = om.ipf_color_map(direction="z")
    rgb[~fill.done] = UNFIT_RGB
    for sp in list(getattr(ipf_tree, "signal_plots", [])):
        try:
            sp.needs_auto_level = True
            sp.set_data(rgb)
        except Exception as e:
            log.debug("painting the partial EBSD map failed: %s", e)
    _attach_quality_views(session, ipf_tree,
                          score=np.where(fill.done, fill.score, np.nan))
    emit_status(f"EBSD indexing stopped — kept {n_done:,} of {total:,} positions")


class _ProgressivePainter:
    """Paint the IPF map as each navigation chunk finishes indexing.

    Chunks land as they complete, so the map fills in and you watch the grain
    structure emerge instead of a blank window. Costs one IPF colouring per
    chunk, over that chunk's positions only.
    """

    def __init__(self, session, ipf_tree, wiz, nav_shape, dict_euler):
        from orix.plot import IPFColorKeyTSL

        self.session = session
        self.tree = ipf_tree
        self.wiz = wiz
        self.nav_shape = nav_shape
        self.dict_euler = dict_euler
        ny, nx = nav_shape
        self.rgb = np.zeros((ny, nx, 3), np.uint8)
        self.plot = next(iter(getattr(ipf_tree, "signal_plots", []) or []), None)
        # The SAME key SpyDEOrientationMap.ipf_color_map uses (the point
        # group's LAUE group). Built from anything else, the fill-in would be
        # coloured differently from the final map and the whole thing would
        # visibly change hue the moment the run finished.
        self._pg = wiz.phase.point_group
        self._key = IPFColorKeyTSL(self._pg.laue)

    def paint(self, euler, nav_slice) -> None:
        """Colour one finished navigation chunk into the map and push it."""
        if self.plot is None:
            return
        try:
            from orix.quaternion import Orientation, Rotation
            eul = np.asarray(euler, float).reshape(-1, 3)
            rot = Rotation.from_euler(eul)
            rgb = self._key.orientation2color(Orientation(rot, symmetry=self._pg))
            self.rgb[nav_slice] = np.clip(
                np.asarray(rgb) * 255.0, 0, 255).astype(np.uint8).reshape(
                    self.rgb[nav_slice].shape)
        except Exception as e:
            log.debug("progressive IPF colouring failed: %s", e)
            return
        # Painting touches a live plot, so it has to happen on the main thread.
        frame = self.rgb.copy()

        def _paint():
            try:
                self.plot.needs_auto_level = True
                self.plot.set_data(frame)
            except Exception as e:
                log.debug("progressive IPF paint failed: %s", e)

        dispatch = getattr(self.session, "_dispatch_to_main", None)
        if dispatch is not None:
            dispatch(_paint)
        else:
            _paint()


def _orientation_map(euler, score, wiz, src):
    """Pack the indexed field into the SAME result object 4D-STEM orientation
    mapping produces, so every existing IPF view works on it unchanged."""
    from orix.quaternion import Rotation
    from spyde.signals.orientation_map import SpyDEOrientationMap, phase_to_dict

    ny, nx = euler.shape[:2]
    quats = np.asarray(Rotation.from_euler(euler.reshape(-1, 3)).data,
                       np.float32).reshape(ny, nx, 1, 4)
    corr = np.asarray(score, np.float32).reshape(ny, nx, 1)
    return SpyDEOrientationMap(
        quats=quats,
        corr=corr,
        phase_idx=np.zeros((ny, nx, 1), np.int16),
        mirror=np.ones((ny, nx, 1), np.int8),
        phases=[phase_to_dict(wiz.phase)],
        nav_axes=list(src.axes_manager.navigation_axes),
        params={"action": "EBSD Indexing", "pc": list(wiz.pc),
                "detector": list(wiz.detector),
                **{key: float(value) for key, value in wiz.geometry.items()},
                "voltage_kv": wiz.voltage,
                "n_dictionary": int(len(wiz.euler)),
                "background": wiz.background},
    )


def _open_ipf_window(session, src, ny, nx):
    """Open the IPF-Z window blank up front so the map has somewhere to fill."""
    from spyde.actions.commit import open_result_tree
    base = src.metadata.get_item("General.title", "Signal")
    return open_result_tree(
        session, title=f"{base} — Orientation (IPF-Z)",
        data=np.zeros((ny, nx), dtype=np.float32),
        provenance={"action": "EBSD Indexing", "source_title": base},
        filling="EBSD Indexing",
    )


def _finalize_ipf_window(session, tree, om, *, score=None, osm=None,
                         adp=None) -> None:
    """Paint the final IPF-Z map and attach the shared orientation views."""
    tree.orientation_map = om
    ipf = om.ipf_color_map(direction="z")            # (ny, nx, 3) uint8
    for sp in list(getattr(tree, "signal_plots", [])):
        try:
            sp.needs_auto_level = True
            sp.set_data(ipf)
        except Exception as e:
            log.debug("painting the EBSD IPF map failed: %s", e)
    try:
        from spyde.actions.ipf_view import attach_ipf_3d, attach_ipf_point_selector
        attach_ipf_3d(tree, om, direction="z", session=session)
        attach_ipf_point_selector(tree, om, "z")
    except Exception as e:
        log.debug("attaching the 3-D IPF explorer failed: %s", e)
    _attach_quality_views(session, tree, score=score, osm=osm, adp=adp)


def _attach_quality_views(session, tree, *, score=None, osm=None,
                          adp=None) -> None:
    """Add the quality maps as chip-selectable views on the IPF window.

    An IPF map alone cannot tell you where it is WRONG — every position gets a
    colour whether or not the match meant anything. The NCC map shows how well
    each pattern matched something; the orientation-similarity map is the one
    that exposes confidently-wrong indexing (a position that scored well but
    disagrees with its whole neighbourhood); the ADP map shows where the
    patterns were worth indexing at all.

    Same shape as ``commit.commit_result_tree``'s views, but that door needs
    the data up front and this window was opened blank to fill progressively —
    so the views are added here, once the run is done.
    """
    import hyperspy.api as hs
    from spyde.actions.views import emit_view_figure, register_views

    views = [(lbl, np.nan_to_num(np.asarray(m, np.float32)))
             for lbl, m in (("NCC", score), ("Similarity", osm), ("ADP", adp))
             if m is not None]
    if not views:
        return
    title = tree.root.metadata.get_item("General.title", "Orientation")
    for lbl, m in views:
        try:
            child = hs.signals.Signal2D(m.copy())
            child.metadata.General.title = f"{title} {lbl}"
            tree.add_node(tree.root, child, lbl)
            tree.update_plot_states(child)
        except Exception as e:
            log.debug("adding EBSD %r view node failed: %s", lbl, e)
    try:
        session._reemit_signal_tree(tree)
    except Exception as e:
        log.debug("re-emitting the EBSD result tree failed: %s", e)

    sp = next(iter(getattr(tree, "signal_plots", []) or []), None)
    wid = getattr(sp, "window_id", None) if sp is not None else None
    if wid is None:
        return
    try:
        sp.set_view_tag("IPF-Z", "2d")
    except Exception as e:
        log.debug("tagging the EBSD IPF view failed: %s", e)
    # append: attach_ipf_3d already registered the IPF-X/Y/Z projection chips
    # on this window — a plain register_views would wipe them.
    register_views(wid, views, append=True)
    for lbl, m in views:
        emit_view_figure(wid, m, lbl, kind="2d")
