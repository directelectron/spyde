"""
vector_orientation_om.py — Electron-native Vector Orientation Mapping.

REUSES the staged Orientation-Mapping wizard pattern (see ``orientation_action``):
a phase → library → whole-field fit flow driven by the sparse diffraction
vectors on a tree rather than the dense template match. Both the crosshair
preview and the map come from the vendored quantem correlation matcher
(`vector_orientation_quantem`), so Compute Maps produces the map of the fit the
preview was showing. Produces an orientation IPF-Z map plus εxx / εyy / εxy
strain maps.

Staged handlers (mirroring `om_generate_library` / `om_run`):
  vom_generate_library — load the phases, build one correlation plan each,
                         turn on the crosshair preview, cache on the tree.
  vom_run              — fit every position → IPF-Z + 3 strain map windows.

No Qt: this is the Electron-native staged action; it is import-safe in the
backend. The old pyqtgraph caret (vector_orientation_action.py) was removed in
the Qt-removal cleanup.
"""
from __future__ import annotations

import logging

import numpy as np

from de_shell.ipc import emit, emit_status
from spyde.backend.error_details import emit_error, error_details
from spyde.actions.context import src_plot_tree as _src_plot_tree
from spyde.actions._common import reciprocal_radius as _reciprocal_radius

log = logging.getLogger(__name__)

DEFAULTS = dict(
    accelerating_voltage=200.0,
    resolution=1.0,
    in_plane_resolution=5.0,
    minimum_intensity=1e-4,
    smooth=False,
    solve_distortion=True,
    rescue_passes=3,
    smooth_orientations=False,
    grain_threshold_deg=5.0,
)

from de_shell.actions.wizard import WizardController


class VomWizard(WizardController):
    """Owns the Vector-Orientation wizard state: the phases, the matcher whose
    plans they were built into, the live preview and heat map on the source DP,
    and the Refine-tab settings.

    Several phases may be loaded at once. The fit picks the best-matching
    template per pattern and every template already knows which phase it came
    from, so a two-phase library answers "which crystal structure is this, in
    what orientation, under what strain" in ONE pass — which is the question a
    precipitate in a matrix actually poses."""

    key = "vom"

    # Declared parameter schema (single source of truth for every host — the
    # Electron VectorOrientationWizard.tsx caret mirrors these). Same dict spec
    # as toolbars.yaml.
    parameters = {
        "cif_paths": {
            "name": "Crystal phases (.cif)", "type": "file_list", "default": [],
            "extensions": [".cif"], "tab": "Library",
        },
        "accelerating_voltage": {
            "name": "Voltage (kV)", "type": "float", "default": 200.0,
            "min": 20.0, "max": 1000.0, "tab": "Library",
        },
        "resolution": {
            "name": "Angle res (°)", "type": "float", "default": 1.0,
            "min": 0.1, "max": 10.0, "step": 0.1, "tab": "Library",
        },
        # The plan's step around the beam. The in-plane angle is an FFT axis
        # of the correlation, so a finer step costs plan size and memory, not
        # a longer match; the refinement then moves off the grid either way.
        "in_plane_resolution": {
            "name": "In-plane res (°)", "type": "float", "default": 5.0,
            "min": 0.5, "max": 15.0, "step": 0.5, "tab": "Library",
        },
        "minimum_intensity": {
            "name": "Min intensity", "type": "float", "default": 1e-4,
            "min": 0.0, "max": 0.05, "step": 0.0005, "tab": "Library",
        },
        # Refine tunes the MATCHER, so it carries the matcher's own two
        # arguments and nothing else. The strain cap, no-match tolerance,
        # intensity gamma and high-k lever arm that used to live here are
        # parameters of the pose fit; the correlation matcher has no such
        # thing, and leaving them would have been four dials wired to nothing.
        # Sent in Å⁻¹ and read in Å⁻¹ — the old sliders declared fractions here
        # and dispatched percentages, so any host but this one sent the wrong
        # number.
        "pair_distance": {
            "name": "Pair distance (Å⁻¹)", "type": "float", "default": 0.05,
            "min": 0.01, "max": 0.15, "step": 0.005, "tab": "Refine",
        },
        "sigma_excitation": {
            "name": "Excitation σ (Å⁻¹)", "type": "float", "default": 0.04,
            "min": 0.01, "max": 0.12, "step": 0.005, "tab": "Refine",
        },
        # No strain cap: the matcher solves the deformation in closed form from
        # the paired peaks and has nothing to bound. It was the pose fit's, and
        # Run no longer uses the pose fit.
        "smooth": {
            "name": "Smooth strain (TV)", "type": "bool", "default": False,
            "tab": "Run",
        },
        # On by default: projector lenses leave a pattern a few percent
        # elliptical and off-scale as a matter of course, and it costs the
        # fit more than the strain map — rows of reflections slide off their
        # templates. Solved from every phase together, so it assumes the
        # scan's average lattice is the CIF's; a scan that is really strained
        # throughout turns it off.
        "solve_distortion": {
            "name": "Solve elliptical distortion", "type": "bool", "default": True,
            "tab": "Run",
        },
        # How many times the neighbour rescue runs over the field: a position
        # whose orientation disagrees with all its neighbours is re-fitted
        # from theirs, and a mis-indexed patch two positions wide needs two
        # passes. Each pass stops early when it changes nothing.
        "rescue_passes": {
            "name": "Rescue passes", "type": "int", "default": 3,
            "min": 1, "max": 10, "tab": "Run",
        },
        # The within-grain mean (orientation_smooth): tilt noise inside a
        # grain averages out, a boundary stays where it was. Off by default,
        # like the strain smoothing — the raw field is what was measured.
        "smooth_orientations": {
            "name": "Smooth orientations", "type": "bool", "default": False,
            "tab": "Run",
        },
        "grain_threshold_deg": {
            "name": "Grain threshold (°)", "type": "float", "default": 5.0,
            "min": 0.5, "max": 20.0, "step": 0.5, "tab": "Run",
        },
    }

    def __init__(self, session, tree, *, phases, overlay,
                 voltage, recip_r, refine_ipf=None, fitter=None):
        super().__init__(session, tree)
        self.refine_ipf = refine_ipf
        # Kept so the heat map can be rebuilt: it is the expensive part, and
        # re-opening a closed window must not mean rebuilding the library.
        self.fitter = fitter
        self.phases = list(phases)
        self.overlay = overlay
        self.voltage = voltage
        self.recip_r = recip_r
        #: The plan's in-plane step, kept so Compute Maps builds its plans
        #: the way the preview's were built.
        self.in_plane_resolution = float(DEFAULTS["in_plane_resolution"])
        # Refine's live matcher settings; None means the plan's own values.
        self.pair_distance = None
        self.sigma_excitation = None

    def ensure_refine_ipf(self, session) -> None:
        """Re-open the IPF heat map if it is not up.

        Closing that window with ✕ tears down its overlay, which is right —
        nothing should keep correlating for a window nobody is looking at. But
        it used to retire the heat map for good, with only a library rebuild to
        get it back. Re-selecting the action brings it back instead, which is
        what a toggle is supposed to mean.
        """
        if self.fitter is None or self._closed:
            return
        if self.refine_ipf is not None and not getattr(
                self.refine_ipf, "_closed", False):
            return
        vectors = getattr(self.tree, "diffraction_vectors", None)
        if vectors is None:
            return
        from spyde.actions.vector_refine_ipf import open_refine_ipf
        self.refine_ipf = open_refine_ipf(
            session, self.tree.root, self.fitter, self.phases, vectors,
            self.tree, fit_overlay=self.overlay)

    def remove(self) -> None:
        if self._closed:
            return
        self._closed = True
        from spyde.actions.vector_overlay import remove_overlay_node
        remove_overlay_node(self.tree, self.overlay)
        self.overlay = None
        # Everything this wizard put on the tree comes off with it, the heat
        # map's own overlay included — leaving it behind would keep correlating
        # against a library that no longer exists.
        # The IPF window outlives the wizard (a regenerated library gets it
        # back); only the heat map that was drawing into it goes.
        from spyde.actions.ipf_panel import panel_for
        panel = panel_for(self.tree, "vom")
        if panel is not None and panel.controller is self.refine_ipf:
            panel.controller = None
        if self.refine_ipf is not None:
            try:
                self.refine_ipf.remove()
            except Exception as e:
                log.debug("removing the vector refine IPF failed: %s", e)
            self.refine_ipf = None
        if getattr(self.tree, "_vom_wizard", None) is self:
            self.tree._vom_wizard = None


def vector_orientation_mapping(ctx, action_name: str = "Vector Orientation Mapping", **kwargs):
    """Parent toolbar action — a no-op; the Electron toolbar opens the staged
    Vector Orientation wizard (which drives the ``vom_*`` handlers) instead."""
    return None


def vom_generate_library(session, plot, payload) -> None:
    """'Generate Library': load the phases and build one correlation plan each,
    then turn on the crosshair preview and the IPF heat map. Cached on the
    source tree as ``_vom_wizard``; emits ``vom_library_ready``."""
    src, tree = _src_plot_tree(session, plot)
    if src is None or tree is None:
        emit_error("Vector Orientation: no active dataset")
        return
    if getattr(tree, "diffraction_vectors", None) is None:
        # Find Vectors may still be attaching (its batch finalizes on a worker
        # thread) — wait it out and re-dispatch instead of erroring in the gap.
        from spyde.actions.lifecycle import wait_for_vectors
        if wait_for_vectors(session, plot,
                            lambda: vom_generate_library(session, plot, payload),
                            what="Vector Orientation", strict=True):
            return
        emit_error("Vector Orientation: run Find Diffraction Vectors first")
        return
    # One .cif (`cif_path`) or several (`cif_paths`) for a multi-phase fit,
    # the same shape the dense `om_generate_library` accepts.
    cif_paths = [p for p in (payload.get("cif_paths") or []) if p]
    if not cif_paths and payload.get("cif_path"):
        cif_paths = [payload["cif_path"]]
    if not cif_paths:
        emit_error("Vector Orientation: choose a .cif crystal first")
        return
    voltage = float(payload.get("accelerating_voltage", DEFAULTS["accelerating_voltage"]))
    resolution = float(payload.get("resolution", DEFAULTS["resolution"]))
    in_plane = float(payload.get("in_plane_resolution", DEFAULTS["in_plane_resolution"]))
    min_int = float(payload.get("minimum_intensity", DEFAULTS["minimum_intensity"]))
    emit_status("Vector Orientation: generating template library…")
    # Warm the CUDA autograd engine on this (dispatch) thread so the batched GPU
    # field fit below — run on the worker thread — is safe (no-op on MPS/CPU).
    try:
        from spyde.torch_device import warmup_autograd
        warmup_autograd()
    except Exception as e:
        log.debug("CUDA autograd warmup failed: %s", e)

    def _work():
        try:
            from spyde.crystal_phase import phase_from_cif
            root = tree.root
            vecs = tree.diffraction_vectors
            phases = [phase_from_cif(p) for p in cif_paths]
            names = [str(p.name) for p in phases]
            # No diffsims library: the matcher samples zone axes from the
            # crystal itself and leaves the in-plane angle to an FFT, so a
            # library of per-orientation template spots is not something it
            # reads. Building one anyway cost about 17 s of every Generate.
            from spyde.reciprocal_units import vector_unit_factor
            factor = vector_unit_factor(vecs, root)
            recip_r = vector_reach(vecs, factor, _reciprocal_radius(root))

            # Activate the LIVE refine overlay: the fitted template (green) over
            # the measured vectors (red) under the crosshair (Qt parity). The
            # overlay's on_fit callback streams the strain/residual readout to
            # the wizard's Refine tab as the crosshair (or a slider) moves.
            # A regenerated library replaces the previous wizard wholesale.
            old = getattr(tree, "_vom_wizard", None)
            if old is not None and hasattr(old, "remove"):
                try:
                    old.remove()
                except Exception as e:
                    log.debug("removing prior VOM wizard failed: %s", e)
            wid = getattr(src, "window_id", None)
            # The IPF window shows the phases' triangles filling in while the
            # plans build — see ipf_panel.
            from spyde.actions.ipf_panel import ensure_panel
            panel = ensure_panel(session, tree, "vom", root)
            panel.controller = None
            panel.set_phases(phases)
            panel.show()
            panel.start_filling()
            # A plan that fails to build fails Generate: the preview, the heat
            # map and Run all need it, and a "ready" library without one reads
            # as 0 orientations with nothing to say why.
            try:
                # The live preview is the quantem correlation matcher: it
                # returns a continuous orientation rather than the nearest
                # library node, and carries a correlation and a reliability
                # that the pose fit has no equivalent of.
                from spyde.actions.vector_orientation_quantem import (
                    PeaksAdapter, SinglePatternFitter, phase_to_crystal,
                )
                from spyde.actions.vector_overlay import (
                    attach_quantem_orientation_overlay,
                )
                fitter = SinglePatternFitter(
                    [phase_to_crystal(p) for p in phases],
                    PeaksAdapter(vecs, inverse_angstrom_factor=factor),
                    energy_ev=float(voltage) * 1e3, k_max=float(recip_r),
                    inverse_angstrom_factor=factor,
                    angle_step_zone_axis_deg=float(resolution),
                    angle_step_in_plane_deg=float(in_plane))
                # The dataset's stored correction, which the peak finder
                # did not apply, so the preview fits what Run will.
                fitter.correction = stored_correction(vecs, tree)
                overlay = attach_quantem_orientation_overlay(
                    vecs, fitter, tree,
                    on_fit=lambda fit: _emit_vom_fit(wid, fit, names))
            finally:
                panel.stop_filling()
            n_orientations = sum(int(m.zone_axes.shape[0]) for m in fitter._maps)
            from spyde.crystal_phase import symmetry_notes
            note = "; ".join(n for n in (
                symmetry_notes(phases),
                _coarsened_step_note(fitter, phases, float(resolution))) if n) or None

            # The correlation surface the matcher picks its answer off, one
            # triangle per phase. A single best number cannot say whether the
            # position was confident, ambiguous between variants, or the wrong
            # phase entirely; this can, and it costs one correlation per move.
            from spyde.actions.vector_refine_ipf import open_refine_ipf
            refine_ipf = open_refine_ipf(session, root, fitter, phases,
                                         vecs, tree, fit_overlay=overlay)

            wiz = VomWizard(
                session, tree, phases=phases, overlay=overlay,
                voltage=voltage, recip_r=recip_r,
                refine_ipf=refine_ipf, fitter=fitter,
            )
            wiz.in_plane_resolution = float(in_plane)
            wiz.resolution = float(resolution)
            tree._vom_wizard = wiz
            phase_names = ", ".join(str(p.name) for p in phases)
            # Generate builds the library and turns on the live preview, and
            # stops there. Fitting the whole field here as well cost a scan's
            # compute before the user had chosen anything, put a result window
            # on screen that only Run is supposed to produce, and needed three
            # tree attributes and a cache signature to decide whether Run could
            # reuse it — a signature that never matched, so Run refit the same
            # field and opened a second IPF window beside the first. The map is
            # Run's job; the crosshair preview is what refining looks at.
            emit_status(f"Vector Orientation: ready ({n_orientations} "
                        f"orientations, {phase_names}) — move the crosshair "
                        f"to refine, or Compute Maps"
                        + (f". {note}" if note else ""))
            emit({"type": "vom_library_ready",
                  "window_id": getattr(src, "window_id", None),
                  "ok": True, "n_templates": n_orientations,
                  "phases": [str(p.name) for p in phases], "note": note})
        except Exception as e:
            emit_error(f"Generate Library failed: {e}")
            log.exception("Generate Library failed")
            emit({"type": "vom_library_ready", "window_id": getattr(src, "window_id", None),
                  "ok": False, "error": str(e),
                  "details": error_details(e)})

    from spyde.actions.lifecycle import run_on_worker
    run_on_worker(session, _work, name="vom-generate-library")


def vector_reach(vectors, inverse_angstrom_factor: float, fallback: float) -> float:
    """The largest |g|, in Å⁻¹, a found vector can have: the farthest corner
    of the vectors' own pattern axes from the zero beam.

    The library has to reach it. Sized to the pattern's smallest half-width
    instead, as a template library for a whole pattern is, it left every
    vector in the corners with no reflection to pair with: on a layered Cu-Nb
    scan a fifth of the unmatched spots, and a coarser orientation map for it
    (median neighbour misorientation 5.1° against 3.7° reaching the corner).
    *fallback* (Å⁻¹) is used when the vectors carry no axes of their own.
    """
    axes = list(getattr(vectors, "sig_axes", None) or [])[:2]
    if len(axes) < 2:
        return float(fallback)
    try:
        ends = [(float(axis.offset), float(axis.offset) + (int(axis.size) - 1) * float(axis.scale))
                for axis in axes]
    except (TypeError, ValueError, AttributeError):
        return float(fallback)
    corner = max(np.hypot(x, y) for x in ends[0] for y in ends[1])
    reach = float(corner) * float(inverse_angstrom_factor)
    return reach if np.isfinite(reach) and reach > 0 else float(fallback)


def _coarsened_step_note(fitter, phases, requested_step: float) -> str | None:
    """What to tell the user when a phase's plan was built coarser than the
    requested zone-axis step because the finer one would not fit in memory."""
    raised = [f"{phase.name} at {orientation_map.zone_step_deg:g}°"
              for phase, orientation_map in zip(phases, fitter._maps)
              if orientation_map.zone_step_deg > requested_step]
    if not raised:
        return None
    return (f"A {requested_step:g}° zone-axis step does not fit in memory, so "
            f"the library was built with {', '.join(raised)}")


def _ipf_title(src, title: str) -> str:
    base = src.metadata.get_item("General.title", "Signal")
    return f"{base} — {title}"


def _open_ipf_window(session, src, nav_shape, title="Orientation (IPF-Z)"):
    """Open the IPF-Z window before the fit, every position in the unfit
    grey, so the map has somewhere to fill in. :func:`_build_ipf_heatmap`
    finishes it once the result exists.

    The window is LOCKED while it fills; the caller releases it with
    ``lifecycle.unlock_tree`` on every exit of the fit."""
    from spyde.actions.commit import commit_result_tree
    ny, nx = nav_shape
    blank = np.empty((ny, nx, 3), np.uint8)
    blank[...] = _UNFIT_COLOR
    return commit_result_tree(
        session, title=_ipf_title(src, title), primary=blank,
        provenance={"action": "Vector Orientation Mapping",
                    "source_title": src.metadata.get_item(
                        "General.title", "Signal")},
        source_signal=src,
        filling="Vector Orientation Mapping",
    )


class _BandPainter:
    """Paints each matched band of rows into the early IPF window.

    Holds the whole map, grey where nothing has landed, and repaints it as
    each band arrives; the paint is marshalled onto the main loop because the
    bands come off the fit's worker thread.
    """

    def __init__(self, session, tree, nav_shape, phases):
        self.session = session
        self.tree = tree
        self.phases = list(phases)
        ny, nx = nav_shape
        self.rgb = np.empty((ny, nx, 3), np.uint8)
        self.rgb[...] = _UNFIT_COLOR

    def on_band(self, row_start, row_stop, quats, phase_index) -> None:
        from spyde.signals.orientation_map import ipf_rgb
        band = np.empty((row_stop - row_start,) + self.rgb.shape[1:], np.uint8)
        band[...] = _UNFIT_COLOR
        for index, phase in enumerate(self.phases):
            mask = phase_index == index
            if mask.any():
                band[mask] = ipf_rgb(quats[mask], phase, "z")
        self.rgb[row_start:row_stop] = band
        snapshot = self.rgb.copy()

        def _paint():
            from spyde.actions.lifecycle import paint_signal_plots
            paint_signal_plots(self.tree, snapshot)

        dispatch = getattr(self.session, "_dispatch_to_main", None)
        if dispatch is not None:
            dispatch(_paint)
        else:
            _paint()


def _build_ipf_heatmap(session, src, result, title="Orientation (IPF-Z, live)",
                       tree=None):
    """Open just the IPF-Z map window (the live refine heatmap) + its 3-D
    explorer. The strain windows are added later by Compute Maps.

    With *tree* — the window :func:`_open_ipf_window` opened before the fit —
    that window is finished instead: the final map painted, the result
    attached, the explorers wired."""
    from spyde.actions.commit import commit_result_tree

    def _attach(tree):
        from spyde.actions.ipf_view import attach_ipf_3d, attach_ipf_point_selector
        attach_ipf_3d(tree, result, "z", session=session)
        attach_ipf_point_selector(tree, result, "z")

    if tree is not None:
        from spyde.actions.lifecycle import paint_signal_plots
        tree.vector_orientation = result
        rgb = result.ipf_color_map("z")
        paint_signal_plots(tree, rgb)
        try:
            _attach(tree)
        except Exception as e:
            log.debug("attaching the IPF explorers failed: %s", e)
        _add_phase_chips(tree, src, result, rgb)
        return tree

    base = src.metadata.get_item("General.title", "Signal")
    return commit_result_tree(
        session, title=_ipf_title(src, title),
        primary=result.ipf_color_map("z"),
        attrs={"vector_orientation": result},
        provenance={"action": "Vector Orientation Mapping",
                    "source_title": base},
        on_tree=_attach, source_signal=src,
    )


def _emit_vom_fit(window_id, fit, phase_names=()) -> None:
    """Stream the live single-pattern fit metrics to the wizard's Refine tab
    (Qt parity: εxx/εyy/εxy + residual + Friedel asymmetry + matched count)."""
    if fit is None:
        emit({"type": "vom_fit", "window_id": window_id, "ok": False})
        return
    import numpy as _np

    def _number(value):
        """JSON has no NaN; the caret reads a missing field as 'no value'."""
        value = float(value)
        return None if _np.isnan(value) else value

    # The pose fit reports strain as a 2x2 tensor, the correlation matcher as
    # [exx, eyy, exy]. Both reach this readout.
    strain = _np.asarray(fit.strain, float)
    if strain.ndim == 2:
        exx, eyy, exy = strain[0, 0], strain[1, 1], strain[0, 1]
    else:
        exx, eyy, exy = strain[0], strain[1], strain[2]

    message = {
        "type": "vom_fit", "window_id": window_id, "ok": True,
        "exx": _number(exx), "eyy": _number(eyy), "exy": _number(exy),
        "residual": _number(fit.residual),
        "matched": int(getattr(fit, "n_matched", 0) or 0),
        "matched_residual": _number(getattr(fit, "matched_residual", float("nan"))),
    }
    friedel = getattr(fit, "friedel_asym", None)
    if friedel is not None:
        message["friedel"] = _number(friedel)
    if hasattr(fit, "strong_residual"):
        message["strong_residual"] = _number(fit.strong_residual)
    index = getattr(fit, "phase_index", None)
    if index is not None and 0 <= int(index) < len(phase_names):
        message["phase"] = str(phase_names[int(index)])
    # Only the correlation matcher has these; they are the discriminability the
    # pose fit never offered.
    for name in ("correlation", "reliability"):
        if hasattr(fit, name):
            message[name] = _number(getattr(fit, name))
    emit(message)


#: What the Refine tab can change, in the units it sends them (Å⁻¹). Both are
#: arguments of the REFINEMENT stage, so a nudge re-fits the pattern under the
#: crosshair without rebuilding the correlation plan. The zone and in-plane
#: sampling steps would, so they stay on the Library tab where a rebuild is
#: expected.
REFINE_KEYS = ("pair_distance", "sigma_excitation")


def vom_refine(session, plot, payload) -> None:
    """'Refine' tab: live-update the matcher's pairing distance / excitation
    width and re-fit the pattern under the crosshair. Updates the green matched
    pattern on the overlay and streams the new readout via ``_emit_vom_fit``."""
    src, tree = _src_plot_tree(session, plot)
    wiz = getattr(tree, "_vom_wizard", None) if tree is not None else None
    if wiz is None or wiz.overlay is None:
        return
    params = {}
    for key in REFINE_KEYS:
        if payload.get(key) is not None:
            params[key] = float(payload[key])
            setattr(wiz, key, params[key])

    def _work():
        from spyde.actions.vector_overlay import set_vector_orientation_params
        try:
            set_vector_orientation_params(tree, wiz.overlay, **params)
        except Exception as e:
            import logging
            logging.getLogger(__name__).debug("vom_refine failed: %s", e)

    from spyde.actions.lifecycle import run_on_worker
    run_on_worker(session, _work, name="vom-refine")


def vom_run(session, plot, payload) -> None:
    """'Compute Maps': fit orientation + strain for every position using the
    already-built library → an IPF-Z window + εxx / εyy / εxy strain windows."""
    src, tree = _src_plot_tree(session, plot)
    wiz = getattr(tree, "_vom_wizard", None) if tree is not None else None
    if wiz is None or wiz.fitter is None:
        emit_error("Compute Maps: generate the library first")
        return
    vecs = getattr(tree, "diffraction_vectors", None)
    if vecs is None:
        from spyde.actions.lifecycle import wait_for_vectors
        if wait_for_vectors(session, plot,
                            lambda: vom_run(session, plot, payload),
                            what="Compute Maps", strict=True):
            return
        emit_error("Compute Maps: no diffraction vectors on this tree")
        return
    smooth = bool(payload.get("smooth", DEFAULTS["smooth"]))
    # Whatever Refine was last set to, so Compute Maps produces the map of the
    # fit the crosshair was showing rather than one at the defaults.
    fit_params = {}
    for key in REFINE_KEYS:
        value = payload.get(key, getattr(wiz, key, None))
        if value is not None:
            fit_params[key] = float(value)
    fit_params["rescue_passes"] = int(
        payload.get("rescue_passes", DEFAULTS["rescue_passes"]))
    fit_params["solve_distortion"] = bool(
        payload.get("solve_distortion", DEFAULTS["solve_distortion"]))
    smooth_orientations = bool(payload.get("smooth_orientations",
                                           DEFAULTS["smooth_orientations"]))
    grain_threshold = float(payload.get("grain_threshold_deg",
                                        DEFAULTS["grain_threshold_deg"]))
    emit_status("Vector Orientation: fitting the field…")

    # Initialise the CUDA autograd engine on THIS (dispatch) thread before the
    # fit runs on the worker — torch's CUDA backward segfaults the first time it
    # runs on an un-warmed thread on Windows (no-op on MPS/CPU).
    try:
        from spyde.torch_device import warmup_autograd
        warmup_autograd()
    except Exception as e:
        log.debug("CUDA autograd warmup failed: %s", e)

    # The orientation window opens NOW, blank, and fills in a band of rows at
    # a time as the match lands — the same early window every other long
    # compute here opens, instead of a status line and then everything at once.
    ipf_tree = _open_ipf_window(session, tree.root, vecs.nav_shape)
    try:
        painter = _BandPainter(session, ipf_tree, vecs.nav_shape, wiz.phases)
    except Exception:
        from spyde.actions.lifecycle import unlock_tree
        unlock_tree(ipf_tree)
        raise

    def _work():
        try:
            result = _fit_field(vecs, wiz, fit_params, tree=tree,
                                on_band=painter.on_band)
            if result is None:
                # None also means "cancelled" (tree closed mid-fit) — no toast.
                if not getattr(tree, "_spyde_closed", False):
                    emit_error("Vector Orientation: fit returned no result")
                return
            if smooth_orientations:
                from spyde.actions.orientation_smooth import smooth_orientation_field
                emit_status("Vector Orientation: smoothing orientations…")
                result = smooth_orientation_field(result, threshold_deg=grain_threshold)
            tree.vector_orientation = result
            _adopt_distortion_solve(tree, wiz, result)
            _build_result_windows(session, tree.root, result, smooth=smooth,
                                  ipf_tree=ipf_tree)
            emit_status("Vector Orientation map complete")
            _emit_distortion_prompt(tree, result, getattr(src, "window_id", None))
        except Exception as e:
            emit_error(f"Compute Maps failed: {e}")
            log.exception("Compute Maps failed")
        finally:
            # Released on every exit of the fit, a cancel or failure included.
            from spyde.actions.lifecycle import unlock_tree
            unlock_tree(ipf_tree)

    from spyde.actions.lifecycle import run_on_worker, unlock_tree
    try:
        run_on_worker(session, _work, name="vom-run")
    except Exception:
        unlock_tree(ipf_tree)    # the fit never started, so nothing will
        raise


def _adopt_distortion_solve(tree, wiz, result) -> None:
    """Hand the correction Compute Maps used — the stored one and what it
    solved on top — to the crosshair preview, so the pattern under the
    crosshair is fitted, and its template drawn, the way the map was."""
    solve = getattr(result, "distortion_solve", None)
    wiz.distortion_solve = solve
    if not hasattr(wiz.fitter, "correction"):
        return
    if solve is not None:
        wiz.fitter.correction = solve.total_correction
    if wiz.overlay is not None:
        try:
            from spyde.actions.vector_overlay import set_vector_orientation_params
            set_vector_orientation_params(tree, wiz.overlay)
        except Exception as e:
            log.debug("redrawing the preview with the solved distortion failed: %s", e)


def _vectors_source(tree):
    """The dataset the vectors on *tree* were found on — where a corrected
    calibration is read from and written to."""
    return getattr(tree, "vectors_source", None) or tree


# ── The stored calibration ─────────────────────────────────────────────────
#
# A pattern's elliptical distortion is kept where pyxem keeps it, as the
# dataset's ``General.affine_transformation`` (``signal.calibration.affine``),
# which azimuthal integration and so template orientation mapping already
# apply. pyxem's 3x3 is in (row, column) order with its off-diagonal negated,
# and maps where a reflection belongs to where it is recorded; the
# conversions below are to and from the (kx, ky) ``measured = M @ true`` the
# vector fit works in. The isotropic part of a correction is not stored there
# but in the axis scales, which is what the scale means.

AFFINE_KEY = "General.affine_transformation"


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


def stored_correction(vectors, tree) -> np.ndarray:
    """``(2, 2)`` that brings *vectors* to the dataset's current calibration.

    The peak finder does not apply the stored distortion, so its inverse is
    always owed. And the vectors keep the pixel scale they were found with
    (``found_pixel_scale``), so a scale corrected since — by Apply — is owed
    too: re-running on the same vectors starts from the corrected pattern
    rather than solving the same correction again.
    """
    if tree is None:
        return np.eye(2)
    from spyde.metadata_extract import _displayed_signal
    from spyde.reciprocal_units import inverse_angstrom_per_pixel
    signal = _displayed_signal(_vectors_source(tree))
    axes = list(signal.axes_manager.signal_axes)[:2]
    found = getattr(vectors, "found_pixel_scale", None)
    scale = np.eye(2)
    if found is not None and len(axes) == 2:
        now = [inverse_angstrom_per_pixel(axis, signal) for axis in axes]
        if all(value is not None for value in now) and all(found):
            scale = np.diag([now[0] / found[0], now[1] / found[1]])
    ellipse = distortion_from_affine(signal.metadata.get_item(AFFINE_KEY, None))
    return np.linalg.inv(ellipse) @ scale


def distortion_prompt(result) -> dict | None:
    """What the renderer's Apply/Dismiss prompt needs, or None when the
    solve found nothing to correct.

    ``scale_percent`` is how far the pattern reads over-scaled (positive:
    every vector too long); ``ellipticity_percent`` its major over minor
    axis, minus one, along ``angle_deg`` from +kx toward +ky."""
    solve = getattr(result, "distortion_solve", None)
    if solve is None or not solve.applied or not solve.passes:
        return None
    scale, ellipticity, angle = solve.parameters()
    first, last = solve.passes[0], solve.passes[-1]
    return {
        "scale_percent": 100.0 * (scale - 1.0),
        "ellipticity_percent": 100.0 * ellipticity,
        "angle_deg": angle,
        "phases": [str(m.get("name", "")) for m in (result.phases_meta or [])],
        "phases_agree": first.get("phases_agree"),
        "correlation_before": first.get("correlation_median"),
        "correlation_after": last.get("correlation_median"),
        "refits": max(0, len(solve.passes) - 1),
    }


def _emit_distortion_prompt(tree, result, window_id) -> None:
    prompt = distortion_prompt(result)
    message = {"type": "vom_distortion", "window_id": window_id,
               "found": prompt is not None}
    if prompt is not None:
        source = _vectors_source(tree)
        message["dataset"] = source.root.metadata.get_item("General.title", "dataset")
        message.update(prompt)
    emit(message)


def vom_apply_correction(session, plot, payload) -> None:
    """'Apply' on the distortion prompt: correct the dataset the vectors were
    found on — its scale in the axes, its ellipse in the calibration affine
    (see :func:`apply_distortion_to_dataset`)."""
    src, tree = _src_plot_tree(session, plot)
    result = getattr(tree, "vector_orientation", None) if tree is not None else None
    if result is None or distortion_prompt(result) is None:
        emit_error("Distortion: run Compute Maps with Solve elliptical distortion first")
        return
    source = _vectors_source(tree)
    apply_distortion_to_dataset(session, source, result.distortion_solve.distortion)
    title = source.root.metadata.get_item("General.title", "the dataset")
    emit({"type": "vom_distortion_applied",
          "window_id": getattr(src, "window_id", None), "ok": True})
    emit_status(f"Distortion correction applied to {title}.")


def apply_distortion_to_dataset(session, source_tree, distortion) -> None:
    """Correct *source_tree* for *distortion* (``measured = D @ true``, on
    top of whatever the dataset already stores).

    The isotropic part divides both axis scales alike, through the axes
    table's own edit — which keeps the origin pixel and recalibrates every
    plot of the tree. The rest, a unit-mean ellipse, is composed into the
    stored calibration affine, where azimuthal integration applies it and
    the vector fit reads it back (:func:`stored_correction`). An ellipse is
    never written into the axis scales: its axes lie at any angle.
    """
    from spyde.actions.vector_orientation_quantem import (
        ellipse_parameters,
        symmetric_part,
    )
    from spyde.metadata_extract import _displayed_signal
    distortion = symmetric_part(distortion)
    scale, _ellipticity, _angle = ellipse_parameters(distortion)
    ellipse = distortion / scale

    signal = _displayed_signal(source_tree)
    plot = next((p for p in session._plots
                 if not getattr(p, "is_navigator", False)
                 and getattr(p, "signal_tree", None) is source_tree), None)
    if plot is None:
        raise RuntimeError("the dataset has no open signal window")
    every_axis = list(signal.axes_manager._axes)
    for axis in list(signal.axes_manager.signal_axes)[:2]:
        index = next(i for i, each in enumerate(every_axis) if each is axis)
        session._set_axis(plot, {"index": index, "field": "scale",
                                 "value": float(axis.scale) / scale})

    stored = distortion_from_affine(signal.metadata.get_item(AFFINE_KEY, None))
    combined = symmetric_part(stored @ ellipse)
    combined = combined / ellipse_parameters(combined)[0]
    affine = affine_from_distortion(combined)
    # Every node of the tree, so a binned or cropped view integrates the same.
    for node in _tree_signals(source_tree):
        node.metadata.set_item(AFFINE_KEY, affine.copy())
    session._emit_metadata(source_tree)


def _tree_signals(tree) -> list:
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
        if isinstance(signal, BaseSignal) and signal is not tree.root                 and units(signal) == units(tree.root):
            signals.append(signal)
    return signals


def _fit_field(vecs, wiz, params, *, tree=None, on_band=None):
    """Whole-field fit: orientation, phase and strain, by correlation match.

    The same matcher the crosshair preview uses, run over every position — so
    what Compute Maps produces is the map of what the preview was showing,
    rather than a second method's opinion of it.

    There is deliberately no fallback to the pose fit. The two report strain in
    opposite senses (the matcher solves the deformation in reciprocal space and
    inverts it to real space, which is the one that returns an applied strain
    with the sign it was applied), so falling back would make the sign of every
    strain map depend on whether the matcher happened to succeed. A failure is
    reported instead.

    ``tree`` (when given) registers a stopped_flag, so closing the tree mid-fit
    stops the run rather than leaving a scan's compute to finish into nothing.
    ``on_band`` receives each band of rows as it is matched — see
    :func:`compute_vector_orientation_quantem`.
    """
    ny, nx = vecs.nav_shape
    total = ny * nx

    state = {"stage": "fitting", "done": 0, "total": 0}

    def _say():
        percent = (f" {int(100 * state['done'] / state['total'])}%"
                   if state["total"] else "")
        emit_status(f"Vector Orientation: {state['stage']}{percent}")

    def _progress(done, total_):
        state["done"], state["total"] = done, total_
        _say()

    def _stage(text):
        state["stage"] = text
        _say()

    stopped_flag = [False]
    if tree is not None and hasattr(tree, "register_cancel"):
        tree.register_cancel(flag=stopped_flag)
    try:
        from spyde.actions.vector_orientation_quantem import (
            compute_vector_orientation_quantem,
        )
        try:
            from spyde.torch_device import select_device, torch_available
            device = select_device() if torch_available() else None
        except Exception:
            device = None
        device_name = device.type if device is not None else "cpu"
        # The vectors' units, read off the fitter the preview was built with,
        # so the map reads them the way the preview did. The wizard used to
        # keep its own copy, which Generate never set.
        factor = float(wiz.fitter.inverse_angstrom_factor)
        emit_status(f"Vector Orientation: fitting on {device_name} "
                    f"({total} patterns)…")
        return compute_vector_orientation_quantem(
            vecs, wiz.phases, energy_ev=float(wiz.voltage) * 1e3,
            k_max=float(wiz.recip_r), inverse_angstrom_factor=factor,
            angle_step_zone_axis_deg=float(getattr(
                wiz, "resolution", DEFAULTS["resolution"])),
            angle_step_in_plane_deg=float(getattr(
                wiz, "in_plane_resolution", DEFAULTS["in_plane_resolution"])),
            device=device_name, progress=_progress, stage=_stage,
            stopped_flag=stopped_flag, params=params, on_band=on_band,
            calibration=stored_correction(vecs, tree))
    finally:
        if tree is not None and hasattr(tree, "unregister_cancel"):
            tree.unregister_cancel(flag=stopped_flag)


#: Phase colours, in library order. Chosen to stay distinguishable in both
#: themes and under the common forms of colour blindness — a phase map is read
#: as a set of regions, so the only thing the colours must do is separate.
_PHASE_COLORS = (
    (0x4C, 0x9B, 0xE8),   # blue
    (0xE8, 0x7D, 0x3C),   # orange
    (0x5C, 0xC8, 0x6E),   # green
    (0xC6, 0x6B, 0xD8),   # purple
    (0xE8, 0xC8, 0x4C),   # yellow
)
#: Where no template fit at all. Neutral grey rather than a sixth phase colour,
#: so an unindexed region cannot be mistaken for a structure.
_UNFIT_COLOR = (0x55, 0x58, 0x60)


def fitted_positions(result) -> np.ndarray:
    """``(ny, nx)`` bool — where a template was actually matched.

    The correlation matcher reports no residual (that is the pose fit's
    diagnostic), so a position is fitted where it has a correlation. Reading
    the residual alone painted every position of a matcher's result grey."""
    residual = np.isfinite(np.asarray(result.residual, dtype=float))
    score = np.asarray(getattr(result, "coarse_score", np.nan), dtype=float)
    return residual | (np.nan_to_num(score) > 0)


def phase_map_rgb(result) -> np.ndarray:
    """``(ny, nx, 3)`` uint8 — which crystal structure best explains each pattern.

    A position whose fit did not converge is grey, not phase 0: the phase index
    defaults to zero everywhere, so colouring it by index alone would paint
    every unindexed pixel as the first phase and invent a region that is not
    there.
    """

    phase_idx = np.asarray(result.phase_idx, dtype=int)
    rgb = np.empty(phase_idx.shape + (3,), dtype=np.uint8)
    rgb[...] = _UNFIT_COLOR
    fitted = fitted_positions(result)
    for index in range(len(getattr(result, "phases_meta", None) or [1])):
        selected = fitted & (phase_idx == index)
        if selected.any():
            rgb[selected] = _PHASE_COLORS[index % len(_PHASE_COLORS)]
    return rgb


def phase_views(result, ipf_rgb) -> list:
    """The chips a multi-phase orientation window carries beside its map:
    the phase map, then the map restricted to each phase — one crystal's
    grains alone, the rest in the unfit grey — so a phase can be looked at
    on its own. Empty for a single phase, whose phase map says nothing."""
    metas = list(getattr(result, "phases_meta", None) or [])
    if len(metas) < 2:
        return []
    ipf_rgb = np.asarray(ipf_rgb)
    phase_idx = np.asarray(result.phase_idx, dtype=int)
    fitted = fitted_positions(result)
    views = [("Phase", phase_map_rgb(result))]
    for index, meta in enumerate(metas):
        only = np.empty_like(ipf_rgb)
        only[...] = _UNFIT_COLOR
        selected = fitted & (phase_idx == index)
        only[selected] = ipf_rgb[selected]
        views.append((str(meta.get("name", f"phase {index}")), only))
    return views


def quality_views(result) -> list:
    """``[(label, (ny, nx) float, (lo, hi))]`` — the correlation each
    position's best template reached (0-1, comparable across positions and
    phases) and its reliability (how far that beat the best orientation
    well away from it). NaN where nothing fitted."""
    fitted = fitted_positions(result)
    out = []
    score = np.where(fitted, np.asarray(result.coarse_score, float), np.nan)
    out.append(("Correlation", score.astype(np.float32), (0.0, 1.0)))
    reliability = getattr(result, "reliability", None)
    if reliability is not None:
        reliability = np.where(fitted, np.asarray(reliability, float), np.nan)
        top = (float(np.nanpercentile(reliability, 99))
               if np.isfinite(reliability).any() else 1.0)
        out.append(("Reliability", reliability.astype(np.float32),
                    (0.0, max(top, 1e-3))))
    return out


#: The legend key's swatch rows: pixels per phase, and the swatch's share of
#: the key's width (the rest holds the label).
_LEGEND_ROW_PX = 24
_LEGEND_WIDTH_PX = 150
_LEGEND_SWATCH = 0.16


def phase_legend_key(result):
    """``(rgba, labels)`` for a key pinned on the phase chip: one colour
    swatch per phase and its name and share of the fitted scan, then the
    unfit grey — so the map says which colour is which without the status
    line that has already gone."""
    legend = _phase_legend(result)
    if not legend:
        return None
    entries = [(entry["name"] + f"  {entry['fraction']:.0%}",
                tuple(int(entry["color"][i:i + 2], 16) for i in (1, 3, 5)))
               for entry in legend]
    entries.append(("no fit", _UNFIT_COLOR))
    rows = len(entries)
    rgba = np.zeros((rows * _LEGEND_ROW_PX, _LEGEND_WIDTH_PX, 4), np.uint8)
    swatch = int(_LEGEND_WIDTH_PX * _LEGEND_SWATCH)
    labels = []
    for row, (text, color) in enumerate(entries):
        top = row * _LEGEND_ROW_PX
        rgba[top + 5:top + _LEGEND_ROW_PX - 5, 6:6 + swatch, :3] = color
        rgba[top + 5:top + _LEGEND_ROW_PX - 5, 6:6 + swatch, 3] = 255
        labels.append({"x": (swatch + 14) / _LEGEND_WIDTH_PX,
                       "y": (row + 0.5) / rows, "text": text, "align": "left"})
    return rgba, labels


def strain_note(result) -> str:
    """One line for the strain window: what the zero of the map means, and
    why positions are blank."""
    solve = getattr(result, "distortion_solve", None)
    blank = "blank = one spot row"
    if solve is not None and solve.applied:
        return f"Distortion solved: 0 = mean lattice · {blank}"
    strain = np.asarray(result.strain, float)
    if not np.isfinite(strain[..., :2]).any():
        return "Blank: one row of spots, strain needs two directions"
    median = 100.0 * float(np.nanmedian(strain[..., :2]))
    if abs(median) >= 100.0 * 0.005:
        return f"Median {median:+.1f} %: check calibration · {blank}"
    return f"Median {median:+.1f} % · {blank}"


def _pin_note(tree, text: str) -> None:
    """Pin *text* as a one-line key across the top of *tree*'s map."""
    signal_plot = next(iter(getattr(tree, "signal_plots", []) or []), None)
    p2d = getattr(signal_plot, "_plot2d", signal_plot)
    add_key = getattr(p2d, "add_key", None)
    if add_key is None:
        return
    try:
        from spyde.actions.ipf_view import IPF_KEY_BG, IPF_KEY_BORDER
        add_key(np.zeros((12, 400, 4), np.uint8), corner="top-left", size=0.9,
                hover_only=False, name="strain_note", bgcolor=IPF_KEY_BG,
                border=IPF_KEY_BORDER,
                labels=[{"x": 0.01, "y": 0.5, "text": text, "align": "left"}])
    except Exception as e:
        log.debug("pinning the strain note failed: %s", e)


def _phase_legend(result) -> list[dict]:
    """``[{name, color, fraction}]`` — what each phase colour means and how much
    of the scan it claims, for the status line and the window's provenance."""

    phase_idx = np.asarray(result.phase_idx, dtype=int)
    fitted = fitted_positions(result)
    total = max(int(fitted.sum()), 1)
    legend = []
    for index, meta in enumerate(getattr(result, "phases_meta", None) or []):
        count = int((fitted & (phase_idx == index)).sum())
        red, green, blue = _PHASE_COLORS[index % len(_PHASE_COLORS)]
        legend.append({"name": str(meta.get("name", f"phase {index}")),
                       "color": f"#{red:02x}{green:02x}{blue:02x}",
                       "fraction": count / total})
    return legend


def _add_phase_chips(tree, src, result, ipf_rgb) -> None:
    """Put the phase map and the per-phase orientation maps on the window
    as chips beside the IPF-X/Y/Z projections (see :func:`phase_views`).
    Appended AFTER the explorer's own chips, so neither erases the other."""
    from spyde.actions.commit import navigation_extent
    from spyde.actions.views import emit_view_figure, register_views

    signal_plot = next(iter(getattr(tree, "signal_plots", []) or []), None)
    window_id = getattr(signal_plot, "window_id", None)
    if window_id is None:
        return
    axes = navigation_extent(src, np.asarray(ipf_rgb).shape[:2])
    views = phase_views(result, ipf_rgb)
    if views:
        register_views(window_id, views, append=True, axes=axes)
        legend = phase_legend_key(result)
        for label, image in views:
            emit_view_figure(window_id, image, label, kind="2d", axes=axes,
                             key=legend if label == "Phase" else None,
                             key_hover_only=False)
    # How well each position fitted, beside where and what: a phase map is
    # only as good as the correlation under it, and an interface or an
    # amorphous patch shows here first.
    quality = quality_views(result)
    register_views(window_id, [(label, image) for label, image, _ in quality],
                   append=True, axes=axes,
                   value_labels={label: label.lower() for label, _, _ in quality})
    for label, image, levels in quality:
        emit_view_figure(window_id, image, label, kind="2d", cmap="viridis",
                         levels=levels, axes=axes, value_label=label.lower())


def _build_result_windows(session, src, result, *, smooth=False,
                          ipf_tree=None) -> None:
    """Commit the fitted field: an IPF-Z orientation window (RGB, with the
    phase map and the per-phase maps as chips when more than one structure
    was in the library) and a strain window (εxx signal plot + εyy/εxy as
    chip-selectable views). *ipf_tree* is the orientation window opened
    before the fit, finished here rather than opened again."""
    _build_ipf_heatmap(session, src, result, title="Orientation (IPF-Z)",
                       tree=ipf_tree)

    # One phase is the whole scan by construction, so a map of it says nothing.
    if len(getattr(result, "phases_meta", None) or []) > 1:
        legend = _phase_legend(result)
        emit_status("Phase: " + ", ".join(
            f"{entry['name']} {entry['fraction']:.0%}" for entry in legend))

    _build_strain_window(session, src, result, smooth=smooth)


def _build_strain_window(session, src, result, *, smooth=False) -> None:
    """One window holding εxx, εyy and εxy — εxx is its signal plot and the
    other two are chip-selectable views of it, not separate trees."""
    from spyde.actions.commit import commit_result_tree
    from spyde.actions._common import (
        STRAIN_DISPLAY_SCALE, STRAIN_TITLES, strain_quantity,
    )
    base = src.metadata.get_item("General.title", "Signal")
    strain = np.asarray(result.smoothed_strain() if smooth else result.strain)
    components = ("exx", "eyy", "exy")
    # The fit is fractional; the maps read in percent, like the Strain window.
    maps = {c: strain[..., i] * STRAIN_DISPLAY_SCALE[c]
            for i, c in enumerate(components)}
    tree = commit_result_tree(
        session, title=f"{base} — Strain",
        primary=maps["exx"], primary_label=STRAIN_TITLES["exx"],
        views=[(STRAIN_TITLES[c], maps[c]) for c in components[1:]],
        levels="auto_sym", cmap="coolwarm", source_signal=src,
        value_units={STRAIN_TITLES[c]: strain_quantity(c) for c in components},
        provenance={"action": "Vector Orientation Mapping",
                    "source_title": base, "params": {"smooth": bool(smooth)}},
    )
    _pin_note(tree, strain_note(result))
