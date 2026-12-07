"""
orientation_action.py — Electron-native "Orientation Mapping".

Reuses the Qt-free compute core (`orientation_compute._do_compute_orientations`)
and the diffsims library helpers. Loads a crystal structure from a .cif, builds
the template library, runs batch template matching on a background thread, then
opens an IPF-Z orientation-map window (RGB) and attaches ``tree.orientation_map``.

No Qt. The interactive per-pixel IPF *refinement* (the live crosshair refine) is
NOT ported here — this is the full-field map. `_do_compute_orientations` is
memory-safe (per-chunk slices only; never computes the full dataset).
"""
from __future__ import annotations

import logging

import numpy as np
import hyperspy.api as hs

from de_shell.ipc import emit, emit_status
from spyde.backend.error_details import emit_error, error_details
from spyde.actions.context import src_plot_tree as _src_plot_tree, current_signal as _current_signal
from spyde.actions._common import reciprocal_radius as _reciprocal_radius

log = logging.getLogger(__name__)

DEFAULTS = dict(accelerating_voltage=200.0, resolution=1.0, n_best=5, gamma=1.0,
                minimum_intensity=1e-4)


def orientation_mapping(ctx, action_name: str = "Orientation Mapping",
                        cif_path: str | None = None, **params):
    """Toolbar entry point (ActionContext convention)."""
    plot = ctx.plot
    session = ctx.session
    src_tree = getattr(plot, "signal_tree", None)
    if src_tree is None or session is None:
        emit_error("Orientation Mapping: no active dataset")
        return None

    src = _current_signal(plot) or src_tree.root
    am = src.axes_manager
    if am.signal_dimension != 2 or am.navigation_dimension != 2:
        emit_error("Orientation Mapping needs a 4D-STEM dataset (2-D nav + 2-D signal)")
        return None
    if not cif_path:
        emit_error("Orientation Mapping: choose a .cif crystal structure first")
        return None

    sim_params = dict(
        accelerating_voltage=float(params.get("accelerating_voltage",
                                              DEFAULTS["accelerating_voltage"])),
        resolution=float(params.get("resolution", DEFAULTS["resolution"])),
        minimum_intensity=float(params.get("minimum_intensity",
                                           DEFAULTS["minimum_intensity"])),
    )
    match_params = dict(
        n_best=int(params.get("n_best", DEFAULTS["n_best"])),
        gamma=float(params.get("gamma", DEFAULTS["gamma"])),
        normalize_templates=bool(params.get("normalize_templates", False)),
    )

    emit_status("Orientation: loading crystal structure…")
    src_dp_plot = plot   # overlay the matched template on the live DP

    def _work():
        try:
            from spyde.crystal_phase import phase_from_cif
            phase = phase_from_cif(cif_path)
            run_orientation(session, src, src_tree, [phase], sim_params,
                            match_params, src_dp_plot=src_dp_plot)
        except Exception as e:
            emit_error(f"Orientation Mapping failed: {e}")
            log.exception("Orientation Mapping failed")

    from spyde.actions.lifecycle import run_on_worker
    run_on_worker(session, _work, name="orientation")
    return None


def run_orientation(session, src, src_tree, phases, sim_params, match_params,
                    src_dp_plot=None):
    """Library → compute → IPF window. Synchronous (call from a worker thread).
    Factored out so tests can pass a programmatically-built phase."""
    from spyde.actions.orientation_compute import (
        generate_library_from_phases, _do_compute_orientations,
    )
    emit_status("Orientation: generating template library…")
    sim = generate_library_from_phases(
        phases=phases,
        accelerating_voltage=sim_params["accelerating_voltage"],
        resolution=sim_params["resolution"],
        minimum_intensity=float(sim_params.get("minimum_intensity", 1e-4)),
        reciprocal_radius=_reciprocal_radius(src),
    )
    gamma = float(match_params.get("gamma", DEFAULTS["gamma"]))
    # Attach the source-DP template overlay BEFORE the batch, not after it.
    # Orientation's progressive window is the IPF map alone (a single 2-D plot,
    # no navigator — so it has no signal plot to preview into); the SOURCE
    # window is the navigator + signal pair here, and its diffraction pattern is
    # where a live orientation result shows up. Attaching first means the whole
    # (minutes-long) fill is navigable: drag the scan and the matched template
    # tracks the DP straight away, instead of the source staying inert until the
    # map finishes. The overlay re-matches per position, so it answers for
    # already-filled and not-yet-filled positions alike, and the staged wizard
    # path already worked this way (om_generate_library attaches it up front).
    _overlay_template_on_source(src_tree, src_dp_plot, src, sim, gamma)
    emit_status("Orientation: matching templates…")
    om = _compute_with_live_ipf(
        session, src, src_tree, sim,
        dict(n_best=match_params.get("n_best", 5), gamma=gamma,
             normalize_templates=bool(match_params.get("normalize_templates", True))))
    if om is None:
        # None also means "cancelled" (tree closed mid-compute) — no error toast.
        if not getattr(src_tree, "_spyde_closed", False):
            emit_error("Orientation: compute returned no result")
        return None
    emit_status("Orientation map complete")
    return om


def _overlay_template_on_source(src_tree, dp_plot, src, sim, gamma) -> None:
    """Overlay the best-matching template's simulated spots on the SOURCE
    diffraction pattern, tracking the navigator. Replaces any prior overlay so
    re-running doesn't stack markers."""
    if dp_plot is None or src_tree is None:
        return
    from spyde.actions.orientation_compute import build_matching_cache
    from spyde.actions.vector_overlay import (
        attach_orientation_overlay, clear_tree_overlay,
    )

    clear_tree_overlay(src_tree, "_orientation_overlay")
    cache = build_matching_cache(src, sim)
    node = attach_orientation_overlay(
        src, sim, cache, src_tree, gamma=gamma,
        max_radius=_reciprocal_radius(src), normalize_templates=True)
    src_tree._orientation_overlay = node


def _open_refine_ipf(session, signal, sim, cache, tree):
    """Put the live per-phase IPF correlation heat map into the wizard's IPF
    window (see :mod:`spyde.actions.ipf_panel`) and wire a controller to the
    navigator. Returns the controller (or None)."""
    try:
        from spyde.actions.ipf_panel import ensure_panel
        from spyde.actions.ipf_refine import build_phase_ipf
        from spyde.actions.ipf_refine_render import RefineIpfController
        infos = build_phase_ipf(sim)
        if not infos:
            return None
        panel = ensure_panel(session, tree, "om", signal)
        panel.set_library(infos)
        panel.show()
        ctrl = RefineIpfController(
            signal, sim, cache, infos, panel.panels,
            gamma=DEFAULTS["gamma"], normalize=False).attach(tree)
        panel.controller = ctrl
        return ctrl
    except Exception as e:
        log.debug("refine IPF window failed: %s", e)
        return None


def _create_blank_ipf_window(session, src, ny, nx):
    """Open a blank IPF-Z window up front (for the progressive fill-in)."""
    from spyde.actions.commit import open_result_tree
    base = src.metadata.get_item("General.title", "Signal")
    return open_result_tree(
        session, title=f"{base} — Orientation (IPF-Z)",
        data=np.zeros((ny, nx), dtype=np.float32),
        provenance={"action": "Orientation Mapping", "source_title": base},
        filling="Orientation Mapping",
    )


def _finalize_ipf_window(tree, om, session=None) -> None:
    """Paint the final IPF-Z map, then attach the two-window IPF layout: the
    X/Y/Z projection chips on this (map) window and the IPF explorer window."""
    tree.orientation_map = om
    ipf = om.ipf_color_map(direction="z")        # (ny, nx, 3) uint8
    for sp in list(getattr(tree, "signal_plots", [])):
        try:
            sp.needs_auto_level = True
            sp.set_data(ipf)   # RGB → Plot._set_array routes it to anyplotlib
        except Exception as e:
            log.debug("painting IPF map onto signal plot failed: %s", e)
    try:
        from spyde.actions.ipf_view import attach_ipf_3d, attach_ipf_point_selector
        attach_ipf_3d(tree, om, direction="z", session=session)
        attach_ipf_point_selector(tree, om, "z")
    except Exception as e:
        log.debug("attaching 3-D IPF explorer failed: %s", e)


def _compute_with_live_ipf(session, src, src_tree, sim, params):
    """Dense orientation match with a PROGRESSIVE IPF: open the IPF-Z window blank
    up front, poll the per-chunk shared-memory buffer to fill the map in live (Qt
    live-buffer parity), then finalize. Returns the SpyDEOrientationMap (or None).
    """
    from spyde.actions.lifecycle import live_fill_poller
    from spyde.actions.orientation_compute import _do_compute_orientations
    from spyde.drawing.update_functions import ensure_live_buffer
    nav_dim = src.axes_manager.navigation_dimension
    ny, nx = tuple(int(s) for s in src.data.shape[:nav_dim])[-2:]
    om_tree = _create_blank_ipf_window(session, src, ny, nx)
    shm_name = f"spyde_om_{id(src)}"
    try:
        shm = ensure_live_buffer((ny, nx, 9), shm_name)
    except Exception:
        shm, shm_name = None, None

    sp = next(iter(getattr(om_tree, "signal_plots", []) or []), None)

    def _paint(buf):
        z = buf[..., 6:9]                                    # Z RGB
        if sp is not None and np.isfinite(z).any():
            sp.needs_auto_level = True
            sp.set_data(np.nan_to_num(z).clip(0, 255).astype(np.uint8))

    try:
        stop_poll = live_fill_poller((ny, nx, 9), shm_name, _paint,
                                     interval=0.4, name="om-poll")
    except Exception:
        from spyde.actions.lifecycle import unlock_tree
        unlock_tree(om_tree)     # the fill never started, so nothing will
        raise
    # Cancellation: register a stopped_flag on the source tree AND the result
    # (IPF) tree — closing either stops the dense match on the cluster instead
    # of running the whole-field compute to completion.
    stopped_flag = [False]
    for _t in {id(src_tree): src_tree, id(om_tree): om_tree}.values():
        if _t is not None and hasattr(_t, "register_cancel"):
            _t.register_cancel(flag=stopped_flag)
    try:
        om = _do_compute_orientations(src, sim, params, main_window=session,
                                      signal_tree=src_tree, shm_name=shm_name,
                                      stopped_flag=stopped_flag)
    finally:
        stop_poll()
        # Released on every exit of the fill, a cancel or failure included.
        from spyde.actions.lifecycle import unlock_tree
        unlock_tree(om_tree)
        for _t in {id(src_tree): src_tree, id(om_tree): om_tree}.values():
            if _t is not None and hasattr(_t, "unregister_cancel"):
                _t.unregister_cancel(flag=stopped_flag)
        if shm is not None:
            try:
                shm.close()
                shm.unlink()
            except Exception as e:
                log.debug("cleaning up OM live-buffer shared memory failed: %s", e)
    if om is not None:
        _finalize_ipf_window(om_tree, om, session=session)
    return om


# ─────────────────────────────────────────────────────────────────────────────
# Staged "wizard" workflow (Qt 4-tab parity): Generate Library → live Refine →
# Compute Map. State lives on the source tree as `_om_wizard` (an OmWizard).
# ─────────────────────────────────────────────────────────────────────────────

from de_shell.actions.wizard import WizardController


class OmWizard(WizardController):
    """Owns the dense Orientation-Mapping wizard state: the diffsims library +
    matching cache, the live best-match overlay on the source DP, and the
    per-phase refine-IPF window controller."""

    key = "om"

    def __init__(self, session, tree, *, phases, sim, cache, overlay,
                 refine_ipf, voltage, recip_r):
        super().__init__(session, tree)
        self.phases = phases
        self.sim = sim
        self.cache = cache
        self.overlay = overlay
        self.refine_ipf = refine_ipf
        self.voltage = voltage
        self.recip_r = recip_r
        self.refine: dict = {}

    def remove(self) -> None:
        from spyde.actions.vector_overlay import remove_overlay_node
        if self._closed:
            return
        self._closed = True
        remove_overlay_node(self.tree, self.overlay)
        self.overlay = None
        # The IPF window outlives the wizard (a regenerated library gets it
        # back); only the heat map that was drawing into it goes.
        from spyde.actions.ipf_panel import panel_for
        panel = panel_for(self.tree, "om")
        if panel is not None and panel.controller is self.refine_ipf:
            panel.controller = None
        if self.refine_ipf is not None:
            try:
                self.refine_ipf.remove()
            except Exception as e:
                log.debug("removing the OM refine window controller failed: %s", e)
            self.refine_ipf = None
        if getattr(self.tree, "_om_wizard", None) is self:
            self.tree._om_wizard = None


def om_generate_library(session, plot, payload) -> None:
    """Tab 2 'Generate Library': load the .cif + build the diffsims library and
    matching cache, then activate the LIVE refine overlay on the source DP (the
    matched template tracks the crosshair). Reuses an existing library if already
    built for this tree."""
    src, tree = _src_plot_tree(session, plot)
    if src is None or tree is None:
        emit_error("Generate Library: no active dataset")
        return
    # Accept one .cif (`cif_path`) or several (`cif_paths`) for multi-phase OM.
    cif_paths = list(payload.get("cif_paths") or [])
    if not cif_paths and payload.get("cif_path"):
        cif_paths = [payload["cif_path"]]
    if not cif_paths:
        emit_error("Generate Library: choose a .cif crystal first")
        return
    voltage = float(payload.get("accelerating_voltage", DEFAULTS["accelerating_voltage"]))
    resolution = float(payload.get("resolution", DEFAULTS["resolution"]))
    min_int = float(payload.get("minimum_intensity", DEFAULTS["minimum_intensity"]))
    emit_status("Orientation: generating template library…")

    def _work():
        try:
            from spyde.crystal_phase import phase_from_cif
            from spyde.actions.orientation_compute import (
                generate_library_from_phases, build_matching_cache, template_tables,
            )
            from spyde.actions.vector_overlay import attach_orientation_overlay
            src_root = _current_signal(src) or tree.root
            phases = [phase_from_cif(p) for p in cif_paths]
            recip_r = _reciprocal_radius(src_root)
            # The IPF window shows the phases' triangles filling in while the
            # library builds — see ipf_panel.
            from spyde.actions.ipf_panel import ensure_panel
            panel = ensure_panel(session, tree, "om", src_root)
            panel.controller = None
            panel.set_phases(phases)
            panel.show()
            panel.start_filling()
            try:
                sim = generate_library_from_phases(phases, voltage, resolution,
                                                   min_int, recip_r)
            finally:
                panel.stop_filling()
            n_templates = int(template_tables(sim)[0].shape[0])

            # A regenerated library replaces the previous wizard wholesale —
            # its overlay AND its refine-IPF window tear down together.
            old = getattr(tree, "_om_wizard", None)
            if old is not None and hasattr(old, "remove"):
                try:
                    old.remove()
                except Exception as e:
                    log.debug("removing prior OM wizard failed: %s", e)
            # Build the matching cache once (used by both the single-pattern
            # best-match overlay AND the per-phase IPF correlation heatmap).
            cache = build_matching_cache(src_root, sim)

            # The best-matching template's spots, whichever phase it belongs to.
            overlay = attach_orientation_overlay(
                src_root, sim, cache, tree,
                gamma=DEFAULTS["gamma"], max_radius=recip_r, normalize_templates=False,
            )

            # Live IPF correlation-heatmap window (one triangle per phase): updates
            # as the navigator moves; double-click a triangle to limit the refined
            # IPF region. Multi-phase elegantly → multiple triangles.
            refine_ipf = _open_refine_ipf(session, src_root, sim, cache, tree)

            tree._om_wizard = OmWizard(
                session, tree, phases=phases, sim=sim, cache=cache,
                overlay=overlay, refine_ipf=refine_ipf,
                voltage=voltage, recip_r=recip_r,
            )
            # A phase whose file claimed no symmetry had it found from its
            # atoms; say so, since the library is not what the file said.
            from spyde.crystal_phase import symmetry_notes
            note = symmetry_notes(phases)
            emit_status(f"Orientation: library ready ({n_templates} templates, "
                        f"{len(phases)} phase(s)) — move the crosshair to refine"
                        + (f". {note}" if note else ""))
            emit({"type": "om_library_ready", "window_id": getattr(src, "window_id", None),
                  "ok": True, "n_templates": n_templates, "note": note})
        except Exception as e:
            emit_error(f"Generate Library failed: {e}")
            emit({"type": "om_library_ready", "window_id": getattr(src, "window_id", None),
                  "ok": False, "error": str(e),
                  "details": error_details(e)})
            log.exception("Generate Library failed")

    from spyde.actions.lifecycle import run_on_worker
    run_on_worker(session, _work, name="om-generate-library")


def om_refine(session, plot, payload) -> None:
    """Tab 3 'Refine': live-update the gamma / scale / min-intensity / normalize
    sliders → redraw the matched template at the current crosshair position."""
    src, tree = _src_plot_tree(session, plot)
    wiz = getattr(tree, "_om_wizard", None) if tree is not None else None
    if wiz is None or (wiz.overlay is None and wiz.refine_ipf is None):
        return

    def _work():
        from spyde.actions.vector_overlay import set_orientation_refine_params
        if wiz.overlay is not None:
            try:
                set_orientation_refine_params(
                    tree, wiz.overlay,
                    gamma=payload.get("gamma"),
                    scale_override=payload.get("scale_override"),
                    min_intensity=payload.get("min_intensity"),
                    normalize_templates=payload.get("normalize_templates"),
                )
                wiz.refine = dict(payload)
            except Exception as e:
                import logging
                logging.getLogger(__name__).debug("om_refine failed: %s", e)
        # The IPF heatmap follows the same gamma / normalize knobs.
        if wiz.refine_ipf is not None:
            try:
                wiz.refine_ipf.set_refine_params(
                    gamma=payload.get("gamma"),
                    normalize=payload.get("normalize_templates"))
            except Exception as e:
                import logging
                logging.getLogger(__name__).debug("refine ipf params failed: %s", e)

    from spyde.actions.lifecycle import run_on_worker
    run_on_worker(session, _work, name="om-refine")


def om_run(session, plot, payload) -> None:
    """Tab 4 'Compute Map': full-field template match using the already-built
    library → IPF-Z window + attached map."""
    src, tree = _src_plot_tree(session, plot)
    wiz = getattr(tree, "_om_wizard", None) if tree is not None else None
    if wiz is None or wiz.sim is None:
        emit_error("Compute Map: generate the library first")
        return
    sim = wiz.sim
    n_best = int(payload.get("n_best", DEFAULTS["n_best"]))
    gamma = float(payload.get("gamma", DEFAULTS["gamma"]))
    normalize = bool(payload.get("normalize_templates", False))
    emit_status("Orientation: computing map…")

    def _work():
        try:
            om = _compute_with_live_ipf(
                session, _current_signal(src) or tree.root, tree, sim,
                dict(n_best=n_best, gamma=gamma, normalize_templates=normalize))
            if om is None:
                # None also means "cancelled" (tree closed mid-compute) — don't
                # raise an error toast for a tree the user just closed.
                if not getattr(tree, "_spyde_closed", False):
                    emit_error("Orientation: compute returned no result")
                return
            emit_status("Orientation map complete")
        except Exception as e:
            emit_error(f"Compute Map failed: {e}")
            log.exception("Compute Map failed")

    from spyde.actions.lifecycle import run_on_worker
    run_on_worker(session, _work, name="om-run")
