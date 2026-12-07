"""
strain_action.py — the interactive strain-mapping action.

Runs strain on a Find-Vectors result (``tree.diffraction_vectors``), opens the
component-map + ellipse-glyph window, and attaches a **draggable reference
crosshair**: moving it picks the unstrained region and recomputes the whole
strain field live. A component toggle (εxx / εyy / εxy / ω) swaps the displayed
map in place. No Qt.
"""
from __future__ import annotations

import logging

import numpy as np

from spyde.actions._common import STRAIN_COMPONENTS as _COMPONENTS
from spyde.actions.lifecycle import bump_generation, is_current
# Pure reference physics lives in strain_mapping (shared with spyde.api so
# scripted strain uses the SAME zero-beam filter + default-reference heuristic).
from spyde.actions.strain_mapping import (
    default_reference as _default_reference,
    rotate_strain_basis,
    zero_beam_filtered as _zero_beam_filtered,
)
from de_shell.actions.wizard import WizardController

log = logging.getLogger(__name__)


class StrainController(WizardController):
    """Owns the live strain window: recomputes the field when the reference
    crosshair moves, swaps the shown component on toggle, switches the reference
    method (Region/CIF), and commits the current field as a new SignalTree.

    The reference pixel is picked with its OWN dedicated navigator crosshair —
    added the same way the "Add Selector" toolbar action does
    (``MultiplotManager.add_navigation_selector_and_signal_plot``): a brand-new
    selector on the navigator plus a linked diffraction-pattern window, additive
    to (never stealing) the user's main navigation crosshair. That reference DP
    is where the green/grey spot-selection overlay lives; only the SELECTED
    (green) spots feed ``compute_strain_field``."""

    key = "strain"

    # The wizard's declared parameter schema (single source of truth for every
    # host — the Electron StrainWizard.tsx caret mirrors these; a notebook form
    # renders them directly). Same dict spec as toolbars.yaml `parameters:`.
    parameters = {
        "component": {
            "name": "Component", "type": "enum", "default": "exx",
            "choices": list(_COMPONENTS),               # exx, eyy, exy, omega
        },
        "method": {
            "name": "Reference", "type": "enum", "default": "region",
            "choices": ["region", "cif"],
        },
        "cif_path": {
            "name": "Crystal (.cif)", "type": "file", "default": "",
            "extensions": [".cif"],
        },
        "match_radius_px": {
            "name": "Match radius (px)", "type": "int", "default": 6,
            "min": 1, "max": 30,
        },
        # The detector's frame turned into the scan's (see rotate_strain_basis):
        # the same angle and handedness DPC finds for the scan.
        "rotation": {
            "name": "Rotation (°)", "type": "float", "default": 0.0,
            "min": -180.0, "max": 180.0,
        },
        "flip": {"name": "Flip x/y", "type": "bool", "default": False},
    }

    def __init__(self, vecs, plot2d, *, window_id=None,
                 component="exx", ref_yx=(0, 0), session=None,
                 src_tree=None, src_dp_plot=None, match_radius_px=6.0,
                 min_matches=3, ref_radius=2, rotation=0.0, flip=False):
        super().__init__(session, src_tree)
        self.vecs = vecs
        self.p = plot2d                  # the strain MAP figure (output)
        self.window_id = window_id
        self.component = component
        self.ref_yx = (int(ref_yx[0]), int(ref_yx[1]))
        # `raw_field` is the fit as computed, in the DETECTOR's frame; `field`
        # is what the window shows and Commit freezes — the same fit expressed
        # in the scan's x/y (rotate_strain_basis with `rotation` / `flip`).
        self.raw_field = None
        self.field = None
        self.rotation = float(rotation)
        self.flip = bool(flip)
        # The x/y arrows on the reference pattern (ScanAxesGlyph) and the
        # window the caret lives in, which hears about the basis it shows.
        self.axes_glyph = None
        self.caret_window_id = None
        self.cif_mode = False
        # Fit robustness (backend knobs — scripted via strain_set_fit, no wizard
        # clutter; defaults are the measured-good ones).
        self.min_matches = int(min_matches)
        self.ref_radius = int(ref_radius)
        # Contrast is owned by the plot-widget dock: the histogram handles send
        # set_clim (stored here so component switches keep the user's range) and
        # the colormap picker sends set_colormap — both reach this controller via
        # the session's controller fallback.
        self.clim = None                 # None → fresh symmetric auto per update
        self.cmap = "coolwarm"
        self._g_ref_full = None          # reference spots (zero-beam removed)
        self._recompute_gen = 0          # latest-wins guard for async recomputes
        # Source-DP selection overlay (the interactive part) + the dedicated
        # reference selector/window this controller owns (see _attach_reference_selector).
        self.src_tree = src_tree
        self.src_dp_plot = src_dp_plot
        self.match_radius_px = float(match_radius_px)
        self.overlay = None
        self._ref_selector = None
        self._ref_plot = None

    def _pooled_reference(self):
        """Region-consensus reference at the current crosshair: ALL peaks from the
        (2r+1)² neighbourhood, clustered; reflections that persist across frames
        keep their MEDIAN position (noise/FP-robust — see region_reference).
        ref_radius=0 falls back to the single pixel's raw vectors."""
        from spyde.actions.strain_mapping import region_reference
        return region_reference(self.vecs, self.ref_yx, radius=self.ref_radius)

    def attach(self):
        self._set_full_reference(self._pooled_reference())
        # The strain window is a bare `figure` (not a registered Plot) — give it
        # a dispatch + teardown identity in the session's controller registry.
        self.own_window(self.window_id)
        self._attach_reference_selector()
        self._attach_selection_overlay()
        self._attach_axes_glyph()
        # Skip the initial recompute when the field was already computed by the
        # caller (_build_window pre-populates ctrl.field and the figure already
        # shows it) — recomputing here would run the full per-pixel fit a second
        # time on window open. Later ref/CIF/method interactions still call
        # _recompute() directly.
        if self.field is None:
            self._recompute()
        return self

    # Cyan — distinct from the main navigator's green crosshair and from the
    # selection overlay's green/grey/orange (selected/excluded/displacement).
    _REF_CROSSHAIR_COLOR = "#00e5ff"

    def _attach_reference_selector(self) -> None:
        """Add a NEW, independent navigator crosshair (+ linked DP window) for
        picking the reference pixel — same mechanism as the "Add Selector"
        toolbar action. This is additive: the user's main navigation crosshair
        is untouched, and this new one drives ONLY the strain reference."""
        tree = self.src_tree
        npm = getattr(tree, "navigator_plot_manager", None) if tree is not None else None
        if npm is None:
            log.debug("[strain-ref] no navigator_plot_manager on src_tree=%r — "
                      "dedicated reference crosshair NOT created", tree)
            return
        nav_window = next(iter(npm.plot_windows), None)
        if nav_window is None:
            log.debug("[strain-ref] navigator_plot_manager has no plot_windows — "
                      "dedicated reference crosshair NOT created")
            return
        try:
            ref_window = npm.add_navigation_selector_and_signal_plot(
                nav_window, color=self._REF_CROSSHAIR_COLOR)
        except Exception as e:
            log.exception("strain reference selector attach failed: %s", e)
            return
        self._ref_plot = getattr(ref_window, "current_plot_item", None)
        self._ref_selector = npm.navigation_selectors[nav_window][-1]
        log.debug("[strain-ref] created ref_window=%r ref_plot=%r window_id=%s "
                  "ref_selector=%r color=%s", ref_window, self._ref_plot,
                  getattr(self._ref_plot, "window_id", None), self._ref_selector,
                  self._REF_CROSSHAIR_COLOR)
        # Park the new crosshair on the default reference pixel and adopt its
        # linked DP as the overlay target (the reference spots are drawn there).
        try:
            self._ref_selector._widget.cx = float(self.ref_yx[1])
            self._ref_selector._widget.cy = float(self.ref_yx[0])
        except Exception as e:
            log.debug("positioning strain reference crosshair failed: %s", e)
        ref_dp = next(iter(self._ref_selector.active_children), None)
        log.debug("[strain-ref] ref_dp (overlay target)=%r ref_yx=%s", ref_dp, self.ref_yx)
        if ref_dp is not None:
            self.src_dp_plot = ref_dp
        if self._on_ref_selector not in self._ref_selector.index_hooks:
            self._ref_selector.index_hooks.append(self._on_ref_selector)
        self._ref_selector.update_data()
        # This window exists solely to host the reference crosshair + the
        # green/grey selection overlay — it has no actions of its own (Find
        # Vectors, Strain Mapping, etc. would be meaningless here and just
        # clutter a window the user isn't meant to drive actions from).
        self._suppress_toolbar(self._ref_plot)
        # Give it a title distinct from the tree's other windows (it otherwise
        # inherits the tree's root title, e.g. "— Vectors" — IDENTICAL to the
        # Find-Vectors result window it sits on top of, freshly opened and
        # focused, so the found-vectors red circles look like they vanished
        # when they're just hidden underneath this same-titled window).
        self._rename_ref_window("Strain Reference")

    def _rename_ref_window(self, title: str) -> None:
        plot = self._ref_plot
        fig_id = getattr(plot, "fig_id", None)
        html = getattr(plot, "_figure_html", None)
        if plot is None or fig_id is None or html is None:
            return
        try:
            from de_shell.ipc import emit
            emit({"type": "figure", "fig_id": fig_id, "window_id": plot.window_id,
                  "html": html, "title": title, "is_navigator": False})
        except Exception as e:
            log.debug("renaming strain reference window failed: %s", e)

    @staticmethod
    def _suppress_toolbar(plot) -> None:
        """Clear the reference window's toolbar (it hosts no actions)."""
        if plot is None:
            return
        try:
            from de_shell.ipc import emit
            emit({"type": "toolbar_config", "window_id": plot.window_id,
                  "plot_id": id(plot), "toolbar_actions": []})
            log.debug("[strain-ref] toolbar suppressed for window_id=%s", plot.window_id)
        except Exception as e:
            log.debug("suppressing strain reference toolbar failed: %s", e)

    def _attach_selection_overlay(self) -> None:
        """Attach the green/grey reference-spot selection overlay to the
        DEDICATED reference-pixel diffraction-pattern plot (added in
        _attach_reference_selector) — double-clicking a spot there toggles it
        in/out of the fit. Displacement arrows (main navigator vs. this
        reference) are drawn separately on the source tree's own DP."""
        dp = self.src_dp_plot
        if dp is None or self.src_tree is None:
            log.debug("[strain-ref] _attach_selection_overlay SKIPPED: dp=%r src_tree=%r",
                      dp, self.src_tree)
            return
        from spyde.actions.vector_overlay import attach_strain_selection_overlay
        try:
            self.overlay = attach_strain_selection_overlay(
                dp, self.vecs, self.src_tree, ref_yx=self.ref_yx,
                ref_spots=self._g_ref_full, match_radius_px=self.match_radius_px,
                on_toggle=self._on_selection_toggle)
            log.debug("[strain-ref] selection overlay attached on dp=%r overlay=%r",
                      dp, self.overlay)
        except Exception as e:
            log.exception("strain selection overlay attach failed: %s", e)

    def _attach_axes_glyph(self) -> None:
        """Draw the scan's x/y on the reference pattern; dragging either arrow
        turns the displayed tensor (the same rotation the caret shows)."""
        dp = self.src_dp_plot
        if dp is None or getattr(dp, "_plot2d", None) is None:
            return
        from spyde.actions.strain_axes_glyph import ScanAxesGlyph
        try:
            self.axes_glyph = ScanAxesGlyph(dp, rotation=self.rotation, flip=self.flip,
                                            on_change=self._on_glyph_rotation)
        except Exception as e:
            log.debug("strain axes glyph attach failed: %s", e)

    def _on_glyph_rotation(self, rotation: float) -> None:
        self.set_rotation(rotation)
        self.emit_basis()

    def emit_basis(self, *, sources: bool = False) -> None:
        """Tell the caret the basis the map is drawn with — and, on request,
        which DPC results in the session it could take one from."""
        if self.caret_window_id is None:
            return
        from de_shell.ipc import emit
        message = {"type": "strain_rotation", "window_id": self.caret_window_id,
                   "rotation": float(self.rotation), "flip": bool(self.flip)}
        if sources:
            message["dpc_sources"] = [
                {"index": i, "label": label} for i, (label, _r, _f) in
                enumerate(self.dpc_sources())]
        emit(message)

    def dpc_sources(self) -> list:
        """Every DPC result in the session a basis could be taken from, as
        ``(label, rotation, flip)``: live wizards first, then committed trees.
        DPC's rotation search answers the same question this control asks —
        how the detector sits relative to the scan."""
        session = self.session
        if session is None:
            return []
        found = []
        controllers = getattr(session, "_window_controllers", None) or {}
        for ctrl in list(controllers.values()):
            result = getattr(ctrl, "result", None)
            if _has_basis(result):
                found.append((f"{_title_of(getattr(ctrl, 'tree', None))} (live)",
                              float(result.rotation), bool(result.flip)))
        for tree in getattr(session, "signal_trees", []) or []:
            result = getattr(tree, "dpc_result", None)
            if _has_basis(result):
                found.append((_title_of(tree), float(result.rotation),
                              bool(result.flip)))
        return [(f"{label} — {rotation:.1f}°{', flipped' if flip else ''}",
                 rotation, flip) for label, rotation, flip in found]

    def rotation_from_dpc(self, index=None):
        """The ``(rotation, flip)`` of one DPC result — *index* into
        :meth:`dpc_sources`, or the first — else ``None``."""
        sources = self.dpc_sources()
        if not sources:
            return None
        # `is`, not `in`: 1 == True, so a membership test would send the
        # second entry to the first.
        position = 0 if (index is None or index is True) else int(index)
        if not 0 <= position < len(sources):
            return None
        _label, rotation, flip = sources[position]
        return rotation, flip

    def _on_ref_selector(self, indices) -> None:
        """The DEDICATED reference crosshair moved → adopt its position as the
        new reference pixel (Region mode) and re-fit."""
        from spyde.drawing.update_functions import _prepare_nav_indices
        signal = getattr(self.src_tree, "root", None)
        prepared = _prepare_nav_indices(signal, indices, integrating=False)
        position = tuple(int(v) for v in
                         np.atleast_1d(np.asarray(prepared)).ravel())
        if len(position) < 2:
            return
        iy, ix = position[-2], position[-1]
        log.debug("[strain-ref] reference crosshair moved -> (%d,%d) (was %s)",
                  iy, ix, self.ref_yx)
        if (iy, ix) == self.ref_yx:
            return
        self.set_reference(iy, ix)

    def _on_selection_toggle(self) -> None:
        """A reference spot was double-clicked green↔grey → re-fit from the new set."""
        log.debug("[strain-ref] selection toggled -> recomputing strain field "
                  "(n_selected=%d)", len(self._selected_reference()))
        self._recompute()

    # ── reference (Region crosshair pixel, or CIF-snapped absolute) ───────────
    def _set_full_reference(self, g_ref) -> None:
        # Use every reference spot EXCEPT the zero beam (see _zero_beam_filtered).
        self._g_ref_full = _zero_beam_filtered(g_ref)

    def _selected_reference(self):
        # The overlay's green selection is the source of truth once it exists;
        # before/without it, use the full (zero-beam-filtered) reference.
        if self.overlay is not None:
            sel = self.overlay.selected_reference()
            if len(sel) >= 2:
                return sel
        return self._g_ref_full

    def _recompute(self) -> None:
        """Recompute the full strain field OFF the asyncio main thread.

        compute_strain_field is a per-pixel scipy fit (seconds on a real scan);
        running it inline on the main loop froze the UI on every reference / ring
        / CIF interaction. run_on_worker offloads it and marshals the figure
        update back via Session._dispatch_to_main (inline when no session — e.g.
        bare handler tests). A generation counter drops superseded results
        (latest-wins) so a slow compute can't clobber a newer one."""
        from spyde.actions.strain_mapping import compute_strain_field
        from spyde.actions.strain_display import update_strain_view
        ref = self._selected_reference()
        if ref is None or len(ref) < 2:
            return

        gen = bump_generation(self, "_recompute_gen")
        log.debug("[strain-ref] _recompute gen=%d n_ref_vectors=%d component=%s",
                  gen, len(ref), self.component)

        # Every reference / ring / CIF interaction lands here, so a superseded
        # fit must STOP, not merely have its result dropped by the generation
        # guard below — the fits are seconds each and would otherwise pile up.
        from spyde.actions.lifecycle import supersede
        handle = supersede(getattr(self, "_recompute_handle", None),
                           self.src_tree)
        self._recompute_handle = handle

        def _apply(field):
            handle.retire()
            if handle.stopped:
                return
            # Drop a stale result superseded by a newer interaction.
            if not is_current(self, "_recompute_gen", gen):
                log.debug("[strain-ref] _recompute gen=%d SUPERSEDED (current=%d) — dropped",
                          gen, self._recompute_gen)
                return
            self.set_raw_field(field)
            update_strain_view(self.p, self.field, self.component, clim=self.clim)
            self._emit_histogram()
            log.debug("[strain-ref] _recompute gen=%d applied to plot", gen)

        self.run_on_worker(
            lambda: compute_strain_field(self.vecs, ref_vectors=ref,
                                         min_matches=self.min_matches),
            name="strain-recompute", on_done=_apply,
        )

    def set_reference(self, ry: int, rx: int) -> None:
        """Region mode: a new reference pixel (relative strain). Updates the
        selection overlay's reference spots (all re-selected) and re-fits."""
        log.debug("[strain-ref] set_reference (%d,%d) (was %s)", ry, rx, self.ref_yx)
        self.ref_yx = (int(ry), int(rx))
        self.cif_mode = False
        self._set_full_reference(self._pooled_reference())
        if self.overlay is not None:
            self.overlay.set_reference(self.ref_yx, self._g_ref_full)
        self._recompute()

    def set_cif_reference(self, phase) -> None:
        """CIF mode: snap the reference pixel's vectors to the phase's ideal |g|
        families → absolute strain (no unstrained region needed)."""
        from spyde.actions.strain_mapping import (
            cif_g_families_for, snap_reference_to_cif,
        )
        families = cif_g_families_for(phase, getattr(self.vecs, "sig_axes", ()))
        snapped = snap_reference_to_cif(self._pooled_reference(), families)
        snapped = _zero_beam_filtered(snapped)
        if len(snapped) < 2:
            return
        self.cif_mode = True
        self._g_ref_full = snapped
        if self.overlay is not None:
            self.overlay.set_reference(self.ref_yx, self._g_ref_full)
        self._recompute()

    def set_match_radius(self, r_px: float) -> None:
        self.match_radius_px = max(1.0, float(r_px))
        if self.overlay is not None:
            self.overlay.set_match_radius(self.match_radius_px)

    # ── the scan frame ────────────────────────────────────────────────────────
    def set_raw_field(self, field) -> None:
        """A fresh fit (detector frame) → the displayed field (scan frame)."""
        self.raw_field = field
        self.field = (None if field is None else
                      rotate_strain_basis(field, self.rotation, flip=self.flip))

    def set_rotation(self, rotation=None, flip=None) -> None:
        """Turn the displayed tensor into the scan's x/y. No re-fit: the
        detector-frame fit is kept and only re-expressed."""
        from spyde.actions.strain_display import update_strain_view
        if rotation is not None:
            self.rotation = float(rotation)
        if flip is not None:
            self.flip = bool(flip)
        if self.axes_glyph is not None:
            self.axes_glyph.set_rotation(self.rotation, self.flip)
        if self.raw_field is None:
            return
        self.set_raw_field(self.raw_field)
        update_strain_view(self.p, self.field, self.component, clim=self.clim)
        self._emit_histogram()

    def set_component(self, component: str) -> None:
        from spyde.actions.strain_display import update_strain_view
        if component not in _COMPONENTS or self.field is None:
            return
        self.component = component
        # Each component gets a fresh histogram; the user's dock-set contrast is
        # kept (components are on comparable scales — same as commit's auto_sym).
        update_strain_view(self.p, self.field, component, clim=self.clim)
        self._emit_histogram()

    # ── plot-widget dock integration (session controller fallback) ────────────
    def _emit_histogram(self) -> None:
        from spyde.actions.strain_display import emit_strain_histogram, _auto_clim, \
            display_component
        if self.field is None:
            return
        clim = self.clim or _auto_clim(display_component(self.field, self.component))
        emit_strain_histogram(self.window_id, self.field, self.component, clim,
                              colormap=self.cmap)

    def set_clim(self, vmin, vmax) -> None:
        """Dock histogram handles → the displayed contrast (kept across component
        switches and recomputes until changed again). Every component is signed,
        so the range stays centred on zero: the handle that moved sets it."""
        from spyde.actions._common import symmetric_range
        from spyde.actions.strain_display import _auto_clim, display_component
        try:
            previous = self.clim
            if previous is None and self.field is not None:
                previous = _auto_clim(display_component(self.field, self.component))
            self.clim = symmetric_range(previous, vmin, vmax)
            self.p.set_clim(*self.clim)
            self._emit_histogram()
        except Exception as e:
            log.debug("strain set_clim failed: %s", e)

    def auto_clim(self, mode: str = "robust") -> None:
        """Dock's Auto / Reset buttons → back to a derived strain scale.

        Dropping ``self.clim`` is most of the operation: it is the manual
        override ``_emit_histogram`` prefers, so clearing it re-derives the scale
        from the component map (and keeps doing so across component switches
        until the handles are dragged again). ``full`` (Reset) spans the finite
        extent instead of the robust 98th-percentile band."""
        import numpy as np
        from spyde.actions.strain_display import _auto_clim, display_component
        if self.field is None:
            return
        try:
            self.clim = None
            arr = display_component(self.field, self.component)
            if mode == "full":
                finite = arr[np.isfinite(arr)]
                clim = ((float(np.min(finite)), float(np.max(finite)))
                        if finite.size else (-1.0, 1.0))
                if clim[1] <= clim[0]:
                    clim = (clim[0], clim[0] + 1.0)
                self.clim = clim            # a full range IS an override
            else:
                clim = _auto_clim(arr)
            self.p.set_clim(*clim)
            self._emit_histogram()
        except Exception as e:
            log.debug("strain auto_clim failed: %s", e)

    def set_colormap(self, name: str) -> None:
        """Dock colormap picker → the strain map."""
        try:
            self.cmap = str(name)
            self.p.set_colormap(self.cmap)
        except Exception as e:
            log.debug("strain set_colormap failed: %s", e)

    def set_fit(self, min_matches=None, ref_radius=None) -> None:
        """Fit knobs (re-fit required): the min-match gate and the reference
        pooling radius. Refreshes the reference (radius changed) and recomputes."""
        if min_matches is not None:
            self.min_matches = max(3, int(min_matches))
        if ref_radius is not None:
            self.ref_radius = max(0, int(ref_radius))
        if not self.cif_mode:
            self._set_full_reference(self._pooled_reference())
            if self.overlay is not None:
                self.overlay.set_reference(self.ref_yx, self._g_ref_full)
        self._recompute()

    def export_arrays(self) -> dict:
        """The live window's maps for File → Export to NumPy: the four
        components as shown (percent, degrees) under their labels, each with
        its quantity, and the fit's own fractional field and coverage under
        plain names. An empty dict before the first fit."""
        if self.field is None:
            return {}
        from spyde.actions._common import STRAIN_TITLES, strain_quantity
        from spyde.actions.strain_display import display_maps
        out = {STRAIN_TITLES[c]: (m, strain_quantity(c))
               for c, m in display_maps(self.field).items()}
        out.update({
            "strain_exx": self.field.exx, "strain_eyy": self.field.eyy,
            "strain_exy": self.field.exy, "rotation_rad": self.field.omega,
            "coverage": self.field.coverage,
        })
        for name in ("residual", "n_matched"):
            value = getattr(self.field, name, None)
            if value is not None:
                out[name] = value
        return out

    def commit(self):
        """Freeze the current strain field as a NEW SignalTree — εxx is the signal
        plot, εyy / εxy / ω ride along as chip-selectable view figures (same shape
        as the Vector-OM result window). The live window stays open for tuning.

        The tree holds what the window shows: percent strain and degrees of
        rotation, each node saying so in ``Signal.quantity``, over the scan's
        own spatial calibration."""
        if self.field is None or self.session is None:
            return None
        from spyde.actions._common import STRAIN_TITLES as titles, strain_quantity
        from spyde.actions.commit import commit_result_tree
        from spyde.actions.strain_display import display_maps
        maps = display_maps(self.field)
        return commit_result_tree(
            self.session, title="Strain",
            primary=maps["exx"], primary_label=titles["exx"],
            views=[(titles[c], maps[c]) for c in ("eyy", "exy", "omega")],
            levels="auto_sym", cmap=self.cmap,
            source_signal=getattr(self.src_tree, "root", None),
            value_units={titles[c]: strain_quantity(c) for c in _COMPONENTS},
            provenance={
                "action": "Strain Mapping",
                "params": {"ref_yx": list(self.ref_yx), "cif_mode": self.cif_mode,
                           "match_radius_px": self.match_radius_px,
                           "min_matches": self.min_matches,
                           "ref_radius": self.ref_radius,
                           "rotation": self.rotation, "flip": self.flip},
            },
        )

    def remove(self) -> None:
        """Tear down EVERYTHING the action added: the selection overlay, the
        dedicated reference crosshair + its DP window, and the strain-map
        window itself. Called when the action is toggled off (strain_close)
        and by close() when the window is torn down externally. Idempotent —
        re-entry (remove → _forget_window → close → remove) is a no-op.
        The user's main navigator/DP are left untouched — the reference
        selector was always a SEPARATE, additive crosshair."""
        from de_shell.ipc import emit
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if self.axes_glyph is not None:
            try:
                self.axes_glyph.remove()
            except Exception as e:
                log.debug("removing the strain axes glyph failed: %s", e)
            self.axes_glyph = None
        if self.overlay is not None:
            try:
                self.overlay.remove()
            except Exception as e:
                log.debug("removing strain selection overlay failed: %s", e)
            self.overlay = None
        # Close the dedicated reference crosshair + its linked DP window (added
        # in _attach_reference_selector) — this also unhooks its index_hooks and
        # the navigator selector itself via the session's plot-close teardown.
        ref_plot = getattr(self, "_ref_plot", None)
        if ref_plot is not None and self.session is not None:
            try:
                self.session._close_signal_plot(ref_plot, self.src_tree)
            except Exception as e:
                log.debug("closing strain reference window failed: %s", e)
        self._ref_plot = None
        self._ref_selector = None
        # Close the strain-map window: route through the session's teardown so
        # the controller registry + kept-alive figures are evicted with it
        # (re-entry into remove() is stopped by the _closed flag above).
        if self.window_id is not None:
            forget = (getattr(self.session, "_forget_window", None)
                      if self.session is not None else None)
            if forget is not None:
                try:
                    forget(int(self.window_id))
                except Exception as e:
                    log.debug("forgetting strain window failed: %s", e)
            else:
                # Stand-alone / stub session: emit + unregister directly.
                try:
                    emit({"type": "window_closed", "window_id": int(self.window_id)})
                except Exception as e:
                    log.debug("closing strain window failed: %s", e)
                reg = (getattr(self.session, "_window_controllers", None)
                       if self.session is not None else None)
                if isinstance(reg, dict):
                    reg.pop(int(self.window_id), None)
        # Drop the back-reference so a later open rebuilds cleanly.
        if self.src_tree is not None and getattr(self.src_tree, "_strain_controller", None) is self:
            self.src_tree._strain_controller = None


# ── toolbar entry (ActionContext convention: fn(ctx, ...)) ────────────────────

def strain_mapping(ctx, action_name: str = "Strain Mapping", **params) -> None:
    """Toolbar entry on a Find-Vectors result — open the interactive strain
    window (one-shot; the live reference crosshair + component toggle take over)."""
    strain_open(ctx.session, ctx.plot, params or {})


# ── staged handlers (session.py dispatch: fn(session, plot, payload)) ──────────

def _ctrl_for(session, plot, payload):
    """Resolve the live StrainController for an action message.

    The strain window is a bare `figure` (not a registered Plot), so
    _plot_by_window_id → None and the plot-based lookup fails. Resolve by
    window_id from the session's window-controller registry first; fall back
    to the source tree's back-reference."""
    wid = payload.get("window_id")
    if wid is None and plot is not None:
        wid = getattr(plot, "window_id", None)
    if wid is not None:
        lookup = getattr(session, "controller_by_window_id", None)
        ctrl = lookup(int(wid)) if lookup is not None else None
        if isinstance(ctrl, StrainController):
            return ctrl
    tree = getattr(plot, "signal_tree", None)
    return getattr(tree, "_strain_controller", None) if tree is not None else None


def strain_open(session, plot, payload) -> None:
    """Open the interactive strain window for the active Find-Vectors result.

    The initial full-field fit (compute_strain_field) is a per-pixel scipy loop
    — run it on a worker thread and build/emit the window back on the main
    thread, so opening the action doesn't freeze the UI."""
    from de_shell.ipc import emit_status
    from spyde.backend.error_details import emit_error
    from spyde.actions.lifecycle import resolve_vectors, wait_for_vectors
    from spyde.actions.strain_mapping import compute_strain_field
    from spyde.actions.strain_display import build_strain_figure

    tree, vecs = resolve_vectors(session, plot)
    if vecs is None:
        # Find Vectors finalizes (attaches diffraction_vectors) on a worker
        # thread; the user can open Strain in the brief window before it lands,
        # or while a slow batch is still running — self-wait, then re-dispatch.
        # Without an event loop (bare handler tests) error immediately.
        if wait_for_vectors(session, plot,
                            lambda: strain_open(session, plot, payload),
                            what="Strain mapping"):
            return
        emit_error("Strain mapping needs a Find Vectors result (no diffraction vectors).")
        return

    # Idempotent: opening the caret again must NOT spawn a second strain window.
    # Re-show the existing controller's overlay and bail.
    existing = getattr(tree, "_strain_controller", None)
    if existing is not None and not getattr(existing, "_closed", False):
        if existing.overlay is not None:
            existing.overlay.set_visible(True)
        return

    # Re-entrancy guard: React StrictMode mounts the wizard TWICE synchronously
    # (mount → cleanup → remount) on every open, firing strain_open then
    # strain_close then strain_open again before either's worker thread has had a
    # chance to set tree._strain_controller — so the "existing" check above
    # can't see the first call in flight and BOTH proceed, building two
    # StrainControllers (two reference crosshairs, two overlays, two windows).
    # The run/stop generation guard (lifecycle.bump_generation) — bumped
    # synchronously here, BEFORE spawning the compute thread — closes that
    # race: strain_close bumps it too (cancelling any in-flight run), and a
    # stale generation's _build_window is dropped on arrival instead of
    # building a second live controller.
    from spyde.actions.lifecycle import bump_generation, is_current, run_on_worker
    gen = bump_generation(tree, "_strain_run_gen")

    ref_yx = _default_reference(vecs)
    min_matches = max(3, int(payload.get("min_matches", 3)))
    ref_radius = max(0, int(payload.get("ref_radius", 2)))
    rotation = float(payload.get("rotation", _scan_rotation(tree)))
    flip = bool(payload.get("flip", False))

    def _build_window(field):
        if not is_current(tree, "_strain_run_gen", gen):
            return   # superseded by a strain_close or a newer strain_open
        from spyde.actions.commit import navigation_extent
        scan_axes = navigation_extent(getattr(tree, "root", None), field.nav_shape)
        # The window shows the SCAN frame from its first paint.
        shown = rotate_strain_basis(field, rotation, flip=flip)
        fig, fig_id, html, p = build_strain_figure(shown, component="exx",
                                                   axes=scan_axes)
        wid = session.next_window_id()
        from spyde.actions.figure_window import emit_figure
        emit_figure(wid, fig, "Strain (εxx)", registered=(fig_id, html),
                    strain_components=list(_COMPONENTS))
        src_dp = next(iter(getattr(tree, "signal_plots", [])), None)
        ctrl = StrainController(vecs, p, window_id=wid, component="exx",
                                ref_yx=ref_yx, session=session,
                                src_tree=tree, src_dp_plot=src_dp,
                                match_radius_px=float(payload.get("match_radius_px", 6.0)),
                                min_matches=min_matches, ref_radius=ref_radius,
                                rotation=rotation, flip=flip)
        ctrl.set_raw_field(field)
        ctrl.caret_window_id = payload.get("window_id")
        ctrl.attach()
        tree._strain_controller = ctrl
        ctrl._emit_histogram()          # arm the dock's contrast handles
        ctrl.emit_basis(sources=True)   # the caret's rotation + DPC picker
        emit_status("Strain field ready.")

    if getattr(session, "_dispatch_to_main", None) is not None:
        emit_status("Computing strain field…")
    from spyde.actions.lifecycle import supersede
    handle = supersede(getattr(tree, "_strain_run_handle", None), tree)
    tree._strain_run_handle = handle

    def _finished(field):
        handle.retire()
        if not handle.stopped:
            _build_window(field)

    run_on_worker(
        session, lambda: compute_strain_field(vecs, ref_yx, min_matches=min_matches,
                                              ref_radius=ref_radius),
        name="strain-run", on_done=_finished,
        on_error=lambda e: emit_error(f"Strain mapping failed: {e}"),
    )


def _scan_rotation(tree) -> float:
    """The scan rotation a file records (pyxem's
    ``Acquisition_instrument.TEM.scan_rotation``), else 0 — the caret's
    starting angle, always overridable."""
    root = getattr(tree, "root", None)
    try:
        value = root.metadata.get_item("Acquisition_instrument.TEM.scan_rotation", None)
        return float(value) if value is not None else 0.0
    except Exception:
        return 0.0


def _has_basis(result) -> bool:
    return (getattr(result, "rotation", None) is not None
            and hasattr(result, "flip"))


def _title_of(tree) -> str:
    try:
        return str(tree.root.metadata.General.title) or "untitled"
    except Exception:
        return "untitled"


def strain_set_rotation(session, plot, payload) -> None:
    """Rotation / flip caret: express the field in the scan's x/y.

    ``list_dpc`` asks for the DPC results in the session (answered with a
    ``strain_rotation`` message carrying ``dpc_sources``); ``from_dpc`` — an
    index into that list — takes that run's angle and handedness, and the
    same message tells the caret what the map is now drawn with."""
    from de_shell.ipc import emit_status
    from spyde.backend.error_details import emit_error
    ctrl = _ctrl_for(session, plot, payload)
    if ctrl is None:
        return
    if payload.get("window_id") is not None:
        ctrl.caret_window_id = payload.get("window_id")
    if payload.get("list_dpc"):
        ctrl.emit_basis(sources=True)
        return
    if payload.get("from_dpc") is not None and payload.get("from_dpc") is not False:
        found = ctrl.rotation_from_dpc(payload.get("from_dpc"))
        if found is None:
            emit_error("Strain: no DPC result to take the rotation from — run DPC "
                       "on this scan first.")
            ctrl.emit_basis(sources=True)
            return
        rotation, flip = found
        ctrl.set_rotation(rotation, flip)
        emit_status(f"Strain basis from DPC: {rotation:.1f}°"
                    f"{', x/y flipped' if flip else ''}.")
        ctrl.emit_basis(sources=True)
        return
    ctrl.set_rotation(payload.get("rotation"), payload.get("flip"))


def strain_set_component(session, plot, payload) -> None:
    """Component toggle (εxx / εyy / εxy / ω) → swap the shown map in place."""
    ctrl = _ctrl_for(session, plot, payload)
    if ctrl is not None:
        ctrl.set_component(str(payload.get("component", "exx")))


def strain_set_method(session, plot, payload) -> None:
    """Reference-method caret: 'region' (relative, crosshair pixel) or 'cif'
    (absolute, from a crystal's ideal spacings; needs payload['cif_path'])."""
    ctrl = _ctrl_for(session, plot, payload)
    if ctrl is None:
        return
    method = str(payload.get("method", "region"))
    if method == "cif":
        cif_path = payload.get("cif_path")
        if not cif_path:
            return                                  # CIF chosen but no file yet
        try:
            from spyde.crystal_phase import phase_from_cif
            ctrl.set_cif_reference(phase_from_cif(cif_path))
        except Exception as e:
            from spyde.backend.error_details import emit_error
            emit_error(f"Strain CIF reference failed: {e}")
    else:
        ry, rx = ctrl.ref_yx
        ctrl.set_reference(ry, rx)                  # region (relative) mode


def strain_set_match_radius(session, plot, payload) -> None:
    """Match-radius slider: how far (px) a frame peak can be from a reference spot
    to count as matched (drives the displacement arrows)."""
    ctrl = _ctrl_for(session, plot, payload)
    if ctrl is not None:
        ctrl.set_match_radius(float(payload.get("match_radius_px", 6.0)))


def strain_set_fit(session, plot, payload) -> None:
    """Fit knobs (re-fit): ``min_matches`` (the well-posed gate — an affine fit
    needs redundancy, not just solvability) and ``ref_radius`` (reference pooled
    over a (2r+1)² region; 0 = single pixel)."""
    ctrl = _ctrl_for(session, plot, payload)
    if ctrl is not None:
        ctrl.set_fit(min_matches=payload.get("min_matches"),
                     ref_radius=payload.get("ref_radius"))


def strain_commit(session, plot, payload) -> None:
    """Submit: freeze the current strain field as a new SignalTree."""
    ctrl = _ctrl_for(session, plot, payload)
    if ctrl is None:
        from spyde.backend.error_details import emit_error
        emit_error("No live strain field to submit.")
        return
    ctrl.commit()


def strain_set_overlay(session, plot, payload) -> None:
    """Show/hide the reference-spot selection + displacement overlay on the source
    DP (fired by the renderer when the Strain caret opens/closes)."""
    ctrl = _ctrl_for(session, plot, payload)
    if ctrl is None:
        return
    visible = bool(payload.get("visible", True))
    for part in (ctrl.overlay, ctrl.axes_glyph):
        if part is None:
            continue
        try:
            part.set_visible(visible)
        except Exception as e:
            log.debug("strain set_overlay failed: %s", e)


def strain_close(session, plot, payload) -> None:
    """Toggle the action OFF: remove EVERYTHING strain_open added — the strain-map
    window, the selection overlay, the nav hooks. The source DP/navigator stay."""
    # Bump the tree's run-generation FIRST, unconditionally — this invalidates
    # any strain_open still in flight (its compute thread hasn't finished, so
    # tree._strain_controller doesn't exist yet and _ctrl_for below finds
    # nothing to remove). Without this, React StrictMode's synchronous
    # mount→cleanup→remount race (strain_open, strain_close, strain_open, all
    # before either worker thread lands) let BOTH strain_open calls build a
    # live controller — two reference crosshairs, two overlays, two windows.
    tree = getattr(plot, "signal_tree", None)
    if tree is None:
        for cand in getattr(session, "signal_trees", []):
            if getattr(cand, "_strain_controller", None) is not None:
                tree = cand
                break
    if tree is not None:
        bump_generation(tree, "_strain_run_gen")
    ctrl = _ctrl_for(session, plot, payload)
    if ctrl is not None:
        ctrl.remove()
