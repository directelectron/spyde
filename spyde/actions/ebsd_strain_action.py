"""EBSD Strain — HR-EBSD strain of a recorded scan against a reference area.

The caret's stages, prefix ``ebsd_strain``:

    open    a purple reference rectangle on the navigator (an integrating
            selector, so its linked "EBSD Strain Reference" window shows the
            area's mean pattern) and a pattern-center cross on that window and
            on the live pattern
    tune    the reference's size and the fit's settings; the cross follows
            the pattern-center drift when it is on
    run     sum the area's frames into a reference (de-ebsd's
            ``StrainReference``) and fit every point against it on a worker,
            in a new EBSD Strain tree whose εxx map fills in as the chunks
            land; once the fit is done the tree gets every component. Like
            Find Vectors, a run is the result: there is no live preview to
            commit, and each run opens its own tree.

The compute is :mod:`spyde.actions.ebsd_strain_compute`. Without an EBSD
orientation map on the tree every point is fitted unseeded, which holds a
fraction of a degree of lattice turn (enough for a single crystal); with one,
each point is seeded from its orientation and only the reference's grain is
fitted.
"""
from __future__ import annotations

import logging

import numpy as np

from de_shell.actions.wizard import WizardController
from de_shell.ipc import emit, emit_status
from spyde.backend.error_details import emit_error, error_details
from spyde.actions.context import src_plot_tree as _src_plot_tree

log = logging.getLogger(__name__)

DEFAULTS: dict = {
    # The reference area's side in scan points: 5 x 5 is the 25 points'
    # electrons de-ebsd found a reference needs to keep outliers away.
    "reference_size": 5,
    "fixed_pattern": True,
    "center_drift": True,
    # The screen's pixel pitch at the frames' resolution, binning included
    # (12 um for a DE camera's 2048 x 2048 frames binned 2x). 0: not known,
    # which turns the pattern-center drift off.
    "screen_pixel_um": 0.0,
    "fit_side": 1024,
    "grain_deg": 1.5,
}
FIT_SIDES = (256, 512, 1024)
#: The reference rectangle and the pattern-center cross: Autopilot's purple.
REFERENCE_COLOR = "#c678dd"
STRAIN_UNITS = "%"
#: The geometry the caret shows and edits, written to the scan's metadata (the
#: same fields EBSD indexing and the phase viewer read): what the data records
#: is filled in on open, so these have no defaults of their own.
GEOMETRY_FIELDS = ("pc_x", "pc_y", "pc_z", "sample_tilt")


class EbsdStrainWizard(WizardController):
    key = "ebsd_strain"

    parameters = {
        "reference_size": {"name": "Reference area (points)", "type": "int",
                           "default": DEFAULTS["reference_size"], "min": 1, "max": 16},
        "fixed_pattern": {"name": "Divide out the camera's fixed pattern", "type": "bool",
                          "default": DEFAULTS["fixed_pattern"]},
        "center_drift": {"name": "Pattern center follows the beam", "type": "bool",
                         "default": DEFAULTS["center_drift"]},
        "screen_pixel_um": {"name": "Screen pixel (um)", "type": "float",
                            "default": DEFAULTS["screen_pixel_um"], "min": 0.0,
                            "max": 1000.0, "step": 0.5},
        "fit_side": {"name": "Fit size (px)", "type": "enum",
                     "default": DEFAULTS["fit_side"], "choices": list(FIT_SIDES)},
        "grain_deg": {"name": "Grain tolerance (deg)", "type": "float",
                      "default": DEFAULTS["grain_deg"], "min": 0.1, "max": 5.0,
                      "step": 0.1},
    }

    def __init__(self, session, tree, src_plot, params: dict):
        super().__init__(session, tree)
        self.src_plot = src_plot
        self.params = {**DEFAULTS, **params}
        self.signal = tree.root
        ny, nx = _nav_shape(self.signal)
        self.nav_shape = (ny, nx)
        self.frame_shape = tuple(int(axis.size) for axis in
                                 self.signal.axes_manager.signal_axes)[::-1]
        self.reference_selector = None
        self.reference_plot = None
        self.overlays: list = []
        self.result_tree = None

    # ── geometry ──
    def geometry(self):
        """The microscope as the metadata records it, with the screen and the
        scan step only when the pattern center is to follow the beam."""
        from de_ebsd.pipeline.ebsd.microscope import read_setup
        from spyde.actions.ebsd_strain_compute import Geometry

        setup = read_setup(self.signal).values
        pixel = float(self.params["screen_pixel_um"])
        step = _step_um(self.signal)
        drifts = bool(self.params["center_drift"]) and pixel > 0 and step
        rows, columns = self.frame_shape
        return Geometry(
            (setup["pc_x"], setup["pc_y"], setup["pc_z"]),
            sample_tilt=setup["sample_tilt"], detector_tilt=setup["detector_tilt"],
            azimuthal=setup["azimuthal"], twist=setup["twist"],
            screen_um=(columns * pixel, rows * pixel) if drifts else None,
            step_um=step if drifts else None)

    def emit_setup(self, refused=()) -> None:
        """Tell the caret the geometry the scan records, and its scan step;
        *refused* names the fields of its last edit that were not written."""
        from de_ebsd.pipeline.ebsd.microscope import read_setup

        values = read_setup(self.signal).values
        emit({"type": "ebsd_strain_setup", "window_id": self.src_plot.window_id,
              **{key: float(values[key]) for key in GEOMETRY_FIELDS},
              "step_um": _step_um(self.signal), "refused": list(refused)})

    def set_geometry(self, payload: dict) -> None:
        """Write the geometry fields the caret edited to the scan's metadata.

        The caret sends only the fields edited in it, so a value changed
        elsewhere since (Plot Control's pattern-center row, EBSD refinement)
        is not put back. The pattern center is written as Plot Control writes
        it, on every node of the scan and refused when indexing cannot use it;
        both the dock and the caret are then told what was recorded."""
        from de_ebsd.pipeline.ebsd.microscope import microscope_of, write_field
        from spyde.actions import pattern_center

        edited = {key: float(payload[key]) for key in GEOMETRY_FIELDS if key in payload}
        if not edited:
            return
        refused = [key for key, value in edited.items()
                   if key in pattern_center.FIELDS and not pattern_center.valid(key, value)]
        if refused:
            emit_error(pattern_center.REFUSED)
        center = {key: value for key, value in edited.items()
                  if key in pattern_center.FIELDS and key not in refused}
        if center:
            pattern_center.write_tree(self.tree, center)
        if "sample_tilt" in edited:
            write_field(self.signal, microscope_of(self.signal), "sample_tilt",
                        edited["sample_tilt"])
        emit_axes = getattr(self.session, "_emit_axes", None)
        if emit_axes is not None:
            emit_axes(self.tree)
        self.emit_setup(refused)

    def reference_points(self) -> np.ndarray:
        """``(N, 2)`` (row, column) of the scan points the reference rectangle
        covers."""
        selector = self.reference_selector
        if selector is None:
            size = int(self.params["reference_size"])
            rows, columns = np.mgrid[0:size, 0:size]
            return np.stack([rows.ravel(), columns.ravel()], axis=1)
        # The rectangle reports (x, y) pairs: column then row.
        pairs = np.atleast_2d(selector._get_selected_indices())
        return np.unique(pairs[:, ::-1], axis=0)

    # ── the reference rectangle and the pattern-center crosses ──
    def attach(self) -> None:
        tree = self.tree
        manager = getattr(tree, "navigator_plot_manager", None)
        nav_window = next(iter(manager.plot_windows), None) if manager is not None else None
        if nav_window is None:
            log.debug("EBSD strain: no navigator to put the reference on")
        else:
            window = manager.add_navigation_selector_and_signal_plot(
                nav_window, color=REFERENCE_COLOR)
            self.reference_plot = getattr(window, "current_plot_item", None)
            self.reference_selector = manager.navigation_selectors[nav_window][-1]
            self.reference_selector.set_integrating(True)
            # The top-left corner, where Autopilot starts its reference point:
            # away from the middle, where a scan usually centers its feature.
            widget = getattr(self.reference_selector._rect_selector, "_widget", None)
            if widget is not None:
                widget.x, widget.y = 0.0, 0.0
            self.set_reference_size(int(self.params["reference_size"]))
            _rename_window(self.reference_plot, "EBSD Strain Reference")
        self._attach_centers()
        # The patterns already painted before the crosses existed.
        self.refresh_centers()

    def set_reference_size(self, size: int) -> None:
        """Make the reference rectangle *size* x *size* points, keeping its
        corner where it is."""
        size = int(np.clip(size, 1, 16))
        self.params["reference_size"] = size
        widget = getattr(getattr(self.reference_selector, "_rect_selector", None), "_widget", None)
        if widget is None:
            return
        try:
            widget.w = float(size)
            widget.h = float(size)
        except Exception as e:
            log.debug("resizing the EBSD strain reference failed: %s", e)
        self.reference_selector.delayed_update_data(force=True)

    def _attach_centers(self) -> None:
        """A cross where the pattern center is: on the live pattern at the
        navigator's point, and on the reference window at the area's middle."""
        from spyde.drawing.overlay_node import NavigationPosition

        style = {"edgecolors": REFERENCE_COLOR, "linewidths": 1.5}
        wizard = self
        targets = [(self.src_plot, "ebsd_strain_center", None)]
        if self.reference_plot is not None:
            targets.append((self.reference_plot, "ebsd_strain_reference_center", "reference"))
        for plot, name, which in targets:
            def center_cross(position, which=which):
                return {"center": wizard.cross(position, which)}
            node = self.tree.add_overlay(
                self.signal, center_cross, name=name, source=False,
                groups={"center": ("lines", style)},
                iterating={"position": NavigationPosition()},
                target_plot=plot)
            self.overlays.append(node)

    def cross(self, position, which=None) -> np.ndarray:
        """``(2, 2, 2)`` the two arms of the cross at the pattern center, in
        image pixels: at the scan point *position*, or at the reference
        area's middle."""
        from spyde.actions import pattern_center
        from spyde.actions.ebsd_strain_compute import center_plane

        if which == "reference":
            row, column = self.reference_points().mean(0)
        else:
            row, column = (tuple(position) + (0, 0))[:2]
        center = center_plane(self.geometry(), self.nav_shape, [row], [column])[0]
        return pattern_center.cross(center[0], center[1], self.frame_shape)

    def refresh_centers(self) -> None:
        from spyde.drawing.overlays import refresh_overlays_for
        refresh_overlays_for(self.tree)

    # ── run ──
    def orientations(self):
        """Each point's orientation matrix and phase, and the reference's
        point-group operators, orientation and phase, from the tree's EBSD
        orientation map; all None without one."""
        orientation_map = getattr(self.tree, "orientation_map", None)
        if orientation_map is None:
            return None, None, None, None, None
        from orix.quaternion import Rotation
        from spyde.signals.orientation_map import orix_phase_from_dict

        ny, nx = self.nav_shape
        quats = np.asarray(orientation_map.quats)[..., 0, :].reshape(-1, 4)
        rotations = Rotation(quats).to_matrix().reshape(ny, nx, 3, 3)
        phases = np.asarray(orientation_map.phase_idx)[..., 0]
        reference = self.reference_points()
        # The middle of the area: one indexed orientation, not an average of
        # several that differ by their noise.
        middle = tuple(np.round(reference.mean(0)).astype(int))
        reference_phase = int(phases[middle])
        phase = orix_phase_from_dict(orientation_map.phases[reference_phase])
        symmetry = phase.point_group.to_matrix()
        return rotations, phases, symmetry, rotations[middle], reference_phase

    def run(self) -> None:
        """Build the reference and fit the scan on a worker, in a new EBSD
        Strain tree whose εxx map fills in as it goes.

        A run belongs to the scan, not to the caret: closing the caret leaves
        it running. Closing the scan or the result window stops it, and so
        does a second Run, from this caret or one opened since; a stopped or
        failed run closes its tree, since a partial map with zeros where
        nothing was fitted is not a result."""
        from spyde.actions.lifecycle import run_on_worker

        self._cancel()
        params = dict(self.params)
        geometry = self.geometry()
        points = self.reference_points()
        rotations, phases, symmetry, reference_rotation, reference_phase = self.orientations()
        result_tree = self._open_result_window()
        stopped = [False]
        self.tree._ebsd_strain_run = stopped
        trees = (self.tree, result_tree)
        for tree in trees:
            tree.register_cancel(flag=stopped)

        def work():
            from spyde.actions import ebsd_strain_compute as compute
            from spyde.actions.ebsd_action import _compute_nav_chunks, _lazy_scan

            # The scan as EBSD indexing reads it: lazy, chunked over the scan,
            # whole patterns; a chunk of patterns in memory at a time.
            scan = _lazy_scan(self.signal)
            pattern = None
            if params["fixed_pattern"]:
                emit_status("EBSD strain: the camera's fixed pattern…")
                pattern = compute.fixed_pattern_from_scan(scan, self.nav_shape, exclude=points)
            if stopped[0]:
                return None
            emit_status(f"EBSD strain: the reference from {len(points)} points…")
            reference = compute.build_reference(
                compute.reference_sum(scan, points, pattern), geometry, self.nav_shape,
                points, rotation=reference_rotation, symmetry=symmetry,
                phase=reference_phase, most=int(params["fit_side"]))
            if stopped[0]:
                return None
            maps = compute.StrainMaps.empty(self.nav_shape)

            def landed(chunk, nav_slice):
                maps.place(chunk, nav_slice)
                if not stopped[0]:
                    self._paint(result_tree, maps)

            graph = compute.strain_graph(
                scan, reference, geometry, self.nav_shape, pattern=pattern,
                rotations=rotations, phases=phases, grain_deg=params["grain_deg"])
            if _compute_nav_chunks(graph, stopped, on_chunk=landed,
                                   label="fitting strain") is None:
                return None
            return maps

        def end(maps, error=None):
            """On the main thread, whichever way the run ended."""
            from spyde.actions.lifecycle import unlock_tree

            for tree in trees:
                tree.unregister_cancel(flag=stopped)
            # A run stopped by a second Run says nothing: the caret now
            # reports the new one.
            latest = getattr(self.tree, "_ebsd_strain_run", None) is stopped
            if latest:
                self.tree._ebsd_strain_run = None
            # The tree refuses new nodes while it is locked, so it is unlocked
            # before the components are added to it.
            unlock_tree(result_tree)
            if maps is None or stopped[0] or getattr(result_tree, "_spyde_closed", False):
                self._close_result(result_tree)
                if error is not None:
                    emit_error(f"EBSD strain failed: {error}")
                if latest:
                    emit({"type": "ebsd_strain_stopped", "window_id": self.src_plot.window_id,
                          "error": None if error is None else str(error),
                          "details": None if error is None else error_details(error)})
                return
            try:
                self._finish(result_tree, maps)
            except Exception as e:
                log.exception("filling the EBSD strain tree failed")
                self._close_result(result_tree)
                emit_error(f"EBSD strain failed: {e}")
                if latest:
                    emit({"type": "ebsd_strain_stopped", "window_id": self.src_plot.window_id,
                          "error": str(e), "details": error_details(e)})
                return
            fitted = int(np.isfinite(maps.score).sum())
            emit_status(f"EBSD strain: {fitted} of {maps.score.size} points fitted "
                        f"(mean score {np.nanmean(maps.score):.3f})")
            emit({"type": "ebsd_strain_done", "window_id": self.src_plot.window_id,
                  "fitted": fitted})

        def failed(error):
            # Runs on the worker thread; the tree is closed on the main one.
            dispatch = getattr(self.session, "_dispatch_to_main", None)
            dispatch(lambda: end(None, error)) if dispatch is not None else end(None, error)

        run_on_worker(self.session, work, name="ebsd-strain-run", on_done=end,
                      on_error=failed)

    def _close_result(self, result_tree) -> None:
        """Close a run's tree that holds no result, if it is still open."""
        if self.result_tree is result_tree:
            self.result_tree = None
        if getattr(result_tree, "_spyde_closed", False):
            return
        try:
            self.session._close_tree(result_tree)
        except Exception as e:
            log.debug("closing the stopped EBSD strain tree failed: %s", e)

    def _open_result_window(self):
        """The run's EBSD Strain tree, opened before the fit with a blank εxx
        map on the scan's calibration, locked until the fit is done."""
        import hyperspy.api as hs
        from spyde.actions.commit import copy_navigation_calibration, open_result_tree

        base = self.signal.metadata.get_item("General.title", "EBSD")
        blank = hs.signals.Signal2D(np.zeros(self.nav_shape, np.float32))
        copy_navigation_calibration(self.signal, blank)
        self.result_tree = open_result_tree(
            self.session, title=f"{base} — EBSD Strain", signal=blank,
            provenance={"action": "EBSD Strain", "source_title": base,
                        "reference_points": self.reference_points().tolist(),
                        "params": dict(self.params)},
            filling="EBSD Strain")
        return self.result_tree

    def _paint(self, result_tree, maps) -> None:
        """Push the εxx map (NaN where not fitted yet) to the result window,
        on the main thread."""
        from spyde.actions.lifecycle import paint_signal_plots

        frame = np.array(maps.strain[..., 0, 0] * 100.0, np.float32)

        def paint():
            paint_signal_plots(result_tree, frame)

        dispatch = getattr(self.session, "_dispatch_to_main", None)
        dispatch(paint) if dispatch is not None else paint()

    def _cancel(self) -> None:
        """Stop the scan's run in flight, whichever caret started it; its own
        ending closes its tree."""
        stopped = getattr(self.tree, "_ebsd_strain_run", None)
        if stopped is not None:
            stopped[0] = True
            self.tree._ebsd_strain_run = None

    def _finish(self, result_tree, maps) -> None:
        """Every component into the run's tree: εxx as its root, the others,
        the rotation and the score as nodes and chips."""
        from spyde.actions.commit import finish_result_tree

        maps = maps.maps()
        labels = {name: f"ε{name}" for name in ("xx", "yy", "zz", "xy", "xz", "yz")}
        views = [(labels[name], maps[name] * 100.0) for name in labels if name != "xx"]
        views += [("ε effective", maps["effective"] * 100.0),
                  ("rotation", maps["rotation"]), ("score", maps["score"])]
        units = {label: f"{label} ({STRAIN_UNITS})" for label in labels.values()}
        units.update({"ε effective": f"ε effective ({STRAIN_UNITS})",
                      "rotation": "rotation (°)", "score": "score"})
        finish_result_tree(
            self.session, result_tree, primary=maps["xx"] * 100.0, primary_label="εxx",
            views=views, levels=None, signed=set(labels.values()), cmap="RdBu_r",
            source_signal=self.signal, value_units=units)

    # ── teardown ──
    def remove(self) -> None:
        if self._closed:
            return
        self._closed = True
        for node in self.overlays:
            try:
                self.tree.remove_overlay(node)
            except Exception as e:
                log.debug("removing an EBSD strain overlay failed: %s", e)
        self.overlays = []
        selector = self.reference_selector
        if selector is not None:
            try:
                manager = self.tree.navigator_plot_manager
                manager.remove_navigation_selector(selector)
            except Exception as e:
                log.debug("removing the EBSD strain reference failed: %s", e)
        self.reference_selector = None
        if getattr(self.tree, "_ebsd_strain", None) is self:
            self.tree._ebsd_strain = None


def _nav_shape(signal) -> tuple[int, int]:
    nav = signal.axes_manager.navigation_shape        # (x, y) in hyperspy order
    return (int(nav[1]), int(nav[0]))


def _step_um(signal) -> float | None:
    """The scan step in micrometers, from the navigation axes' calibration;
    None when it is not a length."""
    axis = signal.axes_manager.navigation_axes[0]
    scale = abs(float(axis.scale))
    per_um = {"um": 1.0, "µm": 1.0, "μm": 1.0, "nm": 1e-3, "mm": 1e3, "m": 1e6}
    units = str(getattr(axis, "units", "") or "").strip()
    return scale * per_um[units] if units in per_um else None


def _rename_window(plot, title: str) -> None:
    fig_id = getattr(plot, "fig_id", None)
    html = getattr(plot, "_figure_html", None)
    if plot is None or fig_id is None or html is None:
        return
    emit({"type": "figure", "fig_id": fig_id, "window_id": plot.window_id,
          "html": html, "title": title, "is_navigator": False})


def _wizard(session, plot):
    src, tree = _src_plot_tree(session, plot)
    wizard = getattr(tree, "_ebsd_strain", None) if tree is not None else None
    return src, tree, wizard


def ebsd_strain(ctx, action_name: str = "EBSD Strain", **params) -> None:
    """The toolbar button: the caret is the action."""


def ebsd_strain_open(session, plot, payload) -> None:
    src, tree, wizard = _wizard(session, plot)
    if src is None or tree is None:
        emit_error("EBSD Strain: no active dataset")
        return
    if wizard is not None and not wizard._closed:
        return
    if len(tree.root.axes_manager.navigation_shape) != 2:
        emit_error("EBSD Strain needs a 2-D scan")
        return
    from de_ebsd.index import _kernels
    if not _kernels.available("cuda"):
        emit_error("EBSD Strain needs a CUDA GPU with CuPy: the fit against "
                   "the reference runs on its fused kernel")
        return
    params = {key: payload[key] for key in DEFAULTS if key in payload}
    wizard = EbsdStrainWizard(session, tree, src, params)
    wizard.guard()
    tree._ebsd_strain = wizard
    wizard.attach()
    wizard.emit_setup()
    emit_status("EBSD strain: drag the purple rectangle onto a strain-free area, then Run")


def ebsd_strain_tune(session, plot, payload) -> None:
    _, _, wizard = _wizard(session, plot)
    if wizard is None:
        return
    for key in DEFAULTS:
        if key in payload:
            wizard.params[key] = type(DEFAULTS[key])(payload[key])
    if "reference_size" in payload:
        wizard.set_reference_size(int(payload["reference_size"]))
    wizard.set_geometry(payload)
    wizard.refresh_centers()


def ebsd_strain_run(session, plot, payload) -> None:
    _, _, wizard = _wizard(session, plot)
    if wizard is None:
        emit_error("EBSD Strain: open the caret first")
        return
    ebsd_strain_tune(session, plot, payload)
    wizard.run()


def ebsd_strain_close(session, plot, payload=None) -> None:
    _, _, wizard = _wizard(session, plot)
    if wizard is not None:
        wizard.cancel_inflight()
        wizard.remove()
