"""
phase_viewer.py — the phase viewer: a phase's master pattern, unit cell and
detector pattern, and the microscope set-up they are simulated in.

Clicking a phase in the Composition dock pops this out beside the sidebar.
It is part of the phase's set-up, not a dataset, so it is never a window:
the figure is sent tagged ``host: "phase"`` and the renderer shows it in the
pop-out, with the set-up form (``phase_setup`` messages) under it.

The three panes share one crystal orientation:

* **master pattern** — the phase's band sphere in the crystal frame, with
  the detector's footprint on it. The footprint belongs to the microscope
  (a ``"world"`` patch), so it stays put while a drag turns the crystal;
* **unit cell** — the atoms and edges of the cell, turning with it;
* **detector** — what the screen records at that orientation, with the
  kinematic spots on it on a TEM, the strongest labelled with their indices
  (:mod:`spyde.actions.diffraction_spots`).

The 3-D panes are drawn in the DETECTOR frame, looking straight at the
screen with its own "up", so the front of the sphere reads like the screen
does whatever the detector's angles are; the crystal's orientation is kept
in the sample frame and carried into the detector frame for display.

Dragging either 3-D pane turns the crystal in both and repaints the
detector. The panes turn in the renderer at its own frame rate; the detector
is simulated off the main thread and latest-wins
(:meth:`PhaseViewer.request_paint`), so however fast the pointer moves, the
detector is never more than one simulation behind it.

The pop-out opens on a coarse band sphere and fills in finer ones
(:func:`sphere_levels`), so the panes can be turned well before the
full-resolution sphere is simulated.

The master pattern is either the kinematic bands
(:func:`de_ebsd.pipeline.ebsd.bands.band_intensity`, the profile the EBSD wizard's
dictionary uses) or a full dynamical simulation from de_ebsd when it is
installed; both are sampled at the same directions, so switching changes
the intensities and never the geometry.

Which microscope is read off the signal, not chosen. The set-up's numbers
are read from, and written back to, the signal's metadata
(:mod:`de_ebsd.pipeline.ebsd.microscope`), so the indexing wizards see them too. On an
EBSD scan the pattern centre can instead be solved from the scan's own
patterns (:mod:`de_ebsd.pipeline.ebsd.calibrate`).
"""
from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass

import numpy as np

from de_shell.ipc import emit, emit_progress, emit_status
from spyde.backend.error_details import emit_error
from spyde.actions.composition import _sample, phase_label
from spyde.actions.diffraction_spots import (
    choose_labels, indexed_reflections, indexed_spots, miller_label,
)
from spyde.actions.lifecycle import run_on_worker
from spyde.drawing.selectors.base_selector import event_handler_fn

log = logging.getLogger(__name__)

#: The band sphere's image, longitude × latitude, and the mesh it is wrapped
#: on. The image carries the detail, so the mesh can stay coarse.
SPHERE_TEXTURE = (512, 1024)
SPHERE_MESH = (49, 97)
#: The rows of the coarsest band sphere, the one the pop-out opens on. Each
#: finer level doubles both sides up to :data:`SPHERE_TEXTURE`, so the first
#: costs a sixty-fourth of the last.
SPHERE_FIRST_ROWS = 64
#: A band adds nothing visible further than this many half-widths from its
#: centre (exp(−½·7²) ≈ 2·10⁻¹¹), so one that never comes this close to the
#: detector is left out of the detector's sum.
BAND_REACH = 7.0
#: The detector preview's longer side, in pixels. A drag repaints it every
#: frame, so it is sized for speed, not for the detector's full resolution.
PREVIEW_PIXELS = 160
#: Three square panes. A figure that is not a window is never resized, so the
#: pop-out hosts it at exactly this size.
FIGURE_SIZE = (744, 248)
#: The full simulation's Lambert half-width and shortest d-spacing (nm).
FULL_NPX = 150
FULL_DMIN = 0.1

#: Looks along the detector frame's +z, with its +y up and +x to the right.
CAMERA = dict(azimuth=0.0, elevation=90.0)

DETECTOR_COLOUR = "#f38ba8"
SPOT_COLOUR = "#f9e2af"
LABEL_OUTLINE = "#11111b"


def full_simulation_available() -> bool:
    """Whether de_ebsd, which computes the dynamical master pattern, is installed."""
    return importlib.util.find_spec("de_ebsd") is not None


def preview_shape(signal, microscope: str) -> tuple[int, int]:
    """``(rows, cols)`` of the detector preview: in SEM the signal's frame
    shape scaled to :data:`PREVIEW_PIXELS` on its longer side, so the aspect
    (which the pattern centre is measured against) is right; in TEM square."""
    rows = cols = PREVIEW_PIXELS
    if microscope == "SEM":
        try:
            axes = signal.axes_manager.signal_axes
            if len(axes) == 2:
                rows, cols = int(axes[1].size), int(axes[0].size)
        except Exception as e:
            log.debug("reading the detector shape failed: %s", e)
    scale = PREVIEW_PIXELS / max(rows, cols)
    return max(8, round(rows * scale)), max(8, round(cols * scale))


def sphere_levels() -> list[tuple[int, int]]:
    """The band sphere's resolutions, coarsest first, ending at
    :data:`SPHERE_TEXTURE`."""
    rows, cols = SPHERE_TEXTURE
    levels = [(rows, cols)]
    while rows // 2 >= SPHERE_FIRST_ROWS:
        rows, cols = rows // 2, cols // 2
        levels.insert(0, (rows, cols))
    return levels


def bands_near(reflectors, rays: np.ndarray):
    """The reflectors whose bands can reach any of the unit *rays*.

    The rays lie in a cone about their mean direction. A band is centred on
    the great circle normal to its plane normal, so it misses the cone when
    that circle is further from the axis than the cone's half-angle plus
    :data:`BAND_REACH` half-widths. A TEM detector sees a few degrees of the
    sphere and keeps a handful of bands; an EBSD screen keeps most.
    """
    from de_ebsd.pipeline.ebsd.bands import Reflectors

    axis = rays.mean(axis=0)
    axis /= np.linalg.norm(axis)
    half_angle = float(np.arccos(np.clip((rays @ axis).min(), -1.0, 1.0)))
    from_circle = np.abs(np.arcsin(np.clip(reflectors.normals @ axis, -1.0, 1.0)))
    nearest = np.sin(np.clip(from_circle - half_angle, 0.0, None))
    keep = nearest <= BAND_REACH * reflectors.widths
    if keep.all():
        return reflectors
    return Reflectors(reflectors.normals[keep], reflectors.weights[keep],
                      reflectors.widths[keep])


def spot_radii(weights: np.ndarray) -> np.ndarray:
    """A spot's drawn radius in screen pixels: its area grows with its weight."""
    return 1.0 + 3.0 * np.sqrt(weights)


def _grey_rgb(image: np.ndarray) -> np.ndarray:
    """A float image as an 8-bit grey RGB texture, stretched over its 1–99.5 %
    range so a few very bright zone axes do not wash the bands out."""
    low, high = np.percentile(image, [1.0, 99.5])
    grey = np.clip((image - low) / max(high - low, 1e-12), 0, 1)
    return np.repeat((grey * 255).astype(np.uint8)[..., None], 3, axis=-1)


@dataclass(frozen=True)
class DetectorView:
    """Where the detector sits, replaced whole when the set-up changes so a
    simulation running off the main thread never sees half of an edit."""

    shape: tuple[int, int]
    rays: np.ndarray             # (rows·cols, 3) unit rays, detector frame
    to_sample: np.ndarray        # detector → sample rotation
    corners: np.ndarray          # (4, 3) corner rays, for the sphere's footprint
    extent: tuple                # the screen's gnomonic extent, for the spots
    number: int                  # counts set-up changes


@dataclass
class DetectorFrame:
    """One repaint of the detector pane."""

    pattern: np.ndarray
    spot_pixels: np.ndarray
    spot_radii: np.ndarray
    label_offsets: np.ndarray
    label_texts: list
    title: str
    view: int                    # the DetectorView.number it was made for


class PhaseViewer:
    """One phase's viewer: its figure, its set-up, and the crystal orientation.

    Kept on the sample's tree, one per phase (:func:`_viewers`), so popping
    the phase out again re-shows it as it was left.
    """

    def __init__(self, session, tree, phase: dict, structure, setup):
        self.session = session
        self.tree = tree
        self.phase = phase
        self.structure = structure              # orix Phase, from the CIF
        self.setup = setup
        self.master = "bands"                   # or "full"
        self.full_state = "none"                # computing | ready | error
        self.full_note = ""
        self.solve_state = "none"               # solving | done | error
        self.solve_note = ""
        self.show_spots = setup.microscope == "TEM"
        self.show_labels = True
        self.rotation = np.eye(3)               # crystal → sample
        self._textures: dict = {}               # ("bands", kV) | ("full", key) → image
        self._reflectors: dict = {}             # kV → Reflectors
        self._full_patterns: dict = {}          # (kV, tilt) → de_ebsd MasterPattern
        self._spot_reflections = indexed_reflections(structure)
        self.fill_done = self.fill_total = 0    # band-sphere levels painted / to paint
        self._fill_generation = 0
        self._painting = False                  # a detector simulation is running
        self._paint_again = False               # ...and the crystal moved since
        self._spot_markers = None
        self._label_markers = None
        self._closed = False
        self._registered = None
        self.view = None
        self._geometry()

    # ── compute ──────────────────────────────────────────────────────────────
    @property
    def voltage(self) -> float:
        return float(self.setup["beam_energy"])

    @property
    def shape(self) -> tuple[int, int]:
        return self.view.shape

    @property
    def _to_sample(self) -> np.ndarray:
        return self.view.to_sample

    @property
    def fill_state(self) -> str:
        return "complete" if self.fill_done >= self.fill_total else "filling"

    def reflectors(self, voltage: float | None = None):
        from de_ebsd.pipeline.ebsd.bands import reflectors_from_phase

        voltage = self.voltage if voltage is None else voltage
        if voltage not in self._reflectors:
            self._reflectors[voltage] = reflectors_from_phase(
                self.structure, voltage_kv=voltage)
        return self._reflectors[voltage]

    def _full_key(self):
        return (self.voltage, float(self.setup.values.get("sample_tilt", 70.0)))

    def _texture_key(self):
        if self.master == "full":
            return ("full",) + self._full_key()
        return ("bands", self.voltage)

    def sphere_image(self, shape, key=None) -> np.ndarray:
        """The master pattern over every direction, as a *shape* longitude ×
        latitude image, for *key* (default: the current mode and voltage).

        Slow at full size (~2 s for the bands), so callers on the main thread
        go through :meth:`_fill_sphere`.
        """
        from de_ebsd.pipeline.ebsd.bands import band_sphere, sphere_directions

        key = self._texture_key() if key is None else key
        if key[0] == "full":
            import torch
            directions = torch.as_tensor(sphere_directions(*shape), dtype=torch.float32)
            return self._full_patterns[key[1:]].sample(directions).cpu().numpy()
        return band_sphere(self.reflectors(key[1]), tuple(shape))

    def texture(self) -> np.ndarray:
        """The full-resolution master-pattern image for the current mode and voltage."""
        key = self._texture_key()
        if key not in self._textures:
            self._textures[key] = self.sphere_image(SPHERE_TEXTURE, key)
        return self._textures[key]

    def _geometry(self) -> None:
        from de_ebsd.pipeline.ebsd.microscope import detector_rays, detector_to_sample

        shape = preview_shape(self.tree.root, self.setup.microscope)
        rays = detector_rays(self.setup, shape)
        # The screen's gnomonic extent, for placing spots in pixels.
        gnomonic = rays[..., :2] / rays[..., 2:]
        self.view = DetectorView(
            shape=shape, rays=rays.reshape(-1, 3),
            to_sample=detector_to_sample(self.setup),
            corners=np.array([rays[0, 0], rays[0, -1], rays[-1, -1], rays[-1, 0]]),
            extent=(float(gnomonic[0, 0, 0]), float(gnomonic[0, -1, 0]),
                    float(gnomonic[-1, 0, 1]), float(gnomonic[0, 0, 1])),
            number=0 if self.view is None else self.view.number + 1)

    def displayed(self, rotation=None, view=None) -> np.ndarray:
        """The crystal's rotation in the detector frame the panes are drawn in."""
        rotation = self.rotation if rotation is None else rotation
        return (view or self.view).to_sample.T @ rotation

    def pattern(self, rotation=None, view=None) -> np.ndarray:
        """What the detector records at *rotation* (default: the current one).

        :meth:`displayed` carries crystal directions into the detector frame,
        so a ray ``r`` came from crystal direction ``displayedᵀ r`` — as rows,
        ``r @ displayed``.
        """
        from de_ebsd.pipeline.ebsd.bands import band_intensity

        view = view or self.view
        crystal_rays = view.rays @ self.displayed(rotation, view)
        full_key = self._full_key()
        if self.master == "full" and full_key in self._full_patterns:
            import torch
            image = self._full_patterns[full_key].sample(
                torch.as_tensor(crystal_rays, dtype=torch.float32)).cpu().numpy()
        else:
            image = band_intensity(crystal_rays, bands_near(self.reflectors(), crystal_rays))
        return np.asarray(image, np.float32).reshape(view.shape)

    def spots(self, rotation=None, view=None):
        """``(pixels, weights, hkl)`` of the kinematic spots, or empty arrays;
        the direct beam is first."""
        from de_ebsd.pipeline.ebsd.bands import wavelength

        if not (self.show_spots and self.setup.microscope == "TEM"):
            return np.empty((0, 2)), np.empty(0), np.empty((0, 3), int)
        view = view or self.view
        return indexed_spots(
            self._spot_reflections, self.rotation if rotation is None else rotation,
            view.to_sample, wavelength(self.voltage), view.extent, view.shape)

    def detector_frame(self, rotation=None, view=None) -> DetectorFrame:
        """Everything the detector pane shows at *rotation*: the pattern, the
        spots and their labels, and the Euler angles. Pure computation, so it
        runs off the main thread."""
        from de_ebsd.pipeline.ebsd.bands import matrix_to_euler

        rotation = self.rotation if rotation is None else rotation
        view = view or self.view
        pixels, weights, hkl = self.spots(rotation, view)
        radii = spot_radii(weights)
        labelled = (choose_labels(pixels, weights)
                    if self.show_labels else np.empty(0, int))
        euler = np.degrees(matrix_to_euler(rotation.T))
        return DetectorFrame(
            pattern=self.pattern(rotation, view),
            spot_pixels=pixels, spot_radii=radii,
            # Just above each spot, clear of its disc.
            label_offsets=(pixels[labelled] - np.c_[np.zeros(len(labelled)),
                                                    radii[labelled] + 1.0]),
            label_texts=[miller_label(hkl[i], self._spot_reflections.hexagonal)
                         for i in labelled],
            title="φ1 {:.0f}°  Φ {:.0f}°  φ2 {:.0f}°".format(*euler),
            view=view.number)

    # ── figure ───────────────────────────────────────────────────────────────
    def build_figure(self, texture: np.ndarray, frame: DetectorFrame | None = None) -> None:
        import anyplotlib as apl
        from de_ebsd.pipeline.ebsd.bands import sphere_directions
        from de_ebsd.pipeline.ebsd.unit_cell import ELEMENT_COLOURS, unit_cell

        frame = frame or self.detector_frame()
        self.figure, (sphere_axes, cell_axes, detector_axes) = apl.subplots(
            1, 3, figsize=FIGURE_SIZE)

        mesh = sphere_directions(*SPHERE_MESH)
        self.sphere = sphere_axes.plot_surface(
            mesh[..., 0], mesh[..., 1], mesh[..., 2], bounds=((-1, 1),) * 3,
            zoom=1.3, **CAMERA)
        self.sphere.set_axis_off()
        self.sphere.set_title("Master pattern")
        self.sphere.set_texture(_grey_rgb(texture), shade=True, cull_backfaces=True)
        self.sphere.set_drag_mode("rotate")
        self.sphere.set_rotation(self.displayed())
        self._footprint = self.sphere.add_patch(
            self.view.corners, frame="world", facecolor=DETECTOR_COLOUR, alpha=0.12,
            linewidth=2, name="detector")

        positions, elements, edges = unit_cell(self.structure)
        centre = (edges.reshape(-1, 3).max(0) + edges.reshape(-1, 3).min(0)) / 2
        reach = 1.05 * float(np.linalg.norm(edges.reshape(-1, 3) - centre, axis=1).max())
        self.cell = cell_axes.scatter3d(
            positions[:, 0], positions[:, 1], positions[:, 2],
            colors=[ELEMENT_COLOURS.get(e, "#9e9e9e") for e in elements],
            point_size=6, bounds=tuple((c - reach, c + reach) for c in centre),
            **CAMERA)
        self.cell.set_axis_off()
        self.cell.set_title("Unit cell")
        self.cell.set_drag_mode("rotate")
        self.cell.set_rotation(self.displayed())
        for number, edge in enumerate(edges):
            self.cell.add_patch(edge, closed=False, geodesic=False,
                                edgecolor="#a6adc8", alpha=0, linewidth=1,
                                name=f"edge{number}")

        self.detector = detector_axes.imshow(frame.pattern, cmap="gray")
        self.detector.set_axis_off()
        self._apply_detector(frame)

        # Held on self: the callback registry may keep only a weak reference.
        self._handlers = {
            "sphere": event_handler_fn(lambda event: self._on_turn(event, self.sphere)),
            "cell": event_handler_fn(lambda event: self._on_turn(event, self.cell)),
        }
        self.sphere.add_event_handler(self._handlers["sphere"], "pointer_move", "pointer_up")
        self.cell.add_event_handler(self._handlers["cell"], "pointer_move", "pointer_up")

    def _apply_detector(self, frame: DetectorFrame) -> None:
        """Show *frame*: one push for the pane, however much of it changed."""
        with self.figure.batch():
            self.detector.set_data(frame.pattern)
            pixels, radii = frame.spot_pixels, frame.spot_radii
            if self._spot_markers is None and len(pixels):
                self._spot_markers = self.detector.add_circles(
                    pixels, name="spots", radius=radii, facecolors=SPOT_COLOUR,
                    edgecolors=SPOT_COLOUR, alpha=0.8, linewidths=0.5,
                    size_units="px")
            elif self._spot_markers is not None:
                self._spot_markers.set(offsets=pixels if len(pixels) else np.empty((0, 2)),
                                       radius=radii if len(radii) else 1.0)
            if self._label_markers is None and frame.label_texts:
                self._label_markers = self.detector.add_texts(
                    frame.label_offsets, frame.label_texts, name="spot labels",
                    color=SPOT_COLOUR, fontsize=10, outline_color=LABEL_OUTLINE,
                    outline_width=3.0, horizontalalignment="center",
                    verticalalignment="bottom")
            elif self._label_markers is not None:
                self._label_markers.set(
                    offsets=frame.label_offsets if frame.label_texts else np.empty((0, 2)),
                    texts=frame.label_texts)
            self.detector.set_title(frame.title)

    def request_paint(self) -> None:
        """Repaint the detector at the crystal's current orientation.

        The simulation runs off the main thread. While one is running, further
        requests only mark that the crystal moved; when it lands, one more
        runs at wherever the crystal is by then. A fast drag therefore costs
        one simulation at a time and ends on the orientation it was released
        at, instead of queueing one simulation per pointer move.
        """
        if self._closed:
            return
        if self._painting:
            self._paint_again = True
            return
        self._painting, self._paint_again = True, False
        rotation, view = self.rotation.copy(), self.view

        def painted(frame):
            self._painting = False
            if self._closed:
                return
            if frame.view == self.view.number:
                self._apply_detector(frame)
            else:
                self._paint_again = True        # the detector moved meanwhile
            if self._paint_again:
                self.request_paint()

        def failed(error):
            self._painting = False
            emit_error(f"Could not redraw the detector pattern: {error}")

        run_on_worker(self.session, lambda: self.detector_frame(rotation, view),
                      name="phase-viewer-detector", on_done=painted, on_error=failed)

    def _on_turn(self, event, source) -> None:
        if self._closed or getattr(event, "rotation", None) is None:
            return
        self.rotation = self._to_sample @ source.rotation
        other = self.cell if source is self.sphere else self.sphere
        try:
            other.set_rotation(source.rotation)
        except Exception as e:
            log.debug("turning the other pane failed: %s", e)
        self.request_paint()

    def _apply_geometry(self) -> None:
        """Redraw after a set-up change. The crystal stays put in the sample
        frame, so moving the detector turns it as the detector sees it."""
        self._geometry()
        self.sphere.set_rotation(self.displayed())
        self.cell.set_rotation(self.displayed())
        self._footprint.set(points=self.view.corners)
        self.request_paint()

    def _fill_sphere(self, start: int = 0) -> None:
        """Paint the sphere for the current mode and voltage, coarsest level
        first, each level simulated off the main thread; *start* levels are
        already showing. A full simulation is only resampled, which is quick,
        so it goes straight to full size."""
        key = self._texture_key()
        self._fill_generation += 1
        generation = self._fill_generation
        if key in self._textures:
            self.sphere.set_texture(_grey_rgb(self._textures[key]), shade=True,
                                    cull_backfaces=True)
            self.fill_done = self.fill_total
            return
        levels = sphere_levels() if key[0] == "bands" else [SPHERE_TEXTURE]
        self.fill_done, self.fill_total = start, len(levels)
        self._report_fill()

        def paint_level(index: int) -> None:
            if index >= len(levels):
                return
            shape = levels[index]

            def painted(image):
                if self._closed or generation != self._fill_generation:
                    return
                if tuple(shape) == tuple(SPHERE_TEXTURE):
                    self._textures[key] = image
                self.sphere.set_texture(_grey_rgb(image), shade=True, cull_backfaces=True)
                self.fill_done = index + 1
                self._report_fill()
                paint_level(index + 1)

            run_on_worker(self.session, lambda: self.sphere_image(shape, key),
                          name="phase-viewer-sphere", on_done=painted,
                          on_error=lambda e: emit_error(
                              f"Could not draw the master pattern: {e}"))

        paint_level(start)

    def _report_fill(self) -> None:
        emit_progress(self.fill_done, self.fill_total,
                      f"Simulating {phase_label(self.phase)}")
        self.emit_setup()

    # ── set-up changes ───────────────────────────────────────────────────────
    def set_field(self, key: str, value: float) -> None:
        from de_ebsd.pipeline.ebsd.microscope import write_field

        write_field(self.tree.root, self.setup.microscope, key, value)
        old_key = self._texture_key()
        self.setup.values[key] = float(value)
        self.setup.sources[key] = "metadata"
        self._apply_geometry()
        if self._texture_key() != old_key:
            if self.master == "full" and self._full_key() not in self._full_patterns:
                self.master, self.full_state = "bands", "none"
            self._fill_sphere()

    def set_master(self, master: str) -> None:
        if master == "bands":
            self.master = "bands"
            self._fill_sphere()
            self.request_paint()
            return
        if not full_simulation_available() or self.setup.microscope != "SEM":
            return
        if self._full_key() in self._full_patterns:
            self.master, self.full_state = "full", "ready"
            self._fill_sphere()
            self.request_paint()
            return
        self._compute_full()

    def set_spots(self, show: bool) -> None:
        self.show_spots = bool(show)
        self.request_paint()

    def set_labels(self, show: bool) -> None:
        self.show_labels = bool(show)
        self.request_paint()

    def _simulate_full(self, key):
        """The dynamical master pattern at *key* (kV, sample tilt), on the CPU.
        Slow: run off the main thread."""
        return simulate_master(self.phase["cif_path"], *key)

    def _compute_full(self) -> None:
        key = self._full_key()
        self.full_state, self.full_note = "computing", "Simulating…"
        self.emit_setup()

        def work():
            return self._simulate_full(key)

        def done(pattern):
            if self._closed:
                return
            self._full_patterns[key] = pattern
            self.full_state, self.full_note = "ready", ""
            if self._full_key() == key:
                self.master = "full"
                self._fill_sphere()
                self.request_paint()
            self.emit_setup()

        def failed(error):
            self.full_state, self.full_note = "error", str(error)
            self.emit_setup()

        run_on_worker(self.session, work, name="phase-viewer-full",
                      on_done=done, on_error=failed)

    # ── pattern centre from the data ─────────────────────────────────────────
    def can_solve(self) -> bool:
        """An SEM scan with several patterns, and de_ebsd to fit them."""
        axes = self.tree.root.axes_manager
        return (self.setup.microscope == "SEM" and full_simulation_available()
                and axes.signal_dimension == 2 and axes.navigation_dimension >= 1)

    def solve_pattern_centre(self) -> None:
        """Fit the pattern centre to patterns read across the scan, and write
        it to the metadata when the fit is good enough to trust.

        The crystal is turned to the centre pattern's orientation, so the
        detector preview shows what that pattern should look like.
        """
        from de_ebsd.pipeline.ebsd.calibrate import (MIN_FIT, calibration_positions,
                                          read_patterns, solve_pattern_centre)

        if not self.can_solve() or self.solve_state == "solving":
            return
        key = self._full_key()
        setup = self.setup
        signal = self.tree.root
        self.solve_state, self.solve_note = "solving", "Solving from the scan's patterns…"
        self.emit_setup()

        def work():
            from spyde.device_lock import accelerator_lock

            master = self._full_patterns.get(key) or self._simulate_full(key)
            positions = calibration_positions(signal.axes_manager.navigation_shape)
            patterns = read_patterns(signal, positions)
            device = _device()
            with accelerator_lock(device):
                calibration = solve_pattern_centre(
                    patterns, master, setup, self.structure.point_group,
                    device=device, positions=positions)
            return master, calibration

        def done(result):
            master, calibration = result
            if self._closed:
                return
            self._full_patterns[key] = master
            summary = "{} patterns · fit {:.2f} (from {:.2f})".format(
                len(calibration.positions), calibration.fit, calibration.fit_before)
            if not calibration.trusted:
                self.solve_state = "error"
                self.solve_note = (f"{summary} — below {MIN_FIT}, so the centre "
                                   "was left as it was")
                self.emit_setup()
                return
            for axis, value in zip(("pc_x", "pc_y", "pc_z"), calibration.pc):
                self.set_field(axis, value)
            self.rotation = calibration.rotations[0]
            self._apply_geometry()
            self.solve_state, self.solve_note = "done", f"Solved from {summary}"
            self.emit_setup()

        def failed(error):
            self.solve_state, self.solve_note = "error", f"Could not solve: {error}"
            self.emit_setup()

        run_on_worker(self.session, work, name="phase-viewer-solve-pc",
                      on_done=done, on_error=failed)

    # ── messages ─────────────────────────────────────────────────────────────
    def show(self) -> None:
        """Send the figure and the set-up to the pop-out."""
        from spyde.actions.figure_window import register_figure

        if self._registered is None:
            self._registered = register_figure(self.figure)
        figure_id, html = self._registered
        emit({"type": "figure", "host": "phase", "phase_id": self.phase["id"],
              "fig_id": figure_id, "html": html, "title": phase_label(self.phase)})
        self.emit_setup()

    def emit_setup(self) -> None:
        lattice = self.structure.structure.lattice
        emit({
            "type": "phase_setup",
            "phase_id": self.phase["id"],
            "title": phase_label(self.phase),
            "subtitle": "{} · a {:.3f} Å".format(
                self.structure.space_group.short_name, float(lattice.a)),
            "microscope": self.setup.microscope,
            "fields": [{"key": f.key, "label": f.label, "unit": f.unit,
                        "value": self.setup.values[f.key], "step": f.step,
                        "source": self.setup.sources[f.key]}
                       for f in self.setup.fields],
            "master": self.master,
            "full": {"available": full_simulation_available(),
                     "applies": self.setup.microscope == "SEM",
                     "state": self.full_state, "note": self.full_note},
            "solve": {"available": self.can_solve(), "state": self.solve_state,
                      "note": self.solve_note},
            "spots": self.show_spots,
            "spots_apply": self.setup.microscope == "TEM",
            "labels": self.show_labels,
            "label_indices": "hkil" if self._spot_reflections.hexagonal else "hkl",
            "fill": {"done": self.fill_done, "total": self.fill_total},
        })

    def close(self) -> None:
        self._closed = True


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def simulate_master(cif_path: str, voltage_kv: float, sample_tilt: float):
    """The dynamical master pattern of the structure in *cif_path* at
    *voltage_kv*, for a sample tilted by *sample_tilt* degrees, returned on the
    CPU. The tilt sets the surface normal the backscattered electrons leave
    through. Slow: run off the main thread."""
    import de_ebsd
    from spyde.device_lock import accelerator_lock

    device = _device()
    crystal = de_ebsd.Crystal.from_cif(cif_path)
    microscope = de_ebsd.Microscope(energy=float(voltage_kv) * 1e3,
                                    sample_tilt=float(sample_tilt))
    simulator = de_ebsd.MasterPatternSimulator(
        crystal, microscope, npx=FULL_NPX, dmin=FULL_DMIN, backend="bloch_prism")
    with accelerator_lock(device):
        return simulator.compute(device=device).to("cpu")


def _pc_fallback(signal) -> dict:
    """The pattern centre the EBSD wizard would use when the metadata has
    none: the one stamped on synthetic data, else its centred default."""
    from spyde.actions.ebsd_action import _resolve_pc

    pc = _resolve_pc(signal, {})
    return {"pc_x": pc[0], "pc_y": pc[1], "pc_z": pc[2]}


def _viewers(tree) -> dict:
    """The tree's phase viewers by phase id — state that lives and dies with
    the sample (the README's ownership map), not with a window."""
    viewers = getattr(tree, "_phase_viewers", None)
    if viewers is None:
        viewers = {}
        tree._phase_viewers = viewers
    return viewers


def _viewer_for(session, plot, payload):
    tree, phases = _sample(session, plot)
    phase = next((p for p in phases if p["id"] == payload.get("phase")), None)
    if tree is None or phase is None:
        return None, None, None
    return tree, phase, _viewers(tree).get(phase["id"])


# ── staged handlers ──────────────────────────────────────────────────────────
def show_phase(session, plot, payload) -> None:
    """Pop out the viewer of phase ``payload['phase']``.

    A viewer already built for the phase's current structure is re-sent as
    it is. Otherwise it opens on the coarsest band sphere, simulated with the
    detector off the main thread in a fraction of a second, and the finer
    spheres fill in after it (:meth:`PhaseViewer._fill_sphere`).
    """
    from de_ebsd.pipeline.ebsd.microscope import read_setup

    tree, phase, existing = _viewer_for(session, plot, payload)
    if tree is None:
        emit_error("Phase viewer: that phase is no longer on this sample.")
        return
    if not phase.get("cif_path"):
        emit_error(f"{phase_label(phase)} has no structure yet — choose a CIF "
                   "or a COD entry for it first.")
        return
    if existing is not None and existing.phase.get("cif_path") == phase["cif_path"]:
        existing.show()
        return
    setup = read_setup(tree.root, fallback=_pc_fallback(tree.root))
    emit_status(f"Simulating {phase_label(phase)}…")

    def work():
        from orix.crystal_map import Phase

        viewer = PhaseViewer(session, tree, phase, Phase.from_cif(phase["cif_path"]),
                             setup)
        return viewer, viewer.sphere_image(sphere_levels()[0]), viewer.detector_frame()

    def opened(result):
        viewer, sphere, frame = result
        if len(sphere_levels()) == 1:
            viewer._textures[viewer._texture_key()] = sphere
        viewer.build_figure(sphere, frame)
        replaced = _viewers(tree).get(phase["id"])
        if replaced is not None:
            replaced.close()
        _viewers(tree)[phase["id"]] = viewer
        viewer.fill_done, viewer.fill_total = 1, len(sphere_levels())
        viewer.show()
        if viewer.fill_state != "complete":
            viewer._fill_sphere(start=1)
        emit_status(f"{phase_label(phase)}: drag the sphere or the cell to turn the crystal.")

    def failed(error):
        emit_error(f"Could not simulate {phase_label(phase)}: {error}")

    run_on_worker(session, work, name="phase-viewer", on_done=opened, on_error=failed)


def phase_setup_set(session, plot, payload) -> None:
    """Change one thing about a phase viewer's set-up.

    *payload* carries ``phase`` and exactly one of ``field`` + ``value``,
    ``master`` (bands | full), ``spots`` (bool), ``labels`` (bool: the spots'
    indices) or ``solve_pc`` (solve the pattern centre from the scan).
    """
    _tree, _phase, viewer = _viewer_for(session, plot, payload)
    if viewer is None:
        return
    try:
        if "field" in payload:
            viewer.set_field(str(payload["field"]), float(payload["value"]))
        elif "master" in payload:
            viewer.set_master(str(payload["master"]))
        elif "spots" in payload:
            viewer.set_spots(bool(payload["spots"]))
        elif "labels" in payload:
            viewer.set_labels(bool(payload["labels"]))
        elif payload.get("solve_pc"):
            viewer.solve_pattern_centre()
    except Exception as e:
        log.exception("phase set-up change failed")
        emit_error(f"Could not apply that change: {e}")
    viewer.emit_setup()
