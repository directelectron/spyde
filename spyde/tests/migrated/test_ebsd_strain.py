"""EBSD Strain against a reference area (``spyde/actions/ebsd_strain_action.py``
and ``ebsd_strain_compute.py``).

The fit itself is de-ebsd's and runs on CUDA (tested there, and checked on the
Si indent against the 11-2026 maps); here the geometry, the reading and the
caret's wiring are pinned, with the GPU check and the fit replaced where a
stage needs them.
"""
from __future__ import annotations

import time

import dask.array as da
import numpy as np
import pytest

from spyde.actions import ebsd_strain_action as action
from spyde.actions import ebsd_strain_compute as compute
from spyde.actions.ebsd_strain_compute import Geometry, StrainMaps, center_plane, read_frames
from spyde.data import ebsd_patterns
from spyde.tests.migrated.conftest import _settle, close_session, make_session


def _wait(predicate, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


class TestPatternCenterAcrossTheScan:
    def test_without_the_screen_or_step_every_point_has_the_one_center(self):
        geometry = Geometry((0.47, 0.53, 0.88))
        centers = center_plane(geometry, (4, 5), [0, 3], [0, 4])
        np.testing.assert_array_equal(centers, [[0.47, 0.53, 0.88]] * 2)

    def test_it_is_autopilots_plane_through_the_fields_middle(self):
        """pcx falls along a row, pcy and pcz down the columns, by the step over
        the screen, with alpha = 90 - sample tilt + detector tilt: Autopilot's
        ``geometric_plane`` (the pcz sign included) at its beam positions,
        measured from the field's middle."""
        nav, step_um, screen = (5, 7), 0.025, (24576.0, 24576.0)
        geometry = Geometry((0.47, 0.53, 0.88), sample_tilt=70.0, detector_tilt=0.0,
                            screen_um=screen, step_um=step_um)
        middle = center_plane(geometry, nav, [2], [3])[0]
        np.testing.assert_allclose(middle, [0.47, 0.53, 0.88])
        alpha = np.radians(20.0)
        corner = center_plane(geometry, nav, [0], [0])[0]
        x, y = -3 * step_um, -2 * step_um
        np.testing.assert_allclose(corner, [0.47 - x / screen[0],
                                            0.53 - y * np.cos(alpha) / screen[1],
                                            0.88 - y * np.sin(alpha) / screen[1]])
        down = center_plane(geometry, nav, [4], [3])[0] - middle
        assert down[1] < 0 and down[2] < 0, "pcy and pcz fall down the scan, as Autopilot's"


class TestReadingFrames:
    def test_points_come_back_in_their_order_read_a_run_at_a_time(self):
        data = np.arange(4 * 5 * 2 * 3).reshape(4, 5, 2, 3)
        points = [(1, 2), (1, 3), (1, 4), (0, 0), (3, 1), (3, 2)]
        lazy = da.from_array(data, chunks=(2, 2, 2, 3))
        np.testing.assert_array_equal(read_frames(lazy, points),
                                      np.stack([data[r, c] for r, c in points]))

    def test_a_row_of_neighbors_is_one_read(self, monkeypatch):
        reads = []
        data = np.zeros((3, 8, 2, 2))

        class Counting:
            def __getitem__(self, key):
                reads.append(key)
                return data[key]

        read_frames(Counting(), [(1, c) for c in range(2, 7)] + [(2, 0)])
        assert len(reads) == 2


class TestTheMaps:
    def test_effective_strain_and_rotation_angle(self):
        maps = StrainMaps.empty((1, 2))
        maps.strain[:] = 0.0
        maps.strain[0, 0] = np.diag([1e-3, -1e-3, 0.0])
        maps.rotation_vector[:] = [0.0, 0.0, np.radians(0.5)]
        maps.score[:] = 0.9
        out = maps.maps()
        assert out["xx"][0, 0] == pytest.approx(1e-3) and out["yy"][0, 0] == pytest.approx(-1e-3)
        assert out["effective"][0, 0] == pytest.approx(np.sqrt(2 / 3 * 2e-6))
        assert out["effective"][0, 1] == 0.0
        np.testing.assert_allclose(out["rotation"], 0.5)


@pytest.fixture
def ebsd_session(monkeypatch):
    """A synthetic EBSD scan, with the GPU check passed: the caret refuses to
    open without CUDA, and the stages below need no GPU."""
    from de_ebsd.index import _kernels

    monkeypatch.setattr(_kernels, "available", lambda device="cuda": True)
    session = make_session()
    signal = ebsd_patterns(nav=(8, 8), detector=(40, 40))
    signal.metadata.set_item("Acquisition_instrument.SEM.Detector.EBSD.pc_x", 0.5)
    signal.metadata.set_item("Acquisition_instrument.SEM.Detector.EBSD.pc_y", 0.25)
    signal.metadata.set_item("Acquisition_instrument.SEM.Detector.EBSD.pc_z", 0.6)
    session._add_signal(signal, source_path=None)
    _settle(session)
    yield session
    close_session(session)


def _pattern_plot(session):
    return next(p for p in session._plots if not getattr(p, "is_navigator", False))


class TestTheCaret:
    def test_open_puts_a_five_by_five_reference_on_the_navigator(self, ebsd_session):
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {})
        wizard = plot.signal_tree._ebsd_strain
        assert wizard is not None and wizard.reference_selector is not None
        assert wizard.reference_selector.is_integrating
        points = wizard.reference_points()
        assert len(points) == 25 and points.min() == 0 and points.max() == 4
        assert len(wizard.overlays) == 2

    def test_the_reference_area_resizes(self, ebsd_session):
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {})
        action.ebsd_strain_tune(ebsd_session, plot, {"reference_size": 3})
        assert len(plot.signal_tree._ebsd_strain.reference_points()) == 9

    def test_the_cross_is_on_the_recorded_pattern_center(self, ebsd_session):
        """Bruker's center: x from the left, y from the top of the screen."""
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {})
        cross = plot.signal_tree._ebsd_strain.cross((3, 3))
        horizontal, vertical = cross
        assert horizontal[:, 1].tolist() == [0.25 * 40 - 0.5] * 2
        assert vertical[:, 0].tolist() == [0.5 * 40 - 0.5] * 2

    def test_the_cross_follows_the_beam_only_when_the_drift_is_on(self, ebsd_session):
        plot = _pattern_plot(ebsd_session)
        signal = plot.signal_tree.root
        for axis in signal.axes_manager.navigation_axes:
            axis.scale, axis.units = 0.5, "µm"
        action.ebsd_strain_open(ebsd_session, plot, {"screen_pixel_um": 100.0})
        wizard = plot.signal_tree._ebsd_strain
        assert not np.allclose(wizard.cross((0, 0)), wizard.cross((7, 7)))
        action.ebsd_strain_tune(ebsd_session, plot, {"center_drift": False})
        np.testing.assert_array_equal(wizard.cross((0, 0)), wizard.cross((7, 7)))

    def test_without_cuda_it_says_so_and_opens_nothing(self, ebsd_session, monkeypatch):
        from de_ebsd.index import _kernels

        monkeypatch.setattr(_kernels, "available", lambda device="cuda": False)
        errors = []
        monkeypatch.setattr(action, "emit_error", errors.append)
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {})
        assert getattr(plot.signal_tree, "_ebsd_strain", None) is None
        assert errors and "CUDA" in errors[0]

    def test_run_fills_a_window_and_commit_keeps_every_component(self, ebsd_session, monkeypatch):
        """The fit replaced by a known field: the εxx window fills and unlocks,
        and Commit makes a tree with each component as a view."""
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        wizard = plot.signal_tree._ebsd_strain
        seen = {}

        def build_reference(data, nav_shape, points, geometry, **kw):
            seen["points"] = np.asarray(points)
            return "reference"

        def fit_scan(data, nav_shape, reference, geometry, *, out, progress, **kw):
            out.strain[:] = 0.0
            out.strain[..., 0, 0] = 2e-3
            out.rotation_vector[:] = 0.0
            out.score[:] = 0.95
            progress(64, 64)
            return out

        monkeypatch.setattr(compute, "build_reference", build_reference)
        monkeypatch.setattr(compute, "fit_scan", fit_scan)
        trees_before = len(ebsd_session.signal_trees)
        action.ebsd_strain_run(ebsd_session, plot, {})
        assert _wait(lambda: wizard.maps is not None and np.isfinite(wizard.maps.score).all())
        assert len(seen["points"]) == 25
        result = wizard.result_tree
        assert _wait(lambda: not getattr(result, "_locked", None))
        committed = wizard.commit()
        assert committed is not None
        assert len(ebsd_session.signal_trees) == trees_before + 2
        np.testing.assert_allclose(np.asarray(committed.root.data), 0.2)

    def test_close_takes_the_reference_and_crosses_away(self, ebsd_session):
        plot = _pattern_plot(ebsd_session)
        tree = plot.signal_tree
        action.ebsd_strain_open(ebsd_session, plot, {})
        wizard = tree._ebsd_strain
        selectors_open = sum(len(s) for s in tree.navigator_plot_manager.navigation_selectors.values())
        action.ebsd_strain_close(ebsd_session, plot)
        assert tree._ebsd_strain is None and wizard.overlays == []
        selectors_closed = sum(len(s) for s in tree.navigator_plot_manager.navigation_selectors.values())
        assert selectors_closed == selectors_open - 1
        action.ebsd_strain_open(ebsd_session, plot, {})
        assert tree._ebsd_strain is not wizard
