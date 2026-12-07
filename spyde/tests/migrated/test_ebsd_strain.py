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
from spyde.actions.ebsd_strain_compute import Geometry, StrainMaps, center_plane, strain_graph
from spyde.actions.lifecycle import tree_lock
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


class _RecordingReference:
    """Stands in for de-ebsd's StrainReference: each pattern's "strain" is its
    first pixel, so where a fit lands in the map says which frame it was."""

    def __init__(self):
        self.centers = []

    def fit(self, frames, *, pattern_centers=None):
        import torch

        frames = np.asarray(frames)
        n = len(frames)
        self.centers.append(None if pattern_centers is None else np.asarray(pattern_centers))
        strain = np.zeros((n, 3, 3), np.float32)
        strain[:, 0, 0] = frames[:, 0, 0]
        return type("Found", (), {"strain": torch.as_tensor(strain),
                                  "rotation_vector": torch.zeros(n, 3),
                                  "score": torch.ones(n)})()


class TestTheGraph:
    def test_every_point_is_fitted_from_its_own_frame_chunk_by_chunk(self):
        ny, nx = 5, 6
        data = np.zeros((ny, nx, 4, 4), np.float32)
        data[..., 0, 0] = np.arange(ny * nx).reshape(ny, nx)
        scan = da.from_array(data, chunks=(2, 4, 4, 4))
        reference = _RecordingReference()
        packed = strain_graph(scan, reference, Geometry((0.5, 0.5, 0.6)), (ny, nx)).compute(
            scheduler="synchronous")
        maps = StrainMaps.from_packed(packed)
        np.testing.assert_array_equal(maps.strain[..., 0, 0], data[..., 0, 0])
        assert len(reference.centers) == 3 * 2, "one fit per chunk"

    def test_each_point_is_fitted_at_its_own_pattern_center(self):
        ny, nx = 4, 4
        geometry = Geometry((0.5, 0.5, 0.6), screen_um=(1000.0, 1000.0), step_um=10.0)
        scan = da.zeros((ny, nx, 4, 4), chunks=(2, 2, 4, 4), dtype=np.float32)
        reference = _RecordingReference()
        strain_graph(scan, reference, geometry, (ny, nx)).compute(scheduler="synchronous")
        got = np.concatenate(reference.centers)
        rows, columns = np.mgrid[0:ny, 0:nx]
        want = center_plane(geometry, (ny, nx), rows.ravel(), columns.ravel())
        # Chunks may land in any order: compare as sets of rows.
        assert sorted(map(tuple, np.round(got, 9))) == sorted(map(tuple, np.round(want, 9)))


class _Unpicklable(_RecordingReference):
    """The real reference holds a CUDA texture object; pickling that killed
    the backend with an access violation. This one counts the attempts (dask
    swallows a pickling error and hashes some other way, so raising would not
    show)."""

    attempts = 0

    def __reduce__(self):
        type(self).attempts += 1
        raise TypeError("a strain reference is not picklable")


class TestTheGraphDoesNotPickleTheReference:
    def test_building_and_computing_the_graph_never_pickles_it(self):
        _Unpicklable.attempts = 0
        scan = da.zeros((4, 4, 4, 4), chunks=(2, 2, 4, 4), dtype=np.float32)
        graph = strain_graph(scan, _Unpicklable(), Geometry((0.5, 0.5, 0.6)), (4, 4))
        assert graph.compute(scheduler="threads").shape == (4, 4, 13)
        assert _Unpicklable.attempts == 0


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
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        wizard = plot.signal_tree._ebsd_strain
        assert wizard is not None and wizard.reference_selector is not None
        assert wizard.reference_selector.is_integrating
        points = wizard.reference_points()
        assert len(points) == 25 and points.min() == 0 and points.max() == 4
        assert len(wizard.overlays) == 2

    def test_the_reference_area_resizes(self, ebsd_session):
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        action.ebsd_strain_tune(ebsd_session, plot, {"reference_size": 3})
        assert len(plot.signal_tree._ebsd_strain.reference_points()) == 9

    def test_the_cross_is_on_the_recorded_pattern_center(self, ebsd_session):
        """Bruker's center: x from the left, y from the top of the screen."""
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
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
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        assert getattr(plot.signal_tree, "_ebsd_strain", None) is None
        assert errors and "CUDA" in errors[0]

    def test_run_makes_one_tree_with_every_component(self, ebsd_session, monkeypatch):
        """Through the lazy pipeline with the reference faked (its strain is
        each pattern's first pixel): Run opens one EBSD Strain tree, which
        ends unlocked with εxx as its root and the other components as nodes."""
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        wizard = plot.signal_tree._ebsd_strain
        seen = {}

        def build_reference(total, geometry, nav_shape, points, **kw):
            seen["points"] = np.asarray(points)
            seen["total"] = total
            return _RecordingReference()

        monkeypatch.setattr(compute, "build_reference", build_reference)
        trees_before = len(ebsd_session.signal_trees)
        action.ebsd_strain_run(ebsd_session, plot, {})
        result = wizard.result_tree
        # εxx at the root, then five more components, ε effective, the rotation
        # and the score.
        assert _wait(lambda: len(list(result.walk())) == 9)
        assert tree_lock(result) is None
        assert len(seen["points"]) == 25 and seen["total"].shape == (40, 40)
        assert len(ebsd_session.signal_trees) == trees_before + 1
        first_pixels = np.asarray(plot.signal_tree.root.data, np.float32)[..., 0, 0]
        np.testing.assert_allclose(np.asarray(result.root.data), first_pixels * 100.0)
        titles = {node.signal.metadata.General.title for node in result.walk()}
        assert {f"{result.root.metadata.General.title} {label}"
                for label in ("εyy", "εxy", "rotation", "score")} <= titles
        assert not hasattr(action, "ebsd_strain_commit")


    def test_close_takes_the_reference_and_crosses_away(self, ebsd_session):
        plot = _pattern_plot(ebsd_session)
        tree = plot.signal_tree
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        wizard = tree._ebsd_strain
        selectors_open = sum(len(s) for s in tree.navigator_plot_manager.navigation_selectors.values())
        action.ebsd_strain_close(ebsd_session, plot)
        assert tree._ebsd_strain is None and wizard.overlays == []
        selectors_closed = sum(len(s) for s in tree.navigator_plot_manager.navigation_selectors.values())
        assert selectors_closed == selectors_open - 1
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        assert tree._ebsd_strain is not wizard

    def test_the_caret_is_told_the_recorded_geometry_and_edits_it(self, ebsd_session, monkeypatch):
        """Open sends the geometry the scan records; an edit writes the
        metadata EBSD indexing reads too, and the cross follows it."""
        sent = []
        monkeypatch.setattr(action, "emit", sent.append)
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        setup = next(m for m in sent if m.get("type") == "ebsd_strain_setup")
        assert (setup["pc_x"], setup["pc_y"], setup["pc_z"]) == (0.5, 0.25, 0.6)
        assert setup["window_id"] == plot.window_id
        action.ebsd_strain_tune(ebsd_session, plot, {"pc_y": 0.4})
        signal = plot.signal_tree.root
        assert signal.metadata.get_item("Acquisition_instrument.SEM.Detector.EBSD.pc_y") == 0.4
        horizontal, _ = plot.signal_tree._ebsd_strain.cross((0, 0))
        assert horizontal[:, 1].tolist() == [0.4 * 40 - 0.5] * 2

    def test_the_caret_and_plot_control_edit_the_same_pattern_center(self, ebsd_session,
                                                                      monkeypatch):
        """Plot Control's row and the caret show one value: an edit in either
        reaches the other, and a caret tune that did not touch it leaves an
        edit made in Plot Control in place."""
        from spyde.actions import pattern_center
        sent = []
        monkeypatch.setattr(action, "emit", sent.append)
        plot = _pattern_plot(ebsd_session)
        tree = plot.signal_tree
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        sent.clear()
        ebsd_session._set_pattern_center(plot, {"field": "pc_z", "value": "0.7"})
        assert [m["pc_z"] for m in sent if m.get("type") == "ebsd_strain_setup"] == [0.7]
        action.ebsd_strain_tune(ebsd_session, plot, {"grain_deg": 2.0})
        assert pattern_center.read(tree.root)[2] == pytest.approx(0.7)
        axes = []
        monkeypatch.setattr(ebsd_session, "_emit_axes", axes.append)
        action.ebsd_strain_tune(ebsd_session, plot, {"pc_x": 0.45})
        assert axes == [tree], "Plot Control is told about the caret's edit"
        for node in tree.walk():
            if pattern_center.has_pattern_center(node.signal):
                assert pattern_center.read(node.signal)[0] == pytest.approx(0.45)

    @pytest.mark.parametrize("value", [0.0, -0.2, float("nan")])
    def test_the_caret_refuses_a_distance_indexing_cannot_use(self, ebsd_session, monkeypatch,
                                                              value):
        from spyde.actions import pattern_center
        sent, errors = [], []
        monkeypatch.setattr(action, "emit", sent.append)
        monkeypatch.setattr(action, "emit_error", errors.append)
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        action.ebsd_strain_tune(ebsd_session, plot, {"pc_z": value})
        assert pattern_center.read(plot.signal_tree.root)[2] == pytest.approx(0.6)
        assert errors == [pattern_center.REFUSED]
        assert [m for m in sent if m.get("type") == "ebsd_strain_setup"][-1]["refused"] == ["pc_z"]


class TestARunEnds:
    """Every way a run can end: the fit stops when either window closes or a
    second Run starts, a stopped or failed run closes its own tree, and
    closing only the caret leaves the run going."""

    @pytest.fixture
    def held(self, ebsd_session, monkeypatch):
        """Open the caret and hold the next run inside its reference build
        until ``release`` is set; ``sent`` collects what the caret is told."""
        import threading

        release = threading.Event()
        entered = threading.Event()
        sent = []

        def build_reference(*args, **kwargs):
            entered.set()
            release.wait(20)
            if getattr(release, "error", None):
                raise RuntimeError(release.error)
            return _RecordingReference()

        monkeypatch.setattr(compute, "build_reference", build_reference)
        monkeypatch.setattr(action, "emit", sent.append)
        plot = _pattern_plot(ebsd_session)
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        yield plot, release, entered, sent
        release.set()

    @staticmethod
    def _run(session, plot, entered):
        action.ebsd_strain_run(session, plot, {})
        result = plot.signal_tree._ebsd_strain.result_tree
        assert entered.wait(20)
        return result

    @staticmethod
    def _stopped(sent):
        return [message for message in sent if message.get("type") == "ebsd_strain_stopped"]

    def test_closing_the_result_window_stops_the_fit(self, ebsd_session, held):
        plot, release, entered, sent = held
        result = self._run(ebsd_session, plot, entered)
        ebsd_session._close_tree(result)
        release.set()
        assert _wait(lambda: self._stopped(sent))
        assert result not in ebsd_session.signal_trees
        assert self._stopped(sent)[0]["error"] is None
        assert not any(message.get("type") == "ebsd_strain_done" for message in sent)

    def test_closing_the_scan_stops_the_fit_and_closes_its_tree(self, ebsd_session, held):
        plot, release, entered, sent = held
        source = plot.signal_tree
        result = self._run(ebsd_session, plot, entered)
        ebsd_session._close_tree(source)
        release.set()
        assert _wait(lambda: result not in ebsd_session.signal_trees)
        assert getattr(result, "_spyde_closed", False)

    def test_a_second_run_stops_the_first_and_closes_its_tree(self, ebsd_session, held):
        plot, release, entered, sent = held
        first = self._run(ebsd_session, plot, entered)
        entered.clear()
        second = self._run(ebsd_session, plot, entered)
        release.set()
        assert _wait(lambda: first not in ebsd_session.signal_trees)
        assert _wait(lambda: len(list(second.walk())) == 9)
        assert self._stopped(sent) == []

    def test_a_run_from_a_reopened_caret_stops_the_first(self, ebsd_session, held):
        """The first run outlives its caret; a caret opened since must still
        stop it, or two fits run at once and the first reports to the second."""
        plot, release, entered, sent = held
        first = self._run(ebsd_session, plot, entered)
        action.ebsd_strain_close(ebsd_session, plot)
        action.ebsd_strain_open(ebsd_session, plot, {"fixed_pattern": False})
        entered.clear()
        second = self._run(ebsd_session, plot, entered)
        release.set()
        assert _wait(lambda: first not in ebsd_session.signal_trees)
        assert _wait(lambda: len(list(second.walk())) == 9)
        assert self._stopped(sent) == []

    def test_a_failed_run_closes_its_tree_and_tells_the_caret(self, ebsd_session, held):
        plot, release, entered, sent = held
        result = self._run(ebsd_session, plot, entered)
        release.error = "the reference would not build"
        release.set()
        assert _wait(lambda: self._stopped(sent))
        assert "would not build" in self._stopped(sent)[0]["error"]
        assert result not in ebsd_session.signal_trees

    def test_closing_only_the_caret_leaves_the_run_going(self, ebsd_session, held):
        plot, release, entered, sent = held
        wizard = plot.signal_tree._ebsd_strain
        result = self._run(ebsd_session, plot, entered)
        action.ebsd_strain_close(ebsd_session, plot)
        release.set()
        assert _wait(lambda: len(list(result.walk())) == 9)
        assert tree_lock(result) is None and result in ebsd_session.signal_trees
        assert wizard.result_tree is result
