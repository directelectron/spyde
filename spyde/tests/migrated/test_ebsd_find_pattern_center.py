"""Finding the pattern center from the EBSD Indexing caret
(``spyde/actions/ebsd_pattern_center.py``).

The scan is projected from a dynamical master pattern at a known center and
records a center some way off it; the fit runs against a coarser master than
the one the patterns came from, so it is not matching the fixture to itself.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("de_ebsd")
torch = pytest.importorskip("torch")

from spyde.actions import ebsd_pattern_center, pattern_center, phase_viewer
from spyde.data import ebsd_dynamical_patterns, ground_truth
from spyde.tests.migrated.conftest import _settle, close_session, make_session

CIF = str(Path(__file__).parents[1] / "Silver__0011135.cif")
TRUE_CENTER = (0.47, 0.33, 0.62)
RECORDED_CENTER = (0.49, 0.36, 0.60)
#: How close the found center must come, in shares of the screen. On the CPU
#: against the coarse master it lands within 0.002 of the truth.
TOLERANCE = 0.005


@pytest.fixture(scope="module")
def master():
    import de_ebsd

    device = "cuda" if torch.cuda.is_available() else "cpu"
    simulator = de_ebsd.MasterPatternSimulator(
        de_ebsd.Crystal.from_cif(CIF), de_ebsd.Microscope(energy=20e3, sample_tilt=70.0),
        npx=100, dmin=0.15, backend="bloch_prism")
    return simulator.compute(device=device).to("cpu")


@pytest.fixture
def coarse_fit(monkeypatch):
    """The fit's own master, coarser than the data's, and quick on a CPU."""
    monkeypatch.setattr(phase_viewer, "FULL_NPX", 80)
    monkeypatch.setattr(phase_viewer, "FULL_DMIN", 0.2)


def _scan(master):
    return ebsd_dynamical_patterns(master, nav=(6, 6), pc=TRUE_CENTER,
                                   recorded_pc=RECORDED_CENTER)


@pytest.fixture
def session(master, captured_messages, monkeypatch):
    # The module binds `emit` at import, out of the capture's reach.
    monkeypatch.setattr(ebsd_pattern_center, "emit", captured_messages.append)
    session = make_session()
    session._add_signal(_scan(master))
    _settle(session)
    yield session
    close_session(session)


def _plot(session):
    return next(p for p in session._plots if not p.is_navigator and p.plot_state is not None)


def _wait_for(messages, kind, timeout=300.0):
    end = time.time() + timeout
    while time.time() < end:
        found = [m for m in messages if isinstance(m, dict) and m.get("type") == kind]
        if found:
            return found[-1]
        time.sleep(0.05)
    raise AssertionError(f"no {kind} message")


def _dock_rows(messages):
    return [m["pattern_center"] for m in messages
            if isinstance(m, dict) and m.get("type") == "axes_info" and m.get("pattern_center")]


class TestTheData:
    def test_the_scan_records_a_center_off_the_one_it_was_projected_at(self, master):
        scan = _scan(master)
        assert pattern_center.read(scan) == pytest.approx(RECORDED_CENTER)
        assert ground_truth(scan)["pc"] == pytest.approx(TRUE_CENTER)


class TestFinding:
    def test_the_true_center_is_found_and_shared(self, session, captured_messages, coarse_fit):
        plot = _plot(session)
        tree = plot.signal_tree
        ebsd_pattern_center.ebsd_find_pattern_center(
            session, plot, {"cif_path": CIF, "accelerating_voltage": 20.0})
        found = _wait_for(captured_messages, "ebsd_pc_found")

        assert found["ok"] and found["trusted"]
        assert np.abs(np.subtract(found["pc"], TRUE_CENTER)).max() < TOLERANCE
        assert found["previous"] == pytest.approx(RECORDED_CENTER)
        assert found["fit"] > found["fit_before"]
        assert len(found["positions"]) == ebsd_pattern_center.AUTO_PATTERNS
        # Written to the one pattern center every node, the dock and indexing read.
        for node in tree.walk():
            assert pattern_center.read(node.signal) == pytest.approx(found["pc"])
        row = _dock_rows(captured_messages)[-1]
        assert (row["x"], row["y"], row["z"]) == pytest.approx(found["pc"])
        assert row["source"] == "found"
        from spyde.actions.ebsd_action import _resolve_pc
        assert _resolve_pc(tree.root, {}) == pytest.approx(found["pc"])

        # Revert puts back the center the scan recorded, and where it came from.
        ebsd_pattern_center.ebsd_revert_pattern_center(session, plot, {})
        assert pattern_center.read(tree.root) == pytest.approx(RECORDED_CENTER)
        row = _dock_rows(captured_messages)[-1]
        assert row["source"] == "file"
        assert (row["x"], row["y"], row["z"]) == pytest.approx(RECORDED_CENTER)


class TestTheChoice:
    def test_the_clearest_patterns_are_chosen(self, master):
        scan = _scan(master)
        flat = np.random.default_rng(1).poisson(300.0, scan.data.shape[2:]).astype(np.uint16)
        blank = {(0, 0), (3, 3), (5, 2), (2, 5)}
        for x, y in blank:
            scan.data[y, x] = flat
        chosen = ebsd_pattern_center.auto_positions(scan, count=16, grid=6)
        assert len(chosen) == 16
        assert not blank & set(chosen)

    def test_picked_points_come_from_the_crosshair(self, session, captured_messages):
        plot = _plot(session)
        ebsd_pattern_center.ebsd_pc_points(session, plot, {"op": "add"})
        ebsd_pattern_center.ebsd_pc_points(session, plot, {"op": "add"})
        reply = _wait_for(captured_messages, "ebsd_pc_points")
        assert len(reply["points"]) == 1 and reply["nav_shape"] == [6, 6]
        point = tuple(reply["points"][0])
        assert point == ebsd_pattern_center._crosshair(plot)

        # Too few picked to separate the center from the orientations.
        ebsd_pattern_center.ebsd_find_pattern_center(session, plot, {"cif_path": CIF})
        assert "at least" in _wait_for(captured_messages, "error")["text"]

        ebsd_pattern_center.ebsd_pc_points(session, plot, {"op": "clear"})
        assert _wait_for(captured_messages, "ebsd_pc_points")["points"] == []


class TestRefusals:
    def test_a_weak_fit_leaves_the_center_alone(self, session, captured_messages,
                                                monkeypatch):
        from de_ebsd.pipeline.ebsd.calibrate import Calibration

        monkeypatch.setattr(phase_viewer, "simulate_master", lambda *args: "master")
        monkeypatch.setattr(ebsd_pattern_center, "find_pattern_center",
                            lambda *args, **kwargs: Calibration(
                                pc=(0.3, 0.3, 0.9), rotations=np.eye(3)[None], fit=0.05,
                                fit_before=0.04, positions=[]))
        plot = _plot(session)
        ebsd_pattern_center.ebsd_find_pattern_center(session, plot, {"cif_path": CIF})
        found = _wait_for(captured_messages, "ebsd_pc_found")
        assert found["ok"] and not found["trusted"]
        assert pattern_center.read(plot.signal_tree.root) == pytest.approx(RECORDED_CENTER)
        assert getattr(plot.signal_tree, "_pattern_center_previous", None) is None

    def test_without_a_structure_it_says_so(self, session, captured_messages):
        ebsd_pattern_center.ebsd_find_pattern_center(session, _plot(session), {})
        assert ".cif" in _wait_for(captured_messages, "error")["text"]


class TestSource:
    def test_an_edit_in_plot_control_is_an_edit(self, session, captured_messages):
        plot = _plot(session)
        assert pattern_center.source(plot.signal_tree, plot.signal_tree.root) == "file"
        session._set_pattern_center(plot, {"field": "pc_x", "value": "0.45"})
        assert _dock_rows(captured_messages)[-1]["source"] == "edited"
