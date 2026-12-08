"""EBSD files that are not HyperSpy formats: EDAX's patterns (``.up1``,
``.up2``) open as a lazy EBSD signal on their scan grid, and orientation files
(``.ang``, ``.ctf``) open as an orientation-map window.

The pattern files are written here in EDAX's layout — a version-1 header is
four 32-bit words (version, width, height, offset to the patterns); version 3
adds the map's columns and rows, whether the grid is hexagonal and the two
steps — and the orientation files in EDAX's and Oxford's text layouts. The two
files kikuchipy ships are opened as well.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from spyde.backend._ebsd_files import (
    ScanGrid, load_patterns, read_grid, read_pattern_center, square_grid_index,
)
from spyde.tests.migrated._async import quiesce

PATTERN = (6, 5)        # (height, width) of one pattern


def _patterns(n: int, dtype) -> np.ndarray:
    """*n* patterns, each filled with its own index, so a pattern read back
    says which one it is."""
    return (np.arange(n)[:, None, None] * np.ones(PATTERN)).astype(dtype)


def write_up(path, patterns: np.ndarray, *, grid: ScanGrid | None = None) -> Path:
    """An EDAX pattern file: version 1 without *grid*, version 3 with it."""
    height, width = patterns.shape[1:]
    with open(path, "wb") as handle:
        if grid is None:
            np.array([1, width, height, 16], "<u4").tofile(handle)
        else:
            np.array([3, width, height, 42], "<u4").tofile(handle)
            np.array([0], "u1").tofile(handle)
            np.array([grid.columns_odd, grid.rows], "<u4").tofile(handle)
            np.array([grid.hexagonal], "u1").tofile(handle)
            np.array([grid.x_step, grid.y_step], "<f8").tofile(handle)
        patterns.tofile(handle)
    return Path(path)


#: Two phases, as EDAX writes them: Symmetry is EDAX's point-group code.
PHASES = (("Nickel", "Ni", 43, (3.52, 3.52, 3.52, 90, 90, 90)),
          ("Titanium", "Ti", 62, (2.95, 2.95, 4.68, 90, 90, 120)))


def write_ang(path, grid: ScanGrid, *, phase=None, ci=None, phases=PHASES,
              pattern_center=None) -> Path:
    """An EDAX ``.ang`` on *grid*: Euler angles that vary across the map,
    IQ rising along each row, a CI per point (``-1`` = not indexed), and
    *phase* the 1-based phase per point."""
    x, y = grid.coordinates()
    n = len(x)
    phase = np.ones(n, int) if phase is None else np.asarray(phase)
    ci = np.linspace(0.2, 0.9, n) if ci is None else np.asarray(ci, float)
    lines = []
    if pattern_center is not None:
        lines += [f"x-star {pattern_center[0]}", f"y-star {pattern_center[1]}",
                  f"z-star {pattern_center[2]}", "SampleTiltAngle 70.0",
                  "CameraElevationAngle 10.0", "CameraAzimuthalAngle 0.0"]
    for number, (name, formula, symmetry, lattice) in enumerate(phases, 1):
        lines += [f"Phase {number}", f"MaterialName {name}", f"Formula {formula}",
                  f"Symmetry {symmetry}",
                  "LatticeConstants " + " ".join(f"{v:.3f}" for v in lattice)]
    lines += [f"GRID: {'HexGrid' if grid.hexagonal else 'SqrGrid'}",
              f"XSTEP: {grid.x_step}", f"YSTEP: {grid.y_step}",
              f"NCOLS_ODD: {grid.columns_odd}", f"NCOLS_EVEN: {grid.columns_even}",
              f"NROWS: {grid.rows}"]
    with open(path, "w") as handle:
        handle.write("".join(f"# {line}\n" for line in lines) + "#\n")
        for i in range(n):
            euler = (0.3 + 0.01 * i, 0.5, 0.2 + 0.02 * i)
            row = euler + (x[i], y[i], 100.0 + x[i], ci[i], phase[i], 0.0, 1.0 + 0.1 * i)
            handle.write(" ".join(f"{v:.5f}" for v in row) + "\n")
    return Path(path)


def write_ctf(path, rows: int, columns: int, step: float = 0.5) -> Path:
    """An Oxford ``.ctf``: one nickel phase, every fifth point not indexed."""
    header = (
        "Channel Text File\nPrj\ttest\nJobMode\tGrid\n"
        f"XCells\t{columns}\nYCells\t{rows}\nXStep\t{step}\nYStep\t{step}\n"
        "AcqE1\t0\nAcqE2\t0\nAcqE3\t0\n"
        "Euler angles refer to Sample Coordinate system (CS0)!\tMag\t100\n"
        "Phases\t1\n3.524;3.524;3.524\t90;90;90\tNickel\t11\t225\n"
        "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\n")
    with open(path, "w") as handle:
        handle.write(header)
        for i in range(rows * columns):
            row, column = divmod(i, columns)
            indexed = i % 5 != 0
            handle.write("\t".join(str(v) for v in (
                int(indexed), column * step, row * step, 8, 0 if indexed else 3,
                10.0 + i, 30.0, 45.0, 0.1 * (i % 7), 100 + i, 150 + 2 * i)) + "\n")
    return Path(path)


SQUARE = ScanGrid(rows=4, columns_odd=3, columns_even=3, x_step=0.5, y_step=0.5)
HEXAGONAL = ScanGrid(rows=5, columns_odd=4, columns_even=3, x_step=1.0,
                     y_step=np.sqrt(3) / 2, hexagonal=True)


# ── the scan grid ──────────────────────────────────────────────────────────────

class TestTheGrid:
    def test_an_ang_header_gives_its_grid(self, tmp_path):
        assert read_grid(str(write_ang(tmp_path / "scan.ang", HEXAGONAL))) == HEXAGONAL

    def test_a_ctf_header_gives_its_grid(self, tmp_path):
        grid = read_grid(str(write_ctf(tmp_path / "scan.ctf", rows=3, columns=4)))
        assert (grid.rows, grid.columns_odd, grid.x_step, grid.hexagonal) == (3, 4, 0.5, False)

    def test_a_hexagonal_grid_counts_its_short_rows(self):
        assert HEXAGONAL.n_points == 4 + 3 + 4 + 3 + 4

    def test_a_square_grid_maps_point_for_point(self):
        x, y = SQUARE.coordinates()
        index = square_grid_index(x, y, SQUARE.x_step, SQUARE.y_step, hexagonal=False)
        assert index.shape == (4, 3)
        assert np.array_equal(index.ravel(), np.arange(12))

    def test_a_hexagonal_grid_takes_the_nearest_point(self):
        x, y = HEXAGONAL.coordinates()
        index = square_grid_index(x, y, 1.0, HEXAGONAL.y_step, hexagonal=True)
        # Square at the x step: rows 0..3 cover the scan's 3.46 height.
        assert index.shape == (4, 4)
        grid_y, grid_x = np.mgrid[0:4, 0:4].astype(float)
        distance = np.hypot(x[index] - grid_x, y[index] - grid_y)
        every = np.hypot(x[None, None, :] - grid_x[..., None],
                         y[None, None, :] - grid_y[..., None])
        assert np.allclose(distance, every.min(axis=-1))

    def test_the_pattern_center_is_read_when_the_header_has_one(self, tmp_path):
        path = write_ang(tmp_path / "scan.ang", SQUARE, pattern_center=(0.5, 0.7, 0.6))
        geometry = read_pattern_center(str(path))
        assert geometry["pc"] == (0.5, 0.7, 0.6)
        assert geometry["sample_tilt"] == 70.0 and geometry["tilt"] == 10.0
        assert read_pattern_center(str(write_ang(tmp_path / "bare.ang", SQUARE))) is None


# ── the patterns ───────────────────────────────────────────────────────────────

def _nav_shape(signal):
    return tuple(signal.axes_manager.navigation_shape)


class TestThePatterns:
    def test_a_version_3_file_opens_on_its_own_grid(self, tmp_path):
        path = write_up(tmp_path / "scan.up2", _patterns(12, "<u2"), grid=SQUARE)
        signal = load_patterns(str(path))
        assert type(signal).__name__ == "LazyEBSD"
        assert signal.metadata.Signal.signal_type == "EBSD"
        assert _nav_shape(signal) == (3, 4)           # (columns, rows)
        assert signal.axes_manager.signal_shape == (5, 6)
        assert signal.axes_manager["x"].scale == 0.5
        assert int(signal.data[2, 1].compute()[0, 0]) == 2 * 3 + 1

    def test_a_version_1_file_takes_its_grid_and_detector_from_the_ang(self, tmp_path):
        path = write_up(tmp_path / "scan.up1", _patterns(12, "u1"))
        write_ang(tmp_path / "scan_Rescan.ang", SQUARE, pattern_center=(0.5, 0.7, 0.6))
        signal = load_patterns(str(path))
        assert signal.data.dtype == np.uint8
        assert _nav_shape(signal) == (3, 4)
        assert int(signal.data[3, 2].compute()[0, 0]) == 11
        # kikuchipy keeps the pattern center in Bruker's convention.
        from kikuchipy.detectors import EBSDDetector
        edax = EBSDDetector(shape=PATTERN, pc=(0.5, 0.7, 0.6), convention="edax")
        assert np.allclose(signal.detector.pc_average, edax.pc_average)
        assert signal.detector.tilt == 10.0

    def test_an_ang_of_a_different_scan_is_not_taken(self, tmp_path):
        path = write_up(tmp_path / "scan.up2", _patterns(12, "<u2"))
        write_ang(tmp_path / "scan.ang", HEXAGONAL)
        assert _nav_shape(load_patterns(str(path))) == (12,)

    def test_a_partial_row_past_the_grid_is_left_out(self, tmp_path):
        path = write_up(tmp_path / "scan.up2", _patterns(14, "<u2"), grid=SQUARE)
        assert _nav_shape(load_patterns(str(path))) == (3, 4)

    def test_a_hexagonal_file_is_resampled_onto_a_square_grid(self, tmp_path):
        path = write_up(tmp_path / "scan.up2", _patterns(18, "<u2"), grid=HEXAGONAL)
        signal = load_patterns(str(path))
        assert _nav_shape(signal) == (4, 4)
        assert signal.metadata.Spyde.ebsd.hexagonal_grid
        x, y = HEXAGONAL.coordinates()
        index = square_grid_index(x, y, 1.0, HEXAGONAL.y_step, hexagonal=True)
        shown = signal.data[..., 0, 0].compute()
        assert np.array_equal(shown, index)
        # A frame read alone, as the navigator reads one, says the same.
        assert int(signal.data[1, 2].compute()[0, 0]) == index[1, 2]

    def test_nothing_is_read_at_open(self, tmp_path):
        path = write_up(tmp_path / "scan.up2", _patterns(12, "<u2"), grid=SQUARE)
        signal = load_patterns(str(path))
        with open(path, "r+b") as handle:
            handle.seek(42)
            handle.write(b"\0" * (12 * 30 * 2))
        assert not np.any(signal.data[2, 1].compute())

    @pytest.mark.parametrize("name, shape", [("edax_binary.up1", (9,)),
                                             ("edax_binary.up2", (3, 2))])
    def test_kikuchipys_own_files_open(self, name, shape):
        import kikuchipy

        path = Path(kikuchipy.__file__).parent / "data" / "edax_binary" / name
        signal = load_patterns(str(path))
        assert signal.metadata.Signal.signal_type == "EBSD"
        assert _nav_shape(signal) == shape
        assert signal.axes_manager.signal_shape == (60, 60)


# ── through the app ────────────────────────────────────────────────────────────

def _messages_of(messages, kind):
    return [m for m in messages if m.get("type") == kind]


class TestOpeningPatterns:
    def test_a_scan_with_a_grid_opens_as_ebsd_without_asking(self, window, tmp_path):
        session, messages = window["window"], window["messages"]
        path = write_up(tmp_path / "scan.up2", _patterns(12, "<u2"), grid=SQUARE)
        session._load_file_thread(str(path))
        assert not _messages_of(messages, "nav_shape_prompt")
        assert len(session.signal_trees) == 1
        assert quiesce(session)
        root = session.signal_trees[0].root
        assert root.metadata.Signal.signal_type == "EBSD"
        assert _nav_shape(root) == (3, 4)

    def test_a_scan_without_a_grid_asks_for_its_shape(self, window, tmp_path):
        session, messages = window["window"], window["messages"]
        path = write_up(tmp_path / "scan.up1", _patterns(12, "u1"))
        session._load_file_thread(str(path))
        prompts = _messages_of(messages, "nav_shape_prompt")
        assert len(prompts) == 1 and prompts[0]["n_patterns"] == 12
        session._confirm_nav_shape({"nav_shape": [4, 3], "step_size": 0.5,
                                    "units": "um"})
        assert quiesce(session)
        root = session.signal_trees[0].root
        assert root.metadata.Signal.signal_type == "EBSD"
        assert _nav_shape(root) == (4, 3)


def _chips(window_id):
    from spyde.actions import views
    return views._VIEW_DATA[window_id]["order"]


@pytest.fixture(autouse=True)
def _no_chips_from_an_earlier_session():
    """Each test's session numbers its windows from zero, and the chip
    registry is the process's."""
    from spyde.actions import views
    views._VIEW_DATA.clear()


def _orientation_tree(session):
    return next(t for t in session.signal_trees
                if getattr(t, "orientation_map", None) is not None)


def _map_window(tree):
    return next(iter(tree.signal_plots)).window_id


class TestOpeningAnOrientationFile:
    def test_an_ang_opens_as_an_orientation_map_with_its_chips(self, window, tmp_path):
        session = window["window"]
        phase = np.where(np.arange(12) < 6, 1, 2)
        ci = np.linspace(0.2, 0.9, 12)
        ci[5] = -1.0                                  # not indexed
        path = write_ang(tmp_path / "scan.ang", SQUARE, phase=phase, ci=ci)
        session._load_file_thread(str(path))
        assert quiesce(session)

        tree = _orientation_tree(session)
        orientation_map = tree.orientation_map
        assert orientation_map.nav_shape == (4, 3)
        assert [p["name"] for p in orientation_map.phases] == ["Ni", "Ti"]
        assert [p["point_group"] for p in orientation_map.phases] == ["432", "622"]
        phase_index = orientation_map.phase_map()
        assert phase_index[1, 2] == -1                # point 5
        assert phase_index[0, 0] == 0 and phase_index[3, 2] == 1

        assert _chips(_map_window(tree)) == [
            "IPF-X", "IPF-Y", "IPF-Z", "Phase", "Ni", "Ti", "CI", "IQ", "Fit"]
        # The IPF explorer opened beside it, with the X/Y/Z switch.
        assert getattr(tree, "_ipf_window", None) is not None
        # The quality maps are real nodes too, in the file's step.
        nodes = {node.name: node for node in tree.root_node.children.values()}
        fit = nodes["Fit"].signal
        assert fit.axes_manager[0].scale == 0.5
        assert np.isclose(fit.data[1, 1], 1.0 + 0.1 * 4)

    def test_the_ipf_colors_are_the_apps(self, window, tmp_path):
        from spyde.signals.orientation_map import ipf_rgb, orix_phase_from_dict

        session = window["window"]
        session._load_file_thread(str(write_ang(tmp_path / "scan.ang", SQUARE,
                                                phases=PHASES[:1])))
        assert quiesce(session)
        orientation_map = _orientation_tree(session).orientation_map
        quats = orientation_map.quats[..., 0, :].reshape(-1, 4)
        expected = ipf_rgb(quats, orix_phase_from_dict(orientation_map.phases[0]), "z")
        assert np.array_equal(orientation_map.ipf_color_map("z").reshape(-1, 3), expected)

    def test_a_single_phase_has_no_phase_chips(self, window, tmp_path):
        session = window["window"]
        session._load_file_thread(str(write_ang(tmp_path / "scan.ang", SQUARE,
                                                phases=PHASES[:1])))
        assert quiesce(session)
        assert _chips(_map_window(_orientation_tree(session))) == [
            "IPF-X", "IPF-Y", "IPF-Z", "CI", "IQ", "Fit"]

    def test_a_column_that_never_changes_gets_no_chip(self, window, tmp_path):
        session = window["window"]
        session._load_file_thread(str(write_ang(tmp_path / "scan.ang", SQUARE,
                                                ci=np.full(12, 0.8), phases=PHASES[:1])))
        assert quiesce(session)
        assert "CI" not in _chips(_map_window(_orientation_tree(session)))

    def test_a_hexagonal_ang_opens_on_a_square_grid(self, window, tmp_path):
        session = window["window"]
        session._load_file_thread(str(write_ang(tmp_path / "scan.ang", HEXAGONAL,
                                                phases=PHASES[:1])))
        assert quiesce(session)
        tree = _orientation_tree(session)
        assert tree.orientation_map.nav_shape == (4, 4)
        nodes = {node.name: node for node in tree.root_node.children.values()}
        iq = nodes["IQ"].signal
        assert iq.axes_manager[0].scale == iq.axes_manager[1].scale == 1.0
        # IQ is 100 + x: the second row takes the shifted row's x = 0.5, 1.5, 2.5.
        assert np.allclose(iq.data[1], [100.5, 100.5, 101.5, 102.5])

    def test_a_ctf_opens_with_its_own_quality_columns(self, window, tmp_path):
        session = window["window"]
        session._load_file_thread(str(write_ctf(tmp_path / "scan.ctf", rows=3, columns=4)))
        assert quiesce(session)
        tree = _orientation_tree(session)
        assert tree.orientation_map.nav_shape == (3, 4)
        assert (tree.orientation_map.phase_map() == -1).sum() == 3
        assert _chips(_map_window(tree)) == ["IPF-X", "IPF-Y", "IPF-Z", "MAD", "BC", "BS"]

    def test_an_unreadable_file_says_so(self, window, tmp_path):
        session, messages = window["window"], window["messages"]
        path = tmp_path / "broken.ang"
        path.write_text("# nothing here\n")
        session._load_file_thread(str(path))
        assert not session.signal_trees
        errors = [m for m in messages if m.get("type") == "error"]
        assert errors and "broken.ang" in errors[-1]["text"]
        assert os.path.exists(path)
