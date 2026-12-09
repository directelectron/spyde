"""EBSD files that are not HyperSpy's own formats: EDAX's patterns (``.up1``,
``.up2``) open as a lazy EBSD signal on their scan grid, through SpyDE's
RosettaSciIO plugin, and orientation files (``.ang``, ``.ctf``) open as an
orientation-map window.

The pattern files are written here in EDAX's layout — a version-1 header is
four 32-bit words (version, width, height, offset to the patterns); version 3
adds a byte, the map's columns and rows, whether the grid is hexagonal and the
two steps — and the orientation files in EDAX's and Oxford's text layouts. The
two files kikuchipy ships are opened as well, and compared with kikuchipy's own
reader pixel for pixel.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from spyde.backend._session_files import FileLoaderMixin
from spyde.external.rsciio_edax._api import read_header
from spyde.external.rsciio_edax._grid import (
    ScanGrid, find_companion, hexagonal_square_index, read_grid, read_pattern_center,
    square_grid_index,
)
from spyde.tests.migrated._async import quiesce

PATTERN = (6, 5)        # (height, width) of one pattern: not square, so a transpose shows


@pytest.fixture(scope="module", autouse=True)
def _readers_registered():
    """The EDAX plugin is registered with RosettaSciIO at startup, exactly as
    the app's load path ensures."""
    from spyde.backend.heavy_imports import ensure_heavy_imports
    ensure_heavy_imports()


def _patterns(n: int, dtype) -> np.ndarray:
    """*n* patterns, each filled with its own index, so a pattern read back
    says which one it is."""
    return (np.arange(n)[:, None, None] * np.ones(PATTERN)).astype(dtype)


def write_up(path, patterns: np.ndarray, *, grid: ScanGrid | None = None,
             version: int | None = None, offset: int | None = None) -> Path:
    """An EDAX pattern file: version 1 without *grid*, version 3 with it."""
    height, width = patterns.shape[1:]
    with open(path, "wb") as handle:
        if grid is None:
            np.array([version or 1, width, height, 16 if offset is None else offset],
                     "<u4").tofile(handle)
        else:
            np.array([version or 3, width, height, 42 if offset is None else offset],
                     "<u4").tofile(handle)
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
              pattern_center=None, euler=None, y_step_text=None) -> Path:
    """An EDAX ``.ang`` on *grid*: Euler angles (radians) that vary across the
    map unless given, IQ rising along each row, a CI per point (``-1`` = not
    indexed), and *phase* the 1-based phase per point."""
    x, y = grid.coordinates()
    n = len(x)
    phase = np.ones(n, int) if phase is None else np.asarray(phase)
    ci = np.linspace(0.2, 0.9, n) if ci is None else np.asarray(ci, float)
    if euler is None:
        euler = np.column_stack((0.3 + 0.01 * np.arange(n), np.full(n, 0.5),
                                 0.2 + 0.02 * np.arange(n)))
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
              f"XSTEP: {grid.x_step}", f"YSTEP: {y_step_text or grid.y_step}",
              f"NCOLS_ODD: {grid.columns_odd}", f"NCOLS_EVEN: {grid.columns_even}",
              f"NROWS: {grid.rows}"]
    with open(path, "w") as handle:
        handle.write("".join(f"# {line}\n" for line in lines) + "#\n")
        for i in range(n):
            row = tuple(euler[i]) + (x[i], y[i], 100.0 + x[i], ci[i], phase[i], 0.0,
                                     1.0 + 0.1 * i)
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


def _open(path):
    signal = FileLoaderMixin.load_aligned(str(path))
    return signal[0] if isinstance(signal, list) else signal


def _nav_shape(signal):
    return tuple(signal.axes_manager.navigation_shape)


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
        index = square_grid_index(x, y, SQUARE.x_step, SQUARE.y_step)
        assert index.shape == (4, 3)
        assert np.array_equal(index.ravel(), np.arange(12))

    def test_a_hexagonal_grid_takes_the_nearest_point(self):
        index = hexagonal_square_index(HEXAGONAL.rows, HEXAGONAL.columns_odd,
                                       HEXAGONAL.columns_even)
        # Square at the x step: rows 0..3 cover the scan's 3.46 height.
        assert index.shape == (4, 4)
        x, y = HEXAGONAL.coordinates()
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


# ── which orientation file a pattern file takes its grid from ──────────────────

class TestTheCompanion:
    def test_a_longer_name_is_another_scan(self, tmp_path):
        write_ang(tmp_path / "scan10.ang", SQUARE)
        assert find_companion(str(tmp_path / "scan1.up2"), 12) is None

    def test_a_suffix_after_an_underscore_is_this_scan_whatever_the_case(self, tmp_path):
        write_ang(tmp_path / "SCAN_Rescan.ANG", SQUARE)
        companion = find_companion(str(tmp_path / "scan.up2"), 12)
        assert companion is not None and companion.grid == SQUARE

    def test_two_that_disagree_are_ambiguous(self, tmp_path):
        write_ang(tmp_path / "scan_a.ang", SQUARE)
        write_ang(tmp_path / "scan_b.ang", ScanGrid(3, 4, 4, 0.5, 0.5))
        assert find_companion(str(tmp_path / "scan.up2"), 12) is None

    def test_two_that_agree_are_one_and_the_exact_name_is_taken(self, tmp_path):
        write_ang(tmp_path / "scan_Rescan.ang", SQUARE)
        write_ang(tmp_path / "scan.ang", SQUARE)
        companion = find_companion(str(tmp_path / "scan.up2"), 12)
        assert os.path.basename(companion.path) == "scan.ang"

    def test_a_grid_with_points_the_file_has_no_pattern_for_never_matches(self, tmp_path):
        write_ang(tmp_path / "scan.ang", SQUARE)
        assert find_companion(str(tmp_path / "scan.up2"), 11) is None

    def test_a_few_extra_patterns_past_a_full_grid_are_allowed_but_not_a_row(self, tmp_path):
        write_ang(tmp_path / "scan.ang", SQUARE)
        assert find_companion(str(tmp_path / "scan.up2"), 14) is not None
        assert find_companion(str(tmp_path / "scan.up2"), 15) is None


# ── the patterns ───────────────────────────────────────────────────────────────

class TestThePatterns:
    def test_a_version_3_file_opens_on_its_own_grid(self, tmp_path):
        path = write_up(tmp_path / "scan.up2", _patterns(12, "<u2"), grid=SQUARE)
        signal = _open(path)
        assert type(signal).__name__ == "LazyEBSD"
        assert signal.metadata.Signal.signal_type == "EBSD"
        assert _nav_shape(signal) == (3, 4)           # (columns, rows)
        assert signal.axes_manager.signal_shape == (5, 6)
        assert signal.axes_manager["x"].scale == 0.5
        assert int(signal.data[2, 1].compute()[0, 0]) == 2 * 3 + 1

    def test_a_version_1_file_takes_its_grid_and_detector_from_the_ang(self, tmp_path):
        path = write_up(tmp_path / "scan.up1", _patterns(12, "u1"))
        write_ang(tmp_path / "scan_Rescan.ang", SQUARE, pattern_center=(0.5, 0.7, 0.6))
        signal = _open(path)
        assert signal.data.dtype == np.uint8
        assert _nav_shape(signal) == (3, 4)
        assert int(signal.data[3, 2].compute()[0, 0]) == 11
        # Bruker's convention, worked by hand from EDAX's (x*, y*, z*) =
        # (0.5, 0.7, 0.6) on a 5-wide, 6-high detector: x* as it is; y* is
        # measured up from the bottom, so 1 - 0.7; z* is a share of the
        # width, so 0.6 x 5 / 6 of the height.
        assert np.allclose(signal.detector.pc_average, (0.5, 0.3, 0.5))
        assert signal.detector.tilt == 10.0 and signal.detector.sample_tilt == 70.0

    def test_another_scans_ang_is_not_taken(self, tmp_path):
        path = write_up(tmp_path / "scan1.up2", _patterns(12, "<u2"))
        write_ang(tmp_path / "scan10.ang", SQUARE)
        assert _nav_shape(_open(path)) == (12,)

    def test_a_partial_row_past_the_grid_is_left_out(self, tmp_path):
        path = write_up(tmp_path / "scan.up2", _patterns(14, "<u2"), grid=SQUARE)
        assert _nav_shape(_open(path)) == (3, 4)

    def test_a_hexagonal_file_is_resampled_onto_a_square_grid(self, tmp_path):
        path = write_up(tmp_path / "scan.up2", _patterns(18, "<u2"), grid=HEXAGONAL)
        signal = _open(path)
        assert _nav_shape(signal) == (4, 4)
        assert signal.original_metadata.edax.hexagonal_grid
        index = hexagonal_square_index(5, 4, 3)
        assert np.array_equal(signal.data[..., 0, 0].compute(), index)
        assert int(signal.data[1, 2].compute()[0, 0]) == index[1, 2]

    def test_the_hexagonal_map_and_its_patterns_share_one_grid(self, tmp_path):
        """The .ang's YSTEP is rounded the way EDAX writes it; the square grid
        the map lands on is still the one the patterns land on."""
        from spyde.signals.orientation_map import read_orientation_file

        patterns = _open(write_up(tmp_path / "scan.up2", _patterns(18, "<u2"),
                                  grid=HEXAGONAL))
        opened = read_orientation_file(str(write_ang(
            tmp_path / "scan.ang", HEXAGONAL, phases=PHASES[:1], y_step_text="0.866")))
        # IQ is 100 + x of the point shown, so it names the point.
        iq = dict(opened.quality)["IQ"]
        x, _ = HEXAGONAL.coordinates()
        shown = patterns.data[..., 0, 0].compute()
        assert opened.phase_index.shape == shown.shape
        assert np.allclose(iq, 100.0 + x[shown])

    def test_nothing_is_read_at_open(self, tmp_path):
        path = write_up(tmp_path / "scan.up2", _patterns(12, "<u2"), grid=SQUARE)
        signal = _open(path)
        with open(path, "r+b") as handle:
            handle.seek(42)
            handle.write(b"\0" * (12 * 30 * 2))
        assert not np.any(signal.data[2, 1].compute())

    @pytest.mark.parametrize("name", ["edax_binary.up1", "edax_binary.up2"])
    def test_kikuchipys_own_files_read_as_kikuchipy_reads_them(self, name):
        import kikuchipy as kp

        path = Path(kp.__file__).parent / "data" / "edax_binary" / name
        ours = _open(path).data.compute()
        theirs = kp.load(path).data            # one long row for the hexagonal one
        theirs = theirs.reshape(-1, *theirs.shape[-2:])
        if name.endswith(".up2"):
            # kikuchipy's dummy file is "hexagonal" with 3 columns and 3 rows:
            # EDAX's layout puts 3 + 2 + 3 points on it.
            index = hexagonal_square_index(3, 3, 2)
            assert np.array_equal(ours, theirs[index])
        else:
            assert np.array_equal(ours, theirs)
        assert ours.shape[-2:] == (60, 60)

    def test_a_non_square_file_reads_as_kikuchipy_reads_it(self, tmp_path):
        import kikuchipy as kp

        patterns = np.random.default_rng(0).integers(0, 60000, (12,) + PATTERN,
                                                     dtype=np.uint16)
        path = write_up(tmp_path / "scan.up2", patterns, grid=SQUARE)
        assert np.array_equal(_open(path).data.compute(), kp.load(path).data)
        assert np.array_equal(_open(path).data.compute(),
                              patterns.reshape(4, 3, *PATTERN))


class TestMalformedFiles:
    @pytest.mark.parametrize("contents, says", [
        (b"", "too short"),
        (b"\x01\x00\x00", "too short"),
        (np.array([2, 5, 6, 16], "<u4").tobytes() + bytes(60), "version 2"),
        (np.array([1, 0, 6, 16], "<u4").tobytes() + bytes(60), "0 x 6"),
        (np.array([1, 5, 6, 9999], "<u4").tobytes() + bytes(60), "byte 9999"),
        (np.array([1, 5, 6, 4], "<u4").tobytes() + bytes(60), "byte 4"),
        (np.array([1, 5, 6, 16], "<u4").tobytes() + bytes(29), "no whole 5 x 6"),
        (np.array([3, 5, 6, 42], "<u4").tobytes() + bytes(10), "version 3 header"),
    ])
    def test_a_file_that_cannot_hold_patterns_says_why(self, tmp_path, contents, says):
        path = tmp_path / "bad.up1"
        path.write_bytes(contents)
        with pytest.raises(ValueError, match=says):
            read_header(str(path))

    def test_the_app_shows_the_reason(self, window, tmp_path):
        session, messages = window["window"], window["messages"]
        path = tmp_path / "bad.up2"
        path.write_bytes(np.array([1, 5, 6, 9999], "<u4").tobytes())
        session._load_file_thread(str(path))
        assert not session.signal_trees
        errors = [m for m in messages if m.get("type") == "error"]
        assert errors and "byte 9999" in errors[-1]["text"]


class TestHexagonalReadsAreBlockWise:
    """A hexagonal scan's blocks carry the file's name, never its data: a
    memory map pickles as a full array, so wrapping one would ship the
    whole file to every worker."""

    def _hexagonal(self, tmp_path):
        rows, odd, even = 30, 30, 29
        grid = ScanGrid(rows, odd, even, 1.0, np.sqrt(3) / 2, hexagonal=True)
        patterns = (np.arange(grid.n_points)[:, None, None]
                    * np.ones((64, 64))).astype("<u2")
        return _open(write_up(tmp_path / "scan.up2", patterns, grid=grid)), grid

    def test_the_graph_pickles_small(self, tmp_path):
        import cloudpickle

        signal, _ = self._hexagonal(tmp_path)
        assert os.path.getsize(tmp_path / "scan.up2") > 7_000_000
        graph = dict(signal.data.__dask_graph__())
        assert len(cloudpickle.dumps(graph)) < 100_000

    def test_a_process_cluster_reads_a_frame(self, tmp_path):
        from dask.distributed import Client, LocalCluster

        signal, grid = self._hexagonal(tmp_path)
        index = hexagonal_square_index(grid.rows, grid.columns_odd, grid.columns_even)
        with LocalCluster(n_workers=1, threads_per_worker=1, processes=True,
                          dashboard_address=None) as cluster, Client(cluster) as client:
            frame = client.compute(signal.data[7, 11]).result()
        assert int(frame[0, 0]) == index[7, 11]

    def test_the_frame_cache_reads_it_block_wise(self, tmp_path):
        from spyde.array_cache.readers.binary import IndexedBinaryReader
        from spyde.array_cache.resolve import resolve_reader

        signal, grid = self._hexagonal(tmp_path)
        reader = resolve_reader(signal, signal.data)
        assert isinstance(reader, IndexedBinaryReader)
        index = hexagonal_square_index(grid.rows, grid.columns_odd, grid.columns_even)
        assert int(reader.read_frame((9, 4))[0, 0]) == index[9, 4]
        reader.close()


def test_the_registration_matches_the_plugins_specification():
    import yaml

    from spyde.external.rosettasciio import edax_format
    import spyde.external.rsciio_edax as plugin

    specification = yaml.safe_load(
        (Path(plugin.__file__).parent / "specifications.yaml").read_text())
    for key, value in specification.items():
        assert edax_format._SPEC[key] == value, key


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

    @pytest.mark.parametrize("companions", [(), ("scan_a.ang", "scan_b.ang")])
    def test_a_scan_without_a_grid_asks_for_its_shape(self, window, tmp_path, companions):
        session, messages = window["window"], window["messages"]
        for name, grid in zip(companions, (SQUARE, ScanGrid(3, 4, 4, 0.5, 0.5))):
            write_ang(tmp_path / name, grid)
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


class TestOrientationFilesAreNotDatasets:
    def test_the_lists_split(self):
        from spyde.backend._session_files import (
            DATASET_EXTS, ORIENTATION_EXTS, SUPPORTED_EXTS,
        )
        assert set(ORIENTATION_EXTS) == {".ang", ".ctf"}
        assert not set(ORIENTATION_EXTS) & set(DATASET_EXTS)
        assert set(SUPPORTED_EXTS) == set(DATASET_EXTS) | set(ORIENTATION_EXTS)

    def test_a_stack_refuses_one(self, window, tmp_path):
        session, messages = window["window"], window["messages"]
        paths = [str(write_ang(tmp_path / f"scan{i}.ang", SQUARE)) for i in range(2)]
        session.open_stack(paths)
        errors = _messages_of(messages, "error")
        assert errors and "scan0.ang" in errors[-1]["text"]

    def test_a_multi_angle_acquisition_refuses_one(self, window, tmp_path):
        session, messages = window["window"], window["messages"]
        paths = [str(write_ang(tmp_path / f"scan{i}.ang", SQUARE)) for i in range(2)]
        session.open_multiangle(paths, [0.0, 1.0], [0.0, 90.0])
        errors = _messages_of(messages, "error")
        assert errors and "scan0.ang" in errors[-1]["text"]

    def test_the_multi_angle_loader_marks_one_unusable(self, tmp_path):
        from spyde.backend._session_multiangle_loader import LoaderMember, _probe_member

        path = str(write_ang(tmp_path / "scan.ang", SQUARE))
        member = LoaderMember(path=path, name="scan.ang")
        _probe_member(None, member, {})
        assert member.load_error and "not a supported dataset" in member.load_error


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

    def test_the_ipf_frame_is_the_files(self, tmp_path):
        """Known orientations, colored by hand. Bunge (0, 0, 0) puts every
        sample axis on a cube axis: red in X, Y and Z. Bunge (0, 45°, 0)
        turns the crystal 45° about sample X: X stays on [100] (red) while Y
        and Z land on <110> (green). A frame turned 90° about Z would swap the
        X and Y maps of the second point."""
        from spyde.signals.orientation_map import read_orientation_file

        grid = ScanGrid(1, 2, 2, 1.0, 1.0)
        euler = np.array([[0.0, 0.0, 0.0], [0.0, np.pi / 4, 0.0]])
        opened = read_orientation_file(str(write_ang(
            tmp_path / "known.ang", grid, phases=PHASES[:1], euler=euler)))
        red, green = 0, 1
        expected = {"x": (red, red), "y": (red, green), "z": (red, green)}
        for direction, channels in expected.items():
            rgb = opened.orientation_map.ipf_color_map(direction)[0].astype(int)
            for point, channel in enumerate(channels):
                assert np.argmax(rgb[point]) == channel, (direction, point, rgb[point])
                assert rgb[point][channel] > 200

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
        # IQ is 100 + x: the second row takes the shifted row's x = 0.5, 1.5,
        # 2.5, a point midway between two taking the right one.
        assert np.allclose(iq.data[1], [100.5, 101.5, 102.5, 102.5])

    def test_a_ctf_opens_with_its_own_quality_columns(self, window, tmp_path):
        session = window["window"]
        session._load_file_thread(str(write_ctf(tmp_path / "scan.ctf", rows=3, columns=4)))
        assert quiesce(session)
        tree = _orientation_tree(session)
        assert tree.orientation_map.nav_shape == (3, 4)
        assert (tree.orientation_map.phase_map() == -1).sum() == 3
        assert _chips(_map_window(tree)) == ["IPF-X", "IPF-Y", "IPF-Z", "MAD", "BC", "BS"]

    def test_the_busy_text_says_what_is_slow(self, window, tmp_path):
        session, messages = window["window"], window["messages"]
        path = write_ang(tmp_path / "scan.ang", SQUARE, phases=PHASES[:1])
        session.open_file(str(path))
        busy = [m for m in _messages_of(messages, "loading") if m.get("busy")]
        assert busy and busy[0]["text"].startswith("Reading orientations from scan.ang")
        assert quiesce(session)

    def test_an_unreadable_file_says_so(self, window, tmp_path):
        session, messages = window["window"], window["messages"]
        path = tmp_path / "broken.ang"
        path.write_text("# nothing here\n")
        session._load_file_thread(str(path))
        assert not session.signal_trees
        errors = [m for m in messages if m.get("type") == "error"]
        assert errors and "broken.ang" in errors[-1]["text"]
