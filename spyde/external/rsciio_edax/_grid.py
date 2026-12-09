"""The scan grid an EBSD scan was recorded on, as orientation files state it.

EDAX's ``.ang`` and the Channel Text File (``.ctf``) both record the grid in
their headers, and a pattern file that does not record its own (an EDAX
version-1 header) takes it from the orientation file indexed from it.

EDAX also scans on a hexagonal grid: rows alternate between ``NCOLS_ODD`` and
``NCOLS_EVEN`` points, the shorter rows shifted half a step. Maps here are
square-pixel images, so a hexagonal scan is resampled onto a square grid at the
x step, each square point taking its nearest measured point
(:func:`hexagonal_square_index`). The resampling is computed on the lattice —
in units of the x step, rows ``sqrt(3) / 2`` apart — rather than from the
header's ``YSTEP``, which files round (``0.433``), so a pattern file and its
orientation file always land on the same grid.
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass

import numpy as np

#: Orientation files: EDAX's and the Channel Text File (Oxford, Bruker).
ORIENTATION_EXTENSIONS = (".ang", ".ctf")
#: Row spacing of a hexagonal grid, in units of its x step.
_HEXAGONAL_ROW = np.sqrt(3.0) / 2.0


@dataclass(frozen=True)
class ScanGrid:
    """The grid a scan was recorded on.

    On a hexagonal grid the rows alternate between ``columns_odd`` points
    (the first row, the third, …) and ``columns_even`` points shifted half a
    step to the right. A square grid has the same count in both."""

    rows: int
    columns_odd: int
    columns_even: int
    x_step: float
    y_step: float
    hexagonal: bool = False

    @property
    def n_points(self) -> int:
        odd_rows = (self.rows + 1) // 2
        return odd_rows * self.columns_odd + (self.rows - odd_rows) * self.columns_even

    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """``(x, y)`` of every point, in the order the file stores them."""
        xs, ys = [], []
        for row in range(self.rows):
            shifted = self.hexagonal and row % 2 == 1
            count = self.columns_even if row % 2 == 1 else self.columns_odd
            start = 0.5 * self.x_step if shifted else 0.0
            xs.append(start + self.x_step * np.arange(count))
            ys.append(np.full(count, row * self.y_step))
        return np.concatenate(xs), np.concatenate(ys)

    def square_shape(self) -> tuple[int, int]:
        """``(rows, columns)`` of the square grid the scan is shown on."""
        if not self.hexagonal:
            return self.rows, self.columns_odd
        return hexagonal_square_index(self.rows, self.columns_odd,
                                      self.columns_even).shape


@functools.lru_cache(maxsize=8)
def hexagonal_square_index(rows: int, columns_odd: int, columns_even: int) -> np.ndarray:
    """``(square rows, square columns)`` int64: for each point of the square
    grid a hexagonal scan is shown on, the index (in file order) of its
    nearest measured point.

    The square grid has the hexagonal grid's x step in both directions. The
    nearest point is always in the row just above or just below, so each
    square point compares those two. Cached, because the block readers of one
    file each need it; the result is read-only."""
    square_rows = int(np.rint((rows - 1) * _HEXAGONAL_ROW)) + 1
    grid_y, grid_x = np.mgrid[0:square_rows, 0:columns_odd].astype(float)
    counts = np.where(np.arange(rows) % 2 == 1, columns_even, columns_odd)
    row_start = np.concatenate(([0], np.cumsum(counts)[:-1]))
    best = np.full(grid_x.shape, np.inf)
    index = np.zeros(grid_x.shape, np.int64)
    below = np.floor(grid_y / _HEXAGONAL_ROW).astype(int)
    for row in (below, below + 1):
        row = np.clip(row, 0, rows - 1)
        shift = 0.5 * (row % 2)
        # Half rounds up, so a square point midway between two takes the right one.
        column = np.clip(np.floor(grid_x - shift + 0.5), 0, counts[row] - 1).astype(int)
        distance = (grid_x - column - shift) ** 2 + (grid_y - row * _HEXAGONAL_ROW) ** 2
        nearer = distance < best
        best = np.where(nearer, distance, best)
        index = np.where(nearer, row_start[row] + column, index)
    index.setflags(write=False)
    return index


def square_grid_index(x, y, x_step: float, y_step: float) -> np.ndarray:
    """``(rows, columns)`` int64: for each point of a square grid, the index
    of the measured point (*x*, *y* in file order) on it, or -1 where none
    was measured."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    columns = np.rint((x - x.min()) / x_step).astype(np.int64)
    rows = np.rint((y - y.min()) / y_step).astype(np.int64)
    index = np.full((int(rows.max()) + 1, int(columns.max()) + 1), -1, np.int64)
    index[rows, columns] = np.arange(len(x))
    return index


def _header_lines(path: str, max_lines: int = 5000):
    """The header of an ``.ang`` (``#`` lines) or ``.ctf`` (up to its column
    names), without reading the table below it."""
    lines = []
    is_ang = path.lower().endswith(".ang")
    with open(path, encoding="utf-8", errors="replace") as handle:
        for _ in range(max_lines):
            line = handle.readline()
            if not line:
                break
            if is_ang:
                if not line.startswith("#"):
                    break
                lines.append(line.lstrip("#").strip())
            else:
                lines.append(line.strip())
                if line.split()[:3] == ["Phase", "X", "Y"]:
                    break
    return lines


def _header_values(path: str) -> dict[str, str]:
    """``{key: value}`` for each ``key value`` or ``key: value`` header line;
    the first occurrence of a key wins."""
    values: dict[str, str] = {}
    for line in _header_lines(path):
        parts = line.split(None, 1)
        if not parts:
            continue
        key = parts[0].rstrip(":")
        if key not in values:
            values[key] = parts[1].strip() if len(parts) > 1 else ""
    return values


def read_grid(path: str) -> ScanGrid | None:
    """The scan grid an ``.ang`` or ``.ctf`` header records, or None when it
    records none (or the file cannot be read)."""
    try:
        values = _header_values(path)
        if path.lower().endswith(".ctf"):
            columns, rows = int(values["XCells"]), int(values["YCells"])
            return ScanGrid(rows, columns, columns,
                            float(values["XStep"].replace(",", ".")),
                            float(values["YStep"].replace(",", ".")))
        return ScanGrid(
            rows=int(values["NROWS"]),
            columns_odd=int(values["NCOLS_ODD"]),
            columns_even=int(values["NCOLS_EVEN"]),
            x_step=float(values["XSTEP"]),
            y_step=float(values["YSTEP"]),
            hexagonal=values.get("GRID", "SqrGrid").lower().startswith("hex"),
        )
    except (OSError, KeyError, ValueError, IndexError):
        return None


def read_pattern_center(path: str) -> dict | None:
    """The detector geometry an ``.ang`` header records — ``pc`` in EDAX's
    convention (x*, y*, z*), ``sample_tilt``, ``tilt`` (camera elevation) and
    ``azimuthal`` — or None when it records no pattern center."""
    try:
        values = _header_values(path)
        pc = tuple(float(values[key]) for key in ("x-star", "y-star", "z-star"))
    except (OSError, KeyError, ValueError):
        return None
    if pc[2] <= 0:
        return None
    geometry = {"pc": pc}
    for key, name in (("SampleTiltAngle", "sample_tilt"),
                      ("CameraElevationAngle", "tilt"),
                      ("CameraAzimuthalAngle", "azimuthal")):
        try:
            geometry[name] = float(values[key])
        except (KeyError, ValueError):
            pass
    return geometry


def holds(grid: ScanGrid, n_patterns: int) -> bool:
    """Whether a file of *n_patterns* patterns was scanned on *grid*: every
    point of the grid has a pattern. A file can end in a few patterns past a
    full grid (fewer than one row), which are left out; a grid with points
    the file has no pattern for never matches."""
    return grid.n_points <= n_patterns < grid.n_points + max(1, grid.columns_odd)


def _names_this_scan(name: str, stem: str) -> bool:
    """Whether a file *name* is named after the scan *stem*: the stem itself,
    or the stem followed by ``_`` or ``.`` (``scan_Rescan.ang``) — never a
    longer name that merely starts with it (``scan10.ang`` for ``scan1``)."""
    base = os.path.splitext(name)[0].lower()
    stem = stem.lower()
    return base == stem or base.startswith(stem + "_") or base.startswith(stem + ".")


@dataclass(frozen=True)
class Companion:
    """The orientation file a pattern file takes its grid from."""

    path: str
    grid: ScanGrid


def find_companion(pattern_path: str, n_patterns: int) -> Companion | None:
    """The orientation file indexed from *pattern_path*'s patterns: beside
    it, named after it (:func:`_names_this_scan`), with a grid its
    *n_patterns* patterns fill (:func:`holds`).

    Several such files that agree on the grid are one answer, the exact name
    preferred; ones that disagree are ambiguous, and none is taken."""
    folder = os.path.dirname(os.path.abspath(pattern_path))
    stem = os.path.splitext(os.path.basename(pattern_path))[0]
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return None
    matches = []
    for name in names:
        if (os.path.splitext(name)[1].lower() not in ORIENTATION_EXTENSIONS
                or not _names_this_scan(name, stem)):
            continue
        path = os.path.join(folder, name)
        grid = read_grid(path) if os.path.isfile(path) else None
        if grid is not None and holds(grid, n_patterns):
            exact = os.path.splitext(name)[0].lower() == stem.lower()
            matches.append((not exact, name, Companion(path, grid)))
    if not matches or len({match[2].grid for match in matches}) > 1:
        return None
    return min(matches)[2]
