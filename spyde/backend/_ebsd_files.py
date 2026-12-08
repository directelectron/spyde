"""
_ebsd_files.py — EBSD files that are not HyperSpy formats.

EDAX's pattern files (``.up1`` for 8-bit patterns, ``.up2`` for 16-bit) open as
a lazy kikuchipy EBSD signal, memory-mapped so a frame is read only when it is
asked for. The orientation files (EDAX ``.ang``, Oxford/Bruker ``.ctf``) are
small text tables; :mod:`spyde.actions.orientation_file` opens them as
orientation maps, and they also say what grid a pattern file was scanned on.

A pattern file only sometimes records its own grid: a version-3 header carries
the column and row counts, a version-1 header (what DE-Server writes) carries
neither. Without them the grid comes from the orientation file indexed from the
same patterns, which sits beside them under the same name; without that, the
patterns open as a flat stack and the open-time prompt asks for the shape.

EDAX also scans on a hexagonal grid: rows alternate between ``NCOLS_ODD`` and
``NCOLS_EVEN`` points, the shorter rows shifted half a step. SpyDE's maps and
navigators are square-pixel images, so a hexagonal scan is resampled onto a
square grid with the scan's x step in both directions, each square point taking
the nearest measured one. Patterns are not interpolated or copied: the square
grid indexes into the file.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np

#: EDAX's pattern files: 8-bit and 16-bit patterns.
PATTERN_EXTS = (".up1", ".up2")
#: Orientation files: EDAX's and the Channel Text File (Oxford, Bruker).
ORIENTATION_EXTS = (".ang", ".ctf")


@dataclass(frozen=True)
class ScanGrid:
    """The grid a scan was recorded on, as an ``.ang`` header states it.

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


def _header_lines(path: str, max_lines: int = 5000):
    """The header of an ``.ang`` (``#`` lines) or ``.ctf`` (up to its column
    names), without reading the table below it."""
    lines = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for _ in range(max_lines):
            line = handle.readline()
            if not line:
                break
            if path.lower().endswith(".ang"):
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


def square_grid_index(x, y, x_step: float, y_step: float,
                      hexagonal: bool) -> np.ndarray:
    """``(rows, columns)`` int64: for each point of a square grid, the index
    of the measured point (*x*, *y* in file order) it shows, or -1 where none
    was measured.

    A square scan maps point for point. A hexagonal one is resampled onto a
    grid with *x_step* in both directions, each square point taking its nearest
    measured point — EDAX's own hexagonal-to-square conversion."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    x0, y0 = float(x.min()), float(y.min())
    if not hexagonal:
        columns = np.rint((x - x0) / x_step).astype(np.int64)
        rows = np.rint((y - y0) / y_step).astype(np.int64)
        index = np.full((int(rows.max()) + 1, int(columns.max()) + 1), -1, np.int64)
        index[rows, columns] = np.arange(len(x))
        return index
    from scipy.spatial import cKDTree

    n_columns = int(np.rint((x.max() - x0) / x_step)) + 1
    n_rows = int(np.rint((y.max() - y0) / x_step)) + 1
    grid_y, grid_x = np.mgrid[0:n_rows, 0:n_columns].astype(float) * x_step
    _, nearest = cKDTree(np.column_stack((x - x0, y - y0))).query(
        np.column_stack((grid_x.ravel(), grid_y.ravel())))
    return nearest.reshape(n_rows, n_columns).astype(np.int64)


@dataclass(frozen=True)
class _Companion:
    path: str
    grid: ScanGrid


def find_companion(pattern_path: str, n_patterns: int) -> _Companion | None:
    """The orientation file indexed from *pattern_path*'s patterns: beside it,
    named after it (``scan.up2`` → ``scan.ang``, or ``scan_Rescan.ang``), and
    with a grid that *n_patterns* patterns fill. The exact name is tried first."""
    folder = os.path.dirname(os.path.abspath(pattern_path))
    stem = os.path.splitext(os.path.basename(pattern_path))[0]
    candidates = [os.path.join(folder, stem + ext) for ext in ORIENTATION_EXTS]
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        names = []
    candidates += [os.path.join(folder, name) for name in names
                   if name.startswith(stem)
                   and os.path.splitext(name)[1].lower() in ORIENTATION_EXTS]
    for candidate in dict.fromkeys(candidates):
        if not os.path.isfile(candidate):
            continue
        grid = read_grid(candidate)
        if grid is not None and _holds(grid, n_patterns):
            return _Companion(candidate, grid)
    return None


class HexagonalPatterns:
    """A hexagonal scan's patterns, seen on the square grid
    :func:`square_grid_index` resamples it onto: ``(rows, columns, height,
    width)``, each square point reading its nearest measured pattern from the
    memory-mapped file. Indexes like a NumPy array, so dask can wrap it."""

    def __init__(self, patterns: np.memmap, index: np.ndarray):
        self.patterns = patterns
        self.index = index
        self.shape = tuple(index.shape) + tuple(patterns.shape[1:])
        self.dtype = patterns.dtype
        self.ndim = len(self.shape)

    def __dask_tokenize__(self):
        return ("HexagonalPatterns", self.patterns.filename, self.patterns.offset,
                self.patterns.shape, self.index.tobytes())

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        if any(part is Ellipsis for part in key):
            at = next(i for i, part in enumerate(key) if part is Ellipsis)
            fill = (slice(None),) * (self.ndim - len(key) + 1)
            key = key[:at] + fill + key[at + 1:]
        key = key + (slice(None),) * (self.ndim - len(key))
        positions = self.index[key[0], key[1]]
        flat = np.asarray(positions).ravel()
        frames = np.asarray(self.patterns[flat])
        frames = frames.reshape(np.shape(positions) + self.patterns.shape[1:])
        return frames[(Ellipsis,) + key[2:]]


def _holds(grid: ScanGrid, n_patterns: int) -> bool:
    """Whether a file of *n_patterns* patterns was scanned on *grid*. A file
    can end in a partial row's worth of extra patterns past the grid, which
    are left out."""
    return grid.n_points <= n_patterns < grid.n_points + max(1, grid.columns_odd)


def load_patterns(path: str, chunks=None):
    """*path*'s patterns as a lazy kikuchipy ``LazyEBSD``, on the grid the
    file records, else the grid its orientation file records, else as a flat
    stack (which the open-time prompt then asks the shape of). The detector
    takes the orientation file's pattern center and tilts when it has them.

    *chunks* blocks the dask array (by default whole patterns, as many per
    block as the loader's chunk target holds). Nothing is read but the header: a square grid is read through
    the same per-block memory map as an MRC, a hexagonal one through
    :class:`HexagonalPatterns`."""
    import dask.array as da
    import kikuchipy as kp
    from dask.base import tokenize
    from kikuchipy.io.plugins.edax_binary._api import EDAXBinaryFileReader
    from rsciio.utils.file import memmap_distributed

    with open(path, "rb") as handle, warnings.catch_warnings():
        # kikuchipy warns that it cannot shape a hexagonal grid; this does.
        warnings.simplefilter("ignore", UserWarning)
        reader = EDAXBinaryFileReader(handle)
        header = reader.read_header()
        dtype = np.dtype(reader.dtype)
        version = int(reader.version)
    height, width = int(header["sy"]), int(header["sx"])
    offset = int(header["pattern_offset"])
    frame_bytes = height * width * dtype.itemsize
    n_patterns = (os.path.getsize(path) - offset) // frame_bytes

    grid = None
    if version >= 3:
        # kikuchipy reports a hexagonal file as one long row; its header has
        # the odd rows' column count and the row count.
        with open(path, "rb") as handle:
            handle.seek(17)
            columns, rows = (int(v) for v in np.fromfile(handle, "<u4", 2))
        hexagonal = bool(header["is_hex"])
        recorded = ScanGrid(rows, columns, columns - 1 if hexagonal else columns,
                            float(header["dx"]), float(header["dy"]), hexagonal)
        if _holds(recorded, n_patterns):
            grid = recorded
    companion = find_companion(path, n_patterns)
    if grid is None and companion is not None:
        grid = companion.grid

    if grid is None:
        nav_shape, nav_scales = (n_patterns,), [1.0]
    elif grid.hexagonal:
        x, y = grid.coordinates()
        index = square_grid_index(x, y, grid.x_step, grid.y_step, hexagonal=True)
        nav_shape, nav_scales = index.shape, [grid.x_step] * 2
    else:
        nav_shape, nav_scales = (grid.rows, grid.columns_odd), [grid.y_step, grid.x_step]
    shape = tuple(int(n) for n in nav_shape) + (height, width)
    if chunks is None:
        from spyde.backend._session_files import FileLoaderMixin, nav_chunk_edge
        edge = min(FileLoaderMixin._NAV_CHUNK_MAX,
                   nav_chunk_edge(frame_bytes, FileLoaderMixin._CHUNK_TARGET_BYTES,
                                  len(nav_shape)))
        chunks = (edge,) * len(nav_shape) + (height, width)

    if grid is not None and grid.hexagonal:
        patterns = np.memmap(path, dtype=dtype, mode="r", offset=offset,
                             shape=(grid.n_points, height, width))
        source = HexagonalPatterns(patterns, index)
        # Named here: dask would otherwise hash the source to name it.
        data = da.from_array(source, chunks=chunks,
                             name=f"array-{tokenize(source)}")
    else:
        data = memmap_distributed(path, dtype, offset=offset, shape=shape,
                                  chunks=chunks)

    nav_ndim = len(nav_shape)
    names = ["y", "x"][-nav_ndim:] + ["dy", "dx"]
    axes = [{"size": int(size), "name": name, "scale": float(scale),
             "offset": 0.0, "units": "um" if axis < nav_ndim else "px"}
            for axis, (size, name, scale)
            in enumerate(zip(shape, names, nav_scales + [1.0, 1.0]))]
    signal = kp.signals.LazyEBSD(data, axes=axes)
    signal.metadata.General.title = os.path.splitext(os.path.basename(path))[0]
    signal.metadata.General.original_filename = os.path.basename(path)
    if grid is not None and grid.hexagonal:
        signal.metadata.set_item("Spyde.ebsd.hexagonal_grid", True)

    geometry = read_pattern_center(companion.path) if companion is not None else None
    if geometry is not None:
        signal.detector = kp.detectors.EBSDDetector(
            shape=(height, width), convention="edax", **geometry)
    return signal
