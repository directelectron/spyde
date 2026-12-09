"""Read EDAX TSL's binary EBSD pattern files (``.up1``, ``.up2``).

The layout, all little-endian: a version-1 header is four 32-bit words —
version, pattern width, pattern height, and the byte offset of the first
pattern. Version 3 and later add one byte, the map's columns and rows (32-bit),
one byte saying whether the grid is hexagonal, and the x and y steps (64-bit
floats), 42 bytes in all. The patterns follow, 8-bit in ``.up1`` and 16-bit in
``.up2``, one after another in scan order.

A version-1 file does not record its grid. It then comes from the orientation
file indexed from the same patterns (see :func:`._grid.find_companion`), which
also gives the detector its pattern center; without one the patterns are read
as a flat stack.

Nothing is read at open but the header. A square grid is read through
RosettaSciIO's per-block memory map; a hexagonal one, resampled onto a square
grid (:func:`._grid.hexagonal_square_index`), through
:func:`read_hexagonal_frames`, which likewise opens the file in whichever
process computes the block, so a task carries the file's name, never its data.
"""
from __future__ import annotations

import logging
import os
import struct

import numpy as np

from ._grid import ScanGrid, find_companion, hexagonal_square_index, holds, read_pattern_center

_logger = logging.getLogger(__name__)

#: Pattern type by extension.
_DTYPES = {".up1": np.dtype("u1"), ".up2": np.dtype("<u2")}
_VERSION_1 = struct.Struct("<4I")             # version, width, height, offset
_VERSION_3 = struct.Struct("<4IB2IB2d")       # ... , extra, columns, rows, hexagonal, steps
#: Each block holds about this many bytes of whole patterns when the caller
#: does not choose the chunks.
_BLOCK_BYTES = 32 << 20


def read_header(path: str) -> dict:
    """The header of *path*, checked against the file's size. Raises
    ``ValueError`` saying what is wrong when the file cannot hold patterns."""
    extension = os.path.splitext(path)[1].lower()
    if extension not in _DTYPES:
        raise ValueError(f"{os.path.basename(path)} is not an .up1 or .up2 file")
    dtype = _DTYPES[extension]
    size = os.path.getsize(path)
    name = os.path.basename(path)
    with open(path, "rb") as handle:
        raw = handle.read(_VERSION_3.size)
    if len(raw) < _VERSION_1.size:
        raise ValueError(f"{name} is {size} bytes, too short for an EDAX pattern header")
    version, width, height, offset = _VERSION_1.unpack_from(raw)
    if not (version == 1 or 3 <= version <= 10):
        raise ValueError(f"{name} has header version {version}; EDAX pattern files are "
                         "version 1 or 3 and later")
    header = {"version": version, "width": width, "height": height, "offset": offset,
              "dtype": dtype, "grid": None}
    if version >= 3:
        if len(raw) < _VERSION_3.size:
            raise ValueError(f"{name} is {size} bytes, too short for a version {version} "
                             "header")
        (_, _, _, _, _, columns, rows, hexagonal,
         x_step, y_step) = _VERSION_3.unpack_from(raw)
        header["grid"] = ScanGrid(rows, columns, columns - 1 if hexagonal else columns,
                                  x_step, y_step, bool(hexagonal))
    header_size = _VERSION_3.size if version >= 3 else _VERSION_1.size
    if width == 0 or height == 0:
        raise ValueError(f"{name} says its patterns are {width} x {height} pixels")
    if not header_size <= offset <= size:
        raise ValueError(f"{name} says its patterns start at byte {offset}, but the file "
                         f"is {size} bytes")
    frame_bytes = width * height * dtype.itemsize
    header["n_patterns"] = (size - offset) // frame_bytes
    if header["n_patterns"] == 0:
        raise ValueError(f"{name} holds no whole {width} x {height} pattern")
    return header


def read_hexagonal_frames(file, pattern_dtype, offset, n_frames, frame_shape, rows, columns_odd,
                          columns_even, block_info=None):
    """One block of a hexagonal scan seen on its square grid: opens *file*,
    reads the nearest measured pattern for each square point in the block."""
    location = block_info[None]["array-location"]
    index = hexagonal_square_index(rows, columns_odd, columns_even)
    block = index[slice(*location[0]), slice(*location[1])]
    patterns = np.memmap(file, dtype=pattern_dtype, mode="r", offset=offset,
                         shape=(n_frames,) + tuple(frame_shape))
    frames = np.asarray(patterns[block.ravel()])
    return frames.reshape(block.shape + tuple(frame_shape))


def _default_chunks(nav_shape, frame_bytes):
    frames = max(1, _BLOCK_BYTES // frame_bytes)
    edge = max(1, int(frames ** (1.0 / len(nav_shape))))
    return tuple(min(edge, int(n)) for n in nav_shape)


def _patterns(path, header, nav_shape, chunks):
    """The dask array of the patterns on *nav_shape*."""
    import dask.array as da
    from dask.base import tokenize
    from rsciio.utils.file import memmap_distributed

    height, width = header["height"], header["width"]
    dtype = header["dtype"]
    frame_bytes = height * width * dtype.itemsize
    if chunks in (None, "auto"):
        chunks = _default_chunks(nav_shape, frame_bytes) + (height, width)
    grid = header.get("square_grid")
    if grid is None or not grid.hexagonal:
        return memmap_distributed(path, dtype, offset=header["offset"],
                                  shape=tuple(nav_shape) + (height, width), chunks=chunks)
    kwargs = dict(file=path, pattern_dtype=dtype, offset=header["offset"],
                  n_frames=grid.n_points, frame_shape=(height, width), rows=grid.rows,
                  columns_odd=grid.columns_odd, columns_even=grid.columns_even)
    shape = tuple(nav_shape) + (height, width)
    chunks = da.core.normalize_chunks(chunks, shape, dtype=dtype)
    return da.map_blocks(
        read_hexagonal_frames, dtype=dtype, chunks=chunks,
        meta=np.empty((0,) * len(shape), dtype),
        name=f"read_hexagonal_frames-{tokenize(path, os.path.getmtime(path), kwargs)}",
        **kwargs)


def file_reader(filename, lazy=False, chunks="auto", **kwds):
    """Read an EDAX ``.up1``/``.up2`` file as EBSD patterns on its scan grid.

    Parameters
    ----------
    lazy : bool
        With ``True`` nothing but the header is read until a block is asked
        for.
    chunks : tuple or "auto"
        Dask chunks; "auto" keeps whole patterns and about 32 MB per block.
    """
    if kwds:
        _logger.debug("EDAX reader ignoring unknown kwargs: %s", sorted(kwds))
    path = str(filename)
    header = read_header(path)
    n_patterns = header["n_patterns"]

    grid, source = header["grid"], "header"
    if grid is not None and not holds(grid, n_patterns):
        grid = None
    companion = find_companion(path, n_patterns)
    if grid is None and companion is not None:
        grid, source = companion.grid, os.path.basename(companion.path)
    if grid is None:
        source = None
    header["square_grid"] = grid

    if grid is None:
        nav_shape, nav_scales = (n_patterns,), [1.0]
    elif grid.hexagonal:
        nav_shape, nav_scales = grid.square_shape(), [grid.x_step] * 2
    else:
        nav_shape, nav_scales = (grid.rows, grid.columns_odd), [grid.y_step, grid.x_step]
    data = _patterns(path, header, nav_shape, chunks)
    if not lazy:
        data = data.compute()

    nav_ndim = len(nav_shape)
    names = ["y", "x"][-nav_ndim:] + ["dy", "dx"]
    axes = [{"size": int(size), "name": name, "scale": float(scale), "offset": 0.0,
             "units": "um" if axis < nav_ndim else "px", "navigate": axis < nav_ndim,
             "index_in_array": axis}
            for axis, (size, name, scale)
            in enumerate(zip(data.shape, names, nav_scales + [1.0, 1.0]))]
    stem = os.path.splitext(os.path.basename(path))[0]
    scan = {
        "data": data,
        "axes": axes,
        "metadata": {
            "General": {"title": stem, "original_filename": os.path.basename(path)},
            "Signal": {"signal_type": "EBSD"},
        },
        "original_metadata": {"edax": {
            "version": header["version"],
            "n_patterns": n_patterns,
            # Where the scan grid came from: "header", an orientation file's
            # name, or None (a flat stack).
            "scan_grid": source,
            "hexagonal_grid": bool(grid is not None and grid.hexagonal),
        }},
    }
    geometry = read_pattern_center(companion.path) if companion is not None else None
    if geometry is not None:
        from kikuchipy.detectors import EBSDDetector

        scan["detector"] = EBSDDetector(shape=(header["height"], header["width"]),
                                        convention="edax", **geometry)
    return [scan]
