"""resolve_reader — pick the best FrameReader kind for a (signal, data) pair,
once, at read time (cached by the caller keyed on id(signal) — see
nav_read.py._reader_for). Tries the more specific/faster kinds first, falling
back to the universal one:

  1. binary (memmap_distributed-backed) — fastest, only applies to a base
     signal whose reader used rosettasciio's memmap_distributed utility; and
     its indexed twin for an EDAX hexagonal scan shown on a square grid.
  2/3. source_array (zarr+blosc / HDF5, and any other da.from_array-wrapped
     file-backed source) — reads the one frame straight from the store,
     touching only the storage chunks that hold it.
  4. local_transform (any dask-chunked array) — the universal fallback; works
     for a locality-tagged derived view and for any base signal whose backing
     none of the above recognise.

EVERY specific kind must decline for a DERIVED view (a rebin/crop of a
memmap- or zarr-backed file) rather than read through to the untransformed
source — a dask HighLevelGraph keeps its ancestor layers, so the source's
tasks are still present in a transformed array's graph. Both finders gate on
``data.name`` (the array must BE that layer's output) plus a shape/dtype match;
see their module docstrings. This function is the one place that needs to grow a
branch for a new backing, not any call site.
"""
from __future__ import annotations

import logging

from .readers.binary import (
    BinaryReader, IndexedBinaryReader, find_hexagonal_source, find_memmap_source,
)
from .readers.local_transform import LocalTransformReader
from .readers.source_array import SourceArrayReader, find_source_array

log = logging.getLogger(__name__)


def resolve_reader(signal, data, block_cache=None):
    """``block_cache`` is the owning Plot's shared :class:`BlockCache`, handed to
    the reader kinds that decode whole nav-chunks (zarr/HDF5, derived views) so
    their blocks share ONE byte budget instead of each keeping a private
    one-entry memo. BinaryReader ignores it — it reads exactly the frames asked
    for and has no chunk to cache."""
    kwargs = find_memmap_source(data)
    if kwargs is not None:
        try:
            return BinaryReader(signal, data, kwargs)
        except Exception:
            # The finder matched, so this kind was expected to work. Falling
            # through is correct, but it costs read speed for the life of the
            # signal, so it must not happen quietly.
            log.warning(
                "BinaryReader matched but would not build; falling back to a "
                "slower reader for this signal.", exc_info=True,
            )

    kwargs = find_hexagonal_source(data)
    if kwargs is not None:
        try:
            return IndexedBinaryReader(signal, data, kwargs)
        except Exception:
            log.warning(
                "IndexedBinaryReader matched but would not build; falling back to "
                "a slower reader for this signal.", exc_info=True,
            )

    source = find_source_array(data)
    if source is not None:
        try:
            return SourceArrayReader(signal, data, source, block_cache=block_cache)
        except Exception:
            log.warning(
                "SourceArrayReader matched but would not build; falling back to "
                "the universal reader for this signal.", exc_info=True,
            )

    try:
        return LocalTransformReader(signal, data, block_cache=block_cache)
    except Exception:
        # No reader at all: every frame read for this signal now goes the slow
        # way round, which looks like a mysterious performance cliff.
        log.warning(
            "No frame reader could be built; this signal will read without the "
            "array cache.", exc_info=True,
        )
        return None
