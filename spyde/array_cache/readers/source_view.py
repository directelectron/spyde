"""Reader kind 7: a dataset that is a VIEW of another — Crop and scan Rebin.

Crop and Rebin-the-scan open their result as a new dataset (its scan grid
differs from the source's navigator). Its data is a lazy slice or rebin of the
source's, and asking dask for one of its frames decodes the whole enclosing
source chunk and re-runs the graph: on a compressed .zspy that measured 2.4 s a
frame, where the source's own frame is ~2 ms once its block is cached.

So the view keeps a link to its source (:class:`SourceView`, set where Crop and
Rebin build it) and its frames come from the SOURCE's reader — the same reader,
the same block cache, the same speed as scrubbing the source:

* each output scan point maps to one source point (a crop: an offset) or to a
  block of them (a scan rebin: summed, through the source reader's own
  ``sum_points``);
* the detector side is a per-frame numpy function of the source's frame: a
  slice (crop) or block sums (rebin).

Both are linear, so a region of the view is the source's region summed once and
transformed once. A link that does not reproduce the view's own shape is
refused, and the view falls back to its dask graph: a wrong frame is worse than
a slow one.
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceView:
    """How a view's data is made from its *source* signal, axis by axis in
    DATA order (slowest first, as ``signal.data`` is laid out):

    * ``navigation_start``, ``navigation_factor``: output scan index ``i`` covers source
      indices ``navigation_start + i * navigation_factor`` up to ``+ navigation_factor`` (a crop has
      factor 1; a rebin start 0);
    * ``signal_slices``: the detector slice taken from each source frame;
    * ``signal_factor``: the detector bins summed after the slice."""

    source: object
    navigation_start: tuple[int, ...]
    navigation_factor: tuple[int, ...]
    signal_slices: tuple[slice, ...]
    signal_factor: tuple[int, ...]

    def source_points(self, indices) -> np.ndarray:
        """``(N, navigation_dimension)`` the source points output point *indices* covers."""
        ranges = [range(start + int(i) * factor, start + (int(i) + 1) * factor)
                  for i, start, factor in zip(indices, self.navigation_start, self.navigation_factor)]
        return np.array(list(itertools.product(*ranges)), dtype=np.int64)

    def frame(self, source_frame):
        """The view's detector frame from a source frame (or a sum of them)."""
        frame = np.asarray(source_frame)[self.signal_slices]
        if frame.size < np.asarray(source_frame).size:
            # A slice would keep the whole source frame alive in the frame
            # cache, which counts only the slice's bytes.
            frame = frame.copy()
        if any(factor > 1 for factor in self.signal_factor):
            shape = []
            for size, factor in zip(frame.shape, self.signal_factor):
                shape += [size // factor, factor]
            frame = frame.reshape(shape).sum(axis=tuple(range(1, 2 * len(self.signal_factor), 2)))
        return frame


def attach_source_view(view_signal, source_signal, *, navigation_start=None,
                       navigation_factor=None, signal_slices=None,
                       signal_factor=None) -> None:
    """Record on *view_signal* that it is a view of *source_signal* (all in
    DATA order). Missing parts mean "unchanged".

    Only a lazy view is linked: an eager one already holds its frames and is
    read from memory, so a link would only keep the source's array alive
    after the source's window closes."""
    if not getattr(view_signal, "_lazy", False):
        return
    navigation_dimension = source_signal.axes_manager.navigation_dimension
    signal_dimension = source_signal.axes_manager.signal_dimension
    view_signal._spyde_source_view = SourceView(
        source=source_signal,
        navigation_start=tuple(int(value) for value in
                               (navigation_start or (0,) * navigation_dimension)),
        navigation_factor=tuple(int(value) for value in
                                (navigation_factor or (1,) * navigation_dimension)),
        signal_slices=tuple(signal_slices or (slice(None),) * signal_dimension),
        signal_factor=tuple(int(value) for value in
                            (signal_factor or (1,) * signal_dimension)))


def source_view_of(signal) -> SourceView | None:
    return getattr(signal, "_spyde_source_view", None)


def build_source_view_reader(signal, data, view: SourceView, source_reader):
    """A :class:`SourceViewReader`, or None when the link does not reproduce
    *signal*'s own shape (the caller then reads its dask graph)."""
    if view is None or source_reader is None:
        return None
    try:
        navigation_dimension = signal.axes_manager.navigation_dimension
        source_data = view.source.data
        if len(view.navigation_start) != navigation_dimension or source_data.ndim != data.ndim:
            return None
        nav_shape = tuple(int(v) for v in data.shape[:navigation_dimension])
        for start, factor, size, source_size in zip(view.navigation_start, view.navigation_factor,
                                                    nav_shape, source_data.shape[:navigation_dimension]):
            if start < 0 or factor < 1 or start + size * factor > int(source_size):
                return None
        probe = view.frame(np.zeros(source_data.shape[navigation_dimension:], np.uint8))
        if tuple(probe.shape) != tuple(int(v) for v in data.shape[navigation_dimension:]):
            return None
    except Exception as e:
        log.debug("source view did not resolve: %s", e)
        return None
    return SourceViewReader(signal, data, view, source_reader)


class SourceViewReader:
    """The view's frames from its source's reader. Holds no cache of its own:
    the source's reader and the plot's block cache do the decoding."""

    def __init__(self, signal, data, view: SourceView, source_reader):
        self.signal = signal
        self.data = data
        self.view = view
        self.source_reader = source_reader
        self._navigation_dimension = signal.axes_manager.navigation_dimension
        self._binned = any(factor > 1 for factor in view.navigation_factor)

    @property
    def inner_readers(self) -> tuple:
        """The source's reader: kept open while this one is, and its blocks
        dropped with it (see ``nav_read.retain_readers``, ``_drop_blocks``)."""
        return (self.source_reader,)

    @property
    def frame_bytes(self) -> int:
        return int(np.prod(self.data.shape[self._navigation_dimension:])) * self.data.dtype.itemsize

    def is_chunk_resident(self, indices) -> bool:
        probe = getattr(self.source_reader, "is_chunk_resident", None)
        if probe is None:
            return False
        return all(probe(tuple(point)) for point in self.view.source_points(indices))

    def _source_sum(self, points):
        total = None
        summed = getattr(self.source_reader, "sum_points", None)
        if summed is not None:
            try:
                total = summed(points, np.float64)
            except Exception as e:
                log.debug("source sum_points failed, frame by frame: %s", e)
        if total is None:
            for point in points:
                frame = np.asarray(self.source_reader.read_frame(tuple(point)), np.float64)
                total = frame if total is None else total + frame
        return total

    def read_frame(self, indices: tuple[int, ...]) -> np.ndarray:
        points = self.view.source_points(indices)
        if not self._binned:
            source = self.source_reader.read_frame(tuple(int(v) for v in points[0]))
        else:
            source = self._source_sum(points)
        out = self.view.frame(source)
        if out.dtype != self.data.dtype:
            out = out.astype(self.data.dtype, copy=False)
        return out

    def sum_points(self, points, out_dtype=np.float32):
        """A region of the view: its source points summed by the source's
        reader, transformed once (both transforms are linear).

        ``None`` when the source's reader cannot sum points itself (a binary
        file's reader, which reads exactly the frames asked for): the region
        then takes the per-frame path, whose integrator threads the sum and
        reuses the previous drag step's, where a loop here would do neither."""
        if getattr(self.source_reader, "sum_points", None) is None:
            return None
        source_points = np.concatenate(
            [self.view.source_points(np.asarray(point)[:self._navigation_dimension])
             for point in points])
        return self.view.frame(self._source_sum(source_points)).astype(out_dtype, copy=False)
