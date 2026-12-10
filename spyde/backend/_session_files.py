"""
_session_files.py — FileLoaderMixin + file helpers extracted from session.py.

Owns file/stack/example loading, the nav-shape prompt round-trip, and signal
saving. The module-level file helpers (``_path_ext``, ``_is_supported_dataset_path``,
``_dataset_size_bytes``, ``SUPPORTED_EXTS``, …) live here and are re-exported from
``session.py`` so ``from spyde.backend.session import _path_ext`` still works.

The mixin only USES ``self.<attr>`` / ``self.<method>`` (``self._add_signal``,
``self._add_recent``, ``self._plot_by_window_id`` …) provided by the final Session.
"""
from __future__ import annotations

import logging
import os
import threading
import time

import numpy as np
import hyperspy.api as hs
from hyperspy.signal import BaseSignal

from de_shell import ipc
from de_shell.ipc import emit, emit_status
from spyde.backend.error_details import emit_error

log = logging.getLogger(__name__)

# Every extension here opens through ``load_aligned`` as a LAZY signal, so a
# format belongs on this list only if its reader leaves the data on disk when
# asked to be lazy: a memory map or an HDF5/zarr dataset read per chunk. Several
# RosettaSciIO readers accept ``lazy=True`` and then read the whole file anyway,
# which on a multi-GB scan is the load this app exists to avoid:
#   * TIA ``.ser``/``.emi`` reads the whole file in a single task, so every
#     navigator move into an uncached file reads all of it;
#   * TVIPS ``.tvips`` hands dask an in-memory copy of the recording;
#   * Topspin ``.app5`` and Semper ``.unf`` ignore the flag and read eagerly.
# Ambiguous extensions (``.h5``, EMPAD's ``.xml``) are left out because several
# readers claim them, and ``.npy`` because it carries no navigation axes, so a
# 4-D array would open with no navigator. ``test_lazy_formats.py`` pins both halves.
SUPPORTED_EXTS = (
    ".hspy", ".zspy", ".mrc", ".tif", ".tiff", ".de5", ".csb",
    ".dm3", ".dm4",          # Gatan DigitalMicrograph
    ".emd",                  # Velox (incl. EDS spectrum images) and Berkeley EMD
    ".mib",                  # Quantum Detectors Merlin (beside its .hdr)
    ".blo",                  # NanoMegas / ASTAR blockfile
    ".rpl",                  # Ripple header (beside its .raw)
)

#: Formats that store their own navigation shape and calibration, so the
#: open-time scan-shape prompt has nothing to ask. The rest (``.mrc``,
#: ``.tif``, ``.mib``) can arrive as a flat stack whose
#: scan grid only the user knows.
SELF_DESCRIBING_EXTS = (".zspy", ".zarr", ".hspy", ".dm3", ".dm4", ".emd",
                        ".blo", ".rpl")

# Extensions whose "file" is actually a DIRECTORY (a Zarr store). `.zspy` (and a
# bare `.zarr`) is a nested-group folder, not a single file — so `os.path.isfile`
# is False and `os.path.getsize` raises on it. Treat these as a present dataset
# when the directory exists.
_DIR_DATASET_EXTS = (".zspy", ".zarr")


def nav_chunk_edge(frame_bytes: int, target_bytes: int, n_nav_dims: int) -> int:
    """Positions per navigation axis so that a chunk of whole frames,
    ``edge ** n_nav_dims`` of them, holds at most ``target_bytes`` (or one
    frame, when a frame alone is bigger). The root is exact integer arithmetic.

    Used by ``composed_nav_chunk``. Two other rules answer the same question
    differently and deliberately do not call this yet:

    * ``FileLoaderMixin._signal_spanning_chunks`` (the load path) gives EVERY
      nav axis the whole frame count, capped at ``_NAV_CHUNK_MAX``, so a 2-D
      scan of large frames gets up to ``32 ** 2`` of them per chunk (the reason
      ``_cap_block_bytes`` halves oversized blocks afterwards), and a movie time
      axis gets one frame per chunk. Both are measured on real scans; changing
      them needs a benchmark (CLAUDE.md, Live-Display 1).
    * ``external/rosettasciio/de5.py`` takes a FLOAT root, which can land one
      below the exact one (``64 ** (1/3)`` is 3.99...), then rounds down to a
      power of two, caps at 32 and aligns to the HDF5 chunk edge.
    """
    frames = max(1, int(target_bytes) // max(1, int(frame_bytes)))
    edge = int(round(frames ** (1.0 / n_nav_dims)))
    while edge > 1 and edge ** n_nav_dims > frames:
        edge -= 1
    while (edge + 1) ** n_nav_dims <= frames:
        edge += 1
    return max(1, edge)


def _uniform_save_chunks(signal):
    """``chunks=`` for writing a lazy *signal*: each axis's largest dask block,
    or None when that is what the writer would pick anyway.

    The writer's own choice is the first block along each axis. On a regular
    grid they are the same; after a crop that starts mid-chunk the first block
    is the remainder, and the whole file inherits a chunk that small. The
    largest block is the interior's, which the rest of the array already uses,
    so the writer's rechunk merges neighbours rather than shuffling anything.
    """
    data = getattr(signal, "data", None)
    chunks = getattr(data, "chunks", None)
    if not chunks:
        return None
    first = tuple(int(axis[0]) for axis in chunks)
    largest = tuple(max(int(size) for size in axis) for axis in chunks)
    return None if largest == first else largest


def _path_ext(path: str) -> str:
    """Lowercased extension, working for both files and `.zspy`/`.zarr` dirs."""
    return os.path.splitext(path)[1].lower()


def _is_supported_dataset_path(path: str) -> bool:
    """True if ``path`` is a loadable dataset — a regular file, OR a directory
    store (`.zspy`/`.zarr`). A plain `os.path.isfile` wrongly rejects the latter."""
    ext = _path_ext(path)
    if ext in _DIR_DATASET_EXTS:
        return os.path.isdir(path)
    return os.path.isfile(path)


def _dataset_size_bytes(path: str) -> float:
    """Size in bytes — `os.path.getsize` for a file; a (bounded) recursive walk for
    a `.zspy`/`.zarr` directory store (used only to decide the 'large file' hint,
    so a best-effort sum is fine)."""
    try:
        if os.path.isdir(path):
            total = 0
            for root, _dirs, files in os.walk(path):
                for f in files:
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
            return float(total)
        return float(os.path.getsize(path))
    except OSError:
        return 0.0


def _reader_navigator(sig):
    """A navigator the READER already knew, or None.

    Normally SpyDE builds the scrub overview by reducing over every frame,
    which for most formats is the cheapest thing available. For an event
    stream it is the most expensive: a CSB navigator built that way would
    integrate the entire movie just to draw a thumbnail, when the per-plane
    totals are sitting in the block table for free (``rsciio_csb`` computes
    them at open, costing no payload reads at all).

    Readers publish it as ``original_metadata.csb.plane_counts``. (Not the
    signal dict's ``attributes`` key — HyperSpy does not propagate that onto
    the signal object, so a navigator sent that way silently vanishes and the
    expensive reduction happens anyway.)
    """
    try:
        om = getattr(sig, "original_metadata", None)
        if om is None or not om.has_item("csb.plane_counts"):
            return None
        counts = om.get_item("csb.plane_counts")
    except Exception as e:
        log.debug("reading the reader-supplied navigator failed: %s", e)
        return None
    if counts is None or not len(counts):
        return None
    try:
        return calibrated_nav_signal(counts, sig)
    except Exception as e:
        log.debug("building the reader-supplied navigator failed: %s", e)
        return None


def calibrated_nav_signal(counts, sig):
    """A 1-D navigator carrying *sig*'s NAVIGATION calibration.

    The calibration is not cosmetic. A 1-D selector turns the widget's position
    into an index with ``(x - offset) / scale`` read from **the navigator
    plot's own signal axis** (``selector1d._signal_axis``) — so an uncalibrated
    navigator means dividing a position in seconds by a scale of 1, and every
    position on a 0.156 s movie resolves to index 0. The image then never
    changes as you scrub, which looks like a broken reader rather than a
    missing axis.
    """
    import hyperspy.api as hs
    import numpy as _np

    nav = hs.signals.Signal1D(_np.asarray(counts, _np.float32))
    src = sig.axes_manager.navigation_axes[0]
    dst = nav.axes_manager.signal_axes[0]
    dst.name, dst.units = src.name, src.units
    dst.scale, dst.offset = float(src.scale), float(src.offset)
    nav.metadata.General.title = "Total counts"
    return nav


_DEFAULT_EXAMPLE_NAMES = (
    "mgo_nanocrystals",
    "small_ptychography",
    "zrnb_precipitate",
    "pdcusi_insitu",
    "sped_ag",
    "fe_multi_phase_grains",
)

# pyxem ships some examples with a half-scale reciprocal calibration; the legacy
# app corrected these per-dataset (so the kx/ky axes + scale bar read in Å⁻¹
# correctly). Restore that override on example load.
_EXAMPLE_CALIBRATION = {
    # sped_ag: pyxem default scale/offset are exactly half the true values.
    "sped_ag": dict(scale=0.00668207597 * 4, offset=-0.374196254 * 4),
}


def _apply_example_calibration(sig, name: str) -> None:
    cal = _EXAMPLE_CALIBRATION.get(name)
    if cal is None:
        return
    try:
        for ax in sig.axes_manager.signal_axes:
            ax.scale = cal["scale"]
            ax.offset = cal["offset"]
    except (AttributeError, KeyError, TypeError) as e:
        # Applying a KNOWN example dataset's hardcoded calibration should always
        # succeed; a failure here is a regression (hyperspy axes API change,
        # unexpected signal shape) worth surfacing, not swallowing at debug level.
        log.warning("applying calibration to signal axes failed: %s", e)


class FileLoaderMixin:
    # ── File operations ────────────────────────────────────────────────────────

    def open_file(self, path: str) -> None:
        """Load a HyperSpy-compatible file and open it in the MDI.

        ``path`` may be a regular file OR a directory store (``.zspy``/``.zarr``,
        which are Zarr nested-group folders, not single files)."""
        ext = _path_ext(path)
        if ext not in SUPPORTED_EXTS:
            emit_error(f"Unsupported file type: {ext}")
            return
        if not _is_supported_dataset_path(path):
            kind = "Folder" if ext in _DIR_DATASET_EXTS else "File"
            emit_error(f"{kind} not found: {path}")
            return

        # A large file's lazy load is a one-time cold-cache disk read (reading the
        # header + building the dask graph for an 11 GB MRC can take tens of
        # seconds the FIRST time; the OS cache makes the next open instant). Say
        # so, and flag a busy state so the frontend can show a spinner instead of
        # looking hung. Emit the busy flag FIRST so it paints before the read.
        # A directory store is taken as large WITHOUT measuring it. Measuring
        # one means walking every chunk file, and a frame-chunked .zspy is one
        # file per frame — 65,579 of them on a 256 x 256 scan, about 35 s of
        # stat calls on the event loop. That is the very stall this message
        # exists to warn about, so it must not be paid to decide whether to
        # show it.
        large = (os.path.isdir(path) or _dataset_size_bytes(path) >= 1e9)
        name = os.path.basename(path)
        hint = " (first open of a large file can take a while)" if large else ""
        ipc.emit({"type": "loading", "busy": True, "text": f"Reading {name}…{hint}"})
        emit_status(f"Reading {name}…{hint}")
        threading.Thread(
            target=self.bound_to_workspace(self._load_file_thread),
            args=(path,),
            daemon=True,
            name=f"load-{name}",
        ).start()

    # Instrument-record extensions the File ▸ Load In-Situ Data… picker offers.
    # `.txt` is here because EC-Lab's ASCII export is routinely saved that way;
    # the reader dispatches on the file's own magic, not on the extension.
    INSITU_EXTS = (".mpr", ".mpt", ".txt", ".mps")

    def load_insitu_data(self, path: str, window_id: int | None = None) -> None:
        """Attach an explicitly chosen instrument record to a movie tree.

        Targets the tree owning *window_id* when the renderer supplies one
        (the user's focused window), else the most recent tree that has a
        frame time base. Attaching needs per-frame timestamps, so a tree
        without them is reported rather than silently skipped — that is the
        single most likely reason for this to do nothing.
        """
        if not os.path.isfile(path):
            emit_error(f"File not found: {path}")
            return
        if _path_ext(path) == ".mps":
            self._describe_mps(path)
            return
        tree = self._insitu_target_tree(window_id)
        if tree is None:
            emit_error("Open an in-situ movie first, then load its instrument data.")
            return
        try:
            from spyde.insitu.attach import attach_ec_file
            result = attach_ec_file(tree, path)
        except Exception as e:
            emit_error(f"Failed to load {os.path.basename(path)}: {e}")
            return
        if result:
            log.info("insitu: %s", result.describe())
            emit_status(result.describe())
        else:
            log.info("insitu: could not attach %s — %s",
                     os.path.basename(path), result.reason)
            emit_error(f"Could not attach {os.path.basename(path)} — {result.reason}")

    def _insitu_target_tree(self, window_id: int | None):
        """The tree an attach should land on: the focused window's, else the
        most recently opened one that has a per-frame time base."""
        if window_id is not None:
            plot = self._plot_by_window_id(window_id)
            tree = getattr(getattr(plot, "plot_state", None), "signal_tree", None)
            if tree is None:
                tree = getattr(plot, "signal_tree", None)
            if tree is not None:
                return tree
        from spyde.insitu.attach import movie_clock_for
        for tree in reversed(self.signal_trees):
            try:
                if movie_clock_for(tree) is not None:
                    return tree
            except Exception as e:
                log.debug("probing tree for a frame time base failed: %s", e)
        return self.signal_trees[-1] if self.signal_trees else None

    def _describe_mps(self, path: str) -> None:
        """An ``.mps`` is the recipe, not the data — say so, and say what it
        planned, so picking one is a useful mistake rather than a silent one."""
        try:
            from spyde.insitu.eclab import read_mps
            settings = read_mps(path)
        except Exception as e:
            emit_error(f"Failed to read {os.path.basename(path)}: {e}")
            return
        names = [t.get("name", "?") for t in settings.get("techniques", [])]
        emit_status(
            f"{os.path.basename(path)} is an EC-Lab settings file (no samples). "
            f"It runs {len(names)} technique(s): {', '.join(names) or 'none'}. "
            "Load the matching .mpr for the data."
        )

    def _open_if_dense_vectors(self, sig, path: str) -> bool:
        """If *sig* is a saved dense-vectors carrier, reconstruct the vectors and
        open a Find-Vectors result tree. Returns True if it handled the file."""
        try:
            from spyde.signals.dense_diffraction_vectors import (
                is_dense_vectors_signal, from_dense_signal,
            )
            if not is_dense_vectors_signal(sig):
                return False
            vecs = from_dense_signal(sig)
            from spyde.actions.find_vectors_action import build_vectors_result_tree
            title = sig.metadata.get_item("General.title", default=None) \
                or os.path.splitext(os.path.basename(path))[0]
            build_vectors_result_tree(self, vecs, title=title)
            emit_status(f"Loaded {int(len(vecs.flat_buffer))} diffraction vectors")
            return True
        except Exception as e:
            emit_error(f"Failed to load diffraction vectors: {e}")
            log.exception("dense-vectors load failed for %s", path)
            return True   # we recognised it; don't fall through to image open

    # Target bytes per chunk for whole-signal-frame chunking. ~64 MB keeps a
    # single-frame read cheap without a per-chunk explosion: a 128x128 uint16 DP
    # (32 KB) packs ~2000 frames/chunk (capped at NAV_CHUNK_MAX below), while an
    # 8k x 8k uint8/float frame (64-256 MB) forces exactly ONE frame per chunk.
    _CHUNK_TARGET_BYTES = 64 << 20  # 64 MB
    _NAV_CHUNK_MAX = 32             # never span more than this many nav positions

    @classmethod
    def load_aligned(cls, path: str, **kw):
        """``hs.load(path, lazy=True)`` with STORAGE-ALIGNED chunks, always.

        THE one door for opening a file. Every caller gets whole-signal chunks
        without having to remember the two-step, because forgetting it is
        invisible until someone opens a big file and waits.

        Measured on a real 977 x 4096² uint8 in-situ MRC (15.3 GB), which the
        reader auto-chunks as balanced 511³ cubes — i.e. it SPLITS the signal
        axes, the exact failure CLAUDE.md Live-Display §1 is about::

            reader default (511³ cubes)   chunks=(1, -1, -1)
            nav chunks             2                    977
            first nav chunk    14.60 s                0.032 s
            whole nav sum      24.37 s       4.52 s (3.38 GB/s)

        The re-load costs **0.08 s** — a lazy re-load only rebuilds the dask
        graph, it does NOT read or move data (never `.rechunk()` instead: that
        shuffles the whole array through the scheduler).

        This existed as copy-pasted load-then-reload in ``_load_file_thread``
        and ``_load_stack_thread`` and was simply ABSENT from
        ``example_catalogue`` and the test harness — so an example dataset or a
        harness movie silently got the balanced-cube chunking and every
        navigator sum and frame read on it paid the 5x above.
        """
        sig = hs.load(path, lazy=True, **kw)
        first = sig[0] if isinstance(sig, list) else sig
        ch = cls._signal_spanning_chunks(first)
        if ch is None:
            return sig
        if cls._reblock_wrapped_source(first, ch):
            return sig
        try:
            return hs.load(path, lazy=True, chunks=ch, **kw)
        except Exception as e:
            # A reader that rejects `chunks=` (rsciio's lazy TIFF does) keeps
            # the default rather than failing the open.
            log.debug("signal-spanning re-load of %s failed (%s); using the "
                      "reader default", os.path.basename(path), e)
            return sig

    @classmethod
    def _reblock_wrapped_source(cls, sig, chunks) -> bool:
        """Re-block a lazy signal whose dask array directly wraps a stored
        dataset (an HDF5 or zarr array) to ``chunks``, in place. True if done.

        The HDF5 and zarr readers ignore ``chunks=`` and hand dask the file's
        own chunk grid, so this is the only way their chunking can change at
        load. It is a graph rebuild, not a data move: ``da.from_array`` of the
        same open dataset with a different grid reads nothing, and each block
        is then one hyperslab read spanning as many storage chunks as it covers.
        The per-frame navigator read is unaffected either way: it goes to the
        dataset directly, by storage chunk (``readers.source_array``).

        A rebuilt block is held whole in RAM by the threaded navigator fill, so
        it is capped at ``_CHUNK_TARGET_BYTES`` however the nav rule sized it."""
        try:
            from spyde.array_cache.readers.source_array import find_source_array
            import dask.array as da

            data = sig.data
            source = find_source_array(data)
            if source is None:
                return False
            block = cls._cap_block_bytes(chunks, data.shape, data.dtype.itemsize)
            if block == tuple(c[0] for c in data.chunks):
                return False
            sig.data = da.from_array(source, chunks=block)
            log.info("re-blocked %s from %s-frame storage chunks to %s (%d -> %d chunks)",
                     type(source).__name__,
                     "x".join(str(c[0]) for c in data.chunks[:-2]),
                     block, data.npartitions, sig.data.npartitions)
            return True
        except Exception as e:
            log.debug("re-blocking the wrapped source failed: %s", e)
            return False

    @classmethod
    def _cap_block_bytes(cls, chunks, shape, itemsize) -> tuple:
        """``chunks`` as concrete sizes (``-1`` resolved to the full axis), with
        the nav block halved along its largest axis until a block fits in
        ``_CHUNK_TARGET_BYTES`` or is a single frame."""
        block = [int(n) if c == -1 else min(int(c), int(n))
                 for c, n in zip(chunks, shape)]
        signal_ndim = sum(1 for c in chunks if c == -1)
        nav_ndim = len(block) - signal_ndim
        frame_bytes = int(np.prod(block[nav_ndim:])) * int(itemsize)
        while (int(np.prod(block[:nav_ndim])) * frame_bytes > cls._CHUNK_TARGET_BYTES
               and max(block[:nav_ndim], default=1) > 1):
            largest = max(range(nav_ndim), key=lambda axis: block[axis])
            block[largest] = max(1, block[largest] // 2)
        return tuple(block)

    @classmethod
    def _signal_spanning_chunks(cls, sig, nav_chunk: "int | None" = None):
        """Chunks for a lazy 2-D-signal dataset where each chunk holds WHOLE
        signal frames (``-1`` on the signal axes) and a small contiguous nav
        block.  Returns a ``chunks`` tuple to re-load with, or None if the
        dataset isn't a navigated 2-D-signal or its chunking is already fine.

        Why: RosettaSciIO auto-chunks a 4-D MRC as a balanced cube (e.g.
        (90,90,90,90)) that SPLITS the signal axes — so reading one diffraction
        pattern ``data[iy,ix]`` pulls a 131 MB chunk spanning 90x90 nav
        positions and partial frames.  Whole-signal chunks make single-frame
        navigator access read one contiguous chunk, and the navigator sum is
        uniform across chunk boundaries.

        The nav-block size is **adapted to the frame byte size** so a chunk stays
        near ``_CHUNK_TARGET_BYTES`` regardless of frame resolution. The old flat
        ``nav_chunk=32`` was tuned for 128-256 px DP frames; for an in-situ movie
        of 8k x 8k images it would make a 512 MB chunk (32 x 64 MB) and read half
        a gigabyte to show one frame. Now a
        big frame gets 1 frame/chunk, a small DP many. Pass ``nav_chunk`` to force
        a value (tests)."""
        try:
            am = sig.axes_manager
            nav_dim = am.navigation_dimension
            sig_dim = am.signal_dimension
            data = sig.data
            if sig_dim != 2 or nav_dim < 1 or not hasattr(data, "chunks"):
                return None

            # Frame byte size drives the adaptive nav-block target.
            sig_shape = data.shape[nav_dim:]
            frame_bytes = int(np.prod(sig_shape)) * data.dtype.itemsize
            if nav_chunk is None:
                target = max(1, cls._CHUNK_TARGET_BYTES // max(1, frame_bytes))
                nav_chunk = int(min(cls._NAV_CHUNK_MAX, target))
                # A MOVIE time navigator reads ONE frame per move and jumps around
                # in time, so packing several frames per chunk (e.g. 4 for a 16 MB
                # frame → a 64 MB read to show 1 frame) is wasted I/O — each move
                # crosses a chunk. Force 1 frame/chunk for a movie so a scrub reads
                # exactly the frame it shows. (A 4D-STEM DP navigator dwells within
                # a chunk, so there the multi-frame pack is a genuine cache win.)
                if cls._is_movie_time_axis(sig):
                    nav_chunk = 1

            sig_chunks = data.chunks[nav_dim:]
            sig_whole = all(len(c) == 1 for c in sig_chunks)
            # The reader's nav block: frames per chunk on the fastest-varying
            # nav axis, and the bytes one chunk holds.
            cur_nav = tuple(int(c[0]) for c in data.chunks[:nav_dim])
            cur_nav0 = cur_nav[0] if cur_nav else 1
            chunk_bytes = int(np.prod(cur_nav)) * frame_bytes

            nav_shape = data.shape[:nav_dim]
            nav = tuple(min(nav_chunk, int(n)) for n in nav_shape)

            # Whole frames, a nav block no bigger than the target, and chunks
            # that are not tiny: the chunking is fine, don't rebuild the graph.
            # Tiny chunks are the other way to lose: a file stored one 128 KB
            # frame per chunk gave a 1 GB scan 24,577 dask tasks, and the
            # navigator fill (one compute per chunk, each optimising the whole
            # graph) took ~80 s where the same bytes sum in 1.2 s as 33 blocks.
            # A chunk under an eighth of the target is re-blocked up to it;
            # the nav rule's own block (a movie's single frame, a scan that
            # fits in one chunk) is left as it is.
            too_small = chunk_bytes < cls._CHUNK_TARGET_BYTES // 8 and nav != cur_nav
            if sig_whole and cur_nav0 <= nav_chunk and not too_small:
                return None

            return nav + (-1,) * sig_dim
        except Exception as e:
            log.debug("computing signal-spanning chunks failed: %s", e)
            return None

    def _load_file_thread(self, path: str) -> None:
        try:
            # Wait for the Dask cluster (see _load_example_thread) — a file opened
            # during startup queues here rather than racing ahead with no client.
            self._await_dask()
            # And make sure spyde.external's patches have landed BEFORE the
            # read. They register formats and reader fast paths, so a load that
            # beats the startup prewarm would otherwise see an unpatched
            # rosettasciio — silently no CSB reader, silently the slow MRC path.
            # Single-flighted and idempotent, so this costs nothing once warm.
            #
            # This has to come BEFORE `load_aligned`, not just before some load:
            # load_aligned opens the file to measure its chunking and then
            # reopens it aligned, so an unpatched reader on that FIRST open picks
            # the wrong format and the alignment is computed against it.
            from spyde.backend.heavy_imports import ensure_heavy_imports
            ensure_heavy_imports()
            # `load_aligned` IS the load-then-reload; whole-signal chunks are
            # not this call site's business to remember.
            signal = self.load_aligned(path)
            if not isinstance(signal, list):
                signal = [signal]
            # File read done — clear the busy flag (a nav-shape prompt or the
            # opened windows take over from here).
            ipc.emit({"type": "loading", "busy": False, "text": ""})
            # A saved diffraction-vectors result (dense flat-buffer carrier, see
            # spyde.signals.dense_diffraction_vectors) reopens as a Find-Vectors
            # result tree — reconstruct the vectors and rebuild the rendered-disk
            # window with the vector toolbar actions, NOT as raw image data.
            if len(signal) == 1 and self._open_if_dense_vectors(signal[0], path):
                self._add_recent(path)
                ipc.emit({"type": "recent_files", "paths": self._recent_files[:20]})
                return
            # A single navigated signal (e.g. a 4D-STEM MRC scan) → let the user
            # confirm/override the navigation shape and set the real step size
            # (calibration) before opening. But a SELF-DESCRIBING HyperSpy format
            # (.zspy/.zarr/.hspy) was written by us with correct axes — its shape
            # and calibration are already right, so open it straight away (no
            # prompt). The prompt is only for raw formats (.mrc/.tif) where the
            # scan grid is ambiguous.
            if (len(signal) == 1
                    and not self._is_self_describing(path)
                    and self._wants_nav_prompt(signal[0])):
                self._prompt_nav_shape(signal[0], path)
                return
            for sig in signal:
                self._maybe_set_insitu_signal_type(sig)
                clock = self._apply_frame_timestamps(sig, path)
                self._apply_de_pixel_size(sig, path, clock)
                # A saved multi-angle acquisition opens as its whole tree, not
                # as a bare 5-D array: the sums are reductions over its own
                # leading axis and the angles are in its metadata, so
                # everything built on the alignment can be put back without
                # the members or the offsets.
                if self._maybe_rebuild_multiangle(sig, path) is not None:
                    continue
                tree = self._add_signal(sig, source_path=path,
                                        navigator_override=_reader_navigator(sig))
                self._maybe_attach_insitu(tree, path, clock)
            self._add_recent(path)
            ipc.emit({"type": "recent_files", "paths": self._recent_files[:20]})
        except Exception as e:
            ipc.emit({"type": "loading", "busy": False, "text": ""})
            emit_error(f"Failed to load {os.path.basename(path)}: {e}")

    @staticmethod
    def _apply_frame_timestamps(sig: BaseSignal, path: str):
        """Calibrate a movie's time axis from its REAL per-frame timestamps.

        A Direct Electron acquisition writes ``*_movie_timestamps.csv`` beside
        the movie with one row per saved frame. That file is ground truth, and
        the reader's calibration is not: RosettaSciIO derives the period as
        ``1 / (fps * Autosave Movie Sum Count)`` when a summed movie's saved
        period is ``sum_count / fps`` — wrong by ``sum_count**2``, so a
        routine 2-frame sum lands the axis 4× too fast. Everything downstream
        inherits that: playback wall-clock pacing, the movie exporter's time
        base, the metadata panel's FPS.

        The axis stays UNIFORM (scale = the median measured period) rather
        than becoming a per-frame non-uniform axis, because the 1-D selector
        resolves a widget position to an index with ``(x - offset) / scale``
        — a non-uniform axis would break navigation for a jitter that is
        microseconds wide in practice. The exact times are kept on the
        returned clock (and on the tree) for anything that needs them, and a
        real gap is reported rather than smoothed over.

        Returns the :class:`~spyde.insitu.de_movie.MovieClock` when it applied,
        else None. Best-effort throughout — a movie with no sidecar, or one
        whose sidecar disagrees with the data, loads exactly as before.
        """
        try:
            from spyde.insitu.de_movie import read_movie_clock
        except Exception as e:  # pragma: no cover - import guard
            log.debug("insitu timestamps unavailable: %s", e)
            return None
        try:
            if not FileLoaderMixin._is_movie_time_axis(sig):
                return None
            clock = read_movie_clock(path)
            if clock.n_frames < 2 or clock.frame_period <= 0:
                return None
            nav = sig.axes_manager.navigation_axes[0]
            n_nav = int(sig.axes_manager.navigation_shape[0])
            if clock.n_frames != n_nav:
                # One info file per acquisition but one movie per autosave
                # session, so a stale/foreign sidecar is a real possibility.
                # The measured period is still right (it is a property of the
                # camera, not of which frames landed in this file), so take it
                # and refuse only the per-frame mapping.
                log.warning(
                    "insitu: %s lists %d frames but the movie has %d — using "
                    "its frame period, not its per-frame times",
                    os.path.basename(clock.timestamps_path or path),
                    clock.n_frames, n_nav,
                )
                nav.scale = clock.frame_period
                nav.units = "s"
                return None
            before = float(nav.scale)
            nav.scale = clock.frame_period
            nav.units = "s"
            if not str(getattr(nav, "name", "") or "").strip():
                nav.name = "time"
            # Correct the recorded fps too, not just the axis. The reader takes
            # `frames_per_second` straight from the DE info file, where it is
            # the CAMERA's rate — with `Autosave Movie Sum Count = N` the SAVED
            # frames arrive N times slower. Leaving it means the metadata panel
            # (which prefers the explicit key — see metadata_extract) reports
            # 61 fps beside a 32.76 ms/frame axis: two answers to one question.
            # Fix the value at the source rather than teaching every reader of
            # it to distrust it.
            try:
                # Rounded: the metadata chip renders the stored number
                # verbatim, and "30.525030441931396 fps" is noise. The AXIS
                # keeps the full-precision period; this is the display value.
                sig.metadata.set_item(
                    "Acquisition_instrument.TEM.frames_per_second",
                    round(1.0 / clock.frame_period, 4),
                )
            except Exception as e:
                log.debug("stamping corrected fps failed: %s", e)
            dropped = clock.dropped_frames()
            if dropped.size:
                log.info("insitu: %d frame gap(s) in %s", dropped.size,
                         os.path.basename(clock.timestamps_path or path))
            if abs(before - clock.frame_period) > 1e-9:
                msg = (
                    f"Frame timing from {os.path.basename(clock.timestamps_path)}: "
                    f"{clock.frame_period * 1e3:.3f} ms/frame "
                    f"({1 / clock.frame_period:.2f} fps)"
                )
                # Logged as well as emitted: emit_status is the PLOTAPP line
                # protocol, consumed by the Electron main process, so it never
                # reaches stderr where the e2e harness can see it.
                log.info("insitu: %s (reader said %.5f ms)", msg, before * 1e3)
                emit_status(msg)
            return clock
        except Exception as e:
            log.debug("applying frame timestamps failed: %s", e)
            return None

    @staticmethod
    def _apply_de_pixel_size(sig: BaseSignal, path: str, clock=None) -> bool:
        """Calibrate a DE frame's SIGNAL axes from its ``*_info.txt``.

        Companion to :meth:`_apply_frame_timestamps` — same principle, the
        other axis. RosettaSciIO decides imaging-vs-diffraction with
        ``camera_length != -1``, but an imaging exposure records ``0``, so a
        plain TEM image is calibrated as diffraction: ``nm^-1`` units and the
        unset ``-1`` diffraction pixel size, while the correct specimen pixel
        size sits in the same file (see
        :func:`spyde.insitu.de_movie.spatial_calibration`).

        Applied only when the info file gives a positive scale, and only to a
        2-D signal. Returns True when it changed anything.
        """
        try:
            from spyde.insitu.de_movie import (
                find_movie_sidecars, read_info, spatial_calibration,
            )
        except Exception as e:  # pragma: no cover - import guard
            log.debug("insitu pixel size unavailable: %s", e)
            return False
        try:
            if sig.axes_manager.signal_dimension != 2:
                return False
            info = getattr(clock, "info", None)
            info_path = getattr(clock, "info_path", None)
            if not info:
                _ts, info_path = find_movie_sidecars(path)
                if not info_path:
                    return False
                info = read_info(info_path)
            calibration = spatial_calibration(info)
            if calibration is None:
                return False
            scale_y, scale_x, units = calibration
            axes = sig.axes_manager.signal_axes
            # HyperSpy orders signal_axes x-first.
            before = (float(axes[0].scale), str(axes[0].units or ""))
            if (abs(before[0] - scale_x) < 1e-12 and before[1] == units):
                return False
            axes[0].scale, axes[0].units = scale_x, units
            axes[1].scale, axes[1].units = scale_y, units
            # The reader also NAMED them for the branch it took: an image
            # mis-read as diffraction comes out as "kx"/"ky". Rename to match
            # the space the units now say they are in, but only when they
            # carry the reader's own default — never clobber a user's name.
            wanted = ("x", "y") if units == "nm" else ("kx", "ky")
            unwanted = ("kx", "ky") if units == "nm" else ("x", "y")
            for axis, name, stale in zip(axes, wanted, unwanted):
                if str(getattr(axis, "name", "") or "").strip().lower() == stale:
                    axis.name = name
            log.info(
                "insitu: frame pixel size from %s: %.6g %s/px (reader said "
                "%.6g %s)", os.path.basename(info_path or path), scale_x, units,
                before[0], before[1] or "-",
            )
            emit_status(
                f"Pixel size from {os.path.basename(info_path or path)}: "
                f"{scale_x:.5g} {units}/px"
            )
            return True
        except Exception as e:
            log.debug("applying DE pixel size failed: %s", e)
            return False

    def _maybe_attach_insitu(self, tree, path: str, clock=None) -> None:
        """Look beside a freshly-opened movie for instrument data to attach.

        Auto-discovery is silent unless it finds a record whose duration
        actually matches the movie's — see
        :func:`spyde.insitu.attach.discover_and_attach`. Best-effort: a folder
        of unrelated records, an unreadable file or a missing sidecar all just
        mean the movie opens as it always did.
        """
        if tree is None:
            return
        try:
            from spyde.insitu.attach import discover_and_attach
            if clock is not None:
                tree.insitu_clock = clock
            result = discover_and_attach(tree, path)
        except Exception as e:
            log.debug("in-situ auto-discovery failed: %s", e)
            return
        if result:
            log.info("insitu: %s", result.describe())
            emit_status(result.describe())
        else:
            log.info("insitu: nothing attached — %s", result.reason)

    @staticmethod
    def _is_self_describing(path: str) -> bool:
        """True for formats that store full axes (shape + calibration), so the
        scan-shape prompt is skipped. See ``SELF_DESCRIBING_EXTS``."""
        return _path_ext(path) in SELF_DESCRIBING_EXTS

    # Axis names identifying a MOVIE / sequential-stack leading axis (NOT a
    # foldable spatial scan): a TIME axis (DE-MRC non-scanning movies →
    # name="time", units="sec") OR a generic stack index (name "z"/"index"/
    # "stack"/"frame"/"slice", which DE movies use). For any of these, folding
    # the stack into a 2-D scan grid or stamping a spatial nm step is wrong.
    _TIME_AXIS_NAMES = ("time", "t", "frame", "frames", "z", "index", "stack",
                        "slice", "image", "images")
    _TIME_AXIS_UNITS = ("s", "sec", "secs", "second", "seconds", "ms",
                        "millisecond", "milliseconds", "us", "µs", "min", "minute")
    # A movie frame is a real IMAGE; a raw 4D-STEM DP stack has small detector
    # frames. Frames at least this size (either axis) are treated as movie images
    # even if the axis name is uninformative — a fold-to-grid prompt on a
    # 2048²+ "diffraction pattern" is never what the user wants.
    _MOVIE_MIN_FRAME_PX = 1024

    @classmethod
    def _is_movie_time_axis(cls, sig: BaseSignal) -> bool:
        """True when the dataset is an in-situ MOVIE / image stack: nav-dim 1 with
        2-D image frames, whose single navigation axis is a time/stack axis (by
        name or units) OR whose frames are large images (≥ _MOVIE_MIN_FRAME_PX).
        Such a dataset opens straight as a movie — NOT folded into a 2-D scan grid,
        and NOT given a spatial step on its sequence axis (the prompt does both)."""
        try:
            am = sig.axes_manager
            if am.signal_dimension != 2 or am.navigation_dimension != 1:
                return False
            ax = am.navigation_axes[0]
            name = str(getattr(ax, "name", "") or "").strip().lower()
            units = str(getattr(ax, "units", "") or "").strip().lower()
            if units in ("<undefined>",):
                units = ""
            if name in cls._TIME_AXIS_NAMES or units in cls._TIME_AXIS_UNITS:
                return True
            # Large image frames → a movie regardless of the (uninformative) name.
            sh = tuple(int(s) for s in am.signal_shape)
            return bool(sh) and max(sh) >= cls._MOVIE_MIN_FRAME_PX
        except Exception:
            return False

    @classmethod
    def _wants_nav_prompt(cls, sig: BaseSignal) -> bool:
        """True for a signal where confirming the scan shape + step size is
        useful: a 2-D-signal dataset that is either already navigated (4D-STEM)
        or a flat stack of images (nav-dim 1) that the user may want to fold into
        a 2-D scan grid.

        A calibrated in-situ MOVIE (nav-dim 1, time axis) is EXCLUDED — it opens
        straight as a movie with its time navigator, no fold-to-grid prompt (which
        would otherwise stamp a spatial nm step on the time axis)."""
        try:
            am = sig.axes_manager
            if not (am.signal_dimension == 2 and am.navigation_dimension >= 1):
                return False
            if cls._is_movie_time_axis(sig):
                return False
            return True
        except Exception:
            return False

    @classmethod
    def _maybe_set_insitu_signal_type(cls, sig: BaseSignal) -> None:
        """Tag a freshly-loaded signal as ``insitu`` (see spyde.signals.insitu)
        when it's recognised as an in-situ MOVIE by the same
        ``_is_movie_time_axis`` check that already decides chunking + skips the
        nav-shape prompt for it — this reuses that existing movie-detection
        condition rather than inventing a new heuristic. Typing it drives the
        Play/Fast Forward toolbar gate (spyde/toolbars.yaml ``signal_types:
        [insitu]``). No-op (best-effort) if the signal already carries a more
        specific signal_type someone set deliberately, or on any error."""
        try:
            if not cls._is_movie_time_axis(sig):
                return
            current = str(getattr(sig, "_signal_type", "") or "")
            if current and current != "insitu":
                return
            sig.set_signal_type("insitu")
        except Exception as e:
            log.debug("auto-tagging in-situ movie signal_type failed: %s", e)

    def _prompt_nav_shape(self, sig: BaseSignal, path: str) -> None:
        """Stash the loaded (lazy) signal and ask the frontend to confirm the
        navigation shape + step size. The reply arrives as the
        ``confirm_nav_shape`` action → :meth:`_confirm_nav_shape`."""
        am = sig.axes_manager
        nav_shape = list(am.navigation_shape)          # (x, y[, …]) display order
        n_patterns = int(np.prod(nav_shape)) if nav_shape else 0
        nav_axes = am.navigation_axes
        scale = float(nav_axes[0].scale) if nav_axes else 1.0
        units = (nav_axes[0].units if nav_axes else "") or ""
        if units in ("<undefined>",):
            units = ""
        self._pending_load = (sig, path)
        ipc.emit({
            "type": "nav_shape_prompt",
            "nav_shape": nav_shape,        # inferred (display x, y) order
            "n_patterns": n_patterns,      # total frames → factor options for a stack
            "signal_shape": list(am.signal_shape),
            "scale": scale,
            "units": units or "nm",
            "filename": os.path.basename(path),
        })

    def _confirm_nav_shape(self, payload: dict) -> None:
        """Apply the user's chosen navigation shape + step size to the stashed
        signal, then open it. ``nav_shape`` is in display (x, y) order; an empty
        / null shape means 'keep as loaded'."""
        pending = getattr(self, "_pending_load", None)
        if pending is None:
            return
        sig, path = pending
        self._pending_load = None
        try:
            nav_shape = payload.get("nav_shape") or None      # display (x, y) order
            step = payload.get("step_size")
            units = payload.get("units") or "nm"
            sig = self._apply_nav_shape(sig, nav_shape, step, units)
        except Exception as e:
            emit_error(f"Could not apply navigation shape: {e}")
            # Fall back to opening the signal as-loaded so the user isn't stuck.
        self._add_signal(sig, source_path=path)
        self._add_recent(path)
        ipc.emit({"type": "recent_files", "paths": self._recent_files[:20]})

    @staticmethod
    def _apply_nav_shape(sig: BaseSignal, nav_shape, step, units):
        """Reshape the navigation space to ``nav_shape`` (display x,y order) if it
        differs from the current shape, and calibrate the navigation axes to
        ``step``/``units``. Lazy-safe: the reshape is a dask-array view — the data
        is never materialised."""
        am = sig.axes_manager
        cur = list(am.navigation_shape)
        if nav_shape and [int(n) for n in nav_shape] != cur:
            # HyperSpy data layout is (nav reversed) + signal. nav_shape is
            # display (x, y), so the data's nav block is its reverse → (…, y, x).
            new_nav_data = tuple(reversed([int(n) for n in nav_shape]))
            sig_data = tuple(reversed([int(s) for s in am.signal_shape]))
            total_nav = int(np.prod(new_nav_data))
            cur_total = int(np.prod(cur)) if cur else 0
            if cur_total and total_nav != cur_total:
                raise ValueError(
                    f"nav shape {tuple(nav_shape)} ({total_nav} frames) ≠ "
                    f"{cur_total} frames in the data"
                )
            reshaped = sig.data.reshape(new_nav_data + sig_data)
            # Build a fresh signal of the same class so axes/metadata are
            # consistent with the new shape (rather than poking axes_manager).
            new = sig.__class__(reshaped)
            if getattr(sig, "_lazy", False) and not getattr(new, "_lazy", False):
                new = new.as_lazy()
            try:
                new.metadata = sig.metadata.deepcopy()
                stype = sig.metadata.get_item("Signal.signal_type", "")
                if stype:
                    new.set_signal_type(stype)
            except Exception as e:
                log.debug("carrying metadata across reshape failed: %s", e)
            sig, am = new, new.axes_manager
        # Calibrate the navigation axes' step size + units.
        if step:
            for ax in am.navigation_axes:
                ax.scale = float(step)
                ax.units = units
        return sig

    def open_stack(self, paths: "list[str]") -> None:
        """Stack several same-shaped datasets (e.g. a series of 4D-STEM MRC scans)
        into a single dataset with ONE extra leading navigation axis (a generic
        index 0,1,2,…). Files are stacked in the order given (selection order).

        Each file is loaded lazily and its per-file ``_info.txt`` (scan shape +
        calibration, handled by the MRC reader) is honoured. If the files don't all
        share the same nav/signal shape they are cropped to the common minimum and
        the user is warned. Everything stays lazy — a dask stack is a graph op, no
        data is read or materialised here."""
        paths = [p for p in (paths or []) if p]
        if len(paths) < 2:
            emit_error("Load Stack needs at least two files.")
            return
        bad = [p for p in paths
               if _path_ext(p) not in SUPPORTED_EXTS
               or not _is_supported_dataset_path(p)]
        if bad:
            emit_error(f"Cannot stack — missing/unsupported: "
                       f"{', '.join(os.path.basename(b) for b in bad)}")
            return
        names = [os.path.basename(p) for p in paths]
        ipc.emit({"type": "loading", "busy": True,
                  "text": f"Stacking {len(paths)} files…"})
        emit_status(f"Stacking {len(paths)} files…")
        threading.Thread(
            target=self.bound_to_workspace(self._load_stack_thread),
            args=(paths, names),
            daemon=True,
            name=f"load-stack-{len(paths)}",
        ).start()

    def _load_stack_thread(self, paths: "list[str]", names: "list[str]") -> None:
        import dask.array as da
        try:
            sigs = []
            for p in paths:
                # Aligned BEFORE stacking, deliberately: members that are already
                # signal-spanning-chunked mean the (huge) 5-D stack never has to
                # be rechunked afterwards — see "never rechunk live" in CLAUDE.md.
                s = self.load_aligned(p)
                if isinstance(s, list):
                    if len(s) != 1:
                        raise ValueError(
                            f"{os.path.basename(p)} holds {len(s)} signals; "
                            "stack only supports single-signal files."
                        )
                    s = s[0]
                sigs.append(s)

            # All members must share the SAME ndim/axis layout to stack coherently.
            ndims = {s.data.ndim for s in sigs}
            if len(ndims) != 1:
                raise ValueError(
                    "Files have different dimensionality "
                    f"({sorted(ndims)}); cannot stack."
                )
            ref_am = sigs[0].axes_manager
            if ref_am.signal_dimension != 2:
                raise ValueError(
                    "Load Stack expects 2-D-signal datasets (e.g. 4D-STEM); "
                    f"got signal_dimension={ref_am.signal_dimension}."
                )

            # Crop every member to the common (minimum) shape per axis, warning if
            # any file actually had to be cropped. Shapes are full array shapes
            # (nav-reversed + signal), so a per-axis min keeps axes aligned.
            shapes = [tuple(int(d) for d in s.data.shape) for s in sigs]
            common = tuple(min(dim) for dim in zip(*shapes))
            cropped_files = []
            for i, s in enumerate(sigs):
                if shapes[i] != common:
                    cropped_files.append(names[i])
                    slicer = tuple(slice(0, c) for c in common)
                    sigs[i] = s.__class__(s.data[slicer])
                    if getattr(s, "_lazy", False) and not getattr(sigs[i], "_lazy", False):
                        sigs[i] = sigs[i].as_lazy()
            if cropped_files:
                emit_status(
                    f"Stack: cropped {len(cropped_files)} file(s) to common "
                    f"shape {common}: {', '.join(cropped_files)}"
                )
                log.warning("Load Stack cropped to common shape %s: %s",
                            common, cropped_files)

            # Stack the dask arrays along a NEW leading axis (becomes the slowest
            # navigation axis). da.stack on lazy arrays is a pure graph op.
            arrs = [s.data for s in sigs]
            stacked = da.stack(arrs, axis=0)

            # Build a fresh signal of the members' class so the signal axes + type
            # carry over; the new leading axis defaults to a generic index.
            ref = sigs[0]
            new = ref.__class__(stacked)
            if not getattr(new, "_lazy", False):
                new = new.as_lazy()
            try:
                new.metadata = ref.metadata.deepcopy()
                stype = ref.metadata.get_item("Signal.signal_type", "")
                if stype:
                    new.set_signal_type(stype)
            except Exception as e:
                log.debug("carrying metadata onto stack failed: %s", e)

            # Copy each EXISTING navigation/signal axis's calibration from the
            # reference (the new leading stack axis keeps its default index scale).
            # new nav axes are the old nav axes shifted by one (the stack axis is
            # navigation axis 0 in hyperspy's reversed nav order → display-last).
            try:
                self._carry_axes_from_reference(new, ref)
            except Exception as e:
                log.debug("carrying axis calibration onto stack failed: %s", e)

            # NOTE: do NOT rechunk the stacked 5-D array here — that would shuffle
            # the whole multi-GB stack. Members were already reloaded with
            # signal-spanning chunks above, and da.stack adds a size-1 chunk on the
            # new leading axis, so the stack is navigator-friendly out of the box.

            ipc.emit({"type": "loading", "busy": False, "text": ""})

            # Open directly — NO nav-shape prompt. Each member's _info.txt already
            # gave the correct scan shape + calibration (carried over above); the
            # only new axis is the stack index, which is intentionally a generic
            # 0,1,2,… (the user can rename/calibrate it in the Axes dock). Running
            # the single-file prompt here would also wrongly stamp the scan step
            # onto the stack axis (it calibrates every nav axis).
            self._add_signal(new, source_path=paths[0], enable_nav_sidecar=False)
            emit_status(
                f"Stacked {len(paths)} files → "
                f"{tuple(new.axes_manager.navigation_shape)} nav "
                f"× {tuple(new.axes_manager.signal_shape)} signal"
            )
        except Exception as e:
            ipc.emit({"type": "loading", "busy": False, "text": ""})
            emit_error(f"Failed to stack files: {e}")

    @staticmethod
    def _carry_axes_from_reference(new: BaseSignal, ref: BaseSignal) -> None:
        """Copy scale/offset/units/name from the reference member's axes onto the
        matching axes of the stacked signal. The stack added ONE leading axis
        (hyperspy navigation axis index 0), so each reference axis maps to the
        new signal's axis at the next higher index."""
        new_axes = list(new.axes_manager._axes)
        ref_axes = list(ref.axes_manager._axes)
        # new_axes[0] is the stack axis (leave as default index). The remaining
        # new axes line up 1:1 with the reference's axes, in order.
        for ref_ax, new_ax in zip(ref_axes, new_axes[1:]):
            try:
                new_ax.scale = ref_ax.scale
                new_ax.offset = ref_ax.offset
                new_ax.units = ref_ax.units
                if getattr(ref_ax, "name", None):
                    new_ax.name = ref_ax.name
            except Exception:
                pass

    def emit_example_catalogue(self, warm: bool = False) -> None:
        """Send the Examples menu its contents.

        Cheap by construction (no file is opened), so the renderer can ask for
        it every time the menu opens and always show current download state.
        With *warm*, any downloaded dataset whose shape we have not read yet is
        read on a worker and the catalogue re-sent — that pass opens files, so
        it must never be on the menu's own path.
        """
        from spyde.backend import example_catalogue as catalogue

        payload = catalogue.catalogue()
        # One terse line per send: it says the catalogue was actually built and
        # what it found, which is otherwise invisible (the payload goes out on the
        # PLOTAPP channel, not the log). It is also the only signal an E2E test can
        # wait on to know the menu is populated — see examples_menu.spec.ts, the
        # same reason show_example_dir logs its reveal.
        log.info("examples catalogue: %d datasets, %d downloaded",
                 payload.get("n_total", 0), payload.get("n_downloaded", 0))
        emit({"type": "example_catalogue", **payload})
        if not warm:
            return

        def _warm() -> None:
            try:
                if catalogue.warm_shapes():
                    self._dispatch_to_main(
                        lambda: emit({"type": "example_catalogue",
                                      **catalogue.catalogue()}))
            except Exception as e:
                log.debug("warming example shapes failed: %s", e)

        threading.Thread(target=_warm, daemon=True,
                         name="example-shapes").start()

    def show_example_dir(self) -> None:
        """Reveal the example-data directory in the OS file manager.

        The backend knows where it is (em-database owns the location and it is
        overridable via ``EM_DATABASE_DATA_DIR``); only the main process can
        open a folder, so it goes out as a message rather than being opened
        here. The directory is created first — revealing a path that does not
        exist yet does nothing on every platform, which reads as a dead menu
        item before the first download.
        """
        from spyde.backend import example_catalogue as catalogue

        path = catalogue.data_dir()
        try:
            os.makedirs(path, exist_ok=True)
        except OSError as e:
            log.debug("creating the example data dir failed: %s", e)
        # Logged, not just emitted: `open_path` is consumed by the renderer and
        # never echoed back on the PLOTAPP channel, so this line is the only
        # thing an e2e (or a bug report) can observe.
        log.info("[examples] revealing example data directory: %s", path)
        emit({"type": "open_path", "path": path})

    def load_example_data(self, name: str) -> None:
        emit_status(f"Loading example: {name}…")
        threading.Thread(
            target=self.bound_to_workspace(self._load_example_thread),
            args=(name,),
            daemon=True,
            name=f"example-{name}",
        ).start()

    def _load_example_thread(self, name: str) -> None:
        """Download (if needed) and open one **em-database** dataset, lazily.

        em-database is the single source of example data (see
        ``example_catalogue``): it downloads through pooch with a checksum, so
        this only has to supply the progress/cancel monitor and then open the
        file it hands back.
        """
        from spyde.backend import example_catalogue as catalogue
        from spyde.backend.example_download import (
            DownloadCancelled, example_progress,
        )
        try:
            # Wait for the Dask cluster before registering the signal — _add_signal
            # builds the navigator compute, which needs the client. A load fired
            # during startup queues here instead of racing ahead with a None client.
            self._await_dask()
            ds = catalogue.resolve(name)
            if ds is None:
                emit_error(f"Unknown example dataset: {name}")
                return
            # Progress + cancel for the (possible) download: the renderer shows
            # a toast with a bar and a Cancel button (download_progress /
            # download_done messages; download_cancel action). Already on disk
            # → pooch never streams → no toast.
            try:
                with example_progress(f"example:{name}", name) as monitor:
                    path = ds.download(progressbar=monitor)
            except DownloadCancelled:
                emit_status(f"Download cancelled: {name}")
                return

            sig = self._load_example_lazy(str(path))
            # Now that it is open, remember its shape so the Examples menu can
            # show it without ever reopening the file.
            catalogue.record_shape(str(path), sig)
            _apply_example_calibration(sig, name)
            self._maybe_set_insitu_signal_type(sig)
            self._add_signal(sig, source_path=str(path))
            self.emit_example_catalogue()      # the entry is downloaded now
        except Exception as e:
            import traceback
            traceback.print_exc()
            emit_error(f"Failed to load example {name}: {e}")

    def _load_example_lazy(self, path: str) -> BaseSignal:
        """Open a downloaded example as a LAZY (Dask-backed) signal.

        Lazy so a multi-GB store is never materialised just to display it (the
        navigator reads it a chunk at a time). Falls back to kikuchipy for the
        EBSD files hyperspy's reader sniffing refuses to disambiguate — the
        same fallback the catalogue uses to read their shape.
        """
        from spyde.backend.example_catalogue import _open_lazily
        sig = _open_lazily(path)
        if isinstance(sig, (list, tuple)):
            sig = sig[0]
        # Storage-aligned chunks here TOO. This path had none, so an example
        # whose reader auto-chunks a balanced cube (which is what rsciio does
        # for a big MRC) paid a 5x-slower navigator sum and a whole-chunk read
        # per frame — the same failure `load_aligned` documents, just reached
        # through the Examples menu instead of File→Open.
        ch = self._signal_spanning_chunks(sig)
        if ch is not None:
            try:
                re = _open_lazily(path, chunks=ch)
                sig = re[0] if isinstance(re, (list, tuple)) else re
            except Exception as e:
                log.debug("example %s signal-chunk reload failed: %s",
                          os.path.basename(path), e)
        return sig if getattr(sig, "_lazy", False) else sig.as_lazy()

    def _to_lazy(self, sig: BaseSignal, name: str) -> BaseSignal:
        """Return a lazy (Dask-backed) version of an in-memory *sig* via an
        in-place ``as_lazy()`` wrap (no disk round-trip)."""
        if getattr(sig, "_lazy", False):
            return sig
        try:
            return sig.as_lazy()
        except Exception:
            return sig

    # ── Save ─────────────────────────────────────────────────────────────────

    def _maybe_rebuild_multiangle(self, signal, path):
        """Rebuild the multi-angle tree around *signal*, or None if it is not
        one. Never fatal: a stack that cannot be re-expanded is still a
        dataset, and must open as one."""
        from spyde.signals.multiangle import is_multiangle_stack

        if not is_multiangle_stack(signal):
            return None
        try:
            from spyde.backend._session_multiangle import (
                rebuild_multiangle_tree,
            )
            return rebuild_multiangle_tree(self, signal, source_path=path)
        except Exception as e:
            # Said in the app, not only the log: a stack that opens as a bare
            # 5-D array looks like a dataset that was never multi-angle, and
            # the person who saved it has no way to tell the two apart.
            log.warning("a saved multi-angle acquisition would not re-expand, "
                        "opening it as a plain dataset: %s", e)
            emit_error(f"{os.path.basename(path)} is a multi-angle acquisition "
                       f"that could not be re-expanded, so it opened as a "
                       f"plain 5-D dataset: {e}")
            return None

    def _resolve_save_plot(self, plot):
        """Pick the plot to save: the one passed (from its window), else the
        active window's, else the sole signal plot. The File→Save menu sends no
        window id (it can't know the focused window), so fall back gracefully."""
        if plot is not None:
            return plot
        if self._active_window_id is not None:
            p = self._plot_by_window_id(self._active_window_id)
            if p is not None:
                return p
        # Last resort: if exactly one plot carries a signal, save that.
        with_sig = [p for p in self._plots
                    if getattr(getattr(p, "plot_state", None), "current_signal", None)
                    is not None]
        return with_sig[0] if len(with_sig) == 1 else None

    def _data_plot_for(self, plot):
        """*plot*, unless it is a NAVIGATOR — then its tree's data plot.

        A navigator's signal is a picture OF the dataset, not the dataset. On
        a multi-angle acquisition it is one virtual image per member, so
        saving from that window wrote 555 KB of thumbnails where the aligned
        stack was asked for — under the name given, reporting success.
        Anything overview-shaped opens cleanly, which is what kept it quiet.
        """
        if not getattr(plot, "is_navigator", False):
            return plot
        tree = getattr(plot, "signal_tree", None)
        if tree is None:
            return plot
        for candidate in self._plots:
            if (getattr(candidate, "signal_tree", None) is tree
                    and not getattr(candidate, "is_navigator", False)
                    and getattr(getattr(candidate, "plot_state", None),
                                "current_signal", None) is not None):
                return candidate
        return plot

    @staticmethod
    def _vectors_for_plot(plot):
        """The :class:`SpyDEDiffractionVectors` attached to *plot*'s tree, or None.

        A Find-Vectors result tree carries ``tree.diffraction_vectors``; this is
        how Save knows to write the dense vectors carrier instead of the rendered
        image, and lets any vector-aware code reach the result from a plot."""
        tree = getattr(plot, "signal_tree", None)
        return getattr(tree, "diffraction_vectors", None) if tree is not None else None

    def _save_signal(self, path: str | None, plot) -> None:
        if path is None:
            emit_error("Save: no path given")
            return
        plot = self._resolve_save_plot(plot)
        if plot is None:
            emit_error("Save: click a signal window first, then Save.")
            return
        plot = self._data_plot_for(plot)
        signal = getattr(getattr(plot, "plot_state", None), "current_signal", None)
        if signal is None:
            emit_error("Save: no signal in the active window")
            return
        # A Find-Vectors result window's signal is the lazy RENDERED-disk image
        # (to_rendered_dask). Saving THAT would compute + serialise every rendered
        # frame (huge, slow) and lose the actual vectors. Instead save the dense
        # vectors carrier (flat buffer + calibration) — tiny, instant, lossless,
        # and reloads back into a vectors result tree. Detect via the tree's
        # attached `diffraction_vectors`.
        vecs = self._vectors_for_plot(plot)
        if vecs is not None:
            from spyde.signals.dense_diffraction_vectors import to_dense_signal
            signal = to_dense_signal(vecs)
        # Default to the .zspy Zarr folder store: if the user typed a name with no
        # extension (or an unknown one), append .zspy rather than letting hyperspy
        # guess or error. A writable extension the user explicitly chose is kept.
        _WRITABLE_EXTS = (".zspy", ".hspy", ".zarr", ".tif", ".tiff")
        if _path_ext(path) not in _WRITABLE_EXTS:
            path = path + ".zspy"

        name = os.path.basename(path)
        # Saving a lazy multi-GB dataset to Zarr is a real compute (it reads the
        # whole array). Run it OFF the asyncio event loop so the UI stays live,
        # and show a busy indicator (start → finish) — the "nice save dialog".
        ipc.emit({"type": "loading", "busy": True, "text": f"Saving {name}…"})
        emit_status(f"Saving {name}…")
        threading.Thread(
            target=self._save_signal_thread,
            args=(signal, path, name),
            daemon=True,
            name=f"save-{name}",
        ).start()

    def _export_numpy(self, path: str | None, plot, window_id=None) -> None:
        """File → Export to NumPy: the maps the focused window shows, as one
        ``.npz`` (or the shown map alone as ``.npy``). See
        :mod:`spyde.actions.export_numpy` for what a window contributes.

        The menu sends no window id, so the window is the active one. A
        bare-figure window (the live Strain window, an IPF explorer) has no
        Plot and is reached through its controller — checked BEFORE the
        sole-plot fallback, which would otherwise export some other window.
        A navigator is a picture of the dataset, so it exports its tree's
        data window, as Save does."""
        if path is None:
            emit_error("Export: no path given")
            return
        from spyde.actions.export_numpy import collect

        if window_id is None:
            window_id = self._active_window_id
        if plot is None and self.controller_by_window_id(window_id) is None:
            plot = self._resolve_save_plot(None)
        if plot is not None:
            plot = self._data_plot_for(plot)
        if plot is None and window_id is None:
            emit_error("Export: click a window first, then Export to NumPy.")
            return
        try:
            export = collect(self, plot, window_id)
        except Exception as e:
            log.exception("collecting the export failed")
            emit_error(f"Export failed: {e}")
            return
        if export is None:
            emit_error("Export: the active window has nothing to export yet.")
            return
        name = os.path.basename(path)
        # Compressing a few maps is quick; a 4k×4k picture is not, so the
        # write goes off the loop the way Save does.
        ipc.emit({"type": "loading", "busy": True, "text": f"Exporting {name}…"})
        threading.Thread(
            target=self._export_numpy_thread, args=(export, path, name),
            daemon=True, name=f"export-{name}",
        ).start()

    def _export_numpy_thread(self, export, path: str, name: str) -> None:
        from spyde.actions.export_numpy import write
        try:
            t0 = time.time()
            written = write(export, path)
            ipc.emit({"type": "loading", "busy": False, "text": ""})
            ipc.emit({"type": "saved", "path": written})
            count = len(export.arrays)
            emit_status(f"Exported {count} array{'s' if count != 1 else ''} to "
                        f"{os.path.basename(written)} ({time.time() - t0:.1f}s)")
        except Exception as e:
            ipc.emit({"type": "loading", "busy": False, "text": ""})
            emit_error(f"Export failed: {e}")

    def _save_signal_thread(self, signal, path: str, name: str) -> None:
        """Write *signal* to *path* off the loop, then say so.

        A lazy signal is written in its own chunks — except that the writer
        takes each axis's FIRST block as the file's chunk size, and a crop
        that starts mid-chunk leaves a sliver there: a scan cropped from
        column 16 of a 10-wide grid was written in chunks two positions wide,
        and every third step of a drag on the saved file decoded a chunk.
        :func:`_uniform_save_chunks` hands the writer the largest block per
        axis instead, which is what the interior of the array already is.
        """
        try:
            import dask
            # Prefer the distributed cluster when the data is lazy and a client is
            # up — the store runs on the workers (true off-load, progress visible
            # on the dashboard) instead of the GUI process. Otherwise a threaded
            # local save. Either way this is on a daemon thread, never the loop.
            client = getattr(self.dask_manager, "client", None)
            is_lazy = bool(getattr(signal, "_lazy", False))
            options = {}
            if is_lazy and _path_ext(path) in (".zspy", ".zarr", ".hspy"):
                chunks = _uniform_save_chunks(signal)
                if chunks is not None:
                    options["chunks"] = chunks
            t0 = time.time()
            if is_lazy and client is not None:
                # hyperspy writes the Zarr store lazily; computing under the
                # distributed scheduler dispatches the chunk writes to workers.
                with dask.config.set(scheduler=client):
                    signal.save(path, overwrite=True, **options)
            else:
                with dask.config.set(scheduler="synchronous"):
                    signal.save(path, overwrite=True, **options)
            dt = time.time() - t0
            ipc.emit({"type": "loading", "busy": False, "text": ""})
            ipc.emit({"type": "saved", "path": path})
            emit_status(f"Saved {name} ({dt:.1f}s)")
        except Exception as e:
            ipc.emit({"type": "loading", "busy": False, "text": ""})
            emit_error(f"Save failed: {e}")
