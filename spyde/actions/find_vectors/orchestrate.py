"""
orchestrate.py — dask/distributed batch orchestration for find_vectors.

The public batch entry point ``_do_compute_vectors`` and its supporting chunk
dispatch: nav-chunk sizing, balanced chunking, the GPU-aware dual-lane
dispatcher, the single-lane live-count compute, and packing the padded peak
result into a SpyDEDiffractionVectors flat buffer.

MEMORY SAFETY (see CLAUDE.md): ``_do_compute_vectors`` must NEVER call
.compute()/.result() on the full signal dataset — only the small padded-peaks
output or per-chunk ghost slices.  ``_nav_chunk_size`` keeps each ghost-padded
chunk inside a fixed RAM/VRAM budget.
"""

from __future__ import annotations

import logging
import sys
import time

import numpy as np
from scipy.fft import next_fast_len

from spyde.actions.find_vectors.chunk import _find_vectors_chunk
from spyde.actions.find_vectors.detectors import (
    DEFAULT_DOG_SIGMA1,
    DEFAULT_DOG_SIGMA2,
    METHOD_NEURAL,
    METHOD_NXCORR,
    _auto_beamstop_from_signal,
    _find_vectors_single_frame,  # noqa: F401  (referenced in docstrings)
    _get_disk_fft,
    _make_disk,
)
from spyde.actions.find_vectors.gpu_runtime import (
    MAX_PEAKS, PEAK_COLS, PEAK_CONFIDENCE, PEAK_INTENSITY, PEAK_KX, PEAK_KY, PEAK_SIGMA,
)

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Nav chunk sizing (memory-safety critical)
# ─────────────────────────────────────────────────────────────────────────────

def _nav_chunk_size(
    sigma: float, max_ram_mb: float = 200, sig_shape: tuple = (256, 256),
    vram_mb: float = 0.0,
) -> int:
    """
    Compute the nav chunk size so the ghost-padded chunk fits within the memory budget.

    When vram_mb > 0 (GPU path) the budget is VRAM, allowing much larger chunks and
    fewer Dask task dispatches.  For CPU the budget is max_ram_mb.
    """
    depth = int(np.ceil(3 * sigma))
    sig_pixels = sig_shape[0] * sig_shape[1]
    budget = vram_mb if vram_mb > 0 else max_ram_mb
    max_padded = int(np.sqrt(budget * 1e6 / (sig_pixels * 4)))
    # Keep the ghost-padded chunk side <= 255 so the flattened nav grid
    # (side + 2*depth)^2 stays under the CUDA gridDim.z limit of 65535.
    max_side = 255 - 2 * depth
    # Floor the core at 3*depth: a tiny core under a big halo multiplies IO
    # and blur work by ((core+2*depth)/core)^2 — e.g. 512x512 patterns with
    # sigma=1 gave core=4, a 6.2x overhead and 4096 chunks per 256x256 scan.
    # The floor caps overlap overhead at ~2.8x; pushing it lower needs bigger
    # ghost blocks, and per-task RAM (ghost + blur copy, x n_threads) is what
    # drives workers into spill on RAM-limited machines.
    core = max(max_padded - 2 * depth, 3 * depth)
    return max(depth + 1, min(core, max_side))


def _balanced_nav_chunks(dim: int, target: int, depth: int) -> tuple:
    """
    Explicit chunk sizes for one nav dimension: ~target each, but never
    smaller than the ghost depth (map_overlap would silently rechunk and
    desync the declared output chunks), with any short remainder folded
    into the last chunk.
    """
    target = max(int(target), int(depth), 1)
    dim = int(dim)
    if dim <= target:
        return (dim,)
    n = dim // target
    chunks = [target] * n
    rem = dim - n * target
    if rem:
        if rem < max(int(depth), 1):
            chunks[-1] += rem
        else:
            chunks.append(rem)
    return tuple(chunks)


def _split_workers_for_gpu(client, default_mode: str = "one") -> tuple:
    """Lane split per SPYDE_FV_GPU — shared implementation in compute_dispatch.
    ``default_mode`` is the per-METHOD unset-default (neural "2", numba NXCORR
    "one") and must match the chunk fn's ``_gpu_task_allowed`` default."""
    from spyde.compute_dispatch import split_workers_for_gpu
    return split_workers_for_gpu(client, default_mode)


def _mps_neural_enabled() -> bool:
    """True when the Apple-MPS neural batch should be used on this machine:
    darwin + a torch MPS device + ``mps_batch_allowed`` (i.e. the user hasn't set
    the SPYDE_NEURAL_MPS_BATCH=0 CPU escape hatch). Off Mac / no MPS → False, so
    the CUDA/CPU lane logic below runs unchanged."""
    if sys.platform != "darwin":
        return False
    try:
        from spyde import models
        from spyde.actions.find_vectors_torch import torch_gpu_device
        dev = torch_gpu_device()
        return (dev is not None and getattr(dev, "type", None) == "mps"
                and models.mps_batch_allowed())
    except Exception:
        return False


def _mps_neural_lane(client) -> tuple:
    """Apple-MPS: pin the ENTIRE neural run to a single worker process.

    Concurrent SpotUNet forwards across separate worker PROCESSES (each its own
    Metal context) are the uncatchable Metal-abort crash surface on MPS, and a
    single GPU is not sped up by more workers anyway. Returning worker "1" as the
    sole GPU lane with an EMPTY cpu lane makes the gpu_only dispatcher route every
    chunk to that one worker, where SPYDE_FV_GPU_CONC=1 + the device lock keep it
    to one forward at a time. Worker "1" is the canonical GPU worker the lane
    machinery already uses (``_gpu_task_allowed`` admits names 1..N; worker "0" is
    intentionally CPU-only). Returns ([addr], []) for worker "1", or ([], []) when
    it isn't up (only a <4-core degenerate cluster; the caller then falls back to
    the single-lane path, which with so few workers has no concurrency anyway)."""
    try:
        info = client.scheduler_info(n_workers=-1)["workers"]
    except Exception:
        return [], []
    for addr, w in info.items():
        if str(w.get("name")) == "1":
            return [addr], []
    return [], []


def _compact_padded_chunk(arr: np.ndarray) -> np.ndarray:
    """
    Trim the NaN-padded MAX_PEAKS axis of one chunk result down to the
    longest actual peak list in the chunk.

    The dispatcher must hold every chunk future until the run ends —
    releasing futures mid-run while sibling graphs that share input keys are
    still being submitted races the scheduler (KeyError on forgotten keys).
    Compacting makes holding them cheap: ~30 real peaks instead of 512 slots.
    """
    valid = np.isfinite(arr[..., 0])
    n_max = int(valid.sum(axis=-1).max()) if valid.size else 0
    return np.ascontiguousarray(arr[..., :max(1, n_max), :])




def _compute_chunks_with_live_counts(
    client, result_array, nav_dim, on_chunk_done, stopped_flag=None,
):
    """Single-lane distributed compute with a live per-chunk preview.

    Used when there is exactly one compute lane but a live count map is wanted;
    ``_dispatch_chunks_gpu_aware`` handles the dual-lane case.  Both now go
    through the SAME dispatcher — this used to be its own
    ``for combo in itertools.product(...): client.compute(...)`` loop, which
    submitted EVERY nav chunk up front (no backpressure) one blocking scheduler
    round trip at a time.  The per-chunk compute here is expensive enough to
    amortise that, which is why it never showed up as a hang the way the
    navigator fill did — but the loop had the same three defects.

    ``cap`` keeps the old effective concurrency: the unpinned default is HALF
    the cluster threads (sized for read-bound progressive chunks), whereas a
    find-vectors chunk is compute-bound and wants the full lane, matching the
    dual-lane CPU window (``threads + 2``).

    Assembles the full padded result and returns it, or ``None`` if stopped.

    ONE deliberate semantic change: a failed chunk now RAISES (the dispatcher's
    behaviour, already what the dual-lane path did) instead of being logged at
    debug and leaving that nav slice NaN.  A silently hole-punched vector map is
    worse than an error — the holes look like "no peaks found there" and survive
    into every downstream action.
    """
    from spyde.compute_dispatch import dispatch_chunks

    try:
        info = client.scheduler_info(n_workers=-1)["workers"]
        threads = sum(int(w.get("nthreads", 1)) for w in info.values())
    except Exception:
        threads = 0
    return dispatch_chunks(
        client, result_array, nav_dim,
        [],        # no GPU lane
        None,      # ONE UNPINNED lane over the whole cluster
        stopped_flag=stopped_flag, postprocess=_compact_padded_chunk,
        fill_value=np.nan, label="find_vectors-live",
        on_chunk_done=on_chunk_done, lane_default_mode="off",
        cap=max(2, threads + 2),
    )


def _dispatch_chunks_gpu_aware(
    client,
    result_array,
    nav_dim: int,
    gpu_addrs: list,
    cpu_addrs: list,
    stopped_flag=None,
    on_chunk_done=None,
    lane_default_mode: str = "one",
    gpu_only: bool = False,
):
    """Greedy dual-lane chunk dispatch — shared implementation in
    compute_dispatch; vectors-specific NaN-slot compaction via postprocess."""
    from spyde.compute_dispatch import dispatch_chunks
    return dispatch_chunks(
        client, result_array, nav_dim, gpu_addrs, cpu_addrs,
        stopped_flag=stopped_flag, postprocess=_compact_padded_chunk,
        fill_value=np.nan, label="find_vectors", on_chunk_done=on_chunk_done,
        lane_default_mode=lane_default_mode, gpu_only=gpu_only,
    )


def _is_worker_death(exc: Exception) -> bool:
    """True when ``exc`` looks like a dask WORKER-PROCESS death (a Mac Metal abort
    kills the worker, and dask surfaces that as a KilledWorker / a broken comm /
    the dispatcher's no-progress stall — 'worker restarted or task unschedulable').
    Matched by type name + message so we don't hard-import distributed internals."""
    name = type(exc).__name__
    if name in ("KilledWorker", "WorkerDied"):
        return True
    msg = str(exc).lower()
    return any(s in msg for s in (
        "killedworker", "worker restarted", "worker died",
        "lost dependencies", "closedworker", "task unschedulable",
    ))


def _retry_neural_on_cpu(client, peaks_padded, nav_dim, stopped_flag,
                         on_chunk_done):
    """Re-dispatch a neural compute on the CPU workers after a GPU worker died
    (fix 4). Sets SPYDE_FV_GPU=off on every worker (so ``_neural_gpu_demoted`` /
    ``_gpu_task_allowed`` route the batch to CPU there) and dispatches to ALL
    (respawned) workers as a plain CPU lane. Slow but SAFE — it finishes instead
    of crash-looping the MPS device. Returns the assembled result, or None if
    stopped."""
    # Force the neural CPU path on every worker for the rest of this run. The env
    # var is the cross-process signal the worker's _gpu_task_allowed reads; the
    # module flag covers workers that stay alive.
    try:
        def _demote_worker():
            import os
            os.environ["SPYDE_FV_GPU"] = "off"
            try:
                from spyde.actions.find_vectors_neural import demote_neural_gpu
                demote_neural_gpu()
            except Exception:
                pass
        client.run(_demote_worker)
    except Exception as e:
        log.debug("[find_vectors] broadcasting neural CPU demotion failed: %s", e)

    # Every worker is now a CPU worker for neural. Dispatch across ALL current
    # worker addresses (a dead worker respawned under its nanny) as one CPU lane
    # (gpu_only=False, no GPU lane) so the CPU work spreads out.
    try:
        cpu_lane = list(client.scheduler_info(n_workers=-1)["workers"].keys())
    except Exception as e:
        log.warning("[find_vectors] could not enumerate workers for CPU retry: %s", e)
        cpu_lane = []
    if not cpu_lane:
        # No addressable workers — fall back to the monolithic threaded compute
        # so the operation still COMPLETES on CPU rather than failing.
        return peaks_padded.compute(scheduler="threads")
    log.info("[find_vectors] neural CPU-recovery dispatch across %d worker(s)",
             len(cpu_lane))
    return _dispatch_chunks_gpu_aware(
        client, peaks_padded, nav_dim, [], cpu_lane,
        stopped_flag=stopped_flag, on_chunk_done=on_chunk_done,
        lane_default_mode="off", gpu_only=False,
    )


def _do_compute_vectors(
    signal, params: dict, main_window=None, signal_tree=None,
    shm_name: str = None,
    beamstop_mask: np.ndarray = None,
    on_chunk_done=None,
    on_chunk_block=None,
    stopped_flag=None,
    client=None,
):
    """
    Batch compute via dask.array.map_overlap.

    Nav-space Gaussian blur is applied with ghost zones (depth=ceil(3σ)) so
    chunk boundaries are handled correctly, then _find_vectors_single_frame
    is applied to every pattern.  Results are collected as a flat buffer with
    per-position offsets.

    signal.data may be a numpy array or a lazy dask array.  For numpy inputs
    map_overlap operates on a trivially-chunked array (one chunk = full nav
    block) so no data is copied.  NEVER call .compute() on the full dataset.

    Submission: with a distributed client and a designated GPU worker the
    per-chunk futures go through _dispatch_chunks_gpu_aware (greedy dual-lane
    placement — see its docstring); otherwise the whole graph is one dask
    future.  Either way a passthrough map_blocks stage writes per-chunk peak
    counts into the shared-memory buffer as chunk tasks finish, so a GUI
    polling the buffer sees the count image update live.

    Parameters
    ----------
    shm_name : str | None
        Pre-existing float32 SharedMemory segment; chunk counts are written
        into it from worker tasks while the compute runs, plus a final
        authoritative write when the compute completes.
    on_chunk_done : callable(nav_slice_2d, count_subarray) | None
        Called once after the full compute completes with the full-nav slice.
    on_chunk_block : callable(nav_slices, padded_block) | None
        Called from the Dask done-callback thread as each nav chunk lands, with
        the chunk's GLOBAL nav slice and its RAW padded peaks block
        ``(nav…, MAX_PEAKS, 3)`` — the same block the live count map is derived
        from, handed over before it is discarded so a caller can render those
        positions (``find_vectors.LiveVectorFrames`` → the progressive window's
        live signal plot).  Must be thread-safe and never raise; exceptions are
        swallowed.  Costs nothing extra: the block is already in the client
        process, so this never re-reads the dataset.
    stopped_flag : list[bool] | None
        Polled while waiting on the future; setting it cancels the compute
        and returns None.
    client : distributed.Client | None
        Explicit Dask client (the spyde.api / script path). Takes precedence
        over the in-app main_window/signal_tree lookups; with everything None
        the compute falls back to the local threaded scheduler.
    """
    import functools
    import dask.array as da
    from spyde.signals.diffraction_vectors import (
        N_COLS, COL_KX, COL_KY, COL_TIME, COL_INTENSITY, COL_CONFIDENCE, COL_SIGMA,
        SpyDEDiffractionVectors,
    )
    import time

    tic = time.time()

    nav_dim = signal.axes_manager.navigation_dimension
    sig_dim = signal.axes_manager.signal_dimension
    sig_ax = signal.axes_manager.signal_axes
    sig_shape = signal.axes_manager.signal_shape  # (ky, kx) in HS order

    sigma = float(params["sigma"])
    depth_px = int(np.ceil(3 * sigma))

    # The NEIGHBOUR REFINE needs a ghost zone of its own. It scores each
    # candidate by the FRACTION of its scan neighbours that show the same peak
    # (models/refine.persistence_score), so a position at a chunk edge — which
    # can only see the neighbours inside its own chunk — is scored against a
    # smaller sample, where "seen in all of them" is easier to satisfy. The
    # result is a stripe of extra vectors down every chunk seam.
    #
    # Measured on the PdCuSi series (47x39 scan, nav chunked 26 wide): ~+15% in
    # the two boundary columns, and moving the chunk boundary moved the stripe
    # with it — split at 13 and 26 put stripes at both, while a single nav chunk
    # was flat. It bites hardest with the NEURAL detector, which is the default
    # and forces sigma=0, so without this the ghost depth is exactly 0.
    #
    # One position of overlap is enough: the refine only ever looks at immediate
    # scan neighbours.
    if bool(params.get("persistence", False)):
        depth_px = max(depth_px, 1)
    # Averaging each pattern with its 8 scan neighbors needs the same one-position
    # ring, or a chunk's edge would average against itself.
    scan_average = bool(params.get("scan_average", False))
    if scan_average:
        depth_px = max(depth_px, 1)

    method = str(params.get("method", METHOD_NXCORR)).lower()
    kernel_r = int(params["kernel_radius"])
    threshold = float(params["threshold"])
    min_dist = int(params["min_distance"])
    subpixel = bool(params.get("subpixel", True))
    dog_sigma1 = float(params.get("dog_sigma1", DEFAULT_DOG_SIGMA1))
    dog_sigma2 = float(params.get("dog_sigma2", DEFAULT_DOG_SIGMA2))
    # Neural-method knobs: registry model id ("" → the registry default), the
    # calibrated local-norm high-pass scale (see find_vectors_neural), and the
    # optional scan-neighbour persistence refine (batch-only — needs neighbours).
    model_id = str(params.get("model_id") or "").strip() or None
    bg_sigma = float(params.get("bg_sigma") or 12.0)
    persistence = bool(params.get("persistence", False))
    # Spot-size (px radius) override for the model's canonical rescale; 0/None →
    # the model's own autocorrelation estimate (the wizard always sends its
    # auto-seeded Spot-size slider value).
    spot_radius = float(params.get("spot_radius") or 0.0) or None
    # The neural centre steps (spyde.models.centre_refine).
    refine_centres = bool(params.get("refine_centres", False))
    friedel_partner = bool(params.get("friedel_partner", False))
    log.debug("[do_compute_vectors] START method=%s thr=%s md=%s sigma=%s "
              "nav_dim=%s sig_shape=%s lazy=%s beamstop=%s", method, threshold,
              min_dist, sigma, nav_dim, tuple(sig_shape),
              getattr(signal, "_lazy", "?"),
              beamstop_mask is not None)

    ky_scale = float(sig_ax[1].scale)
    ky_offset = float(sig_ax[1].offset)
    kx_scale = float(sig_ax[0].scale)
    kx_offset = float(sig_ax[0].offset)

    # ── Chunk size: fixed ~100 MB RAM budget per ghost-padded chunk ──────────
    # Uniform small chunks keep every worker's memory bounded, stream a steady
    # supply of tasks (GPU included), and let the live count map fill in
    # progressively.  Sizing chunks to free VRAM collapsed small datasets into
    # a single chunk — a full rechunk-shuffle through one worker, no live
    # updates — and exploded per-worker RAM on large datasets.
    chunk_nav = _nav_chunk_size(sigma, max_ram_mb=100, sig_shape=sig_shape)

    raw = signal.data
    nav_shape_full = raw.shape[:nav_dim]
    nav_2d_shape = nav_shape_full[-2:]
    n_nav_y, n_nav_x = nav_2d_shape

    # Ghost depth cannot exceed the spatial nav extent (map_overlap rejects
    # depth > axis size); tiny grids just lose cross-boundary blur support.
    depth_px = max(0, min(depth_px, min(nav_2d_shape) - 1))

    # ── Auto beam-stop detection ──────────────────────────────────────────────
    # When no mask was supplied and the user asked for one (or it's requested by
    # default), detect a physical beam stop from a SPARSE sample of patterns
    # (never the full dataset — memory rule).  The stop is static, so a few
    # hundred frames give a clean low-intensity mask; dilated to clear the rim.
    if beamstop_mask is None and params.get("beamstop_auto", False):
        try:
            beamstop_dilate = int(params.get("beamstop_dilate", 5))
            beamstop_mask = _auto_beamstop_from_signal(
                signal, nav_dim, dilate=beamstop_dilate
            )
            if beamstop_mask is not None:
                log.debug("[find_vectors] auto beam-stop: %d px masked",
                          int(beamstop_mask.sum()))
        except Exception as e:
            log.debug("[find_vectors] auto beam-stop detection failed: %s", e)
            beamstop_mask = None

    # Disk stats: passed to chunk_fn so workers don't recompute them.
    _disk = _make_disk(kernel_r)
    _n = _disk.shape[0] * _disk.shape[1]
    _t_mean = float(_disk.mean())
    _t_std = float(np.sqrt(np.sum((_disk - _t_mean) ** 2) / _n))
    disk_stats = (_n, _t_mean, _t_std)
    # CPU fallback also needs disk_fft
    pH = next_fast_len(sig_shape[0] + 2 * kernel_r)
    pW = next_fast_len(sig_shape[1] + 2 * kernel_r)
    disk_fft = _get_disk_fft(kernel_r, pH, pW)

    # ── Build chunked dask array ──────────────────────────────────────────────
    # Leading (time) dims are chunked at 1 so a 5D chunk has the same memory
    # footprint as a 4D one.  Every spatial chunk must also be >= depth_px so
    # map_overlap never rechunks internally (that would desync out_chunks).
    # float32 conversion happens per chunk inside chunk_fn — never materialise
    # a converted copy of the full dataset here.
    min_chunk = max(depth_px, 1)
    nav_chunks_tuple = (1,) * (nav_dim - 2) + tuple(
        _balanced_nav_chunks(d, chunk_nav, depth_px) for d in nav_2d_shape
    )
    sig_chunks_tuple = tuple(s for s in raw.shape[nav_dim:])
    if isinstance(raw, np.ndarray):
        da_data = da.from_array(raw, chunks=nav_chunks_tuple + sig_chunks_tuple)
    else:
        # Avoid a rechunk shuffle when the stored chunking is already usable:
        # spatial nav chunks within [depth, ~2x budget], leading dims chunked
        # at 1, signal axes unchunked.  Alignment beats the theoretical chunk
        # budget: rechunking to a misaligned "better" size makes every ghost
        # block gather split pieces from many source chunks — measured 2.3x
        # slower (419 s vs 184 s on the 64 GiB benchmark) from the transfers
        # and memory churn alone.
        keep_limit = min(max(2 * chunk_nav, chunk_nav + 2 * depth_px),
                         255 - 2 * depth_px)
        nav_ok = all(
            min(c) >= min_chunk and max(c) <= keep_limit
            for c in raw.chunks[max(0, nav_dim - 2):nav_dim]
        ) and all(
            max(c) <= 1 for c in raw.chunks[:max(0, nav_dim - 2)]
        )
        sig_ok = all(len(c) == 1 for c in raw.chunks[nav_dim:])
        if nav_ok and sig_ok:
            da_data = raw
        else:
            log.debug("Rechunking to %s and %s", nav_chunks_tuple, sig_chunks_tuple)
            da_data = raw.rechunk(nav_chunks_tuple + sig_chunks_tuple)

    toc  = time.time()
    log.debug("Prepared dask array with chunks %s in %.1f s", da_data.chunks, toc - tic)

    # ── Build the map_overlap graph ───────────────────────────────────────────
    # trim=False: chunk_fn receives the full ghost-padded block and handles
    # trimming itself so the blur can use all ghost rows for correct boundaries.
    # drop_axis removes (ky, kx); new_axis adds (MAX_PEAKS, PEAK_COLS).
    # Output: (nav_y, nav_x, MAX_PEAKS, PEAK_COLS) [4D] or (t, ny, nx, MAX_PEAKS, PEAK_COLS) [5D].
    # Ghost zones only on the two spatial nav dims — the leading (time) axis
    # has blur sigma 0, so overlapping it would be pure overhead (and the
    # chunk fn does not trim it).
    depth_dict = {i: 0 for i in range(nav_dim)}
    depth_dict[nav_dim - 2] = depth_px
    depth_dict[nav_dim - 1] = depth_px
    sig_axes_idx = list(range(nav_dim, nav_dim + sig_dim))
    new_axes_idx = list(range(nav_dim, nav_dim + 2))
    out_chunks = da_data.chunks[:nav_dim] + ((MAX_PEAKS,), (PEAK_COLS,))

    chunk_fn = functools.partial(
        _find_vectors_chunk,
        depth_px=depth_px,
        nav_dim=nav_dim,
        sigma=sigma,
        kernel_r=kernel_r,
        threshold=threshold,
        min_dist=min_dist,
        subpixel=subpixel,
        beamstop_mask=beamstop_mask,
        disk_fft=disk_fft,
        disk_stats=disk_stats,
        method=method,
        dog_sigma1=dog_sigma1,
        dog_sigma2=dog_sigma2,
        model_id=model_id,
        bg_sigma=bg_sigma,
        persistence=persistence,
        spot_radius=spot_radius,
        refine_centres=refine_centres,
        friedel_partner=friedel_partner,
        scan_average=scan_average,
    )

    # Resolve the distributed client up front — needed both to decide on GPU
    # routing and to submit the future below. An explicit `client=` argument
    # wins (the spyde.api / script path); the main_window/signal_tree lookups
    # are the in-app path.
    if client is None and signal_tree is not None:
        client = getattr(signal_tree, "client", None)
    dask_manager = getattr(main_window, "dask_manager", None) if main_window else None
    if client is None and dask_manager is not None:
        client = getattr(dask_manager, "client", None)

    # The cluster is built asynchronously on a background thread, so an early
    # Find Vectors run can arrive before `client` exists.  In the live app
    # (a dask_manager is present) WAIT for it — we run on a worker thread, so
    # blocking here doesn't freeze the UI — rather than silently degrading to
    # the local threaded scheduler below (slow, no GPU, no progressive preview;
    # that path is meant only for the no-cluster unit-test case).
    #
    # Exception: when Dask is disabled (SPYDE_NO_DASK=1, the migrated-test mode)
    # the DaskManager exists but is never started, so its client stays None
    # forever.  Don't wait there — fall straight through to the threaded
    # scheduler, which is exactly the no-cluster path that mode wants.
    import os
    if os.environ.get("SPYDE_NO_DASK") == "1":
        dask_manager = None
    if client is None and dask_manager is not None:
        log.debug("[find_vectors] waiting for Dask client to come up…")
        from spyde.compute_dispatch import reliable_sleep
        deadline = time.time() + 180.0
        while client is None and time.time() < deadline:
            if stopped_flag is not None and stopped_flag[0]:
                return None
            reliable_sleep(0.1)
            client = getattr(dask_manager, "client", None)
        if client is None:
            log.warning("[find_vectors] Dask client never came up — "
                        "falling back to local threaded compute")

    # Only annotate with the GPU resource when at least one worker actually
    # advertises it.  Annotating without such workers leaves every chunk task
    # stuck in no-worker state — the compute never starts.
    gpu_workers = False
    if client is not None:
        try:
            workers_info = client.scheduler_info(n_workers=-1)["workers"]
            gpu_workers = any(
                (w.get("resources") or {}).get("GPU")
                for w in workers_info.values()
            )
        except Exception:
            gpu_workers = False

    import dask
    import contextlib
    tic = time.time()
    annotate_ctx = (
        dask.annotate(resources={"GPU": 1}) if gpu_workers
        else contextlib.nullcontext()
    )
    with annotate_ctx:
        # meta= prevents dask from calling chunk_fn on empty arrays in the
        # client process for type inference.
        peaks_padded = da.map_overlap(
            chunk_fn,
            da_data,
            depth=depth_dict,
            boundary="reflect",
            dtype=np.float32,
            trim=False,
            drop_axis=sig_axes_idx,
            new_axis=new_axes_idx,
            chunks=out_chunks,
            meta=np.empty((0,) * (nav_dim + 2), dtype=np.float32),
        )
    toc = time.time()
    log.debug("Built Dask graph with map_overlap in %.1f s", toc - tic)

    # ── Live count map: count + write each chunk from the CLIENT side ────────
    # Counting/writing happens HERE in the client process — driven by an
    # on_chunk_done(nav_slices, block) callback as each chunk's result lands —
    # NOT inside the dask graph.  An in-graph map_blocks stage reading
    # block_info["array-location"] writes to the WRONG location on the
    # GPU-aware path: that dispatcher slices the array per-chunk, so each
    # sub-array's block location resets to (0, 0) and every chunk clobbers the
    # top-left of the buffer.  The global nav slice the callback receives is
    # always correct, and the write stays on the client (no worker-subprocess
    # shm write → no Windows teardown access-violation; cf. the VI path).
    #
    # The same callback also hands the RAW block to ``on_chunk_block`` so the
    # caller can render those positions while the batch is still running (the
    # progressive window's live signal plot) — the block is already here, so
    # this adds no compute and no dataset access.
    if shm_name is not None or on_chunk_block is not None:
        from multiprocessing import shared_memory as _shm_mod

        def _live_count_chunk(nav_slices, block):
            """Count finite peaks per nav position in this chunk's result and
            write them to the live shm buffer at the chunk's GLOBAL location.
            ``nav_slices`` indexes only the nav axes; ``block`` is the padded
            (nav…, n_peaks, cols) chunk result.  Best-effort, never raises."""
            if shm_name is not None:
                try:
                    counts = np.isfinite(block[..., 0]).sum(axis=-1).astype(np.float32)
                    shm = _shm_mod.SharedMemory(name=shm_name, create=False)
                    try:
                        buf = np.ndarray(tuple(nav_shape_full), dtype=np.float32,
                                         buffer=shm.buf)
                        buf[tuple(nav_slices)] = counts
                    finally:
                        shm.close()
                except Exception as e:
                    log.debug("live count-map shm write for %r failed: %s",
                              nav_slices, e)
            if on_chunk_block is not None:
                try:
                    on_chunk_block(tuple(nav_slices), block)
                except Exception as e:
                    log.debug("on_chunk_block for %r failed: %s", nav_slices, e)
    else:
        _live_count_chunk = None

    # ── Submit as a dask future — only this (background) thread blocks ───────
    if stopped_flag is not None and stopped_flag[0]:
        return None

    log.debug("computing...")
    tic = time.time()
    if client is not None:
        # GPU-aware dual-lane dispatcher when the cluster has a designated
        # GPU worker: dask's locality-driven placement starves the (much
        # faster) GPU worker, so we place per-chunk futures ourselves.
        # Per-method unset-default for the GPU lane: neural = "4"
        # (NEURAL_GPU_LANE_DEFAULT — must match _neural_block's
        # _gpu_task_allowed default), numba NXCORR keeps "one" (its kernels
        # serialise on the device).
        #
        # NEURAL IS GPU-ONLY: torch-CPU inference is 10-50x slower than the
        # batched GPU forward, so a mixed dispatch just parks the last
        # window-full of chunks on a crawling CPU lane (measured: the e2e
        # batch blew its 120 s budget). All chunks go to the GPU workers; the
        # CPU workers stay free (which is also why the desktop stays smooth).
        neural = method == METHOD_NEURAL
        lane_mode = "4" if neural else "one"
        # Apple-MPS neural: pin the whole run to ONE worker process (single Metal
        # context) — see _mps_neural_lane. Elsewhere (CUDA / CPU) keep the existing
        # per-method lane split. On Mac split_workers_for_gpu returns ([],[]) anyway
        # (it gates on numba CUDA), so without this the neural batch would spread
        # across every worker's MPS — the concurrent-context crash surface.
        if neural and _mps_neural_enabled():
            gpu_addrs, cpu_addrs = _mps_neural_lane(client)
        else:
            gpu_addrs, cpu_addrs = _split_workers_for_gpu(client, lane_mode)
            if neural:
                cpu_addrs = []
        if gpu_addrs and (cpu_addrs or neural):
            log.debug(
                f"[find_vectors] dispatcher lanes: "
                f"GPU={len(gpu_addrs)} worker(s), CPU={len(cpu_addrs)} worker(s)"
                f"{' (gpu-only)' if neural else ''}"
            )
            try:
                result_padded = _dispatch_chunks_gpu_aware(
                    client, peaks_padded, nav_dim, gpu_addrs, cpu_addrs,
                    stopped_flag=stopped_flag, on_chunk_done=_live_count_chunk,
                    lane_default_mode=lane_mode, gpu_only=neural,
                )
            except Exception as exc:
                # FIX 4 — uncatchable Metal abort on a Mac MPS worker kills the
                # WORKER PROCESS mid-chunk. dask surfaces that as a KilledWorker
                # (or the dispatcher's no-progress stall) rather than crashing the
                # app. Re-sending the same chunk to another MPS worker just
                # crash-loops, so on a worker-death-class failure during a NEURAL
                # run we demote the whole neural run to CPU and re-dispatch on the
                # CPU workers — the operation COMPLETES on CPU instead of failing.
                if neural and _is_worker_death(exc):
                    log.warning("[find_vectors] neural GPU worker died mid-run "
                                "(%s: %s); demoting neural to CPU and retrying",
                                type(exc).__name__, exc)
                    result_padded = _retry_neural_on_cpu(
                        client, peaks_padded, nav_dim, stopped_flag,
                        _live_count_chunk)
                    if result_padded is None:
                        return None
                else:
                    raise
            if result_padded is None:
                return None
        elif _live_count_chunk is not None:
            # Single-lane distributed path WITH a live preview: submit one
            # future per nav chunk so chunks land (and paint) progressively,
            # each with its correct global slice — same mechanism as the VI
            # progressive path (compute_with_live_buffer).
            result_padded = _compute_chunks_with_live_counts(
                client, peaks_padded, nav_dim, _live_count_chunk,
                stopped_flag=stopped_flag,
            )
            if result_padded is None:
                return None
        else:
            from spyde.compute_dispatch import poke_scheduler, reliable_sleep
            future = client.compute(peaks_padded)
            t_wait = time.time()
            last_poke = time.time()
            while not future.done():
                if stopped_flag is not None and stopped_flag[0]:
                    try:
                        future.cancel()
                    except Exception as e:
                        log.debug("cancelling find-vectors compute future failed: %s", e)
                    return None
                # No-progress watchdog (frozen task delivery — poke_scheduler).
                now = time.time()
                if now - t_wait > 5.0 and now - last_poke > 5.0:
                    last_poke = now
                    poke_scheduler(client, "find_vectors-monolithic")
                reliable_sleep(0.1)
            result_padded = future.result()
    else:
        # No distributed client (e.g. unit tests): local threaded scheduler,
        # pinned explicitly — a bare .compute() silently runs on any ambient
        # distributed Client (dask's global default when one exists).
        # This computes the small padded-peaks output, never the raw dataset.
        result_padded = peaks_padded.compute(scheduler="threads")
    toc = time.time()
    log.debug("Computed vectors in %.1f s", toc - tic)

    if stopped_flag is not None and stopped_flag[0]:
        return None

    # ── Unpack padded result into flat buffer (vectorised) ───────────────────
    # result_padded shape: (nav_y, nav_x, MAX_PEAKS, PEAK_COLS)  [4D]
    #                   or (t, nav_y, nav_x, MAX_PEAKS, PEAK_COLS) [5D]
    # Valid peaks have finite ky (col 0); NaN-padded slots are ignored.
    # np.nonzero returns C-order indices, so the flat buffer comes out already
    # sorted outermost-nav-dim first as SpyDEDiffractionVectors requires.
    valid = np.isfinite(result_padded[..., 0])
    nz = np.nonzero(valid)
    peaks_flat = result_padded[valid]              # (N_total, PEAK_COLS)
    N_total = peaks_flat.shape[0]

    flat_buffer = np.zeros((N_total, N_COLS), dtype=np.float32)
    if nav_dim == 2:
        iy_idx, ix_idx = nz[0], nz[1]
        flat_buffer[:, COL_TIME] = -1.0
    else:
        t_idx, iy_idx, ix_idx = nz[0], nz[1], nz[2]
        flat_buffer[:, COL_TIME] = t_idx.astype(np.float32)
    flat_buffer[:, 0] = ix_idx
    flat_buffer[:, 1] = iy_idx
    flat_buffer[:, COL_KX] = peaks_flat[:, PEAK_KX] * kx_scale + kx_offset
    flat_buffer[:, COL_KY] = peaks_flat[:, PEAK_KY] * ky_scale + ky_offset
    flat_buffer[:, COL_INTENSITY] = peaks_flat[:, PEAK_INTENSITY]
    flat_buffer[:, COL_CONFIDENCE] = peaks_flat[:, PEAK_CONFIDENCE]
    # sigma is measured in detector pixels; the vectors live in calibrated units
    flat_buffer[:, COL_SIGMA] = peaks_flat[:, PEAK_SIGMA] * float(np.sqrt(abs(kx_scale * ky_scale)))

    # ── Final shm write / completion callback ─────────────────────────────────
    if shm_name is not None or on_chunk_done is not None:
        # counts_full has shape nav_shape_full: (n_y, n_x) for 4D or
        # (n_t, n_y, n_x) for 5D — matches the buffer allocated by the action.
        counts_full = valid.sum(axis=-1)
        count_map = (counts_full.sum(axis=0) if nav_dim == 3
                     else counts_full).astype(np.int32)
        if shm_name is not None:
            from multiprocessing import shared_memory as _shm_mod
            try:
                shm_handle = _shm_mod.SharedMemory(name=shm_name, create=False)
                shm_buf = np.ndarray(nav_shape_full, dtype=np.float32, buffer=shm_handle.buf)
                shm_buf[:] = counts_full.astype(np.float32)
                shm_handle.close()
            except Exception as e:
                log.debug("final count-map shm write to %s failed: %s", shm_name, e)
        if on_chunk_done is not None:
            on_chunk_done((slice(None), slice(None)), count_map)

    log.debug("[do_compute_vectors] DONE: %d vectors over %s nav positions "
              "(%.2f per pattern)", N_total, int(np.prod(nav_shape_full)),
              N_total / max(1, int(np.prod(nav_shape_full))))

    # Snapshot the scan-step (navigation) calibration as lightweight axis records
    # so a saved/loaded vectors file reconstructs a calibrated scan grid without
    # the source dataset (the live Find-Vectors path still copies these from the
    # source onto the result tree; this is for the standalone round-trip).
    from spyde.signals.diffraction_vectors import _AxisLite
    nav_ax = [
        _AxisLite(scale=float(ax.scale), offset=float(ax.offset),
                  size=int(ax.size), units=str(getattr(ax, "units", "") or ""),
                  name=str(getattr(ax, "name", "") or ""))
        for ax in signal.axes_manager.navigation_axes
    ]
    return SpyDEDiffractionVectors.from_arrays(
        flat_buffer=flat_buffer,
        full_nav_shape=nav_shape_full,
        sig_shape=sig_shape,
        sig_axes=sig_ax,
        kernel_radius_px=float(kernel_r),
        kernel_radius_data=float(kernel_r) * sig_ax[0].scale,
        params=dict(params),
        nav_axes=nav_ax,
        inverse_angstrom_per_unit=_inverse_angstrom_per_unit(signal),
    )


def _copy_nav_axes_to(source_signal, target_signal):
    """Copy navigation axis calibration from source to target."""
    src_axes = source_signal.axes_manager.navigation_axes
    tgt_axes = target_signal.axes_manager.navigation_axes
    for i, ax in enumerate(src_axes):
        if i < len(tgt_axes):
            tgt_axes[i].scale = ax.scale
            tgt_axes[i].offset = ax.offset
            tgt_axes[i].units = ax.units
            tgt_axes[i].name = ax.name


def _inverse_angstrom_per_unit(signal):
    """Å⁻¹ per unit of the detector axes as they are shown now — the units
    the found values are in — or None when they carry no calibration."""
    from spyde.reciprocal_units import axis_unit_factor
    try:
        factor = axis_unit_factor(signal)
    except Exception:
        return None
    return None if factor is None else float(factor)
