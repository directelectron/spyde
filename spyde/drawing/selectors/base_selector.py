"""
base_selector.py — BaseSelector using anyplotlib widgets.

Replaces the pyqtgraph ROI-based selectors.  Each selector wraps an
anyplotlib interactive widget and uses its callback events to drive
slice-and-update of child plots.
"""
from __future__ import annotations

import functools
import logging
import threading
import time
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Union

import numpy as np

from de_shell.plotting.selectors.utils import broadcast_rows_cartesian

logger = logging.getLogger(__name__)

# Hard cap on how far an INTEGRATING region (rectangle / 1-D span) may extend
# along each navigation dimension. Clamped on the widget GEOMETRY (the ROI
# visibly stops growing) so a region read can never accidentally integrate a
# huge number of nav positions — the worst case is MAX_REGION_EXTENT_PER_DIM**k
# frames for a k-dimensional region (16 for a span, 16*16=256 for a rectangle).
# See selector1d.LinearRegionSelector / selector2d.RectangleSelector.
MAX_REGION_EXTENT_PER_DIM = 16

# Width an integrating region STARTS at, per navigation dimension, when it is
# first switched on. Not the same concern as the cap above: the cap stops a region
# growing without bound, while this decides what you get before you have dragged
# anything. Without it the 1-D span kept its construction geometry (x0=0, x1=10 in
# DATA units), which on a calibrated movie axis is the whole recording — the box
# claimed to integrate everything while _get_selected_indices quietly capped the
# READ at MAX_REGION_EXTENT_PER_DIM, so the drawn region and the displayed frame
# disagreed. Comfortably under the cap so the first drag can grow OR shrink.
DEFAULT_REGION_EXTENT_PER_DIM = 8

import os as _os
# Per-frame navigator trace logs are gated behind this (they fire on every
# crosshair move and flood the IPC log/panel at DEBUG, which adds real lag).
_NAV_TIMING = _os.environ.get("SPYDE_NAV_TIMING") == "1"


class _NavDispatcher:
    """A single serial worker thread that runs ALL navigator selector updates,
    one at a time — recreating the Qt app's behaviour, where every selector
    update ran on the one GUI event loop and never overlapped.

    Why this exists: the Electron port fired each update on its OWN
    ``threading.Timer`` thread, so updates ran CONCURRENTLY and raced hyperspy's
    CachedDaskArray block bookkeeping (``ValueError: (i, j) is not in list``).
    The fix was a per-signal lock around the cache call — but that lock then
    serialised the work in a way that STALLED the drag. Running every update on
    one dedicated thread removes the concurrency at the source: no race, so no
    lock, and the cache call is never re-entered. The drag stays responsive
    because the dispatcher is LATEST-WINS — a newer update for a selector
    replaces any still-queued older one (coalescing), exactly like the throttle
    intended.

    Per (selector, kwargs) we keep at most ONE pending job; submitting again
    overwrites it. The worker pulls the current job, runs it to completion, then
    looks for the next. So at any instant the in-flight job is the latest the
    user asked for, and stale intermediate positions are dropped without ever
    being computed.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: "dict[int, tuple]" = {}   # selector id -> (selector, kwargs)
        self._running = 0                        # jobs currently being run
        self._wake = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="nav-dispatch", daemon=True
        )
        self._thread.start()

    def submit(self, selector, **kwargs) -> None:
        """Queue (or replace) this selector's pending update. Latest wins."""
        with self._lock:
            self._pending[id(selector)] = (selector, kwargs)
        self._wake.set()

    def idle(self) -> bool:
        """Nothing queued AND nothing being run.

        Both halves are needed and only the first used to be visible. A caller
        asking "has the navigator caught up?" that looks at the queue alone gets
        ``True`` for the whole of an update that is running right now — which is
        the longest part. Anything deciding it can read the result (a test, a
        busy indicator) then reads it one update too early.
        """
        with self._lock:
            return not self._pending and self._running == 0

    def _run(self) -> None:
        while True:
            self._wake.wait()
            # Drain everything currently pending; new submissions that arrive
            # while we run are picked up on the next loop (their wake re-fires).
            # Count the batch as running BEFORE releasing the lock, or `idle`
            # reports true in the gap between clearing the queue and starting.
            with self._lock:
                jobs = list(self._pending.values())
                self._pending.clear()
                self._wake.clear()
                self._running += len(jobs)
            for selector, kwargs in jobs:
                try:
                    selector._run_update(**kwargs)
                except Exception as e:
                    logger.debug("nav dispatch update failed: %s", e)
                finally:
                    with self._lock:
                        self._running -= 1
            # This thread outlives every selector. Holding the last batch while
            # it waits would keep a closed window, and its whole dataset, alive
            # until the next navigator move anywhere.
            jobs = selector = kwargs = None


# One dispatcher for the whole process — the single serial lane all navigator
# updates flow through (the Qt event-loop equivalent).
_nav_dispatcher = _NavDispatcher()

# Module-level hooks fired (no args, on the dispatcher thread) whenever ANY
# selector commits a genuinely NEW position — the cross-cutting "navigation
# changed" pub for listeners that aren't tied to one selector (the console's
# live preview re-slices its expression at the new cursor). Unlike a selector's
# per-instance ``index_hooks``, these need no registration per selector and are
# NOT fired for force-only re-fires at an unchanged position (settle/contrast
# repaints). Hooks must be cheap/non-blocking (enqueue, don't compute).
NAV_CHANGE_HOOKS: list = []


def event_handler_fn(method: Callable) -> Callable:
    """Wrap a BOUND METHOD in a plain function for ``add_event_handler``.

    anyplotlib's ``add_event_handler`` does ``fn._event_types = …`` on the
    handler (callbacks.py), but a Python *bound method* is read-only and can't
    take attributes → ``'method' object has no attribute '_event_types'``, so the
    whole selector widget fails to init (no crosshair/rectangle, dead navigator).
    A module-level function wrapper accepts the attribute. The caller MUST keep a
    reference to the returned wrapper (e.g. store it on the selector) or it (and
    anyplotlib's weak callback registration) may be garbage-collected."""
    @functools.wraps(method)
    def _handler(*args, **kwargs):
        return method(*args, **kwargs)
    return _handler

if TYPE_CHECKING:
    from spyde.drawing.plots.plot import Plot
    from spyde.drawing.plots.plot_window import PlotWindow


class _StubWidget:
    """Shim so sidebar code that calls widget.hide() doesn't raise."""
    def hide(self) -> None: pass
    def show(self) -> None: pass
    def setVisible(self, v: bool) -> None: pass


class BaseSelector:
    """
    Base class for anyplotlib-backed selectors.

    Parameters
    ----------
    parent : Plot | PlotWindow
        The data-source plot.
    children : Plot | list[Plot]
        Child plots that receive sliced data when the selector moves.
    update_function : callable | list[callable]
        Called as ``fn(selector, child_plot, indices)`` → new data for child.
    live_delay : int
        Debounce delay in milliseconds before dispatching the update.
    multi_selector : bool
        If True, chain-compose with upstream selectors.
    """

    def __init__(
        self,
        parent: Union["PlotWindow", "Plot"],
        children: Union["Plot", List["Plot"]],
        update_function: Union[Callable, List[Callable]],
        width: int = 3,
        color: str = "green",
        hover_color: str = "red",
        live_delay: int = 2,
        resize_on_move: bool = False,
        multi_selector: bool = False,
    ):
        self.parent = parent
        self.color = color
        self.hover_color = hover_color
        # Used as a THROTTLE interval (see update_data). Enforce a sane minimum so
        # a continuous drag submits at most ~25 computes/sec instead of one per
        # mouse event (~60/sec) — the latter floods Dask with superseded futures
        # and the navigator stutters / new chunks don't paint while loading.
        self.live_delay = max(float(live_delay), 40.0) / 1000.0  # ms → s
        self.multi_selector = multi_selector

        if not isinstance(children, list):
            self.children: Dict["Plot", Callable] = {children: update_function}
            self.active_children: List["Plot"] = [children]
            if hasattr(children, "plot_window") and children.plot_window is not None:
                children.plot_window.parent_selector = self
        else:
            self.children = {}
            self.active_children = []
            for child, fn in zip(children, update_function):
                self.children[child] = fn
                self.active_children.append(child)
                if hasattr(child, "parent_selector"):
                    child.parent_selector = self

        # No Qt widget — stub so sidebar compatibility shims don't break
        self.widget = _StubWidget()
        self.is_integrating = False
        self.current_indices: np.ndarray | None = None
        self.linked_selectors: list = []

        # Hooks fired (with the new indices) whenever the selection changes —
        # used by feature overlays (e.g. Find Vectors / Orientation markers) to
        # redraw on the signal plot as the navigator moves. Each is called
        # ``hook(indices)``; exceptions are swallowed so one bad overlay can't
        # break navigation.
        self.index_hooks: list = []

        # Hooks fired when the USER touches this selector — one per pointer
        # event, on the event thread, BEFORE anything is read. Each is called
        # ``hook(selector)``; exceptions are swallowed.
        #
        # Deliberately NOT index_hooks: those fire after a read, from EVERY
        # update including the internal forced re-fires (the settle timer, a
        # contrast repaint, a progressive preview refreshing the parked
        # position), so they cannot answer "did a human do this?". Anything that
        # must hand control to the user on first touch needs that question
        # answered exactly, and answering it by inference — "the nav index
        # changed, so someone must have dragged" — has holes: `_run_update`
        # short-circuits a repeat position, so a grab that ends where it began
        # produces no changed index at all, and a read that never reaches the
        # listener (declined, coalesced away) produces nothing either.
        # See ProgressiveSignalPreview._user_owns.
        self.interaction_hooks: list = []

        # anyplotlib widget (set by subclasses)
        self.roi = None   # Alias for the anyplotlib Widget
        self._widget = None  # type: anyplotlib Widget

        # Throttle: drop ROI/crosshair drag events that arrive within live_delay
        # of the last fire (the dispatcher reads the latest position when it
        # runs). All updates then run serially on the single _nav_dispatcher
        # thread, so there is NO concurrency to guard — no generation counters,
        # no per-signal cache lock. Latest-wins is handled by the dispatcher
        # coalescing repeated submissions for this selector into one pending job.
        self._last_fire_t = 0.0
        # Settle re-fire: a single trailing timer, (re)armed on every move and
        # cancelled by the next move, that fires ONE forced update once motion
        # stops. See update_data — it guarantees the resting frame computes even
        # though every intermediate future got cancelled by latest-wins.
        self._settle_timer: threading.Timer | None = None
        self.update_function = update_function
        self._last_size_sig = None

    # ── Indexing ──────────────────────────────────────────────────────────────

    def _display_axes(self):
        """The (x_axis, y_axis) HyperSpy axes the parent plot is drawn against,
        in widget-coordinate order (axis 0 = x = columns, axis 1 = y = rows).

        The plot's image is rendered with these axes' CALIBRATION (scale +
        offset + units), so the interactive widget reports its position in their
        DATA coordinates — e.g. nanometres for a 3 nm-step navigator. Returns
        ``None`` when calibration is unavailable (then coords are pixel
        indices already)."""
        plot = self.current_plot
        if plot is None or getattr(plot, "plot_state", None) is None:
            return None
        try:
            sig = plot.plot_state.current_signal
            sig_axes = sig.axes_manager.signal_axes
            # anyplotlib draws against signal_axes (for a navigator plot these
            # ARE the navigation axes). signal_axes is in (x, y) order.
            if len(sig_axes) >= 2:
                return sig_axes[0], sig_axes[1]
        except Exception as e:
            logger.debug("reading display axes for index mapping failed: %s", e)
        return None

    def _data_to_index(self, value_x: float, value_y: float) -> tuple[int, int]:
        """Convert a 2-D widget position to integer array indices.

        anyplotlib's 2-D overlay widgets (crosshair / rectangle) report their
        position in IMAGE-PIXEL coordinates — the widget math in figure_esm.js
        (``_canvasToImg2d`` / ``_imgToCanvas2d``) is pure image pixels and never
        applies the axes' ``scale``/``offset`` (only the 1-D widgets use data
        coords). So the widget value IS already the array index; just round it.

        Do NOT divide by the axes' scale/offset here: that double-corrects a
        calibrated scan (a 3 nm-step navigator would map the right pixel to the
        wrong frame). The displayed axis calibration only drives the scale bar /
        tooltip, not the widget readback."""
        return int(round(value_x)), int(round(value_y))

    def _get_selected_indices(self) -> np.ndarray:
        raise NotImplementedError("Subclasses must implement _get_selected_indices.")

    def _get_selected_indices_and_clip(self) -> np.ndarray:
        indices = self._get_selected_indices()
        plot = self.current_plot
        if plot is None or plot.plot_state is None:
            return indices
        axes_manager = plot.plot_state.current_signal.axes_manager
        if axes_manager.navigation_dimension > 0:
            clip_shape = axes_manager.navigation_shape
        else:
            clip_shape = axes_manager.signal_shape
        # Region selectors (circle/annular) encode geometry rows whose column
        # count doesn't match the nav/signal dimensionality — clipping is
        # meaningless there, so only clip true index arrays.
        idx = np.asarray(indices)
        if idx.ndim == 2 and idx.shape[-1] == len(clip_shape):
            return np.clip(idx, 0, np.array(clip_shape) - 1)
        return idx

    def get_selected_indices(self) -> np.ndarray:
        if self.multi_selector:
            upstream = [s._get_selected_indices_and_clip()
                        for s in self.upstream_selectors()]
            current = self._get_selected_indices_and_clip()
            return broadcast_rows_cartesian(*(upstream + [current]))
        return self._get_selected_indices_and_clip()

    @property
    def current_plot(self) -> "Plot | None":
        from spyde.drawing.plots.plot_window import PlotWindow
        from spyde.drawing.plots.plot import Plot
        if isinstance(self.parent, Plot):
            return self.parent
        if isinstance(self.parent, PlotWindow):
            return self.parent.current_plot_item
        return None

    def upstream_selectors(self) -> list:
        selectors = []
        current = self.parent
        while hasattr(current, "parent_selector") and current.parent_selector is not None:
            selectors.append(current.parent_selector)
            current = current.parent_selector.parent
        return selectors

    # ── Update dispatch ───────────────────────────────────────────────────────

    def update_data(self, ev=None, *, user: bool = False) -> None:
        """Trigger a navigator update on the single serial dispatcher.

        ``user=True`` means "a pointer event caused this" and is passed ONLY by
        the widget event handlers in selector1d/selector2d. It fires
        :attr:`interaction_hooks` and changes nothing else about the update —
        the dispatcher, the coalescing and the settle re-fire below are all
        untouched. Default False so a programmatic caller (multiplot_manager
        wiring a new plot, the CSB width change, the strain reference selector)
        can never be mistaken for a human.

        Every selector move just queues the LATEST position on the dispatcher
        (coalescing: a newer submit replaces any still-queued one for this
        selector). The dispatcher runs one update at a time, and the per-future
        staleness guard in ``_on_plot_ready`` drops any frame that a newer
        position has already superseded — so the DP always converges on the
        cursor's final position without us tracking in-flight frames here.

        This mirrors the proven Qt design: submit-latest + drop-stale. The earlier
        Electron port added self-pacing (skip while a frame is in flight, then a
        trailing re-fire) on top of this, which created a self-perpetuating timer
        loop that re-emitted the same handful of shm buffers forever — removed.

        Settle re-fire: during a fast drag, every intermediate get_inds /
        write_shared_array future is CANCELLED by the next move (latest-wins +
        hyperspy's cache GC dropping its deps), so they never compute a real frame
        — the buffer keeps the last frame that happened to survive. When motion
        stops (including just holding still mid-drag, no mouse-up), nothing
        re-submits the resting position, so the DP is stuck on that stale frame
        even though a single re-fire would resolve it. We therefore (re)arm ONE
        trailing timer here; the next move cancels it, and when the user finally
        rests it fires a single FORCED update for the resting position. Because no
        newer move follows, that future is not cancelled and paints. This timer has
        NO in-flight gate (unlike the removed self-pacing), so it cannot wedge.
        """
        if user:
            # Fired FIRST, before the read is even queued: a listener whose job
            # is "the panel is the user's now" must be right at the moment of
            # the touch, not once a frame comes back (which for a
            # progressively-filled window may be never).
            for hook in list(self.interaction_hooks):
                try:
                    hook(self)
                except Exception as e:
                    logger.debug("interaction hook failed: %s", e)
        _nav_dispatcher.submit(self)
        self._arm_settle()

    def _arm_settle(self) -> None:
        """(Re)arm the single settle timer — fires one forced update once motion
        stops (see update_data). Cancelled and replaced by the next move."""
        t = self._settle_timer
        if t is not None:
            t.cancel()
        # Wait a touch longer than live_delay (already in SECONDS) so a continuing
        # drag always cancels this before it fires; ~120 ms of stillness = settled.
        delay = max(0.12, (self.live_delay or 0.0) + 0.1)
        nt = threading.Timer(delay, self._settle_fire)
        nt.daemon = True
        self._settle_timer = nt
        nt.start()

    def _settle_fire(self) -> None:
        """Motion has stopped — force one final update for the resting position so
        the frame that all the cancelled in-flight futures never produced actually
        computes and paints. force=True bypasses the dup short-circuit in
        _run_update (an earlier move already committed current_indices here)."""
        self._settle_timer = None
        # settle=True → the resting frame paints at FULL resolution (see
        # _run_update / Plot._set_array two-tier LOD). force=True bypasses the
        # dup short-circuit at this already-committed position.
        _nav_dispatcher.submit(self, force=True, settle=True)

    def delayed_update_data(self, force: bool = False, update_contrast: bool = False) -> None:
        """Public entry point: queue an update on the single serial dispatcher.

        All navigator updates run on ONE worker thread (the Qt event-loop
        equivalent), so they never overlap and the cache is never re-entered —
        hence no per-signal cache lock is needed. Latest-wins: a newer submission
        for this selector replaces any still-queued one."""
        _nav_dispatcher.submit(self, force=force, update_contrast=update_contrast)

    def _run_update(self, force: bool = False, update_contrast: bool = False,
                    settle: bool = False) -> None:
        """The actual update body — ALWAYS runs on the dispatcher thread, one at a
        time. Because nothing else can be running an update concurrently, the
        cache call inside ``fn`` is safe without a lock and the generation /
        stale-body gymnastics are unnecessary (a superseded position was already
        dropped from the dispatcher's pending slot before it ever ran)."""
        try:
            indices = self.get_selected_indices()
        except Exception:
            return

        # Short-circuit a repeat of the SAME position. anyplotlib fires BOTH
        # pointer_move and pointer_up for a single release, so one interaction
        # produces two submits with identical indices; without this they'd both
        # recompute the same frame. Commit current_indices UP FRONT (not at the
        # end) so the duplicate skips here even if it runs back-to-back before the
        # body finishes. force=True bypasses (repaint after a signal/contrast
        # change at an unchanged position).
        changed = not np.array_equal(indices, self.current_indices)
        if not changed and not force:
            return
        self.current_indices = indices

        # Per-frame index trace — gated (fires on every move). The per-child
        # update-function names answer "which function does this link dispatch
        # to?", the first question when a display does not follow the drag.
        if _NAV_TIMING:
            logger.debug("[NAV-IDX] %s id=%d indices=%s force=%s multi=%s "
                         "children=%s",
                         type(self).__name__, id(self),
                         np.asarray(indices).tolist(), force, self.multi_selector,
                         [(id(c), getattr(f, "__qualname__", repr(f)))
                          for c, f in self.children.items()])

        for child, fn in self.children.items():
            try:
                # Stash `settle` where the update fn can see it: an EXPENSIVE-tier
                # nav read is submitted async (returns None here) and paints later
                # from its callback, so it needs to know at SUBMIT time whether the
                # resting frame should paint at full resolution. Consumed by
                # _submit_async_nav_read; harmless for the synchronous path.
                child._pending_settle = settle
                # The node this read is for: a frame read before the window
                # changed node is dropped by the painter, not painted.
                generation = getattr(child, "_node_generation", 0)
                new_data = fn(self, child, indices)
                if new_data is not None:
                    # A CHEAP synchronous frame is painting now — supersede any
                    # in-flight EXPENSIVE async read so a late-landing stale async
                    # result can't clobber this newer frame (its callback no-ops once
                    # _nav_future is cleared). Covers expensive→cheap transitions
                    # (a big region dragged small, or moving off a derived node).
                    nf = getattr(child, "_nav_future", None)
                    if nf is not None:
                        try:
                            nf.cancel()
                        except Exception:
                            pass
                        child._nav_future = None
                    # Paint OFF the dispatcher thread (newest-wins painter) so this
                    # transport doesn't block reading the NEXT slider position — the
                    # slider stays live and the display lags a frame behind + catches up
                    # (instead of the slider "catching" at slow frames). A frame
                    # superseded before it paints is dropped. See Plot.enqueue_paint /
                    # _NavPainter.
                    child.enqueue_paint(new_data, generation)
                # Overlay children of the displayed node follow this position too,
                # including when the base read went async or declined: an overlay
                # must not sit at the position of a frame that is no longer shown.
                try:
                    from spyde.drawing.overlays import refresh_overlays
                    from spyde.drawing.update_functions import \
                        update_from_navigation_selection
                    # Only a navigator position names a scan position the
                    # displayed node may have binned or cropped.
                    navigating = fn is update_from_navigation_selection
                    refresh_overlays(child, indices,
                                     integrating=self.is_integrating,
                                     selector=self if navigating else None)
                except Exception as e:
                    logger.debug("overlay refresh failed: %s", e)
                if new_data is None:
                    continue
                if update_contrast:
                    child.needs_auto_level = True
                # Chain to a downstream navigator (5-D: time → spatial → DP). The
                # gate is True when this child's window is itself a navigator with
                # its own selectors.
                mm = child.multiplot_manager
                gate = (mm is not None
                        and child.plot_window in mm.navigation_selectors)
                if _NAV_TIMING:
                    logger.debug("[CHAIN] %s updated child win=%s gate=%s",
                                 type(self).__name__,
                                 getattr(child, "window_id", None), gate)
                if gate:
                    downstream = mm.navigation_selectors[child.plot_window]
                    for child_sel in downstream:
                        # force=True: an UPSTREAM navigator moved, so the downstream
                        # selector's composed index (which includes our new
                        # position) changed even though ITS OWN widget didn't.
                        # Without force, _run_update's dup short-circuit can decide
                        # "same widget position → skip" and the deeper plot (the DP
                        # in a 5-D stack) never recomputes — the bug where moving
                        # the time axis updated the real-space image but not the DP.
                        child_sel.delayed_update_data(force=True)
            except Exception as e:
                logger.debug("selector update failed: %s", e)

        # Fire index hooks (overlays) with the committed position.
        for hook in self.index_hooks:
            try:
                hook(indices)
            except Exception as e:
                logger.debug("index hook failed: %s", e)

        # Notify the module-level listeners that the navigation position
        # genuinely MOVED — skipped for force-only re-fires at an unchanged
        # position, so a settle/contrast repaint doesn't re-trigger listeners.
        if changed:
            for hook in list(NAV_CHANGE_HOOKS):
                try:
                    hook()
                except Exception as e:
                    logger.debug("nav change hook failed: %s", e)

    # ── Visibility ─────────────────────────────────────────────────────────────

    def hide(self) -> None:
        if self._widget is not None:
            try:
                self._widget.hide()
            except Exception as e:
                logger.debug("hiding selector widget failed: %s", e)

    def show(self) -> None:
        if self._widget is not None:
            try:
                self._widget.show()
            except Exception as e:
                logger.debug("showing selector widget failed: %s", e)

    def close(self) -> None:
        self.hide()
        # Stop a pending settle re-fire so it can't submit against a closed plot.
        t = getattr(self, "_settle_timer", None)
        if t is not None:
            try:
                t.cancel()
            except Exception:
                pass
            self._settle_timer = None
        # A bare widget.hide() only emits a targeted event that a later full
        # repaint overwrites, so the ROI lingers. Re-push the panel so the
        # hidden selector actually disappears (e.g. when its output window is
        # closed). Matches set_integrating's _force_overlay_repaint.
        try:
            get = getattr(self, "_get_plot2d", None) or getattr(self, "_get_plot1d", None)
            if get is not None:
                panel = get()
                if panel is not None:
                    panel._push()
        except Exception as e:
            logger.debug("re-pushing panel on selector close failed: %s", e)


# The halves of the point/region composites (IntegratingSelector1D,
# IntegratingSSelector2D), each of which keeps its own ``index_hooks``.
_COMPOSITE_HALVES = ("_inf_line_selector", "_linear_region_selector",
                     "_crosshair_selector", "_rect_selector")


def index_hook_targets(selector) -> list:
    """Every selector whose ``index_hooks`` fire when *selector* moves.

    A navigation selector is usually a composite that swaps between a point
    and an integrating region, and each half keeps its own hook list. The
    composite forwards ``index_hooks`` to whichever half is active when it is
    read, so a hook added through it stops firing the moment the user toggles
    Integrate. Hook every half instead.
    """
    targets = [half for half in (getattr(selector, name, None) for name in _COMPOSITE_HALVES)
               if getattr(half, "index_hooks", None) is not None]
    if targets:
        return targets
    return [selector] if getattr(selector, "index_hooks", None) is not None else []


class IntegratingSelectorMixin:
    """Mixin that provides integrate-over-region behaviour."""
    is_integrating: bool = False

    def set_integrating(self, enabled: bool) -> None:
        self.is_integrating = enabled
        self.delayed_update_data(force=True)
