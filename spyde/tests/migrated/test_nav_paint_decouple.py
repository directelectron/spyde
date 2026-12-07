"""Nav paint is decoupled from the dispatcher via a newest-wins painter thread.

The nav READ stays serial on the dispatcher, but PAINTING happens on _NavPainter so
a slow transport doesn't block reading the next slider position (the slider "catch"
fix). A frame superseded before it paints is dropped (newest-wins).
"""
import threading
import time

import numpy as np

from spyde.drawing.plots.plot import _nav_painter, _NavPainter
from spyde.tests.migrated._async import wait_until


def _wait(pred, timeout=3.0):
    return wait_until(pred, timeout)


class _RecorderPlot:
    """Stand-in Plot: records painted frames; its _set_array can be made slow."""
    def __init__(self, paint_delay=0.0):
        self.current_data = None
        self.painted = []
        self._paint_delay = paint_delay
        self._lock = threading.Lock()

    def paint_pass(self, data):
        """What the painter calls: the base frame, then a plot's staged overlay
        values. This stand-in has none, so it is the frame alone."""
        self._set_array(data)

    def _set_array(self, data):
        if self._paint_delay:
            time.sleep(self._paint_delay)
        with self._lock:
            self.painted.append(np.asarray(data).copy())


class TestNavPainter:
    def test_paint_happens_off_caller_thread(self):
        painter = _NavPainter()
        plot = _RecorderPlot()
        caller = threading.current_thread().ident
        seen = {}

        def _capture(d):
            seen["thread"] = threading.current_thread().ident
        plot._set_array = _capture

        painter.submit(plot, np.zeros((4, 4)))
        assert _wait(lambda: "thread" in seen)
        assert seen["thread"] != caller, "paint ran on the caller thread, not the painter"

    def test_newest_wins_drops_stale_paint(self):
        painter = _NavPainter()
        # A slow first paint occupies the painter; queue several more while it runs.
        plot = _RecorderPlot(paint_delay=0.2)
        painter.submit(plot, np.full((4, 4), 1.0))   # slow one starts
        time.sleep(0.02)
        # While the first paints, submit newer frames — only the LAST should paint.
        painter.submit(plot, np.full((4, 4), 2.0))
        painter.submit(plot, np.full((4, 4), 3.0))
        painter.submit(plot, np.full((4, 4), 9.0))   # newest
        # Wait for the queue to drain.
        assert _wait(lambda: len(plot.painted) >= 2, timeout=3.0)
        time.sleep(0.1)
        vals = [float(p[0, 0]) for p in plot.painted]
        # The slow first (1.0) painted; then ONLY the newest (9.0) — not 2.0/3.0.
        assert vals[0] == 1.0
        assert 9.0 in vals
        assert 2.0 not in vals and 3.0 not in vals, f"stale frames painted: {vals}"

    def test_slow_paint_does_not_block_submitter(self):
        painter = _NavPainter()
        plot = _RecorderPlot(paint_delay=0.3)
        painter.submit(plot, np.zeros((4, 4)))
        # Submitting again returns IMMEDIATELY even though a paint is in flight.
        t0 = time.perf_counter()
        painter.submit(plot, np.ones((4, 4)))
        submit_ms = (time.perf_counter() - t0) * 1000
        assert submit_ms < 50, f"submit blocked on the in-flight paint ({submit_ms:.0f}ms)"


class TestEnqueuePaint:
    def test_enqueue_sets_current_data_immediately(self):
        # Plot.enqueue_paint sets current_data now (so a concurrent read sees intent)
        # and paints off-thread. Use the real global painter with a recorder plot.
        plot = _RecorderPlot()
        frame = np.full((8, 8), 7.0)
        # Call the real method via the class (bind our recorder as self).
        from spyde.drawing.plots.plot import Plot
        Plot.enqueue_paint(plot, frame)
        assert plot.current_data is frame, "current_data not set immediately"
        assert _wait(lambda: len(plot.painted) == 1)
        np.testing.assert_array_equal(plot.painted[0], frame)


class TestANodeSwitchDropsTheOldNodesFrames:
    """A frame read for the node a window showed before must never paint after
    it changes node: it would fix the new node's tile band from the old node's
    counts, the binned pattern drawn black. Frames carry the node generation
    their read began in; a switch bumps it under the lock the painter paints
    with."""

    @staticmethod
    def _plot():
        plot = _RecorderPlot()
        plot._paint_lock = threading.Lock()
        plot._node_generation = 0
        return plot

    def test_a_frame_queued_before_the_switch_is_dropped(self):
        painter = _NavPainter()
        plot = self._plot()
        with plot._paint_lock:          # the painter waits, as during a switch
            painter.submit(plot, np.full((4, 4), 1.0), generation=0)
            time.sleep(0.05)
            plot._node_generation = 1
        painter.submit(plot, np.full((4, 4), 2.0), generation=1)
        assert _wait(lambda: len(plot.painted) == 1)
        time.sleep(0.1)
        assert [float(frame[0, 0]) for frame in plot.painted] == [2.0]

    def test_a_frame_read_across_the_switch_is_not_queued(self):
        from spyde.drawing.plots.plot import Plot
        plot = self._plot()
        read_began = plot._node_generation
        plot._node_generation += 1      # the window changed node mid-read
        Plot.enqueue_paint(plot, np.full((4, 4), 1.0), read_began)
        time.sleep(0.1)
        assert plot.painted == [] and plot.current_data is None

    def test_the_switch_waits_for_a_paint_in_progress(self):
        """The band is reset under the painter's lock, so never mid-paint."""
        painter = _NavPainter()
        plot = self._plot()
        plot._paint_delay = 0.3
        painter.submit(plot, np.zeros((4, 4)), generation=0)
        assert _wait(lambda: plot._paint_lock.locked(), timeout=2.0)
        started = time.perf_counter()
        with plot._paint_lock:
            waited = time.perf_counter() - started
            painting = len(plot.painted)
        assert painting == 1 and waited > 0.1
