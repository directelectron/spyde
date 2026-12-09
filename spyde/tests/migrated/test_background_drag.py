"""The background preview must follow the band as it is dragged.

The geometry of a range widget is on ``event.source``, not on the event —
anyplotlib's ``Event`` carries x/y and a few scalars, and the widget it hands
back carries ``x0``/``x1``. Reading them off the event returned None every
time, so the drag handler bailed at its first check and the preview never
moved. The same mistake the Fit handles made.
"""
from __future__ import annotations

import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import hyperspy.api as hs

from spyde.actions import background_action
from spyde.actions.background_action import bg_apply, bg_close, bg_open
from spyde.tests.migrated._async import call_on_loop, quiesce, wait_until


def _spectrum_image(ny=3, nx=4, nc=192):
    """A decaying background with a peak on top of it."""
    x = np.linspace(10.0, 200.0, nc)
    y = 5e5 * x ** -2.0 + 400.0 * np.exp(-0.5 * ((x - 140.0) / 8.0) ** 2) + 5.0
    data = np.tile(y, (ny, nx, 1))
    s = hs.signals.Signal1D(data)
    ax = s.axes_manager.signal_axes[0]
    ax.offset, ax.scale = float(x[0]), float(x[1] - x[0])
    s.metadata.General.title = "bg test"
    return s


@pytest.fixture
def opened(window):
    session = window["window"]
    session._add_signal(_spectrum_image())
    tree = window["signal_trees"][0]
    plot = next(iter(tree.signal_plots))
    call_on_loop(session, lambda: bg_open(session, plot, {}))
    assert quiesce(session), "the first preview never landed"
    return session, plot, tree, tree._bg_wizard


class _Src:
    def __init__(self, x0, x1):
        self.x0, self.x1 = x0, x1


class _Event:
    def __init__(self, x0, x1, event_type="pointer_move"):
        self.source = _Src(x0, x1)
        self.event_type = event_type


def _drag(session, wiz, event):
    """Deliver one drag step where the app does — on the loop — and wait for
    the preview fit it starts to land."""
    call_on_loop(session, lambda: wiz._on_drag(event))
    assert quiesce(session), "the preview fit never landed"


class TestTheDragIsHeard:
    def test_the_geometry_comes_off_event_source(self, window, opened):
        session, _plot, _tree, wiz = opened
        _drag(session, wiz, _Event(60.0, 90.0))
        assert wiz.window == (60.0, 90.0)

    def test_an_event_without_a_source_is_ignored(self, window, opened):
        """A bare event carries no x0/x1 — that is the whole bug, so a stray
        one must not blank the window."""
        session, _plot, _tree, wiz = opened
        before = wiz.window

        class _Bare:
            event_type = "pointer_move"
        _drag(session, wiz, _Bare())
        assert wiz.window == before

    def test_a_dict_event_works_too(self, window, opened):
        session, _plot, _tree, wiz = opened
        _drag(session, wiz, {"x0": 40.0, "x1": 70.0})
        assert wiz.window == (40.0, 70.0)

    def test_the_window_is_normalised(self, window, opened):
        """Dragging right-to-left gives x1 < x0."""
        session, _plot, _tree, wiz = opened
        _drag(session, wiz, _Event(90.0, 60.0))
        assert wiz.window == (60.0, 90.0)


class TestThePreviewFollows:
    def test_the_curve_changes_when_the_band_moves(self, window, opened):
        """The point of it: a different window fits a different background."""
        session, _plot, _tree, wiz = opened
        _drag(session, wiz, _Event(20.0, 60.0))
        first = np.array(wiz._line._entry()["data"])
        _drag(session, wiz, _Event(120.0, 190.0))
        second = np.array(wiz._line._entry()["data"])
        assert not np.allclose(first, second), "the preview did not move"

    def test_the_line_is_updated_in_place_not_rebuilt(self, window, opened):
        """Removing and re-adding a line every drag frame is heavy AND does
        not repaint during the drag — the curve simply does not follow."""
        session, _plot, _tree, wiz = opened
        _drag(session, wiz, _Event(20.0, 60.0))
        line = wiz._line
        for x0 in (30.0, 40.0, 50.0):
            _drag(session, wiz, _Event(x0, x0 + 40.0))
        assert wiz._line is line, "the preview line was rebuilt mid-drag"

    def test_only_one_background_line_exists(self, window, opened):
        session, plot, _tree, wiz = opened
        for x0 in (20.0, 30.0, 40.0):
            _drag(session, wiz, _Event(x0, x0 + 40.0))
        p1 = plot._plot1d
        labels = [e.get("label") for e in p1._state["extra_lines"]]
        assert labels.count("background") == 1


class TestTheCurveStaysOnScale:
    """The background is drawn — and subtracted — across the WHOLE axis, not
    just the window. A PowerLaw whose `origin` sits on an axis that reaches
    zero is singular there, so a window on the far side of a peak extrapolated
    to 3e9 at the left edge: the plot's y-range blew away and the spectrum
    vanished behind it.
    """

    @staticmethod
    def _axis_from_zero(session):
        s = _spectrum_image()
        ax = s.axes_manager.signal_axes[0]
        ax.offset = 0.0                     # the axis now reaches the origin
        session._add_signal(s)
        return s

    def test_a_window_right_of_the_peak_does_not_explode(self, window):
        session = window["window"]
        self._axis_from_zero(session)
        tree = window["signal_trees"][-1]
        plot = next(iter(tree.signal_plots))
        call_on_loop(session, lambda: bg_open(session, plot, {}))
        assert quiesce(session)
        wiz = tree._bg_wizard
        wiz.model_kind = "PowerLaw"

        data = np.asarray(wiz.signal.data, float)
        peak = float(np.nanmax(data))
        x = wiz.axis()
        _drag(session, wiz, _Event(float(x[len(x) * 3 // 4]), float(x[-1])))

        curve = np.array(wiz._line._entry()["data"])
        assert np.isfinite(curve).all()
        assert float(np.max(curve)) < 100 * peak, (
            f"the background extrapolated to {np.max(curve):.3g} against a "
            f"peak of {peak:.3g} — the plot's y-range is gone")

    def test_the_origin_is_moved_off_a_zero_based_axis(self, window):
        session = window["window"]
        self._axis_from_zero(session)
        tree = window["signal_trees"][-1]
        plot = next(iter(tree.signal_plots))
        call_on_loop(session, lambda: bg_open(session, plot, {}))
        assert quiesce(session)
        wiz = tree._bg_wizard
        wiz.model_kind = "PowerLaw"
        spec = wiz.build_spec()
        assert spec.components[0]["origin"].value < 0.0

    def test_it_is_left_at_zero_when_the_axis_does_not_reach_it(self, window,
                                                                opened):
        """HyperSpy's convention, kept wherever it is safe — the fixture's
        axis starts at 10."""
        session, _plot, _tree, wiz = opened
        wiz.model_kind = "PowerLaw"
        assert wiz.build_spec().components[0]["origin"].value == 0.0


class TestDragCost:
    """A pointer_move redraws; the state message waits for the release."""

    @staticmethod
    def _states(window):
        return [m for m in window["messages"] if m.get("type") == "bg_state"]

    def test_a_live_move_does_not_emit_state(self, window, opened):
        session, _plot, _tree, wiz = opened
        before = len(self._states(window))
        _drag(session, wiz, _Event(20.0, 60.0, "pointer_move"))
        assert len(self._states(window)) == before

    def test_the_release_emits_state(self, window, opened):
        session, _plot, _tree, wiz = opened
        before = len(self._states(window))
        _drag(session, wiz, _Event(20.0, 60.0, "pointer_up"))
        assert len(self._states(window)) > before


class TestScoping:
    def test_closing_removes_the_band_and_the_curve(self, window, opened):
        session, plot, tree, wiz = opened
        p1 = plot._plot1d
        _drag(session, wiz, _Event(20.0, 60.0))
        assert any(e.get("label") == "background"
                   for e in p1._state["extra_lines"])
        assert p1._widgets

        bg_close(session, plot, {})
        assert not any(e.get("label") == "background"
                       for e in p1._state["extra_lines"])
        assert not p1._widgets, "the span outlived the caret"
        assert getattr(tree, "_bg_wizard", None) is None


def _expected_curve(wiz, window, spectrum=None):
    """The curve a fit at *window* draws, computed directly."""
    x = wiz.axis()
    if spectrum is None:
        spectrum = np.asarray(wiz.plot.current_data, float).squeeze()
    spec = background_action.background_spec(wiz.model_kind, window, x, spectrum)
    return background_action.fit_spectrum(spec, x, spectrum)[1].astype(np.float32)


class _HeldFits:
    """Records each fit's window and holds the first one until released, so a
    burst of drags lands while it is in flight."""

    def __init__(self, monkeypatch):
        self.windows, self.gate = [], threading.Event()
        real = background_action.background_spec

        def held(kind, window, x, seed):
            self.windows.append(tuple(window))
            if len(self.windows) == 1:
                self.gate.wait(10.0)
            return real(kind, window, x, seed)
        monkeypatch.setattr(background_action, "background_spec", held)


class TestADragIsCoalesced:
    """Pointer moves arrive far faster than a preview fit finishes. Fitting
    each one on the loop queued every step behind the last — a third of a
    second each on a real spectrum image — so the curve trailed the band by
    tens of seconds. At most one fit is in flight, and the one after it reads
    the window as it is then: the latest position wins."""

    def test_a_burst_costs_two_fits_and_the_last_is_the_final_window(
            self, window, opened, monkeypatch):
        session, _plot, _tree, wiz = opened
        held = _HeldFits(monkeypatch)

        def burst():
            for step in range(20):
                wiz._on_drag(_Event(20.0 + step, 60.0 + step))
            wiz._on_drag(_Event(45.0, 85.0, "pointer_up"))
        call_on_loop(session, burst)
        held.gate.set()
        assert quiesce(session)

        assert len(held.windows) == 2, f"{len(held.windows)} fits for one burst"
        assert held.windows[-1] == (45.0, 85.0)

    def test_the_curve_on_release_is_the_fit_at_the_final_window(
            self, window, opened):
        session, _plot, _tree, wiz = opened

        def burst():
            for step in range(10):
                wiz._on_drag(_Event(20.0 + 3 * step, 60.0 + 3 * step))
            wiz._on_drag(_Event(50.0, 95.0, "pointer_up"))
        call_on_loop(session, burst)
        assert quiesce(session)

        drawn = np.array(wiz._line._entry()["data"])
        np.testing.assert_allclose(drawn, _expected_curve(wiz, (50.0, 95.0)))

    def test_the_release_sends_one_state_at_the_final_window(self, window,
                                                             opened):
        session, _plot, _tree, wiz = opened
        before = len(TestDragCost._states(window))

        def burst():
            for step in range(10):
                wiz._on_drag(_Event(20.0 + step, 60.0 + step))
            wiz._on_drag(_Event(30.0, 70.0, "pointer_up"))
        call_on_loop(session, burst)
        assert quiesce(session)

        states = TestDragCost._states(window)[before:]
        assert len(states) == 1
        assert (states[0]["x0"], states[0]["x1"]) == (30.0, 70.0)

    def test_a_preview_that_cannot_start_does_not_jam_the_next(self, window,
                                                                opened):
        """Reading what to fit can fail — nothing displayed yet. That used to
        leave the in-flight flag set, and no preview ever ran again."""
        session, plot, _tree, wiz = opened
        shown = plot.current_data
        plot.current_data = None
        _drag(session, wiz, _Event(20.0, 60.0, "pointer_up"))
        assert not wiz._preview_running
        plot.current_data = shown
        _drag(session, wiz, _Event(30.0, 70.0, "pointer_up"))
        drawn = np.array(wiz._line._entry()["data"])
        np.testing.assert_allclose(drawn, _expected_curve(wiz, (30.0, 70.0)))


class TestThePreviewFitsTheDisplayedSpectrum:
    """The preview is the spectrum on screen, read from the plot. Reading it
    from the signal is a read of the whole scan on a lazy spectrum image, per
    drag step — and it fitted the scan's mean, not what the user is looking at.
    """

    @staticmethod
    def _open_lazy(window):
        import dask.array as da

        session = window["window"]
        s = _spectrum_image()
        s.data = s.data * np.arange(1, 13, dtype=float).reshape(3, 4, 1)
        reads = []

        def counted(block):
            reads.append(block.shape)
            return block
        lazy = s.as_lazy()
        lazy.data = da.from_array(s.data, chunks=(1, 4, -1)).map_blocks(
            counted, dtype=s.data.dtype)
        # A navigator of its own, so building one does not read the scan
        # while the test is counting reads.
        session._add_signal(lazy, navigator_override=hs.signals.Signal2D(
            np.ones((3, 4))))
        tree = window["signal_trees"][-1]
        plot = next(iter(tree.signal_plots))
        call_on_loop(session, lambda: bg_open(session, plot, {}))
        assert quiesce(session)
        return session, plot, tree._bg_wizard, reads

    def test_a_drag_does_not_read_the_scan(self, window):
        session, _plot, wiz, reads = self._open_lazy(window)
        reads.clear()
        for x0 in (20.0, 30.0, 40.0):
            _drag(session, wiz, _Event(x0, x0 + 40.0))
        _drag(session, wiz, _Event(50.0, 90.0, "pointer_up"))
        assert reads == [], f"the drag read {len(reads)} blocks of the scan"

    def test_the_curve_is_fitted_to_the_displayed_spectrum(self, window):
        session, plot, wiz, _reads = self._open_lazy(window)
        _drag(session, wiz, _Event(20.0, 60.0, "pointer_up"))
        drawn = np.array(wiz._line._entry()["data"])
        np.testing.assert_allclose(drawn, _expected_curve(wiz, (20.0, 60.0)))

    def test_a_frame_still_being_read_is_waited_for(self, window, opened):
        """While the navigator reads the frame, the plot holds the read, not
        an array. The preview waits for that frame; it used to fit position
        (0, 0) instead, without saying so."""
        import concurrent.futures

        session, plot, _tree, wiz = opened
        frame = 3.0 * np.asarray(plot.current_data, float).squeeze()
        reading = concurrent.futures.Future()
        plot.current_data = reading
        call_on_loop(session, lambda: wiz._on_drag(
            _Event(20.0, 60.0, "pointer_up")))
        reading.set_result(frame)
        assert quiesce(session)
        drawn = np.array(wiz._line._entry()["data"])
        np.testing.assert_allclose(drawn,
                                   _expected_curve(wiz, (20.0, 60.0), frame))


class TestApply:
    """Remove Background fits every position, subtracts into a new node, and
    shows it. Adding the node without switching to it left the window on the
    original data under a status line saying the background was removed."""

    @staticmethod
    def _apply(window, signal, region=(20.0, 100.0)):
        session = window["window"]
        session._add_signal(signal)
        tree = window["signal_trees"][-1]
        plot = next(iter(tree.signal_plots))
        call_on_loop(session, lambda: bg_open(session, plot, {}))
        assert quiesce(session)
        wiz = tree._bg_wizard
        _drag(session, wiz, _Event(*region, "pointer_up"))
        source = wiz.signal
        call_on_loop(session, lambda: bg_apply(session, plot, {}))
        assert quiesce(session)
        return session, plot, tree, wiz, source

    @pytest.mark.parametrize("lazy", [False, True])
    def test_apply_shows_the_subtracted_node(self, window, lazy):
        s = _spectrum_image()
        _session, plot, tree, wiz, source = self._apply(
            window, s.as_lazy() if lazy else s)

        result = plot.plot_state.current_signal
        assert result is not source, "the window still shows the original"
        assert tree.get_node(result).parent is tree.get_node(source)
        assert wiz.signal is result, "a second pass would fit the original"
        removed = np.asarray(result.data, float)
        x = wiz.axis()
        # The background is all there is inside the window, so little is left.
        inside = (x >= 20.0) & (x <= 100.0)
        original = np.asarray(source.data, float)
        assert np.abs(removed[..., inside]).max() < 0.05 * original[..., inside].max()

    def test_a_lazy_result_stays_lazy(self, window):
        """Subtracted block by block, so a scan larger than memory is never
        held whole."""
        s = _spectrum_image().as_lazy()
        s.data = s.data.rechunk((1, 4, -1))
        _session, plot, _tree, _wiz, _source = self._apply(window, s)
        result = plot.plot_state.current_signal
        assert result._lazy
        assert result.data.chunks[:-1] == s.data.chunks[:-1]

    def test_counts_do_not_wrap_below_zero(self, window):
        """Noise dips below the background, so the subtraction goes negative.
        Cast back to uint16, -3 became 65533 and the result was a wall of
        bright pixels."""
        s = _spectrum_image()
        rng = np.random.default_rng(0)
        s.data = rng.poisson(s.data).astype(np.uint16)
        _session, plot, _tree, _wiz, _source = self._apply(window, s)
        result = plot.plot_state.current_signal
        assert result.data.dtype == np.float32
        assert float(np.min(result.data)) < 0
        assert float(np.max(result.data)) < 60000

    def test_a_preview_in_flight_does_not_land_on_the_result(
            self, window, opened, monkeypatch):
        """A preview fitted to the spectrum before the subtraction must not be
        drawn over the subtracted one."""
        session, plot, tree, wiz = opened
        held = _HeldFits(monkeypatch)
        call_on_loop(session, lambda: wiz._on_drag(_Event(20.0, 60.0)))
        call_on_loop(session, lambda: bg_apply(session, plot, {}))
        # The result is shown while the preview is still held, and only then
        # does the preview land.
        assert wait_until(lambda: plot.plot_state.current_signal is not tree.root)
        held.gate.set()
        assert quiesce(session)
        assert wiz._line is None, "the old node's preview landed on the result"
