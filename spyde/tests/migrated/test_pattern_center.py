"""The pattern center of an EBSD scan, edited and drawn from Plot Control.

It is read the way indexing and strain read it (de-ebsd's ``read_setup``), so an
edit in the dock reaches both. Binning keeps its shares of the screen; a crop of
the detector converts them so the center stays on the same pixel.
"""
from __future__ import annotations

import numpy as np
import pytest

from spyde.actions import pattern_center
from spyde.data import ebsd_patterns
from spyde.tests.migrated.conftest import _settle, close_session, make_session


def _scan():
    return ebsd_patterns(nav=(2, 3), detector=(60, 60))


class TestReading:
    def test_the_synthetic_scan_records_the_center_it_was_rendered_with(self):
        assert pattern_center.read(_scan()) == pytest.approx((0.5, 0.5, 0.55))

    def test_only_an_ebsd_scan_has_one(self):
        import hyperspy.api as hs
        assert pattern_center.has_pattern_center(_scan())
        assert not pattern_center.has_pattern_center(hs.signals.Signal2D(np.zeros((2, 8, 8))))

    def test_an_sem_image_is_not_an_ebsd_scan(self):
        import hyperspy.api as hs
        image = hs.signals.Signal2D(np.zeros((8, 8)))
        image.metadata.set_item("Acquisition_instrument.SEM.beam_energy", 20.0)
        assert not pattern_center.has_pattern_center(image)

    def test_indexing_reads_the_recorded_center(self):
        from spyde.actions.ebsd_action import _resolve_pc
        scan = _scan()
        pattern_center.write(scan, {"pc_x": 0.42})
        assert _resolve_pc(scan, {}) == pytest.approx((0.42, 0.5, 0.55))
        assert _resolve_pc(scan, {"pc_z": 0.6}) == pytest.approx((0.42, 0.5, 0.6))


class TestCropAndBin:
    def test_a_detector_crop_keeps_the_center_on_its_pixel(self):
        from spyde.actions.crop import crop_signal
        scan = _scan()
        cut = crop_signal(scan, {"sig0": (10, 40), "sig1": (5, 55)})
        x, y, z = pattern_center.read(cut)
        # The center was at column 30, row 30 of a 60-pixel-high screen.
        assert x * 30 == pytest.approx(30 - 10)
        assert y * 50 == pytest.approx(30 - 5)
        assert z * 50 == pytest.approx(0.55 * 60)
        assert pattern_center.read(scan) == pytest.approx((0.5, 0.5, 0.55))

    def test_a_scan_crop_leaves_the_center_alone(self):
        from spyde.actions.crop import crop_signal
        cut = crop_signal(_scan(), {"nav0": (0, 1)})
        assert pattern_center.read(cut) == pytest.approx((0.5, 0.5, 0.55))

    def test_binning_keeps_the_shares(self):
        assert pattern_center.read(_scan().rebin(scale=(1, 1, 2, 2))) == pytest.approx(
            (0.5, 0.5, 0.55))


class TestCross:
    def test_the_cross_is_centered_on_the_pattern_center(self):
        lines = pattern_center.cross(0.25, 0.5, (40, 80))
        assert lines.shape == (2, 2, 2)
        # Shares from the screen's edge; pixels are centered half a pixel in.
        assert lines[0].mean(0) == pytest.approx((0.25 * 80 - 0.5, 0.5 * 40 - 0.5))
        assert lines[1].mean(0) == pytest.approx((0.25 * 80 - 0.5, 0.5 * 40 - 0.5))


def _signal_plot(session):
    return next(p for p in session._plots if not p.is_navigator and p.plot_state is not None)


def _capture(call, kind="axes_info"):
    import de_shell.ipc as ipc_mod
    captured, original = [], ipc_mod.emit
    ipc_mod.emit = captured.append
    try:
        call()
    finally:
        ipc_mod.emit = original
    return captured if kind is None else [m for m in captured if m.get("type") == kind]


class TestDock:
    @pytest.fixture
    def session(self):
        session = make_session()
        session._add_signal(_scan())
        _settle(session)
        yield session
        close_session(session)

    def test_the_dock_gets_a_row_for_an_ebsd_scan(self, session):
        tree = session.signal_trees[-1]
        row = _capture(lambda: session._emit_axes(tree))[-1]["pattern_center"]
        assert row == {"x": pytest.approx(0.5), "y": pytest.approx(0.5),
                       "z": pytest.approx(0.55), "shown": False}

    def test_other_signals_get_none(self):
        import hyperspy.api as hs
        session = make_session()
        try:
            session._add_signal(hs.signals.Signal2D(np.zeros((2, 3, 16, 16), np.float32)))
            _settle(session)
            tree = session.signal_trees[-1]
            assert _capture(lambda: session._emit_axes(tree))[-1]["pattern_center"] is None
        finally:
            close_session(session)

    def test_an_edit_reaches_every_node_and_the_dock(self, session):
        plot = _signal_plot(session)
        tree = plot.signal_tree
        messages = _capture(lambda: session._set_pattern_center(
            plot, {"field": "pc_y", "value": "0.61"}))
        assert messages[-1]["pattern_center"]["y"] == pytest.approx(0.61)
        for node in tree.walk():
            assert pattern_center.read(node.signal)[1] == pytest.approx(0.61)

    def test_text_that_is_not_a_number_is_ignored(self, session):
        plot = _signal_plot(session)
        assert _capture(lambda: session._set_pattern_center(
            plot, {"field": "pc_y", "value": "0.6x"})) == []
        assert pattern_center.read(plot.signal_tree.root)[1] == pytest.approx(0.5)

    def test_show_adds_the_cross_and_hide_takes_it_off(self, session):
        plot = _signal_plot(session)
        tree = plot.signal_tree
        shown = _capture(lambda: session._show_pattern_center(plot, {"on": True}))
        assert shown[-1]["pattern_center"]["shown"] is True
        node = tree._pattern_center_overlay
        assert node is not None and node in list(tree.walk())
        hidden = _capture(lambda: session._show_pattern_center(plot, {"on": False}))
        assert hidden[-1]["pattern_center"]["shown"] is False
        assert tree._pattern_center_overlay is None
        assert node not in list(tree.walk())

    @pytest.mark.parametrize("field, value", [("pc_y", "nan"), ("pc_x", "inf"),
                                              ("pc_z", "0"), ("pc_z", "-0.4")])
    def test_a_value_indexing_cannot_use_is_refused(self, session, field, value):
        plot = _signal_plot(session)
        before = pattern_center.read(plot.signal_tree.root)
        # Read the refusal off what reaches the renderer, not off a helper's
        # name: errors carry their details through error_details.emit_error,
        # which sends them on the same channel as every other message.
        messages = _capture(lambda: session._set_pattern_center(
            plot, {"field": field, "value": value}), kind=None)
        errors = [m for m in messages if m.get("type") == "error"]
        rows = [m for m in messages if m.get("type") == "axes_info"]
        assert [m["text"] for m in errors] == [pattern_center.REFUSED]
        for node in plot.signal_tree.walk():
            assert pattern_center.read(node.signal) == pytest.approx(before)
        # The row is sent again, so the dock shows the recorded value.
        assert rows[-1]["pattern_center"]["z"] == pytest.approx(before[2])

    def test_the_cross_counts_as_shown_only_on_the_node_it_is_drawn_on(self, session):
        plot = _signal_plot(session)
        tree = plot.signal_tree
        session._show_pattern_center(plot, {"on": True})
        assert pattern_center.shown(tree, tree.root)
        binned = tree.root.rebin(scale=(1, 1, 2, 2))
        assert not pattern_center.shown(tree, binned)
