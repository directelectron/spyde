"""Rebin: which factor bins which axis, and what the crosshair reads afterwards.

Two reports from using it on a 4-D scan:

* the caret listed the detector factors before the scan ones, the reverse of
  the order every 4-D dataset is described in (scan x, scan y, diffraction x,
  diffraction y);
* after binning the scan, the pattern shown no longer matched the crosshair.
  The navigator kept showing the unbinned scan, so its crosshair spoke in
  unbinned positions. A scan binned now opens as its own dataset, with the
  source's navigator binned as its navigator, so its crosshair speaks in its
  own positions; its frames are the source's, summed through the source's
  reader.

The data here is non-square and every frame names the position it came from,
so a swapped or mis-scaled axis shows up as a wrong number rather than as a
plausible-looking pattern.
"""
from __future__ import annotations

import dask.array as da
import hyperspy.api as hs
import numpy as np
import pytest

from spyde.tests.migrated.conftest import close_session, make_session

SCAN_ROWS, SCAN_COLUMNS, DETECTOR = 6, 10, 4


def _named_frames():
    """Frame (row, column) carries 100 * row + column at detector (0, 0)."""
    data = np.zeros((SCAN_ROWS, SCAN_COLUMNS, DETECTOR, DETECTOR), np.uint16)
    for row in range(SCAN_ROWS):
        for column in range(SCAN_COLUMNS):
            data[row, column, 0, 0] = 100 * row + column
    return data


def _session_with(data, lazy):
    session = make_session()
    signal = hs.signals.Signal2D(
        da.from_array(data, chunks=(3, 5, DETECTOR, DETECTOR)) if lazy else data)
    if lazy:
        signal = signal.as_lazy()
    signal.set_signal_type("electron_diffraction")
    session._add_signal(signal)
    return session


def _data_plot(session):
    return next(plot for plot in session._plots
                if not getattr(plot, "is_navigator", False)
                and getattr(getattr(plot, "plot_state", None),
                            "current_signal", None) is not None)


def _navigator_selector(plot):
    selectors = plot.signal_tree.navigator_plot_manager.navigation_selectors
    return next(selector for group in selectors.values() for selector in group)


def _run(action_class, plot, **params):
    from spyde.actions.context import ActionContext
    action = action_class(ActionContext(plot=plot, params=params,
                                        action_name=action_class.name))
    new = action.run(**params)
    assert new is not None, f"{action_class.name} produced no node"
    return new


class TestRebinFieldOrder:
    def test_the_caret_lists_scan_axes_before_diffraction_axes(self):
        from spyde import TOOLBAR_ACTIONS
        parameters = TOOLBAR_ACTIONS["functions"]["Rebin"]["parameters"]
        assert list(parameters) == ["scan_x", "scan_y", "scale_x", "scale_y"]
        assert [spec["name"] for spec in parameters.values()] == [
            "Scan X", "Scan Y", "Diffraction X", "Diffraction Y"]

    def test_the_action_declares_the_same_order(self):
        from spyde.actions.base import Rebin2DAction
        assert list(Rebin2DAction.parameters) == [
            "scan_x", "scan_y", "scale_x", "scale_y"]

    def test_each_factor_bins_its_own_axis(self):
        """Distinct factors on a non-square scan and detector, so a factor
        landing on any other axis changes the shape."""
        from spyde.actions.base import Rebin2DAction
        data = np.zeros((6, 10, 8, 12), np.uint16)
        session = _session_with(data, lazy=False)
        try:
            new = _run(Rebin2DAction, _data_plot(session),
                       scan_x=2, scan_y=3, scale_x=4, scale_y=1)
            # Array order is (scan y, scan x, diffraction y, diffraction x).
            assert new.data.shape == (2, 5, 8, 3)
        finally:
            close_session(session)


def _newest_data_plot(session):
    """The pattern plot of the dataset opened last (a binned or cropped view)."""
    tree = session.signal_trees[-1]
    return next(plot for plot in session._plots
                if plot.signal_tree is tree and not getattr(plot, "is_navigator", False))


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
class TestTheCrosshairReadsTheBinnedFrameUnderIt:
    def _read(self, plot, column, row):
        from spyde.drawing.update_functions import             update_from_navigation_selection
        frame = update_from_navigation_selection(
            _navigator_selector(plot), plot, np.array([[column, row]]))
        return int(np.asarray(frame)[0, 0])

    def _binned(self, data, lazy, **factors):
        from spyde.actions.base import Rebin2DAction
        session = _session_with(data, lazy)
        source = _data_plot(session)
        binned = _run(Rebin2DAction, source, **factors)
        return session, source, binned, _newest_data_plot(session)

    def test_a_binned_scan_opens_as_its_own_dataset(self, lazy):
        session, source, binned, plot = self._binned(
            _named_frames(), lazy, scan_x=2, scan_y=3, scale_x=1, scale_y=1)
        try:
            assert len(session.signal_trees) == 2 and plot.signal_tree.root is binned
            assert source.signal_tree.root.data.shape[:2] == (SCAN_ROWS, SCAN_COLUMNS)
            assert binned.data.shape[:2] == (2, 5)
        finally:
            close_session(session)

    def test_scan_binned_along_x_only(self, lazy):
        session, _source, binned, plot = self._binned(
            _named_frames(), lazy, scan_x=2, scan_y=1, scale_x=1, scale_y=1)
        try:
            expected = np.asarray(binned.data)
            for column, row in [(0, 0), (2, 2), (3, 1), (4, 5)]:
                assert self._read(plot, column, row) == expected[row, column, 0, 0]
        finally:
            close_session(session)

    def test_scan_binned_along_both_axes(self, lazy):
        session, _source, binned, plot = self._binned(
            _named_frames(), lazy, scan_x=5, scan_y=3, scale_x=1, scale_y=1)
        try:
            expected = np.asarray(binned.data)
            for column, row in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                assert self._read(plot, column, row) == expected[row, column, 0, 0]
        finally:
            close_session(session)

    def test_a_region_integrates_the_binned_positions_it_covers(self, lazy):
        from spyde.drawing.update_functions import             update_from_navigation_selection
        session, _source, binned, plot = self._binned(
            _named_frames().astype(np.float32), lazy, scan_x=2, scan_y=1,
            scale_x=1, scale_y=1)
        try:
            region = np.array([[column, row] for row in (2, 3) for column in (2, 3)])
            frame = update_from_navigation_selection(_navigator_selector(plot), plot, region)
            expected = np.asarray(binned.data)[2:4, 2:4].mean(axis=(0, 1))
            np.testing.assert_allclose(np.asarray(frame), expected)
        finally:
            close_session(session)

    def test_its_navigator_is_the_sources_binned(self, lazy):
        """Never recomputed: the source's navigator summed in the same bins."""
        from spyde.tests.migrated.conftest import _settle
        session = _session_with(_named_frames(), lazy)
        try:
            _settle(session, 4.0)
            from spyde.actions.base import Rebin2DAction
            source = _data_plot(session)
            full = np.asarray(source.signal_tree.navigator_signals["base"][-1].data).copy()
            _run(Rebin2DAction, source, scan_x=2, scan_y=3, scale_x=1, scale_y=1)
            result = session.signal_trees[-1]
            navigator = np.asarray(result.navigator_signals["base"][-1].data)
            np.testing.assert_allclose(navigator, full.reshape(2, 3, 5, 2).sum(axis=(1, 3)))
        finally:
            close_session(session)

    def test_its_frames_are_the_sources_summed_through_its_reader(self, lazy):
        """Scan and detector binned together: each frame is the source's
        frames of its bin, summed by the source's reader, then binned."""
        from spyde.array_cache.nav_read import _reader_for
        from spyde.array_cache.readers.source_view import SourceViewReader
        data = np.random.default_rng(0).integers(0, 50, (6, 10, 4, 4)).astype(np.uint16)
        session, _source, binned, plot = self._binned(
            data, lazy, scan_x=2, scan_y=3, scale_x=2, scale_y=2)
        try:
            reader = _reader_for(plot, binned, binned.data)
            if lazy:
                assert isinstance(reader, SourceViewReader)
            expected = np.asarray(binned.data)
            for index in [(0, 0), (1, 4), (0, 3)]:
                np.testing.assert_array_equal(reader.read_frame(index), expected[index])
        finally:
            close_session(session)

    def test_a_cropped_scan_reads_the_position_under_the_crosshair(self, lazy):
        """The same mismatch for a scan crop: its first position is scan
        (2, 1), not (0, 0)."""
        from spyde.actions.base import CropAction
        data = _named_frames()
        session = _session_with(data, lazy)
        try:
            plot = _data_plot(session)
            _run(CropAction, plot, scan_x0=2, scan_x1=8, scan_y0=1, scan_y1=5)
            for column, row in [(2, 1), (5, 3), (7, 4)]:
                assert self._read(plot, column, row) == 100 * row + column
        finally:
            close_session(session)

    def test_the_unbinned_node_still_reads_its_own_position(self, lazy):
        data = _named_frames()
        session = _session_with(data, lazy)
        try:
            plot = _data_plot(session)
            for column, row in [(0, 0), (3, 2), (9, 5)]:
                assert self._read(plot, column, row) == 100 * row + column
        finally:
            close_session(session)
