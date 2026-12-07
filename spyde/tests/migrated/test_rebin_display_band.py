"""Binning the detector of a large frame must not turn the pattern black.

A 2048 x 2048 frame is drawn in anyplotlib's tile mode, which encodes pixels to
8 bits over a band it fixes from its first frame and then holds. After Rebin the
window shows the binned node, whose counts are the factor squared times the
root's; over the root's band they clipped to the top code, and the binned
node's display window drew that as dark gray (2 x 2) or black (4 x 4). The window
now clears the band when it changes node, so the band is the binned frames'.
"""
from __future__ import annotations

import numpy as np
import pytest

from spyde.actions.base import Rebin2DAction
from spyde.actions.context import ActionContext
from spyde.tests.migrated.conftest import _settle, close_session, make_session


@pytest.mark.parametrize("factor", [2, 4])
def test_the_binned_frame_is_encoded_over_its_own_range(factor):
    session = make_session()
    try:
        session._load_test_data_movie({})
        _settle(session, 6.0)
        plot = next(p for p in session._plots if not p.is_navigator
                    and getattr(p.plot_state, "current_signal", None) is not None)
        assert plot._plot2d._tile_on, "the 2048 x 2048 frame should be tiled"
        params = {"scan_x": 1, "scan_y": 1, "scale_x": factor, "scale_y": factor}
        Rebin2DAction(ActionContext(plot=plot, params=params, action_name="Rebin")).run(**params)
        _settle(session, 6.0)
        state = plot._plot2d._state
        frame = np.asarray(plot.current_data)
        assert frame.shape == (2048 // factor, 2048 // factor)
        # What the pixels are encoded over must reach the frame's own counts,
        # and the display window must sit inside it.
        assert state["raw_max"] >= 0.9 * float(frame.max())
        assert state["raw_min"] <= state["display_min"] < state["display_max"] <= state["raw_max"]
    finally:
        close_session(session)


def test_a_node_of_the_same_size_keeps_the_zoom_and_derives_a_new_band():
    """Center or a filter keeps the frame size: the zoomed-in detail tile
    stays, and only the band is cleared for the next frame to derive."""
    session = make_session()
    try:
        session._load_test_data_movie({})
        _settle(session, 6.0)
        plot = next(p for p in session._plots if not p.is_navigator
                    and getattr(p.plot_state, "current_signal", None) is not None)
        plot2d = plot._plot2d
        plot2d._state["detail_region"] = [0, 512, 0, 512]
        plot._reset_tile_band(plot.plot_state.current_signal)
        assert plot2d._tile_on
        assert plot2d._state["detail_region"] == [0, 512, 0, 512]
        assert plot2d._state["raw_min"] is None and plot2d._state["raw_max"] is None
        from spyde.actions.lifecycle import show_tree_node
        show_tree_node(plot, plot.signal_tree, plot.plot_state.current_signal)
        _settle(session, 6.0)
        assert plot2d._state["raw_max"] is not None
        assert plot2d._state["raw_min"] < plot2d._state["raw_max"]
    finally:
        close_session(session)
