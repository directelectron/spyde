"""
Closing the IPF explorer window frees its figures.

Each open of the window builds four figures, two of them 3-D spheres holding the
whole orientation cloud. Closing it has to release every one: the renderer
bridge, the widget registry and the tree's sphere handle each held them, so a
session that opened and closed the window a few times kept them all.
"""
from __future__ import annotations

import gc
import types
import weakref

from spyde.tests.migrated.test_ipf_3d import _al_orientation_map
from spyde.tests.migrated.test_ipf_two_window import _FakePlot, _FakeTree


def _live(kind):
    from anyplotlib import Figure
    from anyplotlib.plot3d import Plot3D
    cls = {"figure": Figure, "plot3d": Plot3D}[kind]
    # By type, not isinstance: gc also lists dead weak proxies, which raise.
    return {id(o): o for o in gc.get_objects() if issubclass(type(o), cls)}


def _open_and_close(session, tree, orientation_map):
    """Open the explorer, close its window → weakrefs to what that open built."""
    from spyde.actions.ipf_window import open_ipf_window

    gc.collect()
    before = {kind: set(_live(kind)) for kind in ("figure", "plot3d")}
    controller = open_ipf_window(session, tree, orientation_map, "z")
    assert controller is not None
    built = [weakref.ref(o) for kind in before
             for key, o in _live(kind).items() if key not in before[kind]]
    session._forget_window(controller.window_id)
    del controller
    gc.collect()
    return built


class _Crosshair:
    def add_event_handler(self, *args, **kwargs):
        pass


def test_closed_explorer_windows_leave_no_figure_alive(window):
    session = window["window"]
    plot = _FakePlot(window_id=41)
    plot._plot2d = types.SimpleNamespace(add_crosshair_widget=lambda **_: _Crosshair())
    tree = _FakeTree(plot)
    orientation_map = _al_orientation_map(6, 7)

    for attempt in range(3):
        built = _open_and_close(session, tree, orientation_map)
        assert built, "the explorer built no figures, so this test pins nothing"
        kinds = [type(o).__name__ for o in (r() for r in built) if o is not None]
        assert not kinds, f"open #{attempt + 1} left {kinds} alive after its window closed"
    assert getattr(tree, "_ipf_p3d", None) is None
    assert getattr(tree, "_ipf_window", None) is None


def test_a_pick_after_the_explorer_closed_sends_nothing(window):
    from spyde.actions.ipf_view import attach_ipf_point_selector
    from spyde.actions.ipf_window import open_ipf_window

    session = window["window"]
    plot = _FakePlot(window_id=41)
    plot._plot2d = types.SimpleNamespace(add_crosshair_widget=lambda **_: _Crosshair())
    tree = _FakeTree(plot)
    orientation_map = _al_orientation_map(6, 7)
    controller = open_ipf_window(session, tree, orientation_map, "z")
    attach_ipf_point_selector(tree, orientation_map, "z")
    session._forget_window(controller.window_id)

    messages = window["messages"]
    sent = len(messages)
    tree._ipf_pick_fn(2, 3)
    assert messages[sent:] == []
