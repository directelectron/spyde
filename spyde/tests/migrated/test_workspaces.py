"""
Workspaces: each tab owns its signal trees, windows and console, and closing
one frees what it held. One session, one compute cluster.
"""
from __future__ import annotations

import gc
import time
import weakref

import hyperspy.api as hs
import numpy as np

from spyde.tests.migrated.conftest import _bright_disk_4d, _load


def _signal(title, shape=(16, 16)):
    s = hs.signals.Signal2D(np.random.RandomState(0).rand(*shape).astype(np.float32))
    s.metadata.General.title = title
    return s


def _wait_for(msgs, predicate, timeout=6.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        for m in list(msgs):
            if predicate(m):
                return m
        time.sleep(0.02)
    raise AssertionError("message never arrived")


def _close_figures_with_their_plots(monkeypatch):
    """Close a plot's figure when the plot closes, as PR #278 makes it do.

    Until then the widget registry keeps every closed window's figure, and the
    figure its tree, so no window close frees its data. Remove this once that
    lands: the test must then pass on the real close path.
    """
    from spyde.drawing.plots.plot import Plot
    close = Plot.close

    def close_with_figure(plot):
        close(plot)
        figure = getattr(plot, "_fig", None)
        if figure is not None:
            figure.close()
    monkeypatch.setattr(Plot, "close", close_with_figure)


def _activate(session, workspace_id):
    session.dispatch_action({"action": "workspace_activate",
                             "payload": {"workspace_id": workspace_id}})


class TestWorkspaces:
    def test_session_starts_with_one_workspace(self, window):
        session = window["window"]
        assert list(session.workspaces) == [1]
        assert session.active_workspace_id == 1

    def test_data_opens_into_the_active_workspace(self, window):
        session, msgs = window["window"], window["messages"]
        _load(session, _signal("first"))
        _activate(session, 2)
        _load(session, _signal("second"))
        first, second = session.signal_trees
        assert first.workspace_id == 1 and second.workspace_id == 2
        assert session.workspace_trees(1) == [first]
        assert session.workspace_trees(2) == [second]
        # Every window of a tree is assigned to the tree's workspace, and the
        # renderer is told so.
        for tree, workspace_id in ((first, 1), (second, 2)):
            for window_id in session._tree_window_ids(tree):
                assert session.workspace_of_window(window_id) == workspace_id
                assert {"type": "window_workspace", "window_id": window_id,
                        "workspace_id": workspace_id} in msgs

    def test_action_on_a_window_runs_in_its_workspace(self, window):
        session = window["window"]
        _load(session, _signal("first"))
        window_id = session._tree_window_ids(session.signal_trees[0])[0]
        _activate(session, 2)
        seen = []
        original = session._route_action
        session._route_action = lambda msg: seen.append(session.current_workspace_id())
        try:
            session.dispatch_action({"action": "set_colormap", "window_id": window_id,
                                     "payload": {"name": "gray"}})
            session.dispatch_action({"action": "set_colormap", "payload": {}})
        finally:
            session._route_action = original
        assert seen == [1, 2]

    def test_a_load_thread_keeps_the_workspace_it_began_in(self, window):
        session = window["window"]
        _activate(session, 3)
        seen = []
        target = session.bound_to_workspace(lambda: seen.append(session.current_workspace_id()))
        _activate(session, 1)
        import threading
        thread = threading.Thread(target=target)
        thread.start()
        thread.join()
        assert seen == [3]

    def test_report_figures_belong_to_no_workspace(self, window):
        session = window["window"]
        window_id = session.next_window_id(in_workspace=False)
        assert session.workspace_of_window(window_id) is None

    def test_console_sees_only_the_active_workspace(self, window):
        session, msgs = window["window"], window["messages"]
        _load(session, _signal("alpha"))
        _activate(session, 2)
        _load(session, _signal("beta"))

        def names(workspace_id):
            msgs.clear()
            _activate(session, workspace_id)
            session.console.refresh_bindings()
            vars_message = _wait_for(msgs, lambda m: m.get("type") == "console_vars"
                                     and m.get("workspace_id") == workspace_id
                                     and m.get("vars"))
            return {v["name"] for v in vars_message["vars"]}

        assert names(2) == {"beta", "s1"}
        assert names(1) == {"alpha", "s1"}
        # Two consoles, one per workspace, each with its own namespace.
        assert session.workspaces[1].console is not session.workspaces[2].console

    def test_activating_a_workspace_without_a_console_clears_the_chips(self, window):
        session, msgs = window["window"], window["messages"]
        _activate(session, 4)
        assert {"type": "console_vars", "vars": [], "workspace_id": 4} in msgs

    def test_closing_a_workspace_frees_its_data(self, stem_4d_dataset, monkeypatch):
        session, msgs = stem_4d_dataset["window"], stem_4d_dataset["messages"]
        _close_figures_with_their_plots(monkeypatch)
        # The fixture's copy of the plot list is the one the session started
        # with; the session replaces its own on the first close, so this stale
        # copy would keep the closed plots alive for the length of the test.
        stem_4d_dataset.pop("plots")
        kept = session.signal_trees[0]
        _activate(session, 2)
        signal = hs.signals.Signal2D(_bright_disk_4d((3, 3)))
        signal.metadata.General.title = "closing"
        _load(session, signal)
        closing = session.workspace_trees(2)[0]
        closing_windows = session._tree_window_ids(closing)
        assert closing_windows
        session.console.refresh_bindings()   # a console holding the data
        console = session.workspaces[2].console
        tree_ref, signal_ref = weakref.ref(closing), weakref.ref(closing.root)
        del closing, signal

        session.dispatch_action({"action": "workspace_close",
                                 "payload": {"workspace_id": 2}})

        assert 2 not in session.workspaces
        assert session.active_workspace_id == 1
        assert session.signal_trees == [kept]
        assert console._closed
        for window_id in closing_windows:
            assert session._plot_by_window_id(window_id) is None
            assert session.workspace_of_window(window_id) is None
            assert {"type": "window_closed", "window_id": window_id} in msgs
        assert {"type": "workspace_closed", "workspace_id": 2} in msgs
        # The first workspace is untouched.
        assert all(session._plot_by_window_id(w) is not None
                   for w in session._tree_window_ids(kept))
        # Nothing the session holds keeps the closed data alive. The console
        # thread drops its namespace when it exits, so give it a moment.
        console._thread.join(5.0)
        deadline = time.time() + 5.0
        while (tree_ref() is not None or signal_ref() is not None) and time.time() < deadline:
            gc.collect()
            time.sleep(0.05)
        assert tree_ref() is None
        assert signal_ref() is None
        assert session.workspace_summary()["closed_trees_alive"] == 0

    def test_closing_the_last_workspace_leaves_an_empty_one(self, window):
        session = window["window"]
        _load(session, _signal("only"))
        session.close_workspace(1)
        assert session.signal_trees == []
        assert list(session.workspaces) == [1]
        assert session.active_workspace_id == 1
