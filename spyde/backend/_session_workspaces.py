"""
_session_workspaces.py — WorkspaceMixin: the session's tabs.

A workspace is a separate project inside one session: its own signal trees,
windows and console. The dask cluster, the GPU, settings, recent files and the
report stay shared. Workspaces are numbered by the renderer, which owns the tab
strip; the backend learns of one the first time it is activated.

Every window is assigned to a workspace when its id is allocated, and the
renderer is told with a ``window_workspace`` message. The workspace a new window
joins is the innermost :meth:`in_workspace` scope on the calling thread, else
the active workspace.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import weakref
from dataclasses import dataclass, field

from de_shell import ipc

log = logging.getLogger(__name__)

#: The workspace a session starts with, before the renderer names any other.
FIRST_WORKSPACE_ID = 1


@dataclass
class Workspace:
    id: int
    name: str
    console: object | None = field(default=None, repr=False)


class WorkspaceMixin:
    """Per-workspace bookkeeping for ``Session``. Call :meth:`_init_workspaces`
    from ``__init__`` before any window can be allocated."""

    def _init_workspaces(self) -> None:
        self.workspaces: dict[int, Workspace] = {
            FIRST_WORKSPACE_ID: Workspace(FIRST_WORKSPACE_ID, f"Workspace {FIRST_WORKSPACE_ID}"),
        }
        self.active_workspace_id = FIRST_WORKSPACE_ID
        self._window_workspace: dict[int, int] = {}
        self._workspace_scope = threading.local()
        # Trees of closed workspaces, held weakly so a test can check they freed.
        self._closed_workspace_trees: list[weakref.ref] = []

    # ── scope ────────────────────────────────────────────────────────────────

    @contextlib.contextmanager
    def in_workspace(self, workspace_id: int | None):
        """Make windows allocated on this thread inside the block join
        *workspace_id*. ``None`` leaves the current scope in place."""
        if workspace_id is None:
            yield
            return
        previous = getattr(self._workspace_scope, "workspace_id", None)
        self._workspace_scope.workspace_id = int(workspace_id)
        try:
            yield
        finally:
            self._workspace_scope.workspace_id = previous

    def bound_to_workspace(self, target):
        """Wrap a thread target so it runs in the workspace current NOW, not the
        one showing when it finishes — a slow load stays in the tab it began in."""
        workspace_id = self.current_workspace_id()

        def run(*args, **kwargs):
            with self.in_workspace(workspace_id):
                return target(*args, **kwargs)
        return run

    def current_workspace_id(self) -> int:
        """The workspace a window allocated now, on this thread, would join."""
        scoped = getattr(self._workspace_scope, "workspace_id", None)
        return scoped if scoped is not None else self.active_workspace_id

    def workspace_of_window(self, window_id: int | None) -> int | None:
        if window_id is None:
            return None
        return self._window_workspace.get(int(window_id))

    def workspace_trees(self, workspace_id: int) -> list:
        return [t for t in self.signal_trees
                if getattr(t, "workspace_id", FIRST_WORKSPACE_ID) == workspace_id]

    def next_window_id(self, *, in_workspace: bool = True) -> int:
        """Allocate a window id and assign it to the current workspace.

        ``in_workspace=False`` is for figures that are not workspace windows (a
        report cell's figure), which belong to no tab and outlive any of them.
        """
        window_id = super().next_window_id()
        if in_workspace:
            workspace_id = self.current_workspace_id()
            self._window_workspace[window_id] = workspace_id
            ipc.emit({"type": "window_workspace", "window_id": window_id,
                      "workspace_id": workspace_id})
        return window_id

    # ── lifecycle (renderer commands) ────────────────────────────────────────

    def _ensure_workspace(self, workspace_id: int, name: str | None = None) -> Workspace:
        workspace = self.workspaces.get(workspace_id)
        if workspace is None:
            workspace = Workspace(workspace_id, name or f"Workspace {workspace_id}")
            self.workspaces[workspace_id] = workspace
        elif name:
            workspace.name = name
        return workspace

    def activate_workspace(self, workspace_id: int, name: str | None = None) -> None:
        """Make *workspace_id* the one new data opens into, creating it on first
        sight, and show its console's variables."""
        workspace_id = int(workspace_id)
        workspace = self._ensure_workspace(workspace_id, name)
        self.active_workspace_id = workspace_id
        if workspace.console is not None:
            workspace.console.refresh_bindings()
        else:
            # No console yet: the renderer still has the previous tab's chips.
            ipc.emit({"type": "console_vars", "vars": [], "workspace_id": workspace_id})

    def rename_workspace(self, workspace_id: int, name: str) -> None:
        if name:
            self._ensure_workspace(int(workspace_id)).name = str(name)

    def close_workspace(self, workspace_id: int) -> None:
        """Close every window and dataset of a workspace and free them.

        Trees close newest first, so a result goes before the tree it came from,
        through the same teardown as the window ✕; any window left (a bare
        figure, a result controller) closes through ``_close_window``. The
        workspace's console goes too — its namespace may still hold the data.
        """
        workspace_id = int(workspace_id)
        workspace = self.workspaces.get(workspace_id)
        trees = self.workspace_trees(workspace_id)
        for tree in reversed(trees):
            self._closed_workspace_trees.append(weakref.ref(tree))
            try:
                self._close_tree(tree)
            except Exception as e:
                log.warning("closing a tree of workspace %s failed: %s", workspace_id, e)
        for window_id in [w for w, ws in self._window_workspace.items() if ws == workspace_id]:
            if (self._plot_by_window_id(window_id) is not None
                    or window_id in self._window_controllers):
                try:
                    self._close_window(window_id)
                except Exception as e:
                    log.warning("closing window %s of workspace %s failed: %s",
                                window_id, workspace_id, e)
            self._window_workspace.pop(window_id, None)
        self._forget_tutorial_trees(trees)
        if self.current_selected_signal_tree in trees:
            self.current_selected_signal_tree = None
        if workspace is not None and workspace.console is not None:
            try:
                workspace.console.shutdown()
            except Exception as e:
                log.debug("console shutdown for workspace %s failed: %s", workspace_id, e)
            workspace.console = None
        self.workspaces.pop(workspace_id, None)
        if not self.workspaces:
            self._ensure_workspace(FIRST_WORKSPACE_ID)
        if self.active_workspace_id not in self.workspaces:
            self.active_workspace_id = min(self.workspaces)
        ipc.emit({"type": "workspace_closed", "workspace_id": workspace_id})

    def _forget_tutorial_trees(self, trees) -> None:
        """Walkthrough registries must not keep a closed workspace's data alive."""
        registry = getattr(self, "_tutorial_trees", None) or {}
        for name in [n for n, t in registry.items() if t in trees]:
            registry.pop(name, None)
        derived = getattr(self, "_tutorial_session_trees", None)
        if derived:
            derived[:] = [t for t in derived if t not in trees]

    def workspace_summary(self) -> dict:
        """What each workspace holds, for tests: tree titles, window ids, and how
        many trees of closed workspaces are still alive after a collection."""
        import gc
        gc.collect()
        summary = {}
        for workspace_id, workspace in self.workspaces.items():
            summary[str(workspace_id)] = {
                "name": workspace.name,
                "trees": [str(t.root.metadata.get_item("General.title", default=""))
                          for t in self.workspace_trees(workspace_id)],
                "windows": sorted(w for w, ws in self._window_workspace.items()
                                  if ws == workspace_id),
                "console": workspace.console is not None,
            }
        return {
            "active": self.active_workspace_id,
            "workspaces": summary,
            "closed_trees_alive": sum(1 for ref in self._closed_workspace_trees
                                      if ref() is not None),
        }
