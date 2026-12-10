"""
_session_actions.py — ActionRouterMixin extracted from session.py.

The renderer→backend action router (``dispatch_action``), the YAML toolbar-action
invoker (``_dispatch_toolbar_action``), action-artifact tracking, overlay
visibility, action (de)activation, and per-VI caret edits.

The staged-action table lives in ``spyde.actions.registry`` (STAGED_HANDLERS);
the ``_TEST_ACTIONS`` / ``_TEST_ACTIONS_ENABLED`` packaged-build gate lives
here.

The mixin only USES ``self.<attr>`` (``self._action_artifacts``, ``self._plots``
…) and ``self.<method>`` (``self._plot_by_window_id``, ``self._close_plot``,
``self._load_test_*`` …) provided by the final Session.
"""
from __future__ import annotations

import logging
import os
import threading

from de_shell import ipc
from spyde.backend.error_details import emit_error
from spyde.actions.registry import STAGED_HANDLERS, resolve_staged
from spyde.backend.tutorial_data import TUTORIAL_LOADERS

log = logging.getLogger(__name__)

# Test-only actions (load synthetic/example data, scripted nav-drag, headless
# orientation) are reachable from the renderer and download real datasets. They
# back the Playwright e2e suite, which runs the UNPACKED app, but must NOT be
# exposed in a shipped (packaged) build. The Electron main process sets
# SPYDE_PACKAGED=1 only when app.isPackaged (index.ts) and the backend inherits
# it (runner.ts), so: enabled in dev + e2e, disabled in production.
_TEST_ACTIONS_ENABLED = os.environ.get("SPYDE_PACKAGED") != "1"
_TEST_ACTIONS = frozenset({
    "load_test_data", "load_test_data_lazy", "load_test_data_lazy_chunked",
    "load_test_data_si_grains", "load_test_data_sped_ag",
    "load_test_data_eels", "load_test_data_eds", "load_test_data_ebsd",
    "load_test_data_line", "load_test_data_image", "load_test_data_movie",
    "load_test_data_5d",
    "load_test_data_particles", "load_test_data_dpc",
    "test_nav_drag", "test_aim_ready_position",
    "test_region_scrub", "test_add_second_navigator",
    "load_test_vectors", "run_test_orientation", "dump_dask_state",
    "test_workspace_summary",
})

# The staged-action table (STAGED_HANDLERS) lives in spyde.actions.registry so
# that adding an action only touches the actions package (+ toolbars.yaml).


class ActionRouterMixin:
    def dispatch_action(self, msg: dict) -> None:
        """Route an action message from Electron to the appropriate handler.

        An action on a window runs in that window's workspace, so whatever it
        opens joins the same tab even when another one is showing."""
        action = msg.get("action")
        payload = msg.get("payload", {}) or {}
        if action == "workspace_activate":
            self.activate_workspace(int(payload["workspace_id"]), payload.get("name"))
            return
        if action == "workspace_rename":
            self.rename_workspace(int(payload["workspace_id"]), str(payload.get("name", "")))
            return
        if action == "workspace_close":
            self.close_workspace(int(payload["workspace_id"]))
            return
        if action == "test_workspace_summary" and _TEST_ACTIONS_ENABLED:
            import json
            log.warning("[WORKSPACES] %s", json.dumps(self.workspace_summary()))
            return
        with self.in_workspace(self.workspace_of_window(msg.get("window_id"))):
            self._route_action(msg)

    def _route_action(self, msg: dict) -> None:
        action = msg.get("action")
        payload = msg.get("payload", {})
        window_id = msg.get("window_id")

        if action == "tick":
            # Electron's 0.5 Hz backend tick — its arrival on stdin is the
            # point (it wakes this throttled process's frozen timer waits, incl.
            # dask task delivery; see runner.ts). Nothing to do.
            return

        plot = self._plot_by_window_id(window_id) if window_id is not None else None

        if action in _TEST_ACTIONS and not _TEST_ACTIONS_ENABLED:
            log.warning("ignoring test-only action %r in a packaged build", action)
            return

        if action == "tutorial_load":
            # Curated ALWAYS-AVAILABLE tutorial datasets (Phase 1 of the
            # docs/walkthroughs overhaul) — reachable in a packaged build too,
            # unlike the _TEST_ACTIONS above. payload={"name": "<key>"}; keys
            # are TUTORIAL_LOADERS in spyde/backend/tutorial_data.py.
            name = payload.get("name")
            loader = TUTORIAL_LOADERS.get(name)
            if loader is None:
                emit_error(f"Unknown tutorial dataset: {name!r}")
            else:
                # IDEMPOTENT: a tutorial dataset already open for this name is
                # FOCUSED, not re-loaded — so a walkthrough that autoloads on open
                # (and any re-entry) never stacks duplicate copies. Track the tree
                # each name created so tutorial_close_all can tear them down at the
                # end of a walkthrough.
                registry = getattr(self, "_tutorial_trees", None)
                if registry is None:
                    registry = self._tutorial_trees = {}
                existing = registry.get(name)
                if (existing is not None and existing in self.signal_trees
                        and getattr(existing, "workspace_id", None)
                        == self.current_workspace_id()):
                    # Already open — this dataset is on screen; do nothing rather
                    # than stack a duplicate copy.
                    pass
                else:
                    registry.pop(name, None)
                    before = list(self.signal_trees)
                    loader(self)
                    new_trees = [t for t in self.signal_trees if t not in before]
                    if new_trees:
                        registry[name] = new_trees[-1]
        elif action == "tutorial_session_begin":
            # A guided walkthrough just opened. From here until
            # `tutorial_close_all`, Session._add_signal records every tree the
            # walkthrough causes to appear (the tutorial dataset AND anything
            # derived from it) so the teardown below can close ALL of it — a
            # tour that ran Find Vectors must not leave its result window
            # behind. Data backed by a real file on disk is never recorded.
            self._tutorial_session_active = True
            if getattr(self, "_tutorial_session_trees", None) is None:
                self._tutorial_session_trees = []
        elif action == "tutorial_close_all":
            # Close everything the walkthrough opened this session — the tutorial
            # datasets themselves (`_tutorial_trees`, keyed by name) AND every
            # tree created while the session was active (`_tutorial_session_trees`
            # — result windows, virtual images, orientation maps). Leaves the
            # user's own data untouched.
            self._tutorial_session_active = False
            registry = getattr(self, "_tutorial_trees", None) or {}
            derived = getattr(self, "_tutorial_session_trees", None) or []
            # Derived trees FIRST: closing a parent does not close its results,
            # and closing them in creation order keeps any controller teardown
            # (overlays, index hooks) in the order it was wired up.
            for tree in list(derived) + list(registry.values()):
                if tree in self.signal_trees:
                    try:
                        self._close_tree(tree)
                    except Exception as e:
                        log.debug("tutorial_close_all: closing tree failed: %s", e)
            derived.clear()
            registry.clear()
        elif action == "load_test_data":
            self._load_test_data()
        elif action == "load_test_data_lazy":
            self._load_test_data_lazy()
        elif action == "load_test_data_lazy_chunked":
            self._load_test_data_lazy_chunked()
        elif action == "load_test_data_si_grains":
            self._load_test_data_si_grains()
        elif action == "load_test_data_sped_ag":
            self._load_test_data_sped_ag()
        elif action == "load_test_data_eels":
            self._load_test_data_eels(payload)
        elif action == "load_test_data_eds":
            self._load_test_data_eds(payload)
        elif action == "load_test_data_ebsd":
            self._load_test_data_ebsd(payload)
        elif action == "load_test_data_line":
            self._load_test_data_line(payload)
        elif action == "load_test_data_image":
            self._load_test_data_image(payload)
        elif action == "load_test_data_movie":
            self._load_test_data_movie(payload)
        elif action == "load_test_data_5d":
            self._load_test_data_5d(payload)
        elif action == "load_test_data_particles":
            self._load_test_data_particles(payload)
        elif action == "write_test_multiangle_files":
            self._write_test_multiangle_files(payload)
        elif action == "load_test_data_multiangle":
            self._load_test_data_multiangle(payload)
        elif action == "load_test_data_dpc":
            self._load_test_data_dpc(payload)
        elif action == "test_add_second_navigator":
            self._test_add_second_navigator()
        elif action == "test_aim_ready_position":
            # REPORT where a crosshair walk over already-computed data should go
            # on a progressive result window (from the live preview's ready
            # mask) — see _session_testharness. Read-only and synchronous: it
            # logs a target and moves nothing.
            self._test_aim_ready_position()
        elif action == "test_nav_drag":
            # Run on a BACKGROUND thread: the drag loop sleeps/polls, and if it ran
            # on the main asyncio thread it would block loop.call_soon_threadsafe —
            # i.e. the very main-thread applies it's trying to observe.
            threading.Thread(
                target=self._test_nav_drag, args=(payload.get("targets") or [],),
                daemon=True, name="test-nav-drag",
            ).start()
        elif action == "test_region_scrub":
            threading.Thread(
                target=self._test_region_scrub, args=(payload,),
                daemon=True, name="test-region-scrub",
            ).start()
        elif action == "load_test_vectors":
            self._load_test_vectors()
        elif action == "test_ipf_pick":
            self._test_ipf_pick(payload)
        elif action == "dump_dask_state":
            self._dump_dask_state(only=payload.get("only"))
        elif action in STAGED_HANDLERS:
            # Staged-wizard handlers (Orientation / Find-Vectors / Vector-OM /
            # Center-Zero-Beam) share the (session, plot, payload) signature and
            # are imported lazily so their heavy deps load only on first use.
            # Ensure window_id is always reachable via payload too: some staged
            # windows (e.g. the Strain map) are bare `figure` messages, not a
            # registered Plot, so `plot` above is None and a handler can only
            # resolve its target via payload["window_id"] — the renderer sends
            # windowId as the dispatch's own top-level field, not nested in the
            # payload object, so without this a caret button that only carries
            # e.g. {component: "eyy"} silently resolved to nothing.
            if "window_id" not in payload and window_id is not None:
                payload = {**payload, "window_id": window_id}
            # Dispatch path 2 of 2 through the result-tree compute lock (the
            # toolbar invoker below is path 1): a staged wizard opened on a
            # window whose batch is still filling it would tune/run against a
            # placeholder root. Same helper, so neither path can drift.
            # Read-only re-emits and teardown verbs are exempt — see
            # registry.is_lock_exempt.
            from spyde.actions.lifecycle import refuse_if_locked
            from spyde.actions.registry import is_lock_exempt
            if not is_lock_exempt(action) and refuse_if_locked(
                    getattr(plot, "signal_tree", None), f"'{action}'"):
                return
            resolve_staged(action)(self, plot, payload)
        elif action == "run_test_orientation":
            # Test-only: run Orientation Mapping with a built-in phase (no CIF
            # dialog) on the active signal, so the E2E workflow can be driven
            # headlessly / in Playwright. payload={"phase":"si"|"ag"} (default si).
            self._run_test_orientation(plot, payload)
        elif action == "set_selector_sum":
            self.set_selector_sum(window_id, int(payload.get("frames", 1)),
                                  payload.get("selector_id"))
        elif action == "set_selector_mode":
            self.set_selector_mode(window_id, bool(payload.get("integrate")),
                                   payload.get("selector_id"))
        elif action == "select_signal_node":
            self._select_signal_node(plot, payload.get("signal_id"))
        elif action == "set_axis":
            self._set_axis(plot, payload)
        elif action == "set_reciprocal_units":
            self._set_reciprocal_units(plot, payload)
        elif action == "set_pattern_center":
            self._set_pattern_center(plot, payload)
        elif action == "show_pattern_center":
            self._show_pattern_center(plot, payload)
        elif action == "set_metadata":
            self._set_metadata(plot, payload)
        elif action == "set_title":
            self._set_title(plot, payload)
        elif action == "set_offset_crosshair":
            self._set_offset_crosshair(plot, payload)
        elif action == "set_overlay":
            self._set_overlay(plot, payload.get("name"),
                              bool(payload.get("visible", True)))
        elif action == "set_action_active":
            self._set_action_active(
                window_id, payload.get("name"), bool(payload.get("active"))
            )
        elif action == "update_vi":
            self._update_vi(window_id, payload.get("name"), payload.get("params", {}))
        elif action == "open_file":
            self.open_file(payload["path"])
        elif action == "open_multiangle":
            self.open_multiangle(
                payload.get("paths") or [],
                payload.get("tilts") or [],
                payload.get("azimuths") or [],
                reference=int(payload.get("reference") or 0),
            )
        elif action == "open_stack":
            self.open_stack(payload.get("paths") or [])
        elif action == "load_insitu_data":
            self.load_insitu_data(payload["path"], window_id)
        elif action == "confirm_nav_shape":
            self._confirm_nav_shape(payload)
        elif action == "playback":
            self._handle_playback(payload)
        elif action == "console_exec":
            self.console.submit_exec(
                str(payload.get("code", "")), int(payload.get("exec_id", 0))
            )
        elif action == "console_create_window":
            self.console.create_window(str(payload.get("name", "")))
        elif action == "console_bind_node":
            self.console.bind_node(plot, payload.get("signal_id"))
        elif action == "console_bind_window":
            # Ensure the console exists + is bound to this window's tree, then
            # re-emit console_vars so the renderer can resolve the dropped
            # window → its variable name (a signal-pill drop before the console
            # was ever opened would otherwise find no bindings).
            self.console.refresh_bindings()
        elif action == "console_preview":
            self.console.submit_preview(
                str(payload.get("code", "")), int(payload.get("preview_id", 0)),
                bool(payload.get("auto", True)),
            )
        elif action == "console_complete":
            self.console.submit_complete(
                str(payload.get("prefix", "")), int(payload.get("complete_id", 0))
            )
        elif action == "console_remove_var":
            self.console.remove_var(str(payload.get("name", "")))
        elif action == "set_signal_type":
            self._set_signal_type(plot, payload.get("signal_type", ""))
        elif action == "load_example":
            self.load_example_data(payload["name"])
        elif action == "example_catalogue":
            self.emit_example_catalogue(warm=bool(payload.get("warm", True)))
        elif action == "show_example_dir":
            self.show_example_dir()
        elif action == "set_active":
            wid = payload.get("window_id", window_id)
            if wid is not None:
                self._active_window_id = wid
                self._apply_focus_budgets(wid)
        elif action == "save_signal":
            self._save_signal(payload.get("path"), plot)
        elif action == "export_numpy":
            self._export_numpy(payload.get("path"), plot, window_id)
        elif action == "set_colormap":
            # Controller fallback: bare-figure windows (strain map, IPF views…)
            # have no Plot, but their controller may duck-type set_colormap /
            # set_clim — this is what lets the dock's histogram handles and
            # colormap picker drive the live strain window.
            self._set_colormap(plot or self.controller_by_window_id(window_id),
                               payload.get("name"))
        elif action == "set_clim":
            self._set_clim(plot or self.controller_by_window_id(window_id),
                           payload.get("vmin"), payload.get("vmax"))
        elif action == "auto_clim":
            # Dock's Auto / Reset buttons — same controller fallback as set_clim.
            self._auto_clim(plot or self.controller_by_window_id(window_id),
                            str(payload.get("mode", "robust")))
        elif action == "close_window":
            self._close_window(window_id)
        elif action == "resize_figure":
            self._resize_figure(window_id, payload.get("width"), payload.get("height"))
        elif action == "figure_event":
            self._dispatch_figure_event(window_id, payload.get("event_json"))
        elif action == "toolbar_action":
            self._dispatch_toolbar_action(
                plot, payload.get("name"), payload.get("params", {})
            )
        else:
            log.warning("Unknown action: %s", action)

    def _apply_focus_budgets(self, active_window_id) -> None:
        """Tell every open Plot whether its window is the focused one, so the
        decoded-block cache can hold its full budget only where the user is
        actually working. Background plots keep a smaller working set rather than
        being purged (see Plot.set_focused) — returning to a window should not pay
        a cold re-decode.

        Best-effort: a plot without the hook (or one that raises) is skipped, since
        focus tracking must never break the action dispatch."""
        for p in list(getattr(self, "_plots", []) or []):
            hook = getattr(p, "set_focused", None)
            if hook is None:
                continue
            try:
                hook(p.window_id == active_window_id)
            except Exception as e:
                log.debug("focus budget update failed for %s: %s",
                          getattr(p, "window_id", None), e)

    def _dispatch_toolbar_action(self, plot, name: str, params: dict) -> None:
        """Invoke a YAML-configured toolbar action by name on *plot*.

        The action function is resolved from TOOLBAR_ACTIONS and called with an
        ActionContext, so the same functions that ran under the Qt toolbar run
        here unchanged.  Parameter values collected by the Electron parameter
        panel arrive in *params* and are forwarded as kwargs.
        """
        if plot is None or not name:
            emit_error("Toolbar action: no active plot or action name")
            return

        # Dispatch path 1 of 2 through the result-tree compute lock (the staged
        # dispatch in dispatch_action is path 2). While a progressive batch is
        # filling this tree it owns the window: the root is a placeholder and the
        # navigator→signal link belongs to the live preview.
        from spyde.actions.lifecycle import refuse_if_locked
        if refuse_if_locked(getattr(plot, "signal_tree", None), f"'{name}'"):
            return

        # Actions whose modules still carry the Qt/interactive implementation and
        # haven't been ported to the host-agnostic template yet. Clicking them
        # gives a clear message instead of a confusing Qt-without-QApplication
        # traceback. (Virtual Imaging / FFT / Line Profile / Rebin ARE ported.)
        NOT_YET_PORTED: set = set()
        if name in NOT_YET_PORTED:
            emit_error(f"'{name}' is not yet available in the Electron build.")
            return

        try:
            import importlib
            from spyde import TOOLBAR_ACTIONS
            from spyde.actions.context import ActionContext

            meta = TOOLBAR_ACTIONS["functions"].get(name)
            if meta is None:
                # Sub-toolbar action (e.g. "add_virtual_image") — search the
                # subfunctions of every top-level action.
                for parent in TOOLBAR_ACTIONS["functions"].values():
                    subs = parent.get("subfunctions", {}) or {}
                    if name in subs:
                        meta = subs[name]
                        break
            if meta is None:
                emit_error(f"Unknown toolbar action: {name}")
                return
            module_path, _, attr = meta["function"].rpartition(".")
            target = getattr(importlib.import_module(module_path), attr)
            ctx = ActionContext(plot=plot, params=params, action_name=name)

            # A target may be either an Action subclass (template style) or a
            # plain function (legacy style). Both receive the same ActionContext.
            from spyde.actions.action import Action
            if isinstance(target, type) and issubclass(target, Action):
                inst = target(ctx)
                result = inst.run(**params)
                # Keep the Action instance with its artifacts so per-item caret
                # edits (update_vi → update_live_params) can reach it.
                self._track_action_artifacts(plot, name, result, action=inst)
            else:
                result = target(ctx, action_name=name, **params)
                self._track_action_artifacts(plot, name, result)
        except Exception as e:
            emit_error(f"Action '{name}' failed: {e}")
            log.exception("Action '%s' failed", name)
            # Un-light the toolbar button: the renderer may have optimistically
            # marked a toggle action active on click; a failed action must not
            # leave it lit with no backend artifact behind it.
            wid = getattr(plot, "window_id", None)
            if wid is not None and name:
                ipc.emit({"type": "action_active", "window_id": wid,
                          "name": name, "active": False})

    def _track_action_artifacts(self, src_plot, name: str, result, action=None) -> None:
        """Remember the selector + output windows a RegionAction created so the
        toolbar can mark the action 'active' and hide them again on deselect.
        ``action`` (the Action instance) rides along so update_vi can call its
        ``update_live_params``."""
        if result is None or not hasattr(result, "active_children"):
            return
        src_wid = getattr(src_plot, "window_id", None)
        if src_wid is None:
            return
        out_wids = sorted({
            c.window_id for c in getattr(result, "active_children", [])
            if getattr(c, "window_id", None) is not None
        })
        art = {"selector": result, "out_wids": out_wids}
        if action is not None:
            art["action"] = action
        self._action_artifacts[(src_wid, name)] = art
        ipc.emit({"type": "action_active", "window_id": src_wid, "name": name, "active": True})

    def _set_ipf_panel_visible(self, tree, name: str, visible: bool) -> None:
        """The wizard's IPF window follows its caret (see ipf_panel)."""
        from spyde.actions.ipf_panel import set_visible
        try:
            set_visible(self, tree, name, visible)
        except Exception as e:
            log.debug("showing/hiding the IPF panel failed: %s", e)

    def _set_overlay(self, plot, name: str, visible: bool) -> None:
        """Show/hide the live pattern overlay(s) tied to a toolbar action. A
        marker overlay is drawn only while its action (caret) is SELECTED;
        showing it again redraws it at the current navigator position."""
        tree = getattr(plot, "signal_tree", None) if plot is not None else None
        if tree is None or not name:
            return
        nodes = []
        if name == "Find Diffraction Vectors":
            # The SOURCE pattern's overlay and the one on the RESULT
            # vectors-image window. The user clicks the action on EITHER
            # window, so toggle whichever this tree owns.
            nodes.append(getattr(tree, "_vector_overlay", None))
            nodes.append(getattr(tree, "_result_vector_overlay", None))
        elif name == "Orientation Mapping":
            nodes.append(getattr(tree, "_orientation_overlay", None))
            wiz = getattr(tree, "_om_wizard", None)
            if wiz is not None:
                nodes.append(getattr(wiz, "overlay", None))
            self._set_ipf_panel_visible(tree, name, visible)
        elif name == "Vector Orientation Mapping":
            self._set_ipf_panel_visible(tree, name, visible)
            wiz = getattr(tree, "_vom_wizard", None)
            if wiz is not None:
                nodes.append(getattr(wiz, "overlay", None))
                # Re-selecting the action brings the IPF heat map back if its
                # window was closed, then its overlay is toggled with the rest.
                if visible:
                    try:
                        wiz.ensure_refine_ipf(self)
                    except Exception as e:
                        log.debug("reopening the vector refine IPF failed: %s", e)
                nodes.append(getattr(getattr(wiz, "refine_ipf", None), "node", None))
        elif name == "EBSD Indexing":
            wiz = getattr(tree, "_ebsd_wizard", None)
            if wiz is not None:
                nodes.append(getattr(wiz, "overlay", None))
        for node in nodes:
            if node is None:
                continue
            try:
                tree.set_overlay_visible(node, visible)
            except Exception as e:
                log.debug("toggling overlay visibility failed: %s", e)

    def _set_action_active(self, window_id: int, name: str, active: bool) -> None:
        """Deselecting an action hides the output window + ROI selector it made
        (Qt parity: an unchecked toolbar action removes its artifacts)."""
        if active:
            return
        key = (window_id, name)
        art = self._action_artifacts.get(key)
        if art is None:
            # A PARENT action was deselected (e.g. the "Virtual Imaging"
            # toolbar toggle, which has no artifact of its own): cascade to
            # every live item added under it on this window. Committed trees
            # are standalone SignalTrees and survive.
            src = self._plot_by_window_id(window_id)
            items = [it for it in (getattr(src, "_vi_items", []) or [])
                     if it.get("parent_action", "Virtual Imaging") == name]
            for it in items:
                self._set_action_active(window_id, it.get("name"), False)
            return
        # Taken off the table FIRST: closing the output plots below runs
        # _forget_window, which retires any artifact still listed against the
        # window, and this one is being retired here.
        self._action_artifacts.pop(key, None)
        # Closing each output plot also cleans its source ROI (parent_selector).
        for wid in art.get("out_wids", []):
            p = self._plot_by_window_id(wid)
            if p is not None:
                self._close_plot(p)
        self._retire_artifact(key, art)

    def _retire_artifact(self, key, art) -> None:
        """An action's live output is gone: close its ROI on the source, drop
        its chip, and tell the source window's toolbar so the action and the
        sub-toolbar un-highlight.

        The one teardown for both ways an output goes: deselecting the action
        (:meth:`_set_action_active`) and closing the output window with its
        own box (:meth:`_forget_window`). The second used to un-highlight the
        chip's name only, leaving the chip listed and its parent button lit
        with nothing behind it.
        """
        window_id, name = key
        try:
            art["selector"].close()
        except Exception as e:
            log.debug("closing action selector failed: %s", e)
        ipc.emit({"type": "action_active", "window_id": window_id, "name": name, "active": False})
        # If this was a virtual-image chip, drop it from the source plot's list
        # and tell its OWN sub-toolbar (raw or vector VI) to remove the chip.
        src = self._plot_by_window_id(window_id)
        parent = "Virtual Imaging"
        if src is not None and hasattr(src, "_vi_items"):
            for it in src._vi_items:
                if it.get("name") == name:
                    parent = it.get("parent_action", parent)
                    break
            src._vi_items = [it for it in src._vi_items if it.get("name") != name]
        ipc.emit({"type": "sub_item", "window_id": window_id,
                  "action": parent, "name": name, "active": False})

    @property
    def playback(self):
        """Lazily-created movie playback controller (one per session)."""
        pb = getattr(self, "_playback", None)
        if pb is None:
            from spyde.actions.playback import MoviePlaybackController
            pb = MoviePlaybackController(self)
            self._playback = pb
        return pb

    @property
    def console(self):
        """The active workspace's math-console engine, created on first use.

        Each workspace has its own: its own namespace, result registry and
        daemon thread (see spyde.backend.console), bound to that workspace's
        signals only. An idle workspace pays nothing; each is shut down when its
        workspace closes, and all of them in Session.shutdown()."""
        workspace = self._ensure_workspace(self.active_workspace_id)
        if workspace.console is None:
            from spyde.backend.console import ConsoleSession
            workspace.console = ConsoleSession(self, workspace_id=workspace.id)
        return workspace.console

    def _handle_playback(self, payload: dict) -> None:
        """Play / pause / fast-forward the movie time navigator. Commands:
        ``play`` / ``pause`` / ``toggle`` (real-time on/off) / ``fast_forward``
        (speed cycle 2→4→8→16→32→1) / ``step`` (single frame) / ``set_speed`` /
        ``set_loop``. Playback is real-time (paced from the time axis), so there is
        no ``fps``/``step`` speed control any more — ``speed`` is a 1/2/4/8/16/32x
        multiplier and ``loop`` wraps at the end."""
        cmd = payload.get("command", "toggle")
        pb = self.playback
        speed = payload.get("speed")
        step = payload.get("step")
        # Playback always loops (the UI Loop toggle was removed); honour an
        # explicit loop value if a caller still passes one, else default to True.
        loop = payload.get("loop")
        if loop is None:
            loop = True
        if cmd == "play":
            pb.play(speed=speed, loop=loop)
        elif cmd == "pause":
            pb.pause()
        elif cmd == "toggle":
            pb.toggle(**({"speed": speed} if speed is not None else {}), loop=loop)
        elif cmd == "fast_forward":
            pb.fast_forward(loop=loop)
        elif cmd == "step":
            self._playback_single_step(int(step or 1))
        elif cmd == "set_speed" and speed is not None:
            pb.set_speed(speed)
        elif cmd == "set_loop" and loop is not None:
            pb.set_loop(loop)

    def _playback_single_step(self, delta: int) -> None:
        """Advance the time navigator by ``delta`` frames once (keyboard step)."""
        pb = self.playback
        sel, _tree = pb._time_selector()
        if sel is None:
            return
        try:
            sel.translate_pixels(int(delta))
            sel.delayed_update_data(force=True)
        except Exception as e:
            log.debug("playback single-step failed: %s", e)

    def _update_vi(self, window_id: int, name: str, params: dict) -> None:
        """A per-VI caret edit — apply new detector params and recompute that
        virtual image live."""
        art = self._action_artifacts.get((window_id, name))
        if not art:
            return
        act = art.get("action")
        if act is not None and hasattr(act, "update_live_params"):
            act.update_live_params(params)
            # A detector-type change rebuilds the selector — refresh the ref so
            # removal closes the current ROI.
            new_sel = getattr(act, "_selector", None)
            if new_sel is not None:
                art["selector"] = new_sel
        # Keep the source plot's VI list + the renderer chip in sync.
        src = self._plot_by_window_id(window_id)
        item = None
        for it in getattr(src, "_vi_items", []) or []:
            if it.get("name") == name:
                it.update({k: v for k, v in params.items()})
                item = it
                break
        if item is not None:
            ipc.emit({
                "type": "sub_item", "window_id": window_id,
                "action": item.get("parent_action", "Virtual Imaging"),
                "name": name, "color": item.get("color"),
                "vtype": item.get("type"), "calculation": item.get("calculation"),
                "active": True,
            })
