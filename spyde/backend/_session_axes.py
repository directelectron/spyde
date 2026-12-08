"""
_session_axes.py — AxesEditorMixin extracted from session.py.

Holds the axis-editing surface: emitting the axes table to the sidebar,
per-axis property edits, and the draggable "set origin" crosshair tool.

These methods reference ``self._plots``, ``self.signal_trees`` etc. which are
initialised in ``Session.__init__`` — the mixin only USES ``self.<attr>``.
"""
from __future__ import annotations

import logging
import math

from de_shell import ipc
from spyde.backend.error_details import emit_error

log = logging.getLogger(__name__)


class AxesEditorMixin:
    def _emit_axes(self, tree) -> None:
        try:
            from spyde.metadata_extract import (
                build_axes_list, build_pattern_center, build_units_toggle,
            )
            ipc.emit({
                "type": "axes_info",
                "window_ids": self._tree_window_ids(tree),
                "axes": build_axes_list(tree),
                # Present only for a detector that HAS a reciprocal calibration
                # — the dock shows the units toggle when it is, and leaves the
                # plain editable cell when it is not.
                "units_toggle": build_units_toggle(tree),
                # Present only for an EBSD scan: the dock's pattern-center row.
                "pattern_center": build_pattern_center(tree),
            })
        except Exception as e:
            log.warning("axes emit failed: %s", e)

    def _emit_metadata(self, tree) -> None:
        """Re-push the resolved Instrument-Metadata dict to the sidebar (the
        same payload shape ``_add_signal``/``_set_signal_type`` send on
        load/type-change). Shared so ``_set_metadata`` and any other mutator
        can trigger the same refresh instead of duplicating the emit."""
        try:
            from spyde.metadata_extract import (
                build_chunk_info, build_metadata_dict, build_metadata_editable,
                build_metadata_info,
            )
            ipc.emit({
                "type": "metadata",
                "window_ids": self._tree_window_ids(tree),
                "metadata": build_metadata_dict(tree),
                "editable": build_metadata_editable(tree),
                # Static per-field description/key/units for the dock's detail
                # popover — the summary shows only a curated subset of fields.
                "info": build_metadata_info(),
                # Dask block layout for the dock's chunk viewer (None if eager).
                "chunking": build_chunk_info(tree),
            })
        except Exception as e:
            log.debug("metadata emit failed: %s", e)

    def _set_metadata(self, plot, payload: dict) -> None:
        """Edit one Instrument-Metadata leaf of the active window's root
        signal (mirrors ``_set_axis``): resolve the writable ``key``/``type``
        for the ``(group, prop)`` cell from ``METADATA_WIDGET_CONFIG`` (the
        same table ``build_metadata_dict`` reads), coerce the typed-in string
        per the YAML ``type`` (float/int → number, else stays a string),
        write it onto ``tree.root.metadata`` via ``set_item`` so it round-trips
        through save/reload like any other hyperspy metadata, then re-emit the
        metadata dict so the dock reflects the committed value.

        Only cells with an explicit ``key`` (i.e. NOT ``attr``/``function``
        derived entries like Dtype/Dim.) are writable — those are read-only
        computed values, same as an axis field with ``value is None`` in
        ``_set_axis``. Invalid numeric input (can't parse as the declared
        type) is ignored so the edit reverts to the last-emitted value on the
        next metadata re-render, matching the axes non-numeric-input guard.
        """
        if plot is None:
            return
        tree = getattr(plot, "signal_tree", None)
        if tree is None:
            return
        group = payload.get("group")
        prop = payload.get("prop")
        value = payload.get("value")
        if group is None or prop is None:
            return
        try:
            from spyde import METADATA_WIDGET_CONFIG
            entry = METADATA_WIDGET_CONFIG["metadata_widget"].get(group, {}).get(prop)
        except Exception as e:
            log.warning("metadata config lookup failed: %s", e)
            return
        if not entry or "key" not in entry:
            # Read-only (derived attr/function) cell — nothing to write.
            return
        key = entry["key"]
        kind = str(entry.get("type", "string")).lower()
        try:
            if kind in ("float", "int"):
                text = str(value).strip()
                if text == "":
                    return  # ignore a blank commit rather than writing NaN/0
                num = float(text)
                if not math.isfinite(num):
                    return  # reject nan/inf/1e400 — they'd write (and even
                            # round-trip to .zspy) as garbage calibration
                if kind == "int":
                    num = int(num)
                coerced = num
            else:
                coerced = str(value)
            tree.root.metadata.set_item(key, coerced)
        except (TypeError, ValueError):
            return  # unparsable numeric input mid-typing — revert, don't write
        except Exception as e:
            log.warning("set_metadata failed: %s", e)
            return

        self._emit_metadata(tree)
        # The axes table travels with the detector-units control, and WHICH
        # units are reachable depends on metadata: mrad is a scattering angle,
        # so it needs the beam energy. Typing one in has to re-offer it, or the
        # option stays greyed out on a signal that can now reach it.
        self._emit_axes(tree)

    def _set_axis(self, plot, payload: dict) -> None:
        """Edit one axis property of the displayed node and recalibrate every
        plot in its tree. Writes back to the real axes_manager so the change is
        reflected in the dataset.

        ``index`` names a row of the axes table, which describes the DISPLAYED
        node (see ``build_axes_list``). The same change then reaches the
        matching axis of every other node of the tree (``_matching_axes``): a
        scale as a ratio and an offset as a shift, which is what keeps a binned
        or cropped node's calibration consistent with its root's. The navigator
        finds such a node's position through that calibration, so an edit made
        on one node alone would point the crosshair at the wrong frames."""
        if plot is None:
            return
        tree = getattr(plot, "signal_tree", None)
        if tree is None:
            return
        index = payload.get("index")
        field = payload.get("field")
        value = payload.get("value")
        if index is None or field not in ("name", "units", "scale", "offset"):
            return
        from spyde.metadata_extract import _displayed_signal
        try:
            signal = _displayed_signal(tree)
            axes = signal.axes_manager._axes
            if not (0 <= int(index) < len(axes)):
                return
            ax = axes[int(index)]
            others = _matching_axes(tree, signal, ax)
            if field == "scale":
                try:
                    new_scale = float(value)
                except (TypeError, ValueError):
                    return  # ignore non-numeric input mid-typing
                # Keep the ORIGIN PIXEL fixed when the scale changes: the pixel
                # where data == 0 is pixel0 = -offset/scale; to pin that same
                # pixel under the new scale, offset must scale with it:
                #   offset_new = offset_old * (scale_new / scale_old).
                # So the (0,0) point (e.g. the crosshair-marked centre) does not
                # drift when the user recalibrates the pixel size.
                old_scale = float(ax.scale)
                if old_scale == 0.0:
                    ax.scale = new_scale
                else:
                    ratio = new_scale / old_scale
                    for each in [ax, *others]:
                        each.offset = float(each.offset) * ratio
                        each.scale = float(each.scale) * ratio
                    ax.scale = new_scale
            elif field == "offset":
                try:
                    shift = float(value) - float(ax.offset)
                except (TypeError, ValueError):
                    return  # ignore non-numeric input mid-typing
                for each in [ax, *others]:
                    each.offset = float(each.offset) + shift
                ax.offset = float(value)
            else:
                # A units edit RELABELS and leaves the scale alone — deliberately,
                # and not the same operation as the dock's Detector-units control,
                # which converts. Both are needed: "show me this in nm⁻¹" converts,
                # while "this axis says 1/nm but the numbers are Å⁻¹" is a repair
                # that must NOT touch them. Only the cell can do the second.
                for each in [ax, *others]:
                    setattr(each, field, str(value))
        except Exception as e:
            log.warning("set_axis failed: %s", e)
            return

        self._recalibrate(tree)

    def _set_pattern_center(self, plot, payload: dict) -> None:
        """Edit one pattern-center field (``pc_x``/``pc_y``/``pc_z``) from the
        dock's row, on every node of the tree, and move the cross with it."""
        tree = getattr(plot, "signal_tree", None) if plot is not None else None
        field = payload.get("field")
        if tree is None or field not in ("pc_x", "pc_y", "pc_z"):
            return
        from spyde.actions import pattern_center
        from spyde.drawing.overlays import refresh_overlays_for

        try:
            value = float(payload.get("value"))
        except (TypeError, ValueError):
            return  # ignore non-numeric input mid-typing
        if not pattern_center.valid(field, value):
            emit_error(pattern_center.REFUSED)
            self._emit_axes(tree)  # put the recorded value back in the row
            return
        pattern_center.write_tree(tree, {field: value})
        refresh_overlays_for(tree)
        self._emit_axes(tree)
        # The EBSD Strain caret shows the same value; tell it the new one.
        strain = getattr(tree, "_ebsd_strain", None)
        if strain is not None:
            strain.emit_setup()

    def _show_pattern_center(self, plot, payload: dict) -> None:
        """Draw the pattern center on the displayed pattern, or take it off."""
        tree = getattr(plot, "signal_tree", None) if plot is not None else None
        if tree is None:
            return
        from spyde.actions import pattern_center
        from spyde.drawing.overlays import refresh_overlays_for
        from spyde.metadata_extract import _displayed_signal

        pattern_center.show(tree, _displayed_signal(tree), bool(payload.get("on")))
        refresh_overlays_for(tree)
        self._emit_axes(tree)

    def _recalibrate(self, tree) -> None:
        """Re-push every plot in *tree* (re-reads the axes → updated scale bar /
        extent) and re-emit the table + metadata.

        A navigator plot reads the ROOT's navigation axes directly on repaint
        (``Plot._axes_info`` / ``_axes_info_1d`` branch on ``is_navigator``), so
        editing a navigation axis reaches the navigator panel through this same
        re-push — no separate mirror onto the derived navigator signal is needed.
        """
        for p in list(self._plots):
            if getattr(p, "signal_tree", None) is tree:
                try:
                    p.update()
                except Exception as e:
                    log.debug("re-emitting plot update failed: %s", e)
        self._emit_axes(tree)
        self._emit_metadata(tree)

    def _set_reciprocal_units(self, plot, payload: dict) -> None:
        """Re-express the detector axes in another unit — px, mrad, nm⁻¹, Å⁻¹.

        This RESCALES. The dock's units cell can also be typed into, and that
        only relabels, which is how a calibration becomes a lie; this is the
        control to reach for when the unit is what you mean to change.

        Nothing downstream depends on which unit is showing: the
        crystallographic paths ask :mod:`spyde.reciprocal_units` what a pixel is
        worth in Å⁻¹ rather than reading the axis scale. So this is a display
        choice, and a scan indexes identically in any of the four.
        """
        if plot is None:
            return
        tree = getattr(plot, "signal_tree", None)
        if tree is None:
            return
        from spyde.reciprocal_units import convert_signal_axes, available_units

        unit = str(payload.get("units", "")).strip()
        reason = available_units(tree.root).get(unit)
        if reason:
            emit_error(f"Cannot show the detector in {unit}: it {reason}.")
            return
        if not convert_signal_axes(tree.root, unit):
            emit_error(f"Could not express the detector axes in {unit}.")
            return
        self._recalibrate(tree)
        ipc.emit_status(f"Detector axes now in {unit}")

    def _set_title(self, plot, payload: dict) -> None:
        """Rename the dataset (the breadcrumb's [Name] segment). Writes the root
        signal's ``General.title`` — shared by the signal AND navigator windows of
        the tree — then re-applies the in-panel title strip and emits a
        lightweight ``window_title`` update to every window of the tree (no figure
        re-emit, so the iframe doesn't reload)."""
        if plot is None:
            return
        tree = getattr(plot, "signal_tree", None)
        if tree is None:
            return
        title = str(payload.get("title", "")).strip()
        if not title:
            return
        try:
            tree.root.metadata.set_item("General.title", title)
        except Exception as e:
            log.warning("set_title failed: %s", e)
            return
        # Re-apply the in-panel title strip on every plot of the tree.
        for p in list(self._plots):
            if getattr(p, "signal_tree", None) is tree:
                try:
                    p._apply_plot_title()
                except Exception as e:
                    log.debug("re-applying plot title failed: %s", e)
        ipc.emit({
            "type": "window_title",
            "window_ids": self._tree_window_ids(tree),
            "title": title,
        })

    def _emit_offset_pick(self, plot) -> None:
        """Tell the dock whether ``plot`` currently HAS an origin crosshair.

        The backend owns the widget (``plot._offset_cross``), so it is also the
        source of truth for the Axes table's "+" toggle: the dock renders the
        button from this message, keyed by window id, instead of keeping its own
        boolean. That is the whole invariant — **button ON ⟺ crosshair alive** —
        and it is what a renderer-local flag could not hold: switching the active
        window silently reset the flag while the widget stayed on the plot (and a
        toggle-on that the backend REFUSED — 1-D signal, no plot2d — lit a button
        with no crosshair under it).
        """
        wid = getattr(plot, "window_id", None)
        if wid is None:
            return
        ipc.emit({
            "type": "offset_pick",
            "window_id": wid,
            "on": getattr(plot, "_offset_cross", None) is not None,
        })

    def _clear_offset_crosshair(self, plot) -> None:
        """Remove ``plot``'s origin crosshair if it has one (and tell the dock).

        Used where the crosshair's TARGET stops being valid — e.g. a signal-tree
        node switch, after which the captured signal axes belong to the node the
        user just left. A no-op when there's no crosshair, so callers can fire it
        unconditionally.
        """
        if plot is None or getattr(plot, "_offset_cross", None) is None:
            return
        self._set_offset_crosshair(plot, {"on": False})

    def _set_offset_crosshair(self, plot, payload: dict) -> None:
        """Toggle the "set origin" crosshair, then report the resulting state.

        The report is in a ``finally`` so EVERY exit path (including the early
        returns for a plot with no figure / fewer than two display axes, and a
        widget that failed to build) tells the dock what actually happened —
        never "the renderer asked for on, so it must be on".
        """
        if plot is None:
            return
        try:
            self._apply_offset_crosshair(plot, payload)
        finally:
            self._emit_offset_pick(plot)

    def _apply_offset_crosshair(self, plot, payload: dict) -> None:
        """Toggle a draggable "set origin" crosshair on the ACTIVE plot.

        The crosshair edits the offsets of the axes the active plot is drawn
        against, so it reads (0, 0) at the crosshair position:
          • signal plot    → the two SIGNAL axes' offsets
          • navigator plot → the two NAVIGATION axes' offsets
        Offsets are in real (calibrated) units; the tool starts at the current
        origin so it begins at the existing offset.

        payload {"on": True}  → drop the crosshair and update offsets as it moves.
                {"on": False} → remove the crosshair.
        """
        tree = getattr(plot, "signal_tree", None)
        if tree is None:
            return
        on = bool(payload.get("on", False))
        plot2d = getattr(plot, "_plot2d", None)

        # always clear any existing crosshair first (idempotent). Keyed per-plot
        # so a signal-plot tool and a navigator-plot tool don't clobber each
        # other; store on the plot, not the shared tree.
        old = getattr(plot, "_offset_cross", None)
        if old is not None:
            # remove_widget() deletes the widget AND re-pushes the panel, so the
            # crosshair disappears on the FIRST toggle-off. A bare widget.hide()
            # only emits a targeted event that a later repaint overwrites, so the
            # ROI lingered until a second click (the reported "needs 2x").
            try:
                if plot2d is not None and hasattr(plot2d, "remove_widget"):
                    plot2d.remove_widget(old)
                else:
                    old.hide()
            except Exception as e:
                log.debug("removing offset crosshair failed: %s", e)
                try:
                    old.hide()
                except Exception:
                    pass
            plot._offset_cross = None
        if not on:
            return
        if plot2d is None:
            return

        # The axes the ACTIVE plot is drawn against: navigation axes for a
        # navigator, signal axes otherwise (mirrors Plot._axes_info / scale bar).
        try:
            if getattr(plot, "is_navigator", False):
                edit_ax = tree.root.axes_manager.navigation_axes
            else:
                edit_ax = plot.plot_state.current_signal.axes_manager.signal_axes
        except Exception as e:
            log.debug("offset crosshair axes lookup failed: %s", e)
            return
        if len(edit_ax) < 2:
            return
        ax_x, ax_y = edit_ax[0], edit_ax[1]
        w, h = int(ax_x.size), int(ax_y.size)
        # Start the crosshair on the PIXEL that is currently the origin
        # (data == 0): pixel = -offset/scale. anyplotlib's 2-D widget takes
        # pixel coordinates directly (it does NOT apply the axis scale/offset),
        # so we hand it the pixel, not a data coord. If the origin is off-image,
        # fall back to the image centre.
        def _origin_pixel():
            sx, ox = float(ax_x.scale), float(ax_x.offset)
            sy, oy = float(ax_y.scale), float(ax_y.offset)
            pxi = (-ox / sx) if sx else w / 2.0
            pyi = (-oy / sy) if sy else h / 2.0
            if not (0 <= pxi <= w and 0 <= pyi <= h):
                pxi, pyi = w / 2.0, h / 2.0
            return pxi, pyi
        cx0, cy0 = _origin_pixel()
        try:
            cross = plot2d.add_crosshair_widget(cx=cx0, cy=cy0, color="#ffae57")
        except Exception as e:
            log.debug("offset crosshair add failed: %s", e)
            return
        plot._offset_cross = cross

        # Capture the scale at toggle-on time as the FIXED reference. The widget
        # reports its position in PIXELS (unaffected by the offset we mutate each
        # move), so there's no offset feedback to anchor against — only the scale
        # matters for offset_new = -pixel * scale. Kept as a dict for symmetry
        # with the per-move apply below.
        ref = {"sx": float(ax_x.scale), "sy": float(ax_y.scale)}

        def _apply(final: bool):
            # The crosshair's cx/cy ARE the pixel it sits on (image-pixel coords);
            # set each offset so that pixel maps to data 0: offset_new =
            # -pixel * scale. Stable across repeated move events.
            try:
                sx, sy = ref["sx"], ref["sy"]
                px = float(cross.cx)
                py = float(cross.cy)
                ax_x.offset = -px * sx
                ax_y.offset = -py * sy
            except Exception as e:
                log.debug("offset crosshair update failed: %s", e)
                return
            # Live: re-emit the axes table so the dock shows the new offsets as
            # the user drags.  Defer the HOST-plot re-push (which rewrites the
            # displayed extent, and would shift the widget under the cursor) to
            # pointer-up so dragging stays smooth.  Only the host plot is
            # re-pushed — NOT every plot in the tree: re-pushing a navigator that
            # is progressively filling clobbers its live buffer, and editing one
            # plot's axes doesn't change the other's calibration.
            self._emit_axes(tree)
            if final:
                try:
                    plot.update()
                except Exception as e:
                    log.debug("re-pushing host plot after offset set failed: %s", e)
                # No reference re-anchor needed: the widget reports ABSOLUTE pixel
                # coordinates, which the host-plot re-push (a relabel of the
                # axes) leaves unchanged. A subsequent drag's offset is computed
                # from the new absolute pixel directly.

        def _on_event(event=None):
            etype = getattr(event, "type", None) or getattr(event, "name", None)
            _apply(final=(etype == "pointer_up"))

        try:
            cross.add_event_handler(_on_event, "pointer_move", "pointer_up")
        except Exception as e:
            log.debug("offset crosshair handler bind failed: %s", e)
        # Emit the current axes once so the dock reflects the starting state, but
        # do NOT mutate the offset at toggle-on: the crosshair already starts at
        # the existing origin, so the offset is unchanged until the user drags.
        self._emit_axes(tree)


def _matching_axes(tree, signal, axis) -> list:
    """The axis of every OTHER node of ``tree`` that is the same axis as
    ``axis`` of ``signal``, binned, cropped or not.

    Matched by position among the navigation or signal axes, counted from the
    fastest, and by the name and units it has before the edit. Position alone
    is not enough: a node whose detector axes were replaced (an azimuthal
    integration's radius and angle) has axes in the same places that are not
    the detector's, and a detector scale must not rescale them. Counting from
    the fastest keeps a multi-angle stack's summed node aligned with its
    root, which lost its slowest navigation axis.
    """
    def group(axes_manager, navigate):
        return list(axes_manager.navigation_axes if navigate
                    else axes_manager.signal_axes)

    navigate = bool(axis.navigate)
    position = next(index for index, each in enumerate(
        group(signal.axes_manager, navigate)) if each is axis)
    name, units = axis.name, axis.units
    matches = []
    for node in tree.walk():
        other_signal = node.signal
        if other_signal is signal:
            continue
        try:
            others = group(other_signal.axes_manager, navigate)
        except Exception:
            continue
        if position >= len(others):
            continue
        other = others[position]
        # An overlay node draws on its parent with the parent's own axes, so
        # the edited axis comes back here; counted twice, its offset was
        # scaled twice and the origin pixel moved.
        if other is axis or any(other is each for each in matches):
            continue
        if (other.name == name and other.units == units
                and getattr(other, "is_uniform", False)):
            matches.append(other)
    return matches
