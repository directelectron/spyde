"""background_action.py — background removal from a dragged window (#64).

The user drags a span over a region that is background ONLY — the pre-edge
window in EELS, a line-free stretch in EDS — and the model is fitted to just
that span, then extrapolated across the whole axis and subtracted.

Why the window is the primary input rather than a typed pair of energies: which
stretch of a spectrum is "background" is a judgement about that spectrum, made
by looking at it. The numbers are a consequence, not the decision. (Same reason
Crop and Center Zero Beam take their geometry from a widget.)

Two things this gets right that a naive version does not:

* **The fit uses ONLY the window; the subtraction uses the whole axis.** That is
  the entire point of a background model — it says what the background would
  have been under the peaks, where it cannot be measured.
* **It fits every navigation position, not the displayed one.** A spectrum image
  has a different background per pixel (thickness varies), so subtracting one
  pixel's fit everywhere would leave a thickness map imprinted on the result.
  The batched engine makes this affordable.
"""
from __future__ import annotations

import logging
from typing import Any, NamedTuple

import numpy as np

from spyde.actions.context import current_signal
from spyde.actions.context import src_plot_tree as _src_plot_tree
from spyde.actions.lifecycle import bump_generation, is_current
from de_shell.actions.wizard import WizardController
from de_shell import ipc
from spyde.backend.error_details import emit_error

log = logging.getLogger(__name__)

# Offered background shapes. PowerLaw first: it is the EELS default and what a
# core-loss background actually looks like.
MODELS = ("PowerLaw", "Polynomial", "Offset", "Exponential")

PARAMETERS = {
    "model": {"name": "Background", "type": "enum", "default": "PowerLaw",
              "choices": list(MODELS)},
}

#: How long a fit waits for the displayed frame when the navigator is still
#: reading it.
_FRAME_WAIT_S = 30.0


# ── the fit, free of any plot or wizard ────────────────────────────────────
def background_spec(kind: str, window: tuple[float, float], x: np.ndarray,
                    seed: np.ndarray):
    """A one-component model of *kind*, restricted to *window*.

    The channel mask is what makes the fit use only the window; the same spec
    then evaluates over the FULL axis to give the curve to subtract. *seed* is
    the spectrum its starting values are read from.
    """
    from spyde.fitting import ModelSpec
    from spyde.actions.fit_action import new_component_spec, scale_to_data

    # Shared with the Fit caret's picker: the spec for a kind is read off one
    # prototype per process, not rebuilt on every window drag.
    cspec = new_component_spec(kind, 2 if kind == "Polynomial" else None)
    spec = ModelSpec(components=[cspec])
    lo, hi = window
    spec.channel_mask = (x >= lo) & (x <= hi)
    if spec.channel_mask.sum() < 4:
        raise ValueError("the background window covers fewer than 4 "
                         "channels — drag it wider")
    if kind == "PowerLaw":
        # `origin` is the reference point, and 0 is HyperSpy's convention and
        # what every downstream tool assumes. But the curve is drawn — and
        # subtracted — across the WHOLE axis, not just the window, so if the
        # axis reaches the origin the extrapolation is a singularity: a window
        # on the far side of a peak fitted to 3e9 at the left edge, which blew
        # the plot's y-range away and hid the spectrum entirely. Same rule as
        # `fit_action.seed_background`.
        cspec["origin"].value = (
            0.0 if float(x[0]) > 0.0
            else float(x[0]) - 0.25 * (float(x[-1]) - float(x[0])))
        cspec["origin"].free = False
        cspec["r"].value = 3.0
    # Seed from the data INSIDE the window, not the whole spectrum: a pre-edge
    # window is far below the peak, so scaling to the global max would start
    # the background an order of magnitude too high.
    scale_to_data(cspec, x[spec.channel_mask], seed[spec.channel_mask],
                  fraction=1.0)
    return spec


def background_curves(spec, x: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The fitted backgrounds over the whole axis, one row per row of
    *values*."""
    import torch
    from spyde.fitting import components as tcomp
    return tcomp.evaluate(spec, torch.as_tensor(x),
                          torch.as_tensor(values)).numpy()


def fit_spectrum(spec, x: np.ndarray, spectrum: np.ndarray):
    """Fit *spec* to one spectrum. Returns ``(result, curve)``."""
    from spyde.fitting.engine import fit_batched
    result = fit_batched(spec, spectrum[None, :], x, device="cpu", max_iter=80)
    return result, background_curves(spec, x, result.values)[0]


def fit_scan(spec, x: np.ndarray, data, stopped=lambda: False):
    """Fit *spec* at every position of *data*, one block at a time.

    Returns ``(values, converged)``: the parameters, shaped like the navigation
    axes plus one, and how many positions converged. Only one block of the
    scan is ever in memory, so a lazy scan larger than memory is fitted
    without being read whole; *stopped* is asked between blocks. Returns None
    if it said stop.
    """
    import dask.array as da
    from spyde.fitting.engine import fit_batched

    # The reader's blocks can be small (8 x 8 positions), and each fit has a
    # fixed cost, so the scan is fitted in blocks of the array library's
    # default size instead: few enough fits, and still one block in memory.
    blocks = _signal_whole(da.asarray(data))
    blocks = blocks.rechunk({axis: "auto" for axis in range(blocks.ndim - 1)})
    n_params = len(spec.parameter_names())
    values = np.empty(blocks.shape[:-1] + (n_params,), np.float64)
    converged = 0
    offsets = [np.cumsum((0,) + c) for c in blocks.chunks[:-1]]
    for index in np.ndindex(*blocks.numblocks[:-1]):
        if stopped():
            return None
        block = np.asarray(blocks.blocks[index + (0,)].compute(), float)
        result = fit_batched(spec, block, x, max_iter=80)
        where = tuple(slice(o[i], o[i + 1]) for o, i in zip(offsets, index))
        values[where] = result.values.reshape(block.shape[:-1] + (n_params,))
        converged += int(np.count_nonzero(result.converged))
    return values, converged


def subtract_background(data, spec, x: np.ndarray, values: np.ndarray, dtype):
    """*data* minus the background *values* describe, block by block, as a
    lazy array of *dtype*.

    Lazy because the backgrounds are a few numbers per position: each block of
    the result is its block of the data minus a curve evaluated on the spot,
    so nothing the size of the scan is held beyond what the reader asks for.
    """
    import dask.array as da

    blocks = _signal_whole(da.asarray(data))
    n_params = values.shape[-1]
    per_block = da.from_array(values, chunks=blocks.chunks[:-1] + ((n_params,),))

    def subtract(block, block_values):
        curves = background_curves(spec, x, block_values.reshape(-1, n_params))
        return (block.astype(dtype)
                - curves.reshape(block.shape).astype(dtype, copy=False))

    return da.map_blocks(subtract, blocks, per_block, dtype=dtype)


def _signal_whole(array):
    """*array* with the signal axis in one block — a fit needs all of it."""
    if len(array.chunks[-1]) == 1:
        return array
    return array.rechunk({array.ndim - 1: -1})


def result_dtype(source_dtype) -> np.dtype:
    """A subtraction goes negative wherever the noise dips below the
    background, so the result is float whatever the data was: float64 for
    float64 data, float32 otherwise (cast back to uint16, -3 wraps to 65533)."""
    return (np.dtype(np.float64) if np.dtype(source_dtype) == np.float64
            else np.dtype(np.float32))


def _signal_like(source, data):
    """A new signal of *data* with *source*'s axes and metadata, made without
    touching *source* — copying through ``deepcopy`` blanks its data for the
    duration, under a navigator that may be reading it."""
    metadata = source.metadata.as_dictionary()
    metadata.get("_HyperSpy", {}).pop("navigator", None)
    metadata.get("Signal", {}).pop("Noise_properties", None)
    return type(source)(
        data,
        axes=source.axes_manager._get_axes_dicts(),
        metadata=metadata,
        original_metadata=source.original_metadata.as_dictionary(),
    )


class _Snapshot(NamedTuple):
    """Everything a fit reads, taken on the main thread before it starts —
    the worker touches no plot and no wizard state."""
    node: Any
    node_generation: int
    kind: str
    window: tuple[float, float]
    x: np.ndarray
    spectrum: np.ndarray | None
    pending: Any            # the navigator's read of the frame, still running

    def displayed_spectrum(self) -> np.ndarray:
        """The spectrum on screen — waits for the navigator's read if that is
        still running (worker thread only)."""
        if self.spectrum is not None:
            return self.spectrum
        frame = _as_spectrum(self.pending.result(timeout=_FRAME_WAIT_S),
                             len(self.x))
        if frame is None:
            raise LookupError("the displayed frame is not a spectrum")
        return frame


def _as_spectrum(frame, width: int) -> np.ndarray | None:
    if not isinstance(frame, np.ndarray):
        return None
    row = np.asarray(frame, float).squeeze()
    return row if row.ndim == 1 and row.size == width else None


class BackgroundWizard(WizardController):
    key = "bg"
    parameters = PARAMETERS

    def __init__(self, session, tree, plot):
        super().__init__(session, tree)
        self.plot = plot
        self.model_kind = "PowerLaw"
        self.window: tuple[float, float] | None = None
        self._widget = None
        self._widget_cb = None
        self._line = None
        # The preview is latest-wins with at most one fit in flight. A drag
        # sends pointer moves far faster than a fit finishes, so a move that
        # arrives mid-fit only marks the preview stale, and the fit that runs
        # next reads the window as it is then. The generation
        # (`_preview_gen`, bumped by every fit, by Apply and by teardown)
        # drops a result something newer has superseded.
        self._preview_running = False
        self._preview_stale = False
        self._state_after_preview = False
        self._preview_gen = 0

    # ── the signal ────────────────────────────────────────────────────────
    @property
    def signal(self):
        """The node the window displays — after a first removal, that is the
        subtracted one, and a second pass works on it."""
        return current_signal(self.plot) or self.tree.root

    def axis(self) -> np.ndarray:
        return np.asarray(self.signal.axes_manager.signal_axes[0].axis, float)

    def default_window(self, x: np.ndarray | None = None) -> tuple[float, float]:
        """The first fifth of the axis — in EELS that is pre-edge by
        construction, and it is somewhere to start rather than a claim."""
        x = self.axis() if x is None else x
        lo, hi = float(x[0]), float(x[-1])
        return lo, lo + 0.2 * (hi - lo)

    def snapshot(self) -> _Snapshot:
        """What a fit started now would read (main thread).

        The spectrum is what the plot displays, never the signal's data: on a
        lazily loaded spectrum image that is a read of the whole scan, per drag
        step. While the navigator is still reading the frame, the fit waits
        for that read rather than fitting another position. Raises
        ``LookupError`` if nothing is displayed at all.
        """
        node = self.signal
        x = np.asarray(node.axes_manager.signal_axes[0].axis, float)
        window = self.window or self.default_window(x)
        shown = getattr(self.plot, "current_data", None)
        spectrum = _as_spectrum(shown, len(x))
        pending = None
        if spectrum is None:
            if not callable(getattr(shown, "result", None)):
                raise LookupError("no spectrum is displayed yet")
            pending = shown
        return _Snapshot(node, getattr(self.plot, "_node_generation", 0),
                         self.model_kind, window, x, spectrum, pending)

    def still_shows(self, snapshot: _Snapshot) -> bool:
        """Is the window still on the node *snapshot* was taken from?"""
        return (current_signal(self.plot) or self.tree.root) is snapshot.node \
            and getattr(self.plot, "_node_generation", 0) \
            == snapshot.node_generation

    # ── the dragged window ────────────────────────────────────────────────
    def add_widget(self) -> None:
        p1 = getattr(self.plot, "_plot1d", None)
        if p1 is None:
            return
        from spyde.drawing.selectors.base_selector import event_handler_fn
        x0, x1 = self.window or self.default_window()
        try:
            self._widget = p1.add_range_widget(x0=x0, x1=x1, color="#a6e3a1")
            self._widget_cb = event_handler_fn(self._on_drag)
            self._widget.add_event_handler(self._widget_cb, "pointer_move",
                                           "pointer_up")
            self.window = (x0, x1)
        except Exception as e:
            log.debug("adding the background window failed: %s", e)

    def _on_drag(self, event) -> None:
        """The band moved — refit and redraw, live.

        The geometry is on ``event.source``, NOT on the event. anyplotlib's
        ``Event`` carries x/y and a handful of scalars; a range widget's
        ``x0``/``x1`` live on the widget it hands back. Reading them off the
        event gave None every time, so this returned at the first check and the
        background preview never followed the band at all — the same mistake
        the Fit handles made (see ``_on_widget_drag``).
        """
        src = getattr(event, "source", None) or event
        get = (lambda k: src.get(k) if isinstance(src, dict)
               else getattr(src, k, None))
        x0, x1 = get("x0"), get("x1")
        if x0 is None or x1 is None:
            return
        self.window = (min(float(x0), float(x1)), max(float(x0), float(x1)))
        # A pointer_move redraws the curve; the state message waits for the
        # release. Sending the whole state per pointer frame is what made the
        # Fit caret lag behind its own handles.
        live = str(getattr(event, "event_type", "") or "") != "pointer_up"
        self.preview(live=live)

    # ── fit + preview ─────────────────────────────────────────────────────
    def build_spec(self):
        """The model the preview would fit now (main thread)."""
        snapshot = self.snapshot()
        return background_spec(snapshot.kind, snapshot.window, snapshot.x,
                               snapshot.displayed_spectrum())

    def preview(self, live: bool = False) -> None:
        """Refit the preview at the current window, latest-wins.

        At most one preview fit is in flight. A request that arrives while one
        runs only marks the preview stale; when the running fit lands, one more
        starts from the window as it is then. A burst of drag steps therefore
        costs two fits however long it is, and the last one drawn is always the
        last position. *live* is a mid-drag step: its state message waits for
        the release, which sends one after the fit that follows it lands.
        """
        if not live:
            self._state_after_preview = True
        if self._preview_running:
            self._preview_stale = True
            return
        self._start_preview()

    def _start_preview(self) -> None:
        self._preview_stale = False
        if self._closed or getattr(self.plot, "_plot1d", None) is None:
            return
        with_state, self._state_after_preview = self._state_after_preview, False
        try:
            snapshot = self.snapshot()
        except Exception as e:
            if with_state:
                ipc.emit_status(f"Background: {e}")
            return
        gen = bump_generation(self, "_preview_gen")
        self._preview_running = True

        def work():
            try:
                spec = background_spec(snapshot.kind, snapshot.window,
                                       snapshot.x, snapshot.displayed_spectrum())
                return fit_spectrum(spec, snapshot.x,
                                    snapshot.displayed_spectrum())[1], None
            except Exception as e:      # a mid-drag window can be briefly invalid
                return None, e

        def done(out):
            self._preview_running = False
            if self._closed:
                return
            curve, error = out
            current = is_current(self, "_preview_gen", gen) \
                and self.still_shows(snapshot)
            if current and error is not None and with_state:
                ipc.emit_status(f"Background: {error}")
            elif current and error is None:
                self._draw(np.asarray(curve, np.float32), snapshot.x)
            if self._preview_stale:
                self._state_after_preview |= with_state
                self._start_preview()
            elif with_state and current:
                self.emit_state()

        self.run_on_worker(work, name="bg-preview", on_done=done)

    def drop_preview(self) -> None:
        """Supersede any preview in flight and take the curve down: the node
        it describes is being replaced."""
        bump_generation(self, "_preview_gen")
        self._preview_stale = False
        self.clear_preview()

    def _draw(self, y: np.ndarray, x: np.ndarray) -> None:
        p1 = getattr(self.plot, "_plot1d", None)
        if p1 is None:
            return
        try:
            if self._line is None:
                self._line = p1.add_line(y, x_axis=x, label="background",
                                         color="#a6e3a1", linewidth=1.8)
            else:
                # UPDATE IN PLACE. Removing and re-adding the line every drag
                # frame is heavy AND does not repaint during the drag — the
                # curve simply does not follow the band. Same lesson as the fit
                # preview's model curves.
                self._line.set_data(y)
        except Exception as e:
            log.debug("drawing the background preview failed: %s", e)

    def emit_state(self, status: str | None = None) -> None:
        lo, hi = self.window or self.default_window()
        ipc.emit({"type": "bg_state",
                  "window_id": getattr(self.plot, "window_id", None),
                  "model": self.model_kind, "x0": float(lo), "x1": float(hi),
                  "status": status})

    def clear_preview(self) -> None:
        p1 = getattr(self.plot, "_plot1d", None)
        try:
            if p1 is not None and self._line is not None:
                p1.remove_line(self._line)
        except Exception as e:
            log.debug("removing the background preview failed: %s", e)
        self._line = None

    # ── teardown ──────────────────────────────────────────────────────────
    def remove(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.drop_preview()
        p1 = getattr(self.plot, "_plot1d", None)
        try:
            if p1 is not None and self._widget is not None:
                p1.remove_widget(self._widget.id)
        except Exception as e:
            log.debug("background teardown failed: %s", e)
        self._widget = None
        if getattr(self.tree, "_bg_wizard", None) is self:
            self.tree._bg_wizard = None


def _wizard(session, plot):
    src, tree = _src_plot_tree(session, plot)
    return (getattr(tree, "_bg_wizard", None) if tree is not None else None), tree


def bg_toolbar(ctx, action_name: str = "Remove Background", **params) -> None:
    bg_open(ctx.session, ctx.plot, params or {})


def bg_open(session, plot, payload=None) -> None:
    src, tree = _src_plot_tree(session, plot)
    if src is None or tree is None:
        emit_error("Remove Background: no active dataset")
        return
    wiz = getattr(tree, "_bg_wizard", None)
    if wiz is not None and not wiz._closed:
        wiz.emit_state()
        return
    wiz = BackgroundWizard(session, tree, src)
    wiz.guard()
    tree._bg_wizard = wiz
    wiz.add_widget()
    wiz.preview()
    wiz.emit_state("Drag the green band over a background-only region.")


def bg_close(session, plot, payload=None) -> None:
    wiz, _tree = _wizard(session, plot)
    if wiz is not None:
        wiz.cancel_inflight()
        wiz.remove()


def bg_set_model(session, plot, payload) -> None:
    wiz, _tree = _wizard(session, plot)
    if wiz is None:
        return
    kind = (payload or {}).get("model")
    if kind not in MODELS:
        emit_error(f"Remove Background: unknown model {kind!r}")
        return
    wiz.model_kind = kind
    wiz.preview()
    wiz.emit_state(f"Background model: {kind}.")


def bg_set_region(session, plot, payload) -> None:
    """Typed edit of the window — keeps the widget in step with the fields."""
    wiz, _tree = _wizard(session, plot)
    if wiz is None:
        return
    p = payload or {}
    try:
        lo, hi = float(p["x0"]), float(p["x1"])
    except (KeyError, TypeError, ValueError):
        return
    wiz.window = (min(lo, hi), max(lo, hi))
    try:
        if wiz._widget is not None:
            wiz._widget.set_range(wiz.window[0], wiz.window[1])
    except Exception as e:
        log.debug("moving the background widget failed: %s", e)
    wiz.preview()


def bg_apply(session, plot, payload=None) -> None:
    """Fit EVERY position and subtract, into a new node on the same tree."""
    wiz, tree = _wizard(session, plot)
    if wiz is None:
        emit_error("Remove Background: open the tool first")
        return
    try:
        snapshot = wiz.snapshot()
    except LookupError as e:
        emit_error(f"Remove Background: {e}")
        return

    from spyde.actions.lifecycle import show_tree_node, supersede
    handle = supersede(getattr(wiz, "_apply_compute", None), tree)
    wiz._apply_compute = handle
    source = snapshot.node
    data = source.data

    def _work():
        spec = background_spec(snapshot.kind, snapshot.window, snapshot.x,
                               snapshot.displayed_spectrum())
        fitted = fit_scan(spec, snapshot.x, data, lambda: handle.stopped)
        return None if fitted is None else (spec, *fitted)

    def _done(out):
        handle.retire()
        if out is None or handle.stopped or wiz._closed:
            return
        spec, values, converged = out
        try:
            subtracted = subtract_background(
                data, spec, snapshot.x, values, result_dtype(data.dtype))
            if not source._lazy:
                subtracted = subtracted.compute(scheduler="threads")
            new = _signal_like(source, subtracted)
            new.metadata.General.title = (
                f"{getattr(source.metadata.General, 'title', 'signal')} "
                f"− {snapshot.kind} background")
            # The preview describes the spectrum before the subtraction, and a
            # preview still in flight would land on the new node.
            wiz.drop_preview()
            tree.add_node(source, new, "background removed")
            tree.update_plot_states(new)
            show_tree_node(wiz.plot, tree, new)
        except Exception as e:
            emit_error(f"Remove Background: could not add the result ({e})")
            return
        fit_wizard = getattr(tree, "_fit_wizard", None)
        if fit_wizard is not None and not fit_wizard._closed:
            fit_wizard.follow_node()
        pct = 100.0 * converged / max(1, values[..., 0].size)
        ipc.emit_status(f"Background removed — {pct:.0f}% of positions converged")
        wiz.emit_state("Background removed into a new node.")

    ipc.emit_status("Fitting the background over every position…")
    wiz.run_on_worker(_work, name="bg-apply", on_done=_done)
