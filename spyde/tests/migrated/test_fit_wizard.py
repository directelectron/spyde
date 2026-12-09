"""The Fit wizard's staged handlers (#55, #56, #58).

Handlers are called directly, as `spyde/actions/README.md` §7 prescribes. This
covers the CONTRACT — that the model the caret shows is the model the backend
fits, that the palette carries shapes, that commit produces one map per
component — but it is explicitly NOT verification that the caret works. That
needs the real app and a screenshot (CLAUDE.md), and `fit_wizard.spec.ts` does
it.

The double-fire test is the one that matters most for a wizard: React
StrictMode fires open/close/open synchronously, and a wizard that leaves two
live controllers behind produces two of everything downstream.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import hyperspy.api as hs

from spyde.actions import fit_action
from spyde.actions.fit_action import (
    CATALOGUE,
    component_area_maps,
    component_catalogue,
    fit_add_component,
    fit_close,
    fit_commit,
    fit_open,
    fit_remove_component,
    fit_run,
    fit_set_param,
)


def _spectrum_image(ny=4, nx=5, nc=256):
    """Offset + one gaussian whose amplitude varies across the scan."""
    x = np.linspace(0.0, 50.0, nc)
    amp = np.linspace(20.0, 60.0, ny * nx).reshape(ny, nx)
    data = np.empty((ny, nx, nc))
    for iy in range(ny):
        for ix in range(nx):
            data[iy, ix] = 5.0 + amp[iy, ix] / (3 * np.sqrt(2 * np.pi)) * \
                np.exp(-((x - 25.0) ** 2) / 18.0)
    s = hs.signals.Signal1D(data)
    s.axes_manager.signal_axes[0].offset = x[0]
    s.axes_manager.signal_axes[0].scale = x[1] - x[0]
    s.metadata.General.title = "fit test"
    return s, amp


@pytest.fixture
def fitted(window):
    session = window["window"]
    sig, amp = _spectrum_image()
    session._add_signal(sig)
    tree = window["signal_trees"][0]
    plot = next(iter(tree.signal_plots))
    return session, plot, tree, amp


def _messages_of(window, kind):
    return [m for m in window["messages"] if m.get("type") == kind]


def _wait_for(predicate, timeout=30.0) -> bool:
    """Block until ``predicate`` holds, for a value the navigator's own threads
    produce (the curves are read on the dispatcher and drawn on the painter)."""
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _await_messages(window, kind, timeout=30.0):
    """Same, but for a message the handler emits ASYNCHRONOUSLY.

    `fit_open` returns before the palette exists on purpose: `_send_catalogue`
    samples it via `run_on_worker` because the first call in a process builds
    nine hyperspy components (~680 ms of sympy lambdify) and used to stall the
    caret. A real Session has `_dispatch_to_main`, so that genuinely lands on
    another thread — asserting straight after the call only passed when an
    earlier test happened to warm the catalogue first. It was the flakiest
    test in CI (5 of 12 legs).
    """
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        got = _messages_of(window, kind)
        if got:
            return got
        time.sleep(0.01)
    return []


class TestOpenClose:
    def test_open_creates_a_wizard_and_sends_state(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        assert tree._fit_wizard is not None
        assert _messages_of(window, "fit_state")

    def test_open_sends_the_component_palette(self, window, fitted):
        """#56 — the picker needs SHAPES, not just names."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        cat = _await_messages(window, "fit_catalogue")
        assert cat, "no catalogue was sent"
        kinds = {c["kind"] for c in cat[-1]["components"]}
        assert {"Gaussian", "PowerLaw", "Offset"} <= kinds
        for c in cat[-1]["components"]:
            assert len(c["preview"]) > 8, c["kind"]

    def test_close_tears_the_wizard_down(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_close(session, plot, {})
        assert getattr(tree, "_fit_wizard", None) is None

    def test_double_fire_leaves_exactly_one_controller(self, window, fitted):
        """React StrictMode fires open/close/open synchronously. Two live
        controllers means two of everything downstream."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        first = tree._fit_wizard
        fit_close(session, plot, {})
        fit_open(session, plot, {})
        assert tree._fit_wizard is not None
        assert tree._fit_wizard is not first
        assert not tree._fit_wizard._closed

    def test_reopen_without_close_is_idempotent(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        wiz = tree._fit_wizard
        fit_open(session, plot, {})
        assert tree._fit_wizard is wiz

    def test_close_without_open_does_not_raise(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_close(session, plot, {})


class TestPersistence:
    """The model and the fit live on the TREE, not the controller.

    A fit costs minutes; closing the caret to get it out of the way must not
    throw it away. Only `tree.close()` disposes them.
    """

    def test_the_model_survives_close_and_reopen(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_set_param(session, plot, {"component": "Gaussian",
                                      "parameter": "centre", "value": 25.0})
        fit_close(session, plot, {})
        fit_open(session, plot, {})
        state = _messages_of(window, "fit_state")[-1]
        assert [c["kind"] for c in state["components"]] == ["Gaussian"]
        assert tree._fit_wizard.spec["Gaussian"]["centre"].value == 25.0

    def test_the_fit_survives_close_and_reopen(self, window, fitted):
        """So Commit is still offered after the caret has been closed."""
        session, plot, tree, amp = fitted
        from spyde.fitting.engine import fit_batched
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        wiz.result = fit_batched(wiz.spec, wiz.signal.data, wiz.axis(),
                                 device="cpu", max_iter=20)
        fit_close(session, plot, {})
        fit_open(session, plot, {})
        assert tree._fit_wizard.result is not None
        assert _messages_of(window, "fit_state")[-1]["fitted"] is True

    def test_the_model_lives_on_the_tree_not_the_controller(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_close(session, plot, {})
        assert getattr(tree, "_fit_wizard", None) is None   # controller gone
        assert len(tree.fit_spec) == 1                       # model stayed

    def test_reopening_reports_the_restored_model(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_close(session, plot, {})
        fit_open(session, plot, {})
        assert "restored" in (_messages_of(window, "fit_state")[-1]["status"] or "")


class TestDragHandles:
    """The on-plot handles (#57).

    The conversions are the substance: for most components the fitted amplitude
    is an AREA, so storing a dragged height straight into `A` would jump the
    curve by a factor of sigma*sqrt(2*pi).
    """

    def test_height_and_amplitude_round_trip(self):
        from spyde.actions.fit_action import (
            _DRAG, _amp_from_height, _height_from_amp,
        )
        for kind, info in _DRAG.items():
            width = 3.0
            amp = _amp_from_height(info, 7.0, width)
            assert _height_from_amp(info, amp, width) == pytest.approx(7.0), kind

    def test_a_gaussians_amplitude_is_an_area_not_a_height(self):
        """The specific trap: dragging a Gaussian handle to y=1 must store an
        AREA, not 1 — otherwise the curve leaps as soon as it is touched."""
        from spyde.actions.fit_action import _DRAG, _amp_from_height
        got = _amp_from_height(_DRAG["Gaussian"], 1.0, 2.0)
        assert got == pytest.approx(2.0 * np.sqrt(2 * np.pi))

    def test_a_height_parameterised_component_is_left_alone(self):
        from spyde.actions.fit_action import _DRAG, _amp_from_height
        assert _amp_from_height(_DRAG["GaussianHF"], 5.0, 2.0) == 5.0

    def test_every_offered_component_has_handles(self):
        """No component is editable only through the caret's number boxes.

        A background has no peak to point at, so it takes the ANCHOR route
        instead of the point/range pair — but it does take one.
        """
        from spyde.actions.fit_action import _ANCHORS, _DRAG
        for kind, _description in CATALOGUE:
            assert kind in _DRAG or kind in _ANCHORS, kind

    def test_every_drag_target_names_real_parameters(self):
        """A typo in the drag table would silently disable the handles for that
        component — the KeyError is swallowed per-component."""
        import hyperspy.components1d as c1d
        from spyde.actions.fit_action import _DRAG
        for kind, info in _DRAG.items():
            names = {p.name for p in getattr(c1d, kind)().parameters}
            assert info["pos"] in names, kind
            assert info["amp"] in names, kind
            if info["width"]:
                assert info["width"] in names, kind

    def test_a_drag_event_carries_the_widget_on_event_source(self, window, fitted):
        """THE bug this class exists for.

        anyplotlib hands the dragged widget back on ``event.source``, so the
        position is ``event.source.x`` — not ``event.x``. Reading ``event.x``
        returns None and the drag does NOTHING, while the handle still moves on
        screen because the widget draws itself. The model silently never hears
        about it, which is exactly how it looked in the app.
        """
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard

        class _Src:
            x, y = 31.5, 2.0

        class _Event:
            source = _Src()

        wiz._on_widget_drag("Gaussian", "point", _Event())
        assert wiz.spec["Gaussian"]["centre"].value == pytest.approx(31.5)

    def test_dragging_invalidates_a_previous_fit(self, window, fitted):
        """Moving a component means the fitted parameters no longer describe
        the model — offering Commit would export a stale map."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        wiz.result = object()
        wiz._on_widget_drag("Gaussian", "point", {"x": 20.0, "y": 1.0})
        assert wiz.result is None

    def test_an_unknown_component_is_ignored(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        before = tree._fit_wizard.spec["Gaussian"]["centre"].value
        tree._fit_wizard._on_widget_drag("NoSuch", "point", {"x": 999.0})
        assert tree._fit_wizard.spec["Gaussian"]["centre"].value == before

    def test_a_reentrant_drag_is_guarded(self, window, fitted):
        """Moving the handles in response to a drag re-enters the handler. The
        example guards this with `_syncing`; without it the widget and the
        model chase each other."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        wiz._syncing = True
        before = wiz.spec["Gaussian"]["centre"].value
        wiz._on_widget_drag("Gaussian", "point", {"x": 12.0})
        assert wiz.spec["Gaussian"]["centre"].value == before

    def test_width_drag_keeps_the_peak_height(self, window, fitted):
        """Changing sigma alone would change the peak HEIGHT under the cursor
        for an area-parameterised component, which reads as the curve fighting
        the drag."""
        from spyde.actions.fit_action import _DRAG, _height_from_amp
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        comp = wiz.spec["Gaussian"]
        info = _DRAG["Gaussian"]
        before_h = _height_from_amp(info, comp["A"].value, comp["sigma"].value)
        before_sigma = comp["sigma"].value

        centre = comp["centre"].value
        wiz._on_widget_drag("Gaussian", "range",
                            {"x0": centre - 9.0, "x1": centre + 9.0})

        after_h = _height_from_amp(info, comp["A"].value, comp["sigma"].value)
        assert after_h == pytest.approx(before_h, rel=1e-6)
        assert comp["sigma"].value != pytest.approx(before_sigma)


class TestBackgroundAnchors:
    """Backgrounds get handles too — anchor points on the curve.

    The contract is that the curve passes THROUGH the handle you are holding,
    exactly. A curve that lands near your cursor rather than under it reads as
    broken, so these assert to 1e-9, not to a tolerance.
    """

    @pytest.mark.parametrize("kind", ["Offset", "Polynomial", "PowerLaw",
                                      "Exponential"])
    def test_dragging_an_anchor_puts_the_curve_under_it(self, window, fitted,
                                                        kind):
        from spyde.actions.fit_action import component_curve
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": kind})
        wiz = tree._fit_wizard
        name = wiz.spec.components[-1].name
        comp = wiz.spec[name]
        entry = wiz._widgets[name]

        x0 = entry["at"][0]
        target = float(component_curve(comp, [x0])[0]) * 1.7
        wiz._on_widget_drag(name, "anchor:0", {"x": x0, "y": target})

        assert float(component_curve(comp, [x0])[0]) == pytest.approx(
            target, rel=1e-9)

    @pytest.mark.parametrize("kind", ["PowerLaw", "Exponential"])
    def test_the_anchor_you_are_not_holding_stays_put(self, window, fitted,
                                                      kind):
        """Two anchors determine both parameters exactly. If the solve only
        used the dragged one the curve would pivot out from under the other."""
        from spyde.actions.fit_action import component_curve
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": kind})
        wiz = tree._fit_wizard
        name = wiz.spec.components[-1].name
        comp = wiz.spec[name]
        entry = wiz._widgets[name]

        x0, x1 = entry["at"]
        held = float(component_curve(comp, [x1])[0])
        wiz._on_widget_drag(
            name, "anchor:0",
            {"x": x0, "y": float(component_curve(comp, [x0])[0]) * 2.0})

        assert float(component_curve(comp, [x1])[0]) == pytest.approx(
            held, rel=1e-9)

    def test_a_background_gets_widgets_on_the_plot(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "PowerLaw"})
        wiz = tree._fit_wizard
        entry = wiz._widgets[wiz.spec.components[-1].name]
        assert len(entry["anchors"]) == 2

    def test_a_nonsense_drag_leaves_the_model_alone(self, window, fitted):
        """A power law is undefined at y<=0. Solving anyway would write a nan
        into the model and every curve afterwards would vanish."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "PowerLaw"})
        wiz = tree._fit_wizard
        name = wiz.spec.components[-1].name
        before = [p.value for p in wiz.spec[name].scalar_parameters]
        wiz._on_widget_drag(name, "anchor:0",
                            {"x": wiz._widgets[name]["at"][0], "y": -5.0})
        assert [p.value for p in wiz.spec[name].scalar_parameters] == before

    def test_anchors_follow_a_parameter_edit(self, window, fitted):
        """Typing a value in the caret must move the handles onto the new
        curve, the same way it does for a gaussian."""
        from spyde.actions.fit_action import component_curve
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        name = wiz.spec.components[-1].name
        fit_set_param(session, plot, {"component": name, "parameter": "offset",
                                      "value": 123.0})
        widget = wiz._widgets[name]["anchors"][0]
        assert widget.get("y") == pytest.approx(123.0)
        assert component_curve(wiz.spec[name], [0.0])[0] == pytest.approx(123.0)


class TestARunFillsTheStore:
    """A whole-scan run has fitted every position — so say so, and remember it.

    It used to report "0 fitted" straight after fitting the entire scan, and
    navigating afterwards refit positions it had just solved. It also left the
    handles where they were while the curves jumped to the fitted values, and
    seeded the post-run preview from position 0 because it read
    `current_indices` off the PLOT (the same mistake that made "Fit spectrum"
    fit the navigation mean).
    """

    def test_the_store_is_indexed_like_the_display(self, window, fitted):
        """The store must key positions the way the DISPLAY reads them —
        `data[point]` with the selector's indices as given. Reasoning from
        `axes_manager.navigation_shape` instead transposed the whole scan,
        which a SQUARE scan hides completely."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        store = tree.fit_store
        assert store.nav_shape == (4, 5)
        store.put((3, 1), [42.0])
        store.save_as("m")
        par = store.model[0].offset
        assert bool(par.map["is_set"][3, 1]), "the store is transposed"
        assert store.get((1, 3)) is None

    @staticmethod
    def _run(window, fitted):
        """Fit the whole scan and record it, without the worker marshal.

        `fit_run`'s `_done` is dispatched onto the asyncio main thread, which
        does not turn under pytest — the existing run test sidesteps it the
        same way. The compute is the engine's; what is under test here is what
        the wizard does with the result.
        """
        from spyde.fitting.engine import fit_batched
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        result = fit_batched(wiz.spec, wiz.signal.data, wiz.axis(),
                             device="cpu", max_iter=60)
        wiz.result = result                       # as `_done` does
        wiz.record_run(result, wiz.nav_shape())
        return wiz, result

    def test_a_run_records_every_converged_position(self, window, fitted):
        _session, _plot, tree, _ = fitted
        wiz, result = self._run(window, fitted)
        done, total = tree.fit_store.coverage()
        assert done == total == 4 * 5, "a whole-scan run recorded nothing"
        assert tree.fit_store.values_array().shape == (
            20, len(tree.fit_spec.parameter_names()))

    def test_a_poor_position_is_remembered_and_flagged(self, window, fitted):
        """EVERY position is stored, including the ones that fitted badly.

        Moving the navigator has to show the fit that was made there; a
        position left out of the store shows whatever the last one left in the
        model instead, which reads as the fit being stale. A poor fit is still
        that position's answer — it is FLAGGED, so `fit_refit_poor` can come
        back to it, not withheld.
        """
        _session, _plot, tree, _ = fitted
        wiz, result = self._run(window, fitted)
        result.converged[:] = False
        wiz.record_run(result, wiz.nav_shape())
        assert tree.fit_store.coverage() == (4 * 5, 4 * 5)
        assert np.isfinite(tree.fit_store.chisq).all()

    def test_refitting_a_position_clears_its_poor_flag(self, window, fitted):
        _session, _plot, tree, _ = fitted
        wiz, result = self._run(window, fitted)
        result.converged[:] = False
        wiz.record_run(result, wiz.nav_shape())
        _navigate(wiz, (0, 0))
        wiz.remember(np.zeros(len(tree.fit_spec.parameter_names())), chisq=0.0)
        assert tree.fit_store.chisq_at((0, 0)) == 0.0

    def test_navigating_after_a_run_recalls_instead_of_refitting(self, window,
                                                                 fitted):
        _session, _plot, tree, _ = fitted
        wiz, _result = self._run(window, fitted)
        _navigate(wiz, (2, 1))
        assert wiz.recall() is True

    def test_a_run_reports_its_coverage(self, window, fitted):
        _session, _plot, tree, _ = fitted
        wiz, _result = self._run(window, fitted)
        wiz.emit_state()
        state = _messages_of(window, "fit_state")[-1]
        assert state["fitted_count"] == tree.fit_store.coverage()[0] > 0


class TestComponentContribution:
    """A small-but-real component must be distinguishable from a dead one.

    The caret shows a gaussian's `A`, which is its AREA. A peak one SIXTH the
    height of its neighbour but a tenth as wide has one SIXTY-FIFTH the area,
    so a correct fit reads as "A=888 next to A=57471" — as a component
    suppressed to zero. It has not been; that is what this number says.
    """

    def test_share_is_relative_peak_height(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        names = [c.name for c in wiz.spec.components]
        # A tenth as wide, so the AREA ratio (1/65) and the HEIGHT ratio
        # (~0.15) differ by an order of magnitude — which is the whole point.
        amps, sigmas = (60000.0, 920.0), (25.0, 2.5)
        for c, amp, sig in zip(wiz.spec.components, amps, sigmas):
            c["A"].value, c["sigma"].value = amp, sig
            c["centre"].value = 25.0
        heights = [a / (s * np.sqrt(2 * np.pi)) for a, s in zip(amps, sigmas)]
        share = wiz.contributions()
        assert share[names[0]] == pytest.approx(1.0)
        assert share[names[1]] == pytest.approx(heights[1] / heights[0],
                                                rel=0.02)
        # ...and NOT the area ratio, which is what the caret's A boxes imply.
        assert share[names[1]] > 5 * (amps[1] / amps[0])

    def test_a_dead_component_reads_as_dead(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        names = [c.name for c in wiz.spec.components]
        wiz.spec[names[1]]["A"].value = 0.0
        assert wiz.contributions()[names[1]] == pytest.approx(0.0)

    def test_the_state_carries_it(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        comp = _messages_of(window, "fit_state")[-1]["components"][0]
        assert comp["share"] == pytest.approx(1.0)


class TestTwoOfAKindCanBeFitted:
    """A second component of a kind must not start ON the first.

    Every component is seeded mid-axis, so two gaussians used to arrive with
    identical centres AND sigmas — two IDENTICAL Jacobian columns
    (corr = 1.000000, cond(J) = 1e16). A perfectly degenerate pair can never
    separate: the solver moves both the same way forever, so it grows one and
    shrinks the other, which reads as "it forces the second gaussian to 0".
    On two well-separated peaks the pair instead ran away together to a sigma
    larger than the whole axis.
    """

    @staticmethod
    def _separated(n=1024):
        x = np.linspace(0.0, 100.0, n)
        y = (800 * np.exp(-0.5 * ((x - 30.0) / 5.0) ** 2)
             + 800 * np.exp(-0.5 * ((x - 70.0) / 5.0) ** 2) + 20.0)
        return x, y

    @staticmethod
    def _caret_model(x, y, kinds):
        """What fit_add_component builds, without needing a Session."""
        from spyde.actions.fit_action import (
            _seed_for_preview, clamp_to_axis, new_component_spec,
            scale_to_data, spread_repeats,
        )
        from spyde.fitting import ModelSpec
        lo, hi = float(x.min()), float(x.max())
        spec = ModelSpec()
        for kind in kinds:
            c = new_component_spec(kind)
            _seed_for_preview(c, lo, hi)
            scale_to_data(c, x, y)
            spread_repeats(c, spec, lo, hi)
            clamp_to_axis(c, lo, hi)
            while any(e.name == c.name for e in spec.components):
                c.name += "'"
            spec.append(c)
        return spec

    def test_two_of_a_kind_do_not_share_a_centre(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        centres = [float(c["centre"].value)
                   for c in tree.fit_spec.active_components]
        assert centres[0] != centres[1], "a degenerate pair cannot be fitted"

    def test_the_pair_still_straddles_the_seed(self, window, fitted):
        """Symmetric, so a genuinely co-centred pair still starts co-centred —
        which is what makes hyperspy's two_gaussians (both true centres 50)
        fit exactly as well as it did before."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        before = float(tree.fit_spec["Gaussian"]["centre"].value)
        fit_add_component(session, plot, {"kind": "Gaussian"})
        centres = [float(c["centre"].value)
                   for c in tree.fit_spec.active_components]
        assert sum(centres) / 2 == pytest.approx(before, abs=1e-6)

    def test_separated_peaks_are_actually_recovered(self):
        """The end of it: this fit used to reach chisq 6e7 with both
        components pinned at a sigma wider than the whole axis."""
        from spyde.fitting.engine import fit_batched
        x, y = self._separated()
        spec = self._caret_model(x, y, ("Offset", "Gaussian", "Gaussian"))
        r = fit_batched(spec, y[None, :], x, device="cpu", max_iter=200)
        spec.set_flat_values(r.values[0])
        got = sorted((round(float(c["centre"].value), 2),
                      round(float(c["sigma"].value), 2))
                     for c in spec.active_components if c.kind == "Gaussian")
        assert got == [(30.0, 5.0), (70.0, 5.0)]
        assert float(r.chisq[0]) < 1e-6

    def test_a_co_centred_pair_is_still_recovered(self):
        """The other half of the trade, and the one the spacing was chosen
        for: hyperspy's two_gaussians is genuinely two co-centred peaks, a
        wide one and a narrow one at 1.7% of its height."""
        from spyde.fitting.engine import fit_batched
        x = np.linspace(0.0, 100.0, 1024)
        y = (900 * np.exp(-0.5 * ((x - 50.0) / 25.0) ** 2)
             + 150 * np.exp(-0.5 * ((x - 50.0) / 2.5) ** 2) + 20.0)
        spec = self._caret_model(x, y, ("Offset", "Gaussian", "Gaussian"))
        r = fit_batched(spec, y[None, :], x, device="cpu", max_iter=200)
        spec.set_flat_values(r.values[0])
        got = sorted((round(float(c["centre"].value), 1),
                      round(float(c["sigma"].value), 1))
                     for c in spec.active_components if c.kind == "Gaussian")
        assert got == [(50.0, 2.5), (50.0, 25.0)]

    def test_a_peak_cannot_wander_off_the_data(self):
        """Bounds are NOT redundant with the spread: with the spread and
        without them, a noisy near-overlapping pair still diverged to a
        centre off the axis and chisq 1.1e8."""
        from spyde.actions.fit_action import clamp_to_axis, new_component_spec
        c = new_component_spec("Gaussian")
        clamp_to_axis(c, 200.0, 800.0)
        assert (c["centre"].bmin, c["centre"].bmax) == (200.0, 800.0)
        assert c["sigma"].bmax == 600.0
        assert c["sigma"].bmin > 0.0

    def test_a_background_is_not_bounded_to_the_axis(self):
        """A PowerLaw's `origin` is a reference point, deliberately placed
        OUTSIDE the axis when the axis would otherwise contain its
        singularity. Clamping it there would undo `seed_background`."""
        from spyde.actions.fit_action import (
            clamp_to_axis, new_component_spec, seed_background,
        )
        x = np.linspace(0.0, 100.0, 512)
        c = new_component_spec("PowerLaw")
        seed_background(c, x, 1000.0 / (x + 30.0) + 5.0)
        origin = float(c["origin"].value)
        assert origin < 0.0, "the singularity was not moved off the axis"
        clamp_to_axis(c, 0.0, 100.0)
        assert float(c["origin"].value) == origin


class TestTheResultMaps:
    """"Fit all Spectra" has to produce something you can look at."""

    def test_the_maps_include_chi_squared(self, window, fitted):
        """A component map read WITHOUT it can be a picture of the fit falling
        over rather than of the sample."""
        wiz, _result = TestARunFillsTheStore._run(window, fitted)
        maps = wiz.result_maps()
        assert "chi squared" in maps
        assert maps["chi squared"].shape == wiz.nav_shape()

    def test_there_is_one_map_per_component(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        from spyde.fitting.engine import fit_batched
        wiz.result = fit_batched(wiz.spec, wiz.signal.data, wiz.axis(),
                                 device="cpu", max_iter=40)
        maps = wiz.result_maps()
        for c in wiz.spec.active_components:
            assert c.name in maps

    def test_closing_the_caret_closes_the_maps_window(self, window, fitted):
        """The live maps window belongs to the CARET — it is a preview of the
        model as it stands, so one left behind is a window that has silently
        stopped tracking. Same scoping the Remove Background span needed."""
        session, plot, tree, _ = fitted
        wiz, _result = TestARunFillsTheStore._run(window, fitted)
        maps = wiz.show_maps()
        assert maps is not None and not getattr(maps, "_spyde_closed", False)
        fit_close(session, plot, {})
        assert getattr(maps, "_spyde_closed", False), \
            "the maps window outlived the caret that owns it"

    def test_the_committed_tree_is_NOT_closed_with_the_caret(self, window, fitted):
        """"Commit components" is how you get one that stays."""
        session, plot, tree, _ = fitted
        wiz, _result = TestARunFillsTheStore._run(window, fitted)
        kept = wiz.commit()
        assert kept is not None
        fit_close(session, plot, {})
        assert not getattr(kept, "_spyde_closed", False)

    def test_the_store_survives_the_caret(self, window, fitted):
        """Only the controller and its on-plot artefacts go — the model and
        every position already fitted live on the tree."""
        session, plot, tree, _ = fitted
        wiz, _result = TestARunFillsTheStore._run(window, fitted)
        before = tree.fit_store.coverage()
        fit_close(session, plot, {})
        assert tree.fit_store.coverage() == before

    def test_there_is_ONE_maps_window_refreshed_in_place(self, window, fitted):
        """One window for the life of the caret. Creating a new one per fit
        stacked identical-looking windows with no way to tell which was
        current."""
        wiz, _result = TestARunFillsTheStore._run(window, fitted)
        first = wiz.show_maps()
        assert first is not None
        assert wiz.show_maps() is first
        assert not getattr(first, "_spyde_closed", False)

    def test_the_maps_exist_before_anything_is_fitted(self, window, fitted):
        """The window opens with the caret and fills in — the point of holding
        the parameters per position rather than accumulating a result."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        maps = wiz.result_maps()
        assert set(maps) >= {"Gaussian", "chi squared"}
        for m in maps.values():
            assert np.isnan(m).all(), "an unfitted position claims a value"

    def test_a_fitted_position_fills_one_pixel(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        _navigate(wiz, (2, 1))
        wiz.remember(wiz.spec.flat_values(), chisq=7.0)
        maps = wiz.result_maps()
        assert int(np.isfinite(maps["Gaussian"]).sum()) == 1
        assert maps["chi squared"][2, 1] == 7.0


class TestBackgroundSeeding:
    """A new background arrives ON the data.

    Found in the app, invisible here until these existed: a PowerLaw was
    seeded with `origin` at the axis MIDPOINT (the rule that puts a gaussian's
    centre there also matched `origin`), so it was identically zero over the
    left half of the spectrum and its anchors sat outside its own domain. The
    two obvious repairs both failed at the other end — scaling by peak matches
    a power law's singular left edge and leaves ~3e-5 everywhere else; scaling
    by median level puts 3.7e10 at that same edge. A background needs its
    SHAPE solved from the data, which is what `seed_background` does.
    """

    @staticmethod
    def _spectrum():
        x = np.linspace(0.0, 102.3, 1024)
        y = (1000 * np.exp(-0.5 * ((x - 40) / 6.0) ** 2)
             + 800 * np.exp(-0.5 * ((x - 60) / 9.0) ** 2)
             + 300 * np.exp(-x / 30.0) + 5.0)
        return x, y

    @pytest.mark.parametrize("kind", ["PowerLaw", "Exponential", "Offset",
                                      "Polynomial"])
    def test_a_seeded_background_is_the_same_size_as_the_data(self, kind):
        from spyde.actions.fit_action import (
            component_curve, new_component_spec, seed_background,
            _seed_for_preview,
        )
        x, y = self._spectrum()
        cspec = new_component_spec(kind, 2 if kind == "Polynomial" else None)
        _seed_for_preview(cspec, float(x[0]), float(x[-1]))
        assert seed_background(cspec, x, y) is True
        curve = component_curve(cspec, x)
        assert np.isfinite(curve).all(), f"{kind} seeded to a non-finite curve"
        # Within an order of magnitude of the data at both ends — the two
        # failures this replaced were 5 orders low and 7 orders high.
        assert 0.1 * np.median(y) < np.max(curve) < 10 * np.max(y), kind

    def test_a_background_is_not_seeded_onto_a_peak(self):
        """The single anchor of a flat background sits mid-axis, which on this
        spectrum is a peak. Sampling there seeded an Offset at 734 against a
        baseline of 17."""
        from spyde.actions.fit_action import (
            new_component_spec, seed_background,
        )
        x, y = self._spectrum()
        cspec = new_component_spec("Offset")
        assert seed_background(cspec, x, y)
        baseline = float(np.percentile(y, 5))
        assert cspec["offset"].value < 4 * baseline

    def test_a_peak_is_not_treated_as_a_background(self):
        from spyde.actions.fit_action import new_component_spec, seed_background
        x, y = self._spectrum()
        assert seed_background(new_component_spec("Gaussian"), x, y) is False

    def test_flat_data_cannot_fix_an_exponential(self):
        """Two equal points do not determine tau. Returning True there would
        leave nan in the model; returning False sends the caller to
        `scale_to_data`, which at least makes it visible."""
        from spyde.actions.fit_action import new_component_spec, seed_background
        x = np.linspace(0.0, 20.0, 512)
        assert seed_background(new_component_spec("Exponential"), x,
                               np.full_like(x, 30.0)) is False

    def test_a_power_law_keeps_hyperspys_origin_when_it_can(self):
        """origin=0 is the convention every downstream tool assumes; it is
        only moved when the axis would otherwise contain the singularity."""
        from spyde.actions.fit_action import new_component_spec, seed_background
        e = np.linspace(200.0, 800.0, 512)
        cspec = new_component_spec("PowerLaw")
        seed_background(cspec, e, 5e6 * e ** -3.2 + 20)
        assert cspec["origin"].value == 0.0
        assert cspec["origin"].free is False

    def test_adding_a_background_puts_its_handles_on_the_curve(self, window,
                                                               fitted):
        """The end-to-end version: the handles must not start at y=0."""
        from spyde.actions.fit_action import component_curve
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "PowerLaw"})
        wiz = tree._fit_wizard
        name = wiz.spec.components[-1].name
        entry = wiz._widgets[name]
        ys = component_curve(wiz.spec[name], entry["at"])
        assert all(v > 0 for v in ys), "a background arrived flat on the axis"


class TestHandlesStayOnTheComponent:
    """Every handle sits on the curve, INCLUDING mid-drag.

    Updating the partner only on release left it where the drag started while
    the curve moved out from under it, so the handles drifted off the component
    and snapped back when you let go.
    """

    def test_the_range_band_tracks_a_live_point_drag(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        band = wiz._widgets["Gaussian"]["range"]

        wiz._on_widget_drag("Gaussian", "point", {"x": 40.0, "y": 3.0},
                            live=True)

        centre = (band.get("x0") + band.get("x1")) / 2.0
        assert centre == pytest.approx(40.0), "the band lagged behind the point"

    def test_the_point_tracks_a_live_width_drag(self, window, fitted):
        from spyde.actions.fit_action import _DRAG, _height_from_amp
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        point = wiz._widgets["Gaussian"]["point"]

        wiz._on_widget_drag("Gaussian", "range", {"x0": 10.0, "x1": 30.0},
                            live=True)

        comp = wiz.spec["Gaussian"]
        assert point.get("x") == pytest.approx(20.0)
        assert point.get("y") == pytest.approx(_height_from_amp(
            _DRAG["Gaussian"], comp["A"].value, comp["sigma"].value))

    def test_moving_the_handles_does_not_discard_the_fit(self, window, fitted):
        """anyplotlib fires a `pointer_move` on a PROGRAMMATIC widget move as
        well as a dragged one, so every handle written by `update_widgets`
        re-enters the drag handler — which treats it as a user edit and throws
        the fit away. Moving the handles onto a freshly fitted model therefore
        discarded that fit: the maps would not open ("run the fit before
        committing") and the Commit button vanished.
        """
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        wiz.result = object()
        wiz.update_widgets()
        assert wiz.result is not None, "moving the handles discarded the fit"

    def test_a_real_drag_still_discards_it(self, window, fitted):
        """The guard must not swallow the case it exists for: a genuine drag
        means the fitted parameters no longer describe the model."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        wiz.result = object()
        wiz._on_widget_drag("Gaussian", "point", {"x": 20.0, "y": 1.0})
        assert wiz.result is None

    def test_the_handle_being_dragged_is_not_written_back(self, window, fitted):
        """Writing a position back to the handle under the user's finger fights
        the drag — it is the one thing update_widgets must skip."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        point = wiz._widgets["Gaussian"]["point"]
        point.set(x=-999.0, y=-999.0)      # where the widget thinks it is

        wiz.update_widgets(skip="point")

        assert point.get("x") == -999.0

    def test_a_live_drag_still_does_not_re_send_the_model(self, window, fitted):
        """The partner handle is a targeted widget push; `fit_state` is the
        whole model. Only the cheap one belongs on the pointer path."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        before = len(_messages_of(window, "fit_state"))
        wiz._on_widget_drag("Gaussian", "point", {"x": 30.0}, live=True)
        assert len(_messages_of(window, "fit_state")) == before


class TestSpecsAreBuiltOnce:
    """Constructing a hyperspy component costs 20-110 ms of sympy lambdify and
    the structure of a kind never changes, so it is read once per process."""

    def test_the_prototype_is_shared(self):
        from spyde.actions.fit_action import prototype
        assert prototype("Gaussian") is prototype("Gaussian")

    def test_each_caller_gets_its_own_spec(self):
        """Shared PROTOTYPE, independent SPEC — two Gaussians in one model must
        not share parameter objects, or moving one moves the other."""
        from spyde.actions.fit_action import new_component_spec
        a, b = new_component_spec("Gaussian"), new_component_spec("Gaussian")
        assert a is not b and a["centre"] is not b["centre"]
        a["centre"].value = 42.0
        assert b["centre"].value != 42.0

    def test_a_polynomial_keeps_its_order(self):
        from spyde.actions.fit_action import new_component_spec
        assert len(new_component_spec("Polynomial", 4).scalar_parameters) == 5
        assert len(new_component_spec("Polynomial", 2).scalar_parameters) == 3

    def test_the_catalogue_is_cached_per_axis(self):
        """Reopening the caret on the same signal must cost nothing."""
        x = np.linspace(0.0, 50.0, 128)
        first = component_catalogue(x)
        assert component_catalogue(x) is first
        assert component_catalogue(np.linspace(0.0, 900.0, 128)) is not first

    def test_the_background_wizard_shares_the_cache(self, window, fitted):
        """Same specs, one build — the two wizards offer the same components."""
        from spyde.actions import background_action, fit_action
        calls = []
        real = fit_action.new_component_spec

        def counted(kind, order=None):
            calls.append(kind)
            return real(kind, order)

        fit_action.new_component_spec = counted
        try:
            session, plot, tree, _ = fitted
            background_action.bg_open(session, plot, {})
            wiz = tree._bg_wizard
            wiz.model_kind = "PowerLaw"
            wiz.build_spec()
        finally:
            fit_action.new_component_spec = real
        assert "PowerLaw" in calls


class TestBuildingTheModel:
    def test_add_component_appears_in_the_state(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        state = _messages_of(window, "fit_state")[-1]
        assert [c["kind"] for c in state["components"]] == ["Gaussian"]

    def test_two_of_a_kind_get_distinct_names(self, window, fitted):
        """Two Gaussians must be separately addressable by the caret and
        produce two distinct area maps at commit."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        names = [c["name"] for c in _messages_of(window, "fit_state")[-1]["components"]]
        assert len(set(names)) == 2, names

    def test_components_are_seeded_onto_the_current_axis(self, window, fitted):
        """A default Gaussian sits at 0 with sigma 1, which is off-screen on a
        0-50 axis — the preview would be a flat line and the fit would start
        nowhere near the data."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        comp = tree._fit_wizard.spec["Gaussian"]
        assert 0.0 < comp["centre"].value < 50.0
        assert comp["sigma"].value > 0.5

    def test_remove_component(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_remove_component(session, plot, {"name": "Gaussian"})
        assert _messages_of(window, "fit_state")[-1]["components"] == []

    def test_set_param_updates_the_model(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_set_param(session, plot, {"component": "Gaussian",
                                      "parameter": "centre", "value": 25.0})
        assert tree._fit_wizard.spec["Gaussian"]["centre"].value == 25.0

    def test_set_param_can_fix_a_parameter(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_set_param(session, plot, {"component": "Gaussian",
                                      "parameter": "sigma", "free": False})
        assert tree._fit_wizard.spec["Gaussian"]["sigma"].free is False

    def test_a_bad_edit_does_not_kill_the_wizard(self, window, fitted):
        """The caret rebuilds from fit_state, so a rejected edit must leave the
        backend's model intact rather than half-applied."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        before = tree._fit_wizard.spec["Gaussian"]["centre"].value
        fit_set_param(session, plot, {"component": "NoSuch",
                                      "parameter": "centre", "value": 1.0})
        fit_set_param(session, plot, {"component": "Gaussian",
                                      "parameter": "centre", "value": "abc"})
        assert tree._fit_wizard.spec["Gaussian"]["centre"].value == before
        assert not tree._fit_wizard._closed

    def test_unknown_component_is_reported_not_added(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Flurbulator"})
        assert len(tree._fit_wizard.spec) == 0
        assert _messages_of(window, "error")


class TestRun:
    def test_run_without_components_is_refused(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_run(session, plot, {})
        assert any("component" in (m.get("text") or "").lower()
                   for m in _messages_of(window, "error"))

    def test_run_fits_every_position(self, window, fitted):
        session, plot, tree, amp = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_set_param(session, plot, {"component": "Gaussian",
                                      "parameter": "centre", "value": 25.0})
        fit_set_param(session, plot, {"component": "Gaussian",
                                      "parameter": "sigma", "value": 3.0})

        wiz = tree._fit_wizard
        # Call the compute inline rather than through the worker: the marshal
        # is covered by test_lifecycle, and this test is about the fit.
        from spyde.fitting.engine import fit_batched
        wiz.result = fit_batched(wiz.spec, wiz.signal.data, wiz.axis(),
                                 device="cpu", max_iter=80)
        assert wiz.result.values.shape[0] == 20
        assert wiz.result.convergence_rate > 0.5


class TestCommit:
    def test_commit_without_a_fit_is_refused(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_commit(session, plot, {})
        assert any("fit something" in (m.get("text") or "").lower()
                   for m in _messages_of(window, "error"))

    def test_commit_makes_one_tree_with_a_view_per_component(self, window, fitted):
        """#58 — the maps ride commit_result_tree, which already gives the
        strain-style toggle. No new display code."""
        session, plot, tree, amp = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        fit_set_param(session, plot, {"component": "Gaussian",
                                      "parameter": "centre", "value": 25.0})
        fit_set_param(session, plot, {"component": "Gaussian",
                                      "parameter": "sigma", "value": 3.0})
        wiz = tree._fit_wizard
        from spyde.fitting.engine import fit_batched
        wiz.result = fit_batched(wiz.spec, wiz.signal.data, wiz.axis(),
                                 device="cpu", max_iter=80)
        # The maps come from the per-position STORE now, so a result that was
        # never recorded there has nothing to commit — same as in the app,
        # where `fit_run` records before it shows anything.
        wiz.record_run(wiz.result)

        before = len(window["signal_trees"])
        fit_commit(session, plot, {})
        assert len(window["signal_trees"]) == before + 1, \
            "Keep these maps must make a tree of its own, separate from the " \
            "live window the caret refreshes"


class TestComponentAreaMaps:
    def test_area_tracks_the_amplitude(self, fitted):
        """The map has to MEAN something: a bigger gaussian must give a bigger
        area, scored against the amplitudes the data was built from."""
        session, plot, tree, amp = fitted
        from spyde.fitting.engine import fit_batched
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        wiz.spec["Gaussian"]["centre"].value = 25.0
        wiz.spec["Gaussian"]["sigma"].value = 3.0
        res = fit_batched(wiz.spec, wiz.signal.data, wiz.axis(), device="cpu",
                          max_iter=80)
        maps = component_area_maps(wiz.spec, res, wiz.axis(), amp.shape)
        assert set(maps) == {"Offset", "Gaussian"}
        r = np.corrcoef(maps["Gaussian"].ravel(), amp.ravel())[0, 1]
        assert r > 0.99, f"component area does not track amplitude (r={r:.3f})"

    def test_one_map_per_component_shaped_to_the_scan(self, fitted):
        session, plot, tree, amp = fitted
        from spyde.fitting.engine import fit_batched
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        res = fit_batched(wiz.spec, wiz.signal.data, wiz.axis(), device="cpu",
                          max_iter=20)
        maps = component_area_maps(wiz.spec, res, wiz.axis(), amp.shape)
        assert maps["Offset"].shape == amp.shape


class TestCatalogue:
    def test_every_offered_component_previews(self):
        """A palette entry that fails to sample would render as a blank button
        — worse than not offering it."""
        x = np.linspace(200.0, 800.0, 256)
        got = {c["kind"] for c in component_catalogue(x)}
        assert got == {k for k, _ in CATALOGUE}

    def test_previews_are_normalised_and_finite(self):
        """The sparkline is about SHAPE; an un-normalised power law would
        render as a spike beside a flat gaussian."""
        for c in component_catalogue(np.linspace(200.0, 800.0, 256)):
            p = np.asarray(c["preview"], float)
            assert np.isfinite(p).all(), c["kind"]
            assert p.min() >= -1e-9 and p.max() <= 1.0 + 1e-9, c["kind"]

    def test_peak_shapes_are_actually_peaks(self):
        """Seeding must put a peak IN the axis range — the real failure mode is
        a palette where every peak previews as a flat line."""
        cat = {c["kind"]: np.asarray(c["preview"], float)
               for c in component_catalogue(np.linspace(200.0, 800.0, 256))}
        for kind in ("Gaussian", "Lorentzian", "GaussianHF"):
            p = cat[kind]
            assert p.max() - p.min() > 0.5, f"{kind} previews flat"
            peak = int(np.argmax(p))
            assert 5 < peak < len(p) - 5, f"{kind} peaks at the edge"


class TestToolbarGating:
    def test_fit_is_offered_on_1d_plots_only(self):
        from spyde import TOOLBAR_ACTIONS
        meta = TOOLBAR_ACTIONS["functions"]["Fit"]
        assert meta["plot_dim"] == [1]
        assert meta["navigation"] is False

    def test_every_staged_handler_is_registered(self):
        from spyde.actions import registry
        for stage in ("open", "close", "add_component", "remove_component",
                      "set_param", "tune", "run", "commit"):
            assert registry.resolve_staged(f"fit_{stage}") is not None, stage

    def test_the_parameter_schema_resolves(self):
        """Three-host parity: the caret, a notebook form and the docs all
        resolve the schema through the registry."""
        from spyde.actions import registry
        schema = registry.wizard_parameters("fit")
        assert set(schema) == {"max_iter", "seeded", "weighting"}


class TestFitCurrentSpectrum:
    """The "Fit spectrum" button (#57 workflow).

    Building a model is a loop — place, look, nudge. Fitting the whole scan to
    check one guess is the wrong unit of work, so this fits only what is on
    screen and writes the answer back into the model.
    """

    def test_fits_only_the_displayed_spectrum(self, window, fitted):
        from spyde.actions.fit_action import fit_current
        session, plot, tree, amp = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        wiz.spec["Gaussian"]["centre"].value = 25.0
        wiz.spec["Gaussian"]["sigma"].value = 3.0

        fit_current(session, plot, {})
        # The OFFSET is the easy check: the data sits on a constant 5.0.
        assert wiz.spec["Offset"]["offset"].value == pytest.approx(5.0, abs=0.5)

    def test_writes_the_result_back_into_the_model(self, window, fitted):
        """So the next nudge starts from a fitted position, and the handles
        move to it — the difference between a preview and a workflow step."""
        from spyde.actions.fit_action import fit_current
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        before = tree._fit_wizard.spec["Offset"]["offset"].value
        fit_current(session, plot, {})
        assert tree._fit_wizard.spec["Offset"]["offset"].value != before

    def test_does_not_produce_a_scan_result(self, window, fitted):
        """One spectrum is not a map. Offering Commit after it would export a
        component map built from a single pixel repeated everywhere."""
        from spyde.actions.fit_action import fit_current
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        fit_current(session, plot, {})
        assert tree._fit_wizard.result is None
        assert _messages_of(window, "fit_state")[-1]["fitted"] is False

    def test_refuses_with_no_components(self, window, fitted):
        from spyde.actions.fit_action import fit_current
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_current(session, plot, {})
        assert any("component" in (m.get("text") or "").lower()
                   for m in _messages_of(window, "error"))

    def test_reports_whether_it_converged(self, window, fitted):
        from spyde.actions.fit_action import fit_current
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        fit_current(session, plot, {})
        assert "converge" in (_messages_of(window, "fit_state")[-1]["status"] or "")


class TestParameterEditsMoveTheHandles:
    """A typed value and a dragged handle must agree — both directions.

    Handles are MOVED in place rather than rebuilt: rebuilding on every
    keystroke destroys and recreates every widget several times a second, which
    makes them flicker and can pull one out from under the cursor.
    """

    def test_editing_a_parameter_moves_its_handle(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard

        from spyde.actions.fit_action import _DRAG
        moved = {}

        class _FakeWidget:
            id = "w"

            def set(self, **kw):
                moved.update(kw)

        wiz._widgets = {"Gaussian": {"point": _FakeWidget(),
                                     "info": _DRAG["Gaussian"]}}
        fit_set_param(session, plot, {"component": "Gaussian",
                                      "parameter": "centre", "value": 41.0})
        assert moved.get("x") == pytest.approx(41.0)

    def test_a_parameter_edit_does_not_rebuild_the_handles(self, window, fitted):
        """Rebuilding is for a changed component LIST, not for a keystroke.

        Rebuilding several times a second while typing makes the handles
        flicker and can pull one out from under the cursor.
        """
        from spyde.actions.fit_action import _DRAG
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard

        class _FakeWidget:
            id = "w"

            def set(self, **kw):
                pass

        sentinel = _FakeWidget()
        wiz._widgets = {"Gaussian": {"point": sentinel,
                                     "info": _DRAG["Gaussian"]}}
        fit_set_param(session, plot, {"component": "Gaussian",
                                      "parameter": "centre", "value": 30.0})
        assert wiz._widgets["Gaussian"]["point"] is sentinel, \
            "handles were torn down and rebuilt by a value edit"


class TestFitsWhatIsOnScreen:
    """"Fit spectrum" must fit the spectrum being DISPLAYED.

    The curves are evaluated on the frame the navigator read, and hand that
    frame back with every value, so the caret fits the array the window is
    showing rather than reconstructing one. Reconstructing it from
    `signal.data` plus a navigator index failed in the worst way available: it
    fell through to the mean over navigation, so the fit converged happily
    against a spectrum nobody was looking at and the drawn model came out at
    about half the data's height with "converged" beside it.
    """

    def test_the_spectrum_is_the_frame_the_curves_were_drawn_on(self, window,
                                                                fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        wiz = tree._fit_wizard
        drawn = np.linspace(1.0, 2.0, len(wiz.axis()))
        _navigate(wiz, (1, 2), spectrum=drawn)
        np.testing.assert_allclose(wiz.spectrum, drawn)

    def test_it_is_never_the_navigation_mean(self, window, fitted):
        """The specific failure: a spectrum reconstructed from the signal fell
        through to the mean over navigation whenever the index was not where it
        was expected."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        assert _wait_for(lambda: wiz.spectrum is not None), \
            "the curves were never drawn on a spectrum"
        nav_mean = np.asarray(wiz.signal.data, float).reshape(
            -1, len(wiz.axis())).mean(0)
        assert not np.allclose(wiz.spectrum, nav_mean), \
            "the caret is holding the navigation mean, not a position"
        row = np.asarray(wiz.signal.data, float).reshape(-1, len(wiz.axis()))
        assert any(np.allclose(wiz.spectrum, one) for one in row), \
            "the caret is holding something that is not a spectrum of this scan"

    def test_a_real_navigator_move_reaches_the_caret(self, window, fitted):
        """Driven through the navigator selector, the way a drag does it.

        The caret's position IS the index the frame read prepared, and its
        spectrum is the frame that read produced, not a second reading of the
        selector that could resolve the position differently. That is what
        makes the store's key and the display agree by construction."""
        from spyde.drawing.update_functions import _prepare_nav_indices

        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        assert _wait_for(lambda: wiz.position is not None)

        manager = tree.navigator_plot_manager
        selectors = [s for sels in manager.navigation_selectors.values()
                     for s in sels]
        inner = getattr(selectors[0], "selector", selectors[0])
        indices = np.array([[3, 2]])
        inner.get_selected_indices = lambda: indices
        inner._run_update(force=True)

        signal = plot.plot_state.current_signal
        prepared = tuple(int(v) for v in _prepare_nav_indices(
            signal, indices, integrating=False))
        assert _wait_for(lambda: wiz.position == prepared), wiz.position
        np.testing.assert_allclose(
            wiz.spectrum, np.asarray(wiz.signal.data, float)[prepared])

    def test_fit_current_matches_the_displayed_pixel(self, window, fitted):
        """End to end: the fitted amplitude must track the pixel on screen, not
        an average of the scan."""
        from spyde.actions.fit_action import fit_current
        session, plot, tree, amp = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        wiz.spec["Gaussian"]["centre"].value = 25.0
        wiz.spec["Gaussian"]["sigma"].value = 3.0

        # The BRIGHTEST pixel — its amplitude is well above the scan mean, so a
        # fit against the mean cannot pass this.
        iy, ix = np.unravel_index(int(np.argmax(amp)), amp.shape)
        _navigate(wiz, (iy, ix))
        fit_current(session, plot, {})
        assert wiz.spec["Gaussian"]["A"].value == pytest.approx(
            float(amp[iy, ix]), rel=0.05)

    def test_fit_current_refuses_before_a_spectrum_is_drawn(self, window,
                                                            fitted):
        """Better a refusal than a fit against a spectrum nobody chose.

        Nothing drawn means BOTH: no delivery from the curves, and no frame on
        the plot either. A window that is displaying a spectrum has one the
        user chose, whether or not the overlay has run yet."""
        from spyde.actions.fit_action import fit_current
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        wiz.spectrum = None
        plot.current_data = None
        fit_current(session, plot, {})
        assert any("spectrum" in (m.get("text") or "").lower()
                   for m in _messages_of(window, "error"))


class TestAComponentIsPlacedBeforeTheCurvesHaveRun:
    """Adding a component must not wait on the curves overlay.

    The overlay is evaluated only when the navigator runs, and opening the
    caret does not run it - so the caret's own record of the spectrum is None
    until something moves. A component placed against nothing arrives at the
    catalogue's default amplitude, which against counts of 1e5 draws as a flat
    line on the axis and reads as "the model does nothing".
    """

    def test_a_background_is_seeded_with_no_delivery(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        wiz = tree._fit_wizard
        wiz.spectrum = None                    # nothing has been delivered
        fit_add_component(session, plot, {"kind": "PowerLaw"})
        assert wiz.spec["PowerLaw"]["A"].value > 1.0

    def test_a_peak_is_scaled_with_no_delivery(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        wiz = tree._fit_wizard
        wiz.spectrum = None
        fit_add_component(session, plot, {"kind": "Gaussian"})
        assert wiz.spec["Gaussian"]["A"].value > 1.0

    def test_nothing_painted_either_still_places_the_component(self, window,
                                                               fitted):
        """The window has not drawn its first frame yet. Placement falls back
        to the first navigation position rather than leaving the component at
        its default."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        wiz = tree._fit_wizard
        wiz.spectrum = None
        plot.current_data = None
        fit_add_component(session, plot, {"kind": "Offset"})
        assert wiz.spec["Offset"]["offset"].value != pytest.approx(0.0)


def _navigate(wiz, index, spectrum=None):
    """Stand in for one delivery of the curves overlay.

    The caret learns where the navigator is, and what spectrum the curves were
    drawn against, from the overlay's own value: it is the only thing that has
    read that position. This is that value, without a navigator to produce it.

    The session is settled first, and the painter drained, because a real
    delivery still in flight would land after this one and overwrite it.
    """
    from spyde.tests.migrated._async import quiesce
    quiesce(wiz.session)
    _wait_for(lambda: not wiz.plot._pending_overlay_values, timeout=5.0)
    index = tuple(int(v) for v in index)
    if spectrum is None:
        spectrum = np.asarray(wiz.signal.data, float)[index]
    row = wiz.store.get(index) if wiz.store is not None else None
    arrived = index != wiz.position
    _deliver(wiz, {"components": [], "position": index, "spectrum": spectrum,
                   "recall": row if (row is not None and arrived) else None,
                   "status": None})


def _deliver(wiz, value):
    """Hand a value to the caret and wait for what it marshals to the main
    thread, which is where the model write and the state message happen."""
    from spyde.tests.migrated._async import drain_loop
    wiz._drew(value)
    drain_loop(wiz.session)


class TestPerPositionMemory:
    """Each navigator position remembers its own fit.

    Scrubbing back to a pixel should show what was found THERE, not whatever
    the last pixel left in the model.
    """

    def test_the_position_is_where_the_curves_were_drawn(self, window, fitted):
        """The caret does not go looking for the navigator: the curves are
        evaluated at a position and hand it back, so the caret's idea of where
        it is and the drawing on screen cannot disagree."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        wiz = tree._fit_wizard
        _navigate(wiz, (2, 3))
        assert wiz.position == (2, 3)
        np.testing.assert_allclose(
            wiz.spectrum, np.asarray(wiz.signal.data, float)[2, 3])

    def test_no_position_means_nothing_is_stored(self, window, fitted):
        """Before the curves have been drawn anywhere there is no position,
        and `remember` then stores nothing rather than inventing a key that
        would collide with every other position that also had none."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        wiz = tree._fit_wizard
        assert wiz.position is None
        wiz.remember([1.0])
        assert tree.fit_store.coverage()[0] == 0

    def test_a_real_session_draws_the_curves_at_a_position(self, window, fitted):
        """Against the REAL navigator, not just the stand-in: opening the caret
        attaches the curves, and the navigator's own position is what they are
        evaluated at."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        assert _wait_for(lambda: wiz.position is not None), \
            "the curves were never drawn at a navigator position"
        assert wiz.spectrum is not None
        assert len(wiz.spectrum) == len(wiz.axis())

    def test_remembers_and_recalls_per_position(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard

        _navigate(wiz, (0, 0))
        wiz.remember([11.0])
        _navigate(wiz, (1, 1))
        wiz.remember([22.0])

        _navigate(wiz, (0, 0))
        assert wiz.recall() is True
        assert wiz.spec["Offset"]["offset"].value == pytest.approx(11.0)
        _navigate(wiz, (1, 1))
        assert wiz.recall() is True
        assert wiz.spec["Offset"]["offset"].value == pytest.approx(22.0)

    def test_an_unvisited_position_recalls_nothing(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        _navigate(wiz, (0, 0))
        wiz.remember([11.0])
        _navigate(wiz, (3, 3))
        assert wiz.recall() is False

    def test_changing_the_model_clears_the_store(self, window, fitted):
        """Stored vectors are POSITIONAL. After an add or remove they would be
        reinterpreted against the wrong parameters — a stored sigma arriving as
        an amplitude — and nothing would look obviously wrong."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        _navigate(wiz, (0, 0))
        wiz.remember([11.0])
        assert tree.fit_store.coverage()[0] == 1

        fit_add_component(session, plot, {"kind": "Gaussian"})
        assert tree.fit_store.coverage()[0] == 0, \
            "stale positional vectors survived a model change"

    def test_a_wrong_length_vector_is_refused(self, window, fitted):
        """Belt and braces for the same hazard."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        _navigate(wiz, (0, 0))
        assert tree.fit_store.put((0, 0), np.array([1.0, 2.0, 3.0])) is False
        assert wiz.recall() is False

    def test_the_store_survives_close_and_reopen(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        _navigate(tree._fit_wizard, (0, 0))
        tree._fit_wizard.remember([7.0])
        fit_close(session, plot, {})
        fit_open(session, plot, {})
        _navigate(tree._fit_wizard, (0, 0))
        assert tree._fit_wizard.recall() is True


class _QueueingSession:
    """A session whose ``_dispatch_to_main`` queues instead of running, and
    records the thread each hand-off came from."""

    def __init__(self, real):
        self._real = real
        self.queued = []
        self.dispatched_from = []

    def _dispatch_to_main(self, fn):
        self.dispatched_from.append(threading.current_thread().name)
        self.queued.append(fn)

    def drain(self):
        while self.queued:
            self.queued.pop(0)()

    def __getattr__(self, name):
        return getattr(self._real, name)


class TestTheDeliveryIsMarshalled:
    """A value callback runs on the painter thread, which may not write the
    model or send a message.

    The model is edited by every handler on the main thread and read by the
    curves on the navigator's, so a third writer is a race however small; and
    a message must leave from the main thread. `_drew` rebinds its own record
    of the position and hands the rest over.
    """

    def _wizard(self, session, plot, tree):
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        # Take the live curves off the tree: these tests hand `_drew` one
        # delivery and then read what it left behind, and a real delivery from
        # the navigator lands on the same fields.
        if wiz._curves is not None:
            tree.remove_overlay(wiz._curves)
            wiz._curves = None
        wiz.session = _QueueingSession(session)
        return wiz

    def _delivery(self, wiz, index, recall):
        return {"components": [], "position": tuple(index),
                "spectrum": np.asarray(wiz.signal.data, float)[tuple(index)],
                "recall": recall, "status": None}

    def test_the_model_write_and_the_state_leave_the_painter(self, window,
                                                             fitted):
        session, plot, tree, _ = fitted
        wiz = self._wizard(session, plot, tree)
        before = wiz.spec["Offset"]["offset"].value

        emitted_on = []
        real_emit = wiz.emit_state
        wiz.emit_state = lambda status=None: (
            emitted_on.append(threading.current_thread().name),
            real_emit(status))

        delivery = self._delivery(wiz, (1, 2), [42.0])
        painter = threading.Thread(target=lambda: wiz._drew(delivery),
                                   name="nav-paint")
        painter.start()
        painter.join(5.0)

        # The painter recorded where the drawing is and handed the rest over.
        assert wiz.position == (1, 2)
        assert wiz.spec["Offset"]["offset"].value == before, \
            "the model was written from the painter thread"
        assert emitted_on == [], "the state was emitted from the painter thread"
        assert wiz.session.dispatched_from == ["nav-paint"]

        wiz.session.drain()
        assert wiz.spec["Offset"]["offset"].value == pytest.approx(42.0)
        assert emitted_on == [threading.current_thread().name]

    def test_deliveries_apply_in_the_order_they_were_handed_over(self, window,
                                                                 fitted):
        """Dispatch order is the whole ordering guarantee: a value landing
        while a drag is in flight is applied after the edit that preceded it,
        never on top of a half-written model."""
        session, plot, tree, _ = fitted
        wiz = self._wizard(session, plot, tree)

        wiz._drew(self._delivery(wiz, (0, 0), [11.0]))
        wiz._on_widget_drag("Offset", "anchor:0", {"x": 25.0, "y": 33.0})
        dragged = wiz.spec["Offset"]["offset"].value
        wiz._drew(self._delivery(wiz, (1, 1), [22.0]))

        assert wiz.spec["Offset"]["offset"].value == dragged, \
            "a queued delivery wrote the model before the drag it followed"
        wiz.session.drain()
        assert wiz.spec["Offset"]["offset"].value == pytest.approx(22.0)


class TestTheStoreIndexesOneWay:
    """A position becomes a row in exactly one place.

    `FitStore._key` answers "which position is this" and `flat_index` answers
    "which row of a whole-scan result is it", and they were derived
    separately, one reading the indices as given and the other reversing them.
    On a square scan both look right and every position quietly shows its
    transpose's fit.
    """

    def test_the_row_and_the_key_agree(self, window, fitted):
        _session, _plot, tree, _ = fitted
        from spyde.fitting.store import FitStore
        from spyde.fitting import ModelSpec
        from spyde.actions.fit_action import new_component_spec

        spec = ModelSpec()
        spec.append(new_component_spec("Offset"))
        store = FitStore(spec, tree.root)
        ny, nx = store.nav_shape
        values = np.arange(ny * nx, dtype=float).reshape(-1, 1)
        store.put_all(values)
        for iy in range(ny):
            for ix in range(nx):
                row = store.flat_index((iy, ix))
                assert np.array_equal(store.get((iy, ix)), values[row])

    def test_a_position_written_here_is_read_back_by_the_curves(self, window,
                                                                fitted):
        """Write at (iy, ix) and the curves at that position draw that row."""
        from spyde.actions.fit_action import FitStoreRows
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        tree.fit_store.put((2, 3), [77.0])

        rows = FitStoreRows(tree)
        np.testing.assert_allclose(rows.at(2, 3), [77.0])
        assert rows.at(3, 2) is None

        value = _draw_curves(wiz, (2, 3))
        assert value["recall"] is not None
        np.testing.assert_allclose(value["recall"], [77.0])
        # …and the curve drawn is that row's, not the model's current value.
        _x, y = value["components"][0]["data"]
        np.testing.assert_allclose(y, np.full(len(wiz.axis()), 77.0))


def _draw_curves(wiz, index, adaptive=False, spectrum=None):
    """Evaluate the curves node at ``index``, the way the navigator does."""
    from spyde.actions.fit_action import FitStoreRows, model_curves
    if spectrum is None:
        spectrum = np.asarray(wiz.signal.data, float)[tuple(index)]
    return model_curves(
        spectrum, values=FitStoreRows(wiz.tree).at(*index),
        position=tuple(index), caret=wiz, x=wiz.axis(),
        colors=wiz._COMP_COLORS, adaptive=adaptive, max_iter=120)


class TestAdaptiveFit:
    def test_arriving_on_a_fitted_position_shows_its_fit(self, window, fitted):
        """A stored answer wins over a fresh fit — same computation, already
        done, and re-running it could land somewhere slightly different."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        _navigate(wiz, (1, 1))
        tree.fit_store.put((0, 0), [42.0])
        wiz.spec["Offset"]["offset"].value = 0.0

        value = _draw_curves(wiz, (0, 0), adaptive=True)
        np.testing.assert_allclose(value["recall"], [42.0])
        _deliver(wiz, value)
        assert wiz.spec["Offset"]["offset"].value == pytest.approx(42.0)

    def test_adaptive_off_leaves_the_model_alone(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        before = wiz.spec["Offset"]["offset"].value
        value = _draw_curves(wiz, (3, 3), adaptive=False)
        _deliver(wiz, value)
        assert wiz.spec["Offset"]["offset"].value == before
        assert tree.fit_store.is_set((3, 3)) is False
        # The model as it stands is still what is drawn against the spectrum.
        assert len(value["components"]) == 2

    def test_adaptive_on_fits_an_unvisited_position(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        wiz.spec["Offset"]["offset"].value = 0.0

        value = _draw_curves(wiz, (0, 0), adaptive=True)
        assert tree.fit_store.is_set((0, 0)), "an adaptive fit was not remembered"
        # The data sits on a constant 5.0.
        assert float(tree.fit_store.get((0, 0))[0]) == pytest.approx(5.0, abs=0.5)
        _x, y = value["components"][0]["data"]
        assert float(np.mean(y)) == pytest.approx(5.0, abs=0.5)

    def test_a_second_visit_does_not_fit_again(self, window, fitted):
        """The store is the memory: the fit runs once per position, however
        many times the navigator comes back to it."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard

        fits = []
        real = fit_action.fit_one_spectrum

        def counting(*args, **kwargs):
            fits.append(1)
            return real(*args, **kwargs)

        fit_action.fit_one_spectrum = counting
        try:
            _deliver(wiz, _draw_curves(wiz, (0, 0), adaptive=True))
            assert len(fits) == 1
            _deliver(wiz, _draw_curves(wiz, (0, 0), adaptive=True))
            assert len(fits) == 1, "the position was fitted a second time"
        finally:
            fit_action.fit_one_spectrum = real

    def test_every_delivery_sends_the_state(self, window, fitted):
        """The caret rebuilds itself from `fit_state`, so a delivery that drew
        nothing must still say so: a silent one leaves the numbers showing the
        previous position's answers."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        wiz = tree._fit_wizard

        # 1. no components at all
        n = len(_messages_of(window, "fit_state"))
        _deliver(wiz, _draw_curves(wiz, (3, 3)))
        assert len(_messages_of(window, "fit_state")) > n, "no model: silent"

        # 2. a model, but nothing stored here
        fit_add_component(session, plot, {"kind": "Offset"})
        n = len(_messages_of(window, "fit_state"))
        _deliver(wiz, _draw_curves(wiz, (3, 3)))
        assert len(_messages_of(window, "fit_state")) > n, "nothing stored: silent"

        # 3. a stored fit to show
        tree.fit_store.put((0, 0), wiz.spec.flat_values(), chisq=1.0)
        n = len(_messages_of(window, "fit_state"))
        _deliver(wiz, _draw_curves(wiz, (0, 0)))
        assert len(_messages_of(window, "fit_state")) > n, "a stored fit: silent"

    def test_drawing_with_no_model_draws_no_curves(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        value = _draw_curves(tree._fit_wizard, (0, 0), adaptive=True)
        assert value["components"] == []

    def test_the_toggle_moves_the_curves_off_the_navigator_thread(self, window,
                                                                  fitted):
        """An adaptive move runs a fit, which cannot happen on the thread the
        navigator reads on."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        wiz = tree._fit_wizard
        assert wiz._curves.expensive is False
        from spyde.actions.fit_action import fit_tune
        fit_tune(session, plot, {"adaptive": True})
        assert wiz.adaptive is True
        assert wiz._curves.expensive is True
        fit_tune(session, plot, {"adaptive": False})
        assert wiz._curves.expensive is False

class TestDragSmoothness:
    """A pointer_move must do LESS work than a pointer_up.

    Every move crossing the IPC boundary to re-send the whole model is what
    made dragging feel like it was catching. A move redraws the curve; the
    state message and the partner handle wait for the release.
    """

    def test_a_live_move_does_not_emit_state(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        before = len(_messages_of(window, "fit_state"))
        wiz._on_widget_drag("Gaussian", "point", {"x": 30.0}, live=True)
        assert len(_messages_of(window, "fit_state")) == before

    def test_the_release_emits_state(self, window, fitted):
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        before = len(_messages_of(window, "fit_state"))
        wiz._on_widget_drag("Gaussian", "point", {"x": 30.0}, live=False)
        assert len(_messages_of(window, "fit_state")) > before

    def test_a_live_move_still_updates_the_model(self, window, fitted):
        """Cheaper, not inert — the curve must still follow the cursor."""
        session, plot, tree, _ = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Gaussian"})
        wiz = tree._fit_wizard
        wiz._on_widget_drag("Gaussian", "point", {"x": 33.0}, live=True)
        assert wiz.spec["Gaussian"]["centre"].value == pytest.approx(33.0)


def _lazy_spectrum_image(ny=6, nx=6, nc=64, chunk=3):
    """A lazy spectrum image in navigation chunks, so the curves are evaluated
    through the same reader chain the spectrum itself is read through."""
    x = np.linspace(0.0, 50.0, nc)
    data = np.empty((ny, nx, nc))
    for iy in range(ny):
        for ix in range(nx):
            data[iy, ix] = 5.0 + (10.0 + iy + ix) * np.exp(
                -((x - 25.0) ** 2) / 18.0)
    signal = hs.signals.Signal1D(data).as_lazy()
    signal.data = signal.data.rechunk((chunk, chunk, -1))
    axis = signal.axes_manager.signal_axes[0]
    axis.offset, axis.scale = float(x[0]), float(x[1] - x[0])
    signal.metadata.General.title = "lazy fit test"
    return signal


class TestTheCurvesAreAnOverlay:
    """The curves are a child of the spectrum node, read where the spectrum is
    read and drawn where the spectrum is drawn.

    Everything here runs on a LAZY, chunked signal, so the reader chain and the
    caches are the ones the app uses rather than a numpy index.
    """

    def _session(self):
        from spyde.backend.session import Session
        from spyde.tests.migrated.conftest import _settle
        session = Session(n_workers=1, threads_per_worker=1)
        session._add_signal(_lazy_spectrum_image())
        _settle(session)
        plot = [p for p in session._plots if not p.is_navigator][0]
        return session, plot

    def _selectors(self, tree):
        manager = tree.navigator_plot_manager
        return [s for sels in manager.navigation_selectors.values() for s in sels]

    def _move(self, tree, indices, integrating=False):
        inner = getattr(self._selectors(tree)[0], "selector",
                        self._selectors(tree)[0])
        inner.get_selected_indices = lambda: np.asarray(indices)
        inner.is_integrating = integrating
        inner._run_update(force=True)

    def test_the_curves_evaluate_through_the_plots_reader(self):
        from spyde.array_cache import reader_for_overlay
        from spyde.array_cache.readers.recipe import RecipeReader

        session, plot = self._session()
        try:
            tree = plot.signal_tree
            fit_open(session, plot, {})
            fit_add_component(session, plot, {"kind": "Offset"})
            wiz = tree._fit_wizard

            reader = reader_for_overlay(plot, wiz._curves)
            assert isinstance(reader, RecipeReader)
            value = reader.read_frame((2, 3))
            assert value["position"] == (2, 3)
            # The spectrum it drew on is the one the frame read produces.
            np.testing.assert_allclose(
                value["spectrum"],
                np.asarray(wiz.signal.data[2, 3].compute(), float))
            # One line per component, then the dashed sum.
            assert len(value["components"]) == 2
            assert value["components"][-1]["linestyle"] == "dashed"
        finally:
            session.shutdown()

    def test_an_unfitted_position_says_so(self, monkeypatch):
        """No row stored here: the model as it stands is drawn against this
        spectrum, and the state says the position has not been fitted."""
        session, plot = self._session()
        try:
            tree = plot.signal_tree
            fit_open(session, plot, {})
            fit_add_component(session, plot, {"kind": "Offset"})
            wiz = tree._fit_wizard
            wiz.spec["Offset"]["offset"].value = 3.0

            captured = []
            monkeypatch.setattr(fit_action.ipc, "emit", captured.append)
            self._move(tree, [[1, 2]])
            assert _wait_for(
                lambda: [m for m in captured if m.get("type") == "fit_state"])
            state = [m for m in captured if m.get("type") == "fit_state"][-1]
            assert state["position_fitted"] is False
            assert state["fitted_count"] == 0
            # The model is still drawn against the new spectrum: one line per
            # component and the dashed sum.
            drawn = plot._overlay_groups[(id(wiz._curves), "components")]
            assert len(drawn) == 2
        finally:
            session.shutdown()

    def test_adaptive_fits_a_position_once(self):
        session, plot = self._session()
        try:
            tree = plot.signal_tree
            fit_open(session, plot, {})
            fit_add_component(session, plot, {"kind": "Offset"})
            wiz = tree._fit_wizard
            wiz.set_adaptive(True)
            # Opening the caret already drew the curves at the navigator's
            # resting position, and with adaptive on that fitted it. Count only
            # what the moves below do.
            assert _wait_for(lambda: wiz.position is not None)

            fits = []
            real = fit_action.fit_one_spectrum

            def counting(*args, **kwargs):
                fits.append(1)
                return real(*args, **kwargs)

            fit_action.fit_one_spectrum = counting
            try:
                self._move(tree, [[2, 1]])
                assert _wait_for(lambda: wiz.position == (2, 1)), wiz.position
                assert _wait_for(lambda: len(fits) == 1), fits
                assert tree.fit_store.is_set((2, 1))

                self._move(tree, [[4, 4]])
                assert _wait_for(lambda: wiz.position == (4, 4)), wiz.position
                # Back to a position the store already has an answer for.
                self._move(tree, [[2, 1]])
                assert _wait_for(lambda: wiz.position == (2, 1)), wiz.position
                time.sleep(0.4)
                assert len(fits) == 2, \
                    f"a stored position was fitted again ({len(fits)} fits)"
            finally:
                fit_action.fit_one_spectrum = real
        finally:
            session.shutdown()

    def test_a_region_leaves_the_curves_at_its_centre(self):
        """A model is one spectrum's, so the curves follow the centre of an
        integrating region rather than trying to be the region's."""
        from spyde.drawing.update_functions import _prepare_nav_indices

        session, plot = self._session()
        try:
            tree = plot.signal_tree
            fit_open(session, plot, {})
            fit_add_component(session, plot, {"kind": "Offset"})
            wiz = tree._fit_wizard

            region = np.array([[ix, iy] for iy in (1, 2) for ix in (2, 3)])
            self._move(tree, region, integrating=True)
            signal = plot.plot_state.current_signal
            centre = tuple(int(v) for v in _prepare_nav_indices(
                signal, region, integrating=False))
            assert _wait_for(lambda: wiz.position == centre), wiz.position
            assert wiz._curves.follows_region is False
        finally:
            session.shutdown()

    def test_the_value_is_delivered_on_the_painter_thread(self):
        session, plot = self._session()
        try:
            tree = plot.signal_tree
            fit_open(session, plot, {})
            fit_add_component(session, plot, {"kind": "Offset"})
            wiz = tree._fit_wizard

            threads = []
            delivered = wiz._drew
            wiz._curves.on_value = lambda value: (
                threads.append(threading.current_thread().name),
                delivered(value))

            self._move(tree, [[3, 3]])
            assert _wait_for(lambda: threads), "the value was never delivered"
            assert set(threads) == {"nav-paint"}, threads
        finally:
            session.shutdown()


class TestTheFitFollowsTheDisplayedNode:
    """Remove Background, then Fit: the caret drew its curves on the displayed
    node but fitted the root, background and all; and with the caret open
    across the switch, its stored fits described the node it had left."""

    @staticmethod
    def _remove_background(session, plot):
        from spyde.actions.background_action import bg_apply, bg_close, bg_open
        from spyde.tests.migrated._async import call_on_loop, quiesce

        call_on_loop(session, lambda: bg_open(session, plot, {}))
        assert quiesce(session)
        call_on_loop(session, lambda: bg_apply(session, plot, {}))
        assert quiesce(session)
        call_on_loop(session, lambda: bg_close(session, plot, {}))

    def test_the_fit_caret_fits_the_subtracted_node(self, window, fitted):
        session, plot, tree, _amp = fitted
        self._remove_background(session, plot)
        subtracted = plot.plot_state.current_signal
        assert subtracted is not tree.root
        fit_open(session, plot, {})
        assert tree._fit_wizard.signal is subtracted

    def test_the_stored_fits_go_when_the_node_changes(self, window, fitted):
        from spyde.tests.migrated._async import call_on_loop, quiesce

        session, plot, tree, _amp = fitted
        fit_open(session, plot, {})
        fit_add_component(session, plot, {"kind": "Offset"})
        call_on_loop(session, lambda: fit_run(session, plot, {"max_iter": 10}))
        assert quiesce(session, timeout=120)
        assert tree.fit_store.coverage()[0] > 0

        self._remove_background(session, plot)
        subtracted = plot.plot_state.current_signal
        assert tree.fit_store._signal is subtracted
        assert tree.fit_store.coverage()[0] == 0, (
            "the old node's fits stayed in the store")
        assert tree.fit_result is None
