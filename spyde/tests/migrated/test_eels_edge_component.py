"""Adding ONE ``EELSCLEdge`` from the Fit caret's component picker.

The bug this pins: the picker offered nine analytic shapes and no way to reach
an EELS core-loss edge at all. ``fit_from_composition`` could build a whole
model of edges, but it REPLACES the model — so adding a single O-K edge to a
background you had already tuned was not possible.

An edge is unlike every other entry in the picker in three ways, and each one
is a test here:

* it takes a constructor argument (``EELSCLEdge("O_K")``), so it is one button
  per SUBSHELL, not one for the kind;
* it needs the beam energy, and the native failure without it is
  ``AttributeError('Acquisition_instrument')`` raised from inside exspy (the
  angles are assumed when missing);
* it only resolves once appended to a model of a real EELS signal.

Skipped wholesale without the ``eels`` extra — CI runs one job with the extras
and one without, and the code must import cleanly in both.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
exspy = pytest.importorskip("exspy", reason="needs the eels extra")

import hyperspy.api as hs

from spyde.actions.fit_action import (
    CATALOGUE,
    eels_offer,
    fit_add_component,
    fit_open,
)
from spyde.data import eels_si
from spyde.fitting import components as tcomp
from spyde.spectroscopy import edges as eels_edges


@pytest.fixture(scope="module")
def eels():
    """The bundled synthetic EELS SI — 200-800 eV, C/N/O K edges, and the
    microscope parameters already stamped on it (`spyde.data.synthetic`)."""
    return eels_si(nav=(2, 2), n_channels=512)


def _bare_eels():
    """An EELS signal over the same range with NO microscope parameters."""
    s = hs.signals.Signal1D(np.random.default_rng(0).random((2, 2, 512)))
    ax = s.axes_manager.signal_axes[0]
    ax.offset, ax.scale, ax.units = 200.0, (800.0 - 200.0) / 512, "eV"
    s.set_signal_type("EELS")
    return s


class TestSignalGating:
    def test_an_eels_signal_is_recognised(self, eels):
        assert eels_edges.is_eels(eels) is True

    def test_a_plain_signal_is_not(self):
        assert eels_edges.is_eels(hs.signals.Signal1D(np.zeros((2, 8)))) is False

    def test_declared_metadata_counts_even_without_an_EELS_class(self):
        """Without exspy there IS no EELS class — `set_signal_type("EELS")`
        writes the metadata and leaves a plain Signal1D. Reading only the class
        would hide the edge section from exactly the user who needs to be told
        to install the extra."""
        s = hs.signals.Signal1D(np.zeros((2, 8)))
        s.metadata.set_item("Signal.signal_type", "EELS")
        assert eels_edges.is_eels(s) is True

    def test_the_offer_is_empty_off_EELS(self):
        """A non-EELS signal gets no edge section at all — the picker must not
        show a control that can only produce an error."""
        offer = eels_offer(hs.signals.Signal1D(np.zeros((2, 8))))
        assert offer["eels"] is False
        assert offer["edges"] == []

    def test_the_offer_lists_edges_on_EELS(self, eels):
        offer = eels_offer(eels)
        assert offer["eels"] is True and offer["exspy"] is True
        assert offer["microscope_missing"] == []
        assert {e["subshell"] for e in offer["edges"]} >= {"C_K", "N_K", "O_K"}


def _energy_only_eels():
    """What a real acquisition often carries: the beam energy and no angles."""
    s = _bare_eels()
    s.metadata.set_item("Acquisition_instrument.TEM.beam_energy", 300.0)
    return s


class TestMicroscopeParameters:
    """Only the beam energy blocks an edge. The angles scale the cross-section
    — absolute quantification — and a user often cannot find them out, so a
    missing one is assumed for the model and never written into the dataset.
    """

    def test_the_synthetic_signal_has_them_all(self, eels):
        assert eels_edges.missing_microscope_parameters(eels) == []
        assert eels_edges.assumed_angles(eels) == []

    def test_only_the_beam_energy_is_missing(self):
        """Named, not counted: "set the beam energy" is actionable and
        `AttributeError('Acquisition_instrument')` is not."""
        assert eels_edges.missing_microscope_parameters(_bare_eels()) == [
            "beam energy"]

    def test_a_non_numeric_value_counts_as_missing(self):
        s = _bare_eels()
        s.metadata.set_item("Acquisition_instrument.TEM.beam_energy", "n/a")
        assert "beam energy" in eels_edges.missing_microscope_parameters(s)

    def test_building_an_edge_without_the_energy_raises_ours_not_exspys(self):
        with pytest.raises(eels_edges.MissingMicroscopeParameters) as e:
            eels_edges.edge_component_spec(_bare_eels(), "O_K")
        assert "beam energy" in str(e.value)
        assert e.value.missing == ["beam energy"]

    def test_the_offer_reports_the_energy_instead_of_the_edges(self):
        offer = eels_offer(_bare_eels())
        assert offer["eels"] is True
        assert offer["microscope_missing"] == ["beam energy"]

    def test_an_edge_builds_with_the_energy_alone(self):
        s = _energy_only_eels()
        assert eels_edges.missing_microscope_parameters(s) == []
        cspec = eels_edges.edge_component_spec(s, "O_K")
        assert cspec.kind == tcomp.EELS_EDGE_KIND

    def test_both_angles_are_offered_marked_when_assumed(self):
        """Both, always: a measured angle is shown too, and a field that
        vanished once typed into could not have its typo fixed."""
        s = _energy_only_eels()
        s.metadata.set_item(
            "Acquisition_instrument.TEM.Detector.EELS.collection_angle", 25.0)
        offer = eels_offer(s)
        assert offer["microscope_missing"] == []
        angles = {a["label"]: (a["value"], a["assumed"])
                  for a in offer["microscope_angles"]}
        assert angles == {"convergence angle": (0.0, True),
                          "collection angle": (25.0, False)}

    def test_a_zero_beam_energy_is_missing(self):
        s = _bare_eels()
        s.metadata.set_item("Acquisition_instrument.TEM.beam_energy", 0.0)
        assert eels_edges.missing_microscope_parameters(s) == ["beam energy"]

    @pytest.mark.parametrize("key, value", [
        ("Acquisition_instrument.TEM.beam_energy", 0.0),
        ("Acquisition_instrument.TEM.Detector.EELS.collection_angle", 0.0),
        ("Acquisition_instrument.TEM.convergence_angle", -1.0),
        ("Acquisition_instrument.TEM.convergence_angle", True),
        ("Acquisition_instrument.TEM.convergence_angle", None),
        ("Acquisition_instrument.TEM.convergence_angle", "abc"),
        ("General.title", 1.0),
    ])
    def test_a_parameter_it_cannot_take_is_refused(self, key, value):
        s = _energy_only_eels()
        before = s.metadata.as_dictionary()
        with pytest.raises(ValueError):
            eels_edges.set_microscope_parameter(s, key, value)
        assert s.metadata.as_dictionary() == before

    def test_a_parallel_beam_is_a_convergence_angle(self):
        s = _energy_only_eels()
        eels_edges.set_microscope_parameter(
            s, "Acquisition_instrument.TEM.convergence_angle", 0.0)
        assert [a["label"] for a in eels_edges.assumed_angles(s)] == [
            "collection angle"]

    def test_the_stand_in_leaves_the_signal_alone(self):
        s = _energy_only_eels()
        before = s.metadata.as_dictionary()
        stand_in = eels_edges.with_assumed_angles(s)
        assert stand_in is not s and stand_in.data is s.data
        assert eels_edges.assumed_angles(stand_in) == []
        assert s.metadata.as_dictionary() == before

    def test_the_assumed_angles_stay_out_of_the_dataset(self):
        s = _energy_only_eels()
        eels_edges.edge_component_spec(s, "O_K")
        assert len(eels_edges.assumed_angles(s)) == 2, (
            "building an edge wrote the assumed angles into the dataset")

    def test_a_measured_angle_is_not_assumed(self):
        s = _energy_only_eels()
        s.metadata.set_item(
            "Acquisition_instrument.TEM.Detector.EELS.collection_angle", 25.0)
        assert [a["label"] for a in eels_edges.assumed_angles(s)] == [
            "convergence angle"]
        assert eels_edges.with_assumed_angles(s).metadata.get_item(
            "Acquisition_instrument.TEM.Detector.EELS.collection_angle") == 25.0


class TestAvailableEdges:
    def test_every_offered_onset_is_inside_the_measured_range(self, eels):
        """An edge whose onset is off-screen has an unconstrained intensity,
        which makes every other parameter worse rather than merely wasting
        one — the same rule `prune_to_range` enforces."""
        lo, hi = 200.0, 800.0
        for e in eels_edges.available_edges(eels):
            assert lo <= e["onset"] <= hi, e

    def test_onsets_match_the_tabulated_values(self, eels):
        from spyde.data.synthetic import EELS_EDGES

        by_name = {e["subshell"]: e for e in eels_edges.available_edges(eels)}
        for subshell, onset in EELS_EDGES.items():
            assert by_name[subshell]["onset"] == pytest.approx(onset, abs=1.0)

    def test_the_composition_seeds_the_suggestions(self, eels):
        """`metadata.Sample.elements` is what Plot Control's Composition panel
        writes, so setting the composition seeds the picker with no further
        wiring."""
        s = eels.deepcopy()
        s.metadata.set_item("Sample.elements", ["O"])
        suggested = {e["subshell"] for e in eels_edges.available_edges(s)
                     if e["suggested"]}
        assert suggested == {"O_K"}

    def test_without_a_composition_nothing_is_suggested_but_edges_remain(self, eels):
        got = eels_edges.available_edges(eels, elements=[])
        assert got, "the catalogue must still list the window's edges"
        assert not any(e["suggested"] for e in got)

    def test_suggested_edges_sort_first(self, eels):
        s = eels.deepcopy()
        s.metadata.set_item("Sample.elements", ["O"])
        got = eels_edges.available_edges(s)
        assert got[0]["subshell"] == "O_K"

    def test_the_kind_is_absent_from_the_analytic_catalogue(self):
        """EELSCLEdge must NOT be a plain CATALOGUE entry: every one of those
        is a bare `Kind()` the picker draws as one button, and there is no
        bare edge."""
        assert "EELSCLEdge" not in {kind for kind, _ in CATALOGUE}


class TestEdgeComponentSpec:
    def test_it_is_a_real_exspy_edge(self, eels):
        cspec = eels_edges.edge_component_spec(eels, "O_K")
        assert cspec.kind == "EELSCLEdge"
        assert cspec.init_args["element_subshell"] == "O_K"
        names = {p.name for p in cspec.parameters}
        assert {"intensity", "onset_energy"} <= names

    def test_it_lands_at_the_tabulated_onset(self, eels):
        cspec = eels_edges.edge_component_spec(eels, "O_K")
        assert cspec["onset_energy"].value == pytest.approx(532.0, abs=1.0)

    def test_a_non_eels_signal_is_refused_with_a_readable_reason(self):
        with pytest.raises(ValueError, match="EELS"):
            eels_edges.edge_component_spec(
                hs.signals.Signal1D(np.zeros((2, 8))), "O_K")


class TestAddingOneFromTheCaret:
    @pytest.fixture
    def opened(self, window, eels):
        session = window["window"]
        session._add_signal(eels.deepcopy())
        tree = window["signal_trees"][0]
        plot = next(iter(tree.signal_plots))
        fit_open(session, plot)
        return session, plot, tree

    def _states(self, window):
        return [m for m in window["messages"] if m.get("type") == "fit_state"]

    def test_adding_an_edge_puts_it_in_the_model(self, window, opened):
        session, plot, tree = opened
        fit_add_component(session, plot,
                          {"kind": "EELSCLEdge", "element_subshell": "O_K"})
        kinds = [c.kind for c in tree.fit_spec.components]
        assert kinds == ["EELSCLEdge"]
        assert tree.fit_spec.components[0].name == "O_K"

    def test_the_added_edge_is_fittable_by_the_batched_engine(self, window, opened):
        """The GOS integral depends on the element and the microscope, not the
        pixel, so it is precomputed on the way in (#63). Without that the whole
        model drops onto HyperSpy's one-pixel-at-a-time path."""
        session, plot, tree = opened
        fit_add_component(session, plot,
                          {"kind": "EELSCLEdge", "element_subshell": "O_K"})
        assert tcomp.unsupported(tree.fit_spec) == {}
        assert tcomp.supports(tree.fit_spec) is True

    def test_the_edge_is_scaled_onto_the_data(self, window, opened):
        """A component that arrives at intensity 1 against counts of 1e5 draws
        as a flat line on the axis and reads as "the model does nothing"."""
        session, plot, tree = opened
        fit_add_component(session, plot,
                          {"kind": "EELSCLEdge", "element_subshell": "O_K"})
        assert tree.fit_spec.components[0]["intensity"].value > 1.0

    def test_an_edge_joins_a_background_rather_than_replacing_it(self, window, opened):
        """The whole point against `fit_from_composition`, which replaces the
        model wholesale."""
        session, plot, tree = opened
        fit_add_component(session, plot, {"kind": "PowerLaw"})
        fit_add_component(session, plot,
                          {"kind": "EELSCLEdge", "element_subshell": "O_K"})
        assert [c.kind for c in tree.fit_spec.components] \
            == ["PowerLaw", "EELSCLEdge"]

    def test_two_edges_stay_separately_addressable(self, window, opened):
        session, plot, tree = opened
        for sub in ("O_K", "N_K"):
            fit_add_component(session, plot,
                              {"kind": "EELSCLEdge", "element_subshell": sub})
        assert [c.name for c in tree.fit_spec.components] == ["O_K", "N_K"]

    def test_the_state_the_caret_renders_carries_the_edge(self, window, opened):
        session, plot, tree = opened
        fit_add_component(session, plot,
                          {"kind": "EELSCLEdge", "element_subshell": "O_K"})
        comps = self._states(window)[-1]["components"]
        assert [c["name"] for c in comps] == ["O_K"]
        assert comps[0]["kind"] == "EELSCLEdge"

    def test_no_subshell_is_an_error_not_a_silent_no_op(self, window, opened):
        session, plot, tree = opened
        fit_add_component(session, plot, {"kind": "EELSCLEdge"})
        errors = [m for m in window["messages"] if m.get("type") == "error"]
        assert errors and "edge" in str(errors[-1]).lower()
        assert list(tree.fit_spec.components) == []

    def test_an_unknown_subshell_is_an_error_not_a_crash(self, window, opened):
        session, plot, tree = opened
        fit_add_component(session, plot,
                          {"kind": "EELSCLEdge", "element_subshell": "Zz_Q9"})
        errors = [m for m in window["messages"] if m.get("type") == "error"]
        assert errors, "a bad subshell must be reported"
        assert list(tree.fit_spec.components) == []


class TestFittingWithoutTheAngles:
    """The user's case: a dataset that carries the beam energy and nothing
    else. Asking for the angles blocked the fit, and nobody could supply them
    without asking the facility."""

    @staticmethod
    def _open(window, signal):
        from spyde.tests.migrated._async import call_on_loop, quiesce

        session = window["window"]
        session._add_signal(signal)
        tree = window["signal_trees"][-1]
        plot = next(iter(tree.signal_plots))
        call_on_loop(session, lambda: fit_open(session, plot))
        assert quiesce(session)
        return session, plot, tree

    @staticmethod
    def _errors(window):
        return [m for m in window["messages"] if m.get("type") == "error"]

    @staticmethod
    def _energy_only_si():
        s = eels_si(nav=(2, 2), n_channels=512)
        tem = s.metadata.Acquisition_instrument.TEM
        del tem.convergence_angle
        del tem.Detector.EELS.collection_angle
        return s

    def _fit(self, window, session, plot):
        from spyde.actions.fit_action import fit_run
        from spyde.tests.migrated._async import call_on_loop, quiesce

        call_on_loop(session, lambda: fit_run(session, plot, {"max_iter": 20}))
        assert quiesce(session, timeout=180)

    def test_a_background_and_an_edge_fit_with_the_energy_alone(self, window):
        s = self._energy_only_si()
        assert eels_edges.missing_microscope_parameters(s) == []
        assert len(eels_edges.assumed_angles(s)) == 2
        session, plot, tree = self._open(window, s)
        fit_add_component(session, plot, {"kind": "PowerLaw"})
        fit_add_component(session, plot,
                          {"kind": "EELSCLEdge", "element_subshell": "O_K"})
        assert [c.kind for c in tree.fit_spec.components] == [
            "PowerLaw", "EELSCLEdge"], self._errors(window)
        self._fit(window, session, plot)
        assert self._errors(window) == []
        assert tree.fit_result is not None, "the fit never landed"

    def test_a_background_only_fit_needs_no_microscope_at_all(self, window):
        session, plot, tree = self._open(window, _bare_eels())
        fit_add_component(session, plot, {"kind": "PowerLaw"})
        self._fit(window, session, plot)
        assert self._errors(window) == []
        assert tree.fit_result is not None, "the fit never landed"

    def test_a_missing_beam_energy_is_a_clear_error(self, window):
        session, plot, tree = self._open(window, _bare_eels())
        fit_add_component(session, plot,
                          {"kind": "EELSCLEdge", "element_subshell": "O_K"})
        errors = self._errors(window)
        assert errors and "beam energy" in str(errors[-1])
        assert list(tree.fit_spec.components) == []

    def test_typing_an_angle_writes_it_into_every_node(self, window):
        """Into the whole tree, because it describes the acquisition: a node
        made by Remove Background keeps its own copy of the metadata, and
        written to the root alone it would go on assuming."""
        from spyde.actions.fit_action import fit_set_microscope

        s = self._energy_only_si()
        session, plot, tree = self._open(window, s)
        child = s.deepcopy()
        tree.add_node(tree.root, child, "copy")
        key = "Acquisition_instrument.TEM.Detector.EELS.collection_angle"
        fit_set_microscope(session, plot, {"key": key, "value": 30.0})
        for signal in (tree.root, child):
            assert signal.metadata.get_item(key) == 30.0
        assert any(m.get("type") == "metadata" for m in window["messages"]), (
            "the Metadata panel was not told")

    def test_typing_an_angle_integrates_the_edges_again(self, window):
        """The edge's cross-section is integrated at the angles; changing one
        and keeping the old integral would leave the number on screen
        describing nothing."""
        import torch
        from spyde.actions.fit_action import fit_set_microscope

        session, plot, tree = self._open(window, self._energy_only_si())
        fit_add_component(session, plot,
                          {"kind": "EELSCLEdge", "element_subshell": "O_K"})
        x = torch.as_tensor(tree._fit_wizard.axis())

        def curve():
            spec = tree.fit_spec
            return tcomp.evaluate(spec, x, torch.as_tensor(
                spec.flat_values())[None]).numpy()
        before = curve()
        fit_set_microscope(session, plot, {
            "key": "Acquisition_instrument.TEM.Detector.EELS.collection_angle",
            "value": 40.0})
        assert self._errors(window) == []
        assert not np.allclose(before, curve()), "the edge was not integrated again"

    @pytest.mark.parametrize("value", [0.0, True, None])
    def test_a_value_it_cannot_take_is_an_error(self, window, value):
        from spyde.actions.fit_action import fit_set_microscope

        session, plot, tree = self._open(window, self._energy_only_si())
        key = "Acquisition_instrument.TEM.Detector.EELS.collection_angle"
        fit_set_microscope(session, plot, {"key": key, "value": value})
        assert self._errors(window)
        assert tree.root.metadata.get_item(key, None) is None

    def test_only_microscope_keys_can_be_written(self, window):
        from spyde.actions.fit_action import fit_set_microscope

        session, plot, tree = self._open(window, self._energy_only_si())
        fit_set_microscope(session, plot,
                           {"key": "General.title", "value": 1.0})
        assert self._errors(window)
        assert tree._fit_wizard.signal.metadata.General.title != 1.0


class TestStoringWithAssumedAngles:
    """A model with an edge is a real exspy model, built on a stand-in that
    carries the assumed angles. Built on the dataset instead, exspy refused it
    and Save Model said the model had "tabulated edges" it could not store."""

    @staticmethod
    def _signal():
        s = eels_si(nav=(2, 2), n_channels=512)
        tem = s.metadata.Acquisition_instrument.TEM
        del tem.convergence_angle
        del tem.Detector.EELS.collection_angle
        return s

    def test_save_and_restore_round_trip(self, window):
        from spyde.actions.fit_action import fit_load_model, fit_save_model

        s = self._signal()
        session, plot, tree = TestFittingWithoutTheAngles._open(window, s)
        fit_add_component(session, plot, {"kind": "PowerLaw"})
        fit_add_component(session, plot,
                          {"kind": "EELSCLEdge", "element_subshell": "O_K"})
        fit_save_model(session, plot, {"name": "assumed"})
        errors = [m for m in window["messages"] if m.get("type") == "error"]
        assert errors == []
        assert "assumed" in tree.fit_store.stored_names()
        assert len(eels_edges.assumed_angles(tree.root)) == 2, (
            "storing wrote the assumed angles into the dataset")

        fit_load_model(session, plot, {"name": "assumed"})
        errors = [m for m in window["messages"] if m.get("type") == "error"]
        assert errors == []
        assert [c.kind for c in tree.fit_spec.components] == [
            "PowerLaw", "EELSCLEdge"]

    def test_the_composition_model_stores_too(self, window):
        from spyde.actions.fit_action import fit_from_composition, fit_save_model

        s = self._signal()
        session, plot, tree = TestFittingWithoutTheAngles._open(window, s)
        fit_from_composition(session, plot, {"elements": ["O"]})
        fit_save_model(session, plot, {"name": "composition"})
        errors = [m for m in window["messages"] if m.get("type") == "error"]
        assert errors == []
        assert "composition" in tree.fit_store.stored_names()

    def test_preparing_edges_leaves_the_metadata_alone(self):
        from spyde.fitting import ModelSpec
        from spyde.spectroscopy import prepare_eels_edges

        s = self._signal()
        before = s.metadata.as_dictionary()
        cspec = eels_edges.edge_component_spec(s, "O_K")
        prepare_eels_edges(ModelSpec(components=[cspec]), s)
        assert s.metadata.as_dictionary() == before

    def test_a_composition_model_leaves_the_metadata_alone(self):
        from spyde.spectroscopy import model_for_composition

        s = self._signal()
        before = s.metadata.as_dictionary()
        model_for_composition(s, ["O"])
        assert s.metadata.as_dictionary() == before

    def test_no_elements_is_reported_before_the_beam_energy(self):
        from spyde.spectroscopy import model_for_composition

        with pytest.raises(ValueError, match="no elements"):
            model_for_composition(_bare_eels(), None)
