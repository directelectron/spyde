"""edges.py — offer ONE EELS core-loss edge at a time, from the component picker.

:mod:`~spyde.spectroscopy.composition` builds a whole model from a list of
elements. That is the right tool when the composition is known, but it is the
only tool there was: the Fit caret's ``+ Component`` picker offered nine
analytic shapes (Gaussian, PowerLaw, …) and no way to reach ``EELSCLEdge`` at
all, so the only route to an edge was "From Fe, Ni, Cu", which REPLACES the
model wholesale. Adding one O-K edge to a background you had already tuned was
not possible.

This module is the missing half: *which* edges make sense for this signal, and
how to turn one subshell name into a :class:`~spyde.fitting.spec.ComponentSpec`
the caret can append.

Three things make an edge unlike every other component in the picker:

* **It takes a constructor argument.** ``EELSCLEdge("Fe_L3")`` — there is no
  bare edge, so it cannot be a single button the way ``Gaussian`` is. The
  picker needs the subshell, which is why :func:`available_edges` exists.
* **It needs the MICROSCOPE, not just the axis.** The GOS integral is
  evaluated at an effective collection angle derived from the beam energy and
  the convergence/collection angles. Only the beam energy is required: the two
  angles scale the cross-section — absolute quantification — and barely change
  the edge's shape, and a user often cannot find them out. A missing angle is
  therefore ASSUMED (:data:`ASSUMED_ANGLES`) for the model only, never written
  into the dataset, and a missing beam energy is reported by name
  (:func:`missing_microscope_parameters`) before exspy fails on it.
* **It only resolves ON a model.** ``EELSCLEdge("O_K").function(x)`` raises
  (``GoshGOS has no attribute energy_shift``) because the cross-section is
  integrated when the edge is appended to a model of a real EELS signal. So
  :func:`edge_component_spec` builds a throwaway model to read the shape off,
  rather than sampling the bare component.

exspy stays the authority on where the edges are and what they look like —
this module only decides which of them are worth offering and does the
plumbing.
"""
from __future__ import annotations

import logging

import numpy as np

from spyde.spectroscopy.extra import MissingExtra, require_exspy

log = logging.getLogger(__name__)

#: What an ``EELSCLEdge`` cannot be built without, as ``(metadata key, label)``.
MICROSCOPE_PARAMETERS = (
    ("Acquisition_instrument.TEM.beam_energy", "beam energy"),
)

#: The angles an edge's cross-section is integrated over, as
#: ``(metadata key, label, assumed value in mrad)``. A missing one takes the
#: assumed value — a parallel beam and a typical spectrometer aperture — in the
#: model only. The collection angle lives under the EELS detector, not next to
#: the other two.
ASSUMED_ANGLES = (
    ("Acquisition_instrument.TEM.convergence_angle", "convergence angle", 0.0),
    ("Acquisition_instrument.TEM.Detector.EELS.collection_angle",
     "collection angle", 10.0),
)

#: The smallest value each parameter may take. A parallel beam has a
#: convergence angle of 0; no beam energy or collection angle can be 0.
_POSITIVE = {
    "Acquisition_instrument.TEM.beam_energy",
    "Acquisition_instrument.TEM.Detector.EELS.collection_angle",
}


class MissingMicroscopeParameters(RuntimeError):
    """Raised when an edge is asked for before the microscope is described.

    Carries :attr:`missing` so a caller can name the fields rather than
    forwarding a sentence.
    """

    def __init__(self, missing):
        self.missing = list(missing)
        them = "it" if len(self.missing) == 1 else "them"
        super().__init__(
            "an EELS edge needs the " + ", ".join(self.missing)
            + f" — set {them} in the Metadata panel (or call "
              "signal.set_microscope_parameters(...)) and try again")


def is_eels(signal) -> bool:
    """True for an EELS signal, by CLASS or by declared metadata.

    ``_signal_type`` (the class attribute) is the idiom
    :func:`spyde.spectroscopy.composition._signal_kind` uses, and it is the
    authoritative one — but it is not sufficient here, because **without exspy
    there is no EELS class at all**: ``set_signal_type("EELS")`` writes
    ``metadata.Signal.signal_type`` and then leaves the object a plain
    ``Signal1D``, with only a log line to say so.

    Falling back to the metadata string is what makes the missing-extra case
    reachable. Otherwise a user who opens an EELS dataset without exspy
    sees no edge section and no explanation — the picker simply has
    nothing in it, which is the failure mode this whole module exists to
    remove. With the fallback they get "EELS edges need exspy — pip install
    exspy" exactly where they went looking for the edge.
    """
    if "EELS" in (getattr(signal, "_signal_type", "") or "").upper():
        return True
    try:
        declared = signal.metadata.get_item("Signal.signal_type", "") or ""
    except Exception:                                    # pragma: no cover
        return False
    return "EELS" in str(declared).upper()


def _valid(key: str, value) -> float | None:
    """*value* as a number this parameter can take, or None.

    A non-numeric, NaN, negative or boolean value is no value at all: exspy
    fails just as hard on those as on a missing key, and the user would have no
    idea why. So is a zero beam energy or collection angle.
    """
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number < 0:
        return None
    if number == 0 and key in _POSITIVE:
        return None
    return number


def _value(signal, key: str) -> float | None:
    md = getattr(signal, "metadata", None)
    try:
        return _valid(key, md.get_item(key, None) if md is not None else None)
    except Exception:                                    # pragma: no cover
        return None


def missing_microscope_parameters(signal) -> list[str]:
    """Human names of the microscope parameters that block an edge.

    Empty means an edge can be built — the angles never block, see
    :func:`microscope_angles`.
    """
    return [label for key, label in MICROSCOPE_PARAMETERS
            if _value(signal, key) is None]


def microscope_angles(signal) -> list[dict]:
    """Both angles, as the model will use them: the measured value, or the
    assumed one with ``assumed`` set."""
    out = []
    for key, label, assumed in ASSUMED_ANGLES:
        value = _value(signal, key)
        out.append({"key": key, "label": label,
                    "value": assumed if value is None else value,
                    "assumed": value is None})
    return out


def assumed_angles(signal) -> list[dict]:
    """The angles *signal* does not carry, with the values a model assumes."""
    return [angle for angle in microscope_angles(signal) if angle["assumed"]]


def with_assumed_angles(signal):
    """*signal*, or a stand-in carrying the assumed angles if it lacks any.

    Build exspy models on this. The stand-in shares the data and axes and has
    its own copy of the metadata, so the dataset is never told an angle nobody
    measured; nothing on *signal* is touched to make it. A model built on it
    can be re-pointed at *signal* (``model.signal = signal``) to store there.
    """
    assumed = assumed_angles(signal)
    if not assumed:
        return signal
    stand_in = type(signal)(
        signal.data,
        axes=signal.axes_manager._get_axes_dicts(),
        metadata=signal.metadata.as_dictionary(),
    )
    for angle in assumed:
        stand_in.metadata.set_item(angle["key"], angle["value"])
    return stand_in


def set_microscope_parameter(signal, key: str, value) -> str:
    """Write one microscope parameter an edge uses. Returns its label.

    Raises ``ValueError`` for a key that is not one, or a value it cannot take
    (see :func:`_valid`) — the message names both.
    """
    labels = dict(MICROSCOPE_PARAMETERS)
    labels.update({key: label for key, label, _assumed in ASSUMED_ANGLES})
    if key not in labels:
        raise ValueError(f"{key!r} is not a microscope parameter an edge uses")
    number = _valid(key, value)
    if number is None:
        least = "more than 0" if key in _POSITIVE else "at least 0"
        raise ValueError(f"the {labels[key]} must be a number of {least}, "
                         f"not {value!r}")
    signal.metadata.set_item(key, number)
    return labels[key]


def _energy_range(signal) -> tuple[float, float]:
    ax = signal.axes_manager.signal_axes[0].axis
    return float(np.min(ax)), float(np.max(ax))


def _elements_on(signal) -> list[str]:
    """``metadata.Sample.elements``, or an empty list.

    This is what Plot Control's Composition panel writes (see
    :mod:`spyde.actions.composition`), so setting the composition seeds the
    picker without any further wiring.
    """
    try:
        got = signal.metadata.get_item("Sample.elements", None)
    except Exception:                                    # pragma: no cover
        return []
    return [str(e) for e in got] if got else []


def _subshells_for(element: str) -> dict:
    # `exspy.material.elements`, not `exspy.misc.elements` — the latter warns
    # (VisibleDeprecationWarning) and goes away in exspy 1.0.
    from exspy.material import elements

    try:
        binding = elements[element]["Atomic_properties"]["Binding_energies"]
    except (KeyError, AttributeError):
        return {}
    try:
        return binding.as_dictionary()
    except AttributeError:                               # pragma: no cover
        return dict(binding)


def _entry(subshell: str, info: dict, *, suggested: bool) -> dict | None:
    onset = info.get("onset_energy (eV)")
    if onset is None:
        return None
    element, _, shell = str(subshell).partition("_")
    relevance = str(info.get("relevance") or "")
    return {
        "subshell": str(subshell),
        "element": element,
        "shell": shell,
        "onset": float(onset),
        "relevance": relevance,
        # What the picker puts in the tooltip. `edge` is exspy's own shape
        # description ("Delayed maximum", "Abrupt onset") — the one piece of
        # information that says what the component will actually look like.
        "description": " ".join(
            p for p in (f"{element} {shell} edge at {float(onset):g} eV",
                        f"({relevance.lower()})" if relevance else "",
                        str(info.get("edge") or "")) if p),
        "suggested": bool(suggested),
    }


def available_edges(signal, *, elements=None, energy_range=None) -> list[dict]:
    """Every EELS edge whose onset falls inside the measured range.

    Each entry is ``{subshell, element, shell, onset, relevance, description,
    suggested}``, sorted by onset. ``suggested`` marks the edges belonging to
    the elements the user has already declared
    (``metadata.Sample.elements``, i.e. Plot Control's Composition panel) —
    the picker leads with those, because "I know there is oxygen here, give me
    the O-K edge" is the common case and hunting for it among the ~130 edges a
    600 eV window contains is not.

    Only the onset is used to decide "in range", which matches
    :func:`~spyde.spectroscopy.composition.prune_to_range`: an edge whose
    onset is off-screen has an unconstrained intensity, and an unconstrained
    component makes every other parameter worse rather than merely wasting
    one.
    """
    require_exspy()
    import exspy.utils.eels as eels_utils

    lo, hi = energy_range if energy_range else _energy_range(signal)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError(f"the signal axis {lo!r}-{hi!r} is not an energy range")

    wanted = list(elements) if elements is not None else _elements_on(signal)

    out: dict[str, dict] = {}
    for element in wanted:
        for shell, info in _subshells_for(str(element)).items():
            entry = _entry(f"{element}_{shell}", info, suggested=True)
            if entry is not None and lo <= entry["onset"] <= hi:
                out[entry["subshell"]] = entry

    # Everything else in the window, so the picker is a real catalogue and not
    # only a mirror of the composition. `get_edges_near_energy` is exspy's own
    # lookup; `only_major=False` keeps the minor edges, which the renderer
    # hides until the user types an element symbol.
    try:
        near = eels_utils.get_edges_near_energy(
            (lo + hi) / 2.0, width=(hi - lo), only_major=False)
        for subshell, info in zip(near, eels_utils.get_info_from_edges(near)):
            if subshell in out:
                continue
            entry = _entry(subshell, info, suggested=False)
            if entry is not None and lo <= entry["onset"] <= hi:
                out[subshell] = entry
    except Exception as e:                               # pragma: no cover
        log.info("listing the edges near %g-%g eV failed: %s", lo, hi, e)

    return sorted(out.values(),
                  key=lambda d: (not d["suggested"], d["onset"]))


def edge_component_spec(signal, element_subshell: str):
    """A :class:`~spyde.fitting.spec.ComponentSpec` for one ``EELSCLEdge``.

    The edge is built ON a throwaway model of *signal* rather than bare,
    because that append is what makes exspy integrate the GOS at this
    microscope's effective angle — a bare ``EELSCLEdge`` cannot even evaluate
    its own ``function``.

    Raises :class:`MissingExtra` without exspy and
    :class:`MissingMicroscopeParameters` before the beam energy is set.
    Both are checked here rather than left to fail inside exspy, because the
    native failures (``ImportError``, ``AttributeError('Acquisition_instrument')``)
    say nothing a user can act on.
    """
    require_exspy()
    import exspy.components as exspy_components
    from spyde.fitting.spec import ModelSpec

    if not is_eels(signal):
        raise ValueError(
            f"an EELS edge needs an EELS signal; this one is "
            f"{getattr(signal, '_signal_type', None)!r} — set the signal type "
            f"to EELS in Plot Control first")
    missing = missing_microscope_parameters(signal)
    if missing:
        raise MissingMicroscopeParameters(missing)

    edge = exspy_components.EELSCLEdge(str(element_subshell))
    # `auto_add_edges=False` matters: with elements on the signal, the default
    # would populate the model with an edge per subshell and the spec read back
    # would be one of THOSE, not the edge asked for.
    model = with_assumed_angles(signal).create_model(
        auto_background=False, auto_add_edges=False)
    while len(model):                                    # pragma: no cover
        model.remove(model[0])
    model.append(edge)

    # `ModelSpec.from_model`, NOT `spec_from_component`. The latter is the
    # PICKER's reader and flattens every parameter to `np.ravel(value)[0]` —
    # which is right for the nine analytic shapes it was written for and wrong
    # here, because `fine_structure_coeff` is a VECTOR (12 spline coefficients
    # for O-K). A scalar there survives all the way to `to_model`, which then
    # raises `ValueError('The length of the parameter must be ', 12)` from
    # inside hyperspy — so the edge silently never gets its batched GOS curves
    # and the whole model drops onto the one-pixel-at-a-time path.
    return ModelSpec.from_model(model).components[0]


__all__ = ["ASSUMED_ANGLES", "MICROSCOPE_PARAMETERS", "MissingExtra",
           "MissingMicroscopeParameters", "assumed_angles", "available_edges",
           "edge_component_spec", "is_eels", "microscope_angles",
           "missing_microscope_parameters", "set_microscope_parameter",
           "with_assumed_angles"]
