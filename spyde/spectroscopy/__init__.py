"""spyde.spectroscopy — EELS and EDS (0.3.0 Wave 2, GitHub #60).

Sits on top of :mod:`spyde.fitting`: a composition becomes a ``ModelSpec``,
which the batched engine fits.

**exspy owns the spectroscopy, this package owns the plumbing.** Edge and line
energies, GOS-based edge shapes, family relationships and quantification
factors all come from exspy so SpyDE's numbers match published work. What is
here is the uniform API, the range pruning, and the bridge to the batched
engine.

Needs exspy, a SpyDE dependency. Importing this package is still safe in an
environment that lacks it — the functions raise
:class:`~spyde.spectroscopy.extra.MissingExtra` with the install line,
and toolbar actions are hidden by ``requires_package`` so a user never clicks
into the error.
"""
from __future__ import annotations

from spyde.spectroscopy.composition import (
    model_for_composition,
    prune_to_range,
)
from spyde.spectroscopy.extra import MissingExtra

from spyde.spectroscopy.quantify import (
    element_intensity_maps,
    quantify,
    quantify_result,
)
from spyde.spectroscopy.eels_batch import onset_energies, prepare_eels_edges
from spyde.spectroscopy.edges import (
    MissingMicroscopeParameters,
    assumed_angles,
    available_edges,
    edge_component_spec,
    is_eels,
    missing_microscope_parameters,
)

__all__ = ["model_for_composition", "prune_to_range", "MissingExtra",
           "prepare_eels_edges", "onset_energies",
           "element_intensity_maps", "quantify", "quantify_result",
           "available_edges", "edge_component_spec", "is_eels",
           "missing_microscope_parameters", "MissingMicroscopeParameters",
           "assumed_angles"]
