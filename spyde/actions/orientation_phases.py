"""
orientation_phases.py — what a multi-phase orientation map shows beside its
IPF map: the phase map, each phase on its own, and the phase legend.

Shared by every window that opens an orientation result with phases (Vector
Orientation Mapping, an opened ``.ang``/``.ctf``). A result needs only
``phases_meta`` (``[{"name", …}]``), ``phase_idx`` (``(ny, nx)``) and a
``residual`` (finite where fitted) or ``coarse_score`` (positive where fitted).
"""
from __future__ import annotations

import numpy as np


#: Phase colours, in library order. Chosen to stay distinguishable in both
#: themes and under the common forms of colour blindness — a phase map is read
#: as a set of regions, so the only thing the colours must do is separate.
PHASE_COLORS = (
    (0x4C, 0x9B, 0xE8),   # blue
    (0xE8, 0x7D, 0x3C),   # orange
    (0x5C, 0xC8, 0x6E),   # green
    (0xC6, 0x6B, 0xD8),   # purple
    (0xE8, 0xC8, 0x4C),   # yellow
)
#: Where no template fit at all. Neutral grey rather than a sixth phase colour,
#: so an unindexed region cannot be mistaken for a structure.
UNFIT_COLOR = (0x55, 0x58, 0x60)


def fitted_positions(result) -> np.ndarray:
    """``(ny, nx)`` bool — where a template was actually matched.

    The correlation matcher reports no residual (that is the pose fit's
    diagnostic), so a position is fitted where it has a correlation. Reading
    the residual alone painted every position of a matcher's result grey."""
    residual = np.isfinite(np.asarray(result.residual, dtype=float))
    score = np.asarray(getattr(result, "coarse_score", np.nan), dtype=float)
    return residual | (np.nan_to_num(score) > 0)


def phase_map_rgb(result) -> np.ndarray:
    """``(ny, nx, 3)`` uint8 — which crystal structure best explains each pattern.

    A position whose fit did not converge is grey, not phase 0: the phase index
    defaults to zero everywhere, so colouring it by index alone would paint
    every unindexed pixel as the first phase and invent a region that is not
    there.
    """

    phase_idx = np.asarray(result.phase_idx, dtype=int)
    rgb = np.empty(phase_idx.shape + (3,), dtype=np.uint8)
    rgb[...] = UNFIT_COLOR
    fitted = fitted_positions(result)
    for index in range(len(getattr(result, "phases_meta", None) or [1])):
        selected = fitted & (phase_idx == index)
        if selected.any():
            rgb[selected] = PHASE_COLORS[index % len(PHASE_COLORS)]
    return rgb


def phase_views(result, ipf_rgb) -> list:
    """The chips a multi-phase orientation window carries beside its map:
    the phase map, then the map restricted to each phase — one crystal's
    grains alone, the rest in the unfit grey — so a phase can be looked at
    on its own. Empty for a single phase, whose phase map says nothing."""
    metas = list(getattr(result, "phases_meta", None) or [])
    if len(metas) < 2:
        return []
    ipf_rgb = np.asarray(ipf_rgb)
    phase_idx = np.asarray(result.phase_idx, dtype=int)
    fitted = fitted_positions(result)
    views = [("Phase", phase_map_rgb(result))]
    for index, meta in enumerate(metas):
        only = np.empty_like(ipf_rgb)
        only[...] = UNFIT_COLOR
        selected = fitted & (phase_idx == index)
        only[selected] = ipf_rgb[selected]
        views.append((str(meta.get("name", f"phase {index}")), only))
    return views


def phase_legend(result) -> list[dict]:
    """``[{name, color, fraction}]`` — what each phase colour means and how much
    of the scan it claims, for the status line and the window's provenance."""

    phase_idx = np.asarray(result.phase_idx, dtype=int)
    fitted = fitted_positions(result)
    total = max(int(fitted.sum()), 1)
    legend = []
    for index, meta in enumerate(getattr(result, "phases_meta", None) or []):
        count = int((fitted & (phase_idx == index)).sum())
        red, green, blue = PHASE_COLORS[index % len(PHASE_COLORS)]
        legend.append({"name": str(meta.get("name", f"phase {index}")),
                       "color": f"#{red:02x}{green:02x}{blue:02x}",
                       "fraction": count / total})
    return legend


def add_phase_chips(tree, src, result, ipf_rgb) -> None:
    """Put the phase map and the per-phase orientation maps on the window
    as chips beside the IPF-X/Y/Z projections (see :func:`phase_views`).
    Appended AFTER the explorer's own chips, so neither erases the other."""
    from spyde.actions.commit import navigation_extent
    from spyde.actions.views import emit_view_figure, register_views

    views = phase_views(result, ipf_rgb)
    if not views:
        return
    signal_plot = next(iter(getattr(tree, "signal_plots", []) or []), None)
    window_id = getattr(signal_plot, "window_id", None)
    if window_id is None:
        return
    axes = navigation_extent(src, np.asarray(ipf_rgb).shape[:2])
    register_views(window_id, views, append=True, axes=axes)
    for label, image in views:
        emit_view_figure(window_id, image, label, kind="2d", axes=axes)
