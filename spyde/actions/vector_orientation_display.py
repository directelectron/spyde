"""What a Vector Orientation result shows besides its maps: the quality
chips, the phase legend and the strain window's note."""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def quality_views(result) -> list:
    """``[(label, (ny, nx) float, (lo, hi))]`` — the correlation each
    position's best template reached (0-1, comparable across positions and
    phases) and its reliability (how far that beat the best orientation
    well away from it). NaN where nothing fitted."""
    from spyde.actions.vector_orientation_om import fitted_positions

    fitted = fitted_positions(result)
    out = []
    score = np.where(fitted, np.asarray(result.coarse_score, float), np.nan)
    out.append(("Correlation", score.astype(np.float32), (0.0, 1.0)))
    reliability = getattr(result, "reliability", None)
    if reliability is not None:
        reliability = np.where(fitted, np.asarray(reliability, float), np.nan)
        top = (float(np.nanpercentile(reliability, 99))
               if np.isfinite(reliability).any() else 1.0)
        out.append(("Reliability", reliability.astype(np.float32),
                    (0.0, max(top, 1e-3))))
    return out

#: The legend key's swatch rows: pixels per phase, and the swatch's share of
#: the key's width (the rest holds the label).
_LEGEND_ROW_PX = 24

_LEGEND_WIDTH_PX = 150

_LEGEND_SWATCH = 0.16

def phase_legend_key(result):
    """``(rgba, labels)`` for a key pinned on the phase chip: one colour
    swatch per phase and its name and share of the fitted scan, then the
    unfit grey — so the map says which colour is which without the status
    line that has already gone."""
    from spyde.actions.vector_orientation_om import _UNFIT_COLOR, _phase_legend

    legend = _phase_legend(result)
    if not legend:
        return None
    entries = [(entry["name"] + f"  {entry['fraction']:.0%}",
                tuple(int(entry["color"][i:i + 2], 16) for i in (1, 3, 5)))
               for entry in legend]
    entries.append(("no fit", _UNFIT_COLOR))
    return _legend_key(entries)


def _legend_key(entries):
    """``(rgba, labels)``: a colour swatch and a label per ``(text, rgb)``."""
    rows = len(entries)
    rgba = np.zeros((rows * _LEGEND_ROW_PX, _LEGEND_WIDTH_PX, 4), np.uint8)
    swatch = int(_LEGEND_WIDTH_PX * _LEGEND_SWATCH)
    labels = []
    for row, (text, color) in enumerate(entries):
        top = row * _LEGEND_ROW_PX
        rgba[top + 5:top + _LEGEND_ROW_PX - 5, 6:6 + swatch, :3] = color
        rgba[top + 5:top + _LEGEND_ROW_PX - 5, 6:6 + swatch, 3] = 255
        labels.append({"x": (swatch + 14) / _LEGEND_WIDTH_PX,
                       "y": (row + 0.5) / rows, "text": text, "align": "left"})
    return rgba, labels


#: Where no second crystal was found, darker than the unfit grey so the two
#: read apart; and a twin of the first crystal, which is neither phase colour.
_NO_SECOND_COLOR = (0x2A, 0x2C, 0x33)
_TWIN_COLOR = (0xF3, 0x8B, 0xA8)


def second_crystal_views(result) -> tuple:
    """``(rgb_views, scalar_views)`` for a result with a second crystal: which
    crystal it is (none, each phase, a twin of the first), its orientation,
    its share of the matched intensity and its misorientation from the first.
    Both empty without one."""
    import dataclasses

    from spyde.actions.vector_orientation_om import _PHASE_COLORS

    second = getattr(result, "second_crystal", None)
    if second is None:
        return [], []
    accepted = np.asarray(second.accepted, bool)
    phase_idx = np.asarray(second.phase_idx, int)
    twin = np.asarray(second.twin, bool)
    which = np.empty(accepted.shape + (3,), np.uint8)
    which[...] = _NO_SECOND_COLOR
    for index in range(len(result.phases_meta or [])):
        which[accepted & (phase_idx == index) & ~twin] = _PHASE_COLORS[index % len(_PHASE_COLORS)]
    which[twin] = _TWIN_COLOR
    # NaN where there is none: an identity there, painted over below.
    quats = np.where(accepted[..., None], np.asarray(second.quats, np.float32),
                     np.array([1, 0, 0, 0], np.float32))
    shown = dataclasses.replace(result, quats=quats,
                                phase_idx=np.where(accepted, phase_idx, 0).astype(np.int16))
    ipf = np.asarray(shown.ipf_color_map("z")).copy()
    ipf[~accepted] = _NO_SECOND_COLOR
    fraction = np.where(accepted, np.asarray(second.fraction, float), np.nan).astype(np.float32)
    # Same phase only: NaN across phases, where an angle means nothing.
    angle = np.where(accepted, np.asarray(second.misorientation_deg, float), np.nan).astype(np.float32)
    return ([("2nd crystal", which), ("2nd IPF-Z", ipf)],
            [("2nd fraction", fraction, (0.0, 0.6)),
             ("2nd misorientation, same phase", angle, (0.0, 62.8))])


def second_legend_key(result):
    """The "2nd crystal" chip's key: each phase's share of the scan as a
    second crystal, twins, and none."""
    from spyde.actions.vector_orientation_om import _PHASE_COLORS

    second = getattr(result, "second_crystal", None)
    if second is None:
        return None
    accepted = np.asarray(second.accepted, bool)
    phase_idx = np.asarray(second.phase_idx, int)
    twin = np.asarray(second.twin, bool)
    total = max(accepted.size, 1)
    entries = [(f"{meta.get('name', index)}  {((accepted & (phase_idx == index) & ~twin).sum()) / total:.0%}",
                _PHASE_COLORS[index % len(_PHASE_COLORS)])
               for index, meta in enumerate(result.phases_meta or [])]
    entries.append((f"twin  {twin.sum() / total:.0%}", _TWIN_COLOR))
    entries.append((f"none  {(~accepted).sum() / total:.0%}", _NO_SECOND_COLOR))
    return _legend_key(entries)


def strain_note(result) -> str:
    """One line for the strain window: what the zero of the map means, and
    why positions are blank."""
    solve = getattr(result, "distortion_solve", None)
    blank = "blank = one spot row"
    if solve is not None and solve.solved:
        return f"Distortion solved: 0 = mean lattice · {blank}"
    if solve is not None and solve.applied and not solve.converged:
        return f"Distortion solve did not converge · {blank}"
    strain = np.asarray(result.strain, float)
    if not np.isfinite(strain[..., :2]).any():
        return "Blank: one row of spots, strain needs two directions"
    median = 100.0 * float(np.nanmedian(strain[..., :2]))
    if abs(median) >= 100.0 * 0.005:
        return f"Median {median:+.1f} %: check calibration · {blank}"
    return f"Median {median:+.1f} % · {blank}"

def pin_note(tree, text: str) -> None:
    """Pin *text* as a one-line key across the top of *tree*'s map."""
    signal_plot = next(iter(getattr(tree, "signal_plots", []) or []), None)
    p2d = getattr(signal_plot, "_plot2d", signal_plot)
    add_key = getattr(p2d, "add_key", None)
    if add_key is None:
        return
    try:
        from spyde.actions.ipf_view import IPF_KEY_BG, IPF_KEY_BORDER
        add_key(np.zeros((12, 400, 4), np.uint8), corner="top-left", size=0.9,
                hover_only=False, name="strain_note", bgcolor=IPF_KEY_BG,
                border=IPF_KEY_BORDER,
                labels=[{"x": 0.01, "y": 0.5, "text": text, "align": "left"}])
    except Exception as e:
        log.debug("pinning the strain note failed: %s", e)
