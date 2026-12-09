"""
orientation_file.py — open an orientation file (EDAX ``.ang``, Oxford/Bruker
``.ctf``) as an orientation-map window.

The file is read (:func:`spyde.signals.orientation_map.read_orientation_file`)
into the same :class:`SpyDEOrientationMap` EBSD Indexing and Vector Orientation
Mapping produce, and opens in the same window: the IPF-Z map with its IPF-X/Y/Z
chips and the IPF explorer, the phase map and each phase on its own when the
file holds more than one, and the file's quality columns as chips beside them.
"""
from __future__ import annotations

import os

import numpy as np

from de_shell.ipc import emit_status


class _PhaseResult:
    """What :mod:`spyde.actions.orientation_phases` reads from a result: the
    phases, the phase per position, and where something was indexed."""

    def __init__(self, opened):
        self.phases_meta = opened.orientation_map.phases
        self.phase_idx = opened.phase_index
        self.residual = np.where(opened.phase_index >= 0, 0.0, np.nan)


def open_orientation_file(session, path: str):
    """Open *path* as an orientation-map window. Returns the window's tree."""
    from spyde.actions.commit import add_map_views, commit_result_tree
    from spyde.actions.orientation_phases import add_phase_chips, phase_legend
    from spyde.signals.orientation_map import read_orientation_file

    opened = read_orientation_file(path)
    orientation_map = opened.orientation_map
    grid = opened.grid
    title = grid.metadata.General.title
    phase_result = _PhaseResult(opened)
    legend = phase_legend(phase_result)
    ipf = orientation_map.ipf_color_map("z")

    def _attach(tree):
        from spyde.actions.ipf_view import attach_ipf_3d, attach_ipf_point_selector
        attach_ipf_3d(tree, orientation_map, "z", session=session)
        attach_ipf_point_selector(tree, orientation_map, "z")

    tree = commit_result_tree(
        session, title=f"{title} — Orientation (IPF-Z)", primary=ipf,
        attrs={"orientation_map": orientation_map},
        provenance={"action": "Open orientation file", "source_title": title,
                    "params": {"file": path, "phases": legend,
                               "hexagonal_grid": opened.hexagonal}},
        on_tree=_attach, source_signal=grid,
    )
    add_phase_chips(tree, grid, phase_result, ipf)
    add_map_views(session, tree, opened.quality, source_signal=grid)

    indexed = float(np.mean(opened.phase_index >= 0))
    phases = ", ".join(f"{entry['name']} {entry['fraction']:.0%}" for entry in legend)
    resampled = " (hexagonal grid, resampled to square)" if opened.hexagonal else ""
    emit_status(f"Opened {os.path.basename(path)}: {indexed:.0%} indexed — "
                f"{phases}{resampled}")
    return tree
