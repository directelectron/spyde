"""
orientation_file.py — open an orientation file (EDAX ``.ang``, Oxford/Bruker
``.ctf``) as an orientation map.

The file is read into the same :class:`SpyDEOrientationMap` EBSD Indexing and
Vector Orientation Mapping produce, and opens in the same window: the IPF-Z map
with its IPF-X/Y/Z chips and the IPF explorer, the phase map and each phase on
its own when the file holds more than one, and the file's quality columns (CI,
IQ and fit for ``.ang``; MAD, band contrast and band slope for ``.ctf``) as
chips beside them.

The phases are the file header's; each is colored by the IPF key of its point
group's Laue group, as every orientation map in the app is. Positions the file
marks as not indexed draw black. A hexagonal scan is resampled onto a square
grid (see :func:`spyde.backend._ebsd_files.square_grid_index`).
"""
from __future__ import annotations

import contextlib
import io
import logging
import os
from dataclasses import dataclass, field

import numpy as np

from de_shell.ipc import emit_status
from spyde.backend._ebsd_files import read_grid, square_grid_index

log = logging.getLogger(__name__)

#: The quality columns shown as chips, by the name orix gives each column, in
#: the order the chips appear.
QUALITY_COLUMNS = (
    ("ci", "CI"), ("iq", "IQ"), ("fit", "Fit"),
    ("MAD", "MAD"), ("BC", "BC"), ("BS", "BS"),
)


@dataclass
class OrientationFile:
    """What an orientation file holds, on a square grid."""

    orientation_map: object
    #: ``(rows, columns)`` int — index into ``orientation_map.phases``; -1
    #: where the file has no indexed point.
    phase_index: np.ndarray
    #: A data-free signal whose navigation axes are the grid, calibrated in
    #: the file's step and units (:func:`grid_signal`).
    grid: object
    #: ``[(label, (rows, columns) float32)]`` — NaN where nothing was measured.
    quality: list = field(default_factory=list)
    hexagonal: bool = False


def read_orientation_file(path: str) -> OrientationFile:
    """Read *path* (``.ang`` or ``.ctf``) onto a square grid."""
    from orix import io as orix_io
    from orix.quaternion import Rotation

    from spyde.signals.orientation_map import SpyDEOrientationMap

    # orix reports the phase names it makes up on stdout, which is the app's
    # message channel.
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            crystal_map = orix_io.load(path)
        except Exception as e:
            raise ValueError(f"could not read its orientation table ({e})") from e

    recorded = read_grid(path)
    hexagonal = bool(recorded is not None and recorded.hexagonal)
    x_step = recorded.x_step if recorded is not None else float(crystal_map.dx)
    y_step = recorded.y_step if recorded is not None else float(crystal_map.dy)
    x = np.asarray(crystal_map.x, float)
    y = crystal_map.y
    y = np.zeros_like(x) if y is None else np.asarray(y, float)
    index = square_grid_index(x, y, x_step, y_step, hexagonal)
    measured = index >= 0
    take = np.where(measured, index, 0)

    phases, phase_of_id = [], {}
    for phase_id, phase in crystal_map.phases:
        if int(phase_id) < 0:
            continue
        point_group = phase.point_group
        phase_of_id[int(phase_id)] = len(phases)
        phases.append({"name": str(phase.name or f"phase {phase_id}"),
                       "point_group": point_group.name if point_group is not None else "1"})
    if not phases:
        raise ValueError("the file names no phase")

    ids = np.asarray(crystal_map.phase_id, int)
    phase_per_point = np.array([phase_of_id.get(int(i), -1) for i in ids], np.int16)
    phase_index = np.where(measured, phase_per_point[take], -1).astype(np.int16)

    rotations = np.asarray(crystal_map.rotations.data, np.float32)
    rows, columns = index.shape
    quats = rotations[take].reshape(rows, columns, 1, 4)
    quats[~measured] = Rotation.identity().data.astype(np.float32)

    quality = []
    for column, label in QUALITY_COLUMNS:
        values = crystal_map.prop.get(column)
        if values is None:
            continue
        values = np.asarray(values, np.float32)
        if values.size == 0 or np.all(values == values[0]):
            continue                  # a constant column draws a blank chip
        mapped = np.where(measured, values[take], np.nan).astype(np.float32)
        quality.append((label, mapped))

    # The resampled hexagonal grid is square, at the x step.
    steps = (x_step, x_step if hexagonal else y_step)
    grid = grid_signal((rows, columns), steps, str(crystal_map.scan_unit or "um"),
                       title=os.path.splitext(os.path.basename(path))[0])

    confidence = next((m for label, m in quality if label == "CI"), None)
    corr = (np.nan_to_num(confidence) if confidence is not None
            else (phase_index >= 0).astype(np.float32))
    orientation_map = SpyDEOrientationMap(
        quats=quats,
        corr=corr.reshape(rows, columns, 1).astype(np.float32),
        phase_idx=phase_index.reshape(rows, columns, 1),
        mirror=np.ones((rows, columns, 1), np.int8),
        phases=phases,
        nav_axes=list(grid.axes_manager.navigation_axes),
        params={"action": "Open orientation file",
                "file": os.path.basename(path),
                "hexagonal_grid": hexagonal},
    )
    return OrientationFile(orientation_map, phase_index, grid, quality,
                           hexagonal=hexagonal)


class _PhaseResult:
    """What :func:`vector_orientation_om.phase_views` reads from a result:
    the phases, the phase per position, and where something was indexed."""

    def __init__(self, opened: OrientationFile):
        self.phases_meta = opened.orientation_map.phases
        self.phase_idx = opened.phase_index
        self.residual = np.where(opened.phase_index >= 0, 0.0, np.nan)


def grid_signal(shape, steps, units: str, title: str = ""):
    """A data-free signal whose navigation axes are a ``(rows, columns)``
    grid at ``(x, y)`` *steps*, so a map drawn over it reads in the file's
    units with a scale bar."""
    import hyperspy.api as hs

    signal = hs.signals.BaseSignal(np.zeros(shape, np.uint8)).T
    for axis, name, step in zip(signal.axes_manager.navigation_axes, ("x", "y"), steps):
        axis.scale, axis.units, axis.name = float(step), units, name
    signal.metadata.General.title = title
    return signal


def open_orientation_file(session, path: str):
    """Open *path* as an orientation-map window. Returns the window's tree."""
    from spyde.actions.commit import add_map_views, commit_result_tree
    from spyde.actions.vector_orientation_om import (
        _add_phase_chips, _phase_legend,
    )

    opened = read_orientation_file(path)
    orientation_map = opened.orientation_map
    reference = opened.grid
    title = reference.metadata.General.title
    phase_result = _PhaseResult(opened)
    legend = _phase_legend(phase_result)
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
        on_tree=_attach, source_signal=reference,
    )
    _add_phase_chips(tree, reference, phase_result, ipf)
    add_map_views(session, tree, opened.quality, source_signal=reference)

    indexed = float(np.mean(opened.phase_index >= 0))
    phases = ", ".join(f"{entry['name']} {entry['fraction']:.0%}" for entry in legend)
    resampled = " (hexagonal grid, resampled to square)" if opened.hexagonal else ""
    emit_status(f"Opened {os.path.basename(path)}: {indexed:.0%} indexed — "
                f"{phases}{resampled}")
    return tree
