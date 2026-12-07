"""Find an EBSD scan's pattern center from its own patterns, from the EBSD
Indexing caret's PC tab.

The fit is de-ebsd's (:mod:`de_ebsd.pipeline.ebsd.calibrate`), the one the
phase viewer's "Solve from data" runs: one center shared by several patterns
at different orientations, each orientation refined with it, against the
phase's dynamical master pattern. The master is simulated for the sample's
recorded tilt, so the electrons leave through the real, tilted surface. The
fit starts at the scan's current pattern center; when that start is too far
off for the fit to trust its answer, the search around it runs, and then the
search everywhere.

What this module adds is the choice of patterns and where the answer goes.
The patterns are the ones picked at the navigator's crosshair, or, with none
picked, the clearest of a grid spread over the scan. A trusted answer is
written to the tree's one pattern center (:mod:`spyde.actions.pattern_center`),
the value Plot Control's row, the strain caret and indexing all read, and the
one it replaced is kept so the caret can put it back.
"""
from __future__ import annotations

import logging

import numpy as np

from de_shell.ipc import emit, emit_status
from spyde.actions.context import src_plot_tree
from spyde.backend.error_details import emit_error

log = logging.getLogger(__name__)

#: The automatic choice reads a grid this many positions on a side, spread over
#: the scan, and keeps the clearest :data:`AUTO_PATTERNS` of them. Spread, so
#: the patterns come from different grains: one orientation alone cannot tell
#: a moved center from a turned crystal.
AUTO_GRID = 7
#: At least de-ebsd's MIN_PATTERNS_FOR_STATIC, so the detector's fixed profile
#: is measured from the patterns themselves.
AUTO_PATTERNS = 16
#: Fewer picked patterns than this cannot separate the center from the
#: orientations reliably.
MIN_PICKED = 4


def band_contrast(frame) -> float:
    """How clearly *frame* shows Kikuchi bands: its modulation about the smooth
    background, times the share of that modulation that lies along straight
    lines (de-ebsd's ``kikuchi_measures``, counting noise taken out of both)."""
    from de_ebsd.pipeline.ebsd.calibrate import kikuchi_measures

    straightness, contrast, _ = kikuchi_measures(frame)
    return float(straightness * contrast)


def auto_positions(signal, count: int = AUTO_PATTERNS, grid: int = AUTO_GRID) -> list[tuple]:
    """The *count* positions (hyperspy order, x first) of the clearest patterns
    on a *grid* spread over *signal*'s scan, clearest first. Reads one frame at
    a time."""
    from de_ebsd.pipeline.ebsd.calibrate import calibration_positions, read_patterns

    candidates = calibration_positions(signal.axes_manager.navigation_shape, grid=grid)
    patterns = read_patterns(signal, candidates)
    contrast = np.array([band_contrast(frame) for frame in patterns])
    order = np.argsort(-contrast, kind="stable")[:count]
    return [candidates[i] for i in order]


def find_pattern_center(signal, cif_path: str, voltage_kv: float, positions, *,
                        master=None, progress=None):
    """The pattern center shared by *signal*'s patterns at *positions*, fitted
    from the center the scan records, as a de-ebsd ``Calibration``.

    *master* is the phase's dynamical master pattern at *voltage_kv* and the
    scan's sample tilt, simulated when not given. *progress* ``(stage, done,
    total)`` is told what is running; ``total`` is 0 while it cannot count."""
    import torch
    from de_ebsd.pipeline.ebsd.calibrate import (
        read_patterns, search_pattern_centre, solve_pattern_centre,
    )
    from de_ebsd.pipeline.ebsd.microscope import read_setup
    from spyde.actions import pattern_center
    from spyde.actions.phase_viewer import simulate_master
    from spyde.crystal_phase import phase_from_cif
    from spyde.device_lock import accelerator_lock

    def tell(stage, done=0, total=0):
        if progress is not None:
            progress(stage, done, total)

    setup = dict(read_setup(signal).values)
    start = pattern_center.read(signal)
    setup.update(zip(pattern_center.FIELDS, start))
    point_group = phase_from_cif(cif_path).point_group
    if master is None:
        tell("master")
        master = simulate_master(cif_path, voltage_kv, setup["sample_tilt"])
    tell("reading")
    patterns = read_patterns(signal, positions)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tell("fitting")
    with accelerator_lock(device):
        found = solve_pattern_centre(patterns, master, setup, point_group,
                                     device=device, positions=positions)
        if found.trusted:
            return found
        log.info("pattern center: the fit from %s is not trusted (%.2f); searching",
                 start, found.fit)
        return search_pattern_centre(
            patterns, master, setup, point_group, device=device, positions=positions,
            start=start, progress=lambda done, total: tell("searching", done, total))


# ── the staged handlers ─────────────────────────────────────────────────────

def _points(tree) -> list:
    points = getattr(tree, "_pattern_center_points", None)
    if points is None:
        points = tree._pattern_center_points = []
    return points


def _emit_points(window_id, tree) -> None:
    emit({"type": "ebsd_pc_points", "window_id": window_id,
          "points": [list(point) for point in _points(tree)],
          "nav_shape": [int(n) for n in tree.root.axes_manager.navigation_shape]})


def _crosshair(src):
    """The navigator crosshair's position (x, y) driving *src*, or None."""
    selector = getattr(src, "parent_selector", None)
    indices = getattr(selector, "current_indices", None)
    if indices is None:
        return None
    indices = np.atleast_2d(np.asarray(indices))
    if indices.ndim > 2 or indices.size == 0:
        return None
    return tuple(int(v) for v in np.rint(indices.mean(axis=0)))


def ebsd_pc_points(session, plot, payload) -> None:
    """The patterns the center is found from: ``op`` ``"add"`` the one under
    the navigator's crosshair, ``"clear"`` them all (back to the automatic
    choice), or ``"get"``. Always answers with ``ebsd_pc_points``."""
    src, tree = src_plot_tree(session, plot)
    if tree is None:
        return
    window_id = getattr(src, "window_id", None) or payload.get("window_id")
    points = _points(tree)
    op = payload.get("op", "get")
    if op == "add":
        point = _crosshair(src)
        if point is None:
            emit_error("Find pattern center: no crosshair on the navigator to pick from")
        elif point not in points:
            points.append(point)
    elif op == "clear":
        points.clear()
    _emit_points(window_id, tree)


def ebsd_find_pattern_center(session, plot, payload) -> None:
    """Find the pattern center from the picked patterns, or the clearest ones,
    and write it to the scan when the fit can be trusted. Streams
    ``ebsd_pc_progress`` and answers with ``ebsd_pc_found``."""
    from de_ebsd.pipeline.ebsd.calibrate import MIN_FIT
    from de_ebsd.pipeline.ebsd.microscope import read_setup
    from spyde.actions import pattern_center
    from spyde.actions.lifecycle import run_on_worker

    src, tree = src_plot_tree(session, plot)
    window_id = getattr(src, "window_id", None) or payload.get("window_id")

    def refuse(text):
        emit_error(text)
        emit({"type": "ebsd_pc_found", "window_id": window_id, "ok": False, "error": text})

    if src is None or tree is None:
        refuse("Find pattern center: no active dataset")
        return
    root = tree.root
    cif_path = payload.get("cif_path") or ""
    if not pattern_center.has_pattern_center(root):
        refuse("Find pattern center needs an EBSD scan")
        return
    if not cif_path:
        refuse("Find pattern center needs a phase with a structure (.cif)")
        return
    picked = list(_points(tree))
    if picked and len(picked) < MIN_PICKED:
        refuse(f"Find pattern center: pick at least {MIN_PICKED} patterns, "
               f"or clear them to choose automatically")
        return
    voltage = float(payload.get("accelerating_voltage")
                    or read_setup(root).values.get("beam_energy", 20.0))
    sample_tilt = float(read_setup(root).values["sample_tilt"])
    masters = getattr(tree, "_ebsd_masters", None)
    if masters is None:
        masters = tree._ebsd_masters = {}
    key = (cif_path, voltage, sample_tilt)
    stages = {"master": "simulating the master pattern", "choosing": "choosing patterns",
              "reading": "reading patterns", "fitting": "fitting",
              "searching": "searching around the start"}

    def progress(stage, done=0, total=0):
        emit({"type": "ebsd_pc_progress", "window_id": window_id, "stage": stage,
              "done": int(done), "total": int(total)})
        percent = f" {int(100 * done / total)}%" if total else "…"
        emit_status(f"Pattern center: {stages.get(stage, stage)}{percent}")

    def work():
        # The master is the slow part and depends only on the phase, the
        # voltage and the tilt, so a second Find reuses it.
        if key not in masters:
            from spyde.actions.phase_viewer import simulate_master
            progress("master")
            masters[key] = simulate_master(cif_path, voltage, sample_tilt)
        positions = picked
        if not positions:
            progress("choosing")
            positions = auto_positions(root)
        found = find_pattern_center(root, cif_path, voltage, positions,
                                    master=masters[key], progress=progress)
        return positions, found

    def done(result):
        positions, found = result
        previous = pattern_center.read(root)
        message = {"type": "ebsd_pc_found", "window_id": window_id, "ok": True,
                   "trusted": bool(found.trusted), "pc": [float(v) for v in found.pc],
                   "previous": [float(v) for v in previous], "fit": float(found.fit),
                   "fit_before": float(found.fit_before), "min_fit": float(MIN_FIT),
                   "positions": [list(p) for p in positions], "picked": bool(picked)}
        if found.trusted:
            tree._pattern_center_previous = (
                previous, pattern_center.source(tree, root))
            pattern_center.write_tree(tree, dict(zip(pattern_center.FIELDS, found.pc)),
                                      source="found")
            pattern_center.changed(session, tree)
            emit_status("Pattern center found: x {:.4f}, y {:.4f}, z {:.4f} (fit {:.2f})"
                        .format(*found.pc, found.fit))
        else:
            emit_status(f"Pattern center: the best fit, {found.fit:.2f}, is below "
                        f"{MIN_FIT}, so the center was left as it was")
        emit(message)

    def failed(error):
        emit_error(f"Find pattern center failed: {error}")
        emit({"type": "ebsd_pc_found", "window_id": window_id, "ok": False,
              "error": str(error)})

    emit_status("Pattern center: finding…")
    run_on_worker(session, work, name="ebsd-find-pattern-center",
                  on_done=done, on_error=failed)


def ebsd_revert_pattern_center(session, plot, payload) -> None:
    """Put back the pattern center the last Find replaced."""
    from spyde.actions import pattern_center

    src, tree = src_plot_tree(session, plot)
    previous = getattr(tree, "_pattern_center_previous", None) if tree is not None else None
    if previous is None:
        return
    values, source = previous
    tree._pattern_center_previous = None
    pattern_center.write_tree(tree, dict(zip(pattern_center.FIELDS, values)), source=source)
    pattern_center.changed(session, tree)
    emit({"type": "ebsd_pc_reverted", "window_id": getattr(src, "window_id", None),
          "pc": [float(v) for v in values]})
