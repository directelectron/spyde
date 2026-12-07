"""The pattern center of an EBSD scan: read, edited and drawn from Plot Control.

The pattern center is kept as de-ebsd keeps it, in the scan's metadata, and
read through its ``read_setup``: the metadata, then the detector recorded with
the scan, then the default. Indexing, strain and the phase viewer read it the
same way, so an edit here reaches all of them.

It is in Bruker's convention, as shares of the screen: x from the left and y
from the top, as shares of the pattern's width and height, and z, the
screen's distance, as a share of its height. It is not the detector axes'
offset, which stays an ordinary calibration. Binning keeps the shares; a crop
of the detector does not, so :func:`crop` converts them to keep the center on
the same pixel.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

#: Pattern-center fields, in the order the dock shows them.
FIELDS = ("pc_x", "pc_y", "pc_z")
#: The cross is Autopilot's purple, as the EBSD Strain wizard draws it.
COLOR = "#c678dd"
#: Half the cross's arm, as a share of the pattern's width.
CROSS_ARM = 0.04
OVERLAY_NAME = "pattern_center"


def has_pattern_center(signal) -> bool:
    """True for an EBSD scan: 2-D patterns of the EBSD signal type, the type
    the EBSD actions are offered on. Any SEM image carries SEM metadata, so
    the microscope alone does not make a signal one."""
    try:
        return (signal.axes_manager.signal_dimension == 2
                and getattr(signal, "_signal_type", "") == "EBSD")
    except Exception as e:
        log.debug("pattern-center check failed: %s", e)
        return False


def read(signal) -> tuple[float, float, float]:
    """``(pc_x, pc_y, pc_z)`` as indexing and strain will use it; de-ebsd's
    defaults for a signal that is not an EBSD scan and so records none."""
    from de_ebsd.pipeline.ebsd.microscope import FIELDS as SETUP_FIELDS, read_setup

    values = read_setup(signal).values
    defaults = {field.key: field.default for field in SETUP_FIELDS["SEM"]}
    return tuple(float(values.get(key, defaults[key])) for key in FIELDS)


#: What an edit :func:`valid` refuses is told.
REFUSED = "The pattern center must be a finite number, and its distance (z) above zero"


def valid(field: str, value: float) -> bool:
    """A value indexing can use: finite, and for ``pc_z``, the screen's
    distance, above zero."""
    return bool(np.isfinite(value)) and (field != "pc_z" or value > 0)


def write(signal, values: dict) -> None:
    """Record pattern-center fields (``{"pc_x": ...}``) in *signal*'s metadata."""
    from de_ebsd.pipeline.ebsd.microscope import write_field

    for key, value in values.items():
        if key in FIELDS:
            write_field(signal, "SEM", key, float(value))


#: Where a pattern center came from, as the dock and the indexing caret say it:
#: recorded with the scan, typed or nudged in the app, fitted to the patterns,
#: or no one's: de-ebsd's default, a guess to check.
SOURCES = ("file", "edited", "found", "default")


def write_tree(tree, values: dict, source: str = "edited") -> None:
    """Record pattern-center fields on every node of *tree* that has one, and
    that they came from *source* (one of :data:`SOURCES`).

    A binned node keeps the same shares, so one value holds for all of them."""
    for node in tree.walk():
        if has_pattern_center(node.signal):
            write(node.signal, values)
    tree._pattern_center_source = source


def source(tree, signal) -> str:
    """Where *signal*'s pattern center came from: the last write to *tree*
    in this session, else ``"file"`` when the scan records any of it and
    ``"default"`` when it records none."""
    written = getattr(tree, "_pattern_center_source", None)
    if written in SOURCES:
        return written
    from de_ebsd.pipeline.ebsd.microscope import read_setup

    sources = read_setup(signal).sources
    return "default" if all(sources.get(key) == "default" for key in FIELDS) else "file"


def changed(session, tree) -> None:
    """Tell everything that shows *tree*'s pattern center that it moved: the
    dock's row, the cross, the EBSD Strain caret and the EBSD Indexing caret's
    bands, so all of them draw the one value."""
    from spyde.drawing.overlays import refresh_overlays_for

    refresh_overlays_for(tree)
    emit_axes = getattr(session, "_emit_axes", None)
    if emit_axes is not None:
        emit_axes(tree)
    strain = getattr(tree, "_ebsd_strain", None)
    if strain is not None:
        strain.emit_setup()
    indexing = getattr(tree, "_ebsd_wizard", None)
    if indexing is not None and getattr(indexing, "overlay", None) is not None:
        center = read(tree.root)
        if tuple(indexing.pc) != center:
            indexing.pc = center
            from spyde.actions.ebsd_overlay import set_ebsd_refine_params
            from spyde.actions.lifecycle import run_on_worker

            run_on_worker(session, lambda: set_ebsd_refine_params(
                tree, indexing.overlay, pc=center), name="ebsd-pattern-center")


def crop(source, cropped, columns: slice, rows: slice) -> None:
    """Record on *cropped* the pattern center of *source*, converted for the
    detector cut to *columns* and *rows* (pixel slices of *source*'s pattern),
    so it stays on the same pixel."""
    if not has_pattern_center(source):
        return
    width, height = (int(axis.size) for axis in source.axes_manager.signal_axes)
    left, right, _ = columns.indices(width)
    top, bottom, _ = rows.indices(height)
    new_width, new_height = right - left, bottom - top
    if new_width <= 0 or new_height <= 0:
        return
    pc_x, pc_y, pc_z = read(source)
    write(cropped, {"pc_x": (pc_x * width - left) / new_width,
                    "pc_y": (pc_y * height - top) / new_height,
                    "pc_z": pc_z * height / new_height})


def cross(pc_x: float, pc_y: float, frame_shape) -> np.ndarray:
    """``(2, 2, 2)`` the two arms of a cross at the pattern center, in image
    pixels, for a pattern of *frame_shape* ``(rows, columns)``.

    Bruker's shares are measured from the screen's edge; image pixels are
    centered on whole numbers, half a pixel in."""
    rows, columns = frame_shape
    x, y = pc_x * columns - 0.5, pc_y * rows - 0.5
    arm = CROSS_ARM * columns
    return np.array([[[x - arm, y], [x + arm, y]], [[x, y - arm], [x, y + arm]]], np.float32)


def shown(tree, signal) -> bool:
    """True when the cross is drawn on *signal*: one drawn on another node of
    the tree is not on screen once the window shows this one."""
    return (getattr(tree, "_pattern_center_overlay", None) is not None
            and getattr(tree, "_pattern_center_signal", None) is signal)


def show(tree, signal, on: bool) -> None:
    """Draw the pattern center as a cross on the windows showing *signal*, or
    take it off. The cross reads the pattern center on every repaint, so an
    edit moves it."""
    from spyde.drawing.overlay_node import NavigationPosition

    node = getattr(tree, "_pattern_center_overlay", None)
    if node is not None:
        try:
            tree.remove_overlay(node)
        except Exception as e:
            log.debug("removing the pattern-center cross failed: %s", e)
        tree._pattern_center_overlay = None
        tree._pattern_center_signal = None
    if not on or not has_pattern_center(signal):
        return
    frame_shape = tuple(int(axis.size) for axis in signal.axes_manager.signal_axes)[::-1]

    def center_cross(position):
        pc_x, pc_y, _ = read(signal)
        return {"center": cross(pc_x, pc_y, frame_shape)}

    tree._pattern_center_overlay = tree.add_overlay(
        signal, center_cross, name=OVERLAY_NAME, source=False,
        groups={"center": ("lines", {"edgecolors": COLOR, "linewidths": 1.5})},
        iterating={"position": NavigationPosition()})
    tree._pattern_center_signal = signal
