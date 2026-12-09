"""
Register the EDAX ``.up1``/``.up2`` pattern reader with RosettaSciIO at runtime.

WHAT
    Appends a plugin spec for EDAX TSL's binary EBSD pattern files to
    ``rsciio.IO_PLUGINS``, pointing at :mod:`spyde.external.rsciio_edax`, so
    ``hs.load("scan.up2", lazy=True)`` resolves to its ``file_reader`` through
    the ordinary extension dispatch — the app's Open, ``spyde.api`` and the
    example catalogue alike.

WHY
    RosettaSciIO has no reader for them, and kikuchipy's is reachable only
    through ``kikuchipy.load`` (its plugin module is private), which reads a
    hexagonal scan as one long row and a version-1 file (what DE-Server writes)
    without its grid. As with :mod:`.csb_format`, the alternative —
    special-casing the extension in ``_session_files`` — would put format
    dispatch where it does not belong.

WHEN TO REMOVE
    When the plugin lands in RosettaSciIO as ``rsciio/edax_up/``: a directory
    copy of ``rsciio_edax``, whose ``specifications.yaml`` rsciio then discovers
    on its own; this module and its entry in ``__init__`` are deleted.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_applied = False

#: Mirrors rsciio_edax/specifications.yaml, for the reason csb_format gives;
#: `test_ebsd_files.py` asserts the two agree.
_SPEC = {
    "name": "EDAX_UP",
    "name_aliases": ["EDAX_binary", "UP2"],
    "description": ("EDAX TSL's binary EBSD pattern files: .up1 (8-bit) and .up2 "
                    "(16-bit) patterns after a short header, on a square or "
                    "hexagonal scan grid."),
    "full_support": False,
    "file_extensions": ["up1", "up2", "UP1", "UP2"],
    "default_extension": 1,
    "writes": False,
    "non_uniform_axis": False,
    "api": "spyde.external.rsciio_edax",
}


def apply() -> bool:
    """Append the EDAX spec to ``rsciio.IO_PLUGINS`` (idempotent)."""
    global _applied
    if _applied:
        return True
    try:
        import rsciio
    except Exception as e:                                  # pragma: no cover
        log.warning("spyde.external.rosettasciio.edax_format: rsciio import "
                    "failed (%s) — .up1/.up2 files will not open", e)
        return False
    plugins = getattr(rsciio, "IO_PLUGINS", None)
    if not isinstance(plugins, list):
        log.warning("spyde.external.rosettasciio.edax_format: rsciio.IO_PLUGINS "
                    "is %s, not a list — .up1/.up2 files will not open",
                    type(plugins).__name__)
        return False
    if not any(isinstance(p, dict) and p.get("name") == _SPEC["name"] for p in plugins):
        plugins.append(dict(_SPEC))
    _applied = True
    return True
