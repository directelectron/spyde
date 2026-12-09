"""EDAX UP — EDAX TSL's binary EBSD pattern files (``.up1``, ``.up2``).

**This package is shaped as a RosettaSciIO plugin, not as SpyDE code**, the
same way :mod:`spyde.external.rsciio_csb` is: ``__init__.py`` re-exporting
``file_reader``, the implementation in ``_api.py`` and the scan-grid helpers it
shares with orientation files in ``_grid.py``, and a ``specifications.yaml``.
Moving it upstream is a directory copy plus deleting SpyDE's runtime
registration (:mod:`spyde.external.rosettasciio.edax_format`).

Nothing in here imports SpyDE. Keep it that way.
"""
from ._api import file_reader

__all__ = [
    "file_reader",
]


def __dir__():
    return sorted(__all__)
