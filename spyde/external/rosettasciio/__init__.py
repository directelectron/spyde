"""
spyde.external.rosettasciio — patches / read-path verification for RosettaSciIO
(the ``.mrc`` / ``.tif`` / ``.hspy`` reader stack).

History: SpyDE used to pin a ``cssfrancis/rosettasciio@win32-binary-read`` fork
for a fast MRC read. As of the current pyproject.toml that fork is DROPPED — we
resolve stock ``rosettasciio[hdf5,image]>=0.14.0`` from PyPI, whose
``memmap_distributed`` (``np.memmap`` + ``dask.map_blocks(slice_memmap)``) already
gives a fast per-chunk lazy read (measured ~6 ms cold / ~3 ms warm per 256x256
frame on an 11 GB in-situ .mrc — see :mod:`spyde.external.rosettasciio.mrc`).

Modules:
* :mod:`~spyde.external.rosettasciio.mrc` — VERIFIES the stock fast MRC read is
  active (no monkeypatch needed with 0.14.0); logs a warning if a future
  rosettasciio drops ``memmap_distributed`` so the slow path can be spotted.
* :mod:`~spyde.external.rosettasciio.tiff` — home for the per-page lazy TIFF
  chunking patch (rsciio's lazy TIFF returns ONE monolithic chunk). Currently a
  documented no-op in this branch — see the module docstring.
* :mod:`~spyde.external.rosettasciio.csb_format` — ADDS a format rather than
  patching one: registers the Direct Electron ``.csb`` centroid-stream reader
  (:mod:`spyde.external.rsciio_csb`, written as a drop-in rsciio plugin) so
  ``hs.load`` dispatches ``.csb`` to it. Deleted when that plugin lands in
  rosettasciio proper.
* :mod:`~spyde.external.rosettasciio.edax_format` — ADDS EDAX's ``.up1``/``.up2``
  EBSD pattern files the same way (:mod:`spyde.external.rsciio_edax`).
* :mod:`~spyde.external.rosettasciio.de5` — makes the EMD reader accept Direct
  Electron ``.de5`` files: flattens their ``(N, 1)`` axis arrays (otherwise a
  ``TypeError``) and restores the datacube's stored scan-first order with the
  scan axes as navigation (otherwise a transposed, signal-only array).
"""
from __future__ import annotations

from spyde.external import register
from spyde.external.rosettasciio.csb_format import apply as _apply_csb
from spyde.external.rosettasciio.de5 import apply as _apply_de5
from spyde.external.rosettasciio.edax_format import apply as _apply_edax
from spyde.external.rosettasciio.mrc import apply as _apply_mrc
from spyde.external.rosettasciio.tiff import apply as _apply_tiff

register("rosettasciio", _apply_mrc)
register("rosettasciio", _apply_tiff)
register("rosettasciio", _apply_csb)
register("rosettasciio", _apply_de5)
register("rosettasciio", _apply_edax)

__all__ = ["_apply_mrc", "_apply_tiff", "_apply_csb", "_apply_de5", "_apply_edax"]
