"""Reading a crystal phase from a ``.cif``, with its atoms where the file put them.

``orix.crystal_map.Phase.from_cif`` re-expresses the structure in orix's own
Cartesian frame (``a`` along x, ``c*`` along z) by moving the lattice into that
frame while keeping each atom's Cartesian position. For a cell whose ``a`` is
not already along x in the parser's frame — every hexagonal, trigonal and
monoclinic/triclinic cell — the lattice turns and the atoms do not, so their
fractional coordinates come out wrong. Hexagonal BaTiO3 (COD 2009488) puts
Ba at (0.577, 0.577, z) instead of (1/3, 2/3, z), and the structure no longer
has the symmetry of its own space group.

Fractional coordinates do not depend on the Cartesian frame, so the file's own
fractions are the right ones in orix's frame too. Restoring them is a no-op for
the cells orix does not turn (cubic, tetragonal, orthorhombic) and stays a no-op
if orix moves the atoms itself one day.

A file in P1 that lists every atom of the cell (what VESTA writes when asked to
export a structure without its symmetry) claims no symmetry at all, while the
atoms may well be cubic. Read literally, the phase's point group is 1: there is
no fundamental zone to reduce orientations to, the template library is 24 to 48
times larger, and every symmetry-equivalent orientation is a separate answer.
So the symmetry is found from the atoms instead (spglib), the structure is
re-set in that space group's standard cell, and the phase carries a note saying
so: the person sees "symmetry found from atoms: Im-3m (229)" rather than a
silent change to what their file said.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np


def phase_from_cif(path):
    """An orix ``Phase`` read from the ``.cif`` at *path*, named after the file,
    with the atoms' fractional coordinates exactly as the file gives them."""
    from diffpy.structure.parsers import p_cif
    from orix.crystal_map import Phase

    path = Path(path)
    parser = p_cif.P_cif()
    read = getattr(parser, "parse_file", None) or parser.parseFile
    structure = read(str(path))
    space_group = getattr(getattr(parser, "spacegroup", None), "number", None)
    if space_group is None:
        warnings.warn(f"Could not read the space group from {str(path)!r}")
    note = None
    if space_group in (None, 1):
        found = _symmetry_from_atoms(structure)
        if found is not None:
            space_group, structure, note = found
    phase = Phase(path.stem, space_group, structure=structure)
    for atom, as_read in zip(phase.structure, structure):
        atom.xyz = np.array(as_read.xyz, dtype=float)
    phase.symmetry_note = note
    return phase


def symmetry_note(phase) -> str | None:
    """What :func:`phase_from_cif` worked out about the phase's symmetry that
    its file did not say ("symmetry found from atoms: Im-3m (229)"), or None."""
    note = getattr(phase, "symmetry_note", None)
    return f"{phase.name}: {note}" if note else None


def symmetry_notes(phases) -> str | None:
    """:func:`symmetry_note` for each phase that has one, joined; or None."""
    notes = [note for note in map(symmetry_note, phases) if note]
    return "; ".join(notes) or None


#: How far (in Å) an atom may sit from its symmetric position and still count
#: as on it. A CIF gives fractions to four or five places; over a cell of a few
#: Å that is about 1e-4 Å, so 1e-3 Å recovers symmetry the file only rounded
#: away while staying far below any real distortion.
SYMMETRY_TOLERANCE = 1e-3


def _symmetry_from_atoms(structure):
    """``(space group number, structure in its standard cell, note)`` for a
    structure read as P1, or None when it really is P1 or cannot be told.

    Atoms are told apart by element, occupancy and displacement, so a site
    that differs from another only in those is never merged into it.
    """
    try:
        import spglib
    except ImportError:
        return None
    from diffpy.structure import Atom, Lattice, Structure

    if len(structure) == 0:
        return None
    kinds: list[tuple] = []
    types = []
    for atom in structure:
        kind = (str(atom.element), float(atom.occupancy),
                tuple(np.round(np.asarray(atom.U, dtype=float).ravel(), 6)))
        if kind not in kinds:
            kinds.append(kind)
        types.append(kinds.index(kind) + 1)
    cell = (np.asarray(structure.lattice.base, dtype=float),
            np.array([atom.xyz for atom in structure], dtype=float),
            np.array(types, dtype=int))
    dataset = spglib.get_symmetry_dataset(cell, symprec=SYMMETRY_TOLERANCE)
    if dataset is None or int(dataset.number) <= 1:
        return None

    std_lattice = np.asarray(dataset.std_lattice, dtype=float)
    lengths = np.linalg.norm(std_lattice, axis=1)

    def angle(i, j):
        cosine = np.dot(std_lattice[i], std_lattice[j]) / (lengths[i] * lengths[j])
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    lattice = Lattice(*lengths, angle(1, 2), angle(0, 2), angle(0, 1))
    templates = {}
    for atom, kind in zip(structure, types):
        templates.setdefault(kind, atom)
    atoms = []
    for xyz, kind in zip(dataset.std_positions, dataset.std_types):
        template = templates[int(kind)]
        atom = Atom(template)
        atom.xyz = np.mod(np.asarray(xyz, dtype=float), 1.0)
        atoms.append(atom)
    standard = Structure(atoms, lattice=lattice)
    symbol = str(dataset.international).strip()
    return int(dataset.number), standard, (
        f"symmetry found from atoms: {symbol} ({int(dataset.number)})")
