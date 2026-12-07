"""A ``.cif`` in P1 that lists every atom of a symmetric cell builds a library.

Reported as "Generate Library failed: zero-size array to reduction operation
minimum which has no identity", from both orientation wizards, for VESTA
exports of bcc Nb and fcc Cu: space group P1 with every atom of the
conventional cell written out. Read literally the phase has point group 1,
which has no fundamental sector, and the IPF panel sized itself from the min
of an empty outline.

The symmetry is now found from the atoms, so these files build exactly the
library their symmetric spelling builds, and the person is told it was found.
A structure that really is triclinic stays in point group 1 and still builds.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase", reason="quantem's crystal.py needs ase + spglib")
pytest.importorskip("spglib", reason="the symmetry is found with spglib")

from spyde.tests.migrated.conftest import close_session, make_session  # noqa: E402
from spyde.tests.migrated.test_cif_phases import _generate  # noqa: E402
from spyde.tests.migrated.test_vector_orientation_om import (  # noqa: E402
    _make_vectors_tree, _wait,
)

_HEADER = """data_{name}
_cell_length_a {a}
_cell_length_b {b}
_cell_length_c {c}
_cell_angle_alpha {alpha}
_cell_angle_beta {beta}
_cell_angle_gamma {gamma}
_symmetry_space_group_name_H-M '{symbol}'
_symmetry_Int_Tables_number {number}
{operations}loop_
_atom_site_label
_atom_site_occupancy
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_B_iso_or_equiv
_atom_site_type_symbol
"""


def _write_cif(directory, name, cell, symbol, number, atoms) -> str:
    """A minimal ``.cif``. With ``number`` 1 it carries only the identity
    operation, the way VESTA writes a structure exported without symmetry;
    otherwise the reader expands the Hermann-Mauguin symbol."""
    a, b, c, alpha, beta, gamma = cell
    operations = "loop_\n_symmetry_equiv_pos_as_xyz\n'x, y, z'\n" if number == 1 else ""
    text = _HEADER.format(name=name, a=a, b=b, c=c, alpha=alpha, beta=beta,
                          gamma=gamma, symbol=symbol, number=number,
                          operations=operations)
    for i, (element, x, y, z) in enumerate(atoms, 1):
        text += f"{element}{i} 1.0 {x} {y} {z} 1.0 {element}\n"
    path = directory / f"{name}.cif"
    path.write_text(text)
    return str(path)


NB = 3.32239
CU = 3.61505

#: name → (P1 file contents, symmetric file contents, space group, symbol)
STRUCTURES = {
    "Nb": (((NB,) * 3 + (90,) * 3, [("Nb", 0, 0, 0), ("Nb", 0.5, 0.5, 0.5)]),
           ((NB,) * 3 + (90,) * 3, "I m -3 m", 229, [("Nb", 0, 0, 0)]),
           229, "Im-3m"),
    "Cu": (((CU,) * 3 + (90,) * 3, [("Cu", 0, 0, 0), ("Cu", 0, 0.5, 0.5),
                                    ("Cu", 0.5, 0, 0.5), ("Cu", 0.5, 0.5, 0)]),
           ((CU,) * 3 + (90,) * 3, "F m -3 m", 225, [("Cu", 0, 0, 0)]),
           225, "Fm-3m"),
}


@pytest.fixture(scope="module")
def cifs(tmp_path_factory):
    """name → (P1 path, symmetric path), plus "triclinic" → a P1 path."""
    directory = tmp_path_factory.mktemp("cif")
    paths = {}
    for name, ((cell, atoms), (sym_cell, symbol, number, sym_atoms), _, _) \
            in STRUCTURES.items():
        paths[name] = (
            _write_cif(directory, f"{name}_P1", cell, "P 1", 1, atoms),
            _write_cif(directory, f"{name}_symmetric", sym_cell, symbol, number,
                       sym_atoms),
        )
    # Three different elements at general positions in a triclinic cell: no
    # operation but the identity maps it onto itself.
    paths["triclinic"] = _write_cif(
        directory, "triclinic_P1", (4.1, 4.7, 5.3, 81.0, 94.0, 103.0), "P 1", 1,
        [("Fe", 0.0, 0.0, 0.0), ("Ni", 0.31, 0.17, 0.43), ("Cr", 0.62, 0.71, 0.13)])
    return paths


class TestTheSymmetryIsFoundFromTheAtoms:
    @pytest.mark.parametrize("name", sorted(STRUCTURES))
    def test_the_phase_has_the_cubic_space_group(self, name, cifs):
        from spyde.crystal_phase import phase_from_cif, symmetry_note
        p1, symmetric = cifs[name]
        _, _, number, symbol = STRUCTURES[name]
        found, read = phase_from_cif(p1), phase_from_cif(symmetric)
        assert found.space_group.number == number
        assert found.point_group.name == "m-3m"
        assert symbol in symmetry_note(found)
        assert symmetry_note(read) is None
        assert np.allclose(found.structure.lattice.abcABG(),
                           read.structure.lattice.abcABG())
        assert len(found.structure) == len(read.structure)

    def test_a_triclinic_structure_stays_triclinic(self, cifs):
        from spyde.crystal_phase import phase_from_cif, symmetry_note
        phase = phase_from_cif(cifs["triclinic"])
        assert phase.space_group.number == 1
        assert phase.point_group.name == "1"
        assert symmetry_note(phase) is None
        assert len(phase.structure) == 3


def _quaternions(path, resolution=4.0):
    from spyde.actions.orientation_compute import (
        generate_library_from_phases, template_tables,
    )
    from spyde.crystal_phase import phase_from_cif
    sim = generate_library_from_phases([phase_from_cif(path)], 200.0, resolution,
                                       1e-4, 1.0)
    return template_tables(sim)[0]


class TestTheDenseLibrary:
    @pytest.mark.parametrize("name", sorted(STRUCTURES))
    def test_it_is_the_library_of_the_symmetric_file(self, name, cifs):
        p1, symmetric = cifs[name]
        found, read = _quaternions(p1), _quaternions(symmetric)
        assert found.shape[0] > 0
        assert found.shape == read.shape
        # q and -q are the same rotation.
        dots = np.abs(np.sum(np.asarray(found, float) * np.asarray(read, float), axis=1))
        assert np.all(dots > 1 - 1e-6)

    def test_a_triclinic_structure_builds_in_point_group_one(self, cifs):
        assert _quaternions(cifs["triclinic"], resolution=20.0).shape[0] > 0


class TestTheInversePoleFigureOfPointGroupOne:
    def test_the_outline_is_the_whole_hemisphere(self, cifs):
        from spyde.actions.ipf_refine import build_phase_ipf_geometry
        from spyde.crystal_phase import phase_from_cif
        from spyde.signals.orientation_map import ipf_triangle_xy
        phase = phase_from_cif(cifs["triclinic"])
        edges, label_xy, labels = ipf_triangle_xy(phase)
        assert edges.shape[0] > 0
        assert np.allclose(np.hypot(edges[:, 0], edges[:, 1]), 1.0)
        assert label_xy.shape == (0, 2) and labels == []
        (info,) = build_phase_ipf_geometry([phase])
        assert np.all(np.isfinite(info["mins"])) and np.all(info["maxs"] > info["mins"])


@pytest.fixture(scope="module")
def session():
    session = make_session()
    try:
        yield session
    finally:
        close_session(session)


@pytest.fixture(scope="module")
def vectors_tree(session):
    return _make_vectors_tree(session)


class TestTheVectorWizard:
    @pytest.mark.parametrize("name", sorted(STRUCTURES))
    def test_the_p1_file_builds_the_symmetric_library(
            self, name, cifs, session, vectors_tree, monkeypatch):
        p1, symmetric = cifs[name]
        found = _generate(session, vectors_tree, monkeypatch, p1, 4.0).library_ready()
        assert found["ok"], found
        assert STRUCTURES[name][3] in found["note"]
        read = _generate(session, vectors_tree, monkeypatch, symmetric, 4.0).library_ready()
        assert read["ok"], read
        assert found["n_templates"] == read["n_templates"] > 0

    def test_a_triclinic_structure_builds(self, cifs, session, vectors_tree, monkeypatch):
        ready = _generate(session, vectors_tree, monkeypatch, cifs["triclinic"],
                          12.0).library_ready()
        assert ready["ok"], ready
        assert ready["n_templates"] > 0


class TestTheDenseWizard:
    def _generate(self, session, cif, monkeypatch):
        import spyde.actions.orientation_action as om
        from spyde.tests.migrated.test_orientation_wizard import (
            _calibrated_4d, _signal_plot,
        )
        from spyde.tests.migrated.conftest import _settle
        sent = []
        monkeypatch.setattr(om, "emit", sent.append)
        monkeypatch.setattr(om, "emit_error", lambda *a, **k: None)
        session._add_signal(_calibrated_4d())
        _settle(session)
        src = _signal_plot(session)
        om.om_generate_library(session, src, {
            "cif_path": cif, "accelerating_voltage": 200.0,
            "resolution": 10.0, "minimum_intensity": 1e-4,
        })

        def ready():
            return next((m for m in sent if m.get("type") == "om_library_ready"), None)

        assert _wait(ready, timeout=180), "the library build never answered"
        return ready()

    def test_the_p1_file_builds_with_its_symmetry_noted(self, cifs, monkeypatch):
        session = make_session()
        try:
            ready = self._generate(session, cifs["Nb"][0], monkeypatch)
        finally:
            close_session(session)
        assert ready["ok"], ready
        assert ready["n_templates"] > 0
        assert "Im-3m" in ready["note"]
