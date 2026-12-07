"""
test_diffraction_spots.py — which reflection each spot is, and which spots
get a label.

The spots must be de_ebsd's spots exactly — a label on the wrong spot is
worse than none — so :func:`indexed_spots` is pinned to
:func:`~de_ebsd.pipeline.ebsd.spots.spot_pixels` rather than to numbers
copied from it.
"""
import os

import numpy as np
import pytest
from diffpy.structure import Atom, Lattice, Structure
from orix.crystal_map import Phase

from de_ebsd.pipeline.ebsd import microscope
from de_ebsd.pipeline.ebsd.bands import euler_to_matrix, wavelength
from de_ebsd.pipeline.ebsd.spots import reflections_from_phase, spot_pixels
from spyde.actions.diffraction_spots import (
    LABEL_COUNT, choose_labels, indexed_reflections, indexed_spots, is_hexagonal,
    miller_label,
)

CIF = os.path.join(os.path.dirname(__file__), "..", "Silver__0011135.cif")


@pytest.fixture(scope="module")
def silver():
    return Phase.from_cif(CIF)


def _titanium():
    atoms = [Atom("Ti", [1 / 3, 2 / 3, 0.25]), Atom("Ti", [2 / 3, 1 / 3, 0.75])]
    return Phase(space_group=194,
                 structure=Structure(atoms=atoms, lattice=Lattice(2.95, 2.95, 4.68, 90, 90, 120)))


def _screen():
    setup = microscope.Setup(
        "TEM", {f.key: f.default for f in microscope.FIELDS["TEM"]},
        {f.key: "default" for f in microscope.FIELDS["TEM"]})
    half = setup["detector_size"] / 2 / setup["camera_length"]
    return (microscope.detector_to_sample(setup), wavelength(setup["beam_energy"]),
            (-half, half, -half, half), (160, 160))


class TestIndices:
    def test_the_reflections_are_de_ebsds(self, silver):
        indexed = indexed_reflections(silver)
        plain = reflections_from_phase(silver)
        np.testing.assert_allclose(indexed.g, plain.g)
        np.testing.assert_allclose(indexed.intensity, plain.intensity)

    def test_each_index_is_its_reflection(self, silver):
        """Cubic: g = (h, k, l) / a."""
        indexed = indexed_reflections(silver)
        np.testing.assert_allclose(indexed.g, indexed.hkl / 4.0862, atol=1e-4)

    def test_fcc_has_only_unmixed_indices(self, silver):
        hkl = indexed_reflections(silver).hkl
        assert np.all((hkl % 2 == hkl[:, :1] % 2).all(axis=1))

    @pytest.mark.parametrize("euler", [(0.0, 0.0, 0.0), (0.3, 0.2, 1.1), (1.0, 0.05, 0.4)])
    def test_the_spots_are_de_ebsds(self, silver, euler):
        to_sample, wave, extent, shape = _screen()
        rotation = euler_to_matrix(*euler).T
        pixels, weights, hkl = indexed_spots(indexed_reflections(silver), rotation,
                                             to_sample, wave, extent, shape)
        expected_pixels, expected_weights = spot_pixels(
            reflections_from_phase(silver), rotation, to_sample, wave, extent, shape)
        np.testing.assert_allclose(pixels, expected_pixels)
        np.testing.assert_allclose(weights, expected_weights)
        assert len(hkl) == len(pixels) and tuple(hkl[0]) == (0, 0, 0)

    def test_the_001_zone_shows_hk0_spots(self, silver):
        """Looking down [001] every excited reflection lies in the zero layer."""
        to_sample, wave, extent, shape = _screen()
        _, weights, hkl = indexed_spots(indexed_reflections(silver), np.eye(3),
                                        to_sample, wave, extent, shape)
        strong = hkl[1:][weights[1:] > 0.5]
        assert len(strong) and np.all(strong[:, 2] == 0)

    def test_hexagonal_axes_are_recognised(self, silver):
        assert is_hexagonal(_titanium()) and indexed_reflections(_titanium()).hexagonal
        assert not is_hexagonal(silver)


class TestLabelText:
    @pytest.mark.parametrize("hkl, text", [
        ((2, 0, 0), "200"),
        ((1, -1, 1), "11̅1"),
        ((-2, -2, 0), "2̅2̅0"),
        ((1, 0, 12), "1 0 12"),
        ((0, -10, 1), "0 1̅0̅ 1"),
    ])
    def test_three_index(self, hkl, text):
        assert miller_label(hkl) == text

    @pytest.mark.parametrize("hkl, text", [
        ((1, 0, 0), "101̅0"),
        ((1, 1, 0), "112̅0"),
        ((0, 0, 2), "0002"),
        ((1, -1, 1), "11̅01"),
    ])
    def test_four_index_on_hexagonal_axes(self, hkl, text):
        """i = −(h + k): (110) is 112̅0 and (1 −1 1) is 11̅01."""
        assert miller_label(hkl, hexagonal=True) == text


class TestLabelChoice:
    def test_the_direct_beam_is_never_labelled(self):
        pixels = np.array([[80.0, 80.0], [120.0, 80.0]])
        assert list(choose_labels(pixels, np.array([1.0, 0.5]))) == [1]

    def test_strongest_first(self):
        pixels = np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0], [150.0, 0.0]])
        weights = np.array([1.0, 0.3, 0.9, 0.6])
        assert list(choose_labels(pixels, weights)) == [2, 3, 1]

    def test_faint_spots_are_not_labelled(self):
        pixels = np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]])
        weights = np.array([1.0, 0.8, 0.05])         # 0.05 < 0.1 × 0.8
        assert list(choose_labels(pixels, weights)) == [1]

    def test_a_crowded_spot_yields_to_the_stronger(self):
        pixels = np.array([[0.0, 0.0], [50.0, 50.0], [55.0, 52.0], [90.0, 50.0]])
        weights = np.array([1.0, 0.9, 0.95, 0.5])
        assert list(choose_labels(pixels, weights)) == [2, 3]

    def test_at_most_the_label_count(self):
        pixels = np.c_[np.arange(40) * 30.0, np.zeros(40)]
        weights = np.linspace(1.0, 0.5, 40)
        chosen = choose_labels(pixels, weights)
        assert len(chosen) == LABEL_COUNT and list(chosen) == list(range(1, LABEL_COUNT + 1))

    def test_nothing_to_label(self):
        assert len(choose_labels(np.array([[80.0, 80.0]]), np.array([1.0]))) == 0
        assert len(choose_labels(np.empty((0, 2)), np.empty(0))) == 0

    def test_a_zone_axis_pattern_is_labelled_without_overlap(self, silver):
        to_sample, wave, extent, shape = _screen()
        pixels, weights, _ = indexed_spots(indexed_reflections(silver), np.eye(3),
                                           to_sample, wave, extent, shape)
        chosen = choose_labels(pixels, weights)
        assert 4 <= len(chosen) <= LABEL_COUNT
        gaps = np.hypot(*(pixels[chosen][:, None] - pixels[chosen][None]).transpose(2, 0, 1))
        assert gaps[~np.eye(len(chosen), dtype=bool)].min() >= 14.0
