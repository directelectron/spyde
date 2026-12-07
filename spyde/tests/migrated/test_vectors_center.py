"""
Center Zero Beam on a VECTORS tree: the beam is the brightest vector in the
box at each position, a plane through it across the scan, every vector moved
by centre minus plane — no frame touched. The caret is the same one the
frames use; on a vectors window its Run centres the vectors into a new tree.
"""
from __future__ import annotations

import numpy as np

from spyde.signals.diffraction_vectors import (
    COL_INTENSITY, COL_KX, COL_KY, LEGACY_N_COLS, SpyDEDiffractionVectors,
)


def _vectors(ny=4, nx=6, drift=(0.3, -0.2), beam=(1.5, -1.0), scale=0.5):
    """A scan whose beam sits off centre and drifts linearly across it: the
    beam vector (bright) plus three weaker reflections at fixed offsets from
    it. Units are the vectors' own (a 0.5/px axis over 64 px, centred at 0)."""
    rows, offsets = [], [0]
    truth = np.empty((ny, nx, 2))
    for iy in range(ny):
        for ix in range(nx):
            bx = beam[0] + drift[0] * ix
            by = beam[1] + drift[1] * iy
            truth[iy, ix] = (bx, by)
            rows.append([ix, iy, bx, by, -1.0, 100.0])
            for dx, dy in ((5.0, 0.0), (0.0, 5.0), (-3.5, -3.5)):
                rows.append([ix, iy, bx + dx, by + dy, -1.0, 20.0])
            offsets.append(len(rows))
    flat = np.asarray(rows, dtype=np.float32).reshape(-1, LEGACY_N_COLS)
    off = np.asarray(offsets, dtype=np.int64)
    vecs = SpyDEDiffractionVectors(
        flat_buffer=flat, nav_offsets=[np.arange(ny + 1) * nx, off],
        nav_shape=(ny, nx), full_nav_shape=(ny, nx), sig_shape=(64, 64),
        sig_axes=None, kernel_radius_px=2.0, kernel_radius_data=1.0, offsets=off)
    return vecs, truth


class TestCentringTheVectors:
    def test_the_beam_is_the_brightest_vector_in_the_box(self):
        from spyde.actions.vectors_center import beam_per_position
        vecs, truth = _vectors()
        beam = beam_per_position(vecs, centre_xy=(0.0, 0.0), half_width=4.0)
        assert np.allclose(beam, truth, atol=1e-5)

    def test_a_box_that_misses_gives_nan(self):
        from spyde.actions.vectors_center import beam_per_position
        vecs, _ = _vectors()
        beam = beam_per_position(vecs, centre_xy=(30.0, 30.0), half_width=1.0)
        assert np.isnan(beam).all()

    def test_the_plane_recovers_a_linear_drift(self):
        from spyde.actions.vectors_center import fit_plane
        ny, nx = 4, 6
        iy, ix = np.mgrid[0:ny, 0:nx]
        field = 1.5 + 0.3 * ix - 0.2 * iy
        noisy = field.copy()
        noisy[1, 2] = np.nan
        assert np.allclose(fit_plane(noisy), field, atol=1e-9)

    def test_centred_vectors_put_the_beam_on_the_centre(self):
        from spyde.actions.vectors_center import center_vectors
        vecs, truth = _vectors()
        centred, shift, beam = center_vectors(vecs, (0.0, 0.0), 4.0, plane=True)
        assert np.allclose(shift, -truth, atol=1e-4), "the plane is the drift"
        for iy in range(4):
            for ix in range(6):
                rows = np.asarray(centred.at(iy, ix))
                brightest = rows[np.argmax(rows[:, COL_INTENSITY])]
                assert abs(brightest[COL_KX]) < 1e-3 and abs(brightest[COL_KY]) < 1e-3
                # The reflections moved with the beam, so the pattern is intact.
                assert np.allclose(sorted(rows[:, COL_KX] - brightest[COL_KX]),
                                   sorted([0.0, 5.0, 0.0, -3.5]), atol=1e-3)
        # The source is untouched.
        assert np.allclose(np.asarray(vecs.at(0, 0))[0, COL_KX:COL_KY + 1], truth[0, 0])
        assert centred.nav_shape == vecs.nav_shape
        assert np.asarray(centred.count_map()).sum() == np.asarray(vecs.count_map()).sum()

    def test_without_the_plane_each_position_keeps_its_own_beam(self):
        from spyde.actions.vectors_center import center_vectors
        vecs, truth = _vectors()
        # Knock one position's beam a little off the plane.
        vecs.flat_buffer[0, COL_KX] += 0.4
        centred, shift, beam = center_vectors(vecs, (0.0, 0.0), 4.0, plane=False)
        rows = np.asarray(centred.at(0, 0))
        brightest = rows[np.argmax(rows[:, COL_INTENSITY])]
        assert abs(brightest[COL_KX]) < 1e-3, "its own beam, not the plane's"


class TestTheCaretOnAVectorsWindow:
    def test_run_makes_a_centred_vectors_tree(self):
        self._run_centres_the_beam(beam_intensity=100.0)

    def test_a_beam_that_barely_stands_out_is_still_centred(self, monkeypatch):
        """Precession data: the beam is only ~1.25x the next disk, so it
        stands out nowhere. The tool still centers it on the brightest vector
        in the box, as it did before the standout rule, and says so."""
        from spyde.actions import center_zero_beam
        statuses = []
        monkeypatch.setattr(center_zero_beam, "emit_status", statuses.append)
        from spyde.tests.migrated._async import wait_until
        self._run_centres_the_beam(beam_intensity=25.0)
        # The status follows the new tree from the worker, so it can trail it.
        assert wait_until(lambda: any("stands out almost nowhere" in status
                                      for status in statuses), 10), statuses

    @staticmethod
    def _run_centres_the_beam(beam_intensity):
        from spyde.tests.migrated.conftest import _settle, close_session, make_session
        from spyde.tests.migrated._async import wait_until
        from spyde.actions.center_zero_beam import czb_run
        from spyde.actions.find_vectors_action import build_vectors_result_tree
        session = make_session()
        try:
            vecs, truth = _vectors()
            vecs.flat_buffer[vecs.flat_buffer[:, COL_INTENSITY] == 100.0,
                             COL_INTENSITY] = beam_intensity
            # Axis records so the vectors tree can calibrate its window: 64 px
            # at 0.5 per px, centred — the units the vectors were made in.
            import types
            axis = lambda name: types.SimpleNamespace(  # noqa: E731
                scale=0.5, offset=-16.0, units="1/nm", name=name, size=64)
            vecs.sig_axes = [axis("kx"), axis("ky")]
            vecs.nav_axes = [types.SimpleNamespace(scale=1.0, offset=0.0, units="nm", name="x", size=6),
                             types.SimpleNamespace(scale=1.0, offset=0.0, units="nm", name="y", size=4)]
            tree = build_vectors_result_tree(session, vecs, title="Scan — Vectors")
            _settle(session)
            plot = next(p for p in session._plots
                        if not p.is_navigator and getattr(p, "signal_tree", None) is tree
                        and p.plot_state is not None)
            n_before = len(session.signal_trees)
            czb_run(session, plot, {"method": "center_of_mass", "half_square_width": 8,
                                    "make_flat_field": True})
            assert wait_until(lambda: len(session.signal_trees) > n_before, 30), \
                "no centred vectors tree appeared"
            assert wait_until(lambda: getattr(session.signal_trees[-1],
                                              "diffraction_vectors", None) is not None, 30)
            centred = session.signal_trees[-1].diffraction_vectors
            assert "Centered" in session.signal_trees[-1].root.metadata.get_item("General.title")
            rows = np.asarray(centred.at(2, 3))
            brightest = rows[np.argmax(rows[:, COL_INTENSITY])]
            assert abs(brightest[COL_KX]) < 1e-2 and abs(brightest[COL_KY]) < 1e-2
            assert tree.diffraction_vectors is vecs, "the source tree keeps its vectors"
        finally:
            close_session(session)


class TestCornersOnly:
    def test_the_corner_plane_ignores_the_middle_of_the_scan(self):
        """On a 4 x 6 scan the 2-px corner floor makes the corners columns
        0-1 and 4-5; a beam knocked off in columns 2-3 must not move the
        plane."""
        from spyde.actions.vectors_center import centring_shifts
        from spyde.signals.diffraction_vectors import COL_NAV_X
        vecs, truth = _vectors()
        middle = np.isin(vecs.flat_buffer[:, COL_NAV_X], (2, 3))
        bright = vecs.flat_buffer[:, COL_INTENSITY] == 100.0
        vecs.flat_buffer[middle & bright, COL_KX] += 2.0
        whole_scan, _beam = centring_shifts(vecs, (0.0, 0.0), 4.0, plane=True)
        corners, _beam = centring_shifts(vecs, (0.0, 0.0), 4.0, plane=True,
                                         corner_fraction=0.05)
        assert np.abs(whole_scan + truth).max() > 0.5
        assert np.allclose(corners, -truth, atol=1e-4)


class TestTheOriginMovesToTheBeam:
    def test_the_beam_reads_zero_on_an_axis_that_starts_at_zero(self):
        """Vectors found on an uncentered detector axis (offset 0) center on the
        middle pixel, and that pixel becomes the origin: the beam reads (0, 0)
        while every vector stays on the pixel it was on."""
        import types
        from spyde.actions.vectors_center import center_vectors, with_origin_at
        vecs, truth = _vectors()
        middle = (16.0, 16.0)       # 0.5 per px over 64 px, starting at 0
        vecs.flat_buffer[:, COL_KX] += middle[0]
        vecs.flat_buffer[:, COL_KY] += middle[1]
        axes = [types.SimpleNamespace(scale=0.5, offset=0.0, units="1/nm", name=n, size=64)
                for n in ("kx", "ky")]
        centered, _, _ = center_vectors(vecs, middle, 4.0, plane=True)
        centered = with_origin_at(centered, middle, axes)

        rows = np.asarray(centered.at(2, 3))
        brightest = rows[np.argmax(rows[:, COL_INTENSITY])]
        assert abs(brightest[COL_KX]) < 1e-3 and abs(brightest[COL_KY]) < 1e-3
        assert [a.offset for a in centered.sig_axes] == [-16.0, -16.0]
        # The beam is still drawn on the middle pixel.
        pixel = (brightest[COL_KX] - centered.sig_axes[0].offset) / centered.sig_axes[0].scale
        assert abs(pixel - 32.0) < 1e-2
        # The source's axis records are not touched.
        assert [a.offset for a in axes] == [0.0, 0.0]


class TestFindVectorsCentersOnTheBeam:
    """Find Vectors moves its result so the zero beam is the origin, unless a
    beam stop hides the beam — then the brightest vector is a Bragg spot."""

    @staticmethod
    def _found_on_an_uncentered_detector():
        import types
        vecs, truth = _vectors()
        vecs.flat_buffer[:, COL_KX] += 16.0     # the middle of a 0.5/px, 64 px axis
        vecs.flat_buffer[:, COL_KY] += 16.0
        vecs.sig_axes = [types.SimpleNamespace(scale=0.5, offset=0.0, units="1/nm",
                                               name=n, size=64) for n in ("kx", "ky")]
        return vecs

    def test_the_beam_becomes_the_origin(self):
        from spyde.actions.find_vectors_action import DEFAULTS, _auto_center
        vecs = self._found_on_an_uncentered_detector()
        result, note = _auto_center(None, vecs, dict(DEFAULTS))
        rows = np.asarray(result.at(2, 3))
        brightest = rows[np.argmax(rows[:, COL_INTENSITY])]
        assert abs(brightest[COL_KX]) < 1e-3 and abs(brightest[COL_KY]) < 1e-3
        assert [axis.offset for axis in result.sig_axes] == [-16.0, -16.0]
        assert note.startswith("Zero beam centered")

    def test_unchecked_leaves_the_vectors_alone(self):
        from spyde.actions.find_vectors_action import DEFAULTS, _auto_center
        vecs = self._found_on_an_uncentered_detector()
        params = {**DEFAULTS, "center_beam": False}
        assert _auto_center(None, vecs, params) == (vecs, None)

    def test_a_hidden_beam_leaves_the_vectors_alone(self):
        """With the beam behind a stop, the brightest vector near the middle is
        a Bragg spot as bright as its Friedel partner — nothing to center on."""
        from spyde.actions.find_vectors_action import DEFAULTS, _auto_center
        vecs = self._found_on_an_uncentered_detector()
        # The beam rows dim to the strongest reflection's level.
        beam_rows = vecs.flat_buffer[:, COL_INTENSITY] == 100.0
        vecs.flat_buffer[beam_rows, COL_INTENSITY] = 21.0
        result, note = _auto_center(None, vecs, dict(DEFAULTS))
        assert result is vecs and "uncentered" in note

    def test_the_beam_found_twice_still_stands_out(self):
        """A second detection of the beam's own disk is not another spot: the
        beam still counts as the brightest disk and the vectors are centered."""
        from spyde.actions.find_vectors_action import DEFAULTS, _auto_center
        vecs = self._found_on_an_uncentered_detector()
        beam_rows = vecs.flat_buffer[vecs.flat_buffer[:, COL_INTENSITY] == 100.0]
        twice = np.concatenate([vecs.flat_buffer, beam_rows])
        order = np.lexsort((twice[:, 0], twice[:, 1]))     # keep the scan order
        vecs = self._rebuild(vecs, twice[order])
        result, note = _auto_center(None, vecs, dict(DEFAULTS))
        assert result is not vecs and note.startswith("Zero beam centered")

    def test_a_scan_of_two_positions_is_centred(self):
        """A scan smaller than three positions centers when the beam stands
        out at every one of them."""
        import types
        from spyde.actions.find_vectors_action import DEFAULTS, _auto_center
        from spyde.actions.vectors_center import stands_out_at_enough
        vecs, _truth = _vectors(ny=1, nx=2)
        vecs.flat_buffer[:, COL_KX] += 16.0
        vecs.flat_buffer[:, COL_KY] += 16.0
        vecs.sig_axes = [types.SimpleNamespace(scale=0.5, offset=0.0, units="1/nm",
                                               name=n, size=64) for n in ("kx", "ky")]
        result, note = _auto_center(None, vecs, dict(DEFAULTS))
        assert result is not vecs and note.startswith("Zero beam centered")
        assert not stands_out_at_enough(1, (1, 2))
        assert not stands_out_at_enough(2, (100, 100))

    @staticmethod
    def _rebuild(vecs, rows):
        """*vecs* with its rows replaced, offsets recomputed per position."""
        from spyde.signals.diffraction_vectors import SpyDEDiffractionVectors
        ny, nx = vecs.nav_shape
        counts = np.bincount((rows[:, 1] * nx + rows[:, 0]).astype(int), minlength=ny * nx)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return SpyDEDiffractionVectors(
            flat_buffer=rows.astype(np.float32), nav_offsets=[np.arange(ny + 1) * nx, offsets],
            nav_shape=(ny, nx), full_nav_shape=(ny, nx), sig_shape=vecs.sig_shape,
            sig_axes=vecs.sig_axes, kernel_radius_px=vecs.kernel_radius_px,
            kernel_radius_data=vecs.kernel_radius_data, offsets=offsets)

    def test_a_masked_beam_stop_leaves_the_vectors_alone(self):
        from spyde.actions.find_vectors_action import DEFAULTS, _auto_center
        vecs = self._found_on_an_uncentered_detector()
        params = {**DEFAULTS, "beamstop_auto": True}
        result, _ = _auto_center(None, vecs, params)
        assert result is vecs

    def test_the_caret_checkbox_is_on_by_default_like_the_backend(self):
        from pathlib import Path
        from spyde.actions.find_vectors_action import DEFAULTS
        source = (Path(__file__).resolve().parents[3] / "electron" / "src" / "renderer"
                  / "src" / "components" / "FindVectorsWizard.tsx").read_text(encoding="utf-8")
        assert DEFAULTS["center_beam"] is True
        assert "useState(saved?.centerBeam ?? true)" in source
        assert "center_beam: v.centerBeam" in source


class TestOnlyWhereTheBeamStandsOut:
    """In a thick crystal the beam can be no brighter than the Bragg disks, and
    the brightest vector in the box is then a disk; those positions must not
    place the plane."""

    @staticmethod
    def _with_brighter_pairs(vecs, truth, rows_with_pairs):
        """*vecs* with a Friedel pair brighter than the beam inside the box at
        every position of *rows_with_pairs*."""
        flat = np.asarray(vecs.flat_buffer)
        extra = []
        for iy in rows_with_pairs:
            for ix in range(vecs.nav_shape[1]):
                bx, by = truth[iy, ix]
                extra += [[ix, iy, bx + 2.5, by, -1.0, 150.0],
                          [ix, iy, bx - 2.5, by, -1.0, 150.0]]
        extra = np.asarray(extra, np.float32)
        padding = np.full((len(extra), flat.shape[1] - extra.shape[1]), np.nan, np.float32)
        rows = np.concatenate([flat, np.hstack([extra, padding])])
        order = np.lexsort((rows[:, 0], rows[:, 1]))
        rows = rows[order]
        ny, nx = vecs.nav_shape
        counts = np.bincount((rows[:, 1] * nx + rows[:, 0]).astype(int), minlength=ny * nx)
        off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return SpyDEDiffractionVectors(
            flat_buffer=rows, nav_offsets=[np.arange(ny + 1) * nx, off],
            nav_shape=(ny, nx), full_nav_shape=(ny, nx), sig_shape=(64, 64),
            sig_axes=None, kernel_radius_px=2.0, kernel_radius_data=1.0, offsets=off)

    def test_positions_where_a_disk_outshines_the_beam_do_not_pull_the_plane(self):
        from spyde.actions.vectors_center import beam_standout, centring_shifts
        clean, truth = _vectors(ny=6, nx=6)
        vecs = self._with_brighter_pairs(clean, truth, rows_with_pairs=(1, 2))
        standout = beam_standout(vecs, (0.0, 0.0), 4.0)
        assert (standout[[1, 2]] < 1.2).all(), "a disk with its Friedel partner is ~1"
        assert (standout[[0, 3, 4, 5]] >= 4.0).all()
        unguarded, _ = centring_shifts(vecs, (0.0, 0.0), 4.0)
        assert not np.allclose(unguarded, -truth, atol=0.1), "the disks pull the plane"
        guarded, beam = centring_shifts(vecs, (0.0, 0.0), 4.0, min_standout=1.5)
        assert np.isnan(beam[[1, 2]]).all()
        assert np.allclose(guarded, -truth, atol=1e-4)

    def test_a_few_strays_do_not_throw_out_the_plane(self):
        """Strays pull the first plane off the beam, so every residual shares
        an offset; measured from zero, that offset threw out the good points
        too, and at a few percent strays no plane was left to apply."""
        from spyde.actions.vectors_center import _plane_without_outliers
        rows, columns = np.mgrid[0:40, 0:25]
        plane = 0.5 + 0.02 * columns - 0.03 * rows
        values = plane + np.random.default_rng(0).normal(0.0, 0.1, plane.shape)
        strays = np.random.default_rng(1).choice(values.size, 35, replace=False)
        values.flat[strays] += 30.0
        assert np.abs(_plane_without_outliers(values) - plane).max() < 0.05

    def test_corners_where_the_beam_never_stands_out_place_no_plane(self):
        """With corners only, the plane goes through the corners alone, so a
        beam that stands out only in the middle of the scan places nothing."""
        import types
        from spyde.actions.vectors_center import center_on_beam
        clean, truth = _vectors(ny=6, nx=6)
        vecs = self._with_brighter_pairs(clean, truth, rows_with_pairs=(0, 1, 4, 5))
        axes = [types.SimpleNamespace(scale=0.5, offset=-16.0, units="1/nm", name=name, size=64)
                for name in ("kx", "ky")]
        centered, _shift, found = center_on_beam(vecs, axes, 8, corner_fraction=0.05,
                                                 min_standout=1.5)
        assert centered is None and found == 0
        _centered, _shift, found = center_on_beam(vecs, axes, 8, min_standout=1.5)
        assert found == 12, "the middle rows still place the beam over the whole scan"

    def test_a_beam_with_no_other_disk_stands_out(self):
        from spyde.actions.vectors_center import beam_standout
        flat = np.asarray([[0, 0, 1.5, -1.0, -1.0, 100.0]], np.float32)
        off = np.asarray([0, 1], np.int64)
        vecs = SpyDEDiffractionVectors(
            flat_buffer=flat, nav_offsets=[np.arange(2), off], nav_shape=(1, 1),
            full_nav_shape=(1, 1), sig_shape=(64, 64), sig_axes=None,
            kernel_radius_px=2.0, kernel_radius_data=1.0, offsets=off)
        assert np.isinf(beam_standout(vecs, (0.0, 0.0), 4.0)).all()
