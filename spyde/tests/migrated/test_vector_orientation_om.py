"""
Vector Orientation Mapping (Electron, reuse OM wizard pattern).

On a `diffraction_vectors` tree, the staged Vector-Orientation handlers must:
  vom_generate_library → build one correlation plan per phase (cached on the tree),
  vom_run             → fit orientation + strain for the field and open an IPF-Z
                        window plus εxx / εyy / εxy strain windows, attaching the
                        VectorOrientationResult.

Mirrors `om_generate_library` / `om_run`; uses the correlation matcher.
"""
from __future__ import annotations

import os
import types

import pytest
import time

import numpy as np
import hyperspy.api as hs

from spyde.tests.migrated.conftest import _settle, close_session, make_session
from spyde.tests.migrated._async import wait_until


def _wait(pred, timeout=40.0):
    return wait_until(pred, timeout)

CIF = os.path.join(os.path.dirname(__file__), "..", "Silver__0011135.cif")


def _signal_plot(session, tree):
    return next((p for p in session._plots
                 if not p.is_navigator and getattr(p, "signal_tree", None) is tree
                 and p.plot_state is not None), None)


def _multi_disk_4d(nav=(3, 3), sig=(48, 48), scale=0.5):
    """Five disks per pattern, so the per-pattern fit actually runs.

    Five and not four: the correlation matcher will not attempt a pattern with
    fewer than five peaks (upstream's MIN_NUMBER_PEAKS), where the pose fit it
    replaced needed four. A four-disk fixture leaves every position unmatched
    and the overlay correctly draws no template — which reads as the wiring
    being broken.

    Calibrated in nm⁻¹ **and meaning it**: 0.5 nm⁻¹/px over 48 px is a
    half-extent of 12 nm⁻¹ = 1.2 Å⁻¹, which comfortably holds silver's
    reflections ({111} at 0.42 Å⁻¹). The fixture used to say ``1/nm`` while
    carrying a scale that only made sense as Å⁻¹ — harmless while nothing read
    the label, and a library ten times too small the moment something did. Kept
    in nm⁻¹ rather than relabelled, so this wiring test also crosses the
    conversion the way a real nm⁻¹ dataset does.
    """
    yy, xx = np.mgrid[0:sig[0], 0:sig[1]]
    cy, cx = sig[0] / 2, sig[1] / 2
    spots = [(cx, cy), (cx + 10, cy + 4), (cx - 8, cy + 9), (cx + 3, cy - 11),
             (cx - 12, cy - 6)]
    pat = np.zeros(sig, np.float32)
    for sxx, syy in spots:
        pat += ((xx - sxx) ** 2 + (yy - syy) ** 2 <= 6).astype(np.float32)
    data = np.zeros(nav + sig, np.float32)
    for idx in np.ndindex(*nav):
        data[idx] = pat * 100.0
    s = hs.signals.Signal2D(data)
    s.set_signal_type("electron_diffraction")
    for ax in s.axes_manager.signal_axes:
        ax.scale = scale
        ax.offset = -(ax.size / 2.0) * scale
        ax.units = "1/nm"
    return s


def _make_vectors_tree(session):
    session._add_signal(_multi_disk_4d())
    _settle(session)
    src = next((p for p in session._plots
                if not p.is_navigator and p.plot_state is not None), None)
    session._dispatch_toolbar_action(
        src, "Find Diffraction Vectors",
        {"sigma": 0.6, "kernel_radius": 3, "threshold": 0.3,
         "min_distance": 2, "subpixel": True},
    )
    assert _wait(lambda: getattr(session.signal_trees[-1], "diffraction_vectors", None) is not None), \
        "Find Vectors never attached diffraction_vectors"
    return session.signal_trees[-1]


class TestVectorOrientationOM:
    def test_generate_then_run(self, monkeypatch):
        from spyde.actions.vector_orientation_om import vom_generate_library, vom_run
        # Force the CPU fit path: this exercises the WIRING (handlers → result →
        # windows). The batched-torch GPU path is validated separately (subprocess
        # GPU test + the sped_ag benchmark) — running torch autograd under pytest
        # is slow (cold JIT) and segfaults on Windows+CUDA.
        import spyde.torch_device as _gpu
        monkeypatch.setattr(_gpu, "select_device", lambda: None)
        session = make_session()
        try:
            vtree = _make_vectors_tree(session)
            vplot = _signal_plot(session, vtree)
            assert vplot is not None

            # ── Pre-generate: Compute Maps without a library must error
            #    gracefully — no new tree (the natural staged-wizard ordering,
            #    so it runs against a genuinely library-less tree) ───────────
            before = len(session.signal_trees)
            vom_run(session, vplot, {})   # no library yet
            time.sleep(0.4)
            assert len(session.signal_trees) == before

            # ── Generate Library (coarse resolution → quick) ────────────────
            vom_generate_library(session, vplot, {
                "cif_path": CIF, "accelerating_voltage": 200.0,
                "resolution": 12.0, "minimum_intensity": 1e-4,
            })
            assert _wait(lambda: getattr(vtree, "_vom_wizard", None) is not None
                         and vtree._vom_wizard.fitter is not None), \
                "correlation plan never built"
            assert vtree._vom_wizard.fitter._maps, "no plan per phase"

            # ── Generate also activates the live refine overlay ─────────────
            assert _wait(lambda: vtree._vom_wizard.overlay is not None), \
                "live refine overlay never attached"
            node = vtree._vom_wizard.overlay
            # Two marker groups: measured (red) + fitted template (green).
            assert set(node.groups) == {"measured", "template", "second"}
            assert (id(node), "measured") in vplot._overlay_groups
            assert (id(node), "template") in vplot._overlay_groups
            # At a position the matcher will attempt (five peaks or more):
            # measured points drawn, matched pattern too.
            from spyde.array_cache import reader_for_overlay
            vecs = vtree.diffraction_vectors
            cm = vecs.count_map()
            ys, xs = np.nonzero(cm >= 5)
            if len(ys):
                value = reader_for_overlay(vplot, node).read_frame(
                    (int(ys[0]), int(xs[0])))
                assert value["measured"].shape[0] >= 5
                template = value["template"]
                assert template["data"].shape[1] == 2   # a matched pattern
                # Each spot draws at its own intensity, as an alpha.
                assert len(template["edgecolors"]) == template["data"].shape[0]
                assert all(c.startswith("rgba(48,255,96,") for c in template["edgecolors"])

            # Generate stops at the library and the previews. It does NOT fit
            # the field: that is a scan's compute before the user has chosen
            # anything, and the orientation map is Run's to produce.
            assert not any(getattr(t, "vector_orientation", None) is not None
                           for t in session.signal_trees), \
                "Generate produced an orientation map; that is Run's job"

            # ── Compute Maps → fits the field, opens the orientation map and
            #    ONE unified Strain window
            #    (εxx is its signal plot; εyy / εxy are chip-selectable view
            #    figures emitted into the same window, not new signal trees) ──
            n_before = len(session.signal_trees)
            vom_run(session, vplot, {"smooth": False})
            # The orientation window opens BEFORE the fit (blank, to fill in
            # band by band), so a new tree proves nothing; the result landing
            # on it does.
            assert _wait(lambda: len(session.signal_trees) >= n_before + 1,
                         timeout=90), "orientation window never opened"

            def _ipf_tree():
                return next((t for t in session.signal_trees
                             if getattr(t, "vector_orientation", None) is not None),
                            None)

            assert _wait(lambda: _ipf_tree() is not None, timeout=90), \
                "orientation map never landed"
            ipf_tree = _ipf_tree()
            res = ipf_tree.vector_orientation
            assert res.nav_shape == tuple(vtree.diffraction_vectors.nav_shape)
            assert res.strain.shape[-1] == 3

            # The unified Strain window tags its signal plot as the εxx chip view
            # (εyy / εxy ride along as extra view figures in the same window).
            def _strain_tree():
                return next((t for t in session.signal_trees
                             if "Strain" in t.root.metadata.get_item(
                                 "General.title", "")), None)

            # The Strain tree is added (passing the wait above) BEFORE the worker
            # tags its signal plot's view_label "εxx" (_build_result_windows adds
            # the tree, then calls sp.set_view_tag). Poll for the tagged plot
            # rather than reading view_label immediately — on slow runners the
            # tag hasn't landed yet at this point.
            def _strain_sp():
                st = _strain_tree()
                return next(iter(getattr(st, "signal_plots", [])), None) if st else None

            assert _wait(lambda: getattr(_strain_sp(), "view_label", None) == "εxx",
                         timeout=90), "Strain window εxx view never tagged"
        finally:
            close_session(session)

    # test_generate_activates_live_refine_overlay and
    # test_run_without_library_errors_gracefully were folded into
    # test_generate_then_run above: they re-ran the identical
    # _make_vectors_tree + vom_generate_library flow to read other properties
    # of the same wizard (and the overlay variant did not force the CPU fit,
    # so its background field fit could hit CUDA in-process on dev boxes).

    def test_fit_field_matches_and_does_not_fall_back(self, monkeypatch):
        """The field is fitted by the correlation matcher, and a failure
        surfaces instead of being fitted some other way.

        The matcher and the per-pattern pose fit it replaced report strain in
        opposite senses, so a silent fallback would have made the sign of every
        strain map depend on which one happened to succeed — a wrong answer
        rather than a slow one.
        """
        import spyde.actions.vector_orientation_om as vom
        import spyde.actions.vector_orientation_quantem as quantem

        class _Vecs:
            nav_shape = (4, 5)

        wizard = types.SimpleNamespace(
            fitter=types.SimpleNamespace(inverse_angstrom_factor=1.0),
            phases=[object()], voltage=200.0, recip_r=1.5)
        calls = []

        monkeypatch.setattr(quantem, "compute_vector_orientation_quantem",
                            lambda *a, **k: (calls.append("match"), "RESULT")[1])
        assert vom._fit_field(_Vecs(), wizard, {}) == "RESULT"
        assert calls == ["match"]

        calls.clear()
        monkeypatch.setattr(
            quantem, "compute_vector_orientation_quantem",
            lambda *a, **k: (calls.append("match"),
                             (_ for _ in ()).throw(RuntimeError("boom")))[1])
        with pytest.raises(RuntimeError):
            vom._fit_field(_Vecs(), wizard, {})
        assert calls == ["match"], "a failure must surface, not fall back"

    def test_the_pose_fit_modules_are_gone(self):
        """There is nothing left to fall back TO.

        The strongest form of the rule above: the per-pattern scipy pose fit
        and its batched GPU twin are deleted, so no future edit can quietly
        reinstate the opposite strain sign by importing one.
        """
        import importlib

        for name in ("spyde.actions.vector_orientation",
                     "spyde.actions.vector_orientation_gpu"):
            with pytest.raises(ModuleNotFoundError):
                importlib.import_module(name)

    def test_refine_settings_reach_the_field_fit(self, monkeypatch):
        """Compute Maps produces the map of the fit the crosshair was showing,
        so it runs with whatever Refine was last set to rather than defaults."""
        import spyde.actions.vector_orientation_om as vom
        import spyde.actions.vector_orientation_quantem as quantem

        class _Vecs:
            nav_shape = (2, 2)

        seen = {}
        monkeypatch.setattr(
            quantem, "compute_vector_orientation_quantem",
            lambda *a, **k: (seen.update(k), "RESULT")[1])
        wizard = types.SimpleNamespace(
            fitter=types.SimpleNamespace(inverse_angstrom_factor=1.0),
            phases=[object()], voltage=200.0, recip_r=1.5)
        vom._fit_field(_Vecs(), wizard,
                       {"pair_distance": 0.07, "sigma_excitation": 0.03})
        assert seen["params"] == {"pair_distance": 0.07, "sigma_excitation": 0.03}

    @pytest.mark.parametrize("shown_at_find, shown_after", [
        ("A^-1", "nm^-1"),     # found in Å⁻¹, then the detector shown in nm⁻¹
        ("nm^-1", "A^-1"),     # shown in nm⁻¹ to find, then put back
        ("nm^-1", None),
        ("px", "A^-1"),        # found with the detector shown in pixels
    ])
    def test_the_units_toggle_never_changes_what_the_vectors_measure(
            self, monkeypatch, shown_at_find, shown_after):
        """Vectors keep the calibration they were found in, whatever the
        dataset shows afterwards, and reach the matcher in Å⁻¹ — in the
        preview and in Compute Maps, with the units toggled between them too.

        The vectors used to hold the dataset's own axis objects, which the
        units toggle rescales in place: found in Å⁻¹ then shown in nm⁻¹, every
        vector read ten times short; found in nm⁻¹ and put back, ten times
        long. And Compute Maps read no unit factor at all.
        """
        import spyde.actions.vector_orientation_om as vom
        import spyde.actions.vector_orientation_quantem as quantem
        import spyde.torch_device as _gpu
        from spyde.signals.diffraction_vectors import COL_KX, COL_KY

        monkeypatch.setattr(_gpu, "select_device", lambda: None)
        session = make_session()
        try:
            session._add_signal(_multi_disk_4d())
            _settle(session)
            src = next(p for p in session._plots
                       if not p.is_navigator and p.plot_state is not None)
            session._set_reciprocal_units(src, {"units": shown_at_find})
            session._dispatch_toolbar_action(
                src, "Find Diffraction Vectors",
                {"sigma": 0.6, "kernel_radius": 3, "threshold": 0.3,
                 "min_distance": 2, "subpixel": True},
            )
            assert _wait(lambda: getattr(session.signal_trees[-1],
                                         "diffraction_vectors", None) is not None), \
                "Find Vectors never attached diffraction_vectors"
            vtree = session.signal_trees[-1]
            vectors = vtree.diffraction_vectors
            found_units = vectors.sig_axes[0].units
            found_scale = float(vectors.sig_axes[0].scale)
            found_values = vectors.at(0, 0)[:, [COL_KX, COL_KY]].copy()

            if shown_after is not None:
                session._set_reciprocal_units(src, {"units": shown_after})
                _settle(session)
            # The vectors measured what they measured.
            assert vectors.sig_axes[0].units == found_units
            assert float(vectors.sig_axes[0].scale) == pytest.approx(found_scale)
            assert vectors.at(0, 0)[:, [COL_KX, COL_KY]] == pytest.approx(found_values)

            vplot = _signal_plot(session, vtree)
            vom.vom_generate_library(session, vplot, {
                "cif_path": CIF, "accelerating_voltage": 200.0,
                "resolution": 12.0, "minimum_intensity": 1e-4,
            })
            assert _wait(lambda: getattr(vtree, "_vom_wizard", None) is not None
                         and vtree._vom_wizard.fitter is not None), \
                "correlation plan never built"
            wizard = vtree._vom_wizard
            expected = {"A^-1": 1.0, "nm^-1": 0.1, "px": 0.05}[shown_at_find]
            assert wizard.fitter.inverse_angstrom_factor == pytest.approx(expected)
            # The fixture's farthest disk sits ~0.62 Å⁻¹ out, in any unit.
            reach = np.hypot(*found_values.T).max() * wizard.fitter.inverse_angstrom_factor
            assert reach == pytest.approx(0.62, abs=0.08)

            # Toggled between Generate and Compute Maps: still the same.
            session._set_reciprocal_units(
                src, {"units": "nm^-1" if shown_at_find == "A^-1" else "A^-1"})
            _settle(session)
            seen = {}
            monkeypatch.setattr(
                quantem, "compute_vector_orientation_quantem",
                lambda *a, **k: (seen.update(k), "RESULT")[1])
            vom._fit_field(vtree.diffraction_vectors, wizard, {})
            assert seen["inverse_angstrom_factor"] == pytest.approx(expected)
        finally:
            close_session(session)


class TestTheVectorsKeepTheirCalibration:
    def test_saved_and_reopened_vectors_keep_their_units(self, tmp_path):
        """The Å⁻¹ per unit Find recorded travels with the vectors, in both
        file formats."""
        from spyde.signals.dense_diffraction_vectors import (
            from_dense_signal,
            to_dense_signal,
        )
        from spyde.signals.diffraction_vectors import SpyDEDiffractionVectors, _AxisLite

        vectors = TestTheMatchIsBanded._vectors()
        vectors.sig_axes = [_AxisLite(scale=1.0, offset=-32.0, size=64, units="px")] * 2
        vectors.inverse_angstrom_per_unit = 0.05
        path = str(tmp_path / "vectors.npz")
        vectors.save(path)
        assert SpyDEDiffractionVectors.load(path).inverse_angstrom_per_unit == 0.05
        assert from_dense_signal(to_dense_signal(vectors)).inverse_angstrom_per_unit == 0.05

    def test_vectors_never_hold_the_datasets_axes(self):
        """Built from a dataset's live axes, the vectors still keep copies."""
        import hyperspy.api as hs

        from spyde.signals.diffraction_vectors import SpyDEDiffractionVectors

        signal = hs.signals.Signal2D(np.zeros((8, 8), np.float32))
        axes = signal.axes_manager.signal_axes
        for axis in axes:
            axis.scale, axis.units = 0.01, "A^-1"
        vectors = TestTheMatchIsBanded._vectors()
        rebuilt = SpyDEDiffractionVectors(
            flat_buffer=vectors.flat_buffer, nav_offsets=vectors.nav_offsets,
            nav_shape=vectors.nav_shape, full_nav_shape=vectors.full_nav_shape,
            sig_shape=(8, 8), sig_axes=axes, kernel_radius_px=1.0,
            kernel_radius_data=0.01, offsets=vectors.offsets)
        axes[0].scale, axes[0].units = 0.1, "nm^-1"
        assert rebuilt.sig_axes[0].scale == 0.01
        assert rebuilt.sig_axes[0].units == "A^-1"


class TestTheMatchIsBanded:
    """The whole-field match runs a band of rows at a time so the map fills
    in as it goes. The match is per position, so this must be the same answer
    the scan gives matched whole — banding is a display affordance, not a
    different fit."""

    @staticmethod
    def _vectors(ny=3, nx=4):
        """A scan of one silver-like pattern: six spots at Ag {111}/{200}
        radii (Å⁻¹), the same at every position, so every band has peaks to
        match."""
        from spyde.signals.diffraction_vectors import (
            SpyDEDiffractionVectors, LEGACY_N_COLS,
        )
        angles = np.deg2rad(np.arange(0, 360, 60))
        spots = [(0.0, 0.0)] + [(0.42 * np.cos(a), 0.42 * np.sin(a))
                                for a in angles]
        rows, offsets = [], [0]
        for iy in range(ny):
            for ix in range(nx):
                for kx, ky in spots:
                    rows.append([ix, iy, kx, ky, -1.0, 1.0])
                offsets.append(len(rows))
        flat = np.asarray(rows, dtype=np.float32).reshape(-1, LEGACY_N_COLS)
        off = np.asarray(offsets, dtype=np.int64)
        return SpyDEDiffractionVectors(
            flat_buffer=flat, nav_offsets=[np.arange(ny + 1) * nx, off],
            nav_shape=(ny, nx), full_nav_shape=(ny, nx), sig_shape=(64, 64),
            sig_axes=None, kernel_radius_px=1.0, kernel_radius_data=0.02,
            offsets=off)

    def test_banded_equals_whole(self):
        from orix.crystal_map import Phase

        from spyde.actions.vector_orientation_quantem import (
            compute_vector_orientation_quantem,
        )

        vectors = self._vectors()
        phases = [Phase.from_cif(CIF)]
        bands = []

        def run(band_rows, on_band=None):
            return compute_vector_orientation_quantem(
                vectors, phases, energy_ev=200e3, k_max=1.2,
                angle_step_zone_axis_deg=12.0, device="cpu",
                band_rows=band_rows, on_band=on_band, ramp=False)

        whole = run(band_rows=vectors.nav_shape[0])
        banded = run(band_rows=1, on_band=lambda *a: bands.append(a))

        assert whole is not None and banded is not None
        np.testing.assert_array_equal(banded.phase_idx, whole.phase_idx)
        np.testing.assert_allclose(banded.coarse_score, whole.coarse_score,
                                   rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(banded.quats, whole.quats, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(banded.strain, whole.strain,
                                   rtol=1e-5, atol=1e-5, equal_nan=True)

        # One band per row, each carrying that row's orientations.
        assert [(a[0], a[1]) for a in bands] == [(r, r + 1) for r in range(3)]
        for row_start, row_stop, quats, phase_index in bands:
            assert quats.shape == (1, 4, 4)
            assert phase_index.shape == (1, 4)

    def test_progress_counts_positions(self):
        """The count moves with the bands — 'fitting… 33%' for a whole
        minute was the match stage reporting nothing until it finished."""
        from orix.crystal_map import Phase

        from spyde.actions.vector_orientation_quantem import (
            compute_vector_orientation_quantem,
        )

        seen = []
        compute_vector_orientation_quantem(
            self._vectors(), [Phase.from_cif(CIF)], energy_ev=200e3, k_max=1.2,
            angle_step_zone_axis_deg=12.0, device="cpu", band_rows=1,
            progress=lambda done, total: seen.append((done, total)))
        done = [d for d, _ in seen]
        assert done == sorted(done), "progress must not go backwards"
        # Three bands of four positions matched, then the refinement.
        assert done[:3] == [4, 8, 12]
        assert seen[-1][0] == seen[-1][1]


class TestASingularPositionIsOneNaN:
    """One position whose paired peaks are degenerate must not take the
    scan's strain down. It used to: the batch inverse raised on the one
    singular member ("batch element 1552 … The input matrix is singular")
    and Compute Maps failed as a whole."""

    def test_real_space_deformation_skips_the_singular_member(self):
        import torch
        from spyde.actions.vector_orientation_quantem import real_space_deformation

        affine = torch.tensor([
            [[1.02, 0.01], [0.00, 0.98]],       # a fine map
            [[1.00, 2.00], [0.50, 1.00]],       # rank one: singular
            [[float("nan"), 0.0], [0.0, 1.0]],  # too few pairs
            [[1e-3, 0.0], [0.0, 1e-3]],         # small but well conditioned
        ], dtype=torch.float64)
        real = real_space_deformation(affine)
        expected = torch.linalg.inv(affine[0]).T
        assert torch.allclose(real[0], expected)
        assert torch.isnan(real[1]).all()
        assert torch.isnan(real[2]).all()
        assert torch.allclose(real[3], torch.linalg.inv(affine[3]).T)

    def test_the_field_strain_carries_on_past_it(self, monkeypatch):
        import torch
        import spyde.actions.vector_orientation_quantem as quantem

        affine = torch.full((2, 3, 2, 2), float("nan"), dtype=torch.float64)
        affine[0, 0] = torch.eye(2, dtype=torch.float64) * 1.01
        affine[1, 2] = torch.tensor([[1.0, 2.0], [0.5, 1.0]])   # singular
        pairs = torch.full((2, 3), 6, dtype=torch.long)
        monkeypatch.setattr(quantem, "reciprocal_affine",
                            lambda *a, **k: (affine, pairs))
        strain, _ = quantem.strain_from_orientation_map(object())
        assert strain.shape == (2, 3, 3)
        assert np.isfinite(strain[0, 0]).all()
        assert np.isnan(strain[1, 2]).all(), "the singular position is NaN"
        assert np.isnan(strain[0, 1]).all()


class TestTheBandsRampUp:
    def test_the_first_bands_are_one_two_four_rows(self):
        from spyde.actions.vector_orientation_quantem import band_schedule
        assert band_schedule(64, 8) == [(0, 1), (1, 3), (3, 7), (7, 15), (15, 23),
                                        (23, 31), (31, 39), (39, 47), (47, 55),
                                        (55, 63), (63, 64)]
        assert band_schedule(3, 8) == [(0, 1), (1, 3)]
        assert band_schedule(3, 1) == [(0, 1), (1, 2), (2, 3)]
        assert band_schedule(5, 8, ramp=False) == [(0, 5)]

    def test_the_stage_is_named(self):
        from orix.crystal_map import Phase
        from spyde.actions.vector_orientation_quantem import (
            compute_vector_orientation_quantem,
        )
        stages = []
        compute_vector_orientation_quantem(
            TestTheMatchIsBanded._vectors(), [Phase.from_cif(CIF)], energy_ev=200e3,
            k_max=1.2, angle_step_zone_axis_deg=12.0, device="cpu", band_rows=1,
            stage=stages.append)
        assert stages[0].startswith("building the correlation plan")
        assert any(s.startswith("matching rows 1-1") for s in stages)
        assert any(s.startswith("refining") for s in stages)
        assert any(s.startswith("solving the elliptical distortion") for s in stages)
        assert stages[-1].startswith("solving strain")


class TestAnUnphysicalStrainIsNotAStrain:
    """A real scan reported εxx of ±6303 %: positions whose paired peaks all
    lay along one line of reflections. The normal matrix is rank one there,
    the regularised inverse turns it into a huge map, and nothing downstream
    refused it."""

    def test_a_collinear_pairing_is_ill_conditioned(self):
        import torch
        from spyde.actions.vector_orientation_quantem import well_conditioned

        spanning = torch.tensor([[[2.0, 0.1], [0.1, 1.5]]], dtype=torch.float64)
        collinear = torch.tensor([[[2.0, 2.0], [2.0, 2.0]]], dtype=torch.float64)
        nearly = torch.tensor([[[2.0, 0.0], [0.0, 1e-4]]], dtype=torch.float64)
        empty = torch.zeros((1, 2, 2), dtype=torch.float64)
        assert well_conditioned(spanning).tolist() == [True]
        assert well_conditioned(collinear).tolist() == [False]
        assert well_conditioned(nearly).tolist() == [False]
        assert well_conditioned(empty).tolist() == [False]

    def test_a_stretch_of_sixty_is_nan(self):
        import torch
        from spyde.actions.vector_orientation_quantem import _symmetric_strain

        affine = torch.tensor([
            [[1.02, 0.0], [0.0, 0.99]],     # 2 % — a strain
            [[64.0, 0.0], [0.0, 1.0]],      # 6300 % — a failed pairing
        ], dtype=torch.float64)
        strain = _symmetric_strain(affine)
        assert torch.isfinite(strain[0]).all()
        assert abs(float(strain[0, 0]) - 0.02) < 1e-9
        assert torch.isnan(strain[1]).all()


class TestThePhaseMapAndItsChips:
    @staticmethod
    def _result(phase_idx, score):
        from spyde.signals.orientation_map import VectorOrientationResult
        phase_idx = np.asarray(phase_idx, np.int16)
        ny, nx = phase_idx.shape
        return VectorOrientationResult(
            quats=np.tile(np.array([1, 0, 0, 0], np.float32), (ny, nx, 1)),
            phase_idx=phase_idx, theta=np.zeros((ny, nx), np.float32),
            strain=np.full((ny, nx, 3), np.nan, np.float32),
            residual=np.full((ny, nx), np.nan, np.float32),
            friedel_asym=np.full((ny, nx), np.nan, np.float32),
            n_matched=np.zeros((ny, nx), np.int16),
            coarse_score=np.asarray(score, np.float32),
            phases_meta=[{"name": "Cu", "point_group": "m-3m"},
                         {"name": "Nb", "point_group": "m-3m"}],
            nav_shape=(ny, nx))

    def test_a_matched_position_is_coloured_by_its_phase(self):
        """The matcher reports no residual; a position with a correlation is
        fitted. Keyed on the residual alone, every position was grey."""
        from spyde.actions.vector_orientation_om import phase_map_rgb, _PHASE_COLORS, _UNFIT_COLOR
        result = self._result([[0, 1], [1, 0]], [[0.9, 0.8], [0.0, 0.7]])
        rgb = phase_map_rgb(result)
        assert tuple(rgb[0, 0]) == _PHASE_COLORS[0]
        assert tuple(rgb[0, 1]) == _PHASE_COLORS[1]
        assert tuple(rgb[1, 0]) == _UNFIT_COLOR, "no correlation, no phase"

    def test_each_phase_gets_its_own_map(self):
        from spyde.actions.vector_orientation_om import phase_views, _UNFIT_COLOR
        result = self._result([[0, 1], [1, 0]], [[0.9, 0.8], [0.0, 0.7]])
        ipf = np.full((2, 2, 3), 200, np.uint8)
        views = dict(phase_views(result, ipf))
        assert list(views) == ["Phase", "Cu", "Nb"]
        assert tuple(views["Cu"][0, 0]) == (200, 200, 200)
        assert tuple(views["Cu"][0, 1]) == _UNFIT_COLOR
        assert tuple(views["Nb"][0, 1]) == (200, 200, 200)
        assert tuple(views["Nb"][1, 0]) == _UNFIT_COLOR, "unfit is nobody's"

    def test_one_phase_has_no_chips(self):
        from spyde.actions.vector_orientation_om import phase_views
        result = self._result([[0, 0]], [[0.9, 0.8]])
        result.phases_meta = result.phases_meta[:1]
        assert phase_views(result, np.zeros((1, 2, 3), np.uint8)) == []


class TestRefineIpfTogglesWithTheAction:
    """Closing the IPF heat map must not retire it.

    Its window is registered with a controller so ✕ tears down the overlay,
    which is right — nothing should keep correlating for a window nobody is
    looking at. But that left the heat map gone until the library was rebuilt,
    which is a minute of work to undo a click. Re-selecting the action brings
    it back, which is what a toggle is supposed to mean.
    """

    @staticmethod
    def _wizard(refine_ipf, fitter=object()):
        from spyde.actions.vector_orientation_om import VomWizard

        tree = types.SimpleNamespace(
            root=object(), diffraction_vectors=object(), _vom_wizard=None)
        wizard = VomWizard(
            session=None, tree=tree, phases=[], overlay=None,
            voltage=200.0, recip_r=1.5,
            refine_ipf=refine_ipf, fitter=fitter)
        return wizard

    def _patched(self, monkeypatch):
        """Record re-opens instead of building a plan and a window."""
        opened = []
        import spyde.actions.vector_refine_ipf as module

        def fake_open(session, signal, fitter, phases, vectors, tree, **kwargs):
            opened.append(kwargs)
            return types.SimpleNamespace(_closed=False, node=object())

        monkeypatch.setattr(module, "open_refine_ipf", fake_open)
        return opened

    def test_a_closed_heat_map_is_reopened(self, monkeypatch):
        opened = self._patched(monkeypatch)
        wizard = self._wizard(types.SimpleNamespace(_closed=True, node=None))
        wizard.ensure_refine_ipf(session=None)
        assert len(opened) == 1
        assert wizard.refine_ipf._closed is False

    def test_a_heat_map_never_opened_is_opened(self, monkeypatch):
        opened = self._patched(monkeypatch)
        wizard = self._wizard(None)
        wizard.ensure_refine_ipf(session=None)
        assert len(opened) == 1

    def test_a_reopened_heat_map_can_still_restrict_the_pattern(self, monkeypatch):
        """A mask drawn on the triangle has to redraw the matched pattern, so
        the re-opened heat map needs that overlay — not just the first one
        built at Generate."""
        opened = self._patched(monkeypatch)
        overlay = object()
        wizard = self._wizard(None)
        wizard.overlay = overlay
        wizard.ensure_refine_ipf(session=None)
        assert opened[0].get("fit_overlay") is overlay

    def test_a_live_heat_map_is_left_alone(self, monkeypatch):
        """Re-selecting the action with the window already up must not stack a
        second one on top of it."""
        opened = self._patched(monkeypatch)
        live = types.SimpleNamespace(_closed=False, node=object())
        wizard = self._wizard(live)
        wizard.ensure_refine_ipf(session=None)
        assert opened == []
        assert wizard.refine_ipf is live

    def test_nothing_is_reopened_without_a_fitter(self, monkeypatch):
        """No matcher means no correlations to draw; a window would be empty."""
        opened = self._patched(monkeypatch)
        wizard = self._wizard(None, fitter=None)
        wizard.ensure_refine_ipf(session=None)
        assert opened == []

    def test_a_torn_down_wizard_reopens_nothing(self, monkeypatch):
        """The tree is closing; re-selecting must not resurrect its windows."""
        opened = self._patched(monkeypatch)
        wizard = self._wizard(None)
        wizard._closed = True
        wizard.ensure_refine_ipf(session=None)
        assert opened == []


def _zone_axis_scan(distortion, ny: int = 3, nx: int = 4):
    """Silver patterns down six zone axes at random in-plane angles, recorded
    through a pattern distortion ``measured = distortion @ true`` — the zero
    beam included, as a peak finder reports it."""
    import torch
    from orix.crystal_map import Phase
    from scipy.spatial.transform import Rotation

    from spyde.actions.vector_orientation_quantem import phase_to_crystal
    from spyde.signals.diffraction_vectors import (
        LEGACY_N_COLS,
        SpyDEDiffractionVectors,
    )

    distortion = np.asarray(distortion, float)
    phase = Phase.from_cif(CIF)
    crystal = phase_to_crystal(phase)
    crystal.calculate_structure_factors(k_max=1.2)
    zones = [(0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 1, 2), (0, 1, 2), (1, 2, 3)]
    angles = np.random.default_rng(0).uniform(0.0, 360.0, ny * nx)
    rows, offsets = [], [0]
    for position, (iy, ix) in enumerate(np.ndindex(ny, nx)):
        zone = np.asarray(zones[position % len(zones)], float)
        align, _ = Rotation.align_vectors([[0, 0, 1]], [zone / np.linalg.norm(zone)])
        rotation = Rotation.from_euler("z", angles[position], degrees=True) * align
        x, y, z, w = rotation.as_quat()
        pattern = crystal.generate_pattern(
            torch.tensor([w, x, y, z], dtype=torch.float64), energy_ev=200e3,
            sigma_excitation=0.02)
        qx, qy, intensity = (pattern[k].cpu().numpy() for k in ("qx", "qy", "intensity"))
        strong = intensity > 0.02 * intensity.max()
        measured = np.stack([qx[strong], qy[strong]], axis=1) @ distortion.T
        rows.append([ix, iy, 0.0, 0.0, -1.0, 10 * intensity.max()])
        for (kx, ky), value in zip(measured, intensity[strong]):
            rows.append([ix, iy, kx, ky, -1.0, value])
        offsets.append(len(rows))
    flat = np.asarray(rows, dtype=np.float32).reshape(-1, LEGACY_N_COLS)
    offsets = np.asarray(offsets, dtype=np.int64)
    vectors = SpyDEDiffractionVectors(
        flat_buffer=flat, nav_offsets=[np.arange(ny + 1) * nx, offsets],
        nav_shape=(ny, nx), full_nav_shape=(ny, nx), sig_shape=(64, 64),
        sig_axes=None, kernel_radius_px=1.0, kernel_radius_data=0.02,
        offsets=offsets)
    return vectors, phase


def _fit(vectors, phase, solve_distortion, calibration=None):
    from spyde.actions.vector_orientation_quantem import (
        compute_vector_orientation_quantem,
    )
    return compute_vector_orientation_quantem(
        vectors, [phase], energy_ev=200e3, k_max=1.2,
        angle_step_zone_axis_deg=3.0, device="cpu",
        params={"solve_distortion": solve_distortion}, calibration=calibration)


class TestTheLibraryReachesEveryVector:
    """Every found vector needs reflections that can reach it, the ones in the
    pattern's corners included."""

    def test_the_reach_is_the_farthest_corner(self):
        from spyde.actions.vector_orientation_om import vector_reach
        axis = types.SimpleNamespace(offset=-1.0, scale=0.01, size=201)   # -1 .. +1
        vectors = types.SimpleNamespace(sig_axes=[axis, axis])
        assert vector_reach(vectors, 1.0, 1.0) == pytest.approx(np.sqrt(2.0))
        assert vector_reach(vectors, 0.1, 0.1) == pytest.approx(0.1 * np.sqrt(2.0))

    def test_an_off_centre_pattern_reaches_its_far_corner(self):
        from spyde.actions.vector_orientation_om import vector_reach
        x = types.SimpleNamespace(offset=-0.5, scale=0.01, size=151)      # -0.5 .. +1
        y = types.SimpleNamespace(offset=-1.0, scale=0.01, size=201)      # -1 .. +1
        vectors = types.SimpleNamespace(sig_axes=[x, y])
        assert vector_reach(vectors, 1.0, 0.5) == pytest.approx(np.sqrt(2.0))

    def test_vectors_without_axes_use_the_fallback(self):
        from spyde.actions.vector_orientation_om import vector_reach
        assert vector_reach(types.SimpleNamespace(sig_axes=None), 1.0, 0.9) == 0.9

    def test_generate_builds_the_library_to_the_corner(self, monkeypatch):
        import spyde.torch_device as _gpu
        from spyde.actions.vector_orientation_om import vom_generate_library

        monkeypatch.setattr(_gpu, "select_device", lambda: None)
        session = make_session()
        try:
            vtree = _make_vectors_tree(session)
            vplot = _signal_plot(session, vtree)
            vom_generate_library(session, vplot, {
                "cif_path": CIF, "accelerating_voltage": 200.0,
                "resolution": 12.0, "minimum_intensity": 1e-4,
            })
            assert _wait(lambda: getattr(vtree, "_vom_wizard", None) is not None
                         and vtree._vom_wizard.fitter is not None)
            # The fixture's pattern spans ±12 nm⁻¹ = ±1.2 Å⁻¹ on both axes.
            assert vtree._vom_wizard.recip_r == pytest.approx(1.2 * np.sqrt(2.0), rel=0.03)
        finally:
            close_session(session)


class TestTheEllipticalDistortionIsSolved:
    """Projector lenses leave a pattern elliptical, along any direction, and
    off-scale. That slides every row of reflections off its template and
    shows up as a uniform strain. Pooled over the scan's paired peaks it is
    measurable, and the field is refitted without it."""

    def test_an_ellipse_at_an_angle_is_recovered_and_the_refit_improves(self):
        from spyde.actions.pattern_distortion import ellipse_matrix
        vectors, phase = _zone_axis_scan(ellipse_matrix(1.02, 0.04, 35.0))
        as_recorded = _fit(vectors, phase, solve_distortion=False)
        solved = _fit(vectors, phase, solve_distortion=True)

        solve = solved.distortion_solve
        assert solve.applied
        scale, ellipticity, angle = solve.parameters()
        assert scale == pytest.approx(1.02, abs=0.002)
        assert ellipticity == pytest.approx(0.04, abs=0.002)
        assert angle == pytest.approx(35.0, abs=2.0)

        # The uniform "strain" it showed up as is gone ...
        before = np.nanmedian(np.asarray(as_recorded.strain)[..., :2])
        after = np.nanmedian(np.asarray(solved.strain)[..., :2])
        assert before < -0.01
        assert abs(after) < 0.002
        # ... and the templates fit better.
        assert np.median(solved.coarse_score) > np.median(as_recorded.coarse_score)
        first, last = solve.passes[0], solve.passes[-1]
        assert last["correlation_median"] > first["correlation_median"]

    def test_an_ellipse_along_an_axis_is_solved_too(self):
        from spyde.actions.pattern_distortion import ellipse_parameters
        distortion = np.diag([1.04, 0.99])
        vectors, phase = _zone_axis_scan(distortion)
        solve = _fit(vectors, phase, solve_distortion=True).distortion_solve
        expected = ellipse_parameters(distortion)
        scale, ellipticity, angle = solve.parameters()
        assert scale == pytest.approx(expected[0], abs=0.002)
        assert ellipticity == pytest.approx(expected[1], abs=0.002)
        assert min(angle, 180.0 - angle) < 2.0

    def test_an_undistorted_pattern_is_left_alone(self):
        vectors, phase = _zone_axis_scan(np.eye(2))
        solve = _fit(vectors, phase, solve_distortion=True).distortion_solve
        assert not solve.applied
        assert len(solve.passes) == 1, "no refit when nothing needed correcting"

    def test_off_means_off(self):
        vectors, phase = _zone_axis_scan(np.diag([1.03, 1.03]))
        assert _fit(vectors, phase, solve_distortion=False).distortion_solve is None

    def test_a_stored_correction_is_applied_before_the_fit(self):
        """Vectors corrected by the stored calibration fit as undistorted:
        nothing is left to solve."""
        from spyde.actions.pattern_distortion import ellipse_matrix
        distortion = ellipse_matrix(1.02, 0.04, 35.0)
        vectors, phase = _zone_axis_scan(distortion)
        result = _fit(vectors, phase, solve_distortion=True,
                      calibration=np.linalg.inv(distortion))
        assert not result.distortion_solve.applied
        assert abs(np.nanmedian(np.asarray(result.strain)[..., :2])) < 0.002


class TestTheCalibrationIsPyxems:
    """The ellipse is stored where pyxem keeps it, so azimuthal integration —
    and the template orientation mapping built on it — undoes it too."""

    def test_pyxem_straightens_a_ring_with_the_stored_ellipse(self):
        from spyde.pattern_calibration import affine_from_distortion
        from spyde.actions.pattern_distortion import ellipse_matrix

        size, scale = 128, 0.01
        k = (np.arange(size) - size / 2) * scale
        kx, ky = np.meshgrid(k, k)      # kx along columns, ky along rows
        distortion = ellipse_matrix(1.1, 0.06, 35.0)
        inverse = np.linalg.inv(distortion)
        true_x = inverse[0, 0] * kx + inverse[0, 1] * ky
        true_y = inverse[1, 0] * kx + inverse[1, 1] * ky
        ring = np.exp(-(np.hypot(true_x, true_y) - 0.45) ** 2 / (2 * 0.008 ** 2))

        def ring_radii(affine):
            signal = hs.signals.Signal2D(ring[None, None].astype(np.float32))
            signal.set_signal_type("electron_diffraction")
            for axis in signal.axes_manager.signal_axes:
                axis.scale, axis.offset, axis.units = scale, -size / 2 * scale, "A^-1"
            if affine is not None:
                signal.calibration.affine = affine
            polar = signal.get_azimuthal_integral2d(
                npt=90, npt_azim=72, radial_range=(0.3, 0.6), inplace=False)
            radius = np.linspace(0.3, 0.6, 90)
            return radius[np.asarray(polar.data)[0, 0].argmax(axis=0)]

        uncorrected = ring_radii(None)
        corrected = ring_radii(affine_from_distortion(distortion))
        assert np.ptp(uncorrected) > 0.02
        assert np.ptp(corrected) < 0.005, "pyxem left the ring elliptical"
        assert corrected.mean() == pytest.approx(0.45, abs=0.005)

    def test_the_conversion_round_trips(self):
        from spyde.pattern_calibration import (
            affine_from_distortion,
            distortion_from_affine,
        )
        from spyde.actions.pattern_distortion import ellipse_matrix
        distortion = ellipse_matrix(1.0, 0.05, 120.0)
        assert distortion_from_affine(affine_from_distortion(distortion)) == \
            pytest.approx(distortion)
        assert distortion_from_affine(None) == pytest.approx(np.eye(2))



def _vectors_shown_in(session, units):
    """The nm⁻¹ fixture with its detector shown in *units* (``""``: the
    label removed), and its vectors found. Returns ``(source, vectors_tree)``."""
    session._add_signal(_multi_disk_4d())
    _settle(session)
    src = next(p for p in session._plots if not p.is_navigator and p.plot_state is not None)
    source = src.signal_tree
    if units == "":
        every_axis = list(source.root.axes_manager._axes)
        for axis in list(source.root.axes_manager.signal_axes):
            index = next(i for i, each in enumerate(every_axis) if each is axis)
            session._set_axis(src, {"index": index, "field": "units", "value": ""})
    elif units != "A^-1":
        session._set_reciprocal_units(src, {"units": units})
    _settle(session)
    session._dispatch_toolbar_action(
        src, "Find Diffraction Vectors",
        {"sigma": 0.6, "kernel_radius": 3, "threshold": 0.3, "min_distance": 2,
         "subpixel": True})
    assert _wait(lambda: getattr(session.signal_trees[-1], "diffraction_vectors", None)
                 is not None), "Find Vectors never attached diffraction_vectors"
    return source, session.signal_trees[-1]


def _solved(distortion, **fields):
    from spyde.actions.pattern_distortion import DistortionSolve
    return types.SimpleNamespace(
        phases_meta=[{"name": "Ag", "point_group": "m-3m"}],
        distortion_solve=DistortionSolve(
            correction=np.linalg.inv(distortion),
            passes=[{"phases_agree": None, "correlation_median": 0.8}], **fields))


class TestTheCorrectionIsOffered:
    @pytest.mark.parametrize("units", ["A^-1", "nm^-1", "px", ""])
    def test_apply_corrects_the_calibration_whatever_unit_is_shown(self, monkeypatch, units):
        """Apply divides the dataset's Å⁻¹ calibration by the solved scale in
        any displayed unit — it used to divide the DISPLAYED scale, so a
        detector shown in px (scale 1) became 0.98, read as Å⁻¹ — and puts
        the ellipse in the calibration affine. Then the same vectors, re-run,
        start from the corrected pattern: nothing left to solve, no prompt."""
        import spyde.actions.vector_orientation_om as vom
        import spyde.actions.vector_orientation_quantem as quantem
        import spyde.pattern_calibration as pattern_calibration
        import spyde.torch_device as _gpu
        from spyde.actions.pattern_distortion import ellipse_matrix, ellipse_parameters
        from spyde.metadata_extract import _displayed_signal
        from spyde.reciprocal_units import inverse_angstrom_scales

        monkeypatch.setattr(_gpu, "select_device", lambda: None)
        session = make_session()
        try:
            source, vtree = _vectors_shown_in(session, units)
            assert pattern_calibration.vectors_source(vtree) is source
            vectors = vtree.diffraction_vectors
            assert pattern_calibration.stored_correction(vectors, vtree) == \
                pytest.approx(np.eye(2))
            # An overlay drawn on the dataset is a node of its tree too, with
            # no calibration to write to (the app's found-vectors overlay is).
            source.add_overlay(source.root, lambda **kwargs: {}, name="probe",
                               groups={"points": ("circles", {})})
            signal = _displayed_signal(source)
            before = inverse_angstrom_scales(signal)
            axes = list(signal.axes_manager.signal_axes)
            origin = [-float(a.offset) / float(a.scale) for a in axes]

            distortion = ellipse_matrix(1.02, 0.04, 35.0)
            pattern_calibration.apply_distortion_to_dataset(session, source, distortion)
            _settle(session)

            assert inverse_angstrom_scales(_displayed_signal(source)) == \
                pytest.approx([b / 1.02 for b in before])
            if units != "px":
                assert [-float(a.offset) / float(a.scale) for a in axes] == pytest.approx(origin)
            stored = pattern_calibration.distortion_from_affine(source.root.calibration.affine)
            scale, ellipticity, angle = ellipse_parameters(stored)
            assert (scale, ellipticity, angle) == pytest.approx((1.0, 0.04, 35.0), abs=1e-4)

            # Re-run: the vectors come corrected for the whole distortion.
            assert pattern_calibration.stored_correction(vectors, vtree) == \
                pytest.approx(np.linalg.inv(distortion), abs=1e-6)
            seen = {}
            monkeypatch.setattr(
                quantem, "compute_vector_orientation_quantem",
                lambda *a, **k: (seen.update(k), "RESULT")[1])
            vom._fit_field(vectors, types.SimpleNamespace(
                fitter=types.SimpleNamespace(inverse_angstrom_factor=1.0),
                phases=[object()], voltage=200.0, recip_r=1.5), {}, tree=vtree)
            assert seen["calibration"] == pytest.approx(np.linalg.inv(distortion), abs=1e-6)
        finally:
            close_session(session)

    def test_a_stored_affine_is_composed_whole(self, monkeypatch):
        """A rotation or scale already in the stored affine stays in it: the
        vectors were corrected by all of it, so Apply composes with all of
        it — it used to keep only its unit-mean symmetric part."""
        import spyde.pattern_calibration as pattern_calibration
        import spyde.torch_device as _gpu
        from spyde.actions.pattern_distortion import ellipse_matrix

        monkeypatch.setattr(_gpu, "select_device", lambda: None)
        session = make_session()
        try:
            source, vtree = _vectors_shown_in(session, "A^-1")
            angle = np.radians(10.0)
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            old = rotation @ np.diag([1.01, 0.995])
            for node in pattern_calibration.tree_signals(source):
                node.metadata.set_item(pattern_calibration.AFFINE_KEY,
                                       pattern_calibration.affine_from_distortion(old))
            vectors = vtree.diffraction_vectors
            assert pattern_calibration.stored_correction(vectors, vtree) == \
                pytest.approx(np.linalg.inv(old), abs=1e-9)
            distortion = ellipse_matrix(1.02, 0.04, 35.0)
            pattern_calibration.apply_distortion_to_dataset(session, source, distortion)
            _settle(session)
            assert pattern_calibration.stored_correction(vectors, vtree) == \
                pytest.approx(np.linalg.inv(old @ distortion), abs=1e-6)
        finally:
            close_session(session)

    def test_apply_twice_applies_once(self, monkeypatch):
        """The second Apply is refused: it compounded the correction
        (1.0404 for a 1.02 scale)."""
        import spyde.actions.vector_orientation_om as vom
        import spyde.torch_device as _gpu
        from spyde.actions.pattern_distortion import ellipse_matrix
        from spyde.metadata_extract import _displayed_signal
        from spyde.reciprocal_units import inverse_angstrom_scales

        monkeypatch.setattr(_gpu, "select_device", lambda: None)
        session = make_session()
        try:
            source, vtree = _vectors_shown_in(session, "A^-1")
            vtree.vector_orientation = _solved(ellipse_matrix(1.02, 0.04, 35.0))
            before = inverse_angstrom_scales(_displayed_signal(source))
            vplot = _signal_plot(session, vtree)
            vom.vom_apply_correction(session, vplot, {})
            _settle(session)
            vom.vom_apply_correction(session, vplot, {})
            _settle(session)
            assert inverse_angstrom_scales(_displayed_signal(source)) == \
                pytest.approx([b / 1.02 for b in before])
            assert vtree.vector_orientation.distortion_solve.written
        finally:
            close_session(session)

    @pytest.mark.parametrize("how", ["closed", "never known"])
    def test_without_its_source_nothing_is_written(self, monkeypatch, how):
        """Vectors whose dataset closed, or that were opened from a file, have
        nowhere to write a correction: the prompt says so with no Apply, and
        Apply writes nothing — it used to write onto the vectors' own window
        and re-offer forever, or raise."""
        import spyde.actions.vector_orientation_om as vom
        import spyde.pattern_calibration as pattern_calibration
        import spyde.torch_device as _gpu
        from spyde.actions.pattern_distortion import ellipse_matrix
        from spyde.metadata_extract import _displayed_signal
        from spyde.reciprocal_units import inverse_angstrom_scales

        monkeypatch.setattr(_gpu, "select_device", lambda: None)
        session = make_session()
        try:
            source, vtree = _vectors_shown_in(session, "A^-1")
            if how == "closed":
                source._spyde_closed = True
            else:
                del vtree.vectors_source
            assert pattern_calibration.vectors_source(vtree) is None
            vtree.vector_orientation = _solved(ellipse_matrix(1.02, 0.04, 35.0))
            sent = []
            monkeypatch.setattr(vom, "emit", sent.append)
            vom._emit_distortion_prompt(vtree, vtree.vector_orientation, 1)
            assert sent[-1]["found"] and not sent[-1]["can_apply"]
            assert "not open" in sent[-1]["note"]
            errors = []
            monkeypatch.setattr(vom, "emit_error", errors.append)
            vectors_before = inverse_angstrom_scales(_displayed_signal(vtree))
            vom.vom_apply_correction(session, _signal_plot(session, vtree), {})
            assert errors and "closed" in errors[0]
            assert inverse_angstrom_scales(_displayed_signal(vtree)) == \
                pytest.approx(vectors_before)
            source._spyde_closed = False
        finally:
            close_session(session)

    def test_the_source_is_not_kept_alive(self):
        import gc

        import spyde.pattern_calibration as pattern_calibration

        class _Tree:
            pass

        vectors_tree, source = _Tree(), _Tree()
        pattern_calibration.remember_source(vectors_tree, source)
        assert pattern_calibration.vectors_source(vectors_tree) is source
        del source
        gc.collect()
        assert pattern_calibration.vectors_source(vectors_tree) is None

    def test_a_distortion_too_large_for_optics_is_not_offered(self):
        """A solve past the bounds — a wrong CIF, a film strained throughout —
        is neither applied to the fit nor offered for the calibration."""
        from spyde.actions.pattern_distortion import within_bounds
        from spyde.actions.vector_orientation_display import strain_note
        from spyde.actions.vector_orientation_om import distortion_prompt

        assert within_bounds(np.diag([1.019, 1.019]) @ np.diag([1.03, 0.97]))
        assert not within_bounds(np.diag([1.08, 1.08]))
        assert not within_bounds(np.diag([1.1, 0.95]))
        vectors, phase = _zone_axis_scan(np.diag([1.08, 1.08]))
        result = _fit(vectors, phase, solve_distortion=True)
        solve = result.distortion_solve
        assert not solve.plausible and not solve.applied
        prompt = distortion_prompt(result)
        assert "too large for an optical distortion" in prompt["warning"]
        assert "check the CIF lattice parameters or the camera length" in prompt["warning"]
        assert not strain_note(result).startswith("Distortion solved")

    def test_a_solve_that_does_not_converge_says_so(self, monkeypatch):
        import spyde.actions.vector_orientation_quantem as quantem
        from spyde.actions.pattern_distortion import ellipse_matrix
        from spyde.actions.vector_orientation_display import strain_note
        from spyde.actions.vector_orientation_om import distortion_prompt

        monkeypatch.setattr(quantem, "DISTORTION_PASSES", 0)
        vectors, phase = _zone_axis_scan(ellipse_matrix(1.02, 0.04, 35.0))
        result = _fit(vectors, phase, solve_distortion=True)
        assert not result.distortion_solve.converged
        assert "did not converge" in distortion_prompt(result)["warning"]
        assert not strain_note(result).startswith("Distortion solved")

    def test_a_run_without_the_solve_resets_the_preview(self, monkeypatch):
        """Turning the solve off for a re-run puts the preview back on the
        stored correction; it kept the last run's solved one."""
        import spyde.actions.vector_orientation_om as vom
        from spyde.actions.pattern_distortion import ellipse_matrix

        prior = np.diag([0.99, 1.01])
        monkeypatch.setattr(vom, "stored_correction", lambda vectors, tree: prior)
        fitter = types.SimpleNamespace(correction=np.diag([0.9, 0.9]))
        wizard = types.SimpleNamespace(fitter=fitter, overlay=None)
        tree = types.SimpleNamespace(diffraction_vectors=object())
        vom._adopt_distortion_solve(None, tree, wizard, types.SimpleNamespace(
            distortion_solve=None))
        assert fitter.correction == pytest.approx(prior)
        solved = _solved(ellipse_matrix(1.02, 0.04, 35.0))
        vom._adopt_distortion_solve(None, tree, wizard, solved)
        assert fitter.correction == pytest.approx(solved.distortion_solve.total_correction)

    def test_the_preview_redraw_runs_on_the_main_loop(self, monkeypatch):
        """The fit's worker hands the overlay redraw to the main loop rather
        than touching the overlay itself."""
        import spyde.actions.vector_orientation_om as vom
        import spyde.actions.vector_overlay as vector_overlay
        from spyde.actions.pattern_distortion import ellipse_matrix

        redrawn, queued = [], []
        monkeypatch.setattr(vector_overlay, "set_vector_orientation_params",
                            lambda tree, node, **kw: redrawn.append(node))
        session = types.SimpleNamespace(_dispatch_to_main=queued.append)
        wizard = types.SimpleNamespace(fitter=types.SimpleNamespace(correction=np.eye(2)),
                                       overlay="node")
        vom._adopt_distortion_solve(session, types.SimpleNamespace(diffraction_vectors=None),
                                    wizard, _solved(ellipse_matrix(1.02, 0.04, 35.0)))
        assert redrawn == [] and len(queued) == 1
        queued[0]()
        assert redrawn == ["node"]

    def test_the_prompt_says_how_elliptical_at_what_angle_and_how_off_scale(self):
        from spyde.actions.vector_orientation_om import distortion_prompt
        from spyde.actions.pattern_distortion import (
            DistortionSolve,
            ellipse_matrix,
        )
        distortion = ellipse_matrix(1.018, 0.031, 177.0)
        result = types.SimpleNamespace(
            phases_meta=[{"name": "Cu"}, {"name": "Nb"}],
            distortion_solve=DistortionSolve(
                correction=np.linalg.inv(distortion),
                passes=[{"phases_agree": True, "correlation_median": 0.8},
                        {"phases_agree": True, "correlation_median": 0.85}]))
        prompt = distortion_prompt(result)
        assert prompt["ellipticity_percent"] == pytest.approx(3.1)
        assert prompt["angle_deg"] == pytest.approx(177.0)
        assert prompt["scale_percent"] == pytest.approx(1.8)
        assert prompt["phases"] == ["Cu", "Nb"] and prompt["phases_agree"] is True

        result.distortion_solve = DistortionSolve(correction=np.eye(2), passes=[{}])
        assert distortion_prompt(result) is None, "nothing to offer"


class TestTheResultIsLegible:
    def test_the_readout_names_the_phase(self, monkeypatch):
        import spyde.actions.vector_orientation_om as vom
        sent = []
        monkeypatch.setattr(vom, "emit", sent.append)
        fit = types.SimpleNamespace(
            strain=np.array([np.nan] * 3), residual=0.4, n_matched=4,
            matched_residual=0.003, strong_residual=0.004, phase_index=1,
            correlation=0.9, reliability=0.2)
        vom._emit_vom_fit(7, fit, ["Cu", "Nb"])
        assert sent[0]["phase"] == "Nb"
        assert sent[0]["strong_residual"] == pytest.approx(0.004)
        assert sent[0]["exx"] is None


    def test_the_zero_beam_and_faint_peaks_do_not_score_the_fit(self):
        from spyde.actions.vector_orientation_quantem import strong_peaks
        peaks = np.array([[0.0, 0.0, 1e5],      # zero beam
                          [0.48, 0.0, 1e4],     # strong
                          [-0.48, 0.0, 9e3],    # strong
                          [0.7, 0.3, 40.0]])    # faint
        assert strong_peaks(peaks, 0.05).tolist() == [False, True, True, False]

    def test_the_phase_chip_has_a_legend(self):
        from spyde.actions.vector_orientation_display import phase_legend_key
        result = TestThePhaseMapAndItsChips._result([[0, 1], [1, 0]],
                                                    [[0.9, 0.8], [0.0, 0.7]])
        rgba, labels = phase_legend_key(result)
        assert [label["text"].split()[0] for label in labels] == ["Cu", "Nb", "no"]
        assert labels[0]["text"].endswith("67%")
        assert rgba.shape[-1] == 4 and rgba[..., 3].any()

    def test_quality_chips_are_blank_where_nothing_fitted(self):
        from spyde.actions.vector_orientation_display import quality_views
        result = TestThePhaseMapAndItsChips._result([[0, 1], [1, 0]],
                                                    [[0.9, 0.8], [0.0, 0.7]])
        result.reliability = np.full((2, 2), 0.2, np.float32)
        views = {label: image for label, image, _ in quality_views(result)}
        assert list(views) == ["Correlation", "Reliability"]
        assert np.isnan(views["Correlation"][1, 0])
        assert views["Correlation"][0, 0] == pytest.approx(0.9)

    def test_the_strain_note_says_what_zero_means(self):
        from spyde.actions.vector_orientation_display import strain_note
        from spyde.actions.pattern_distortion import DistortionSolve
        result = TestThePhaseMapAndItsChips._result([[0, 0]], [[0.9, 0.9]])
        result.strain = np.full((1, 2, 3), -0.03, np.float32)
        result.distortion_solve = None
        assert "check calibration" in strain_note(result)
        result.distortion_solve = DistortionSolve(
            correction=np.diag([0.97, 0.97]), passes=[{}])
        assert strain_note(result).startswith("Distortion solved: 0 = mean lattice")
        assert "one spot row" in strain_note(result)
        assert len(strain_note(result)) <= 60, "one line on a small window"


BCC_CIF = """data_bcc
_cell_length_a 3.30
_cell_length_b 3.30
_cell_length_c 3.30
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_symmetry_equiv_pos_as_xyz
 'x, y, z'
loop_
_atom_site_label
_atom_site_occupancy
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_type_symbol
Nb1 1.0 0 0 0 Nb
Nb2 1.0 0.5 0.5 0.5 Nb
"""


def _overlap_scan(kind, tmp_path=None, ny=2, nx=4, angle=30.0, noise_spots=6):
    """Silver down [001] and [011] at random in-plane angles, with a second
    crystal at 60 % of the intensity: silver rotated *angle* about the beam
    (``"same"``), a bcc crystal down another zone (``"two-phase"``),
    *noise_spots* weak spots at random (``"noise"``), or nothing
    (``"single"``). Returns ``(vectors, phases)``."""
    import torch
    from orix.crystal_map import Phase
    from scipy.spatial.transform import Rotation

    from spyde.actions.vector_orientation_quantem import phase_to_crystal
    from spyde.signals.diffraction_vectors import (
        LEGACY_N_COLS,
        SpyDEDiffractionVectors,
    )

    silver = Phase.from_cif(CIF)
    phases = [silver]
    crystals = [phase_to_crystal(silver)]
    if kind == "two-phase":
        path = tmp_path / "bcc.cif"
        path.write_text(BCC_CIF)
        bcc = Phase.from_cif(str(path))
        bcc.name = "bcc"
        phases.append(bcc)
        crystals.append(phase_to_crystal(bcc))
    for crystal in crystals:
        crystal.calculate_structure_factors(k_max=1.2)

    def spots(crystal, rotation, weight):
        x, y, z, w = rotation.as_quat()
        pattern = crystal.generate_pattern(
            torch.tensor([w, x, y, z], dtype=torch.float64), energy_ev=200e3,
            sigma_excitation=0.02)
        qx, qy, value = (pattern[k].cpu().numpy() for k in ("qx", "qy", "intensity"))
        keep = value > 0.02 * value.max()
        return np.column_stack([qx[keep], qy[keep], weight * value[keep] / value.max()])

    zones = [(0, 0, 1), (0, 1, 1)]
    rng = np.random.default_rng(0)
    rows, offsets = [], [0]
    for position, (iy, ix) in enumerate(np.ndindex(ny, nx)):
        zone = np.asarray(zones[position % 2], float)
        align, _ = Rotation.align_vectors([[0, 0, 1]], [zone / np.linalg.norm(zone)])
        first = Rotation.from_euler("z", rng.uniform(0, 360), degrees=True) * align
        found = [spots(crystals[0], first, 1.0)]
        if kind == "same":
            found.append(spots(crystals[0], Rotation.from_euler("z", angle, degrees=True) * first, 0.6))
        elif kind == "two-phase":
            other = np.asarray(zones[(position + 1) % 2], float)
            align2, _ = Rotation.align_vectors([[0, 0, 1]], [other / np.linalg.norm(other)])
            found.append(spots(crystals[1], Rotation.from_euler(
                "z", rng.uniform(0, 360), degrees=True) * align2, 0.6))
        elif kind == "noise":
            radius = rng.uniform(0.3, 1.1, noise_spots)
            azimuth = rng.uniform(0, 2 * np.pi, noise_spots)
            found.append(np.column_stack([radius * np.cos(azimuth), radius * np.sin(azimuth),
                                          np.full(noise_spots, 0.05)]))
        rows.append([ix, iy, 0.0, 0.0, -1.0, 10.0])
        for kx, ky, value in np.vstack(found):
            rows.append([ix, iy, kx, ky, -1.0, value])
        offsets.append(len(rows))
    flat = np.asarray(rows, dtype=np.float32).reshape(-1, LEGACY_N_COLS)
    offsets = np.asarray(offsets, dtype=np.int64)
    vectors = SpyDEDiffractionVectors(
        flat_buffer=flat, nav_offsets=[np.arange(ny + 1) * nx, offsets],
        nav_shape=(ny, nx), full_nav_shape=(ny, nx), sig_shape=(64, 64),
        sig_axes=None, kernel_radius_px=1.0, kernel_radius_data=0.02, offsets=offsets)
    return vectors, phases


def _fit_two(vectors, phases, second_crystal=True):
    from spyde.actions import vector_second_crystal
    from spyde.actions.vector_orientation_quantem import (
        compute_vector_orientation_quantem,
    )
    return compute_vector_orientation_quantem(
        vectors, phases, energy_ev=200e3, k_max=1.2, angle_step_zone_axis_deg=3.0,
        device="cpu", params={"solve_distortion": False, "rescue_passes": 0},
        after_fit=vector_second_crystal.after_fit if second_crystal else None)


def _crosshair(vectors, phases, second_crystal=True):
    from spyde.actions.vector_orientation_quantem import (
        PeaksAdapter,
        SinglePatternFitter,
        phase_to_crystal,
    )
    from spyde.signals.orientation_map import phase_to_dict
    return SinglePatternFitter(
        [phase_to_crystal(p) for p in phases], PeaksAdapter(vectors),
        energy_ev=200e3, k_max=1.2, angle_step_zone_axis_deg=3.0,
        second_crystal=second_crystal, phases_meta=[phase_to_dict(p) for p in phases])


def _crosshair_fit(fitter, rows):
    from spyde.actions.vector_second_crystal import fit_with_second
    return fit_with_second(fitter, rows) if fitter.second_crystal else fitter.fit(rows)


class TestTheSecondCrystal:
    """Where the beam records two crystals, the spots the first leaves are
    matched again over every phase, and a second crystal is kept only where it
    is clearly not noise."""

    def test_a_second_grain_of_the_same_phase_is_found_at_its_angle(self):
        vectors, phases = _overlap_scan("same")
        second = _fit_two(vectors, phases).second_crystal
        assert second.accepted.all()
        assert (second.phase_idx == 0).all()
        assert np.asarray(second.misorientation_deg) == pytest.approx(30.0, abs=1.0)
        assert ((second.fraction > 0.2) & (second.fraction < 0.5)).all()

    def test_a_second_phase_is_found_with_no_angle_to_the_first(self, tmp_path):
        """An angle between two different lattices means nothing."""
        vectors, phases = _overlap_scan("two-phase", tmp_path)
        result = _fit_two(vectors, phases)
        assert (np.asarray(result.phase_idx) == 0).all()
        second = result.second_crystal
        assert second.accepted.all()
        assert (second.phase_idx == 1).all()
        assert np.isnan(second.misorientation_deg).all()
        assert not second.twin.any()

    def test_noise_is_rejected_by_the_chance_baseline(self, monkeypatch):
        """Thirty random spots: some orientation always explains a few. Only
        the baseline — the same spots at random azimuths — rejects them."""
        import spyde.actions.vector_second_crystal as module
        vectors, phases = _overlap_scan("noise", noise_spots=30)
        assert not _fit_two(vectors, phases).second_crystal.accepted.any()
        monkeypatch.setattr(module, "NULL_MARGIN", -1.0)
        assert _fit_two(vectors, phases).second_crystal.accepted.any(), \
            "the scan no longer tests the baseline"

    def test_the_first_crystal_again_is_not_a_second(self, monkeypatch):
        """3° from the first, the same phase: the first again, as far as a
        second crystal goes."""
        import spyde.actions.vector_second_crystal as module
        vectors, phases = _overlap_scan("same", angle=3.0)
        second = _fit_two(vectors, phases).second_crystal
        assert second.candidates.all() and not second.accepted.any()
        monkeypatch.setattr(module, "SAME_CRYSTAL_DEG", -1.0)
        assert _fit_two(vectors, phases).second_crystal.accepted.all(), \
            "the scan no longer tests the rule"

    def test_the_spot_count_is_read_when_it_runs(self, monkeypatch):
        import spyde.actions.vector_second_crystal as module
        monkeypatch.setattr(module, "MIN_SPOTS", 1000)
        vectors, phases = _overlap_scan("same")
        assert not _fit_two(vectors, phases).second_crystal.candidates.any()

    def test_the_first_crystal_is_refitted_without_the_seconds_spots(self):
        """Where a second crystal is kept, the first is the fit to its own
        spots alone: here the second pulls one position's fit 0.2° off."""
        from spyde.actions.vector_second_crystal import misorientation_deg, point_group
        group = point_group({"point_group": "m-3m"})
        alone = _fit_two(*_overlap_scan("single"), second_crystal=False).quats.reshape(-1, 4)
        vectors, phases = _overlap_scan("same", angle=8.0)
        on = _fit_two(vectors, phases)
        off = _fit_two(vectors, phases, second_crystal=False)
        assert on.second_crystal.accepted.all()
        assert misorientation_deg(off.quats.reshape(-1, 4), alone, group).max() > 0.15, \
            "the second crystal no longer pulls the first"
        assert misorientation_deg(on.quats.reshape(-1, 4), alone, group).max() < 0.1
        # Its quality maps are the fit to every spot's.
        np.testing.assert_array_equal(on.coarse_score, off.coarse_score)
        np.testing.assert_array_equal(on.n_matched, off.n_matched)

    def test_a_sigma3_twin_and_nothing_else(self):
        """60° about <111> of a cubic crystal, in any of its equivalents; not
        60° about <110>, and nothing in a crystal that is not cubic."""
        from orix.quaternion import Orientation, Rotation

        from spyde.actions.vector_second_crystal import (
            is_twin,
            misorientation_deg,
            point_group,
        )
        cubic = point_group({"point_group": "m-3m"})
        first = Orientation.random(50).data

        def turned(axis, angle=60.0):
            step = Rotation.from_axes_angles(axis, angle, degrees=True)
            return (step * Rotation(first)).data

        assert is_twin(first, turned([1, 1, 1]), cubic).all()
        assert is_twin(first, turned([1, -1, 1]), cubic).all()
        assert misorientation_deg(first, turned([1, 1, 1]), cubic) == pytest.approx(60.0, abs=1e-6)
        assert not is_twin(first, turned([1, 1, 0]), cubic).any()
        assert not is_twin(first, turned([1, 1, 1], 45.0), cubic).any()
        hexagonal = point_group({"point_group": "6/mmm"})
        assert not is_twin(first, turned([1, 1, 1]), hexagonal).any()

    def test_smoothing_keeps_it_and_measures_it_again(self):
        """Both on: the smoothed result keeps the distortion solve and the
        second crystal, whose angle is to the first crystal as smoothed."""
        import dataclasses

        from orix.quaternion import Rotation

        from spyde.actions import vector_second_crystal
        from spyde.actions.orientation_smooth import smooth_orientation_field
        from spyde.actions.vector_orientation_quantem import (
            compute_vector_orientation_quantem,
        )
        vectors, phases = _overlap_scan("same")
        result = compute_vector_orientation_quantem(
            vectors, phases, energy_ev=200e3, k_max=1.2, angle_step_zone_axis_deg=3.0,
            device="cpu", params={"solve_distortion": True, "rescue_passes": 0},
            after_fit=vector_second_crystal.after_fit)
        assert result.distortion_solve is not None and result.second_crystal is not None
        # The first crystal turned 2° about the beam everywhere, as a
        # smoothing might: the second's angle to it is no longer 30°.
        turn = Rotation.from_axes_angles([0, 0, 1], 2.0, degrees=True)
        turned = (Rotation(result.quats.reshape(-1, 4)) * turn).data
        result = dataclasses.replace(result, quats=turned.reshape(result.quats.shape)
                                     .astype(np.float32))
        smoothed = smooth_orientation_field(result)
        assert smoothed.distortion_solve is result.distortion_solve
        second = smoothed.second_crystal
        assert second.accepted.all()
        assert np.abs(np.asarray(second.misorientation_deg) - 30.0) == pytest.approx(2.0, abs=0.5)

    def test_a_single_crystal_with_noise_has_no_second(self):
        vectors, phases = _overlap_scan("noise")
        second = _fit_two(vectors, phases).second_crystal
        assert second.candidates.any(), "the noise did leave spots to try"
        assert not second.accepted.any()

    def test_off_means_off(self):
        vectors, phases = _overlap_scan("same")
        assert _fit_two(vectors, phases, second_crystal=False).second_crystal is None

    def test_the_crosshair_finds_it_too_and_only_when_on(self):
        vectors, phases = _overlap_scan("same")
        fit = _crosshair_fit(_crosshair(vectors, phases), vectors.at(0, 0))
        assert fit.second_tried and fit.second is not None and fit.second.accepted
        assert fit.second.misorientation_deg == pytest.approx(30.0, abs=1.0)
        off = _crosshair_fit(_crosshair(vectors, phases, False), vectors.at(0, 0))
        assert off.second is None and not off.second_tried

    def test_the_crosshair_is_the_map_at_every_position(self, tmp_path):
        """The crosshair runs the map's own procedure on one position: the
        same second crystal, baseline and verdict, and the same first crystal
        after its refit."""
        from spyde.actions.vector_second_crystal import misorientation_deg, point_group
        for kind in ("same", "two-phase", "noise"):
            vectors, phases = _overlap_scan(kind, tmp_path)
            result = _fit_two(vectors, phases)
            second = result.second_crystal
            fitter = _crosshair(vectors, phases)
            ny, nx = vectors.nav_shape
            for iy, ix in np.ndindex(ny, nx):
                fit = _crosshair_fit(fitter, vectors.at(iy, ix))
                where = (kind, iy, ix)
                assert fit.second is not None or not second.candidates[iy, ix], where
                if fit.second is None:
                    continue
                assert fit.second.accepted == second.accepted[iy, ix], where
                assert fit.second.null_correlation == pytest.approx(
                    float(second.null_correlation[iy, ix]), abs=1e-3), where
                assert fit.second.correlation == pytest.approx(
                    float(second.correlation[iy, ix]), abs=1e-3), where
                if not fit.second.accepted:
                    continue
                assert fit.second.phase_index == second.phase_idx[iy, ix], where
                assert fit.second.n_spots == second.n_spots[iy, ix], where
                assert fit.phase_index == result.phase_idx[iy, ix], where
                assert fit.correlation == pytest.approx(
                    float(result.coarse_score[iy, ix]), abs=1e-3), where
                group = point_group(result.phases_meta[fit.phase_index])
                assert misorientation_deg(fit.quat, result.quats[iy, ix], group)[0] < 0.5, where
                np.testing.assert_allclose(fit.strain, result.strain[iy, ix], atol=2e-4,
                                           err_msg=str(where))

    def test_the_baseline_is_the_same_in_every_process(self):
        """The chance baseline's draws are seeded by the spots, not by
        ``hash()``, which Python salts per process."""
        import subprocess
        import sys
        code = ("import warnings; warnings.filterwarnings('ignore'); "
                "from spyde.tests.migrated.test_vector_orientation_om import "
                "_overlap_scan, _crosshair, _crosshair_fit; "
                "vectors, phases = _overlap_scan('noise'); "
                "fit = _crosshair_fit(_crosshair(vectors, phases), vectors.at(0, 1)); "
                "print(repr(fit.second.null_correlation))")
        runs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               env=dict(os.environ, PYTHONHASHSEED=seed), timeout=600,
                               check=False)
                for seed in ("1", "2")]
        outputs = [run.stdout.strip().splitlines()[-1] if run.stdout.strip() else run.stderr
                   for run in runs]
        assert all(run.returncode == 0 for run in runs), outputs
        assert outputs[0] == outputs[1]

    def test_the_overlay_and_the_readout_carry_it(self, monkeypatch):
        import dataclasses

        import spyde.actions.vector_orientation_om as vom
        from spyde.actions.vector_overlay import DetectorPixels, quantem_orientation_fit
        from spyde.actions.vector_second_crystal import SecondFit

        second = SecondFit(accepted=True, phase_index=1, quat=np.array([1, 0, 0, 0.0]),
                           correlation=0.9, null_correlation=0.4,
                           spots=np.array([[0.3, 0.1], [-0.2, 0.4]], np.float32),
                           intensities=np.array([1.0, 0.5], np.float32), n_spots=5,
                           fraction=0.18, misorientation_deg=37.0, twin=False)
        fit = types.SimpleNamespace(
            spots=np.array([[0.1, 0.1]], np.float32), intensities=np.array([1.0], np.float32),
            second=second, strain=np.array([np.nan] * 3), residual=0.01, n_matched=3,
            matched_residual=0.01, strong_residual=0.01, phase_index=0,
            correlation=0.9, reliability=0.2)
        fitter = types.SimpleNamespace(fit=lambda rows: fit)
        pixels = DetectorPixels(0.01, -0.32, 0.01, -0.32, 64, 64, 1.0)
        rows = np.array([[0, 0, 0.1, 0.1, -1, 1.0]], np.float32)
        value = quantem_orientation_fit(rows=rows, pixels=pixels, fitter=fitter, params={})
        assert value["second"]["data"].shape == (2, 2)
        assert all(c.startswith("rgba(48,208,255,") for c in value["second"]["edgecolors"])

        sent = []
        monkeypatch.setattr(vom, "emit", sent.append)
        fit.second_tried = True
        vom._emit_vom_fit(7, fit, ["Cu", "Nb"])
        assert sent[0]["second"] == {"phase": "Nb", "fraction": pytest.approx(0.18),
                                     "misorientation": pytest.approx(37.0), "twin": False}
        fit.second = None
        fit.second_tried = True
        vom._emit_vom_fit(7, fit, ["Cu", "Nb"])
        assert sent[1]["second"] is None and sent[1]["second_tried"]
        # "off", not "none", when the fit did not look.
        fit.second_tried = False
        vom._emit_vom_fit(7, fit, ["Cu", "Nb"])
        assert sent[2]["second"] is None and not sent[2]["second_tried"]
        # Across phases there is no angle to report.
        fit.second = dataclasses.replace(second, misorientation_deg=float("nan"))
        vom._emit_vom_fit(7, fit, ["Cu", "Nb"])
        assert sent[3]["second"]["misorientation"] is None

    def test_the_toggle_reaches_the_crosshair_before_the_overlay_is_up(self, monkeypatch):
        import spyde.actions.vector_orientation_om as vom
        fitter = types.SimpleNamespace(second_crystal=False)
        tree = types.SimpleNamespace(_vom_wizard=types.SimpleNamespace(fitter=fitter,
                                                                       overlay=None))
        monkeypatch.setattr(vom, "_src_plot_tree", lambda session, plot: (None, tree))
        vom.vom_refine(None, None, {"second_crystal": True})
        assert fitter.second_crystal is True

    def test_its_chips(self):
        from spyde.actions.vector_orientation_display import (
            second_crystal_views,
            second_legend_key,
        )
        from spyde.actions.vector_second_crystal import SecondCrystal
        result = TestThePhaseMapAndItsChips._result([[0, 1], [1, 0]], [[0.9, 0.8], [0.7, 0.7]])
        result.second_crystal = SecondCrystal(
            accepted=np.array([[True, False], [True, False]]),
            candidates=np.ones((2, 2), bool),
            phase_idx=np.array([[1, -1], [1, -1]], np.int16),
            quats=np.tile(np.array([1, 0, 0, 0], np.float32), (2, 2, 1)),
            correlation=np.full((2, 2), 0.9, np.float32),
            null_correlation=np.full((2, 2), 0.4, np.float32),
            n_spots=np.full((2, 2), 5, np.int16),
            fraction=np.array([[0.2, 0], [0.3, 0]], np.float32),
            misorientation_deg=np.array([[37.0, np.nan], [60.0, np.nan]], np.float32),
            twin=np.array([[False, False], [False, False]]))
        rgb_views, scalar_views = second_crystal_views(result)
        assert [label for label, _ in rgb_views] == ["2nd crystal", "2nd IPF-Z"]
        assert [label for label, _, _ in scalar_views] == ["2nd fraction", "2nd misorientation, same phase"]
        assert np.isnan(scalar_views[0][1][0, 1])
        _rgba, labels = second_legend_key(result)
        assert [label["text"].split()[0] for label in labels] == ["Cu", "Nb", "twin", "none"]
        result.second_crystal = None
        assert second_crystal_views(result) == ([], [])
