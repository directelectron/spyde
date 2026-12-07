"""
GPU-vs-CPU parity for the batch orientation matcher.

``_match_chunk`` sends a chunk through pyxem's CUDA matcher on the GPU lane and
through pyxem's numba CPU matcher everywhere else. The two must give the same
answer: the same template, in-plane angle and mirror at every position, and the
same correlation up to the GPU kernel's float32 accumulator.

Where they differ, it must be a TIE, and the test proves each one: the GPU's
pick, scored on the CPU in float64, is exactly as good as the CPU's own pick.
Ties are expected on spot patterns — a template with a 2-fold axis scores the
same at angles 180 degrees apart, a template with a mirror plane scores the
same mirrored, and neighboring library templates can render identical spot
sets inside the radial cutoff. The GPU rounds correlations to float32, so it
breaks those ties by first index where the CPU breaks them on float64 noise.
"""
from __future__ import annotations

import numpy as np
import pytest

from spyde.actions import orientation_compute as oc
from spyde.tests.migrated.test_orientation_compute import (
    RECIP_RADIUS, _al_phase, _make_signal_from_templates,
    _reference_calibration_signal,
)

requires_gpu = pytest.mark.skipif(
    not oc.gpu_matching_available(),
    reason="pyxem's GPU matcher needs CuPy and a CUDA device")

N_BEST = 3
GAMMA = 0.5
# The GPU kernel accumulates in float64 but stores each correlation as float32
# (pyxem's `_match_polar_to_polar_library_gpu`): relative error <= 2**-24.
CORR_RTOL = 1e-6


@pytest.fixture(scope="module")
def library():
    return oc.generate_library_from_phases(
        [_al_phase()], accelerating_voltage=200, resolution=4,
        minimum_intensity=1e-4, reciprocal_radius=RECIP_RADIUS,
    )


@pytest.fixture(scope="module")
def cache(library):
    return oc.build_matching_cache(_reference_calibration_signal(), library)


@pytest.fixture(scope="module")
def scan(library):
    """8x8 scan, each position one library template at a known random
    in-plane rotation, with a little noise so few positions are degenerate."""
    quats, _ = oc.template_tables(library)
    rng = np.random.default_rng(7)
    n = 64
    picks = rng.choice(len(quats), size=n, replace=True)
    angles = rng.uniform(-180.0, 180.0, size=n)
    s = _make_signal_from_templates(library, picks, inplane=list(angles),
                                    nav_shape=(8, 8))
    noise = rng.normal(0.0, 0.02, s.data.shape).astype(np.float32)
    s.data = np.asarray(s.data) + noise
    return s


def _match(block, cache, monkeypatch, *, gpu: bool):
    """`_match_chunk` with the GPU lane forced on or off, and proof it ran."""
    calls = []
    real = oc._match_patterns_gpu

    def _spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(oc, "_match_patterns_gpu", _spy)
    if gpu:
        monkeypatch.delenv("SPYDE_FV_GPU", raising=False)
    else:
        monkeypatch.setenv("SPYDE_FV_GPU", "off")
    out = oc._match_chunk(block, cache, n_best=N_BEST, gamma=GAMMA)
    assert bool(calls) == gpu, "the requested lane did not run"
    return out


def _cpu_score(pattern, cache, lib_idx, angle_deg, mirror):
    """Correlation of one (template, in-plane bin, mirror) on the CPU in
    float64 — pyxem's kernel arithmetic, written out for a single shift."""
    from pyxem.utils._azimuthal_integrations import _slice_radial_integrate
    NR, NA = cache["NR"], cache["NA"]
    with oc.PYXEM_LOCK:
        polar = _slice_radial_integrate(
            np.asarray(pattern, float), cache["factors"], cache["factors_slice"],
            cache["slices"], NR, NA, mean=True)
    polar = np.nan_to_num(polar ** GAMMA).T          # (NA, NR)
    shift = int(round((angle_deg + 180.0) / 360.0 * NA)) % NA
    r = cache["r_templates"][lib_idx]
    t = cache["theta_templates"][lib_idx]
    i = cache["intensities_norm"][lib_idx]
    keep = np.cumprod(r != 0).astype(bool)           # the kernels stop at r == 0
    r, t, i = r[keep], t[keep], i[keep]
    rows = (t + shift) % NA if mirror > 0 else (NA - t + shift) % NA
    return float(np.sum(polar[rows, r] * i))


@requires_gpu
class TestGpuCpuParity:

    def test_same_answer_or_a_proven_tie(self, scan, cache, monkeypatch):
        block = np.asarray(scan.data)
        cpu = _match(block, cache, monkeypatch, gpu=False)
        gpu = _match(block, cache, monkeypatch, gpu=True)
        assert cpu.shape == gpu.shape == (8, 8, N_BEST, 4)

        # Every position: the best correlation agrees to float32 precision.
        np.testing.assert_allclose(gpu[..., 0, oc.COL_CORR],
                                   cpu[..., 0, oc.COL_CORR], rtol=CORR_RTOL)

        c = cpu[..., 0, :].reshape(-1, 4)
        g = gpu[..., 0, :].reshape(-1, 4)
        same = np.all(c[:, [oc.COL_LIB_IDX, oc.COL_ANGLE, oc.COL_MIRROR]]
                      == g[:, [oc.COL_LIB_IDX, oc.COL_ANGLE, oc.COL_MIRROR]], axis=1)
        # Measured 60/64 identical on this scan; ties are the exception.
        assert same.mean() >= 0.9, f"only {same.sum()}/{same.size} identical"

        frames = block.reshape((-1,) + block.shape[2:])
        for p in np.flatnonzero(~same):
            cpu_best = _cpu_score(frames[p], cache, int(c[p, 0]), c[p, 2], c[p, 3])
            gpu_pick = _cpu_score(frames[p], cache, int(g[p, 0]), g[p, 2], g[p, 3])
            assert gpu_pick == pytest.approx(cpu_best, rel=CORR_RTOL), (
                f"position {p}: GPU pick {g[p]} scores {gpu_pick} on the CPU, "
                f"the CPU's best {c[p]} scores {cpu_best} — not a tie")

    def test_full_compute_matches(self, scan, library, cache, monkeypatch):
        """Through `_do_compute_orientations` (several chunks in flight on the
        threaded scheduler, so GPU chunks overlap with no PYXEM_LOCK)."""
        params = dict(n_best=N_BEST, gamma=GAMMA, normalize_templates=True)
        monkeypatch.setenv("SPYDE_FV_GPU", "off")
        om_cpu = oc._do_compute_orientations(scan, library, params, cache=cache)
        monkeypatch.delenv("SPYDE_FV_GPU")
        om_gpu = oc._do_compute_orientations(scan, library, params, cache=cache)
        np.testing.assert_allclose(om_gpu.corr[..., 0], om_cpu.corr[..., 0],
                                   rtol=CORR_RTOL)
        assert om_gpu.quats.shape == om_cpu.quats.shape

    def test_rot_mask_maps_back_to_global_indices(self, scan, cache, monkeypatch):
        n_templates = cache["r_templates"].shape[0]
        mask = np.zeros(n_templates, bool)
        mask[::3] = True
        block = np.asarray(scan.data)[:2, :2]
        kw = dict(n_best=N_BEST, gamma=GAMMA, rot_mask=mask)
        monkeypatch.setenv("SPYDE_FV_GPU", "off")
        cpu = oc._match_chunk(block, cache, **kw)
        monkeypatch.delenv("SPYDE_FV_GPU")
        gpu = oc._match_chunk(block, cache, **kw)
        assert np.all(gpu[..., oc.COL_LIB_IDX] % 3 == 0)
        np.testing.assert_allclose(gpu[..., 0, oc.COL_CORR],
                                   cpu[..., 0, oc.COL_CORR], rtol=CORR_RTOL)


class TestLaneChoice:
    """No GPU needed: these pin which matcher a chunk task picks."""

    def test_off_means_cpu(self, monkeypatch):
        monkeypatch.setattr(oc, "gpu_matching_available", lambda: True)
        monkeypatch.setenv("SPYDE_FV_GPU", "off")
        assert oc._gpu_lane_allowed() is False

    def test_no_gpu_means_cpu(self, monkeypatch):
        monkeypatch.setattr(oc, "gpu_matching_available", lambda: False)
        monkeypatch.delenv("SPYDE_FV_GPU", raising=False)
        assert oc._gpu_lane_allowed() is False

    def test_device_failure_falls_back_to_cpu(self, scan, cache, monkeypatch):
        block = np.asarray(scan.data)[:1, :2]
        monkeypatch.setenv("SPYDE_FV_GPU", "off")
        expected = oc._match_chunk(block, cache, n_best=N_BEST, gamma=GAMMA)

        def _boom(*args, **kwargs):
            raise RuntimeError("out of device memory")

        monkeypatch.delenv("SPYDE_FV_GPU")
        monkeypatch.setattr(oc, "gpu_matching_available", lambda: True)
        monkeypatch.setattr(oc, "_match_patterns_gpu", _boom)
        got = oc._match_chunk(block, cache, n_best=N_BEST, gamma=GAMMA)
        np.testing.assert_array_equal(got, expected)
