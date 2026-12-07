"""
Torch-vs-numba parity for the batch orientation matcher.

``_match_chunk`` sends a chunk through pyxem's matcher on torch
(``spyde.external.pyxem.torch_template_matching``) on the GPU lane, and through
pyxem's numba CPU matcher everywhere else. The two must give the same answer:
the same template, in-plane angle and mirror at every position, and the same
correlation, which the torch path computes exactly in float64.

Where the picks differ it must be a TIE, and the tests prove each one: the
torch pick, scored on the CPU in float64, is exactly as good as the CPU's own
pick. Ties are expected on spot patterns — a template with a 2-fold axis scores
the same at angles 180 degrees apart, a template with a mirror plane scores the
same mirrored, and neighboring library templates can render identical spot
sets inside the radial cutoff. The two paths sum the spots in different orders,
so they break those ties on different float64 noise.

The torch maths also runs on torch's CPU device here, so the parity is checked
on every machine, CI included; the CUDA tests skip without a CUDA device.
"""
from __future__ import annotations

import numpy as np
import pytest

from spyde.actions import orientation_compute as oc
from spyde.external.pyxem import torch_template_matching as tm
from spyde.tests.migrated.test_orientation_compute import (
    RECIP_RADIUS, _al_phase, _make_signal_from_templates,
    _reference_calibration_signal,
)

torch = pytest.importorskip("torch")

requires_cuda = pytest.mark.skipif(
    not oc.gpu_matching_available(), reason="torch has no CUDA device")
DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]

N_BEST = 3
GAMMA = 0.5
# Both paths score in float64 and differ only in summation order.
CORR_RTOL = 1e-9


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


def _cpu_polar(pattern, cache):
    """(NA, NR) polar image exactly as the CPU lane builds it."""
    NR, NA = cache["NR"], cache["NA"]
    with oc.PYXEM_LOCK:
        polar = tm.pyxem_original("_slice_radial_integrate")(
            np.asarray(pattern, float), cache["factors"], cache["factors_slice"],
            cache["slices"], NR, NA, mean=True)
    return np.nan_to_num(polar ** GAMMA).T


def _cpu_score(pattern, cache, lib_idx, shift, mirror):
    """Correlation of one (template, in-plane bin, mirror) on the CPU in
    float64 — pyxem's kernel arithmetic, written out for a single shift."""
    polar = _cpu_polar(pattern, cache)
    NA = cache["NA"]
    r = cache["r_templates"][lib_idx]
    t = cache["theta_templates"][lib_idx]
    i = cache["intensities_norm"][lib_idx]
    keep = np.cumprod(r != 0).astype(bool)           # the kernels stop at r == 0
    r, t, i = r[keep], t[keep], i[keep]
    rows = (t + shift) % NA if mirror > 0 else (shift - t) % NA
    return float(np.sum(polar[rows, r] * i))


def _shift(angle_deg, NA):
    return int(round((angle_deg + 180.0) / 360.0 * NA)) % NA


def _assert_same_or_tie(cpu_rows, torch_rows, frames, cache, *, angles_in_degrees,
                        min_identical=0.9):
    """Best rows (P, 4) of both paths: correlations equal everywhere, picks
    identical at most positions, and every other position a proven tie."""
    NA = cache["NA"]
    np.testing.assert_allclose(torch_rows[:, oc.COL_CORR], cpu_rows[:, oc.COL_CORR],
                               rtol=CORR_RTOL)
    cols = [oc.COL_LIB_IDX, oc.COL_ANGLE, oc.COL_MIRROR]
    same = np.all(cpu_rows[:, cols] == torch_rows[:, cols], axis=1)
    assert same.mean() >= min_identical, f"only {same.sum()}/{same.size} identical"
    for p in np.flatnonzero(~same):
        picks = []
        for row in (cpu_rows[p], torch_rows[p]):
            shift = _shift(row[2], NA) if angles_in_degrees else int(row[2])
            picks.append(_cpu_score(frames[p], cache, int(row[0]), shift, row[3]))
        assert picks[1] == pytest.approx(picks[0], rel=CORR_RTOL), (
            f"position {p}: torch pick {torch_rows[p]} scores {picks[1]} on the "
            f"CPU, the CPU's best {cpu_rows[p]} scores {picks[0]} — not a tie")


def _cpu_rows(frames, cache, n_keep=None, frac_keep=1.0):
    match = tm.pyxem_original("_mixed_matching_lib_to_polar")
    with oc.PYXEM_LOCK:
        return np.stack([
            match(_cpu_polar(f, cache), cache["integrated"], cache["r_templates"],
                  cache["theta_templates"], cache["intensities_norm"],
                  n_keep, frac_keep, N_BEST)
            for f in frames])


def _torch_rows(frames, cache, device, n_keep=None, frac_keep=1.0):
    return tm.index_cartesian_patterns(
        frames, cache["factors"], cache["factors_slice"], cache["slices"],
        cache["NR"], cache["NA"], cache["integrated"], cache["r_templates"],
        cache["theta_templates"], cache["intensities_norm"], n_keep, frac_keep,
        N_BEST, gamma=GAMMA, device=torch.device(device))


# ─────────────────────────────────────────────────────────────────────────────
# The torch maths, on every device
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("device", DEVICES)
class TestTorchMaths:

    def test_unwrap_matches_pyxem(self, scan, cache, device):
        frames = np.asarray(scan.data).reshape((-1,) + scan.data.shape[2:])[:4]
        NR, NA = cache["NR"], cache["NA"]
        mask = np.zeros(frames.shape[1:], bool)
        mask[:10, :] = True
        original = tm.pyxem_original("_slice_radial_integrate")
        for kwargs in (dict(mean=True), dict(mean=False), dict(mean=True, mask=mask)):
            got = tm.slice_radial_integrate_batch(
                frames, cache["factors"], cache["factors_slice"], cache["slices"],
                NR, NA, device=torch.device(device), **kwargs).cpu().numpy()
            with oc.PYXEM_LOCK:
                expected = np.stack([original(
                    f.astype(float), cache["factors"], cache["factors_slice"],
                    cache["slices"], NR, NA, **kwargs) for f in frames])
            np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    def test_matching_same_answer_or_a_proven_tie(self, scan, cache, device):
        frames = np.asarray(scan.data).reshape((-1,) + scan.data.shape[2:])
        cpu = _cpu_rows(frames, cache)
        got = _torch_rows(frames, cache, device)
        assert got.shape == cpu.shape == (64, N_BEST, 4)
        _assert_same_or_tie(cpu[:, 0], got[:, 0], frames, cache, angles_in_degrees=False)
        # the whole n-best list, not only the best
        np.testing.assert_allclose(got[..., 1], cpu[..., 1], rtol=CORR_RTOL)

    def test_prefilter_keeps_the_same_templates_up_to_ties(self, scan, cache, device):
        """frac_keep < 1: pyxem keeps the best-scoring templates by integrated
        profile. Equivalent templates share a profile exactly, and numpy's argsort
        orders a tie at the cutoff arbitrarily, so where the two paths differ the
        cutoff must be tied and both picks inside it."""
        frames = np.asarray(scan.data).reshape((-1,) + scan.data.shape[2:])
        frac_keep = 0.1
        cpu = _cpu_rows(frames, cache, frac_keep=frac_keep)
        got = _torch_rows(frames, cache, device, frac_keep=frac_keep)
        n_kept = max(round(frac_keep * cache["integrated"].shape[0]), 1)
        NR = cache["NR"]
        same = np.isclose(got[:, 0, 1], cpu[:, 0, 1], rtol=CORR_RTOL)
        assert same.mean() >= 0.8
        for p in np.flatnonzero(~same):
            radial = _cpu_polar(frames[p], cache).sum(0) * np.arange(NR) / NR
            fast = (cache["integrated"] * radial).sum(1)
            cutoff = np.sort(fast)[::-1][n_kept - 1]
            assert np.sum(fast == cutoff) > 1, f"position {p}: no tie at the cutoff"
            for row in (cpu[p, 0], got[p, 0]):
                assert fast[int(row[0])] >= cutoff

    def test_library_gpu_stand_in_matches_pyxem_cpu(self, scan, cache, device):
        from pyxem.utils.indexation_utils import _match_polar_to_polar_library_cpu
        frame = np.asarray(scan.data)[0, 0]
        polar = _cpu_polar(frame, cache)
        args = (cache["r_templates"], cache["theta_templates"], cache["intensities_norm"])
        expected = _match_polar_to_polar_library_cpu(polar, *args)
        got = tm._match_polar_to_polar_library_gpu(
            torch.as_tensor(polar, device=device), *args)
        assert all(torch.is_tensor(g) for g in got)
        assert got[0].dtype == torch.int32 and got[1].dtype == torch.float32
        for g, e in zip(got[1::2], expected[1::2]):            # correlations
            np.testing.assert_allclose(g.cpu().numpy(), e, rtol=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# _match_chunk's GPU lane
# ─────────────────────────────────────────────────────────────────────────────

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


@requires_cuda
class TestGpuLane:

    def test_same_answer_or_a_proven_tie(self, scan, cache, monkeypatch):
        block = np.asarray(scan.data)
        cpu = _match(block, cache, monkeypatch, gpu=False)
        gpu = _match(block, cache, monkeypatch, gpu=True)
        assert cpu.shape == gpu.shape == (8, 8, N_BEST, 4)
        frames = block.reshape((-1,) + block.shape[2:])
        # the chunk stores float32 rows
        c, g = cpu[..., 0, :].reshape(-1, 4), gpu[..., 0, :].reshape(-1, 4)
        np.testing.assert_array_equal(g[:, oc.COL_CORR], c[:, oc.COL_CORR])
        _assert_same_or_tie(c.astype(float), g.astype(float), frames, cache,
                            angles_in_degrees=True)

    def test_full_compute_matches(self, scan, library, cache, monkeypatch):
        """Through `_do_compute_orientations` (several chunks in flight on the
        threaded scheduler, so GPU chunks overlap with no PYXEM_LOCK)."""
        params = dict(n_best=N_BEST, gamma=GAMMA, normalize_templates=True)
        monkeypatch.setenv("SPYDE_FV_GPU", "off")
        om_cpu = oc._do_compute_orientations(scan, library, params, cache=cache)
        monkeypatch.delenv("SPYDE_FV_GPU")
        om_gpu = oc._do_compute_orientations(scan, library, params, cache=cache)
        np.testing.assert_array_equal(om_gpu.corr[..., 0], om_cpu.corr[..., 0])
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
        np.testing.assert_array_equal(gpu[..., 0, oc.COL_CORR], cpu[..., 0, oc.COL_CORR])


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

    def test_cpu_lane_never_asks_torch_about_cuda(self, monkeypatch):
        """The stand-ins' NumPy dispatch checks the lane policy first, so a
        CPU-lane worker never initialises CUDA."""
        def _forbidden():
            raise AssertionError("asked torch about CUDA on the CPU lane")

        monkeypatch.setattr(tm, "cuda_device", _forbidden)
        monkeypatch.setenv("SPYDE_FV_GPU", "off")
        assert tm._numpy_device() is None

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


def test_device_cache_finds_arrays_by_identity_then_content(monkeypatch):
    """The same arrays again (mask None included) are found without hashing
    them; equal copies are found by content, without a rebuild."""
    cache, builds = tm._DeviceCache(), []

    def _build():
        builds.append(1)
        return object()

    array = np.arange(1000.0)
    first = cache.get((array, None), ("cpu",), _build)

    def _no_hashing(*args, **kwargs):
        raise AssertionError("hashed arrays the cache already holds")

    with monkeypatch.context() as m:
        m.setattr(tm.hashlib, "blake2b", _no_hashing)
        assert cache.get((array, None), ("cpu",), _build) is first
    assert cache.get((array.copy(), None), ("cpu",), _build) is first
    assert cache.get((array, None), ("cuda",), _build) is not first
    assert len(builds) == 2


# ─────────────────────────────────────────────────────────────────────────────
# The patch into pyxem
# ─────────────────────────────────────────────────────────────────────────────

def _bindings():
    import importlib
    for name, (home, binders) in tm._TARGETS.items():
        for module in (home, *binders):
            yield importlib.import_module(module), name


def _unpatched(monkeypatch):
    """pyxem as it ships, for this test (monkeypatch restores the rest)."""
    for module, name in _bindings():
        monkeypatch.setattr(module, name, tm.pyxem_original(name))


def _orientation(scan, library):
    polar = scan.get_azimuthal_integral2d(npt=100, npt_azim=360, mean=True)
    polar = polar ** GAMMA
    polar.data = np.nan_to_num(polar.data)
    with oc.PYXEM_LOCK:
        return np.asarray(polar.get_orientation(library, n_best=N_BEST, frac_keep=1.0).data)


class TestPatch:

    def test_apply_is_idempotent(self, monkeypatch):
        _unpatched(monkeypatch)
        assert tm.apply() is True
        assert tm.apply() is True
        for module, name in _bindings():
            assert getattr(module, name) is tm._REPLACEMENTS[name]
            assert tm.pyxem_original(name) is not tm._REPLACEMENTS[name]

    def test_apply_skips_a_changed_pyxem(self, monkeypatch):
        import pyxem.utils.indexation_utils as indexation
        _unpatched(monkeypatch)

        def _changed(polar_image, templates):          # a different signature
            return None

        monkeypatch.setattr(indexation, "_mixed_matching_lib_to_polar", _changed)
        assert tm.apply() is False
        assert indexation._mixed_matching_lib_to_polar is _changed

    @pytest.mark.parametrize("device", DEVICES)
    def test_get_orientation_same_with_and_without(self, scan, library, monkeypatch,
                                                   device):
        """pyxem's own get_orientation, before and after the patch. The torch
        stand-ins run on ``device`` (forced, so CI runs them on the CPU)."""
        small = scan.inav[:4, :2]
        _unpatched(monkeypatch)
        without = _orientation(small, library)
        assert tm.apply() is True
        monkeypatch.setattr(tm, "_numpy_device", lambda: torch.device(device))
        calls = []
        real = tm.mixed_matching_lib_to_polar_batch

        def _spy(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(tm, "mixed_matching_lib_to_polar_batch", _spy)
        with_patch = _orientation(small, library)
        assert calls, "get_orientation did not take the torch path"
        assert with_patch.shape == without.shape
        np.testing.assert_allclose(with_patch[..., 1], without[..., 1], rtol=CORR_RTOL)
        cols = [0, 2, 3]
        same = np.all(with_patch[..., 0, cols] == without[..., 0, cols], axis=-1)
        assert same.mean() >= 0.75, f"only {same.sum()}/{same.size} identical"
