"""The second crystal: what explains the spots the first one leaves.

A beam that crosses an interface, an overlapping grain or a twin records two
crystals in one pattern. The correlation matcher picks the one that explains
the pattern best; the other one's spots are left unmatched, and they pull the
first crystal's fit towards them. So after the first fit, the spots it leaves
are matched again — over every phase, the first crystal's own included, since
a second grain of the same phase is as likely as the neighbouring layer — and
a second crystal is kept only where it is clearly not noise:

* it explains at least :data:`MIN_SPOTS` of the leftover spots;
* it correlates with them better than the same spots at random azimuths do,
  by :data:`NULL_MARGIN` — the chance baseline, the mean of
  :data:`NULL_DRAWS` draws per position;
* it is not the first crystal again (the same phase within
  :data:`SAME_CRYSTAL_DEG`). A Σ3 twin of a cubic crystal (60° about <111>)
  is kept and labelled.

The first crystal is then refitted without the spots the second explains, so
an interface position is fitted to its own crystal; where that refit fails,
or brings the first crystal onto the second, the second is not kept and the
first stays as it was. The refit gives the first crystal's orientation, phase
and strain; its correlation, reliability and peak count stay those of the fit
to every spot. The elliptical-distortion correction is the pattern's, shared
by both.

The whole field runs this as ``compute_vector_orientation_quantem``'s
``after_fit`` hook (:func:`after_fit`), and the crosshair runs the very same
code on a field of one position (:func:`fit_with_second`), so the two agree.
"""
from __future__ import annotations

import copy
import dataclasses
import zlib
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from spyde.actions.vector_orientation_quantem import (
    MIN_SIM_INTENSITY_REL,
    PEAK_FIELDS,
    AfterFit,
    FitContext,
    PeaksAdapter,
    match_and_refine,
    pairings,
    quantem_quats_to_orix,
)
from spyde.device_lock import accelerator_lock
from spyde.signals.orientation_map import orix_phase_from_dict

#: Leftover spots a second crystal has to explain to be believed.
MIN_SPOTS = 4
#: How many random-azimuth draws the chance baseline averages.
NULL_DRAWS = 8
#: How far its correlation with the leftovers must beat the chance baseline.
#: Measured on a layered Cu-Nb scan by moving only the leftover spots of 500
#: patterns to random azimuths: at 0.15 a second crystal was "found" in 0.6 %
#: of them against 2.8 % of the patterns as recorded; at 0, 2.0 % against
#: 10 %; at 0.25, 0.4 % against 1.2 %.
NULL_MARGIN = 0.15
#: A same-phase second crystal this close to the first is the first again.
SAME_CRYSTAL_DEG = 5.0
#: A Σ3 twin of a cubic crystal: 60° about <111>, each within this tolerance.
TWIN_ANGLE_DEG = 60.0
TWIN_TOLERANCE_DEG = 3.0

#: orix's quaternion is the conjugate of quantem's (``quantem_quats_to_orix``).
_CONJUGATE = np.array([1.0, -1.0, -1.0, -1.0])


@dataclass
class SecondCrystal:
    """Per position, ``(ny, nx)``: the second crystal where one was accepted."""

    accepted: np.ndarray            # bool
    candidates: np.ndarray          # bool: enough leftover spots to try
    phase_idx: np.ndarray           # int16, -1 where none
    quats: np.ndarray               # (ny, nx, 4), orix convention, NaN where none
    correlation: np.ndarray         # its correlation with the leftover spots
    null_correlation: np.ndarray    # the same spots at random azimuths, mean
    n_spots: np.ndarray             # leftover spots it explains
    fraction: np.ndarray            # its share of the matched intensity
    #: To the first crystal where both are one phase; NaN across phases,
    #: where an angle between two lattices means nothing, and where none.
    misorientation_deg: np.ndarray
    twin: np.ndarray                # bool: a Σ3 twin of the first


@dataclass
class SecondFit:
    """The second crystal under the crosshair (see :func:`fit_with_second`)."""

    accepted: bool
    phase_index: int
    quat: np.ndarray            # orix convention
    correlation: float
    null_correlation: float
    spots: np.ndarray           # (M, 2) its simulated peaks, as drawn
    intensities: np.ndarray
    n_spots: int
    fraction: float
    misorientation_deg: float   # NaN across phases
    twin: bool


# ─────────────────────────────────────────────────────────────────────────────
# Angles between crystals
# ─────────────────────────────────────────────────────────────────────────────

def point_group(meta: dict):
    """The orix point group a phase's ``{'name', 'point_group'}`` names."""
    return orix_phase_from_dict(meta or {}).point_group


def misorientation_deg(first, second, group) -> np.ndarray:
    """Smallest angle between orientation pairs ``(N, 4)``, orix convention,
    under *group*'s proper rotations."""
    import torch

    from spyde.external.quantem.diffraction.rotations import misorientation_angle_deg

    first, second = np.atleast_2d(first), np.atleast_2d(second)
    if not len(first):
        return np.zeros(0)
    operations = torch.as_tensor(np.asarray(group.proper_subgroup.data), dtype=torch.float64)
    return misorientation_angle_deg(
        torch.as_tensor(first * _CONJUGATE, dtype=torch.float64),
        torch.as_tensor(second * _CONJUGATE, dtype=torch.float64),
        operations).numpy()


def _multiply(a, b) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def is_twin(first, second, group) -> np.ndarray:
    """Whether each pair ``(N, 4)`` (orix convention) is a Σ3 twin: some
    symmetry-equivalent of the rotation from one to the other turns 60°
    about a <111> axis of the crystal. Only a cubic crystal twins so."""
    first, second = np.atleast_2d(first), np.atleast_2d(second)
    if not len(first) or getattr(group, "system", None) != "cubic":
        return np.zeros(len(first), dtype=bool)
    # orix's orientation takes the sample frame to the crystal's, so the
    # rotation between the two crystals, in the first's frame, is this one.
    step = _multiply(second, first * _CONJUGATE)
    operations = np.asarray(group.proper_subgroup.data)
    equivalent = _multiply(step[:, None, :], operations[None])          # (N, S, 4)
    w = np.clip(np.abs(equivalent[..., 0]), 0.0, 1.0)
    angle = np.degrees(2 * np.arccos(w))
    axis = equivalent[..., 1:]
    length = np.linalg.norm(axis, axis=-1)
    # A unit axis's cosine to the nearest <111> is (|x| + |y| + |z|) / √3.
    along = np.abs(axis).sum(axis=-1) / (np.sqrt(3) * np.maximum(length, 1e-12))
    twin = ((np.abs(angle - TWIN_ANGLE_DEG) <= TWIN_TOLERANCE_DEG)
            & (along >= np.cos(np.radians(TWIN_TOLERANCE_DEG))))
    return twin.any(axis=-1)


def _relation(first, second, first_phase, second_phase, phases_meta):
    """``(misorientation, twin)`` per pair: the angle where both are one
    phase, NaN across phases."""
    angle = np.full(len(first), np.nan)
    twin = np.zeros(len(first), dtype=bool)
    for index, meta in enumerate(phases_meta):
        mask = (first_phase == index) & (second_phase == index)
        if mask.any():
            group = point_group(meta)
            angle[mask] = misorientation_deg(first[mask], second[mask], group)
            twin[mask] = is_twin(first[mask], second[mask], group)
    return angle, twin


# ─────────────────────────────────────────────────────────────────────────────
# The fit
# ─────────────────────────────────────────────────────────────────────────────

def explained(orientation_map, pair_distance=None, sigma_excitation=None,
              device: str = "cpu") -> list:
    """Per position, a bool per measured peak: whether the fitted
    orientation's excited reflections pair with it — the pairing the strain
    solve uses (``pairings``)."""
    import torch

    peaks = orientation_map.peaks
    rows, columns = orientation_map.quats.shape[:2]
    counts = [peaks[r, c].array.shape[0] for r, c in np.ndindex(rows, columns)]
    width = max(1, max(counts, default=1))
    out = []
    for start, stop, _simulated, _target, _weight, paired, nearest in pairings(
            orientation_map, pair_distance=pair_distance,
            sigma_excitation=sigma_excitation, device=device, taper=False):
        hit = torch.zeros((stop - start, width + 1), dtype=torch.bool, device=nearest.device)
        # An unpaired reflection lands in the spare last column.
        hit.scatter_(1, torch.where(paired, nearest, torch.full_like(nearest, width)), True)
        hit = hit[:, :width].cpu().numpy()
        out.extend(hit[i, :counts[start + i]] for i in range(stop - start))
    return out


def _clones(maps):
    """The phases' maps, sharing their plans but not their results."""
    clones = []
    for orientation_map in maps:
        clone = copy.copy(orientation_map)
        clone.metadata = dict(orientation_map.metadata)
        clones.append(clone)
    return clones


def _cells(peaks) -> list:
    """Each position's ``(N, 3)`` qx/qy/intensity, C order."""
    order = [peaks.fields.index(name) for name in PEAK_FIELDS]
    rows, columns = peaks.shape
    return [np.asarray(peaks[r, c].array, dtype=np.float64)[:, order]
            for r, c in np.ndindex(rows, columns)]


def _null_draws(leftover: np.ndarray, delta: float, draws: int) -> list:
    """*draws* copies of *leftover* with every spot (not the beam) at a random
    azimuth and its own radius. Seeded by the spots' intensities, which no
    calibration changes, so the map and the crosshair draw the same baseline
    at a position, in any process (a checksum: Python salts ``hash()``)."""
    seed = zlib.crc32(np.asarray(leftover[:, 2], np.float32).tobytes())
    rng = np.random.default_rng(seed)
    spots = np.hypot(leftover[:, 0], leftover[:, 1]) >= delta
    lengths = np.hypot(leftover[spots, 0], leftover[spots, 1])
    out = []
    for _ in range(draws):
        null = leftover.copy()
        azimuth = rng.uniform(0.0, 2 * np.pi, int(spots.sum()))
        null[spots, 0], null[spots, 1] = lengths * np.cos(azimuth), lengths * np.sin(azimuth)
        out.append(null)
    return out


def _winner(maps):
    correlation = np.stack([m.corr[..., 0].cpu().numpy() for m in maps])
    winner = correlation.argmax(axis=0).reshape(-1)
    return winner, correlation.max(axis=0).reshape(-1)


def _chosen_quats(maps, winner, convention):
    quats = np.stack([quantem_quats_to_orix(m.quats[..., 0, :].cpu().numpy(), convention)
                      for m in maps])
    quats = quats.reshape(len(maps), -1, 4)
    return np.take_along_axis(quats, winner[None, :, None], axis=0)[0]


def second_crystal(maps, peaks, context: FitContext, convention: str = "conjugate"):
    """The second crystal over a field, and the first crystal refitted where
    one was accepted. *maps* are the phases' maps matched on *peaks*; their
    results are not changed. None when stopped.

    Returns a namespace: ``crystal`` (:class:`SecondCrystal`), ``second_maps``
    (matched on the leftover spots), ``refit_maps`` and ``refit_positions``
    (``(ny, nx)`` bool, the positions the first crystal was refitted at)."""
    rows, columns = peaks.shape
    positions = rows * columns
    phases_meta = list(context.phases_meta or [])
    min_spots = MIN_SPOTS        # read now, so a test can change it
    draws = NULL_DRAWS
    delta = float(context.pair_distance if context.pair_distance is not None else
                  (maps[0].metadata.get("plan", {}) or {}).get("pair_distance", 0.05))
    # Every pass this costs — the second crystal, the baseline's draws and the
    # first crystal's refit — counted at once, so the progress never jumps.
    context.grow(2 * len(maps) * positions * (2 + draws))

    winner, first_best = _winner(maps)
    fitted = first_best > 0
    first_explains = [np.zeros(0, dtype=bool)] * positions
    for index, orientation_map in enumerate(maps):
        orientation_map.peaks = peaks
        with accelerator_lock(orientation_map.device):
            masks = explained(orientation_map, context.pair_distance,
                              context.sigma_excitation, context.device)
        for position in np.nonzero(winner == index)[0]:
            first_explains[position] = masks[position]

    arrays = _cells(peaks)
    empty = np.zeros((0, 3))
    leftover_cells, kept_rows = [], []
    null_cells = [[empty] * positions for _ in range(draws)]
    candidates = np.zeros(positions, dtype=bool)
    for position, array in enumerate(arrays):
        beam = np.hypot(array[:, 0], array[:, 1]) < delta
        left = ~first_explains[position] & ~beam
        if not fitted[position] or left.sum() < min_spots:
            leftover_cells.append(empty)
            kept_rows.append(np.zeros(0, dtype=int))
            continue
        candidates[position] = True
        keep = np.nonzero(beam | left)[0]
        kept_rows.append(keep)
        leftover_cells.append(array[keep])
        for draw, null in enumerate(_null_draws(array[keep], delta, draws)):
            null_cells[draw][position] = null
    leftover = PeaksAdapter.from_cells((rows, columns), peaks.metadata, leftover_cells)
    # The draws stacked as more rows: the match is per position, so one pass
    # over them all is the same as one pass per draw.
    nulls = PeaksAdapter.from_cells((draws * rows, columns), peaks.metadata,
                                    [cell for draw in null_cells for cell in draw])

    def match(adapter, label):
        clones = _clones(maps)
        shape = adapter.shape
        ok = match_and_refine(
            clones, adapter, shape[0], shape[1], context.band_rows, context.ramp, None,
            context.device, context.pair_distance, context.sigma_excitation, 0,
            context.stage, context.advance, context.stopped, shape[0] * shape[1],
            refit=label, rescue=False)
        return clones if ok else None

    second_maps = match(leftover, "a second crystal")
    if second_maps is None:
        return None
    null_maps = match(nulls, "the chance baseline for a second crystal")
    if null_maps is None:
        return None

    second_phase, second_best = _winner(second_maps)
    null_best = _winner(null_maps)[1].reshape(draws, positions).mean(axis=0)

    second_explains = [np.zeros(0, dtype=bool)] * positions
    for index, orientation_map in enumerate(second_maps):
        with accelerator_lock(orientation_map.device):
            masks = explained(orientation_map, context.pair_distance,
                              context.sigma_excitation, context.device)
        for position in np.nonzero(second_phase == index)[0]:
            second_explains[position] = masks[position]

    n_spots = np.zeros(positions, dtype=np.int16)
    fraction = np.zeros(positions, dtype=np.float32)
    removed = [np.zeros(len(array), dtype=bool) for array in arrays]
    for position in np.nonzero(candidates)[0]:
        array, left = arrays[position], leftover_cells[position]
        mine = second_explains[position] & (np.hypot(left[:, 0], left[:, 1]) >= delta)
        n_spots[position] = int(mine.sum())
        first = first_explains[position] & (np.hypot(array[:, 0], array[:, 1]) >= delta)
        first_intensity = float(np.clip(array[first, 2], 0, None).sum())
        second_intensity = float(np.clip(left[mine, 2], 0, None).sum())
        total = first_intensity + second_intensity
        fraction[position] = second_intensity / total if total > 0 else 0.0
        removed[position][kept_rows[position][mine]] = True

    first_q = _chosen_quats(maps, winner, convention)
    second_q = _chosen_quats(second_maps, second_phase, convention)
    angle, _twin = _relation(first_q, second_q, winner, second_phase, phases_meta)
    same = second_phase == winner
    accepted = (candidates & (n_spots >= min_spots)
                & (second_best > null_best + NULL_MARGIN)
                & ~(same & (angle < SAME_CRYSTAL_DEG)))

    # The first crystal, refitted without the spots the second explains, where
    # a second was kept; nothing to match elsewhere.
    cleaned = PeaksAdapter.from_cells(
        (rows, columns), peaks.metadata,
        [array[~mask] if accepted[position] else empty
         for position, (array, mask) in enumerate(zip(arrays, removed))])
    refit_maps = match(cleaned, "the first crystal without the second's spots")
    if refit_maps is None:
        return None
    refit_winner, refit_best = _winner(refit_maps)
    refit_q = _chosen_quats(refit_maps, refit_winner, convention)

    # The rules again, against the refitted first crystal: a refit that found
    # nothing, or that lands on the second, leaves the first as it was.
    angle, twin = _relation(refit_q, second_q, refit_winner, second_phase, phases_meta)
    refit_same = second_phase == refit_winner
    accepted &= (np.isfinite(refit_best) & (refit_best > 0)
                 & ~(refit_same & (angle < SAME_CRYSTAL_DEG)))

    shape = (rows, columns)
    crystal = SecondCrystal(
        accepted=accepted.reshape(shape), candidates=candidates.reshape(shape),
        phase_idx=np.where(accepted, second_phase, -1).astype(np.int16).reshape(shape),
        quats=np.where(accepted[:, None], second_q, np.nan).astype(np.float32)
        .reshape(shape + (4,)),
        correlation=second_best.astype(np.float32).reshape(shape),
        null_correlation=null_best.astype(np.float32).reshape(shape),
        n_spots=n_spots.reshape(shape),
        fraction=np.where(accepted, fraction, 0.0).astype(np.float32).reshape(shape),
        misorientation_deg=np.where(accepted, angle, np.nan).astype(np.float32).reshape(shape),
        twin=(accepted & twin).reshape(shape))
    return SimpleNamespace(crystal=crystal, second_maps=second_maps, refit_maps=refit_maps,
                           refit_positions=accepted.reshape(shape))


def after_fit(maps, peaks, context: FitContext):
    """``compute_vector_orientation_quantem``'s hook: the second crystal over
    the whole field. None when stopped."""
    found = second_crystal(maps, peaks, context)
    if found is None:
        return None
    return AfterFit(refit_maps=found.refit_maps, refit_positions=found.refit_positions,
                    fields={"second_crystal": found.crystal})


def remeasure(crystal: SecondCrystal, result) -> SecondCrystal:
    """*crystal* with its angle to the first, and so its twins, measured again
    against *result*'s first crystal — once that has been smoothed."""
    accepted = np.asarray(crystal.accepted, bool)
    angle, twin = _relation(
        np.asarray(result.quats, float)[accepted], np.asarray(crystal.quats, float)[accepted],
        np.asarray(result.phase_idx)[accepted], np.asarray(crystal.phase_idx)[accepted],
        list(result.phases_meta or []))
    misorientation = np.full(accepted.shape, np.nan, np.float32)
    twins = np.zeros(accepted.shape, dtype=bool)
    misorientation[accepted], twins[accepted] = angle, twin
    return dataclasses.replace(crystal, misorientation_deg=misorientation, twin=twins)


# ─────────────────────────────────────────────────────────────────────────────
# The crosshair
# ─────────────────────────────────────────────────────────────────────────────

def _nothing(*_args) -> None:
    return None


def fit_with_second(fitter, rows):
    """The crosshair's fit (``SinglePatternFitter.fit``) with the second
    crystal, by :func:`second_crystal` itself on a field of this one
    position: the first crystal as the map has it — refitted where a second
    is kept — and ``second`` set where there were spots to try one. None when
    nothing fits."""
    correction = np.asarray(fitter.correction, dtype=np.float64)
    peaks = fitter.measured(rows, None, correction)
    if peaks.peak_counts[0] < fitter.min_peaks:
        return None
    best = fitter.match(peaks)
    if best is None:
        return None
    correlation, phase_index, orientation_map = best
    reliability = float(orientation_map.reliability[0, 0])

    field = PeaksAdapter.from_cells((1, 1), peaks.metadata, [peaks[0, 0].array])
    maps = _clones(fitter._maps)
    for clone in maps:
        clone.peaks = field
    context = FitContext(
        device=fitter.device, pair_distance=fitter.pair_distance,
        sigma_excitation=fitter.sigma_excitation, band_rows=1 << 20, ramp=False,
        stage=_nothing, advance=_nothing, stopped=lambda: False, total=1,
        grow=_nothing, phases_meta=fitter.phases_meta)
    found = second_crystal(maps, field, context, fitter.convention)
    crystal = found.crystal
    first_map, first_phase = orientation_map, phase_index
    if bool(found.refit_positions[0, 0]):
        first_phase = int(_winner(found.refit_maps)[0][0])
        first_map = found.refit_maps[first_phase]
    fit = fitter.describe(first_map, peaks, correction, correlation, first_phase, reliability)
    fit.second_tried = True
    if not bool(crystal.candidates[0, 0]):
        return fit

    second_phase = int(_winner(found.second_maps)[0][0])
    second_map = found.second_maps[second_phase]
    with accelerator_lock(second_map.device):
        pattern = second_map.generate_pattern(0, 0)
    simulated = np.stack((pattern["qx"].cpu().numpy(), pattern["qy"].cpu().numpy()), axis=1)
    intensity = pattern["intensity"].cpu().numpy()
    if intensity.size:
        observable = intensity >= MIN_SIM_INTENSITY_REL * intensity.max()
        simulated, intensity = simulated[observable], intensity[observable]
    fit.second = SecondFit(
        accepted=bool(crystal.accepted[0, 0]), phase_index=second_phase,
        quat=quantem_quats_to_orix(second_map.quats[0, 0, 0].cpu().numpy(),
                                   fitter.convention).astype(np.float32),
        correlation=float(crystal.correlation[0, 0]),
        null_correlation=float(crystal.null_correlation[0, 0]),
        # Drawn on the pattern as it is calibrated, as the first crystal is.
        spots=(simulated @ np.linalg.inv(correction).T).astype(np.float32),
        intensities=intensity.astype(np.float32),
        n_spots=int(crystal.n_spots[0, 0]), fraction=float(crystal.fraction[0, 0]),
        misorientation_deg=float(crystal.misorientation_deg[0, 0]),
        twin=bool(crystal.twin[0, 0]))
    return fit
