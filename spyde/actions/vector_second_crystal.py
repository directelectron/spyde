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
  by :data:`NULL_MARGIN` — the chance baseline, measured per position;
* it is not the first crystal again (the same phase within
  :data:`SAME_CRYSTAL_DEG`). A Σ3 twin (60° about <111>) is kept and labelled.

The first crystal is then refitted without the spots the second explains, so
an interface position is fitted to its own crystal. The elliptical-distortion
correction is the pattern's, shared by both; strain is the first crystal's.
"""
from __future__ import annotations

import copy
import zlib
from dataclasses import dataclass

import numpy as np

#: Leftover spots a second crystal has to explain to be believed.
MIN_SPOTS = 4
#: How far its correlation with the leftovers must beat the same spots at
#: random azimuths. Measured on a layered Cu-Nb scan by scrambling only the
#: leftover spots of 500 patterns: at 0.05 a second crystal was "found" in
#: 2.6 % of them against 9.0 % of the real ones; at 0.20, in none of them.
NULL_MARGIN = 0.20
#: A same-phase second crystal this close to the first is the first again.
SAME_CRYSTAL_DEG = 5.0
#: A Σ3 twin of a cubic crystal, 60° about <111>, within this tolerance.
TWIN_ANGLE_DEG = 60.0
TWIN_TOLERANCE_DEG = 3.0


@dataclass
class SecondCrystal:
    """Per position, ``(ny, nx)``: the second crystal where one was accepted."""

    accepted: np.ndarray            # bool
    candidates: np.ndarray          # bool: enough leftover spots to try
    phase_idx: np.ndarray           # int16, -1 where none
    quats: np.ndarray               # (ny, nx, 4), orix convention
    correlation: np.ndarray         # its correlation with the leftover spots
    null_correlation: np.ndarray    # the same spots at random azimuths
    n_spots: np.ndarray             # leftover spots it explains
    fraction: np.ndarray            # its share of the matched intensity
    misorientation_deg: np.ndarray  # to the first crystal, NaN where none
    twin: np.ndarray                # bool: a Σ3 twin of the first


def point_group(name: str):
    """orix's point group of this name, cubic m-3m when unknown."""
    from orix.quaternion import symmetry
    found = [group for group in symmetry._groups if group.name == str(name)]
    return found[0] if found else symmetry.Oh


def misorientation_deg(quats_a, quats_b, group) -> np.ndarray:
    """Smallest angle between orientation pairs ``(N, 4)`` under *group*."""
    from orix.quaternion import Orientation
    quats_a, quats_b = np.atleast_2d(quats_a), np.atleast_2d(quats_b)
    if not len(quats_a):
        return np.zeros(0)
    first = Orientation(quats_a, symmetry=group)
    second = Orientation(quats_b, symmetry=group)
    return np.degrees(np.asarray(first.angle_with(second), float)).reshape(-1)


def is_twin(angle_deg) -> np.ndarray:
    return np.abs(np.asarray(angle_deg, float) - TWIN_ANGLE_DEG) <= TWIN_TOLERANCE_DEG


def explained_by(orientation_map, peaks, pair_distance: float | None = None,
                 sigma_excitation: float | None = None, device: str = "cpu",
                 chunk: int = 2048) -> list:
    """Per position, a bool per measured peak: whether an excited reflection
    of *orientation_map*'s fitted orientation lies within the pairing
    distance — the same pairing the strain solve uses."""
    import torch

    from spyde.actions.vector_orientation_quantem import PEAK_FIELDS
    from spyde.external.quantem.diffraction.rotations import quat_to_matrix

    plan = orientation_map.metadata.get("plan", {}) or {}
    refine = orientation_map.metadata.get("refine", {}) or {}
    delta = float(pair_distance if pair_distance is not None
                  else refine.get("pair_distance", plan.get("pair_distance", 0.05)))
    sigma = float(sigma_excitation if sigma_excitation is not None
                  else refine.get("sigma_excitation", plan.get("sigma_excitation", 0.04)))
    device = torch.device(device)
    dtype = torch.float64
    rows, columns = peaks.shape
    field_index = [peaks.fields.index(f) for f in PEAK_FIELDS]
    cells = [peaks[r, c].array for r, c in np.ndindex(rows, columns)]
    counts = np.array([cell.shape[0] for cell in cells])
    max_peaks = max(1, int(counts.max()) if len(counts) else 1)
    measured = np.full((len(cells), max_peaks, 2), 1e6)
    for i, cell in enumerate(cells):
        if cell.shape[0]:
            measured[i, :cell.shape[0]] = cell[:, field_index[:2]]
    measured = torch.as_tensor(measured, dtype=dtype, device=device)
    reflections = orientation_map.crystal.g_vec.to(device=device, dtype=dtype)
    wavelength = orientation_map.wavelength
    quats = orientation_map.quats[..., 0, :].reshape(-1, 4).to(device=device, dtype=dtype)
    explained = np.zeros((len(cells), max_peaks), dtype=bool)
    for start in range(0, len(cells), chunk):
        stop = min(start + chunk, len(cells))
        g = torch.einsum("bij,gj->bgi", quat_to_matrix(quats[start:stop]), reflections)
        gz, g2 = g[..., 2], (g ** 2).sum(dim=-1)
        excitation = (2 * gz - wavelength * g2) / (2 - 2 * wavelength * gz)
        excited = torch.abs(excitation) < 2 * sigma
        distance = torch.cdist(measured[start:stop], g[..., :2])        # (B, P, G)
        distance = distance.masked_fill(~excited[:, None, :], float("inf"))
        explained[start:stop] = (distance.min(dim=-1).values < delta).cpu().numpy()
    return [explained[i, :counts[i]] for i in range(len(cells))]


def _adapter(like, cells):
    """A :class:`PeaksAdapter` over *cells* with *like*'s shape and metadata."""
    from spyde.actions.vector_orientation_quantem import PeaksAdapter, _Cell
    out = object.__new__(PeaksAdapter)
    out.shape = like.shape
    out.metadata = dict(like.metadata)
    out._cells = [_Cell(np.asarray(cell, dtype=np.float64)) for cell in cells]
    return out


def _clones(maps):
    """The phases' matched maps, sharing their plans but not their results."""
    clones = []
    for orientation_map in maps:
        clone = copy.copy(orientation_map)
        clone.metadata = dict(orientation_map.metadata)
        clones.append(clone)
    return clones


def fit_second_crystal(maps, peaks, phases_meta, *, pair_distance, sigma_excitation,
                       device, band_rows, ramp, stage, advance, stopped, total,
                       min_spots: int = MIN_SPOTS, seed: int = 0):
    """Match a second crystal to the spots the first leaves, at every position
    with enough of them. Returns ``(SecondCrystal, removed)`` — *removed* per
    position is a bool over the position's peaks, the ones the accepted second
    crystal explains — or None when stopped.

    *maps* are the phases' maps as the first fit left them, matched on
    *peaks*; they are not changed.
    """
    from spyde.actions.vector_orientation_quantem import (
        _match_and_refine,
        quantem_quats_to_orix,
    )

    rows, columns = peaks.shape
    positions = rows * columns
    correlation = np.stack([m.corr[..., 0].cpu().numpy() for m in maps])
    winner = correlation.argmax(axis=0).reshape(-1)
    fitted = (correlation.max(axis=0) > 0).reshape(-1)
    delta = float(pair_distance if pair_distance is not None else
                  (maps[0].metadata.get("plan", {}) or {}).get("pair_distance", 0.05))

    first_explains = [None] * positions
    for index, orientation_map in enumerate(maps):
        masks = explained_by(orientation_map, peaks, pair_distance, sigma_excitation, device)
        for position in np.nonzero(winner == index)[0]:
            first_explains[position] = masks[position]

    rng = np.random.default_rng(seed)
    cells, null_cells, kept_rows = [], [], []
    candidates = np.zeros(positions, dtype=bool)
    for position, cell in enumerate(peaks._cells):
        array = cell.array
        radius = np.hypot(array[:, 0], array[:, 1]) if len(array) else np.zeros(0)
        beam = radius < delta
        left = (~first_explains[position] & ~beam) if first_explains[position] is not None \
            else np.zeros(len(array), dtype=bool)
        if not fitted[position] or left.sum() < min_spots:
            cells.append(np.zeros((0, 3))); null_cells.append(np.zeros((0, 3)))
            kept_rows.append(np.zeros(0, dtype=int))
            continue
        candidates[position] = True
        keep = np.nonzero(beam | left)[0]
        kept_rows.append(keep)
        leftover = array[keep]
        cells.append(leftover)
        null = leftover.copy()
        spots = np.hypot(null[:, 0], null[:, 1]) >= delta
        azimuth = rng.uniform(0.0, 2 * np.pi, int(spots.sum()))
        lengths = np.hypot(null[spots, 0], null[spots, 1])
        null[spots, 0], null[spots, 1] = lengths * np.cos(azimuth), lengths * np.sin(azimuth)
        null_cells.append(null)
    leftover_peaks = _adapter(peaks, cells)
    null_peaks = _adapter(peaks, null_cells)

    def match(adapter, label):
        clones = _clones(maps)
        ok = _match_and_refine(
            clones, adapter, rows, columns, band_rows, ramp, None, device,
            pair_distance, sigma_excitation, 0, stage, advance, stopped, total,
            refit=label, rescue=False)
        return clones if ok else None

    second_maps = match(leftover_peaks, "a second crystal")
    if second_maps is None:
        return None
    null_maps = match(null_peaks, "the chance baseline for a second crystal")
    if null_maps is None:
        return None

    second_corr = np.stack([m.corr[..., 0].cpu().numpy() for m in second_maps])
    second_phase = second_corr.argmax(axis=0).reshape(-1)
    second_best = second_corr.max(axis=0).reshape(-1)
    null_best = np.stack([m.corr[..., 0].cpu().numpy() for m in null_maps]).max(axis=0).reshape(-1)

    second_explains = [None] * positions
    for index, orientation_map in enumerate(second_maps):
        masks = explained_by(orientation_map, leftover_peaks, pair_distance,
                             sigma_excitation, device)
        for position in np.nonzero(second_phase == index)[0]:
            second_explains[position] = masks[position]

    n_spots = np.zeros(positions, dtype=np.int16)
    fraction = np.zeros(positions, dtype=np.float32)
    removed = [np.zeros(len(cell.array), dtype=bool) for cell in peaks._cells]
    for position in np.nonzero(candidates)[0]:
        array = peaks._cells[position].array
        leftover = cells[position]
        spots = np.hypot(leftover[:, 0], leftover[:, 1]) >= delta
        mine = second_explains[position] & spots
        n_spots[position] = int(mine.sum())
        first = first_explains[position] & (np.hypot(array[:, 0], array[:, 1]) >= delta)
        first_intensity = float(np.clip(array[first, 2], 0, None).sum())
        second_intensity = float(np.clip(leftover[mine, 2], 0, None).sum())
        total_intensity = first_intensity + second_intensity
        fraction[position] = second_intensity / total_intensity if total_intensity > 0 else 0.0
        removed[position][kept_rows[position][mine]] = True

    first_quats = np.stack([quantem_quats_to_orix(m.quats[..., 0, :].cpu().numpy())
                            for m in maps])
    second_quats = np.stack([quantem_quats_to_orix(m.quats[..., 0, :].cpu().numpy())
                             for m in second_maps])
    first_q = np.take_along_axis(first_quats.reshape(len(maps), positions, 4),
                                 winner[None, :, None], axis=0)[0]
    second_q = np.take_along_axis(second_quats.reshape(len(maps), positions, 4),
                                  second_phase[None, :, None], axis=0)[0]

    angle = np.full(positions, np.nan)
    same = candidates & (second_phase == winner)
    for index, meta in enumerate(phases_meta):
        group = point_group(meta.get("point_group", "m-3m"))
        mask = candidates & (winner == index)
        if mask.any():
            angle[mask] = misorientation_deg(first_q[mask], second_q[mask], group)
    accepted = (candidates & (n_spots >= min_spots)
                & (second_best > null_best + NULL_MARGIN)
                & ~(same & (angle < SAME_CRYSTAL_DEG)))
    for position in np.nonzero(~accepted)[0]:
        removed[position][:] = False

    shape = (rows, columns)
    result = SecondCrystal(
        accepted=accepted.reshape(shape), candidates=candidates.reshape(shape),
        phase_idx=np.where(accepted, second_phase, -1).astype(np.int16).reshape(shape),
        quats=second_q.astype(np.float32).reshape(shape + (4,)),
        correlation=second_best.astype(np.float32).reshape(shape),
        null_correlation=null_best.astype(np.float32).reshape(shape),
        n_spots=n_spots.reshape(shape),
        fraction=np.where(accepted, fraction, 0.0).astype(np.float32).reshape(shape),
        misorientation_deg=np.where(accepted, angle, np.nan).astype(np.float32).reshape(shape),
        twin=(accepted & same & is_twin(angle)).reshape(shape))
    return result, removed


def refresh_misorientation(second: SecondCrystal, result) -> None:
    """Re-measure the angle to the first crystal after it was refitted."""
    for index, meta in enumerate(result.phases_meta or []):
        group = point_group(meta.get("point_group", "m-3m"))
        mask = second.accepted & (np.asarray(result.phase_idx) == index)
        if mask.any():
            angle = misorientation_deg(np.asarray(result.quats)[mask],
                                       np.asarray(second.quats)[mask], group)
            second.misorientation_deg[mask] = angle
            same = np.asarray(second.phase_idx)[mask] == index
            second.twin[mask] = same & is_twin(angle)


def without(peaks, removed):
    """*peaks* with each position's *removed* peaks taken out."""
    return _adapter(peaks, [cell.array[~mask] for cell, mask in zip(peaks._cells, removed)])


@dataclass
class SecondFit:
    """The second crystal under the crosshair, from :func:`second_for_one`."""

    accepted: bool
    phase_index: int
    quat: np.ndarray            # orix convention
    correlation: float
    null_correlation: float
    spots: np.ndarray           # (M, 2) its simulated peaks, corrected frame
    intensities: np.ndarray
    n_spots: int
    fraction: float
    misorientation_deg: float
    twin: bool


def second_for_one(fitter, first_map, peaks, first_phase, first_quat,
                   phases_meta=None) -> SecondFit | None:
    """The second crystal at one position, by the rules of
    :func:`fit_second_crystal`. *first_map* is the first crystal's map as
    the fit left it, matched on *peaks* (one position, corrected frame).
    None when too few spots are left to try."""
    from spyde.actions.vector_orientation_quantem import (
        MIN_DETECTOR_FRACTION,
        MIN_SIM_INTENSITY_REL,
        _OnePosition,
        quantem_quats_to_orix,
    )
    from spyde.device_lock import accelerator_lock

    delta = float(fitter.pair_distance or fitter._plan_pair_distance)
    measured = np.asarray(peaks[0, 0].array, dtype=np.float64)
    radius = np.hypot(measured[:, 0], measured[:, 1])
    beam = radius < delta
    first = ~beam & explained_by(first_map, peaks, fitter.pair_distance,
                                 fitter.sigma_excitation)[0]
    left = ~beam & ~first
    if left.sum() < MIN_SPOTS:
        return None
    leftover = measured[beam | left]

    def best_of(array):
        best = None
        for index, orientation_map in enumerate(fitter._maps):
            clone = copy.copy(orientation_map)
            clone.metadata = dict(orientation_map.metadata)
            clone.peaks = _OnePosition(array, metadata=fitter._metadata)
            with accelerator_lock(clone.device):
                clone.match_orientations(
                    progress_bar=False, min_number_peaks=fitter.min_peaks,
                    min_detector_fraction=MIN_DETECTOR_FRACTION)
                clone.refine_orientations(
                    progress_bar=False, neighbor_rescue=False,
                    pair_distance=fitter.pair_distance,
                    sigma_excitation=fitter.sigma_excitation)
            correlation = float(clone.corr[0, 0, 0])
            if best is None or correlation > best[0]:
                best = (correlation, index, clone)
        return best

    correlation, index, clone = best_of(leftover)
    # The chance baseline: the same spots at random azimuths, seeded by the
    # spots themselves so a position always draws the same baseline — with a
    # checksum, not hash(), which Python salts per process: the crosshair
    # accepted a borderline second crystal in one session and not the next.
    rng = np.random.default_rng(zlib.crc32(np.round(leftover[:, :2], 4).tobytes()))
    null = leftover.copy()
    spots = np.hypot(null[:, 0], null[:, 1]) >= delta
    lengths = np.hypot(null[spots, 0], null[spots, 1])
    azimuth = rng.uniform(0.0, 2 * np.pi, int(spots.sum()))
    null[spots, 0], null[spots, 1] = lengths * np.cos(azimuth), lengths * np.sin(azimuth)
    null_correlation = best_of(null)[0]

    with accelerator_lock(clone.device):
        pattern = clone.generate_pattern(0, 0)
    simulated = np.stack((pattern["qx"].cpu().numpy(), pattern["qy"].cpu().numpy()), axis=1)
    intensity = pattern["intensity"].cpu().numpy()
    if intensity.size:
        observable = intensity >= MIN_SIM_INTENSITY_REL * intensity.max()
        simulated, intensity = simulated[observable], intensity[observable]
    leftover_spots = leftover[np.hypot(leftover[:, 0], leftover[:, 1]) >= delta]
    if len(simulated) and len(leftover_spots):
        mine = np.linalg.norm(leftover_spots[:, None, :2] - simulated[None], axis=-1).min(axis=1) < delta
    else:
        mine = np.zeros(len(leftover_spots), dtype=bool)
    first_intensity = float(np.clip(measured[first, 2], 0, None).sum())
    second_intensity = float(np.clip(leftover_spots[mine, 2], 0, None).sum())
    total = first_intensity + second_intensity
    quat = quantem_quats_to_orix(clone.quats[0, 0, 0].cpu().numpy())
    group_name = "m-3m"
    if phases_meta and 0 <= first_phase < len(phases_meta):
        group_name = phases_meta[first_phase].get("point_group", "m-3m")
    angle = float(misorientation_deg(first_quat, quat, point_group(group_name))[0])
    same = index == first_phase
    accepted = bool(int(mine.sum()) >= MIN_SPOTS
                    and correlation > null_correlation + NULL_MARGIN
                    and not (same and angle < SAME_CRYSTAL_DEG))
    return SecondFit(
        accepted=accepted, phase_index=int(index), quat=np.asarray(quat, np.float32),
        correlation=correlation, null_correlation=float(null_correlation),
        spots=simulated.astype(np.float32), intensities=intensity.astype(np.float32),
        n_spots=int(mine.sum()), fraction=second_intensity / total if total > 0 else 0.0,
        misorientation_deg=angle, twin=bool(same and is_twin(angle)))
