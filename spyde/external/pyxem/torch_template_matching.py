"""
Patch: pyxem's GPU polar unwrapping and template matching run on PyTorch
instead of CuPy and numba.cuda.

WHAT
----
Torch stand-ins, with pyxem 0.21's signatures and return types, for

* ``pyxem.utils._azimuthal_integrations._slice_radial_integrate`` (also bound
  by name in ``pyxem.signals.diffraction2d``, which ``get_azimuthal_integral2d``
  maps over a signal);
* ``pyxem.utils._azimuthal_integrations._slice_radial_integrate_cupy``;
* ``pyxem.utils.indexation_utils._match_polar_to_polar_library_gpu``, the only
  caller of the numba.cuda kernel ``_correlate_polar_image_to_library_gpu`` (a
  kernel is launched as ``kernel[grid, block](...)``, which a function cannot
  stand in for, so its caller is replaced);
* ``pyxem.utils.indexation_utils._mixed_matching_lib_to_polar`` (also bound by
  name in ``pyxem.signals.polar_diffraction2d``, so ``get_orientation`` takes
  the torch path).

pyxem has no batched form of either step, so two entry points sit beside the
stand-ins: :func:`slice_radial_integrate_batch` and
:func:`mixed_matching_lib_to_polar_batch`, and :func:`index_cartesian_patterns`
chains them the way an orientation map does (radial integral with
``mean=True``, then ``nan_to_num(polar ** gamma)``, then matching).

Where each call runs: a torch tensor stays on its own device; a CuPy array runs
on CUDA through ``__cuda_array_interface__`` and comes back as CuPy; a NumPy
array runs on CUDA only when this task may use the GPU (SpyDE's
``SPYDE_FV_GPU`` policy, checked before torch is asked about CUDA, so a
CPU-lane dask worker never initialises CUDA) and otherwise goes to pyxem's own
function unchanged. pyxem's originals stay reachable through
:func:`pyxem_original`.

The maths
---------
*Unwrapping.* ``get_slices2d``'s ``slices``, ``factors`` and ``factors_slice``
describe a fixed sparse linear map from pattern pixels to polar bins. It is
built once (per geometry and device, cached) as a CSR matrix, with each row
divided by its bin's total weight for ``mean=True``, and applied to a
(pixels, patterns) block as one sparse-dense product in float64. Rows can be
ordered (azimuth, radius) so the transpose the matcher wants costs nothing.

*Matching.* pyxem scores template ``n`` at in-plane shift ``s`` as
``sum_k I[n,k] * P[(s + t[n,k]) % NA, r[n,k]]`` and its mirror as
``sum_k I[n,k] * P[(s - t[n,k]) % NA, r[n,k]]``, stopping at a template's first
``r == 0`` spot. Laid out as a dense (angle, radius) image ``T[n]``, the direct
score is a circular cross-correlation along the angle axis and the mirror score
a circular convolution: with FFTs along that axis they are ``irfft(P^ conj(T^))``
and ``irfft(P^ T^)``, summed over radius. The first is the angle-reversal of
``irfft(conj(P^) T^)``, which has the same maximum, so ONE complex64 batched
matmul (one per frequency) of ``[conj(P^); P^]`` against the template spectra,
an inverse FFT and a max over shifts score every template, direct and mirror.

float32 FFT scores are accurate to about 1e-6 of the peak, not exactly. So they
only nominate: the ``n_best + TEMPLATE_MARGIN`` templates with the best FFT
score (among those pyxem's prefilter keeps) are scored again exactly, in
float64 at every shift, by gathering each template's spots as pyxem's kernels
do, and pyxem's selection runs on those exact scores: the best shift per
template (ties to the lower shift, as ``argmax``), direct over mirror on ties,
then the ``n_best`` templates. That float64 work is a few hundred thousand
gathers per pattern, cheap even on a card that runs float64 at 1/32 rate.

WHY
---
pyxem's GPU path needs CuPy (plus the CUDA headers and nvrtc) and numba.cuda
(libNVVM and libdevice, which only a CUDA toolkit provides). SpyDE's released
environment has neither, but it ships torch with CUDA, so a torch path runs on
every user's GPU with no new dependency. It is also faster: the matmul form
keeps the card's float32 units busy, where pyxem's kernel accumulated in float64.

WHEN TO REMOVE
--------------
When pyxem's GPU path no longer needs CuPy and numba.cuda (a torch or array-API
backend upstream). No upstream issue yet; this module is the proposal.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import logging
import threading
import weakref
from collections import OrderedDict

import numpy as np

log = logging.getLogger(__name__)

# Templates beyond n_best re-scored exactly, in case the FFT's rounding
# reordered the top of the list.
TEMPLATE_MARGIN = 16
# Device memory for one FFT pass (patterns x templates x shifts), and for
# one exact re-scoring gather.
MATCH_BUDGET = 512 * 2**20
# Device memory for the dense template images while their spectra are built.
TEMPLATE_BLOCK_BUDGET = 512 * 2**20
# Patterns uploaded and unwrapped at a time by index_cartesian_patterns.
PATTERN_BATCH = 256

# home module and the pyxem modules that bind each function by name
_TARGETS = {
    "_slice_radial_integrate": (
        "pyxem.utils._azimuthal_integrations", ("pyxem.signals.diffraction2d",)),
    "_slice_radial_integrate_cupy": ("pyxem.utils._azimuthal_integrations", ()),
    "_match_polar_to_polar_library_gpu": ("pyxem.utils.indexation_utils", ()),
    "_mixed_matching_lib_to_polar": (
        "pyxem.utils.indexation_utils", ("pyxem.signals.polar_diffraction2d",)),
}
_ORIGINAL_ATTRIBUTE = "__spyde_replaces__"


def pyxem_original(name: str):
    """pyxem's own function ``name``, whether or not :func:`apply` has run."""
    home = importlib.import_module(_TARGETS[name][0])
    function = getattr(home, name)
    return getattr(function, _ORIGINAL_ATTRIBUTE, None) or function


# ─────────────────────────────────────────────────────────────────────────────
# Arrays in and out
# ─────────────────────────────────────────────────────────────────────────────

def _kind(array) -> str:
    import torch
    if torch.is_tensor(array):
        return "torch"
    if type(array).__module__.split(".")[0] == "cupy":
        return "cupy"
    return "numpy"


def cuda_device():
    """torch's CUDA device, or None. Asks torch, so call it only where CUDA
    may be initialised (see :func:`_numpy_device`)."""
    from spyde.torch_device import select_device
    device = select_device()
    return device if device is not None and device.type == "cuda" else None


def _numpy_device():
    """Where a call with NumPy arrays runs: CUDA when this task may use the GPU
    and torch has it, else None (pyxem's own function). The policy is checked
    first, so a CPU-lane worker never asks torch about CUDA."""
    from spyde.actions.find_vectors.gpu_runtime import _gpu_task_allowed
    if not _gpu_task_allowed():
        return None
    return cuda_device()


def _device_for(array):
    """The torch device a stand-in runs ``array`` on, or None for pyxem's own."""
    kind = _kind(array)
    if kind == "torch":
        return array.device
    if kind == "cupy":
        import torch
        return torch.device("cuda", array.device.id)
    return _numpy_device()


def _host(array) -> np.ndarray:
    kind = _kind(array)
    if kind == "torch":
        return array.detach().cpu().numpy()
    if kind == "cupy":
        return array.get()
    return np.asarray(array)


def _to_device(array, device, dtype=None):
    """``array`` as a tensor on ``device``. Unsigned 16- and 32-bit detector
    data crosses the bus at its own size and is widened on the device, since
    torch has no arithmetic on those types."""
    import torch
    kind = _kind(array)
    if kind == "torch":
        tensor = array.to(device)
    elif kind == "cupy":
        tensor = torch.as_tensor(array, device=device)
    else:
        array = np.asarray(array)
        if not array.dtype.isnative:
            array = array.astype(array.dtype.newbyteorder("="))
        if array.dtype == np.uint16:
            tensor = torch.from_numpy(_writable(array).view(np.int16)).to(device)
            tensor = tensor.to(torch.int32).bitwise_and_(0xFFFF)
        elif array.dtype == np.uint32:
            tensor = torch.from_numpy(_writable(array).view(np.int32)).to(device)
            tensor = tensor.to(torch.int64).bitwise_and_(0xFFFFFFFF)
        elif array.dtype in (np.uint64, np.float16) or array.dtype.kind not in "uif":
            tensor = torch.from_numpy(array.astype(np.float64)).to(device)
        else:
            tensor = torch.from_numpy(_writable(array)).to(device)
    return tensor if dtype is None else tensor.to(dtype)


def _writable(array: np.ndarray) -> np.ndarray:
    # torch.from_numpy warns on a read-only array; it never writes to it here.
    array = np.ascontiguousarray(array)
    return array if array.flags.writeable else array.copy()


def _like(tensor, kind: str, dtype=None):
    """``tensor`` returned as the caller's array kind."""
    if kind == "torch":
        return tensor
    if kind == "cupy":
        import cupy
        out = cupy.asarray(tensor.contiguous())
    else:
        out = tensor.detach().cpu().numpy()
    return out if dtype is None else out.astype(dtype, copy=False)


class _DeviceCache:
    """Device-side objects built from host arrays, found by the arrays' identity
    first (the same library or geometry passed again, the common case) and by
    their content otherwise (a library re-sliced per chunk)."""

    def __init__(self, size: int = 4):
        self._size = size
        self._lock = threading.Lock()
        self._by_identity: dict = {}
        self._by_content: OrderedDict = OrderedDict()

    def get(self, arrays, extra, build):
        identity = tuple(id(a) for a in arrays) + tuple(extra)
        with self._lock:
            hit = self._by_identity.get(identity)
            if hit is not None and all((a is None) if r is None else (r() is a)
                                       for r, a in zip(hit[0], arrays)):
                return hit[1]
        digest = hashlib.blake2b(digest_size=16)
        for array in arrays:
            if array is None:
                digest.update(b"none")
                continue
            host = np.ascontiguousarray(_host(array))
            digest.update(f"{host.shape}{host.dtype}".encode())
            digest.update(host.view(np.uint8).reshape(-1))
        content = (digest.hexdigest(),) + tuple(extra)
        with self._lock:
            value = self._by_content.get(content)
            if value is not None:
                self._by_content.move_to_end(content)
        if value is None:
            value = build()
            with self._lock:
                self._by_content[content] = value
                while len(self._by_content) > self._size:
                    self._by_content.popitem(last=False)
        try:
            references = tuple(None if a is None else weakref.ref(a) for a in arrays)
        except TypeError:          # a type without weak references
            return value
        with self._lock:
            if len(self._by_identity) > 64:
                self._by_identity.clear()
            self._by_identity[identity] = (references, value)
        return value


_OPERATORS = _DeviceCache()
_LIBRARIES = _DeviceCache()


# ─────────────────────────────────────────────────────────────────────────────
# Polar unwrapping
# ─────────────────────────────────────────────────────────────────────────────

def _unwrap_operator(factors, factors_slice, slices, npt_rad, npt_azim, mask, mean,
                     image_shape, device, azimuth_first):
    """CSR (bins, pixels) float64 matrix equal to pyxem's ``_slice_radial_integrate``."""
    import scipy.sparse
    import torch

    factors = np.asarray(_host(factors), dtype=np.float64).reshape(-1)
    factors_slice = np.asarray(_host(factors_slice), dtype=np.int64)
    slices = np.asarray(_host(slices), dtype=np.int64)
    height, width = image_shape
    n_bins = int(npt_rad) * int(npt_azim)
    lengths = factors_slice[:n_bins, 1] - factors_slice[:n_bins, 0]
    bins = np.repeat(np.arange(n_bins), lengths)
    local = np.arange(bins.size) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    weights = factors[factors_slice[bins, 0] + local]
    rect_width = slices[bins, 3] - slices[bins, 1]
    y = slices[bins, 0] + local // rect_width
    x = slices[bins, 1] + local % rect_width
    if mean:
        totals = np.bincount(bins, weights=weights, minlength=n_bins)
        nonzero = totals[bins] != 0
        weights = np.where(nonzero, weights / np.where(nonzero, totals[bins], 1.0), 0.0)
    if mask is not None:
        keep = ~np.asarray(_host(mask), dtype=bool)[y, x]
        bins, y, x, weights = bins[keep], y[keep], x[keep], weights[keep]
    if azimuth_first:
        rows = (bins % npt_azim) * npt_rad + bins // npt_azim
    else:
        rows = bins
    matrix = scipy.sparse.csr_matrix(
        (weights, (rows, y * width + x)), shape=(n_bins, height * width))
    matrix.sum_duplicates()
    matrix.sort_indices()
    return torch.sparse_csr_tensor(
        torch.from_numpy(matrix.indptr.astype(np.int64)),
        torch.from_numpy(matrix.indices.astype(np.int64)),
        torch.from_numpy(matrix.data.astype(np.float64)),
        size=matrix.shape, dtype=torch.float64).to(device)


def slice_radial_integrate_batch(images, factors, factors_slice, slices, npt_rad,
                                 npt_azim, mask=None, mean=False, *, device=None,
                                 azimuth_first=False):
    """pyxem's ``_slice_radial_integrate`` for a stack of patterns at once.

    ``images`` is (..., KY, KX), any array kind. Returns a float64 tensor on
    ``device`` (default: the images' device, or CUDA for host arrays) of shape
    (..., npt_rad, npt_azim), or (..., npt_azim, npt_rad) with
    ``azimuth_first`` (the matcher's layout, without a transpose copy).
    """
    import torch

    if device is None:
        device = _device_for(images) or cuda_device() or torch.device("cpu")
    image_shape = tuple(images.shape[-2:])
    lead = tuple(images.shape[:-2])
    extra = (int(npt_rad), int(npt_azim), bool(mean), image_shape, str(device),
             bool(azimuth_first))
    operator = _OPERATORS.get(
        (factors, factors_slice, slices, mask), extra,
        lambda: _unwrap_operator(factors, factors_slice, slices, npt_rad, npt_azim,
                                 mask, mean, image_shape, device, azimuth_first))
    frames = _to_device(images, device, torch.float64).reshape(-1, image_shape[0] * image_shape[1])
    polar = (operator @ frames.T).T
    shape = (npt_azim, npt_rad) if azimuth_first else (npt_rad, npt_azim)
    return polar.reshape(lead + shape)


def _slice_radial_integrate(img, factors, factors_slice, slices, npt_rad, npt_azim,
                            mask=None, mean=False):
    """Stand-in for pyxem's ``_slice_radial_integrate``: one (npt_rad, npt_azim)
    float64 polar image of one pattern, as the caller's array kind."""
    device = _device_for(img)
    if device is None:
        return pyxem_original("_slice_radial_integrate")(
            img, factors, factors_slice, slices, npt_rad, npt_azim, mask=mask, mean=mean)
    polar = slice_radial_integrate_batch(img, factors, factors_slice, slices, npt_rad,
                                         npt_azim, mask=mask, mean=mean, device=device)
    return _like(polar, _kind(img))


def _slice_radial_integrate_cupy(img, factors, factors_slice, slices, mask, npt, npt_azim):
    """Stand-in for pyxem's ``_slice_radial_integrate_cupy``: the (..., npt,
    npt_azim) float64 SUM (no mean, as pyxem's kernel) over a stack of patterns.
    Without a GPU a host array runs on torch's CPU device, since pyxem's own
    function cannot run there at all."""
    import torch
    device = _device_for(img) or torch.device("cpu")
    polar = slice_radial_integrate_batch(img, factors, factors_slice, slices, npt,
                                         npt_azim, mask=mask, mean=False, device=device)
    return _like(polar, _kind(img))


# ─────────────────────────────────────────────────────────────────────────────
# Template matching
# ─────────────────────────────────────────────────────────────────────────────


class _Library:
    """One template library on one device: the spot tables for exact scoring
    and the angular spectra of the dense template images for the FFT pass."""

    def __init__(self, r_templates, theta_templates, intensities_templates, integrated,
                 npt_azim, npt_rad, device):
        import torch

        r = np.asarray(_host(r_templates), dtype=np.int64)
        theta = np.asarray(_host(theta_templates), dtype=np.int64)
        intensity = np.asarray(_host(intensities_templates), dtype=np.float64)
        # pyxem's kernels stop at a template's first r == 0 spot.
        valid = np.cumprod(r != 0, axis=1).astype(bool)
        self.n_templates, self.n_spots = r.shape
        self.npt_azim, self.npt_rad = int(npt_azim), int(npt_rad)
        self.r = torch.from_numpy(np.where(valid, r, 0)).to(device)
        self.theta = torch.from_numpy(np.where(valid, theta % npt_azim, 0)).to(device)
        self.intensity = torch.from_numpy(np.where(valid, intensity, 0.0)).to(device)
        self.integrated = (None if integrated is None else
                           _to_device(integrated, device, torch.float64))

        # (frequencies, npt_rad, templates) complex64 angular spectra of the
        # dense (angle, radius) template images, built a block at a time.
        n_freq = self.npt_azim // 2 + 1
        self.spectra = torch.empty((n_freq, self.npt_rad, self.n_templates),
                                   dtype=torch.complex64, device=device)
        block = int(max(1, TEMPLATE_BLOCK_BUDGET // (self.npt_azim * self.npt_rad * 4 * 3)))
        intensity32 = self.intensity.to(torch.float32)
        for start in range(0, self.n_templates, block):
            stop = min(start + block, self.n_templates)
            images = torch.zeros((stop - start, self.npt_azim, self.npt_rad),
                                 dtype=torch.float32, device=device)
            index = torch.arange(stop - start, device=device)[:, None].expand(
                -1, self.n_spots)
            images.index_put_((index, self.theta[start:stop], self.r[start:stop]),
                              intensity32[start:stop], accumulate=True)
            self.spectra[..., start:stop] = torch.fft.rfft(images, dim=1).permute(1, 2, 0)
            del images


def _library(r_templates, theta_templates, intensities_templates, integrated, polar_shape,
             device):
    npt_azim, npt_rad = polar_shape
    return _LIBRARIES.get(
        (r_templates, theta_templates, intensities_templates, integrated),
        (int(npt_azim), int(npt_rad), str(device)),
        lambda: _Library(r_templates, theta_templates, intensities_templates, integrated,
                         npt_azim, npt_rad, device))


def _fft_scores(polar, library):
    """Each template's best score over every in-plane shift, direct or mirror,
    by float32 FFT: (B, NA, NR) polar -> (B, N).

    With ``^`` the FFT along the angle axis, the direct score is
    ``irfft(P^ conj(T^))`` and the mirror score ``irfft(P^ T^)``. The first is
    the angle-reversal of ``irfft(conj(P^) T^)``, which has the same maximum, so
    one complex matmul of ``[conj(P^); P^]`` against the template spectra gives
    both.
    """
    import torch

    batch = polar.shape[0]
    spectrum = torch.fft.rfft(polar.to(torch.float32), dim=1).permute(1, 0, 2)   # (F, B, NR)
    left = torch.cat([spectrum.conj(), spectrum], dim=1).resolve_conj()           # (F, 2B, NR)
    product = torch.bmm(left, library.spectra)                                    # (F, 2B, N)
    scores = torch.fft.irfft(product, n=library.npt_azim, dim=0)                  # (NA, 2B, N)
    del product
    best = scores.amax(dim=0)
    return torch.maximum(best[:batch], best[batch:])


def _exact_scores(polar64, library, templates, mirror):
    """float64 scores of the chosen templates at every in-plane shift, summed
    spot by spot as pyxem's kernels do: templates (B, M) -> (B, M, NA)."""
    import torch

    batch, n_azim = polar64.shape[0], library.npt_azim
    r = library.r[templates][:, :, None, :]                      # (B, M, 1, R)
    theta = library.theta[templates][:, :, None, :]
    intensity = library.intensity[templates][:, :, None, :]
    shifts = torch.arange(n_azim, device=polar64.device)[None, None, :, None]
    rows = (shifts - theta if mirror else shifts + theta) % n_azim
    flat = (rows * library.npt_rad + r).reshape(batch, -1)
    values = polar64.reshape(batch, -1).gather(1, flat).reshape(rows.shape[:3] + r.shape[3:])
    return (values * intensity).sum(-1)


def _exact_best(polar64, library, templates):
    """pyxem's per-template result for the chosen templates, exactly: the best
    shift and its score, direct and mirror (``argmax`` picks the lower shift on
    a tie). Done a few patterns at a time to bound the gather."""
    import torch

    per_pattern = templates.shape[1] * library.npt_azim * max(1, library.n_spots) * 24
    step = int(max(1, MATCH_BUDGET // per_pattern))
    parts = []
    for start in range(0, polar64.shape[0], step):
        polar, chosen = polar64[start:start + step], templates[start:start + step]
        direct = _exact_scores(polar, library, chosen, mirror=False)
        mirror = _exact_scores(polar, library, chosen, mirror=True)
        parts.append((direct.max(dim=-1).values, direct.argmax(dim=-1),
                      mirror.max(dim=-1).values, mirror.argmax(dim=-1)))
    return tuple(torch.cat(p) for p in zip(*parts))


def _batch_size(library):
    """Patterns per FFT pass within ``MATCH_BUDGET``: per pattern and template,
    the complex product and the inverse FFT, both doubled for the mirror."""
    n_freq = library.npt_azim // 2 + 1
    per_pattern = library.n_templates * 2 * (8 * n_freq + 4 * library.npt_azim) * 2
    return int(max(1, MATCH_BUDGET // per_pattern))


def mixed_matching_lib_to_polar_batch(polar_images, integrated_templates, r_templates,
                                      theta_templates, intensities_templates, n_keep,
                                      frac_keep, n_best, transpose=False):
    """pyxem's ``_mixed_matching_lib_to_polar`` for a stack of polar images.

    ``polar_images`` is a (B, NA, NR) tensor (or (B, NR, NA) with ``transpose``),
    on the device to match on. Returns a (B, n, 4) float64 tensor of rows
    ``[template index, correlation, in-plane shift index, +1 direct / -1 mirror]``
    in descending correlation, ``n = min(n_best, templates kept)``.

    The float32 FFT pass only nominates: the ``n + TEMPLATE_MARGIN`` templates
    with the best FFT score (among those pyxem's prefilter keeps) are scored
    again exactly, in float64 at every shift, and pyxem's selection runs on
    those exact scores.
    """
    import torch
    from pyxem.utils.indexation_utils import _get_max_n

    polar = polar_images.transpose(1, 2) if transpose else polar_images
    polar = torch.nan_to_num(polar.to(torch.float64))
    device = polar.device
    library = _library(r_templates, theta_templates, intensities_templates,
                       integrated_templates, polar.shape[1:], device)
    n_templates = library.n_templates
    max_keep = _get_max_n(n_templates, n_keep, frac_keep)
    k = max(1, min(int(n_best), max_keep))
    n_select = min(max_keep, k + TEMPLATE_MARGIN)
    step = _batch_size(library)
    out = torch.empty((polar.shape[0], k, 4), dtype=torch.float64, device=device)
    for start in range(0, polar.shape[0], step):
        chunk = polar[start:start + step]
        nominee = _fft_scores(chunk, library)
        if max_keep != n_templates:
            # pyxem's prefilter: radius-weighted azimuthal sums against the
            # integrated templates, keeping the max_keep best per pattern.
            # (Templates tied at the cutoff are kept in an arbitrary order,
            # as numpy's argsort keeps them.)
            n_rad = chunk.shape[2]
            radial = chunk.sum(dim=1) * (torch.arange(n_rad, device=device) / n_rad)
            fast = radial @ library.integrated.T
            keep = torch.zeros_like(fast, dtype=torch.bool)
            keep.scatter_(1, torch.topk(fast, max_keep, dim=1).indices, True)
            nominee = nominee.masked_fill(~keep, float("-inf"))
        templates = torch.topk(nominee, n_select, dim=1).indices
        best, shift, best_m, shift_m = _exact_best(chunk, library, templates)
        direct = best >= best_m                    # pyxem: a tie goes to the direct template
        scores = torch.where(direct, best, best_m)
        order = torch.topk(scores, k, dim=1).indices
        rows = out[start:start + step]
        rows[..., 0] = templates.gather(1, order)
        rows[..., 1] = scores.gather(1, order)
        rows[..., 2] = torch.where(direct, shift, shift_m).gather(1, order)
        rows[..., 3] = torch.where(direct.gather(1, order), 1.0, -1.0)
    return out


def _mixed_matching_lib_to_polar(polar_image, integrated_templates, r_templates,
                                 theta_templates, intensities_templates, n_keep,
                                 frac_keep, n_best, transpose=False):
    """Stand-in for pyxem's ``_mixed_matching_lib_to_polar``: (n_best, 4) rows
    of one polar image, as the caller's array kind and dtype."""
    device = _device_for(polar_image)
    if device is None:
        return pyxem_original("_mixed_matching_lib_to_polar")(
            polar_image, integrated_templates, r_templates, theta_templates,
            intensities_templates, n_keep, frac_keep, n_best, transpose=transpose)
    kind = _kind(polar_image)
    polar = _to_device(polar_image, device)
    rows = mixed_matching_lib_to_polar_batch(
        polar[None], integrated_templates, r_templates, theta_templates,
        intensities_templates, n_keep, frac_keep, n_best, transpose=transpose)[0]
    return _like(rows.to(polar.dtype) if polar.is_floating_point() else rows, kind)


def _match_polar_to_polar_library_gpu(polar_image, r_templates, theta_templates,
                                      intensities_templates):
    """Stand-in for pyxem's ``_match_polar_to_polar_library_gpu``: per template,
    the best in-plane shift (int32) and its correlation (float32), direct and
    mirrored, as the caller's array kind. Every template is scored exactly;
    there is nothing to nominate."""
    import torch
    device = _device_for(polar_image) or torch.device("cpu")
    kind = _kind(polar_image)
    polar = torch.nan_to_num(_to_device(polar_image, device, torch.float64))[None]
    library = _library(r_templates, theta_templates, intensities_templates, None,
                       polar.shape[1:], device)
    templates = torch.arange(library.n_templates, device=device)[None]
    best, shift, best_m, shift_m = (x[0] for x in _exact_best(polar, library, templates))
    return (_like(shift.to(torch.int32), kind), _like(best.to(torch.float32), kind),
            _like(shift_m.to(torch.int32), kind), _like(best_m.to(torch.float32), kind))


# ─────────────────────────────────────────────────────────────────────────────
# Cartesian patterns to orientation rows
# ─────────────────────────────────────────────────────────────────────────────

def index_cartesian_patterns(images, factors, factors_slice, slices, npt_rad, npt_azim,
                             integrated_templates, r_templates, theta_templates,
                             intensities_templates, n_keep, frac_keep, n_best, *,
                             gamma=1.0, mask=None, device=None):
    """Orientation rows for a stack of cartesian patterns, on ``device``.

    For each pattern this equals pyxem's per-pattern recipe::

        polar = _slice_radial_integrate(image, ..., mask=mask, mean=True)
        _mixed_matching_lib_to_polar(np.nan_to_num(polar ** gamma).T, ...)

    ``images`` is a (B, KY, KX) host array; patterns are uploaded and unwrapped
    ``PATTERN_BATCH`` at a time. Returns (B, n, 4) float64 NumPy rows.
    """
    import torch

    if device is None:
        device = cuda_device() or torch.device("cpu")
    rows = []
    for start in range(0, images.shape[0], PATTERN_BATCH):
        polar = slice_radial_integrate_batch(
            images[start:start + PATTERN_BATCH], factors, factors_slice, slices, npt_rad,
            npt_azim, mask=mask, mean=True, device=device, azimuth_first=True)
        polar = torch.nan_to_num(polar ** gamma)
        rows.append(mixed_matching_lib_to_polar_batch(
            polar, integrated_templates, r_templates, theta_templates,
            intensities_templates, n_keep, frac_keep, n_best).cpu())
    return torch.cat(rows).numpy()


# ─────────────────────────────────────────────────────────────────────────────
# The patch
# ─────────────────────────────────────────────────────────────────────────────

_REPLACEMENTS = {
    "_slice_radial_integrate": _slice_radial_integrate,
    "_slice_radial_integrate_cupy": _slice_radial_integrate_cupy,
    "_match_polar_to_polar_library_gpu": _match_polar_to_polar_library_gpu,
    "_mixed_matching_lib_to_polar": _mixed_matching_lib_to_polar,
}


def _parameters(function) -> list[str]:
    return list(inspect.signature(getattr(function, "py_func", function)).parameters)


def apply() -> bool:
    """Bind the torch stand-ins into pyxem (idempotent, defensive)."""
    try:
        import torch  # noqa: F401
        modules = {name: importlib.import_module(name) for name in
                   {m for home, binders in _TARGETS.values() for m in (home, *binders)}}
    except Exception as e:
        log.warning("spyde.external.pyxem: torch or pyxem not importable, GPU matching "
                    "patch skipped: %s", e)
        return False

    plan = []
    for name, (home, binders) in _TARGETS.items():
        replacement = _REPLACEMENTS[name]
        current = getattr(modules[home], name, None)
        if current is None:
            log.warning("spyde.external.pyxem: pyxem has no %s.%s; patch skipped", home, name)
            return False
        original = getattr(current, _ORIGINAL_ATTRIBUTE, None) or current
        if current is not replacement and _parameters(original) != _parameters(replacement):
            log.warning("spyde.external.pyxem: %s.%s%s no longer matches the stand-in's "
                        "signature; patch skipped", home, name,
                        inspect.signature(getattr(original, "py_func", original)))
            return False
        for module in (home, *binders):
            bound = getattr(modules[module], name, None)
            if bound is not original and bound is not replacement:
                log.warning("spyde.external.pyxem: %s.%s is not pyxem's %s; patch skipped",
                            module, name, name)
                return False
            plan.append((modules[module], name, replacement, original))

    for module, name, replacement, original in plan:
        setattr(replacement, _ORIGINAL_ATTRIBUTE, original)
        setattr(module, name, replacement)
    return True
