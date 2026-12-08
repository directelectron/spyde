"""The staged EBSD-Indexing wizard (``spyde/actions/ebsd_action.py``).

Handlers are called directly (``fn(session, plot, payload)``) against a real
Qt-free Session, as ``spyde/actions/README.md`` §7 prescribes, and polled with
``_wait`` because each stage hands off to a worker thread.

Note the toolbar GATE is asserted here too: the action is keyed on the ``EBSD``
signal type, which only exists when kikuchipy is installed, and both filter
paths have to agree or the button renders and then dispatches into nothing.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spyde.actions.ebsd_action import (
    DEFAULTS, EbsdWizard, ebsd_build_dictionary, ebsd_refine, ebsd_run,
)
from dataclasses import replace

from spyde.actions.vector_overlay import overlay_static
from spyde.array_cache import reader_for_overlay
from spyde.data import ebsd_patterns, ground_truth
from spyde.tests.migrated.conftest import _settle, close_session, make_session


def _bands_at(plot, node, iy, ix):
    """The overlay node's value at one navigation position, read through the
    plot's readers exactly as a navigator move reads it. The band segments
    come with the line width the Refine tab set, so unwrap them."""
    value = reader_for_overlay(plot, node).read_frame((int(iy), int(ix)))
    return value["bands"]["data"], value["zone"]


@pytest.fixture(autouse=True)
def _cpu_device(monkeypatch):
    """Force the EBSD device to CPU for this file — WIRING tests, like every
    sibling (test_ebsd_indexing / test_ebsd_refine pin ``device="cpu"`` on
    every call; kernel accuracy is theirs, not this file's).

    This file never pinned a device, so on an Apple-Silicon runner every
    handler resolved ``default_device()`` -> "mps" — the only place in the
    whole migrated suite that touched Metal. Under pytest that means the
    build worker, the band-overlay engine thread, up to 8 dask threads and
    per-test teardown of MPS-resident tensors all churn the device across 7
    Session lifecycles — the multi-threaded Metal profile CLAUDE.md documents
    as fatally racy — and macOS CI died with SIGABRT here when the
    macos-latest image rolled. Accelerator work belongs in a subprocess (the
    test_neural_detect.py pattern), not under the pytest harness.

    Overridable: a maintainer reproducing on a Mac sets SPYDE_EBSD_DEVICE=mps.
    """
    if not os.environ.get("SPYDE_EBSD_DEVICE"):
        monkeypatch.setenv("SPYDE_EBSD_DEVICE", "cpu")


def _drawn(plot, node, group):
    """What the plot's marker group is currently showing."""
    handle = plot._overlay_groups.get((id(node), group))
    if handle is None:
        return np.zeros((0, 2, 2))
    return np.asarray(handle._data.get("segments", handle._data.get("offsets")))


def _wait(pred, timeout=120.0, interval=0.05):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(interval)
    return False


@pytest.fixture
def ebsd_session(captured_messages, monkeypatch):
    """A Session holding the bundled synthetic EBSD scan.

    Small on purpose (8x8 of 40x40) — the wizard is what is under test, and a
    real-size dictionary would make every test a minute long. Accuracy is
    covered by ``test_ebsd_indexing`` / ``test_ebsd_refine``.
    """
    from spyde.backend.session import Session
    import spyde.actions.ebsd_action as ebsd_mod

    # ebsd_action binds `emit` at import (`from ...ipc import emit`), so
    # captured_messages' patch of ipc.emit doesn't reach its direct calls —
    # the same reason conftest patches session.emit separately. emit_status /
    # emit_error resolve `emit` as a module global inside ipc, so those are
    # already covered.
    monkeypatch.setattr(ebsd_mod, "emit", captured_messages.append)

    session = make_session()
    s = ebsd_patterns(nav=(8, 8), detector=(40, 40))
    session._add_signal(s, source_path=None)
    _settle(session)            # let the selector debounce timers fire
    yield {"session": session, "signal": s, "truth": ground_truth(s),
           "messages": captured_messages,
           "trees": session.signal_trees, "plots": session._plots}
    close_session(session)


def _signal_plot(session):
    """The pattern (non-navigator) plot — the one the caret sits on."""
    for plot in session._plots:
        if not getattr(plot, "is_navigator", False):
            return plot
    return session._plots[0]


def _build(ctx, **over):
    """Run stage 2 and wait for the wizard to exist."""
    session, plot = ctx["session"], _signal_plot(ctx["session"])
    tree = plot.signal_tree
    payload = {"step_deg": 12.0, "background": "dynamic",
               "background_sigma": 6.0, "n_bands": 8}
    payload.update(over)
    ebsd_build_dictionary(session, plot, payload)
    assert _wait(lambda: getattr(tree, "_ebsd_wizard", None) is not None), \
        "the dictionary never built"
    return session, plot, tree, tree._ebsd_wizard


class TestBuildDictionary:
    def test_builds_a_wizard_with_a_resident_dictionary(self, ebsd_session):
        _s, _p, tree, wiz = _build(ebsd_session)
        assert isinstance(wiz, EbsdWizard)
        assert len(wiz.indexer) > 10
        assert len(wiz.euler) == len(wiz.indexer)
        assert wiz.detector == (40, 40)

        # It adopts the projection centre the data records.  The synthetic
        # scan stamps the PC it was rendered with; without this the first
        # overlay is drawn with a guessed geometry and every line is off,
        # which reads as broken indexing.
        assert np.allclose(wiz.pc, ebsd_session["truth"]["pc"])

    def test_simulates_at_the_recorded_sample_tilt(self, ebsd_session):
        """The dictionary and the drawn bands take the detector's angles from
        the scan's microscope set-up — the one the phase viewer edits — and
        the EBSD defaults when it records none."""
        plot = _signal_plot(ebsd_session["session"])
        plot.signal_tree.root.metadata.set_item(
            "Acquisition_instrument.SEM.Stage.tilt_alpha", 65.0)
        _s, _p, _tree, wiz = _build(ebsd_session)
        want = {"sample_tilt": 65.0, "detector_tilt": 0.0, "azimuthal": 0.0,
                "twist": 0.0}
        assert wiz.geometry == want
        assert overlay_static(wiz.overlay)["geometry"] == want

        # And it announces itself to the caret.
        msgs = [m for m in ebsd_session["messages"]
                if m.get("type") == "ebsd_dictionary_ready"]
        assert msgs, "no ebsd_dictionary_ready — the caret stays locked"
        assert msgs[-1]["n_orientations"] > 10
        assert len(msgs[-1]["pc"]) == 3

    def test_the_dictionary_is_filtered_like_the_data(self, ebsd_session):
        """Both sides of a cross-correlation must go through the SAME filter.
        High-passing only the experimental patterns leaves the dictionary
        carrying low frequencies its counterpart no longer has — scores stay
        mediocre and it looks like bad indexing (see test_ebsd_indexing)."""
        _s, _p, _t, wiz = _build(ebsd_session, background="dynamic",
                                 background_sigma=6.0)
        assert wiz.sim_sigma == 6.0
        from de_ebsd.pipeline.ebsd.bands import simulate_patterns
        # A raw simulated pattern carries a big DC term; the dictionary entry
        # for the same orientation has been high-passed and no longer does.
        raw = simulate_patterns(wiz.euler[0], wiz.reflectors,
                                wiz.detector, wiz.pc)[0]
        assert raw.mean() > 0.1
        _e, score = wiz.indexer.best(wiz.correct(
            np.asarray(ebsd_session["signal"].data[0, 0], float)))
        assert score > 0.5, f"live match scored only {score:.3f}"

    def test_no_background_means_no_simulated_filter(self, ebsd_session):
        _s, _p, _t, wiz = _build(ebsd_session, background="none")
        assert wiz.sim_sigma is None

    def test_static_only_does_not_filter_the_dictionary(self, ebsd_session):
        """`static` subtracts a DETECTOR artefact, which simulated patterns do
        not have — applying it to them would be a different image, not the
        same correction."""
        _s, _p, _t, wiz = _build(ebsd_session, background="static")
        assert wiz.sim_sigma is None
        assert wiz.static_ref is not None

    def test_rebuilding_replaces_the_previous_wizard(self, ebsd_session):
        """Otherwise a second Build stacks a second overlay on the pattern and
        both redraw on every navigator move."""
        _s, _p, tree, first = _build(ebsd_session)
        session, plot = ebsd_session["session"], _signal_plot(ebsd_session["session"])
        ebsd_build_dictionary(session, plot, {"step_deg": 15.0})
        assert _wait(lambda: getattr(tree, "_ebsd_wizard", None) is not first)
        assert first._closed and first.overlay is None


class TestBandOverlay:
    def test_draws_line_segments_and_streams_the_match(self, ebsd_session):
        _s, plot, _t, wiz = _build(ebsd_session)
        node = wiz.overlay
        assert node is not None, "no band overlay attached"
        assert node.expensive, "the band match must not run on the navigator thread"
        segs, za = _bands_at(plot, node, 2, 3)
        assert segs.ndim == 3 and segs.shape[1:] == (2, 2), \
            "not the (N,2,2) shape anyplotlib add_lines needs"
        assert len(segs) > 0, "the matched orientation drew no bands"
        assert len(za) == 0, "zone axes are off by default"

        # Attaching the overlay drew it, which streams the match to the caret.
        assert _wait(lambda: any(m.get("type") == "ebsd_match"
                                 for m in ebsd_session["messages"]))
        hits = [m for m in ebsd_session["messages"] if m.get("type") == "ebsd_match"]
        assert hits and hits[-1]["ok"]
        assert 0.0 <= hits[-1]["score"] <= 1.0
        assert set(hits[-1]) >= {"phi1", "Phi", "phi2", "score"}

    def test_zone_axes_come_from_the_bands_that_are_drawn(self):
        """band_lines draws the brightest of the bands that cross the
        detector; zone axes found from the brightest before that cut would
        mark crossings of bands that are not drawn. A pattern center above the
        detector leaves many bright bands off it."""
        from de_ebsd.pipeline.ebsd.bands import band_lines, cubic_reflectors
        from spyde.actions.ebsd_overlay import drawn_reflectors

        reflectors = cubic_reflectors()
        euler, detector, pc = (0.3, 0.5, 0.2), (60, 80), (0.5, -0.4, 0.5)
        drawn, _weights = band_lines(euler, reflectors, detector, pc, max_bands=8)
        assert len(band_lines(euler, reflectors.brightest(8), detector, pc)[0]) < len(drawn)
        chosen = drawn_reflectors(euler, reflectors, detector, pc, 8, {})
        again, _weights = band_lines(euler, chosen, detector, pc)
        assert len(again) == len(drawn)
        assert {tuple(np.round(segment.ravel(), 3)) for segment in again} ==             {tuple(np.round(segment.ravel(), 3)) for segment in drawn}

    def test_a_different_position_gives_different_bands(self, ebsd_session):
        """The two grains have genuinely different orientations, so an overlay
        that ignored the navigator would be caught here."""
        _s, plot, tree, wiz = _build(ebsd_session)
        mask = np.asarray(ebsd_session["truth"]["grain2_mask"], bool)
        ys, xs = np.nonzero(mask)
        ys2, xs2 = np.nonzero(~mask)
        a, _ = _bands_at(plot, wiz.overlay, int(ys[0]), int(xs[0]))
        b, _ = _bands_at(plot, wiz.overlay, int(ys2[0]), int(xs2[0]))
        assert a.shape != b.shape or not np.allclose(a, b)

        # Hiding clears both marker groups and stops the node being evaluated.
        tree.set_overlay_visible(wiz.overlay, False)
        assert wiz.overlay.visible is False
        assert _wait(lambda: len(_drawn(plot, wiz.overlay, "bands")) == 0)
        tree.set_overlay_visible(wiz.overlay, True)
        assert wiz.overlay.visible is True


    def test_the_band_match_runs_on_the_overlay_lane(self, ebsd_session):
        """An EBSD match is milliseconds but not free, so it must leave the
        navigator thread: the value arrives from the compute backend's overlay
        lane and is drawn on the painter."""
        import threading

        from spyde.array_cache import drop_reader
        from spyde.drawing.overlays import refresh_overlays

        _s, plot, _t, wiz = _build(ebsd_session)
        node = wiz.overlay
        assert node.expensive

        evaluated, drawn = [], []
        function = node.signal._map_recipe.function

        def _recording(*args, **kwargs):
            evaluated.append(threading.current_thread().name)
            return function(*args, **kwargs)

        node.signal._map_recipe = replace(node.signal._map_recipe,
                                          function=_recording)
        drop_reader(plot, node.signal)      # the cached reader holds the old one
        handle = plot._overlay_groups[(id(node), "bands")]
        push = handle.set

        def _record_push(**kw):
            drawn.append(threading.current_thread().name)
            return push(**kw)

        handle.set = _record_push
        refresh_overlays(plot, np.array([[3, 2]]))
        assert _wait(lambda: evaluated and drawn, timeout=20)
        assert all(name.startswith("overlay-eval") for name in evaluated), evaluated
        assert all(name == "nav-paint" for name in drawn), drawn


class TestRefineStage:
    def test_band_count_and_zone_axes_apply_live(self, ebsd_session):
        session, plot, _t, wiz = _build(ebsd_session)
        ebsd_refine(session, plot, {"n_bands": 3, "show_zone_axes": True})
        assert _wait(lambda: overlay_static(wiz.overlay)["n_bands"] == 3
                     and overlay_static(wiz.overlay)["show_zone_axes"])
        segs, za = _bands_at(plot, wiz.overlay, 2, 3)
        assert len(segs) <= 3
        assert za.ndim == 2 and za.shape[1] == 2

    def test_moving_the_projection_centre_moves_the_lines(self, ebsd_session):
        """The PC is the one parameter you can only set by looking — nudging it
        has to redraw, or the Refine tab does nothing."""
        session, plot, _t, wiz = _build(ebsd_session)
        before, _ = _bands_at(plot, wiz.overlay, 2, 3)
        ebsd_refine(session, plot, {"pc_x": 0.62})
        assert _wait(lambda: abs(overlay_static(wiz.overlay)["pc"][0] - 0.62) < 1e-9)
        after, _ = _bands_at(plot, wiz.overlay, 2, 3)
        assert before.shape != after.shape or not np.allclose(before, after)
        assert abs(wiz.pc[0] - 0.62) < 1e-9

    def test_is_a_no_op_before_the_dictionary_exists(self, ebsd_session):
        session = ebsd_session["session"]
        ebsd_refine(session, _signal_plot(session), {"n_bands": 3})   # must not raise


class TestRunStage:
    def test_indexes_the_scan_into_an_ipf_window(self, ebsd_session):
        session, plot, tree, _wiz = _build(ebsd_session)
        before = len(session.signal_trees)
        ebsd_run(session, plot, {"keep": 4, "refine": False})
        assert _wait(lambda: getattr(tree, "orientation_map", None) is not None,
                     timeout=180), "no orientation map attached"
        om = tree.orientation_map
        assert om.nav_shape == (8, 8)
        assert om.quats.shape == (8, 8, 1, 4)
        rgb = om.ipf_color_map("z")
        assert rgb.shape == (8, 8, 3) and rgb.dtype == np.uint8
        assert len(session.signal_trees) > before, "no result window opened"

        # And the IPF map shows the two grains.  The end-to-end check: the
        # wedge grain must come out a different colour from the drifting
        # background grain. This is also the only test that would notice the
        # orientations being handed to orix transposed — no, it would not;
        # see test_ebsd_bands for that. It notices indexing that lost the
        # grain structure entirely.
        grain_rgb = rgb.astype(float)
        mask = np.asarray(ebsd_session["truth"]["grain2_mask"], bool)
        assert np.linalg.norm(
            grain_rgb[mask].mean(0) - grain_rgb[~mask].mean(0)) > 20, \
            "the two grains came out the same colour"

    def test_refuses_before_the_dictionary_is_built(self, ebsd_session):
        session = ebsd_session["session"]
        ebsd_run(session, _signal_plot(session), {})
        assert any("build the dictionary first" in str(m.get("text", "")).lower()
                   for m in ebsd_session["messages"] if m.get("type") == "error")


class TestNeverMaterialisesTheScan:
    """Memory safety (CLAUDE.md rule #1) — the scan is read in navigation
    BLOCKS and the whole thing is never resident.

    An EBSD pattern is small, which makes "just load it" tempting and wrong:
    at float32 a 512x512 map of 60x60 patterns is 3.8 GB, and a real detector
    is far bigger than 60x60. kikuchipy indexes over a chunked dask array for
    the same reason.

    This is guarded rather than reasoned about, because the failure is silent
    until someone opens a big scan: the guard below raises if anything ever
    computes a dask array the shape of the full dataset.
    """

    NAV, DET = (8, 8), (40, 40)

    @pytest.fixture
    def lazy_session(self, captured_messages, monkeypatch):
        from spyde.backend.session import Session
        import spyde.actions.ebsd_action as ebsd_mod

        monkeypatch.setattr(ebsd_mod, "emit", captured_messages.append)

        session = make_session()
        s = ebsd_patterns(nav=self.NAV, detector=self.DET).as_lazy()
        # Several nav chunks, so a correct implementation never asks for a
        # slice the shape of the whole scan (which on a single-chunk 8-row scan
        # it legitimately would, and the guard could not tell the difference).
        s.data = s.data.rechunk((2, 4, -1, -1))
        session._add_signal(s, source_path=None)
        _settle(session)
        yield {"session": session, "signal": s, "messages": captured_messages,
               "trees": session.signal_trees, "plots": session._plots}
        close_session(session)

    @pytest.fixture
    def no_full_compute(self, monkeypatch):
        """Raise if any dask array the shape of the whole dataset is computed."""
        import dask.array as da

        full = tuple(self.NAV) + tuple(self.DET)
        original = da.Array.compute
        seen: list[tuple] = []

        def guard(self, *args, **kwargs):
            if tuple(self.shape) == full:
                raise AssertionError(
                    f"computed the FULL dataset {full} — the scan must be read "
                    f"in navigation blocks (CLAUDE.md memory-safety rule)")
            seen.append(tuple(self.shape))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(da.Array, "compute", guard)
        return seen

    def test_indexing_reads_the_scan_chunk_by_chunk(self, lazy_session,
                                                    no_full_compute):
        session, plot = lazy_session["session"], _signal_plot(lazy_session["session"])
        tree = plot.signal_tree
        ebsd_build_dictionary(session, plot, {"step_deg": 12.0,
                                              "background": "dynamic"})
        assert _wait(lambda: getattr(tree, "_ebsd_wizard", None) is not None)

        ebsd_run(session, plot, {"keep": 4, "refine": False})
        assert _wait(lambda: getattr(tree, "orientation_map", None) is not None,
                     timeout=180), "indexing never finished"
        assert tree.orientation_map.nav_shape == self.NAV

    def test_the_static_reference_is_streamed_too(self, lazy_session,
                                                  no_full_compute):
        """The static background reference is a whole-scan MEAN — exactly the
        kind of reduction that invites reading everything to compute it."""
        session, plot = lazy_session["session"], _signal_plot(lazy_session["session"])
        tree = plot.signal_tree
        ebsd_build_dictionary(session, plot, {"step_deg": 12.0,
                                              "background": "both"})
        assert _wait(lambda: getattr(tree, "_ebsd_wizard", None) is not None)
        wiz = tree._ebsd_wizard
        assert wiz.static_ref is not None
        assert wiz.static_ref.shape == self.DET

        # And it is the real WHOLE-scan mean, not one block's. The reference
        # comes from a fresh eager copy (the generator is deterministic) rather
        # than from computing the lazy signal — which the guard above would,
        # correctly, refuse.
        expected = np.asarray(ebsd_patterns(nav=self.NAV, detector=self.DET).data,
                              np.float32).mean(axis=(0, 1))
        assert np.allclose(wiz.static_ref, expected, atol=1e-3)

    def test_never_computes_more_than_a_block(self, lazy_session,
                                              no_full_compute, monkeypatch):
        """The same contract as orientation mapping's
        ``test_never_computes_full_dataset``, and tighter: every read is one
        block, and a block never spans two stored chunks."""
        import spyde.actions.ebsd_action as ebsd_mod

        # Three patterns a block, so the 2x4 stored chunks are SPLIT too.
        monkeypatch.setattr(ebsd_mod, "BLOCK_BYTES", 3 * int(np.prod(self.DET)) * 4)
        session, plot = lazy_session["session"], _signal_plot(lazy_session["session"])
        tree = plot.signal_tree
        ebsd_build_dictionary(session, plot, {"step_deg": 12.0,
                                              "background": "dynamic"})
        assert _wait(lambda: getattr(tree, "_ebsd_wizard", None) is not None)
        no_full_compute.clear()

        ebsd_run(session, plot, {"keep": 4, "refine": False})
        assert _wait(lambda: getattr(tree, "orientation_map", None) is not None,
                     timeout=180), "indexing never finished"
        reads = [shape for shape in no_full_compute if shape[2:] == self.DET]
        assert reads, "the scan was never read through dask"
        assert all(shape[0] * shape[1] <= 3 for shape in reads), reads
        read = sum(shape[0] * shape[1] for shape in reads)
        assert read == int(np.prod(self.NAV)), "a position was read twice, or not at all"

    def test_the_source_keeps_the_stored_chunking(self):
        """_scan_source must hand back the signal's own nav chunking (the
        stored layout) and never mutate the live signal."""
        from spyde.actions.ebsd_action import _scan_source

        s = ebsd_patterns(nav=(8, 8), detector=(40, 40)).as_lazy()
        s.rechunk(nav_chunks=(4, 4), sig_chunks=(20, 20), inplace=True)
        before = s.data.chunks
        source = _scan_source(s)
        assert s.data.chunks == before, "the live signal's chunking was mutated"
        assert source.chunks[:2] == before[:2], "the nav chunking was reshuffled"
        assert (len(source.chunks[2]), len(source.chunks[3])) == (1, 1), \
            "a block must hold whole patterns"

        eager = ebsd_patterns(nav=(4, 4), detector=(40, 40))
        assert isinstance(_scan_source(eager), np.ndarray)

    def test_eager_data_still_gets_a_bounded_chunking(self):
        """An eager scan has no chunks of its own; it must still be given a
        nav chunking, sized by BYTES, so a bigger detector means fewer rows
        rather than the same rows and more memory.

        _nav_block_rows / _lazy_scan are pure bytes/shape math, so a 16x16
        nav grid proves the same three properties a 64x64 one did (which
        cost ~9 s of pattern rendering).  The budget shrinks with it so BOTH
        row counts stay bytes-derived rather than ny-clamped: at 1 MiB the
        40x40 detector gives 10 rows and the 80x80 gives 2."""
        from spyde.actions.ebsd_action import _lazy_scan, _nav_block_rows
        small = ebsd_patterns(nav=(16, 16), detector=(40, 40))
        big = ebsd_patterns(nav=(16, 16), detector=(80, 80))
        budget = 1 << 20
        assert _nav_block_rows(big, budget) < _nav_block_rows(small, budget)
        assert _nav_block_rows(small, 1 << 40) == 16        # never more than ny
        scan = _lazy_scan(small)
        assert len(scan.chunks[2]) == 1 and len(scan.chunks[3]) == 1, \
            "patterns must not be split across chunks"

    def test_patterns_split_across_chunks_are_merged(self):
        """A chunk holding PART of a pattern makes every read useless. EBSD
        readers do not normally split the detector, but if one does the graph
        has to fix it rather than index garbage."""
        from spyde.actions.ebsd_action import _lazy_scan

        s = ebsd_patterns(nav=(8, 8), detector=(40, 40)).as_lazy()
        s.rechunk(nav_chunks=(4, 4), sig_chunks=(20, 20), inplace=True)
        scan = _lazy_scan(s)
        assert len(scan.chunks[2]) == 1 and len(scan.chunks[3]) == 1

    def test_the_lazy_signals_own_chunking_is_left_alone(self):
        """Two things at once, both load-bearing.

        The nav chunking a lazy signal arrived with is KEPT — reshuffling a
        multi-GB array to a theoretical optimum is the mistake CLAUDE.md's
        live-display notes record (419 s against 184 s), and storage alignment
        beats any after-the-fact rechunk.

        And the signal itself is not repointed: the navigator reads through
        the same array, so preparing the compute must not mutate it.
        """
        from spyde.actions.ebsd_action import _lazy_scan

        s = ebsd_patterns(nav=(8, 8), detector=(40, 40)).as_lazy()
        s.rechunk(nav_chunks=(4, 4), sig_chunks=(20, 20), inplace=True)
        before = s.data.chunks

        scan = _lazy_scan(s)
        assert s.data.chunks == before, "the live signal's chunking was mutated"
        assert scan.chunks[:2] == before[:2], "the nav chunking was reshuffled"


class TestBlockwiseIndexing:
    """The run indexes the scan block by block (``_index_blocks``): the map
    fills in as blocks finish, a stop keeps what is done, and the answer is
    the one a single whole-scan pass gives."""

    PATTERN = 40 * 40

    @staticmethod
    def _whole_scan(wiz, data, *, keep, refine, steps):
        """The reference: the whole scan through de_ebsd in ONE call per
        stage — what indexing a scan that fits in one block always did."""
        from de_ebsd.pipeline.ebsd import average_dot_product_map
        from de_ebsd.pipeline.ebsd.indexing import dictionary_index
        from de_ebsd.pipeline.ebsd.refine import refine_orientations

        ny, nx = data.shape[:2]
        corrected = wiz.correct(np.asarray(data, np.float32))
        found = dictionary_index(corrected, wiz.indexer, keep=keep)
        euler = wiz.euler[found.best].reshape(ny, nx, 3)
        score = found.best_score.reshape(ny, nx)
        if refine:
            refined = refine_orientations(
                corrected, euler, detector=wiz.detector, pc=wiz.pc,
                reflectors=wiz.reflectors, background_sigma=wiz.sim_sigma,
                steps=steps, **wiz.geometry)
            euler = refined.euler_map((ny, nx))
            score = refined.score.reshape(ny, nx)
        return {"euler": euler, "score": score,
                "indices": found.indices.reshape(ny, nx, keep),
                "adp": average_dot_product_map(corrected)}

    def _blockwise(self, wiz, source, chunks, patterns_per_block, **kw):
        from spyde.actions.ebsd_action import _block_plan, _index_blocks
        blocks = _block_plan(chunks, self.PATTERN,
                             patterns_per_block * self.PATTERN * 4)
        return blocks, _index_blocks(source, blocks, wiz, stopped=[False], **kw)

    def test_the_plan_tiles_the_scan_inside_the_stored_chunks(self):
        from spyde.actions.ebsd_action import _block_plan

        chunks = ((5, 3), (4, 4, 1))
        for most in (1, 3, 4, 7, 100):
            blocks = _block_plan(chunks, 10, most * 40)
            cover = np.zeros((8, 9), int)
            for ys, xs in blocks:
                cover[ys, xs] += 1
                assert (ys.stop - ys.start) * (xs.stop - xs.start) <= most
                # inside ONE stored chunk: never across a stored boundary
                assert not (ys.start < 5 < ys.stop)
                assert not any(xs.start < edge < xs.stop for edge in (4, 8))
            assert (cover == 1).all(), f"budget {most}: not an exact tiling"
        # An eager scan (one stored chunk) goes in full-width bands.
        assert {xs for _ys, xs in _block_plan(((8,), (9,)), 10, 20 * 40)} == \
            {slice(0, 9)}

    @pytest.mark.parametrize("refine", [False, True])
    def test_blockwise_equals_the_whole_scan(self, ebsd_session, refine):
        """Every stage is per pattern but the ADP map, which the edge stitching
        has to get right across every kind of block boundary."""
        import dask.array as da

        _s, _p, _t, wiz = _build(ebsd_session)
        data = np.asarray(ebsd_session["signal"].data)
        keep, steps = 3, 8
        want = self._whole_scan(wiz, data, keep=keep, refine=refine, steps=steps)
        layouts = [
            (data, ((8,), (8,)), 64),                       # one block
            (data, ((8,), (8,)), 10),                       # one-row bands
            (da.from_array(data, chunks=(3, 5, -1, -1)),    # ragged stored
             ((3, 3, 2), (5, 3)), 4),                       # chunks, split
        ]
        for source, chunks, per_block in layouts:
            blocks, got = self._blockwise(wiz, source, chunks, per_block,
                                          keep=keep, refine=refine, steps=steps)
            where = f"{len(blocks)} blocks of <= {per_block}"
            assert got.complete, where
            np.testing.assert_array_equal(got.indices, want["indices"], err_msg=where)
            np.testing.assert_allclose(got.euler, want["euler"], atol=1e-5,
                                       err_msg=where)
            np.testing.assert_allclose(got.score, want["score"], atol=1e-5,
                                       err_msg=where)
            np.testing.assert_allclose(got.adp, want["adp"], atol=1e-5,
                                       err_msg=f"ADP seams, {where}")

    def test_the_map_fills_in_block_by_block(self, ebsd_session, monkeypatch):
        import spyde.actions.ebsd_action as ebsd_mod

        monkeypatch.setattr(ebsd_mod, "BLOCK_BYTES", 16 * self.PATTERN * 4)
        painted = []
        paint = ebsd_mod._ProgressivePainter.paint

        def _paint(self, euler, nav_slice):
            painted.append(nav_slice)
            return paint(self, euler, nav_slice)

        monkeypatch.setattr(ebsd_mod._ProgressivePainter, "paint", _paint)
        session, plot, tree, _wiz = _build(ebsd_session)
        ebsd_run(session, plot, {"keep": 2, "refine": False})
        assert _wait(lambda: getattr(tree, "orientation_map", None) is not None,
                     timeout=180)
        assert len(painted) == 4, painted               # 64 positions, 16 a block
        progress = [m for m in ebsd_session["messages"]
                    if m.get("type") == "progress"
                    and m.get("label") == "EBSD indexing"]
        assert [m["done"] for m in progress] == [16, 32, 48, 64]
        assert all(m["total"] == 64 for m in progress)

    def test_a_refined_block_is_shown_indexed_then_batch_by_batch(
            self, ebsd_session, monkeypatch):
        """Refinement is the slow stage, so a block's dictionary answer is
        painted the moment it exists and repainted as each refinement batch
        lands."""
        import spyde.actions.ebsd_action as ebsd_mod

        _s, _p, _t, wiz = _build(ebsd_session)
        bands = len(wiz.reflectors.normals)
        monkeypatch.setattr(ebsd_mod, "_REFINE_ELEMENTS", 16 * self.PATTERN * bands)
        data = np.asarray(ebsd_session["signal"].data)
        blocks = ebsd_mod._block_plan(((8,), (8,)), self.PATTERN,
                                      32 * self.PATTERN * 4)
        shown = []
        ebsd_mod._index_blocks(data, blocks, wiz, keep=1, refine=True, steps=4,
                               stopped=[False],
                               on_block=lambda sl, eul: shown.append(sl))
        # Two blocks of 32, refined 16 at a time: indexed, batch, batch.
        assert shown == [blocks[0]] * 3 + [blocks[1]] * 3

    def test_a_stop_keeps_the_finished_blocks(self, ebsd_session, monkeypatch):
        from de_ebsd.pipeline.ebsd import indexing
        from spyde.actions.ebsd_action import _block_plan, _index_blocks

        _s, _p, _t, wiz = _build(ebsd_session)
        data = np.asarray(ebsd_session["signal"].data)
        want = self._whole_scan(wiz, data, keep=1, refine=False, steps=0)
        calls = []
        real = indexing.dictionary_index

        def _counting(*a, **k):
            calls.append(1)
            return real(*a, **k)

        monkeypatch.setattr(indexing, "dictionary_index", _counting)
        blocks = _block_plan(((8,), (8,)), self.PATTERN, 16 * self.PATTERN * 4)
        stopped = [False]

        def _stop_after_two(nav_slice, euler):
            if nav_slice == blocks[1]:
                stopped[0] = True

        fill = _index_blocks(data, blocks, wiz, keep=1, refine=False, steps=0,
                             stopped=stopped, on_block=_stop_after_two)
        assert len(calls) == 2, "indexing went on after the stop"
        assert not fill.complete and fill.adp is None
        assert fill.done[:4].all() and not fill.done[4:].any()
        np.testing.assert_allclose(fill.euler[:4], want["euler"][:4], atol=1e-6)

    def test_a_stop_during_refinement_drops_only_the_block_in_hand(
            self, ebsd_session, monkeypatch):
        """The stop lands INSIDE a refinement (through its yield hook), not
        only between blocks: a refinement is the one stage long enough for a
        between-blocks check to read as ignoring the stop."""
        from de_ebsd.pipeline.ebsd import refine as refine_mod
        from spyde.actions.ebsd_action import _block_plan, _index_blocks

        _s, _p, _t, wiz = _build(ebsd_session)
        data = np.asarray(ebsd_session["signal"].data)
        blocks = _block_plan(((8,), (8,)), self.PATTERN, 32 * self.PATTERN * 4)
        stopped, shown = [False], []
        real = refine_mod.refine_orientations

        def _endless_for_the_second_block(*a, **k):
            if len(shown) >= 3:
                k["steps"] = 1_000_000     # only the yield hook can end it
                threading.Timer(0.5, stopped.__setitem__, (0, True)).start()
            return real(*a, **k)

        monkeypatch.setattr(refine_mod, "refine_orientations",
                            _endless_for_the_second_block)
        start = time.time()
        fill = _index_blocks(data, blocks, wiz, keep=1, refine=True, steps=4,
                             stopped=stopped,
                             on_block=lambda sl, eul: shown.append(sl))
        elapsed = time.time() - start
        assert fill.done[:4].all() and not fill.done[4:].any()
        assert len(shown) == 3, "the block in hand was reported as done"
        assert elapsed < 60, f"the stop took {elapsed:.0f} s to land"

    def test_closing_the_source_keeps_the_partial_map(self, ebsd_session,
                                                      monkeypatch):
        """A stop from the source window leaves the result window holding the
        finished positions; the scan does not get a half orientation map."""
        import spyde.actions.ebsd_action as ebsd_mod

        monkeypatch.setattr(ebsd_mod, "BLOCK_BYTES", 16 * self.PATTERN * 4)
        session, plot, tree, wiz = _build(ebsd_session)
        paint = ebsd_mod._ProgressivePainter.paint

        def _paint_then_stop(self, euler, nav_slice):
            paint(self, euler, nav_slice)
            for flag in list(tree._cancel_flags):
                flag[0] = True

        monkeypatch.setattr(ebsd_mod._ProgressivePainter, "paint", _paint_then_stop)
        before = list(session.signal_trees)
        ebsd_run(session, plot, {"keep": 1, "refine": False})
        assert _wait(lambda: any("kept 16 of 64" in str(m.get("text", ""))
                                 for m in ebsd_session["messages"]), timeout=120)
        result = [t for t in session.signal_trees if t not in before][-1]
        om = result.orientation_map
        assert om.params["complete"] is False and om.nav_shape == (8, 8)
        assert getattr(tree, "orientation_map", None) is None


class TestWiring:
    def test_the_schema_is_registered_and_matches_the_defaults(self):
        """One source of truth for every host — a schema default that drifts
        from the handler default means the caret sends one thing and a
        notebook another."""
        from spyde.actions.registry import wizard_parameters
        schema = wizard_parameters("ebsd")
        assert schema, "the ebsd wizard has no registered schema"
        for key, spec in schema.items():
            if key in DEFAULTS:
                assert spec["default"] == DEFAULTS[key], \
                    f"{key}: schema default {spec['default']!r} != handler " \
                    f"default {DEFAULTS[key]!r}"

    def test_every_stage_resolves(self):
        from spyde.actions.registry import resolve_staged
        for name in ("ebsd_build_dictionary", "ebsd_refine", "ebsd_run"):
            assert callable(resolve_staged(name)), f"{name} is not registered"

    def test_the_toolbar_entry_is_gated_on_the_ebsd_signal_type(self):
        """Both filter paths apply the same gates in two places; a gate added
        to one alone renders a button that never dispatches, or vice versa."""
        import spyde
        meta = None
        for group in spyde.TOOLBAR_ACTIONS.values():
            if isinstance(group, dict) and "EBSD Indexing" in group:
                meta = group["EBSD Indexing"]
        assert meta is not None, "EBSD Indexing is not in toolbars.yaml"
        assert meta["signal_types"] == ["EBSD"]
        assert meta["function"].endswith("ebsd_action.ebsd_indexing")

    def test_the_overlay_toggle_reaches_the_wizard(self, ebsd_session):
        """The caret shows/hides the overlay through Session._set_overlay,
        which resolves it by ACTION NAME — a name mismatch silently no-ops."""
        session, plot, _t, wiz = _build(ebsd_session)
        session._set_overlay(plot, "EBSD Indexing", False)
        assert wiz.overlay.visible is False
        session._set_overlay(plot, "EBSD Indexing", True)
        assert wiz.overlay.visible is True
