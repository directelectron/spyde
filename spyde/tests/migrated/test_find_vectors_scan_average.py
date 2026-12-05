"""Find Vectors' 3 x 3 scan average: each pattern averaged with its 8 scan
neighbors before detection (``find_vectors.chunk.average_scan_neighbors``).

The batch averages each ghost-padded chunk and trims the ring afterwards, and
the live preview averages the window around the crosshair. Both must equal one
3 x 3 average over the whole scan, so the vectors carry no chunk seams and the
preview shows what Compute will find.
"""
from __future__ import annotations

import numpy as np
import dask.array as da
import hyperspy.api as hs
from scipy.ndimage import uniform_filter

from spyde.actions.find_vectors.chunk import average_scan_neighbors, trim_ghost
from spyde.actions.vector_overlay import _blurred_centre_frame, _preview_depth


def _scan(shape=(9, 11, 6, 7), seed=0):
    return np.random.default_rng(seed).random(shape).astype(np.float32)


def _whole_scan_average(data, nav_dim=2):
    window = (1,) * (nav_dim - 2) + (3, 3) + (1,) * (data.ndim - nav_dim)
    return uniform_filter(data, size=window, mode="nearest")


class TestScanAverage:
    def test_chunked_average_equals_one_whole_scan_average(self):
        """Averaged chunk by chunk with a one-position ghost ring, the way the
        batch runs it, the result has no seams and the scan edges repeat the
        edge pattern."""
        data = _scan()
        chunked = da.from_array(data, chunks=(4, 3, -1, -1))
        averaged = da.map_overlap(
            lambda block: trim_ghost(average_scan_neighbors(block, 2), 1, 2),
            chunked, depth={0: 1, 1: 1, 2: 0, 3: 0}, boundary="reflect",
            trim=False, dtype=np.float32).compute()
        np.testing.assert_allclose(averaged, _whole_scan_average(data), rtol=1e-6)

    def test_a_stack_is_not_averaged_across_its_time_axis(self):
        data = _scan((3, 5, 6, 4, 4))
        averaged = average_scan_neighbors(data, nav_dim=3)
        for t in range(3):
            np.testing.assert_allclose(averaged[t], _whole_scan_average(data[t]), rtol=1e-6)

    def test_the_preview_frame_is_the_batch_frame(self):
        """The preview gets the window around the crosshair, clipped at the
        scan edges; its centre frame must equal the batch's averaged frame,
        corners included."""
        data = _scan()
        expected = _whole_scan_average(data)
        ny, nx = data.shape[:2]
        for iy, ix in ((0, 0), (0, 5), (4, 5), (ny - 1, nx - 1)):
            y0, x0 = max(iy - 1, 0), max(ix - 1, 0)
            window = data[y0:iy + 2, x0:ix + 2]
            frame = _blurred_centre_frame(window, (iy - y0, ix - x0), 0.0, scan_average=True)
            np.testing.assert_allclose(frame, expected[iy, ix], rtol=1e-6)

    def test_the_preview_reads_a_neighbourhood_only_when_averaging(self):
        signal = hs.signals.Signal2D(_scan())
        assert _preview_depth(signal, 0.0) == 0
        assert _preview_depth(signal, 0.0, scan_average=True) == 1
        assert _preview_depth(signal, 1.0, scan_average=True) == 3     # the blur's wider ring wins

    def test_the_neural_method_keeps_it(self):
        """The Gaussian nav blur is forced off for the neural detector; the
        scan average is not."""
        from spyde.actions.find_vectors_action import _coerce
        assert _coerce({})["scan_average"] is False
        coerced = _coerce({"method": "neural", "sigma": 2.0, "scan_average": True})
        assert coerced["sigma"] == 0.0
        assert coerced["scan_average"] is True


class TestBatchAppliesIt:
    def test_a_lone_disk_reaches_its_eight_neighbors(self, monkeypatch):
        """One pattern holds a disk and the rest are empty. Without the average
        only that position finds it; with it the 8 neighbors see a ninth of the
        disk, which a normalised correlation still finds."""
        import spyde.actions.find_vectors.chunk as chunk
        from spyde.actions.find_vectors import _do_compute_vectors
        from spyde.actions.find_vectors_action import _coerce

        monkeypatch.setattr(chunk, "_gpu_task_allowed", lambda: False)
        data = np.full((7, 7, 32, 32), 1.0, dtype=np.float32)
        yy, xx = np.mgrid[0:32, 0:32]
        data[3, 3] += 100.0 * ((yy - 16) ** 2 + (xx - 16) ** 2 <= 16)
        signal = hs.signals.Signal2D(data)

        def positions_with_vectors(scan_average):
            params = _coerce({"method": "nxcorr", "sigma": 0.0, "kernel_radius": 4,
                              "threshold": 0.5, "min_distance": 4, "subpixel": True,
                              "scan_average": scan_average})
            vectors = _do_compute_vectors(signal, params)
            return {tuple(int(v) for v in p) for p in np.argwhere(np.asarray(vectors.count_map()) > 0)}

        assert positions_with_vectors(False) == {(3, 3)}
        assert positions_with_vectors(True) == {(y, x) for y in (2, 3, 4) for x in (2, 3, 4)}


class TestTuningWidensThePreview:
    def test_turning_it_on_while_tuning_reads_the_neighbours(self):
        from spyde.actions.find_vectors_action import fv_open, fv_close
        from spyde.actions.vector_overlay import tune_find_vectors_preview, overlay_static
        from spyde.tests.migrated._async import quiesce, why_busy, wait_until
        from spyde.tests.migrated.conftest import make_session, close_session

        params = {"method": "dog", "sigma": 0.0, "kernel_radius": 3,
                  "threshold": 8.0, "min_distance": 3, "subpixel": False}
        session = make_session()
        try:
            session._add_signal(hs.signals.Signal2D(_scan((5, 5, 24, 24))).as_lazy(),
                                source_path=None)
            assert quiesce(session), why_busy(session)
            plot = next(p for p in session._plots if not p.is_navigator and p.plot_state is not None)
            tree = plot.signal_tree
            fv_open(session, plot, dict(params))
            assert wait_until(lambda: getattr(tree, "_fv_preview", None) is not None, 30)
            node = tree._fv_preview
            assert node.signal._map_recipe.depth == 0

            tune_find_vectors_preview(tree, node, dict(params, scan_average=True))
            assert node.signal._map_recipe.depth == 1
            assert overlay_static(node)["scan_average"] is True

            tune_find_vectors_preview(tree, node, dict(params))
            assert node.signal._map_recipe.depth == 0
            fv_close(session, plot, {})
        finally:
            close_session(session)


class TestALineOfPatterns:
    def test_the_preview_shows_the_frame_unaveraged(self):
        """The average is over a scan's two axes: on a line of patterns the
        preview shows the frame itself rather than failing."""
        window = _scan((5, 6, 7))
        frame = _blurred_centre_frame(window, (2,), 0.0, scan_average=True)
        np.testing.assert_array_equal(frame, window[2])
