"""
The dual-lane dispatcher's per-lane sizing (``cpu_slots_per_worker``,
``gpu_cap``) and its hand-over of the end of a run to the GPU lane
(``tail_to_gpu``), which orientation mapping uses.

A fake client runs each lane on its own pool: the GPU lane one chunk at a time
and fast, the CPU lane one chunk per worker and slow, as orientation mapping's
lanes behave (the CPU matcher serialises inside a worker process).
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import dask.array as da
import numpy as np

from spyde.compute_dispatch import dispatch_chunks

GPU = ["tcp://gpu:1"]
CPU = ["tcp://cpu:2", "tcp://cpu:3"]
GPU_SECONDS = 0.01
CPU_SECONDS = 0.4


class _Future:
    def __init__(self, inner):
        self._inner = inner

    def result(self):
        return self._inner.result()

    def done(self):
        return self._inner.done()

    def cancel(self):
        self._inner.cancel()

    def release(self):
        pass

    def add_done_callback(self, callback):
        self._inner.add_done_callback(lambda _inner: callback(self))


class _LaneClient:
    """Runs a chunk on the lane its ``workers=`` names, and records it."""

    def __init__(self):
        self.pools = {"gpu": ThreadPoolExecutor(1), "cpu": ThreadPoolExecutor(len(CPU))}
        self.lane_of_chunk = []
        self.last_done = {"gpu": 0.0, "cpu": 0.0}
        self.cpu_in_flight = 0
        self.cpu_in_flight_max = 0
        self._lock = threading.Lock()

    def scheduler_info(self, n_workers=-1):
        return {"workers": {a: {"nthreads": 4, "memory_limit": 0} for a in GPU + CPU}}

    def _run(self, lane, array):
        time.sleep(GPU_SECONDS if lane == "gpu" else CPU_SECONDS)
        out = np.asarray(array.compute())
        with self._lock:
            self.lane_of_chunk.append(lane)
            self.last_done[lane] = time.time()
            if lane == "cpu":
                self.cpu_in_flight -= 1
        return out

    def compute(self, arrays, workers=None, allow_other_workers=True):
        lane = "gpu" if workers == GPU else "cpu"
        if lane == "cpu":
            with self._lock:
                self.cpu_in_flight += len(arrays)
                self.cpu_in_flight_max = max(self.cpu_in_flight_max, self.cpu_in_flight)
        return [_Future(self.pools[lane].submit(self._run, lane, a)) for a in arrays]


def _dispatch(**options):
    source = np.arange(20 * 20 * 2, dtype=np.float32).reshape(20, 20, 1, 2)
    array = da.from_array(source, chunks=(2, 2, 1, 2))       # 100 chunks
    client = _LaneClient()
    started = time.time()
    result = dispatch_chunks(client, array, 2, GPU, CPU, label="test", **options)
    elapsed = time.time() - started
    np.testing.assert_array_equal(result, source)
    return client, elapsed


def test_cpu_window_is_slots_per_worker():
    client, _ = _dispatch(cpu_slots_per_worker=1, gpu_cap=4)
    assert client.cpu_in_flight_max <= len(CPU)


def test_tail_goes_to_the_gpu_lane():
    """Without the rule the CPU lane keeps pulling chunks until the pool is
    empty, so a slow CPU chunk can hold up the end while the GPU lane is idle.
    With it, the CPU lane stops once the GPU would finish the rest sooner, so
    the run ends on the GPU lane: no CPU chunk finishes more than estimate
    jitter after the GPU's last."""
    plain, _ = _dispatch(cpu_slots_per_worker=1, gpu_cap=4)
    tail, _ = _dispatch(cpu_slots_per_worker=1, gpu_cap=4, tail_to_gpu=True)
    assert tail.last_done["cpu"] - tail.last_done["gpu"] < CPU_SECONDS / 2
    assert tail.lane_of_chunk.count("cpu") <= plain.lane_of_chunk.count("cpu")


def test_defaults_unchanged():
    """Callers that pass none of the new options keep the old windows."""
    client, _ = _dispatch()
    assert client.cpu_in_flight_max > len(CPU)
