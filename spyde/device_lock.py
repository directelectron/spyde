"""device_lock.py — THE process-wide accelerator serialisation lock.

Apple-MPS (Metal) crashes when two Python threads submit work to the device at
the same time: a concurrent submission corrupts the command encoder, and the
failure is an **uncatchable native SIGSEGV** that takes the backend down
("Analysis backend stopped"). Observed faulting frames (macOS 26.4, torch 2.13):

    at::native::relu_mps_ -> MetalShaderLibrary::exec_unary_kernel
    at::native::zero_ -> fill_mps_kernel -> [AGXG13GFamilyComputeContext
                                             setComputePipelineState:]

**A lock only works if EVERY participant takes it**, so there is one object for
the whole process: de-ebsd's. Its EBSD indexing, refinement and background
removal run in this process too, and a second lock here would let them and
SpyDE's own torch users (the neural spot detector, the torch peak finders, the
orientation fit) submit at once. This module re-exports that lock rather than
owning one.

Scope: MPS only. On CUDA the driver is thread-safe and concurrent streams are a
deliberate throughput win, so ``accelerator_lock`` is a null context off MPS.
The lock is reentrant: nested acquisitions on one thread are normal here.
"""
from __future__ import annotations

from de_ebsd.pipeline.device_lock import (
    DEVICE_LOCK,
    accelerator_lock,
    is_mps,
    mps_sync,
)

__all__ = ["DEVICE_LOCK", "accelerator_lock", "is_mps", "mps_sync"]
