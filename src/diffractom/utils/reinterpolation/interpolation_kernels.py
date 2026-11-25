"""The OpenCL kernel of the S² / SO(3) interpolation (interpolation_kernels.cl)."""
from dataclasses import dataclass
from pathlib import Path

import pyopencl as cl


@dataclass(frozen=True)
class Kernels:
    """OpenCL kernels used for S²/SO(3) interpolation."""
    smooth_reinterpolate: cl.Kernel


def build_all_opencl(ctx: cl.Context, *, ts: int = 256):
    """Build interpolation_kernels.cl: (program, Kernels)."""
    prg = cl.Program(ctx, Path(__file__).with_name("interpolation_kernels.cl").read_text()).build(
        options=[f"-DTS={ts}"])
    return prg, Kernels(smooth_reinterpolate=prg.smooth_reinterpolate)
