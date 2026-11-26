"""The OpenCL kernels of the PF matrix products (pf_kernels.cl), bound by name."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import pyopencl as cl


@dataclass(frozen=True)
class Kernels:
    """The kernels of pf_kernels.cl (attribute = kernel name)."""
    SCALE_PF_BY_INTENSITY_INPLACE: cl.Kernel
    pf_count_rows_fwd: cl.Kernel
    pf_fill_rows_fwd: cl.Kernel
    pf_count_rows_adj: cl.Kernel
    pf_fill_rows_adj: cl.Kernel
    spmm_pf_forward_c: cl.Kernel
    spmm_pf_adjoint_c: cl.Kernel


def build_pf_kernels(ctx: cl.Context, *, spmm_ty: int = 24) -> Kernels:
    """Build pf_kernels.cl and bind its kernels."""
    src = Path(__file__).with_name("pf_kernels.cl").read_text()
    prg = cl.Program(ctx, src).build(options=[f"-DSPMM_TY={spmm_ty}"])
    return Kernels(**{f.name: getattr(prg, f.name) for f in fields(Kernels)})
