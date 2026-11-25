from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray
from scipy.spatial.transform import Rotation

from .interpolation_kernels import Kernels, build_all_opencl
from .gpu_build import so3_csr_gpu
from .neighbors import KDTREE_MIN_K, so3_csr, sort_rows

def _round_up(n: int, block: int) -> int:
    return ((n + block - 1) // block) * block

@dataclass
class SO3InterpolationKernel:
    """
    GPU-resident sparse interpolation kernel.

    The interpolation matrix is represented in CSR format:

        f_interp[m] = sum_k G[m, k] * f[k]

    where G is stored by (row_ptr, col_indices, weights).
    """

    row_ptr: clarray.Array
    col_indices: clarray.Array
    weights: clarray.Array

    K: int
    M: int
    nnz: int

    sigma_interp: float
    cutoff_sigma: float

    kernels: Kernels
    context: cl.Context
    ts: int


def build_so3_interpolation_kernel(
    queue: cl.CommandQueue,
    grid_mats: np.ndarray,
    eval_mats: np.ndarray,
    symmetry_ops: np.ndarray,
    sigma_interp: float,
    cutoff_sigma: float = 3.0,
    ts: int = 256,
    verbose: int = 0,
    chunk_size: int = 20_000,
    method: str = "auto",
) -> SO3InterpolationKernel:
    """The interpolation from the K orientations grid_mats (K, 3, 3) to the M orientations eval_mats (M, 3, 3):
    G[m, k] = exp(-angle^2 / (2 sigma_interp^2)), angle the misorientation of eval m and grid k under the crystal
    symmetry symmetry_ops (Ns, 3, 3), zero beyond cutoff_sigma * sigma_interp. Built on the host with a KD-tree
    (neighbors.so3_csr; chunk_size evaluation orientations at a time) or on the GPU, stored on the GPU as CSR (rows sorted).
    method: "gpu" (every pair tested on the GPU, gpu_build.py; fast up to ~1e5 orientations), "kdtree" (neighbors
    on the host) or "auto" (the KD-tree above KDTREE_MIN_K grid orientations). Both give the same matrix to float32
    rounding. ts: the work-group size of interpolate_so3."""
    if sigma_interp <= 0:
        raise ValueError("sigma_interp must be positive.")
    if cutoff_sigma <= 0:
        raise ValueError("cutoff_sigma must be positive.")
    if ts <= 0 or chunk_size <= 0:
        raise ValueError("ts and chunk_size must be positive.")
    quat = lambda m, name: Rotation.from_matrix(_check_mats(m, name)).as_quat()
    g, e, s = quat(grid_mats, "grid_mats"), quat(eval_mats, "eval_mats"), quat(symmetry_ops, "symmetry_ops")
    K, M = len(g), len(e)
    if _use_kdtree(method, K):
        row_ptr, cols, vals = so3_csr(g, e, s, float(sigma_interp), float(cutoff_sigma), chunk=chunk_size)
    else:
        rp, ci, w, _, _ = so3_csr_gpu(queue, np.asarray(grid_mats), np.asarray(eval_mats), np.asarray(symmetry_ops),
                                      sigma_interp, cutoff_sigma=cutoff_sigma, ts=ts)
        row_ptr, cols, vals = sort_rows(rp, ci, w)
    _, kernels = build_all_opencl(queue.context, ts=ts)
    if verbose:
        print(f"SO(3) interpolation: K = {K}, M = {M}, Ns = {len(s)}, nnz = {len(cols)} "
              f"({len(cols) / max(M, 1):.1f} per evaluation orientation)")
    return SO3InterpolationKernel(
        row_ptr=clarray.to_device(queue, row_ptr),
        col_indices=clarray.to_device(queue, cols if len(cols) else np.zeros(1, np.int32)),
        weights=clarray.to_device(queue, vals if len(vals) else np.zeros(1, np.float32)),
        K=K, M=M, nnz=len(cols), sigma_interp=sigma_interp, cutoff_sigma=cutoff_sigma, kernels=kernels,
        context=queue.context, ts=ts)


def _use_kdtree(method, K):
    if method not in ("auto", "gpu", "kdtree"):
        raise ValueError(f"method must be 'auto', 'gpu' or 'kdtree', not {method!r}")
    return method == "kdtree" or (method == "auto" and K > KDTREE_MIN_K)


def _check_mats(m, name):
    m = np.asarray(m, dtype=np.float64)
    if m.ndim != 3 or m.shape[1:] != (3, 3) or len(m) == 0:
        raise ValueError(f"{name} must have shape (N, 3, 3) with N > 0, not {m.shape}")
    return m


def interpolate_so3(
    coeffs_interp: clarray.Array,
    coeffs: clarray.Array,
    interpolation_kernel: SO3InterpolationKernel,
    queue: cl.CommandQueue,
) -> None:
    """
    Apply a precomputed GPU interpolation kernel.

    Parameters
    ----------
    coeffs_interp
        Preallocated GPU output array.

        Its shape must be:

            coeffs.shape[:-1] + (_round_up(M, ts),)

    coeffs
        GPU coefficient array.

        Its final dimension must have size K.

        Examples:

            (K,)
            (N, K)
            (Nx, Ny, K)
            (Nz, Nx, Ny, K)

    interpolation_kernel
        SO3InterpolationKernel returned by
        build_interpolation_kernel().

    queue
        OpenCL command queue used for the interpolation.

    Returns
    -------
    None
        coeffs_interp is overwritten in-place.
    """

    if not isinstance(coeffs, clarray.Array):
        raise TypeError("coeffs must be a pyopencl.array.Array.")

    if not isinstance(coeffs_interp, clarray.Array):
        raise TypeError(
            "coeffs_interp must be a pyopencl.array.Array."
        )

    if coeffs.dtype != np.dtype(np.float32):
        raise TypeError("coeffs must have dtype float32.")

    if coeffs_interp.dtype != np.dtype(np.float32):
        raise TypeError(
            "coeffs_interp must have dtype float32."
        )

    if coeffs.ndim < 1:
        raise ValueError("coeffs must have at least one dimension.")

    if coeffs.shape[-1] != interpolation_kernel.K:
        raise ValueError(
            f"coeffs has final dimension {coeffs.shape[-1]}, "
            f"but interpolation kernel expects K="
            f"{interpolation_kernel.K}."
        )

    expected_shape = (
        *coeffs.shape[:-1],
        interpolation_kernel.M,
    )

    if coeffs_interp.shape != expected_shape:
        raise ValueError(
            f"coeffs_interp has shape {coeffs_interp.shape}, "
            f"but expected {expected_shape}."
        )

    if not coeffs.flags.c_contiguous:
        raise ValueError(
            "coeffs must be C-contiguous."
        )

    if not coeffs_interp.flags.c_contiguous:
        raise ValueError(
            "coeffs_interp must be C-contiguous."
        )

    if coeffs.context != interpolation_kernel.context:
        raise ValueError(
            "coeffs is not in the same OpenCL context as "
            "the interpolation kernel."
        )

    if coeffs_interp.context != interpolation_kernel.context:
        raise ValueError(
            "coeffs_interp is not in the same OpenCL context as "
            "the interpolation kernel."
        )

    # The arrays should normally be associated with the supplied queue.
    if coeffs.queue.int_ptr != queue.int_ptr:
        raise ValueError(
            "coeffs must be associated with the supplied queue."
        )

    if coeffs_interp.queue.int_ptr != queue.int_ptr:
        raise ValueError(
            "coeffs_interp must be associated with the supplied queue."
        )

    # ------------------------------------------------------------
    # Flatten all spatial dimensions into N.
    #
    # (K,)              -> N = 1
    # (N, K)            -> N = N
    # (Nx, Ny, K)       -> N = Nx * Ny
    # (Nz, Nx, Ny, K)   -> N = Nz * Nx * Ny
    # ------------------------------------------------------------

    N = int(np.prod(coeffs.shape[:-1], dtype=np.int64))
    M = interpolation_kernel.M
    K = interpolation_kernel.K

    total = N * M

    if total > np.iinfo(np.int32).max:
        raise ValueError(
            "N * M is too large for the current OpenCL kernel "
            "indexing (int32)."
        )

    interpolation_kernel.kernels.smooth_reinterpolate(
        queue,
        (_round_up(total, interpolation_kernel.ts),),
        (interpolation_kernel.ts,),
        coeffs.data,
        interpolation_kernel.row_ptr.data,
        interpolation_kernel.col_indices.data,
        interpolation_kernel.weights.data,
        coeffs_interp.data,
        np.int32(N),
        np.int32(K),
        np.int32(M),
    )