import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from dataclasses import dataclass

from .interpolation_kernels import Kernels, build_all_opencl
from .gpu_build import s2_csr_gpu
from .neighbors import s2_csr, sort_rows


def _round_up(n: int, block: int) -> int:
    return ((n + block - 1) // block) * block


def project_rotations_to_s2(
    rotations: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """
    Project rotations onto S² using a fixed sample-space direction.

    Parameters
    ----------
    rotations
        Rotation matrices with shape (K, 3, 3), mapping
        crystal coordinates -> sample coordinates.

    direction
        Sample-space direction with shape (3,).

    Returns
    -------
    poles
        Unit vectors on S² with shape (K, 3).

        For each rotation R,

            pole = R.T @ direction
    """

    rotations = np.asarray(
        rotations,
        dtype=np.float64,
    )

    direction = np.asarray(
        direction,
        dtype=np.float64,
    )

    if (
        rotations.ndim != 3
        or rotations.shape[1:] != (3, 3)
    ):
        raise ValueError(
            "rotations must have shape (K, 3, 3)."
        )

    if direction.shape != (3,):
        raise ValueError(
            "direction must have shape (3,)."
        )

    norm = np.linalg.norm(direction)

    if norm == 0:
        raise ValueError(
            "direction must be non-zero."
        )

    direction = direction / norm

    poles = np.einsum(
        "nji,j->ni",
        rotations,
        direction,
    )

    poles /= np.linalg.norm(
        poles,
        axis=1,
        keepdims=True,
    )

    return np.ascontiguousarray(
        poles,
        dtype=np.float32,
    )




@dataclass
class S2InterpolationKernel:
    """
    GPU-resident sparse interpolation kernel on S².

    The interpolation matrix is represented in CSR format:

        f_interp[m] = sum_k G[m, k] * f[k]

    where G is stored by

        row_ptr
        col_indices
        weights

    and the S² distance is antipodal:

        d(p, q) = arccos(|p dot q|)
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


def build_s2_interpolation_kernel(
    queue: cl.CommandQueue,
    grid_poles: np.ndarray,
    eval_poles: np.ndarray,
    sigma_interp: float,
    cutoff_sigma: float = 3.0,
    ts: int = 256,
    verbose: int = 0,
    chunk_size: int = 200_000,
    method: str = "auto",
) -> S2InterpolationKernel:
    """The interpolation on S² (axial: p and -p are the same pole) from grid_poles (K, 3) to eval_poles (M, 3):
    G[m, k] = exp(-d^2 / (2 sigma_interp^2)), d = arccos|p_m . q_k| (radians), zero beyond
    min(cutoff_sigma * sigma_interp, pi / 2). Built on the host with a KD-tree (neighbors.s2_csr), stored on the GPU
    as CSR (rows sorted). method: "gpu", "kdtree" or "auto", as build_so3_interpolation_kernel.
    ts: the work-group size of interpolate_s2."""
    if sigma_interp <= 0:
        raise ValueError("sigma_interp must be positive.")
    if cutoff_sigma <= 0:
        raise ValueError("cutoff_sigma must be positive.")
    if ts <= 0 or chunk_size <= 0:
        raise ValueError("ts and chunk_size must be positive.")
    poles = []
    for P, name in ((grid_poles, "grid_poles"), (eval_poles, "eval_poles")):
        P = np.asarray(P, dtype=np.float64)
        if P.ndim != 2 or P.shape[1] != 3 or len(P) == 0:
            raise ValueError(f"{name} must have shape (N, 3) with N > 0, not {P.shape}")
        n = np.linalg.norm(P, axis=1, keepdims=True)
        if np.any(n == 0):
            raise ValueError(f"{name} contains a zero vector.")
        poles.append(P / n)
    K, M = len(poles[0]), len(poles[1])
    from .so3 import _use_kdtree
    if _use_kdtree(method, K):
        row_ptr, cols, vals = s2_csr(poles[0], poles[1], float(sigma_interp), float(cutoff_sigma), chunk=chunk_size)
    else:
        rp, ci, w, _, _ = s2_csr_gpu(queue, poles[0], poles[1], sigma_interp, cutoff_sigma=cutoff_sigma, ts=ts)
        row_ptr, cols, vals = sort_rows(rp, ci, w)
    _, kernels = build_all_opencl(queue.context, ts=ts)
    if verbose:
        print(f"S2 interpolation: K = {K}, M = {M}, nnz = {len(cols)} ({len(cols) / max(M, 1):.1f} per pole)")
    return S2InterpolationKernel(
        row_ptr=clarray.to_device(queue, row_ptr),
        col_indices=clarray.to_device(queue, cols if len(cols) else np.zeros(1, np.int32)),
        weights=clarray.to_device(queue, vals if len(vals) else np.zeros(1, np.float32)),
        K=K, M=M, nnz=len(cols), sigma_interp=sigma_interp, cutoff_sigma=cutoff_sigma, kernels=kernels,
        context=queue.context, ts=ts)


def interpolate_s2(
    values_interp: clarray.Array,
    values: clarray.Array,
    interpolation_kernel: S2InterpolationKernel,
    queue: cl.CommandQueue,
) -> None:
    """
    Apply a GPU-resident sparse S² interpolation kernel.

    Parameters
    ----------
    values_interp
        Preallocated GPU output array with shape

            (*values.shape[:-1], M)

        where M is the number of evaluation poles.

    values
        GPU input array with shape

            (..., K)

        where K is the number of source poles.

        The array must be C-contiguous.

    interpolation_kernel
        Sparse S² interpolation kernel.

    queue
        OpenCL command queue.
    """

    if values.dtype != np.float32:
        raise TypeError(
            "values must have dtype float32."
        )

    if values_interp.dtype != np.float32:
        raise TypeError(
            "values_interp must have dtype float32."
        )

    if values.ndim < 1:
        raise ValueError(
            "values must have at least one dimension."
        )

    if values.shape[-1] != interpolation_kernel.K:
        raise ValueError(
            f"Expected values.shape[-1] == "
            f"{interpolation_kernel.K}, "
            f"got {values.shape[-1]}."
        )

    expected_shape = (
        *values.shape[:-1],
        interpolation_kernel.M,
    )

    if values_interp.shape != expected_shape:
        raise ValueError(
            f"values_interp must have shape "
            f"{expected_shape}, "
            f"got {values_interp.shape}."
        )

    # The OpenCL kernel treats the leading dimensions as one
    # flattened dimension:
    #
    #     values.shape = (..., K)
    #                    -> (N, K)
    #
    # where N = product(values.shape[:-1]).
    #
    # Therefore the underlying data must be C-contiguous.
    if not values.flags.c_contiguous:
        raise ValueError(
            "values must be C-contiguous."
        )

    if not values_interp.flags.c_contiguous:
        raise ValueError(
            "values_interp must be C-contiguous."
        )

    N = int(
        np.prod(
            values.shape[:-1],
            dtype=np.int64,
        )
    )

    K = interpolation_kernel.K
    M = interpolation_kernel.M

    total = N * M

    if total > np.iinfo(np.int32).max:
        raise ValueError(
            "N*M exceeds INT32_MAX. "
            "smooth_reinterpolate currently uses "
            "32-bit indexing."
        )

    interpolation_kernel.kernels.smooth_reinterpolate(
        queue,
        (
            _round_up(
                total,
                interpolation_kernel.ts,
            ),
        ),
        (
            interpolation_kernel.ts,
        ),
        values.data,
        interpolation_kernel.row_ptr.data,
        interpolation_kernel.col_indices.data,
        interpolation_kernel.weights.data,
        values_interp.data,
        np.int32(N),
        np.int32(K),
        np.int32(M),
    )