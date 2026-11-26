"""Power iteration for the Lipschitz constant ||A^T A|| of an operator (the FISTA step)."""
import gc

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray


def estimate_L_power(op, niter: int = 20, seed: int = 0, eps: float = 1e-30, verbose: int = 0) -> float:
    """Estimate L = ||A^T A|| by power iteration with op.direct_cl / op.adjoint_cl (coefficient arrays on the GPU;
    optimization.streaming.estimate_L_power_streamed keeps them in host memory). The solvers need an upper bound:
    pass a margin, e.g. L = 1.1 * estimate_L_power(op)."""
    if niter < 1:
        raise ValueError("niter must be >= 1")
    q = op.queue
    rng = np.random.default_rng(seed)
    dense = getattr(op, "coefficient_layout", "dense") == "dense"
    x = clarray.empty(q, op.coeff_shape, np.float32)
    Ax = clarray.empty(q, op.data_shape, np.float32, order="C")
    z = clarray.empty(q, x.shape, np.float32)
    # the start drawn as (Nx, Ny, K) and stored with the pixel fastest, as before the coefficients became
    # (K, Ny, Nx) C order: the same start, the same estimate
    if dense:
        K, Ny, Nx = op.coeff_shape
        x_host = np.ascontiguousarray(rng.standard_normal((Nx, Ny, K)).astype(np.float32).transpose(2, 1, 0))
    else:
        x_host = rng.standard_normal(op.coeff_shape).astype(np.float32)
    cl.enqueue_copy(q, x.data, x_host)
    q.finish()
    x *= np.float32(1.0 / float(np.sqrt(clarray.vdot(x, x).get()) + eps))
    q.finish()
    L_est = 0.0
    for it in range(niter):
        op.direct_cl(x, Ax)
        op.adjoint_cl(Ax, z)
        q.finish()
        L_est = float(clarray.vdot(x, z).get()) / (float(clarray.vdot(x, x).get()) + eps)
        znorm = float(np.sqrt(clarray.vdot(z, z).get()) + eps)
        z *= np.float32(1.0 / znorm)  # in place: no third coefficient-sized array
        x, z = z, x
        q.finish()
        if verbose:
            print(f"[power {it + 1:02d}] L_est={L_est:.6e}  ||z||={znorm:.6e}")
    for arr in (x, Ax, z):
        if arr.base_data is not None:
            arr.base_data.release()
    del x, Ax, z, x_host
    gc.collect()
    q.finish()
    return float(L_est)
