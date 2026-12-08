"""Power iteration for the Lipschitz constant ||A^T A|| of an operator (the FISTA step)."""
import gc

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray


def estimate_L_power(op, niter: int = 20, seed: int = 0, eps: float = 1e-30, verbose: int = 0,
                     start: str = "normal") -> float:
    """Estimate L = ||A^T A|| by power iteration with op.direct_cl / op.adjoint_cl (coefficient arrays on the GPU;
    optimization.streaming.estimate_L_power_streamed keeps them in host memory). The solvers need an upper bound:
    pass a margin, e.g. L = 1.1 * estimate_L_power(op).
    start: "normal" (a Gaussian random start) or "ones": for operators with nonnegative entries (PF matrices,
    projections) A^T A has a positive leading eigenvector, which a start of ones reaches in a few iterations
    (Al1050 bulk ODF: 3 iterations to 0.1 %, where the Gaussian start was 3x low after 6 and needed 20)."""
    if start not in ("normal", "ones"):
        raise ValueError(f"start: 'normal' or 'ones', not {start!r}")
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
    if start == "ones":
        x_host = np.ones(op.coeff_shape, np.float32)
    elif dense:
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



def lipschitz_bound(op, iterations=0, bracket=False):
    """An upper bound of L = ||A^T A|| for an operator with non-negative entries, from power steps started at the
    all-ones vector (the top eigenvector of the non-negative M = A^T A is non-negative, so this start converges much
    faster than a random one). With v = M^k 1 (k = iterations, normalized), the Collatz-Wielandt bound
    max_j (M v)_j / v_j over v_j > 0 is at least the largest eigenvalue of M; k = 0 is the largest row sum of M,
    max_j (A^T A 1)_j. Each step costs a forward and an adjoint pass; k = 0 needs no coefficient-sized array, k > 0
    two (in host memory for operators that stream their coefficients, else on the GPU).

    bracket=True: returns (bound, [(lower_k, upper_k) for k = 0 .. iterations]), the Rayleigh quotient v^T M v / v^T v
    (a lower bound) and the bound of every step. The native projector is non-negative; the FFT projector has small
    negative values, so the bound is then approximate."""
    from ..utils.arrays import supports_streaming
    if iterations == 0 and not bracket:
        return _row_sum_bound(op)
    steps = []
    if supports_streaming(op):
        from ..optimization.streaming import _chunks, streamer_for
        from concurrent.futures import ThreadPoolExecutor
        st = streamer_for(op)
        npix, kmax = op.Nx * op.Ny, op.K_batch_max
        n = npix * op.K
        v, z = np.empty(n, np.float32), np.empty(n, np.float32)
        Ax = clarray.empty(op.queue, op.data_shape, np.float32)
        cs = _chunks(n, 1 << 24)

        def stats(v, z, c, first):
            zc = z[c[0]:c[1]].astype(np.float64)
            zmax = float(zc.max())
            if first:                                    # v = 1
                return zmax, float(zc.sum()), float(c[1] - c[0]), zmax
            vc = v[c[0]:c[1]].astype(np.float64)
            pos = vc > 0
            return float((zc[pos] / vc[pos]).max(initial=0.0)), float(np.dot(vc, zc)), float(np.dot(vc, vc)), zmax

        scale = None
        with ThreadPoolExecutor(max(1, st.n_threads // 2)) as dpool:
            for k in range(iterations + 1):
                if k == 0:
                    ones = clarray.empty(op.queue, (npix * kmax,), np.float32)
                    ones.fill(1.0)
                    Ax.fill(0.0)
                    for ib in range(len(op.batches)):
                        op._direct_batch(ones, 0, kmax, ib, Ax)
                    op.queue.finish()
                    ones.base_data.release()
                else:
                    st.forward(v, Ax, scale)             # v *= scale on the way
                parts, nxt = [None] * len(cs), [0]

                def ready(m, v=v, z=z, parts=parts, nxt=nxt, first=k == 0):
                    while nxt[0] < len(cs) and cs[nxt[0]][1] <= m:
                        parts[nxt[0]] = dpool.submit(stats, v, z, cs[nxt[0]], first)
                        nxt[0] += 1
                st.adjoint_to_host(Ax, z, on_batch=ready)
                st.finish()
                ready(n)
                r = [p.result() for p in parts]
                upper = max(t[0] for t in r)
                lower = sum(t[1] for t in r) / sum(t[2] for t in r)
                steps.append((lower, upper))
                zmax = max(t[3] for t in r)
                scale = np.float32(1.0 / zmax) if zmax > 0 else np.float32(1.0)
                v, z = z, v
        Ax.base_data.release()
    else:
        from pyopencl.reduction import ReductionKernel
        q = op.queue
        ratio_max = ReductionKernel(q.context, np.float32, neutral="0.0f", reduce_expr="fmax(a, b)",
                                    map_expr="v[i] > 0.0f ? z[i] / v[i] : 0.0f",
                                    arguments="const float *v, const float *z")
        v = clarray.empty(q, op.coeff_shape, np.float32)
        v.fill(1.0)
        z = clarray.empty(q, op.coeff_shape, np.float32)
        Ax = clarray.empty(q, op.data_shape, np.float32)
        for k in range(iterations + 1):
            op.direct_cl(v, Ax)
            op.adjoint_cl(Ax, z)
            upper = float(ratio_max(v, z).get())
            lower = float(clarray.vdot(v, z).get()) / float(clarray.vdot(v, v).get())
            steps.append((lower, upper))
            zmax = float(clarray.max(z).get())
            if zmax > 0:
                z *= np.float32(1.0 / zmax)
            v, z = z, v
        for a in (v, z, Ax):
            a.base_data.release()
    return (steps[-1][1], steps) if bracket else steps[-1][1]


def _row_sum_bound(op):
    """max_j (A^T A 1)_j: lipschitz_bound with iterations = 0."""
    q = op.queue
    from ..utils.arrays import supports_streaming
    if supports_streaming(op):  # batch by batch: ones made on the GPU, the adjoint's maximum per batch
        npix, kmax = op.Nx * op.Ny, op.K_batch_max
        ones = clarray.empty(q, (npix * kmax,), np.float32)
        ones.fill(1.0)
        g = clarray.empty(q, (npix * kmax,), np.float32)
        Ax = clarray.zeros(q, op.data_shape, np.float32)
        for ib in range(len(op.batches)):
            op._direct_batch(ones, 0, kmax, ib, Ax)
        maxima = []
        for ib, b in enumerate(op.batches):
            op._adjoint_batch(Ax, ib, g, 0, kmax)
            maxima.append(clarray.max(g[:npix * b["K_batch"]]))
        m = max(float(v.get()) for v in maxima)
        for a in (ones, g, Ax):
            a.base_data.release()
        return m
    x = clarray.empty(q, op.coeff_shape, np.float32)
    x.fill(1.0)
    Ax = clarray.empty(q, op.data_shape, np.float32)
    op.direct_cl(x, Ax)
    op.adjoint_cl(Ax, x)
    m = float(clarray.max(x).get())
    for a in (x, Ax):
        a.base_data.release()
    return m
