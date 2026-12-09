"""RayFactorOperator: A' x = S . G [T . X . (A x)] against a NumPy reference, its adjoint against the forward
(<A'x, r> = <x, A'^T r>), subsets (full and compact data arrays), accumulate, and OSEM through a SumOperator of
RayFactorOperators (compact buffers = full buffers, bitwise)."""
import numpy as np

from test_subsets import _context, _local_operator


def _blur_ref(d, sigma):
    from diffractom.operators.ray_factors import gaussian_taps
    k, R = gaussian_taps(sigma)
    out = np.zeros_like(d, dtype=np.float64)
    My = d.shape[1]
    for j, dd in enumerate(range(-R, R + 1)):
        src = np.arange(My) + dd
        ok = (src >= 0) & (src < My)
        out[:, ok] += k[j] * d[:, src[ok]]
    return out


def _factors(op, seed=0):
    rng = np.random.default_rng(seed)
    No, My = op.data_shape[:2]
    ns = int(np.prod(op.data_shape[2:]))
    T = rng.uniform(0.3, 1.0, (No, My)).astype(np.float32)
    X = rng.uniform(0.5, 1.0, (No, My, ns)).astype(np.float32)
    S = rng.uniform(0.5, 2.0, ns).astype(np.float32)
    return T, X, S


def test_ray_factors_reference_and_adjoint():
    import pyopencl.array as clarray
    from diffractom import RayFactorOperator
    ctx, queue = _context()
    inner = _local_operator(ctx, queue, "sparse")
    T, X, S = _factors(inner)
    op = RayFactorOperator(inner, transmission=T, factors=X.reshape(inner.data_shape), segment_scale=S, beam_sigma=0.8)
    rng = np.random.default_rng(1)
    x = (rng.random(inner.coeff_shape) * inner.coefficient_mask()).astype(np.float32)
    u = np.asarray(_direct(inner, queue, x), np.float64)
    No, My = inner.data_shape[:2]
    u3 = u.reshape(No, My, -1)
    ref = _blur_ref(T[:, :, None] * X * u3, 0.8) * S[None, None, :]
    got = op.direct(x).reshape(No, My, -1)
    np.testing.assert_allclose(got, ref, rtol=2e-5, atol=1e-6 * np.abs(ref).max())
    r = rng.random(op.data_shape).astype(np.float32)
    lhs = float(np.dot(got.ravel().astype(np.float64), r.ravel()))
    rhs = float(np.dot(x.astype(np.float64).ravel(), op.adjoint(r).astype(np.float64).ravel()))
    assert abs(lhs - rhs) <= 1e-4 * abs(lhs)


def _direct(op, queue, x):
    import pyopencl.array as clarray
    d = clarray.empty(queue, op.data_shape, np.float32)
    op.direct_cl(clarray.to_device(queue, x), d)
    return d.get()


def test_ray_factors_subsets_compact():
    import pyopencl.array as clarray
    from diffractom import RayFactorOperator
    ctx, queue = _context()
    inner = _local_operator(ctx, queue, "generated")
    T, X, S = _factors(inner, 2)
    op = RayFactorOperator(inner, transmission=T, factors=X.reshape(inner.data_shape), segment_scale=S, beam_sigma=1.3)
    rng = np.random.default_rng(3)
    x = (rng.random(inner.coeff_shape) * inner.coefficient_mask()).astype(np.float32)
    xd = clarray.to_device(queue, x)
    full_all = clarray.empty(queue, op.data_shape, np.float32)
    op.direct_cl(xd, full_all)
    a_all = clarray.empty(queue, inner.coeff_shape, np.float32)
    y = rng.random(op.data_shape).astype(np.float32)
    op.adjoint_cl(clarray.to_device(queue, y), a_all)
    subs = op.set_omega_subsets([np.arange(0, 30, 3), np.arange(1, 30, 3)])       # rows 2, 5, ... in no subset
    a_sum = np.zeros(inner.coeff_shape, np.float64)
    for m, s in enumerate(subs):
        full = clarray.to_device(queue, np.full(op.data_shape, -7.0, np.float32))
        op.direct_cl(xd, full, subset=m)
        assert np.array_equal(full.get()[s], full_all.get()[s])
        comp = clarray.empty(queue, op.subset_data_shape(m), np.float32)
        op.direct_cl(xd, comp, subset=m)
        assert np.array_equal(comp.get(), full_all.get()[s])
        acc = clarray.to_device(queue, np.ones(op.subset_data_shape(m), np.float32))
        op.direct_cl(xd, acc, subset=m, accumulate=True)
        np.testing.assert_allclose(acc.get(), comp.get() + 1, rtol=1e-6)
        ac = clarray.empty(queue, inner.coeff_shape, np.float32)
        op.adjoint_cl(clarray.to_device(queue, np.ascontiguousarray(y[s])), ac, subset=m)
        af = clarray.empty(queue, inner.coeff_shape, np.float32)
        op.adjoint_cl(clarray.to_device(queue, y), af, subset=m)
        assert np.array_equal(ac.get(), af.get())
        a_sum += ac.get()
    rest = np.setdiff1d(np.arange(30), np.concatenate(subs))
    yr = y.copy()
    yr[np.concatenate(subs)] = 0
    a_rest = op.adjoint(yr)
    np.testing.assert_allclose(a_sum + a_rest, a_all.get(), rtol=1e-4, atol=1e-5 * np.abs(a_all.get()).max())
    assert rest.size == 10
    # all rows again after the subsets were released by the inner operator (set_pf_parameters does that)
    inner.release_omega_subsets()
    again = clarray.empty(queue, op.data_shape, np.float32)
    op.direct_cl(xd, again)
    np.testing.assert_allclose(again.get(), full_all.get(), rtol=1e-6, atol=1e-7 * np.abs(full_all.get()).max())


def test_ray_factors_osem_sum():
    """OSEM on a SumOperator of two RayFactorOperators: compact = full buffers (bitwise), and it lowers the loss."""
    from diffractom import RayFactorOperator, SumOperator, OSEM, Poisson
    ctx, queue = _context()
    ops = []
    for i, mode in enumerate(("sparse", "generated")):
        inner = _local_operator(ctx, queue, mode)
        T, X, S = _factors(inner, 10 + i)
        ops.append(RayFactorOperator(inner, transmission=T, factors=X.reshape(inner.data_shape), segment_scale=S,
                                     beam_sigma=0.7))
    A = SumOperator(ops)
    rng = np.random.default_rng(5)
    xt = (rng.random(A.coeff_shape) * A.coefficient_mask()).astype(np.float32)
    b = rng.poisson(A.direct(xt) * 20).astype(np.float32) / 20
    bg = np.full(A.data_shape, 0.01, np.float32)
    fit = np.ones(30, bool)
    fit[::5] = False
    res = []
    for compact in (True, False):
        loss = Poisson(b, background=bg, rows=fit)
        x = OSEM(A, loss, subsets=4, seed=1, compact=compact).run(3, x0=np.full(A.coeff_shape, 0.5, np.float32)
                                                                  * A.coefficient_mask())
        res.append(np.asarray(x))
    assert np.array_equal(res[0], res[1])
    l0 = Poisson(b, background=bg, rows=fit)
    assert l0(A.direct(res[0])) < l0(A.direct(np.full(A.coeff_shape, 0.5, np.float32) * A.coefficient_mask()))


def test_device_bytes_shared_factors():
    """Factors given as a pyopencl array are the caller's (often one array shared by every phase of a SumOperator):
    device_bytes counts them only when the operator uploaded them itself."""
    import pyopencl.array as clarray
    from diffractom import RayFactorOperator
    ctx, queue = _context()
    inner = _local_operator(ctx, queue, "sparse")
    T, X, S = _factors(inner)
    own = RayFactorOperator(inner, transmission=T, factors=X.reshape(inner.data_shape), segment_scale=S)
    Xd = clarray.to_device(queue, X.reshape(inner.data_shape))
    shared = RayFactorOperator(inner, transmission=T, factors=Xd, segment_scale=S)
    assert own.device_bytes() - shared.device_bytes() == X.nbytes
