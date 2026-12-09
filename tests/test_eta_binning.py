"""EtaBinnedOperator: A x = S (B x), B on f-times coarser eta bins. Checks: the forward is the inner forward spread
to the fine bins; the adjoint is its transpose; the coarse model equals the mean of the fine model over each coarse
bin (up to quadrature); subsets with full and compact arrays; the batch products (SPDHG on a dense operator);
accumulate in a SumOperator; OSEM and SPDHG run through it."""
import numpy as np
import pytest

from test_subsets import _context

N_ETA = 72          # fine bins of 5 degrees


def _mat():
    from diffractom import Material
    return Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90, crystal_system="cubic",
                                            wavelength_A=0.35, hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))


def _cfg():
    return {"Nx": 20, "Ny": 20, "translations": np.arange(21), "rotation_axis_position": (21 - 1) / 2 - 0.5,
            "rotation_angles": np.deg2rad((np.arange(30) + 0.5) * 12), "rotation_motion": "continuous",
            "eta_angles": np.deg2rad(-180 + (np.arange(N_ETA) + 0.5) * 360 / N_ETA), "energy": 12.398 / 0.35,
            "eta_0_direction": [0, -1, 0]}


def _grid(sigma_deg=6.0):
    from diffractom import OrientationSet
    np.random.seed(5)
    return OrientationSet.random_fundamental_zone(30, "cubic", np.deg2rad(sigma_deg))


def _dense(ctx, queue, cfg, pf_mode="sparse", max_gb=1e-4):
    from diffractom import SinglePhaseForwardOperator
    return SinglePhaseForwardOperator(cfg=cfg, material=_mat(), grid=_grid(), max_gb=max_gb, normalized=True,
                                      pf_mode=pf_mode, sparse_batch_max=8, ctx=ctx, queue=queue)


def _local(ctx, queue, cfg, pf_mode="sparse"):
    from diffractom.experimental import LocalSinglePhaseForwardOperator, LocalSupport
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:20, :20]
    mask = np.zeros((30, 20, 20), bool)
    for k in range(30):
        cy, cx, r = rng.uniform(3, 17), rng.uniform(3, 17), rng.uniform(1.5, 4)
        mask[k] |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    return LocalSinglePhaseForwardOperator(cfg, _mat(), _grid(), 1e-4, support=LocalSupport.from_mask(mask),
                                           normalized=True, pf_mode=pf_mode, sparse_batch_max=8, ctx=ctx, queue=queue)


def _x(op, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.random(op.coeff_shape).astype(np.float32)
    if hasattr(op, "coefficient_mask"):
        x *= np.asarray(op.coefficient_mask(), np.float32).reshape(op.coeff_shape)
    return x


def test_eta_binned_cfg():
    from diffractom import eta_binned_cfg
    c = eta_binned_cfg(_cfg(), 4)
    e = np.rad2deg(c["eta_angles"])
    assert e.size == N_ETA // 4 and np.allclose(np.diff(e), 20) and np.isclose(e[0], -170)
    with pytest.raises(ValueError):
        eta_binned_cfg(_cfg(), 5)


@pytest.mark.parametrize("kind,f", [("dense", 2), ("dense", 3), ("local", 4), ("dense_pf", 2)])
def test_spread_and_adjoint(kind, f):
    from diffractom import EtaBinnedOperator, eta_binned_cfg
    ctx, queue = _context()
    c = eta_binned_cfg(_cfg(), f)
    inner = _dense(ctx, queue, c) if kind == "dense" else _local(ctx, queue, c) if kind == "local" else \
        _dense(ctx, queue, c, pf_mode="dense")     # no omega subsets: calls on all rows in one piece
    op = EtaBinnedOperator(inner, f)
    assert op.data_shape == (30, 21, N_ETA, 3) and op.N_eta == N_ETA
    x = _x(inner)
    c = inner.direct(x)
    got = op.direct(x)
    np.testing.assert_array_equal(got, np.repeat(c, f, axis=2))
    r = np.random.default_rng(2).random(op.data_shape).astype(np.float32)
    lhs = float(np.dot(got.ravel().astype(np.float64), r.ravel()))
    a = op.adjoint(r)
    rhs = float(np.dot(x.astype(np.float64).ravel(), a.astype(np.float64).ravel()))
    assert abs(lhs - rhs) <= 1e-4 * abs(lhs)
    # the adjoint is the inner adjoint of the summed data (summation order of the chunks: float noise)
    ref = inner.adjoint(r.reshape(30, 21, N_ETA // f, f, 3).sum(axis=3))
    np.testing.assert_allclose(a, ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())


def test_coarse_model_is_mean_of_fine():
    """B predicts the mean over each coarse bin: compare with the fine operator averaged over f bins."""
    from diffractom import EtaBinnedOperator, eta_binned_cfg
    ctx, queue = _context()
    fine = _dense(ctx, queue, _cfg())
    x = _x(fine)
    d = fine.direct(x)
    for f in (2, 4):
        op = EtaBinnedOperator(_dense(ctx, queue, eta_binned_cfg(_cfg(), f)), f)
        mean = d.reshape(30, 21, N_ETA // f, f, 3).mean(axis=3)
        got = op.direct(x)[:, :, ::f]
        err = np.abs(got - mean).max() / np.abs(mean).max()
        assert err < 0.02, (f, err)


def test_subsets_compact_and_zero_rows():
    import pyopencl.array as clarray
    from diffractom import EtaBinnedOperator, eta_binned_cfg
    ctx, queue = _context()
    f = 2
    inner = _local(ctx, queue, eta_binned_cfg(_cfg(), f), "generated")
    op = EtaBinnedOperator(inner, f)
    x = _x(inner)
    xd = clarray.to_device(queue, x)
    full_all = op.direct(x)
    y = np.random.default_rng(4).random(op.data_shape).astype(np.float32)
    subs = op.set_omega_subsets([np.arange(0, 30, 3), np.arange(1, 30, 3)])     # rows 2, 5, ... in no subset
    for m, s in enumerate(subs):
        full = clarray.to_device(queue, np.full(op.data_shape, -7.0, np.float32))
        op.direct_cl(xd, full, subset=m)
        h = full.get()
        assert np.array_equal(h[s], full_all[s])
        rest = np.setdiff1d(np.arange(30), s)
        assert np.all(h[rest] == -7.0)
        comp = clarray.empty(queue, op.subset_data_shape(m), np.float32)
        op.direct_cl(xd, comp, subset=m)
        assert np.array_equal(comp.get(), full_all[s])
        a_full = clarray.empty(queue, inner.coeff_shape, np.float32)
        op.adjoint_cl(clarray.to_device(queue, y), a_full, subset=m)
        a_comp = clarray.empty(queue, inner.coeff_shape, np.float32)
        op.adjoint_cl(clarray.to_device(queue, np.ascontiguousarray(y[s])), a_comp, subset=m)
        assert np.array_equal(a_full.get(), a_comp.get())
        z = clarray.to_device(queue, y)
        op.zero_subset_rows(z, m)
        zh = z.get()
        assert np.all(zh[s] == 0) and np.array_equal(zh[rest], y[rest])


def test_sum_operator_accumulate():
    from diffractom import EtaBinnedOperator, SumOperator, eta_binned_cfg
    ctx, queue = _context()
    a = EtaBinnedOperator(_local(ctx, queue, eta_binned_cfg(_cfg(), 2)), 2)
    b = _local(ctx, queue, _cfg())
    s = SumOperator([a, b])
    assert s._accumulate
    xa, xb = _x(a), _x(b, 7)
    got = s.direct(np.concatenate([xa.ravel(), xb.ravel()]))
    np.testing.assert_allclose(got, a.direct(xa) + b.direct(xb), rtol=1e-6, atol=1e-6 * np.abs(got).max())


def _poisson_data(op, x, seed=0):
    rng = np.random.default_rng(seed)
    lam = op.direct(x)
    return (rng.poisson(50 * lam / lam.mean()) * lam.mean() / 50).astype(np.float32)


def test_spdhg_dense_batches():
    """SPDHG on a dense operator uses the batch products: the wrapper with f = 1 gives the inner operator's fit,
    and with f = 2 the objective decreases."""
    from diffractom import SPDHG, Poisson, EtaBinnedOperator, eta_binned_cfg
    ctx, queue = _context()
    inner1 = _dense(ctx, queue, _cfg())
    b = _poisson_data(inner1, _x(inner1))
    x_ref = SPDHG(inner1, Poisson(b), subsets=5).run(6)
    x_1 = SPDHG(EtaBinnedOperator(_dense(ctx, queue, _cfg()), 1), Poisson(b), subsets=5).run(6)
    np.testing.assert_allclose(x_1, x_ref, rtol=1e-3, atol=1e-4 * np.abs(x_ref).max())
    # f = 2: the same Poisson problem as the inner operator on the data summed over pairs of bins (gain 1/2)
    op2 = EtaBinnedOperator(_dense(ctx, queue, eta_binned_cfg(_cfg(), 2)), 2)
    loss = Poisson(b)
    x2 = SPDHG(op2, loss, subsets=5).run(20)
    bs = b.reshape(30, 21, N_ETA // 2, 2, 3).sum(axis=3)
    xs = SPDHG(op2.op, Poisson(bs / 2, gain=0.5), subsets=5).run(20)
    f2, fs = loss(op2.direct(x2)), loss(op2.direct(xs))
    assert np.isfinite(x2).all() and abs(f2 - fs) < 0.02 * abs(fs)


def test_osem_local():
    from diffractom import OSEM, Poisson, EtaBinnedOperator, eta_binned_cfg
    ctx, queue = _context()
    op = EtaBinnedOperator(_local(ctx, queue, eta_binned_cfg(_cfg(), 3)), 3)
    b = _poisson_data(op, _x(op))
    loss = Poisson(b)
    f = [loss(op.direct(OSEM(op, loss, subsets=5).run(n))) for n in (1, 5)]
    assert np.isfinite(f).all() and f[1] < f[0]


def test_flat_window_data():
    """Local operators with integration windows (rings=...) have flat data (N_Omega, My, N_eta x windows), eta-major:
    the coarse model equals the fine model's mean over each coarse bin, window by window."""
    from diffractom import EtaBinnedOperator, eta_binned_cfg
    from diffractom.experimental import LocalSinglePhaseForwardOperator, LocalSupport
    ctx, queue = _context()
    rings = [([0], [0.0]), ([1, 2], [0.0, 0.0])]
    mask = np.zeros((30, 20, 20), bool)
    mask[:, 6:14, 6:14] = True

    def mk(c):
        return LocalSinglePhaseForwardOperator(c, _mat(), _grid(), 1e-4, support=LocalSupport.from_mask(mask),
                                               normalized=True, pf_mode="sparse", sparse_batch_max=8, rings=rings,
                                               ctx=ctx, queue=queue)
    fine = mk(_cfg())
    f = 4
    op = EtaBinnedOperator(mk(eta_binned_cfg(_cfg(), f)), f)
    assert op.data_shape == fine.data_shape
    x = _x(fine)
    d = fine.direct(x).reshape(30, 21, N_ETA // f, f, 2).mean(axis=3)
    got = op.direct(x).reshape(30, 21, N_ETA // f, f, 2)
    assert np.array_equal(got, np.repeat(got[:, :, :, :1], f, axis=3))
    got = got[:, :, :, 0]
    assert np.abs(got - d).max() / np.abs(d).max() < 0.02


def test_resolved_record():
    """diffractom.provenance takes an EtaBinnedOperator: the inner operator's record plus the eta binning."""
    import json
    import diffractom
    from diffractom import EtaBinnedOperator, eta_binned_cfg
    ctx, queue = _context()
    op = EtaBinnedOperator(_dense(ctx, queue, eta_binned_cfg(_cfg(), 2)), 2)
    rec = op.resolved()
    assert rec["eta_binning"]["used"] == 2 and "pf_mode" in rec and "replay" in rec
    json.dumps(diffractom.provenance(op))
