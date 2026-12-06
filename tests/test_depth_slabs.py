"""Depth slabs (exact sample-position parallax) of RawDetectorModel: a single voxel's counts are the hat-weighted sum of
the slabs' cells with shifted profiles; with no shift the model equals the plain one; the adjoint is the transpose and
the sensitivity the back-projection of all cells; host storage equals GPU storage; MLEM descends."""
import numpy as np

from test_raw_detector import _context, _dense_W, _pixels
from test_raw_gradients import _operator


def _setup(storage="gpu"):
    from diffractom.experimental import DetectorCells, EventList, RawDetectorModel
    from diffractom.detector.profiles import PseudoVoigtProfiles
    ctx, queue = _context()
    op = _operator(ctx, queue, K=3, n=6, n_omega=10)
    pix = _pixels(op, n_pix=600)
    prof = PseudoVoigtProfiles(op.two_theta_peaks, W=(8e-4) ** 2, X=2e-4, cut=6.0, taper=1.0)
    cells = DetectorCells(pix, prof, op.N_eta, op.eta_angle_range, ring_scales=np.array([1.0, 0.6]),
                          cell_of_pixel=np.arange(pix.n_pixels), fixed_cells=True)
    F = op.N_Omega * op.My
    rng = np.random.default_rng(3)
    counts = rng.poisson(1.0, (F, cells.n_cells)).astype(np.float32)
    fr = np.repeat(np.arange(F), cells.n_cells)
    ce = np.tile(np.arange(cells.n_cells), F)
    ev = EventList(fr, ce, counts.ravel(), op.N_Omega, op.My, cells.n_cells,
                   rng.uniform(0.8, 1.2, (op.N_Omega, op.My)).astype(np.float32))
    model = RawDetectorModel(op, cells, ev, storage=storage, chunk_events=5000)
    model._test_parts = (pix, prof, dict(n_eta=op.N_eta, eta_angle_range=op.eta_angle_range,
                                         cell_of_pixel=np.arange(pix.n_pixels)))
    Xi = np.tile(np.arange(op.Nx) - (op.Nx - 1) / 2.0, (op.Ny, 1)) * 0.5            # mm
    Yi = np.tile((np.arange(op.Ny) - (op.Ny - 1) / 2.0)[:, None], (1, op.Nx)) * 0.5
    geo = (Xi, Yi, np.cos(op.angles), np.sin(op.angles), 250.0)
    return op, cells, model, ev, geo, counts, rng


def test_single_voxel_and_plain_limit():
    op, cells, model, ev, geo, counts, rng = _setup()
    x = np.zeros(op.coeff_shape, np.float32)
    iy, ix = 1, 4
    x[0, iy, ix] = 2.0
    x[2, iy, ix] = 1.0
    plain = model.to_input_order(model.forward(x)).reshape(-1, cells.n_cells)
    depths = np.linspace(-1.5, 1.5, 7)
    model.set_depth_slabs(*geo, depths=depths)
    mu = model.to_input_order(model.forward(x)).reshape(-1, cells.n_cells)
    M0 = op.direct(x).reshape(op.N_Omega, op.My, -1)
    d = np.cos(op.angles) * geo[0][iy, ix] + np.sin(op.angles) * geo[1][iy, ix]           # (R,)
    h = np.stack([np.interp(d, depths, np.eye(len(depths))[j]) for j in range(len(depths))])  # (J, R)
    expo = ev.exposure.astype(np.float64)
    ref = np.zeros_like(mu, dtype=np.float64)
    for j, cj in enumerate(model.slabs["cells"]):
        Wj = _dense_W(cj).astype(np.float64)
        ref += ((h[j][:, None, None] * M0).reshape(-1, op.N_seg) @ Wj.T) * expo.reshape(-1, 1)
    np.testing.assert_allclose(mu, ref, rtol=2e-4, atol=1e-5 * np.abs(ref).max())
    assert np.abs(mu - plain).max() > 0.05 * np.abs(plain).max()          # the shifts matter here
    # no shift: the plain model
    op2, cells2, model2, *_ = _setup()
    model2.set_depth_slabs(*geo, depths=depths, sign=0.0)
    mu0 = model2.to_input_order(model2.forward(x)).reshape(-1, cells.n_cells)
    np.testing.assert_allclose(mu0, plain, rtol=1e-5, atol=1e-6 * np.abs(plain).max())


def test_adjoint_sensitivity_host_storage_and_mlem():
    from diffractom.experimental import ListModeMLEM
    out = {}
    for storage in ("gpu", "host"):
        op, cells, model, ev, geo, counts, rng = _setup(storage)
        model.set_depth_slabs(*geo, depths=np.linspace(-1.5, 1.5, 5))
        rng = np.random.default_rng(11)
        x = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
        r = rng.random(len(ev)).astype(np.float32)
        Bx = model.forward(x).astype(np.float64)
        BTr = model.adjoint(r).astype(np.float64)
        lhs, rhs = float(Bx @ r), float((x.astype(np.float64) * BTr).sum())
        assert abs(lhs - rhs) <= 1e-4 * abs(lhs), (lhs, rhs)
        s = model.sensitivity().astype(np.float64)
        ones = model.adjoint(np.ones(len(ev), np.float32)).astype(np.float64)
        np.testing.assert_allclose(s, ones, rtol=1e-4, atol=1e-5 * np.abs(s).max())
        em = ListModeMLEM(model, subsets=1)
        x0 = np.full(op.coeff_shape, counts.sum() / s.sum(), np.float32)
        x1 = em.run(x0, 5, diagnostics_interval=1)
        f = [st["f"] for st in em.iter_stats]
        assert all(b <= a + 1e-6 * abs(a) for a, b in zip(f, f[1:])), f
        out[storage] = (Bx, BTr, x1)
    np.testing.assert_allclose(out["host"][0], out["gpu"][0], rtol=1e-5, atol=1e-6 * np.abs(out["gpu"][0]).max())
    np.testing.assert_allclose(out["host"][1], out["gpu"][1], rtol=1e-4, atol=1e-5 * np.abs(out["gpu"][1]).max())
    np.testing.assert_allclose(out["host"][2], out["gpu"][2], rtol=1e-3, atol=1e-4 * np.abs(out["gpu"][2]).max())


def test_slab_gradients():
    """RawGradients and DetectorRefinement derivatives with depth slabs vs Richardson differences."""
    from diffractom.detector import DetectorRefinement
    from diffractom.detector.gradients import RawGradients
    from diffractom.differentiable import set_pf_parameters
    from diffractom.experimental import EventList, RawDetectorModel
    op, cells, model0, ev, geo, _, rng = _setup()
    depths = np.linspace(-1.5, 1.5, 5)
    model0.set_depth_slabs(*geo, depths=depths)
    pix, prof, ckw = model0._test_parts
    x_true = (rng.uniform(0.5, 1.5, op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    mu = model0.to_input_order(model0.forward(x_true)).astype(np.float64)
    x_true *= np.float32(2.0 / mu[mu > 0].mean())
    counts = rng.poisson(model0.to_input_order(model0.forward(x_true)).astype(np.float64)).astype(np.float32)
    nz = counts > 0                                   # counts from the slab model itself: mu > 0 at every event
    model = RawDetectorModel(op, cells, EventList(ev.frame[nz], ev.cell[nz], counts[nz], op.N_Omega, op.My,
                                                  cells.n_cells, ev.exposure))
    model.set_depth_slabs(*geo, depths=depths)
    x = (x_true * rng.uniform(1.3, 1.9, x_true.shape)).astype(np.float32)
    rg = RawGradients(model, chunk=7000)
    f = rg.evaluate(x)
    assert abs(f - model.deviance(x, eps=1e-12)) <= 1e-5 * counts.sum()
    ref = DetectorRefinement(model, pix, prof, ckw, ["X", "shift:0", "scale:1", "slab_scale"])
    g, H = rg.detector(ref.derivatives())
    steps = [2e-6, 2e-6, 2e-3, 2e-2]

    def D_at(i, h):
        v = np.zeros(4)
        v[i] = h
        ref._set_vector(v)
        ref.rebuild()
        return rg.evaluate(x, data_space=False)
    for i, h in enumerate(steps):
        c1 = (D_at(i, h) - D_at(i, -h)) / (2 * h)
        c2 = (D_at(i, 2 * h) - D_at(i, -2 * h)) / (4 * h)
        fd = (4 * c1 - c2) / 3
        assert abs(g[i] - fd) <= 3e-3 * abs(fd) + 1e-3 * np.sqrt(H[i, i]), (i, g[i], fd)
    ref._set_vector(np.zeros(4))
    ref.rebuild()
    rg.evaluate(x)
    gs = rg.pf(groups=("sigma",), hessian=True)
    assert gs["hess"].shape == (op.K, 4, 4)
    sig0 = op.sigma_cpu.astype(np.float64).copy()
    k, h = 1, 1e-3

    def Ds(dh):
        sg = sig0.copy()
        sg[k] += dh
        set_pf_parameters(op, sigma=sg)
        return rg.evaluate(x, data_space=False)
    c1 = (Ds(h) - Ds(-h)) / (2 * h)
    c2 = (Ds(2 * h) - Ds(-2 * h)) / (4 * h)
    set_pf_parameters(op, sigma=sig0)
    fd = (4 * c1 - c2) / 3
    assert abs(gs["sigma"][k] - fd) <= 2e-3 * abs(fd), (gs["sigma"][k], fd)
