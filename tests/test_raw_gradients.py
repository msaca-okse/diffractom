"""Gradients of the raw-count deviance (detector.gradients.RawGradients) against NumPy references and central
differences: the deviance, the data-space residual and curvature, a PF parameter through PFGradient (with the
parallax term), and detector-layer parameters (profile widths and shifts, ring scales, Debye-Waller B, geometry,
parallax scale, a scan-varying intensity scale), gradient and Gauss-Newton matrix."""
import numpy as np
import pytest

from test_raw_detector import _context, _dense_W, _material, _pixels


def _operator(ctx, queue, K=4, n=6, n_omega=10, n_eta=72):
    """As test_raw_detector's, with the PF cut at 6 sigma (the 4-sigma default's support jump is ~1 % of dPF/dsigma,
    which central differences see and the analytic derivative leaves out)."""
    from diffractom import OrientationSet, SinglePhaseForwardOperator
    cfg = {"Nx": n, "Ny": n, "translations": np.arange(n + 1), "rotation_angles": np.deg2rad((np.arange(n_omega) + 0.5) * 180 / n_omega),
           "rotation_motion": "continuous", "eta_angles": np.deg2rad((np.arange(n_eta) + 0.5) * 360 / n_eta),
           "energy": 12.398 / 0.35, "eta_0_direction": [0, -1, 0], "eta_90_direction": [0, 0, -1]}
    np.random.seed(5)
    grid = OrientationSet.random_fundamental_zone(K, "cubic", np.deg2rad(5.0))
    return SinglePhaseForwardOperator(cfg=cfg, material=_material(), grid=grid, max_gb=0.05, normalized=True,
                                      pf_mode="sparse", pf_cutoff_sigma=6.0, ctx=ctx, queue=queue)


def _setup(parallax):
    from diffractom.experimental import DetectorCells, EventList, RawDetectorModel
    from diffractom.detector.profiles import PseudoVoigtProfiles
    ctx, queue = _context()
    op = _operator(ctx, queue, K=4, n=6, n_omega=10)
    pix = _pixels(op, n_pix=700)
    prof = PseudoVoigtProfiles(op.two_theta_peaks, U=2e-7, V=-1e-8, W=3e-7, X=2e-4, Y=1e-4, cut=6.0)
    cof = np.arange(pix.n_pixels)

    def build(pr=prof, scales=(1.0, 0.7), px=pix):
        return DetectorCells(px, pr, op.N_eta, op.eta_angle_range, ring_scales=np.array(scales, np.float64),
                             cell_of_pixel=cof, fixed_cells=True)
    cells = build()
    F = op.N_Omega * op.My
    rng = np.random.default_rng(4)
    expo = rng.uniform(0.8, 1.2, (op.N_Omega, op.My)).astype(np.float32)
    fr = np.repeat(np.arange(F), cells.n_cells)
    ce = np.tile(np.arange(cells.n_cells), F)
    full = RawDetectorModel(op, cells, EventList(fr, ce, np.zeros(len(fr), np.float32), op.N_Omega, op.My,
                                                 cells.n_cells, expo))
    geo = None
    if parallax:
        Xi = np.tile(np.arange(op.Nx) - (op.Nx - 1) / 2.0, (op.Ny, 1)) * 0.02
        Yi = np.tile((np.arange(op.Ny) - (op.Ny - 1) / 2.0)[:, None], (1, op.Nx)) * 0.02
        geo = (Xi, Yi, np.cos(op.angles), np.sin(op.angles), 250.0)
        full.set_parallax(*geo, kappa=0.5)
    x_true = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    mu = full.to_input_order(full.forward(x_true)).reshape(F, cells.n_cells).astype(np.float64)
    scale = 2.0 / mu.mean()
    x_true *= scale
    counts = rng.poisson(np.maximum(mu * scale, 0)).astype(np.float32)
    nz = counts.ravel() > 0
    lst = RawDetectorModel(op, cells, EventList(fr[nz], ce[nz], counts.ravel()[nz], op.N_Omega, op.My,
                                                cells.n_cells, expo))
    if parallax:
        lst.set_parallax(*geo, kappa=0.5)
    x = (x_true * rng.uniform(1.4, 2.2, x_true.shape)).astype(np.float32)     # away from the optimum
    return dict(op=op, pix=pix, prof=prof, build=build, cells=cells, full=full, lst=lst, counts=counts, x=x,
                expo=expo, F=F)


def _mu_full(S, x):
    full = S["full"]
    return full.to_input_order(full.forward(x)).reshape(S["F"], -1).astype(np.float64)


def _ratio(n, mu, p=1):
    return np.where(n > 0, n / np.maximum(mu, 1e-12) ** p, 0.0)


def _deviance(mu, n):
    mu = np.maximum(mu, 1e-12)
    return float(np.sum(mu - n + np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0) / mu), 0.0)))


@pytest.mark.parametrize("parallax", [False, True])
def test_deviance_and_data_space_residual(parallax):
    import pyopencl.array as clarray
    from diffractom.detector.gradients import RawGradients
    S = _setup(parallax)
    op, x, n = S["op"], S["x"], S["counts"].astype(np.float64)
    rg = RawGradients(S["lst"], chunk=1000)          # several sub-chunks
    f = rg.evaluate(x)
    mu = _mu_full(S, x)
    assert abs(f - _deviance(mu, n)) <= 1e-5 * n.sum()
    # G = E (tot - W^T (n / mu)), C = E^2 (W^2)^T (n / mu^2) (and G1 with W')
    W = _dense_W(S["lst"].cells).astype(np.float64)
    E = S["expo"].ravel().astype(np.float64)[:, None]
    G = E * (W.sum(axis=0)[None] - _ratio(n, mu) @ W)
    C = E * E * (_ratio(n, mu, 2) @ (W * W))
    got = rg.G.get().reshape(S["F"], -1)
    np.testing.assert_allclose(got, G, rtol=1e-4, atol=1e-4 * np.abs(G).max())
    np.testing.assert_allclose(rg.C.get().reshape(S["F"], -1), C, rtol=1e-4, atol=1e-4 * np.abs(C).max())
    if parallax:
        c = S["lst"].cells
        W1 = np.zeros_like(W)
        w1 = S["lst"].parallax["w1_cpu"]
        for k in range(c.n_cells):
            W1[k, c.seg[c.ptr[k]:c.ptr[k + 1]]] += w1[c.ptr[k]:c.ptr[k + 1]]
        G1 = E * (W1.sum(axis=0)[None] - _ratio(n, mu) @ W1)
        np.testing.assert_allclose(rg.G1.get().reshape(S["F"], -1), G1, rtol=1e-4, atol=1e-4 * np.abs(G1).max())
    # the PF width of one orientation through PFGradient (with the parallax term's share)
    from diffractom.differentiable import set_pf_parameters
    g = rg.pf(groups=("sigma",), hessian=False)["sigma"]
    sig0 = op.sigma_cpu.astype(np.float64).copy()
    k, h = 2, 1e-3

    def D_at(dh):
        s = sig0.copy()
        s[k] += dh
        set_pf_parameters(op, sigma=s)
        return rg.evaluate(x, data_space=False)
    c1 = (D_at(h) - D_at(-h)) / (2 * h)
    c2 = (D_at(2 * h) - D_at(-2 * h)) / (4 * h)
    set_pf_parameters(op, sigma=sig0)
    fd = (4 * c1 - c2) / 3                # Richardson: D is strongly curved in sigma
    assert abs(g[k] - fd) <= 1e-3 * abs(fd), (g[k], fd)


@pytest.mark.parametrize("parallax", [False, True])
def test_detector_parameters(parallax):
    from diffractom.detector.gradients import (Derivative, GaussianSmoother, RawGradients, ring_scales_debye_waller,
                                               correlations, lm_step)
    from diffractom.experimental import DetectorPixels
    S = _setup(parallax)
    op, x, n = S["op"], S["x"], S["counts"].astype(np.float64)
    full, lst, prof, build = S["full"], S["lst"], S["prof"], S["build"]
    cells = lst.cells
    rg = RawGradients(lst, chunk=1500)
    rg.evaluate(x)
    mu0 = _mu_full(S, x)
    tt_r = op.two_theta_peaks.astype(np.float64)
    s0 = np.array([1.0, 0.7])
    B0 = 0.4
    s_dw, ds_dw = ring_scales_debye_waller(tt_r, 0.35, B0, s0)
    sm = GaussianSmoother(float(op.angles[0]), float(op.angles[-1]), 4)
    h_frame = np.repeat(sm.weights(op.angles)[:, 1], op.My)
    pix = S["pix"]
    dtt = 1.0 + 0.1 * np.cos(pix.eta)
    deta = 0.3 + 0.0 * pix.eta

    def with_cells(c):
        full.cells = c
        full._upload_cells()

    def moved(a):
        ext = np.full(pix.n_pixels, 1e-3)
        return DetectorPixels(pix.two_theta + a * dtt, pix.eta + a * deta, pix.factor, pix.index, pix.shape, ext, ext)
    params = []           # (name, Derivative, perturbation(h): sets the full model at base + h, step)
    for name, step in (("U", 2e-9), ("W", 3e-9), ("X", 2e-6)):
        if parallax:
            break        # with parallax the profile change of W' is not in the derivative (first-order term)
        params.append((name, Derivative("W", cells.profile_derivative(name)),
                       lambda hh, nm=name: with_cells(build(prof.copy(**{nm: prof.p[nm] + hh}))), step))
    if not parallax:
        def shifted(hh):
            p = prof.copy()
            p.shifts = p.shifts + np.array([hh, 0.0])
            with_cells(build(p))
        params.append(("shift0", Derivative("W", cells.profile_derivative("shift", 0)), shifted, 1e-6))
        params.append(("geometry", Derivative("W", cells.geometry_derivative(dtt, deta)),
                       lambda hh: with_cells(build(px=moved(hh))), 1e-6))
    params.append(("scale1", Derivative("W", cells.scale_derivative([0.0, 1.0])),
                   lambda hh: with_cells(build(scales=(1.0, 0.7 + hh))), 1e-3))

    def frame_scaled(hh):
        full.expo_gpu.set((S["expo"].ravel() * (1 + hh * h_frame)).astype(np.float32))
    params.append(("frame", Derivative("frame", h_frame), frame_scaled, 1e-3))
    if parallax:
        params.append(("kappa", Derivative("W1", lst.parallax["w1_base"]),
                       lambda hh: full.set_parallax_kappa(0.5 + hh), 1e-3))
    derivs = [p[1] for p in params]
    grad, H = rg.detector(derivs)
    dmu = []
    for name, d, pert, step in params:
        pert(step)
        mp = _mu_full(S, x)
        pert(-step)
        mm = _mu_full(S, x)
        pert(0.0)
        dmu.append((mp - mm) / (2 * step))
    with_cells(cells)
    full.expo_gpu.set(S["expo"].ravel())
    D = np.array([d.ravel() for d in dmu])
    gref = D.sum(axis=1) - D @ _ratio(n, mu0).ravel()
    Href = (D * _ratio(n, mu0, 2).ravel()[None]) @ D.T
    for i, (name, *_rest) in enumerate(params):
        scale = np.abs(D[i]).sum()
        assert abs(grad[i] - gref[i]) <= 2e-3 * scale, (name, grad[i], gref[i], scale)
        assert abs(H[i, i] - Href[i, i]) <= 5e-3 * Href[i, i] + 1e-12, (name, H[i, i], Href[i, i])
    # the Debye-Waller B via the ring scales
    if not parallax:
        cB = build(scales=s_dw)
        lst.cells = cB
        lst._upload_cells()
        rg.evaluate(x)
        gB, HB = rg.detector([Derivative("W", cB.scale_derivative(ds_dw))])
        fd = []
        for sgn in (1, -1):
            s, _ = ring_scales_debye_waller(tt_r, 0.35, B0 + sgn * 1e-3, s0)
            lst.cells = build(scales=s)
            lst._upload_cells()
            fd.append(rg.evaluate(x, data_space=False))
        fd = (fd[0] - fd[1]) / 2e-3
        assert abs(gB[0] - fd) <= 2e-3 * abs(fd) + 1e-7 * n.sum(), (gB[0], fd)
    # helpers: restraints, LM step, correlations
    g2, H2 = rg.detector(derivs[:1], priors=[(0, 0.5, 2.0)])
    assert np.isfinite(lm_step(grad, H)).all()
    corr, cond = correlations(H)
    assert np.allclose(np.diag(corr), 1.0) and cond >= 1.0
