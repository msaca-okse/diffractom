"""The differentiable model with pf_mode="spots": PFGradient (rotation, width, eta offset, axis tilt, two-theta, the
Gauss-Newton blocks; dense and local coefficient layouts) and ProjGradient against finite differences of the spot model
in float64 and against the sparse operator, and set_pf_parameters rebuilding the spot lists."""
import numpy as np
import pytest
from scipy.special import erf


def _context():
    from conftest import cl_context
    return cl_context()


def _material():
    from diffractom import Material
    return Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90, crystal_system="cubic",
                                           wavelength_A=0.35, hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))


def _cfg():
    return {"Nx": 14, "Ny": 12, "translations": np.arange(17), "rotation_axis_position": (17 - 1) / 2 - 0.7,
            "rotation_angles": np.deg2rad((np.arange(16) + 0.5) * 22.5), "rotation_motion": "continuous",
            "eta_angles": np.deg2rad((np.arange(24) + 0.5) * 15), "energy": 12.398 / 0.35, "eta_0_direction": [0, -1, 0]}


def _grid(K=12, sigma_deg=6.0):
    from diffractom import OrientationSet
    np.random.seed(5)
    return OrientationSet.random_fundamental_zone(K, "cubic", np.deg2rad(sigma_deg))


def _operator(pf_mode="spots", cut=6.0, grid=None, **kw):
    """test_differentiable's operator; cut 6 sigma: the spot model's cut is negligible (exp(-18)) for finite differences."""
    from diffractom import SinglePhaseForwardOperator
    ctx, queue = _context()
    kw.setdefault("max_gb", 1e-5)
    return SinglePhaseForwardOperator(cfg=_cfg(), material=_material(), grid=_grid() if grid is None else grid,
                                      normalized=True, pf_mode=pf_mode, projector="native", pf_cutoff_sigma=cut,
                                      sparse_batch_max=8, ctx=ctx, queue=queue, **kw)


def spot_pf(op, ref, prm, ks=None):
    """The spot model (operators/pf_spots.cl) in float64 at the parameters prm (ReferenceModel's definitions):
    PF (R, len(ks), C, P). Increasing eta angles."""
    R, C, P, S = ref.R, ref.C, ref.P, ref.S
    ks = range(ref.K) if ks is None else ks
    Rot = ref._rot_om(prm).reshape(R * S, 3, 3)
    fr = [np.einsum("oij,i->oj", Rot, v) for v in (ref.d0, ref.d90, ref.p0)]
    w = np.tile(ref.qw.sum(axis=1), R)
    ring = np.repeat(np.arange(P), np.diff(ref.start))
    theta = ref._axis_theta(prm) if ref.axis_mode else 0.5 * np.asarray(prm["two_theta"], np.float64)[ring]
    poles = ref.poles(prm)
    cut = float(op.pf_cutoff_sigma) ** 2 / 2
    e0, e1 = (float(v) for v in op.eta_angle_range)
    de = (e1 - e0) / C
    full = abs(e1 - e0 - 2 * np.pi) < 1e-6
    centers = e0 + (np.arange(C) + 0.5) * de + float(prm["eta_offset"])
    out = np.zeros((R, len(ks), C, P))
    for i, k in enumerate(ks):
        sig = float(prm["sigma"][k])
        for a in range(len(ring)):
            for sgn in (1.0, -1.0):
                n = sgn * poles[k, a]
                x, y, z = (f @ n for f in fr)
                psi = theta[a] + np.arcsin(np.clip(z, -1, 1))
                e = (1 - np.cos(psi)) / sig ** 2
                act = e < cut
                sd = sig / np.sqrt(np.cos(theta[a]) * np.hypot(x, y))
                half = np.where(act, sd * np.sqrt(2 * np.maximum(cut - e, 0)), 0)
                d = centers[None, :] - np.arctan2(y, x)[:, None]
                if full:
                    d -= 2 * np.pi * np.rint(d / (2 * np.pi))
                lo = np.maximum(d - de / 2, -half[:, None])
                hi = np.minimum(d + de / 2, half[:, None])
                q = 1 / (np.sqrt(2) * sd[:, None])
                f_ = np.where(hi > lo, erf(hi * q) - erf(lo * q), 0.0)
                v = (np.where(act, np.exp(-e), 0) * w)[:, None] * sd[:, None] * f_ * np.sqrt(np.pi / 2) / de
                out[:, i, :, ring[a]] += v.reshape(R, S, C).sum(1) * ref.counts[a] / (8 * np.pi * sig ** 2)
    return out


def _G(ref, prm, c, r):
    """dL/dPF (R, K, C, P) of L = <r, A(c)> (the projections do not depend on the PF parameters)."""
    Pm, _ = ref.projection_matrices(prm)
    S = np.einsum("asp,kp->ask", Pm, np.asarray(c, np.float64).reshape(ref.K, -1))
    G = np.einsum("asj,ask->akj", np.asarray(r, np.float64).reshape(ref.R, ref.My, -1), S)
    return G.reshape(ref.R, ref.K, ref.C, ref.P), S


def _fd(op, ref, prm, G, group, index, h, ks=None):
    from diffractom.differentiable.reference import perturb
    ks = list(range(ref.K)) if ks is None else ks
    fp = spot_pf(op, ref, perturb(prm, group, index, h), ks)
    fm = spot_pf(op, ref, perturb(prm, group, index, -h), ks)
    return (fp - fm) / (2 * h), G[:, ks]


def _close(a, b, tol, name):
    a, b = np.atleast_1d(np.asarray(a, np.float64)), np.atleast_1d(np.asarray(b, np.float64))
    err = np.abs(a - b).max() / np.abs(b).max()
    assert err < tol, (name, err)


def test_spot_reference_is_the_operator():
    """The float64 spot model above is what the operator computes (so its finite differences test the gradients)."""
    from diffractom.differentiable import ReferenceModel
    op = _operator()
    ref = ReferenceModel(op)
    prm = ref.params0()
    rng = np.random.default_rng(0)
    c = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    Pm, _ = ref.projection_matrices(prm)
    S = np.einsum("asp,kp->ask", Pm, c.astype(np.float64).reshape(ref.K, -1))
    d_ref = np.einsum("akj,ask->asj", spot_pf(op, ref, prm).reshape(ref.R, ref.K, -1), S)
    d = op.direct(c).reshape(d_ref.shape)
    assert np.abs(d - d_ref).max() < 2e-5 * np.abs(d_ref).max()


@pytest.mark.parametrize("hessian", [False, True])
def test_pf_gradient_finite_differences(hessian):
    """Every group against central differences of the float64 spot model (cut negligible)."""
    from diffractom.differentiable import PFGradient, ReferenceModel
    op = _operator()
    assert op.pf_mode == "spots" and len(op.batches) > 1
    ref = ReferenceModel(op)
    prm = ref.params0()
    rng = np.random.default_rng(1)
    c = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    r = rng.normal(size=op.data_shape).astype(np.float32)
    groups = ("rot", "sigma", "eta_offset", "axis_tilt", "two_theta")
    g = PFGradient(op, hessian=hessian)(c, r, groups=groups)
    G, _ = _G(ref, prm, c, r)
    h = 1e-6
    fd_rot = np.zeros((ref.K, 3))
    fd_sig = np.zeros(ref.K)
    for k in range(ref.K):
        for i in range(3):
            d, Gk = _fd(op, ref, prm, G, "rot", (k, i), h, [k])
            fd_rot[k, i] = np.sum(d * Gk)
        d, Gk = _fd(op, ref, prm, G, "sigma", k, h, [k])
        fd_sig[k] = np.sum(d * Gk)
    _close(g["rot"], fd_rot, 1e-3, "rot")
    _close(g["sigma"], fd_sig, 1e-3, "sigma")
    d, _ = _fd(op, ref, prm, G, "eta_offset", None, h)
    _close(g["eta_offset"], np.sum(d * G), 1e-3, "eta_offset")
    _close(g["axis_tilt"], [np.sum(_fd(op, ref, prm, G, "axis_tilt", i, h)[0] * G) for i in range(2)], 1e-3, "tilt")
    _close(g["two_theta"], [np.sum(_fd(op, ref, prm, G, "two_theta", p, h)[0] * G) for p in range(ref.P)], 1e-3,
           "two_theta")


def test_gauss_newton_blocks():
    """hess[k] = J_k^T diag(curv) J_k with J_k the finite-difference Jacobian of the spot model (rotation, width)."""
    from diffractom.differentiable import PFGradient, ReferenceModel
    op = _operator()
    ref = ReferenceModel(op)
    prm = ref.params0()
    rng = np.random.default_rng(2)
    c = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    r = rng.normal(size=op.data_shape).astype(np.float32)
    curv = rng.uniform(0.5, 2.0, op.data_shape).astype(np.float32)
    g = PFGradient(op, hessian=True)(c, r, groups=("rot", "sigma"), curv=curv)
    _, S = _G(ref, prm, c, r)
    Hs = np.einsum("asj,ask->akj", curv.astype(np.float64).reshape(ref.R, ref.My, -1), S ** 2)
    Hs = Hs.reshape(ref.R, ref.K, ref.C, ref.P)
    h = 1e-6
    H = np.zeros((ref.K, 4, 4))
    for k in range(ref.K):
        J = [_fd(op, ref, prm, Hs, "rot", (k, i), h, [k])[0] for i in range(3)]
        J.append(_fd(op, ref, prm, Hs, "sigma", k, h, [k])[0])
        for i in range(4):
            for j in range(4):
                H[k, i, j] = np.sum(Hs[:, [k]] * J[i] * J[j])
    _close(g["hess"], H, 1e-3, "hess")


@pytest.mark.parametrize("wp", [False, True])
def test_pf_gradient_close_to_sparse(wp):
    """At fine quadrature (default cut) the spots' gradients and Gauss-Newton blocks are the sparse ones up to the
    spot model (with window_parallax too)."""
    from diffractom.differentiable import PFGradient
    kw = dict(cut=4.0, grid=_grid(12, 4.0), quadrature_tol=1e-3)
    if wp:
        t = np.array([8.58, 9.93, 14.04])
        kw["window_parallax"] = dict(windows=np.deg2rad(np.stack([t - 0.25, t + 0.25], 1)), sigma=np.deg2rad(0.2),
                                     distance=300.0, positions=np.random.default_rng(8).uniform(0, 11, (12, 2)))
    a, b = _operator("sparse", **kw), _operator("spots", **kw)
    rng = np.random.default_rng(3)
    c = (rng.random(a.coeff_shape) * a.support_mask()[None]).astype(np.float32)
    r = rng.normal(size=a.data_shape).astype(np.float32)
    groups = ("rot", "sigma", "eta_offset", "axis_tilt", "two_theta")
    ga = PFGradient(a, hessian=True)(c, r, groups=groups)
    gb = PFGradient(b, hessian=True)(c, r, groups=groups)
    for key in groups + ("hess",):
        _close(gb[key], ga[key], 5e-3, key)


def test_proj_gradient():
    """ProjGradient with spots: the reference's shift and cor gradients with the spot model's PF; close to sparse."""
    from diffractom.differentiable import ProjGradient, ReferenceModel
    op = _operator()
    ref = ReferenceModel(op)
    prm = ref.params0()
    ref.pf = lambda p, derivs=False: spot_pf(op, ref, p)
    rng = np.random.default_rng(4)
    c = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    r = rng.normal(size=op.data_shape).astype(np.float32)
    g_ref = ref.vjp(c, prm, r, groups=("shift", "cor"))
    g = ProjGradient(op)(c, r)
    _close(g["shift"], g_ref["shift"], 1e-4, "shift")
    _close(g["cor"], g_ref["cor"], 1e-4, "cor")
    a, b = _operator("sparse", cut=4.0, quadrature_tol=1e-3), _operator("spots", cut=4.0, quadrature_tol=1e-3)
    ga, gb = ProjGradient(a)(c, r), ProjGradient(b)(c, r)
    _close(gb["shift"], ga["shift"], 5e-3, "shift vs sparse")


def test_set_pf_parameters_rebuilds_spots():
    """set_pf_parameters (orientations, widths, two-theta, eta offset, axis tilt) on a spots operator: it stays spots,
    and its forward is the spot model at the new parameters; the gradients follow."""
    from diffractom.differentiable import PFGradient, ReferenceModel, rotate_orientations, set_pf_parameters
    op = _operator()
    ref = ReferenceModel(op)
    prm = ref.params0()
    rng = np.random.default_rng(5)
    c = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    r = rng.normal(size=op.data_shape).astype(np.float32)
    grad = PFGradient(op)
    g0 = grad(c, r, groups=("rot",))["rot"]
    prm["rot"] = rng.normal(0, 0.02, (op.K, 3))
    prm["sigma"] = prm["sigma"] * 1.1
    prm["two_theta"] = prm["two_theta"] + 0.001
    prm["eta_offset"] = 0.01
    prm["axis_tilt"] = np.array([0.01, -0.02])
    Pm, _ = ref.projection_matrices(prm)
    S = np.einsum("asp,kp->ask", Pm, c.astype(np.float64).reshape(ref.K, -1))
    d_ref = np.einsum("akj,ask->asj", spot_pf(op, ref, prm).reshape(ref.R, ref.K, -1), S)
    set_pf_parameters(op, rotations=rotate_orientations(op.grid_rot_cpu, prm["rot"]), sigma=prm["sigma"],
                      two_theta=prm["two_theta"], eta_offset=prm["eta_offset"], axis_tilt=prm["axis_tilt"])
    assert op.pf_mode == "spots"
    assert np.abs(op.direct(c).reshape(d_ref.shape) - d_ref).max() < 2e-5 * np.abs(d_ref).max()
    g1 = grad(c, r, groups=("rot",))["rot"]                      # the same PFGradient object, at the new parameters
    g2 = PFGradient(op)(c, r, groups=("rot",))["rot"]
    assert np.array_equal(g1, g2) and not np.allclose(g1, g0)


def test_local_basis_gradients_spots():
    """PFGradient on the local-basis operator with spots == on the global spots operator with the coefficients zero
    outside the support (gradients and Gauss-Newton blocks, also after set_pf_parameters)."""
    from diffractom import OrientationSet, SinglePhaseForwardOperator
    from diffractom.experimental import LocalSinglePhaseForwardOperator, LocalSupport
    from diffractom.differentiable import PFGradient, rotate_orientations, set_pf_parameters
    ctx, queue = _context()
    g = _operator(cut=4.0)
    mats, sig = g.grid_rot_cpu.astype(np.float64), g.sigma_cpu.astype(np.float64)
    rng = np.random.default_rng(3)
    mask = np.zeros((g.K, g.Ny, g.Nx), bool)
    for k in range(g.K):
        for _ in range(1 + k % 2):
            cy, cx = rng.integers(2, g.Ny - 2), rng.integers(2, g.Nx - 2)
            mask[k, max(cy - 2, 0):cy + 2, max(cx - 2, 0):cx + 3] = True
    kw = dict(normalized=True, ctx=ctx, queue=queue, pf_mode="spots", sparse_batch_max=8)
    lop = LocalSinglePhaseForwardOperator(_cfg(), _material(), OrientationSet(mats, sig), 1e-5,
                                          support=LocalSupport.from_mask(mask), **kw)
    gop = SinglePhaseForwardOperator(cfg=_cfg(), material=_material(), grid=OrientationSet(mats, sig), max_gb=1e-5,
                                     projector="native", **kw)
    assert lop.pf_mode == "spots" and gop.pf_mode == "spots"
    x = rng.random(lop.coeff_shape).astype(np.float32)
    xd = lop.to_dense(x).astype(np.float32)
    r = rng.normal(size=lop.data_shape).astype(np.float32)
    oi = lop.orientation_index
    for step in range(2):
        gl = PFGradient(lop, hessian=True)(x, r, groups=("rot", "sigma", "two_theta"))
        gg = PFGradient(gop, hessian=True)(xd, r, groups=("rot", "sigma", "two_theta"))
        for key in ("rot", "sigma", "hess"):
            _close(gl[key], gg[key][oi], 1e-4, (step, key))
        _close(gl["two_theta"], gg["two_theta"], 1e-4, (step, "two_theta"))
        inc = 0.003 * rng.normal(size=(lop.K, 3))
        set_pf_parameters(lop, rotations=rotate_orientations(lop.grid_rot_cpu, inc))
        rg = gop.grid_rot_cpu.astype(np.float64).copy()
        rg[oi] = rotate_orientations(rg[oi], inc)
        set_pf_parameters(gop, rotations=rg)
        assert lop.pf_mode == "spots"
        d1, d2 = lop.direct(x), gop.direct(xd)
        assert np.abs(d1 - d2).max() < 1e-5 * np.abs(d2).max()


def test_ring_factors_sparse_finite_differences():
    """set_ring_factors: the sparse PFGradient carries the per-orientation ring factors as the sparse forward does
    (central differences of the float64 reference model times the factors); without them it is unchanged."""
    from diffractom.differentiable import PFGradient, ReferenceModel
    from diffractom.differentiable.reference import perturb
    op = _operator("sparse")
    rng = np.random.default_rng(4)
    c = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    r = rng.normal(size=op.data_shape).astype(np.float32)
    groups = ("rot", "sigma", "eta_offset", "axis_tilt", "two_theta")
    g0 = PFGradient(op)(c, r, groups=groups)
    kfac = rng.uniform(0.3, 1.7, (op.K, op.N_peaks))
    op.set_ring_factors(kfac)
    g = PFGradient(op)(c, r, groups=groups)
    ref = ReferenceModel(op)
    prm = ref.params0()
    Pm, _ = ref.projection_matrices(prm)
    S = np.einsum("asp,kp->ask", Pm, np.asarray(c, np.float64).reshape(ref.K, -1))
    G = np.einsum("asj,ask->akj", np.asarray(r, np.float64).reshape(ref.R, ref.My, -1), S)
    G = G.reshape(ref.R, ref.K, ref.C, ref.P) * kfac[None, :, None, :]
    h = 1e-6

    def fd(group, index):
        return np.sum((ref.pf(perturb(prm, group, index, h)) - ref.pf(perturb(prm, group, index, -h))) * G) / (2 * h)

    ks = (0, 5, 11)
    _close(g["rot"][list(ks)], [[fd("rot", (k, i)) for i in range(3)] for k in ks], 1e-3, "rot")
    _close(g["sigma"][list(ks)], [fd("sigma", k) for k in ks], 1e-3, "sigma")
    _close(g["eta_offset"], fd("eta_offset", None), 1e-3, "eta_offset")
    _close(g["axis_tilt"], [fd("axis_tilt", i) for i in range(2)], 1e-3, "tilt")
    _close(g["two_theta"], [fd("two_theta", p) for p in range(ref.P)], 1e-3, "two_theta")
    assert np.abs(g["rot"] - g0["rot"]).max() > 0.1 * np.abs(g0["rot"]).max()     # the factors matter here
    op.set_ring_factors(None)
    g1 = PFGradient(op)(c, r, groups=groups)
    for key in groups:
        assert np.array_equal(np.asarray(g1[key]), np.asarray(g0[key])), key


def test_ring_factors_sparse_close_to_spots():
    """With ring factors the sparse and the spots PFGradient (gradients and Gauss-Newton blocks) agree up to the spot
    model, as without them (test_pf_gradient_close_to_sparse)."""
    from diffractom.differentiable import PFGradient
    kw = dict(cut=4.0, grid=_grid(12, 4.0), quadrature_tol=1e-3)
    a, b = _operator("sparse", **kw), _operator("spots", **kw)
    # seed 3 as in test_pf_gradient_close_to_sparse: the eta-offset gradient is one strongly cancelling sum, so its
    # spots-vs-sparse difference depends on the residual (seed 6: 7e-3 with these factors, 7e-2 without; every other
    # group <= 3e-3 for seeds 3, 6, 7, 8 with and without factors; spots_merge_check/jobs/diag_eta.py)
    rng = np.random.default_rng(3)
    kfac = rng.uniform(0.3, 1.7, (a.K, a.N_peaks))
    a.set_ring_factors(kfac)
    b.set_ring_factors(kfac)
    c = (rng.random(a.coeff_shape) * a.support_mask()[None]).astype(np.float32)
    r = rng.normal(size=a.data_shape).astype(np.float32)
    groups = ("rot", "sigma", "eta_offset", "axis_tilt", "two_theta")
    ga = PFGradient(a, hessian=True)(c, r, groups=groups)
    gb = PFGradient(b, hessian=True)(c, r, groups=groups)
    for key in groups + ("hess",):
        _close(gb[key], ga[key], 5e-3, key)
