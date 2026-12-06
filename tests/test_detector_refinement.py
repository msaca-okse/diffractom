"""DetectorRefinement on a synthetic flat detector: counts drawn from a model with a shifted beam centre, a tilted
detector, wider profiles, a larger lattice parameter and a Debye-Waller factor; the refinement started from the
nominal values reaches the maximum-likelihood point (profiles with a smooth taper at the cut) and recovers them within
a few standard errors; the beam-centre / tilt degeneracy shows in the correlations."""
import numpy as np

from test_raw_detector import _context
from test_raw_gradients import _operator


def test_refinement_recovers_geometry_profile_lattice_and_B():
    from diffractom.experimental import DetectorCells, DetectorPixels, EventList, RawDetectorModel
    from diffractom.detector import DetectorRefinement
    from diffractom.detector.geometry import DetectorGeometry
    from diffractom.detector.profiles import PseudoVoigtProfiles
    ctx, queue = _context()
    op = _operator(ctx, queue, K=4, n=6, n_omega=10)
    wl = 0.35
    geo = DetectorGeometry(0.1, 150 * 150e-6, 150 * 150e-6, pixel1=150e-6, pixel2=150e-6, shape=(300, 300),
                           wavelength=wl * 1e-10)
    idx = np.arange(300 * 300)
    tt, eta = geo.angles(idx)
    ring_tt = op.two_theta_peaks.astype(np.float64)
    use = np.min(np.abs(tt[:, None] - ring_tt[None]), axis=1) < 0.012
    idx = idx[use]
    tt, eta = geo.angles(idx)
    rad = 0.1 * np.tan(tt)
    pix = DetectorPixels(tt, eta, np.ones(len(idx)), idx, (300, 300), 150e-6 / rad, np.full(len(idx), 1.5e-3))
    prof = PseudoVoigtProfiles(ring_tt, U=0.0, V=0.0, W=(2e-3) ** 2, X=3e-4, Y=0.0, cut=6.0, taper=1.0)
    ckw = dict(n_eta=op.N_eta, eta_angle_range=op.eta_angle_range, cell_of_pixel=np.arange(len(idx)))
    lattice = dict(hkl=[[1, 1, 1], [2, 0, 0]], params=[4.05, 4.05, 4.05, 90, 90, 90], system="cubic", wavelength=wl)
    free = ["poni1", "rot2", "W", "lattice", "B"]
    cells0 = DetectorCells(pix, prof, fixed_cells=True, **ckw)
    F = op.N_Omega * op.My
    fr = np.repeat(np.arange(F), cells0.n_cells)
    ce = np.tile(np.arange(cells0.n_cells), F)
    full = RawDetectorModel(op, cells0, EventList(fr, ce, np.zeros(len(fr), np.float32), op.N_Omega, op.My,
                                                  cells0.n_cells))
    truth = DetectorRefinement(full, pix, prof, ckw, free, geometry=geo, lattice=lattice)
    true_v = np.array([3e-4, 2e-3, 0.3 * (2e-3) ** 2, 4.05e-3, 0.5])     # offsets from the nominal values
    truth._set_vector(true_v)
    truth.rebuild()
    rng = np.random.default_rng(7)
    x = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    mu = full.to_input_order(full.forward(x)).astype(np.float64)
    x *= np.float32(4.0 / mu[mu > 0].mean())
    counts = rng.poisson(full.to_input_order(full.forward(x)).astype(np.float64)).astype(np.float32)
    nz = counts > 0
    lst = RawDetectorModel(op, cells0, EventList(fr[nz], ce[nz], counts[nz], op.N_Omega, op.My, cells0.n_cells))
    ref = DetectorRefinement(lst, pix, prof, ckw, free, geometry=geo, lattice=lattice)
    ref._set_vector(true_v)
    ref.rebuild()
    f_true = ref.rg.evaluate(x, data_space=False)
    ref._set_vector(np.zeros(len(true_v)))
    ref.rebuild()
    f_start = ref.rg.evaluate(x, data_space=False)
    info = ref.fit(x, n_steps=25, lam=1e-3)
    rep = ref.report()
    f_end = ref.rg.evaluate(x, data_space=False)
    assert f_end < f_start
    assert f_end <= f_true + 1e-3, (f_start, f_end, f_true)          # the maximum-likelihood point
    err = (rep["values"] - true_v) / rep["se"]
    assert np.all(np.abs(err) < 4.0), dict(zip(rep["labels"], err))
    # a beam-centre shift and a tilt look alike at small angles: the correlation report shows it
    assert abs(rep["corr"][0, 1]) > 0.99 and rep["cond"] > 1e4
