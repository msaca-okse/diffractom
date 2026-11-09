"""The reconstructions behind the comparison figures of the documentation (GPU). Each task writes JSON / NPZ into OUT; finished
results are kept, so a task can be restarted.

    python docs/figures/runs.py TASK     (bases_recon, bases_time, solvers_conv, solvers_noise, first_recon, holdout)
"""
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pyopencl as cl

SIMS = "/dtu-compute/msaca/adaptive_basis_simulations"
sys.path.insert(0, SIMS)
sys.path.insert(0, "/dtu-compute/msaca/claude_scratch/local_basis")
from diffractom import (FISTAHuber, FISTAPoisson, Grid, LocalSinglePhaseForwardOperator, LocalSupport, MatrixGrid, Material, PDHGPoisson,  # noqa: E402
                        SinglePhaseForwardOperator, SPDHGPoisson, estimate_L_power_streamed)

OUT = Path(os.environ.get("RUNS_OUT", "/dtu-compute/msaca/claude_scratch/docs_fig/runs"))
OUT.mkdir(parents=True, exist_ok=True)
SAMPLE = "domains_mosaicity_10p0deg"
SIG = np.deg2rad(0.4)
ctx = cl.create_some_context(interactive=False)
q = cl.CommandQueue(ctx)


def problem(level=None):
    from simtools import paths, stability
    if level in (None, "clean"):
        return stability.load_problem(SAMPLE)
    return stability.load_problem(SAMPLE, integrated=os.path.join(paths.PROCESS, "stability", SAMPLE, "noise", f"integrated_scale{float(level):g}_seed0"))


def store(path, key, value):
    path = OUT / path
    d = json.loads(path.read_text()) if path.exists() else {}
    d[key] = value
    path.write_text(json.dumps(d, indent=1))


def have(path, key):
    path = OUT / path
    return path.exists() and key in json.loads(path.read_text())


def op_for(P, mats, sigma=SIG, **kw):
    return SinglePhaseForwardOperator(cfg=P["cfg"], material=P["material"], grid=Grid.from_rotation_matrices(mats, sigma), max_gb=1.0,
                                      normalized=True, reserve_coefficient_arrays=0, ctx=ctx, queue=q, **kw)


def evaluate(x, mats, name, tag):
    """Medoid map of a reconstruction (the accuracy measure of the simulation repository) against the ground truth."""
    from simtools import figures, stability
    h5 = OUT / f"{tag}_{name}.h5"
    stability.save_reconstruction(str(h5), x, mats, np.zeros(1), sample=SAMPLE, sigma_deg=0.4)
    return eval_h5(h5, name, tag)


def eval_h5(h5, name, tag):
    from simtools import figures, stability
    gd = stability.display_grid(SAMPLE, 4)
    ori, valid = stability.medoid_map(str(h5), gd, str(OUT / f"medoid_{tag}_{name}.npz"))
    mm = figures.misorientation_map(gd["gt"], ori, valid)
    return ori, valid, mm, dict(median=float(np.nanmedian(mm)), mean=float(np.nanmean(mm)), p90=float(np.nanpercentile(mm, 90)), frac5=float(np.nanmean(mm[valid] > 5)))


# ---------------------------------------------------------------------------------------- bases
def bases_recon():
    from simtools import paths, stability
    P = problem(); b, w = P["data"], P["weights"]
    proc = Path(SIMS) / "processed" / SAMPLE
    results = {}
    def fista(op, shape):
        L = 1.1 * estimate_L_power_streamed(op, niter=6)
        x = np.zeros(shape, np.float32)
        FISTAHuber(op, prox_kind="nonneg", L=L, huber_delta=100).run(x, b, niter=200, weights=w)
        return x
    from simtools import figures
    gd = stability.display_grid(SAMPLE, 4)
    arrays = {}
    # uniform and indexed: the published reconstructions
    for name, file in (("uniform", "reconstruction_uniform.h5"), ("indexed", "reconstruction_adaptive.h5")):
        h5 = proc / file
        with h5py.File(h5) as f: K = int(f["coeffs"].shape[0])
        ori, valid, mm, st = eval_h5(h5, name, "bases"); st["K"] = K
        results[name] = st; arrays[name] = (ori, valid, mm); print(name, st, flush=True)
    # bulk ODF
    with h5py.File(proc / "reconstruction_odf.h5") as f:
        mats = f["grid_mats"][...].astype(np.float64)
    op = op_for(P, mats)
    x = fista(op, op.coeff_shape); ori, valid, mm, st = evaluate(x, mats, "odf", "bases"); st["K"] = len(mats); op.free_memory()
    results["odf"] = st; arrays["odf"] = (ori, valid, mm); print("odf", st, flush=True)
    # local basis from the pbp candidates (the indexed orientations, two best candidates per voxel, grown by 2 voxels)
    import supports as S
    basis = np.asarray(P["basis"], np.float64); Ny, Nx = int(P["cfg"]["Ny"]), int(P["cfg"]["Nx"])
    iy, ix, U, nuniq = S.candidates(SAMPLE); sel = S.rank_in_voxel(iy, ix, nuniq) < 2
    sup = LocalSupport.from_candidates(basis, iy[sel], ix[sel], U[sel], "cubic", (Ny, Nx), tol_deg=1.0, dilate=2)
    g = MatrixGrid(basis, np.full(len(basis), SIG))
    op = LocalSinglePhaseForwardOperator(P["cfg"], P["material"], g, max_gb=2.0, support=sup, normalized=True, ctx=ctx, queue=q)
    from diffractom import estimate_L_power
    x = np.zeros(op.coeff_shape, np.float32)
    FISTAHuber(op, prox_kind="nonneg", L=1.1 * estimate_L_power(op, niter=6, verbose=0), huber_delta=100).run(x, b, niter=200, weights=w)
    dense = op.to_dense(x); ori, valid, mm, st = evaluate(dense, basis, "local", "bases")
    st["K"] = len(basis); st["n_coeff"] = int(x.size); results["local"] = st; arrays["local"] = (ori, valid, mm); print("local", st, flush=True)
    results["n_coeff_full"] = int(len(basis) * Ny * Nx)
    (OUT / "bases.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(OUT / "bases_maps.npz", gt=gd["gt"], gt_valid=gd["gt_valid"],
                        **{f"{k}_ipf": stability.ipf_image(a[0], a[1]) for k, a in arrays.items()},
                        **{f"{k}_mis": a[2] for k, a in arrays.items()}, gt_ipf=stability.ipf_image(gd["gt"], gd["gt_valid"]))


def bases_time():
    """Seconds per FISTA iteration of the four bases on the same GPU (first iteration not counted)."""
    from simtools import stability
    P = problem(); b, w = P["data"], P["weights"]
    proc = Path(SIMS) / "processed" / SAMPLE
    res = {}
    def timed(op, x, label):
        L = 1.1 * estimate_L_power_streamed(op, niter=3) if label != "local" else 1.1 * __import__("diffractom").estimate_L_power(op, niter=3, verbose=0)
        s = FISTAHuber(op, prox_kind="nonneg", L=L, huber_delta=100)
        s.run(x, b, niter=2, weights=w)                     # warm-up
        t0 = time.perf_counter(); s2 = FISTAHuber(op, prox_kind="nonneg", L=L, huber_delta=100); s2.run(x, b, niter=5, weights=w)
        return (time.perf_counter() - t0) / 5
    for name, file in (("indexed", "reconstruction_adaptive.h5"), ("odf", "reconstruction_odf.h5"), ("uniform", "reconstruction_uniform.h5")):
        if have("bases_time.json", name): continue
        with h5py.File(proc / file) as f: mats = f["grid_mats"][...].astype(np.float64); sg = float(f.attrs["sigma_deg"])
        t0 = time.perf_counter(); op = op_for(P, mats, np.deg2rad(sg)); build = time.perf_counter() - t0
        tt = timed(op, np.zeros(op.coeff_shape, np.float32), name)
        store("bases_time.json", name, dict(build=build, s_per_it=tt, K=len(mats), sigma_deg=sg, pf_mode=op.pf_mode, device=q.device.name))
        print(name, build, tt, flush=True); op.free_memory()
    if not have("bases_time.json", "local"):
        import supports as S
        basis = np.asarray(P["basis"], np.float64); Ny, Nx = int(P["cfg"]["Ny"]), int(P["cfg"]["Nx"])
        iy, ix, U, nuniq = S.candidates(SAMPLE); sel = S.rank_in_voxel(iy, ix, nuniq) < 2
        sup = LocalSupport.from_candidates(basis, iy[sel], ix[sel], U[sel], "cubic", (Ny, Nx), tol_deg=1.0, dilate=2)
        t0 = time.perf_counter()
        op = LocalSinglePhaseForwardOperator(P["cfg"], P["material"], MatrixGrid(basis, np.full(len(basis), SIG)), max_gb=2.0, support=sup, normalized=True, ctx=ctx, queue=q)
        build = time.perf_counter() - t0; tt = timed(op, np.zeros(op.coeff_shape, np.float32), "local")
        store("bases_time.json", "local", dict(build=build, s_per_it=tt, K=len(basis), device=q.device.name)); print("local", build, tt, flush=True)


# ---------------------------------------------------------------------------------------- solvers
GAIN = "/dtu-compute/msaca/claude_scratch/loss/out/gain_domains_mosaicity_10p0deg.npy"


def setup_noisy(level):
    P = problem(level); b, w = P["data"], P["weights"].reshape(-1).astype(np.float32)
    scale = 33.7 if level == "clean" else float(level)
    g = (np.load(GAIN) / scale).astype(np.float32)
    op = op_for(P, np.asarray(P["basis"], np.float64))
    return P, b, w, g, op


def deviance(op, x, b, w, g, rows):
    p = op.direct(x)[rows]; bb = b[rows]; ww = np.broadcast_to(w, bb.shape); gg = np.broadcast_to(g, bb.shape)
    mu = np.maximum(p, 0) + 1e-3
    t = np.where(bb > 0, bb * np.log(np.where(bb > 0, bb, 1) / mu), 0)
    return float((ww * (mu - bb + t) / gg).sum() / (ww > 0).sum())


CHECK = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400]


def solvers_conv():
    """Held-out deviance against the number of passes over the data, for one noise level."""
    level = "0.337"
    P, b, w, g, op = setup_noisy(level)
    test = (np.arange(b.shape[0]) // 5) % 5 == 2; train = np.nonzero(~test)[0]; rows = np.nonzero(test)[0]
    wfull = np.broadcast_to(w, b.shape).astype(np.float32).copy(); wfull[test] = 0
    M = 8; subs = [train[m::M] for m in range(M)]
    counts = b[b > 0] / np.broadcast_to(g, b.shape)[b > 0]
    store("solvers_conv.json", "median_photons", float(np.median(counts)))
    for name, build, n in (("SPDHG (8 subsets)", lambda: SPDHGPoisson(op, subsets=subs), 200), ("PDHG", lambda: PDHGPoisson(op), 400), ("FISTA, Poisson", lambda: FISTAPoisson(op), 400)):
        if have("solvers_conv.json", name): continue
        curve = {}
        def cb(it, x, stats):
            k = it + 1
            if k in CHECK: curve[k] = deviance(op, x, b, w, g, rows)
            return False
        x = np.zeros(op.coeff_shape, np.float32); t0 = time.perf_counter()
        s = build()
        if name.startswith("SPDHG"): s.run(x, b, n_epochs=n, weights=w, gain=g, callback=cb, diagnostics_interval=10 ** 7)
        else: s.run(x, b, niter=n, weights=wfull, gain=g, callback=cb, diagnostics_interval=10 ** 7)
        store("solvers_conv.json", name, dict(curve=curve, seconds=time.perf_counter() - t0)); print(name, curve, flush=True)
    L = 1.1 * estimate_L_power_streamed(op, niter=6)
    for n in (25, 50, 100, 200, 400):
        key = f"LS{n}"
        if have("solvers_conv.json", key): continue
        x = np.zeros(op.coeff_shape, np.float32); FISTAHuber(op, prox_kind="nonneg", L=L, huber_delta=1e30).run(x, b, niter=n, weights=wfull)
        store("solvers_conv.json", key, dict(n=n, dev=deviance(op, x, b, w, g, rows))); print(key, flush=True)


def solvers_noise():
    """Accuracy of least squares and Poisson at three counting levels, against the ground truth."""
    for level in ("clean", "0.337", "0.0843"):
        if have("solvers_noise.json", level + "/LS") and have("solvers_noise.json", level + "/Poisson"): continue
        P, b, w, g, op = setup_noisy(level)
        mats = np.asarray(P["basis"], np.float64)
        counts = b[b > 0] / np.broadcast_to(g, b.shape)[b > 0]
        store("solvers_noise.json", level + "/photons", float(np.median(counts)))
        if not have("solvers_noise.json", level + "/LS"):
            L = 1.1 * estimate_L_power_streamed(op, niter=6); x = np.zeros(op.coeff_shape, np.float32)
            FISTAHuber(op, prox_kind="nonneg", L=L, huber_delta=1e30).run(x, b, niter=400, weights=w)
            *_, st = evaluate(x, mats, "LS_" + level, "noise"); store("solvers_noise.json", level + "/LS", st); print(level, "LS", st, flush=True)
        if not have("solvers_noise.json", level + "/Poisson"):
            x = np.zeros(op.coeff_shape, np.float32); SPDHGPoisson(op, subsets=8).run(x, b, n_epochs=50, weights=w, gain=g)
            *_, st = evaluate(x, mats, "P_" + level, "noise"); store("solvers_noise.json", level + "/Poisson", st); print(level, "Poisson", st, flush=True)
        op.free_memory()


# ---------------------------------------------------------------------------------------- the example data
def example():
    root = Path(__file__).resolve().parent.parent.parent
    with h5py.File(root / "examples" / "example_data.h5") as f:
        data = f["data_array"][...].squeeze(); lat = f["lattice"][...]; hkl = f["hkl_list"][...]; wl = float(f["wavelength"][...])
    No, My, Ne, Nr = data.shape
    cfg = {"Nx": 99, "Ny": 99, "My": My, "N_Omega": No, "angle_range": [0, 180], "cor_offset": 0, "N_eta": Ne, "eta_angle_range": [0, 360],
           "energy": 12.398 / wl, "k_direction_0": [0, 0, 1], "p_direction_0": [1, 0, 0], "detector_direction_origin": [0, -1, 0], "detector_direction_positive_90": [0, 0, -1]}
    mat = Material.from_lattice_parameters(lattice_matrix=lat, lattice_matrix_kind="direct", symmetry_group="cubic", wavelength_A=wl, hkl_list=hkl)
    return root, data, cfg, mat, data.reshape(No, My, Ne * Nr), No, My, Ne, Nr


def first_recon():
    root, data, cfg, mat, b, No, My, Ne, Nr = example()
    np.random.seed(0)
    grid = Grid.from_random_fundamental_zone(50000, "cubic", np.deg2rad(2.0)); grid.prune_close_orientations(theta_deg=3.0, target=15000)
    t0 = time.perf_counter(); op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, max_gb=0.5, normalized=True, reserve_coefficient_arrays=0, ctx=ctx, queue=q)
    x = np.zeros(op.coeff_shape, np.float32); solver = SPDHGPoisson(op, subsets=8); x = solver.run(x, b, n_epochs=30); pred = op.direct(x); t1 = time.perf_counter() - t0
    from scipy.spatial.transform import Rotation
    mats = Rotation.concatenate(grid.rotations_at_level(0)).as_matrix(); dom = x.argmax(0); dens = x.sum(0)
    g2 = Grid.from_rotation_matrices(np.load(root / "examples" / "apriori_grid.npy"), np.deg2rad(0.5))
    op2 = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=g2, max_gb=0.5, normalized=True, reserve_coefficient_arrays=0, ctx=ctx, queue=q)
    x2 = np.zeros(op2.coeff_shape, np.float32); x2 = SPDHGPoisson(op2, subsets=8).run(x2, b, n_epochs=30)
    mats2 = Rotation.concatenate(g2.rotations_at_level(0)).as_matrix(); dom2 = x2.argmax(0); dens2 = x2.sum(0); pred2 = op2.direct(x2)
    np.savez_compressed(OUT / "first.npz", ori=mats[dom], dens=dens, ori2=mats2[dom2], dens2=dens2, b=b.reshape(No, My, Ne, Nr), pred=pred.reshape(No, My, Ne, Nr), pred2=pred2.reshape(No, My, Ne, Nr), K=len(mats), K2=len(mats2), seconds=t1)
    print("first ok", t1, len(mats), flush=True)


def holdout():
    root, data, cfg, mat, b, No, My, Ne, Nr = example()
    g2 = Grid.from_rotation_matrices(np.load(root / "examples" / "apriori_grid.npy"), np.deg2rad(0.5))
    op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=g2, max_gb=0.5, normalized=True, reserve_coefficient_arrays=0, ctx=ctx, queue=q)
    w = np.ones((Ne, Nr), np.float32); w[40:50] = 0; w[130:140] = 0
    test = (np.arange(No) // 5) % 5 == 2; train = np.nonzero(~test)[0]; M = 8; subs = [train[m::M] for m in range(M)]
    fov = op.support_mask()
    wb = np.broadcast_to(w.reshape(-1), b.shape)
    def dev(x, rows):
        p = op.direct(x)[rows]; bb, ww = b[rows], wb[rows]; mu = np.maximum(p, 0) + 1e-3
        return float((ww * (mu - bb + np.where(bb > 0, bb * np.log(np.where(bb > 0, bb, 1) / mu), 0))).sum() / (ww > 0).sum())
    def holes(x):
        from scipy.ndimage import uniform_filter
        d = x.sum(0); mx = d[fov].max(); nb = uniform_filter(d, 3)
        return int((fov & (d < 0.05 * mx) & (nb > 0.3 * mx)).sum())
    res = {"tvs": {}, "test_rows": test.astype(int).tolist()}
    checks = [2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300]
    for name, tv in (("no regularisation", 0.0), ("total variation", 1444.0)):
        tr, te, ho = {}, {}, {}
        def cb(ep, x, st):
            k = ep + 1
            if k in checks: te[k] = dev(x, np.nonzero(test)[0]); tr[k] = dev(x, train); ho[k] = holes(x)
            return False
        x = np.zeros(op.coeff_shape, np.float32); SPDHGPoisson(op, subsets=subs, tv=tv).run(x, b, n_epochs=300, weights=w, callback=cb, diagnostics_interval=10 ** 7)
        res["tvs"][name] = dict(train=tr, test=te, holes=ho); print(name, te, flush=True)
    res["sino"] = b.reshape(No, My, Ne, Nr)[:, :, :, 0].sum(axis=2).tolist()
    (OUT / "holdout.json").write_text(json.dumps(res))


TV_SCALE = 48137.447          # D / TV at the unregularised 30-epoch fit of the example (poisson_rocks/tv/example_tv.py)
TV_C = [0.0, 0.003, 0.01, 0.03, 0.1, 0.3]


def holdout_cv():
    """The TV weight chosen by held-out angles, repeated over the five shifts of the held-out blocks: held-out deviance,
    nearly empty voxels inside the sample, and density maps of one split."""
    from scipy.ndimage import uniform_filter
    root, data, cfg, mat, b, No, My, Ne, Nr = example()
    g2 = Grid.from_rotation_matrices(np.load(root / "examples" / "apriori_grid.npy"), np.deg2rad(0.5))
    op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=g2, max_gb=0.5, normalized=True, reserve_coefficient_arrays=0, ctx=ctx, queue=q)
    w = np.ones((Ne, Nr), np.float32); w[40:50] = 0; w[130:140] = 0
    wb = np.broadcast_to(w.reshape(-1), b.shape); fov = op.support_mask()

    def dev(p, rows):
        p = p[rows]; bb, ww = b[rows], wb[rows]; mu = np.maximum(p, 0) + 1e-3
        return float((ww * (mu - bb + np.where(bb > 0, bb * np.log(np.where(bb > 0, bb, 1) / mu), 0))).sum() / (ww > 0).sum())

    def holes(d):
        med = np.median(d[fov & (d > 0)]); nb = (uniform_filter(d, 3) * 9 - d) / 8
        return int((fov & (d <= 0.05 * d.max()) & (nb > 0.5 * med)).sum())

    maps = {}
    for r in range(5):
        test = (np.arange(No) // 5) % 5 == r; train = np.nonzero(~test)[0]; subs = [train[m::8] for m in range(8)]
        for c in TV_C:
            key = f"{r}/{c:g}"
            if have("holdout_cv.json", key) and (r != 2 or (OUT / "holdout_cv_maps.npz").exists()): continue
            t0 = time.perf_counter()
            x = np.zeros(op.coeff_shape, np.float32); x = SPDHGPoisson(op, subsets=subs, tv=c * TV_SCALE).run(x, b, n_epochs=100, weights=w)
            p = op.direct(x); d = x.sum(0)
            st = dict(test=dev(p, np.nonzero(test)[0]), train=dev(p, train), holes=holes(d), seconds=time.perf_counter() - t0)
            store("holdout_cv.json", key, st); print(key, st, flush=True)
            if r == 2: maps[f"{c:g}"] = d.astype(np.float32)
        if r == 2 and maps: np.savez_compressed(OUT / "holdout_cv_maps.npz", fov=fov, **maps)



# ---------------------------------------------------------------------------------------- memory
AL_HKL = [(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (2, 2, 2), (4, 0, 0), (3, 3, 1), (4, 2, 0), (4, 2, 2), (5, 1, 1), (4, 4, 0), (5, 3, 1), (6, 0, 0), (6, 2, 0)]


def gpu_mib():
    import subprocess
    pid = os.getpid()
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        p, m = (s.strip() for s in line.split(","))
        if int(p) == pid:
            return float(m)
    return float("nan")


def memory():
    """GPU memory of one SPDHG reconstruction, by array: README-sized problem and a 400 x 400 benchmark problem; GPU arrays
    (resident="all") and streamed coefficients (resident="none")."""
    from scipy.spatial.transform import Rotation
    out = {}
    root, data, cfg_ex, mat_ex, b_ex, No, My, Ne, Nr = example()
    cases = {
        "example": dict(cfg=cfg_ex, mat=mat_ex, K=10000, sigma=2.0, b=b_ex, title="99 × 99 voxels, 180 rotations, 103 translations, 180 × 5 (η, ring)"),
    }
    N = 400
    cfg_l = {"N_Omega": 360, "angle_range": [0, 180], "Nx": N, "Ny": N, "My": N, "k_direction_0": [0, 0, 1], "p_direction_0": [1, 0, 0],
             "detector_direction_origin": [0, -1, 0], "detector_direction_positive_90": [0, 0, -1], "cor_offset": 0, "N_eta": 360,
             "eta_angle_range": [0, 360], "energy": 50}
    mat_l = Material.from_lattice_parameters(lattice_matrix=np.eye(3) * 4.0495, lattice_matrix_kind="direct", symmetry_group="cubic", wavelength_A=12.398 / 50.0, hkl_list=np.array(AL_HKL))
    cases["large"] = dict(cfg=cfg_l, mat=mat_l, K=10000, sigma=0.4, b=None, title="400 × 400 voxels, 360 rotations, 400 translations, 360 × 14 (η, ring)")
    for name, c in cases.items():
        rots = Rotation.random(c["K"], random_state=0).as_matrix()
        for resident in (("all", "none") if name == "example" else ("auto", "none")):
            key = f"{name}/{resident}"
            if have("memory.json", key): continue
            m0 = gpu_mib()
            op = SinglePhaseForwardOperator(cfg=c["cfg"], material=c["mat"], grid=Grid.from_rotation_matrices(rots, np.deg2rad(c["sigma"])), max_gb=2.0,
                                            normalized=True, reserve_coefficient_arrays=0 if resident == "none" else 3, ctx=ctx, queue=q)
            b = c["b"] if c["b"] is not None else np.random.default_rng(1).random(op.data_shape, dtype=np.float32)
            pf = sum(a.nbytes for sb in (op.sparse_batches or []) for a in (sb or {}).values())
            opb = op.device_bytes()
            rec = {}
            def cb(ep, x, stats):
                s = solver
                rec["data_arrays"] = sum(getattr(s, n).nbytes for n in ("b", "y", "sig", "D"))
                rec["coeff_arrays"] = len(s.resident_used) * int(np.prod(op.coeff_shape)) * 4
                rec["resident"] = list(s.resident_used)
                rec["stream_buffers"] = (s.st.nbytes() if s.st is not None else 0)
                rec["batch_scratch"] = s.dz.nbytes
                rec["measured_mib"] = gpu_mib()
                return True
            x = np.zeros(op.coeff_shape, np.float32)
            solver = SPDHGPoisson(op, subsets=8, resident=resident)
            solver.run(x, b, n_epochs=1, callback=cb, diagnostics_interval=10 ** 7)
            rec.update(dict(pf_matrix=pf, operator_other=opb - pf, pf_mode=op.pf_mode, K=int(op.K), coeff_shape=list(op.coeff_shape),
                            data_shape=list(op.data_shape), context_mib=m0, title=c["title"], device=q.device.name))
            store("memory.json", key, rec); print(key, {k: (round(v / 2 ** 30, 3) if isinstance(v, int) and v > 1e6 else v) for k, v in rec.items()}, flush=True)
            del solver; op.free_memory(); op.release_streamer(); del op
            import gc; gc.collect()


def poisson_epochs():
    """SPDHGPoisson on the same training angles as ls_early, accuracy and held-out deviance at several epoch counts."""
    level = sys.argv[2]
    P, b, w, g, op = setup_noisy(level)
    mats = np.asarray(P["basis"], np.float64)
    test = (np.arange(b.shape[0]) // 5) % 5 == 2; train = np.nonzero(~test)[0]; rows = np.nonzero(test)[0]
    checks = [10, 25, 50, 100, 200]
    if all(have("poisson_epochs.json", f"{level}/{n}") for n in checks): return
    snaps = {}
    def cb(ep, x, st):
        k = ep + 1
        if k in checks: snaps[k] = (x.get() if hasattr(x, "get") else np.array(x)).copy()
        return False
    x = np.zeros(op.coeff_shape, np.float32)
    SPDHGPoisson(op, subsets=[train[m::8] for m in range(8)]).run(x, b, n_epochs=max(checks), weights=w, gain=g, callback=cb, diagnostics_interval=10 ** 7)
    for n in checks:
        xs = snaps[n]; hd = deviance(op, xs, b, w, g, rows)
        *_, st = evaluate(xs, mats, f"Pe_{level}_{n}", "pe"); st["heldout_dev"] = hd
        store("poisson_epochs.json", f"{level}/{n}", st); print(level, n, st, flush=True)


def ls_early():
    """Least squares on all but the held-out rotation angles, for 25 ... 400 iterations; the iteration count with the lowest
    held-out residual is what a user without ground truth would pick."""
    level = sys.argv[2]
    P, b, w, g, op = setup_noisy(level)
    mats = np.asarray(P["basis"], np.float64)
    test = (np.arange(b.shape[0]) // 5) % 5 == 2
    wfull = np.broadcast_to(w, b.shape).astype(np.float32).copy(); wfull[test] = 0
    L = 1.1 * estimate_L_power_streamed(op, niter=6)
    for n in (25, 50, 100, 200, 400):
        key = f"{level}/{n}"
        if have("ls_early.json", key): continue
        x = np.zeros(op.coeff_shape, np.float32)
        FISTAHuber(op, prox_kind="nonneg", L=L, huber_delta=1e30).run(x, b, niter=n, weights=wfull)
        p = op.direct(x)[test]; r = (p - b[test]) * np.broadcast_to(w, p.shape)
        *_, st = evaluate(x, mats, f"LSe_{level}_{n}", "lse")
        st["heldout_rss"] = float((r.astype(np.float64) ** 2).sum())
        store("ls_early.json", key, st); print(key, st, flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
