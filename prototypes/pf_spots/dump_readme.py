"""Dump the README example operator's geometry and its exact dense PF matrix (pf_mode="dense") for several kernel
widths, plus a tight-quadrature reference, for the spot prototype (spots.py). GPU job.
usage: dump_readme.py <out dir> <sigma_deg ...>"""
import os
import sys
import time

import h5py
import numpy as np

from diffractom import Material, OrientationSet, SinglePhaseForwardOperator

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def readme_problem():
    with h5py.File(os.path.join(REPO, "examples/simulated/example_data.h5"), "r") as f:
        data = f["data_array"][...].squeeze()
        lattice = f["lattice"][...]
        hkl_list = f["hkl_list"][...]
        wavelength = float(f["wavelength"][...])
    N_Omega, My, N_eta, N_rings = data.shape
    cfg = {"Nx": 99, "Ny": 99, "translations": np.arange(My),
           "rotation_angles": np.deg2rad((np.arange(N_Omega) + 0.5) * 180 / N_Omega),
           "rotation_motion": "continuous",
           "eta_angles": np.deg2rad((np.arange(N_eta) + 0.5) * 360 / N_eta),
           "eta_0_direction": [0, -1, 0]}
    mat = Material.from_lattice_parameters(lattice_matrix=lattice, crystal_system="cubic", wavelength_A=wavelength,
                                           hkl_list=hkl_list)
    mats = np.load(os.path.join(REPO, "examples/simulated/apriori_grid.npy"))
    return data, cfg, mat, mats


def geometry(op):
    """Everything the spot prototype needs, in the operator's internal frame."""
    g = dict(poles=op.poles_gpu.get(), axis_start=op.axis_start_cpu, axis_count=op.axis_count_cpu,
             sigma=op.sigma_cpu, two_theta=np.asarray(op.two_theta_peaks), beam=op.beam_direction,
             rot_axis=op.rotation_axis, e0=np.asarray(op.eta_0_direction), e90=np.asarray(op.eta_90_direction),
             angles=np.asarray(op.angles), rotation_widths=np.asarray(op.rotation_widths),
             eta_angle_range=np.asarray(op.eta_angle_range), N_eta=op.N_eta,
             angles_sub=np.asarray(op.angles_subdivided), eta_sub=np.asarray(op.eta_angles_subdivided),
             S=op.N_Omega_subdivisions, S_eta=op.N_eta_subdivisions,
             qw=np.zeros(0) if op.quad_weights_cpu is None else op.quad_weights_cpu,
             pf_cut=float(op.pf_cutoff_sigma) ** 2 / 2, normalized=op.normalized, intens=op.intens_cpu)
    return g


def dense_pf(op):
    R, C, P, K = op.N_Omega, op.N_eta, op.N_peaks, op.K
    pf = np.zeros((R, K, C, P), np.float32)
    for b in op.batches:
        op._eval_pf_batch(b["k_start"], b["K_batch"])
        pf[:, b["k_start"]:b["k_end"]] = op._basis_batch_kmax.get()[:, :b["K_batch"]]
    return pf


def save_sparse(path, pf, **extra):
    flat = pf.reshape(-1)
    idx = np.flatnonzero(flat).astype(np.int64)
    np.savez(path, shape=np.array(pf.shape), idx=idx, val=flat[idx], **extra)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    data, cfg, mat, mats = readme_problem()
    for sd in [float(s) for s in sys.argv[2:]]:
        grid = OrientationSet.from_matrices(mats, np.deg2rad(sd))
        for tag, tol in (("op", 0.05), ("ref", 0.002)):
            t0 = time.perf_counter()
            op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, pf_mode="dense", quadrature_tol=tol)
            pf = dense_pf(op)
            g = geometry(op)
            save_sparse(os.path.join(out, f"readme_s{sd:g}_{tag}.npz"), pf, **{"g_" + k: v for k, v in g.items()})
            print(f"sigma {sd} {tag}: quadrature {op.quadrature.describe()}, nnz {np.count_nonzero(pf)} "
                  f"(fill {np.count_nonzero(pf) / pf.size:.4f}), {time.perf_counter() - t0:.1f} s", flush=True)
            del op, pf
