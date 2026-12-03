"""
Azimuthal integration of the DanMAX Al1050 frames around 14 powder rings, for al1050_odf_basis.ipynb.

Every frame is integrated with pyFAI (integrate2d, 360 azimuthal bins over (-180, 180) deg, polarization
corrected) over a window of full width 1.2 nm^-1 in q around each ring, and the window is summed. The result
I[translation, omega, eta, ring] (181 x 3003 x 360 x 14 float32, 11 GB) is written as a raw memmap
<output>.bin next to <output>.json with every setting; read it with integrated_data.IntegratedData(<output>).

    export DANMAX_AL1050_ROOT=/path/to/the/dataset     # holds raw/al1050_15pct_center_slice/scan-00NN.h5
    python integrate.py /path/to/scan-0048-0058_integrated_polcorr

About one hour on one GPU with 16 CPU worker processes (the workers decompress the frames; pyFAI integrates
on the GPU through OpenCL). Needs pyFAI, h5py and hdf5plugin. A completed integration is never overwritten.
"""
import inspect
import itertools
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from multiprocessing import shared_memory

import h5py
import numpy as np
import pyFAI

from danmax import (FRAMES, MASK_PATH, PARAMETERS_PATH, POLARIZATION_FACTOR, PONI_PATH, DanMaxDataset,
                    read_batch_into_shm)

OUTPUT_PATH = sys.argv[1] if len(sys.argv) > 1 else "scan-0048-0058_integrated_polcorr"  # no suffix

# The rings: every aluminium (Fm-3m) reflection on the detector except the 7 at the highest q.
# Two rings hold two families with the same q: (333)+(511) and (600)+(442).
RINGS_HKL = [[[1, 1, 1]], [[2, 0, 0]], [[2, 2, 0]], [[3, 1, 1]], [[2, 2, 2]], [[4, 0, 0]], [[3, 3, 1]],
             [[4, 2, 0]], [[4, 2, 2]], [[3, 3, 3], [5, 1, 1]], [[4, 4, 0]], [[5, 3, 1]], [[6, 0, 0], [4, 4, 2]],
             [[6, 2, 0]]]
Q_WIDTH_NM = 1.2                 # full width of the window around each ring (nm^-1)
N_ETA = 360
ETA_RANGE_DEG = (-180.0, 180.0)
N_BINS_PER_RING = 10             # radial bins per window width: only sets how finely the window edges are resolved
METHOD = ("no", "csr", "opencl")
UNIT = "q_nm^-1"
READ_BATCH = 10                  # frames per worker read
N_WORKERS = 16

ai = pyFAI.load(PONI_PATH)
wavelength_A = ai.wavelength * 1e10
par = dict(line.split()[:2] for line in open(PARAMETERS_PATH) if len(line.split()) >= 2)
a = float(par["cell__a"])        # cubic cell (Å)


def multiplicity(hkl):
    """Number of distinct cubic equivalents of (hkl)."""
    return len({tuple(np.multiply(s, p)) for p in itertools.permutations(hkl)
                for s in itertools.product([1, -1], repeat=3)})


rings = []
for families in RINGS_HKL:
    d = a / np.sqrt(np.sum(np.square(families[0])))
    q_nm = 2 * np.pi / d * 10
    rings.append({"q_nm": q_nm, "hkl": families, "multiplicity": [multiplicity(h) for h in families],
                  "d_spacing_A": d, "two_theta_rad": 2 * np.arcsin(wavelength_A / (2 * d))})
q_rings = np.array([r["q_nm"] for r in rings])
radial_ranges = [(q - Q_WIDTH_NM / 2, q + Q_WIDTH_NM / 2) for q in q_rings]
q_range = (float(radial_ranges[0][0]), float(radial_ranges[-1][1]))
npt_rad = int((q_range[1] - q_range[0]) / Q_WIDTH_NM * N_BINS_PER_RING)
eta_edges = np.linspace(*ETA_RANGE_DEG, N_ETA + 1)
eta_centres = 0.5 * (eta_edges[:-1] + eta_edges[1:])
integrate_kwargs = dict(npt_rad=npt_rad, npt_azim=N_ETA, radial_range=q_range, azimuth_range=ETA_RANGE_DEG,
                        unit=UNIT, method=METHOD, polarization_factor=POLARIZATION_FACTOR)

json_path, bin_path = OUTPUT_PATH + ".json", OUTPUT_PATH + ".bin"
if os.path.exists(json_path) and json.load(open(json_path)).get("integration_complete", False):
    raise FileExistsError(f"{json_path} is a completed integration: refusing to overwrite it")

with DanMaxDataset() as ds:
    mask = ds.mask()
    n_trans = ds.n_translations
    translations = ds.translations()
    omega = ds.omega(0)                       # the rotation sequence, the same for every translation
    n_omega = len(omega)
    for i in [n_trans // 2, n_trans - 1]:
        assert np.allclose(ds.omega(i), omega, atol=1e-6), f"omega of translation {i} differs from translation 0"

    solid_angle = bool(inspect.signature(ai.integrate2d).parameters["correctSolidAngle"].default)
    params = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "integration_complete": False,
        "geometry": {"poni_path": PONI_PATH, "parameters_path": PARAMETERS_PATH, "mask_path": MASK_PATH,
                     "wavelength_A": wavelength_A},
        "material": {"space_group_number": 225, "space_group_symbol": "Fm-3m",
                     "lattice_params": {"a": a, "b": a, "c": a, "alpha": 90.0, "beta": 90.0, "gamma": 90.0}},
        "rings": {"q_width_nm": Q_WIDTH_NM, "n_eta": N_ETA, "eta_range_deg": list(ETA_RANGE_DEG),
                  "eta_deg": eta_centres.tolist(), "selected": rings},
        "integration": {"n_bins_per_ring": N_BINS_PER_RING, "npt_rad": npt_rad, "method": list(METHOD),
                        "unit": UNIT, "azimuth_range_deg": list(ETA_RANGE_DEG), "radial_range_nm": list(q_range)},
        "corrections": {
            "polarization": {"applied": True, "method": "pyFAI integrate2d polarization_factor",
                             "factor": POLARIZATION_FACTOR, "pyfai_version": pyFAI.version},
            "solid_angle": {"applied": solid_angle, "note": "pyFAI default (correctSolidAngle)"},
            "lorentz": {"applied": False, "note": "not corrected: diffractom's model accounts for it"},
        },
        "scan": {"n_translations": n_trans, "n_omega": n_omega, "translations_dty": translations.tolist(),
                 "omega_deg": omega.tolist()},
        "output": {"bin_path": bin_path, "dtype": "float32", "shape": [n_trans, n_omega, N_ETA, len(rings)],
                   "shape_axes": ["translation", "omega", "eta", "q_ring"], "memmap_order": "C"},
    }
    with open(json_path, "w") as f:
        json.dump(params, f, indent=2)
    shape = tuple(params["output"]["shape"])
    print(f"output {shape}, {4 * np.prod(shape) / 1e9:.1f} GB -> {bin_path}", flush=True)
    I_out = np.memmap(bin_path, dtype=np.float32, mode="w+", shape=shape)

    # a 0/1 matrix (npt_rad, N_rings) that sums the radial bins inside each ring window
    res0 = ai.integrate2d(ds.frame(0, 0), mask=mask, **integrate_kwargs)
    assert np.allclose(res0.azimuthal, eta_centres, atol=1e-3), "pyFAI's azimuthal bins differ from eta_deg"
    ring_matrix = np.stack([(res0.radial >= lo) & (res0.radial < hi) for lo, hi in radial_ranges], axis=1)
    ring_matrix = ring_matrix.astype(np.float32)

    # worker processes decompress batches of frames into shared memory; this process integrates them
    path0, _, _ = ds.raw_location(0)
    with h5py.File(path0, "r") as f:
        frame_shape, dtype_str = f[FRAMES].shape[1:], str(f[FRAMES].dtype)
    nbytes = int(READ_BATCH * np.prod(frame_shape) * np.dtype(dtype_str).itemsize)
    shm_blocks = [shared_memory.SharedMemory(create=True, size=nbytes) for _ in range(N_WORKERS + 2)]
    shm_arrays = {s.name: np.ndarray((READ_BATCH,) + frame_shape, dtype=dtype_str, buffer=s.buf)
                  for s in shm_blocks}
    free = [s.name for s in shm_blocks]
    t0 = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            for i_trans in range(n_trans):
                path, start, stop = ds.raw_location(i_trans)
                assert stop - start == n_omega
                starts = list(range(start, stop, READ_BATCH))
                pending = {}
                while starts or pending:
                    while starts and free:
                        s, name = starts.pop(0), free.pop()
                        e = min(s + READ_BATCH, stop)
                        fut = pool.submit(read_batch_into_shm, path, s, e, name, READ_BATCH, frame_shape, dtype_str)
                        pending[fut] = (s, name)
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        s, name = pending.pop(fut)
                        n = fut.result()
                        out = np.empty((n, N_ETA, len(rings)), np.float32)
                        for i in range(n):
                            res = ai.integrate2d(shm_arrays[name][i], mask=mask, **integrate_kwargs)
                            out[i] = res.intensity @ ring_matrix   # (N_eta, npt_rad) @ (npt_rad, N_rings)
                        I_out[i_trans, s - start:s - start + n] = out
                        free.append(name)
                rate = (i_trans + 1) * n_omega / (time.perf_counter() - t0)
                print(f"translation {i_trans + 1}/{n_trans}: {rate:.0f} frames/s, "
                      f"{(n_trans - i_trans - 1) * n_omega / rate / 60:.0f} min left", flush=True)
    finally:
        for s in shm_blocks:
            s.close()
            s.unlink()

I_out.flush()
params["integration_complete"] = True
with open(json_path, "w") as f:
    json.dump(params, f, indent=2)
print(f"done in {(time.perf_counter() - t0) / 60:.0f} min: {json_path}")
