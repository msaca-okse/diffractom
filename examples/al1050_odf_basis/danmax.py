"""
Reading the raw frames of the DanMAX Al1050 s3DXRD dataset (scans 48-58), for integrate.py.

`DanMaxDataset` presents the 11 scan files as one sequence of translations sorted by the translation motor
(dty), each a block of rotation frames; `read_batch_into_shm` lets worker processes read frames in parallel.

Set DANMAX_AL1050_ROOT (environment variable) to the folder of the downloaded dataset, the one that holds
raw/al1050_15pct_center_slice/scan-00NN.h5.
"""
import os
from pathlib import Path

import numpy as np
import h5py
import hdf5plugin  # noqa: F401  (registers the detector compression filters)

ROOT = os.environ.get("DANMAX_AL1050_ROOT", ".")
RAW = os.path.join(ROOT, "raw", "al1050_15pct_center_slice")
HERE = Path(__file__).resolve().parent

OMEGA_MOTOR = "/entry/measurement/tom_ry"   # rotation angle (deg)
DTY_MOTOR = "/entry/measurement/im_x"       # translation (mm)
FRAMES = "/entry/measurement/pilatus"       # detector frames

PONI_PATH = str(HERE / "LaB6_34p798keV_244p89mm.poni")  # detector geometry (pyFAI), LaB6 calibration
PARAMETERS_PATH = str(HERE / "al1050.par")                # ImageD11 parameters: unit cell, space group 225
MASK_PATH = str(HERE / "detector_mask.npz")               # detector mask (nonzero = masked)

# The DanMAX beam is linearly polarized in the horizontal plane. pyFAI integrate2d convention:
# +1 horizontal, -1 vertical, 0 circular/unpolarized, None = no correction.
POLARIZATION_FACTOR = 1.0

RAW_SCANS = {f"scan-{n:04d}": os.path.join(RAW, f"scan-{n:04d}.h5") for n in range(48, 59)}

# Change in dty (mm) between two consecutive frames that marks a new translation: well above the readback
# noise within a translation, well below the 0.01 mm translation step.
DTY_STEP_TOL = 1e-3


class DanMaxFile:
    """
    One HDF5 file: rotation is the fast (inner) axis, translation the slow
    (outer) axis, so the frame axis is a concatenation of N_trans_file
    contiguous rotation blocks. Block boundaries are found from the actual
    im_x values, not assumed -- the number of translations per file, and even
    the number of rotation steps per block, are read from the data.
    """

    def __init__(self, name, path):
        self.name = name
        self.path = path
        self._file = None
        self._segments = None  # list of (start, stop) frame-index ranges

    def open(self):
        self._file = h5py.File(self.path, "r")
        omega_raw = self._file[OMEGA_MOTOR][()]
        dty_raw = self._file[DTY_MOTOR][()]
        n_det = self._file[FRAMES].shape[0]
        if not (len(omega_raw) == len(dty_raw) == n_det):
            raise ValueError(
                f"{self.name}: frame/motor length mismatch -- "
                f"{n_det} frames, {len(omega_raw)} omega values, "
                f"{len(dty_raw)} dty values."
            )
        self._omega_raw = omega_raw
        self._dty_raw = dty_raw
        self._segments = self._find_translation_segments(dty_raw)
        return self

    @staticmethod
    def _find_translation_segments(dty, tol=DTY_STEP_TOL):
        """Split the frame axis into contiguous blocks of constant dty."""
        jumps = np.where(np.abs(np.diff(dty)) > tol)[0] + 1
        bounds = np.concatenate(([0], jumps, [len(dty)]))
        return [(int(bounds[i]), int(bounds[i + 1])) for i in range(len(bounds) - 1)]

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    @property
    def n_translations(self):
        return len(self._segments)

    def n_omega(self, i_trans_local):
        start, stop = self._segments[i_trans_local]
        return stop - start

    def omega(self, i_trans_local):
        start, stop = self._segments[i_trans_local]
        return self._omega_raw[start:stop]

    def dty(self, i_trans_local):
        start, stop = self._segments[i_trans_local]
        vals = self._dty_raw[start:stop]
        if vals.std() > DTY_STEP_TOL:
            raise ValueError(
                f"{self.name} block {i_trans_local}: im_x varies by "
                f"{vals.std():.4g} within a detected block (tol {DTY_STEP_TOL}). "
                "Segmentation likely picked up motor jitter as a real step -- "
                "check DTY_STEP_TOL against the stage's readback noise."
            )
        return float(vals.mean())

    def frame(self, i_trans_local, i_omega):
        start, _ = self._segments[i_trans_local]
        return self._file[FRAMES][start + i_omega]

    def frames(self, i_trans_local, omega_slice=slice(None)):
        """Lazy, contiguous read of a block (or a slice within it) -- nothing
        is loaded into memory until this is indexed/sliced further."""
        start, stop = self._segments[i_trans_local]
        idx = range(*omega_slice.indices(stop - start))
        return self._file[FRAMES][start + idx.start : start + idx.stop : idx.step]


def read_frame_batch(path, start, stop):
    """
    Standalone module-level function so it can be safely pickled/imported by
    worker processes (a function defined inline in a notebook often can't
    be). Opens its own file handle -- meant to be called from a separate
    process, not from code already holding this file open via DanMaxDataset.
    """
    with h5py.File(path, "r") as f:
        return f[FRAMES][start:stop]


def read_batch_into_shm(path, start, stop, shm_name, batch_capacity, frame_shape, dtype_str):
    """
    Like read_frame_batch, but decompresses directly into an existing shared
    memory buffer instead of returning a pickled array. This avoids paying
    the serialize/copy cost of sending decompressed frame data (which can
    easily be hundreds of MB per batch) back across the process boundary --
    only this function's small return value (the frame count actually
    written) needs to cross back. The caller is responsible for creating
    the shared memory block (size = batch_capacity * prod(frame_shape) *
    itemsize) and for reading buf[:n] afterwards, not the whole buffer,
    since the last batch of a translation is usually shorter than capacity.
    """
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        n = stop - start
        buf = np.ndarray((batch_capacity,) + frame_shape,
                          dtype=np.dtype(dtype_str), buffer=shm.buf)
        with h5py.File(path, "r") as f:
            f[FRAMES].read_direct(buf[:n], source_sel=np.s_[start:stop])
        return n
    finally:
        shm.close()


class DanMaxDataset:
    """
    s3dxrd loader for this experiment. Translation blocks are discovered per
    file from the actual dty readback (see DanMaxFile), then merged across
    all files and sorted by actual translation position into one global
    translation index. Rotation-step count is expected to be constant across
    every block -- this is *checked* against the data on open, not assumed.

        with DanMaxDataset() as ds:
            ds.n_translations
            ds.translations()            # (N_y,) actual dty values, sorted
            ds.omega(i_trans)            # actual tom_ry values for that block
            ds.frames(i_trans)           # lazy (N_omega, My, Mx) view
    """

    def __init__(self, raw_scans=RAW_SCANS):
        self._files = [DanMaxFile(name, path) for name, path in raw_scans.items()]
        self._index = []  # list of (file_idx, local_i_trans), global order

    def __enter__(self):
        for f in self._files:
            f.open()

        entries = []
        for fi, f in enumerate(self._files):
            for li in range(f.n_translations):
                entries.append((fi, li, f.dty(li)))
        entries.sort(key=lambda e: e[2])
        self._index = [(fi, li) for fi, li, _ in entries]

        n_omega_values = {self.n_omega(i) for i in range(self.n_translations)}
        if len(n_omega_values) > 1:
            raise ValueError(
                "Expected the same number of rotation steps in every "
                f"translation block; found varying counts: {sorted(n_omega_values)}. "
                "Either the data genuinely has ragged blocks, or DTY_STEP_TOL "
                "is mis-tuned and segmentation is splitting/merging blocks "
                "incorrectly -- inspect specific files before proceeding."
            )
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        for f in self._files:
            f.close()

    # ---- generic loader interface expected by the notebooks ----

    @property
    def n_translations(self):
        return len(self._index)

    def n_omega(self, i_trans):
        fi, li = self._index[i_trans]
        return self._files[fi].n_omega(li)

    def omega(self, i_trans):
        fi, li = self._index[i_trans]
        return self._files[fi].omega(li)

    def translations(self):
        return np.array([self._files[fi].dty(li) for fi, li in self._index])

    def frame(self, i_trans, i_omega):
        fi, li = self._index[i_trans]
        return self._files[fi].frame(li, i_omega)

    def frames(self, i_trans, omega_slice=slice(None)):
        fi, li = self._index[i_trans]
        return self._files[fi].frames(li, omega_slice)

    def raw_location(self, i_trans):
        """(file_path, abs_frame_start, abs_frame_stop) for this translation's
        block -- lets a separate process open the file itself and read the
        same contiguous slice, bypassing h5py's cross-process/thread lock."""
        fi, li = self._index[i_trans]
        f = self._files[fi]
        start, stop = f._segments[li]
        return f.path, start, stop

    def mask(self):
        return np.load(MASK_PATH)["mask"]

    def poni_path(self):
        return PONI_PATH
