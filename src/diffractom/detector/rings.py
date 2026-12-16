"""From detector frames to ring data: the ring table (integration windows) and the binning of frames into
(eta bin, ring) cells with pyFAI's geometry.

diffractom's Poisson loss reads a data value b as b / gain photons (``Poisson(b, gain=...)``). The binner sums the
counts of the live pixels of each cell and returns them in that convention: b = counts x gain, with
gain = 1 / (live fraction of the cell x mean solid angle x polarization of its live pixels). So b is corrected for the
detector's response and for masked pixels (the model sees a full, uniform cell), and b / gain is exactly the photon
count, which keeps the noise model right. ``raw=True`` returns the counts themselves. Cells with too few live pixels
get weight 0 (``RingBinner.weights``). Do not divide the data by a beam monitor without multiplying the gain by the
same factor (a data-shaped gain), and do not apply other normalizations.

What stays with the user: reading the frames (file layout and motor names differ between beamlines), sorting the
frames of each scan by rotation angle (scans that run backwards), and choosing the rings.

Example::

    import pyFAI, diffractom as dt
    ai = pyFAI.load("calibration.poni")
    material = dt.Material.from_cif("phase.cif", energy_keV=65.0)
    material.compute_reflections(q_max=...)
    rings = dt.RingTable.from_material(material, half_width=np.deg2rad(0.05), two_theta_max=np.deg2rad(20))
    binner = dt.RingBinner(ai, rings, n_eta=360, mask=mask, rotation_axis="up", rows="up", columns="right")
    b = binner(frames)                      # (n_frames, n_eta, n_rings), b / binner.gain = photon counts
    cfg.update(binner.cfg)                  # eta_0_direction, eta_sign, eta_angles, wavelength
    op = dt.SinglePhaseForwardOperator(cfg=cfg, material=material, grid=grid, rings=rings.operator_rings(material))
    loss = dt.Poisson(b, gain=binner.gain, weights=binner.weights, background=...)
"""
from __future__ import annotations

import json

import numpy as np

__all__ = ["RingTable", "RingBinner"]


class RingTable:
    """Integration windows in two-theta, one per data ring ("channel"), with the reflection families inside.

    Each ring is a dict: ``two_theta`` (radians, the window's reference: its strongest or first family),
    ``lo``, ``hi`` (radians, the window), ``hkl`` (list of [h, k, l], one per family in the window) and
    ``members_two_theta`` (radians, the families' two-theta). Windows must not overlap.
    """

    def __init__(self, rings):
        self.rings = [dict(r) for r in rings]
        for r in self.rings:
            r["two_theta"], r["lo"], r["hi"] = float(r["two_theta"]), float(r["lo"]), float(r["hi"])
            r["hkl"] = [[int(v) for v in h] for h in r["hkl"]]
            r["members_two_theta"] = [float(t) for t in r.get("members_two_theta", [r["two_theta"]])]
            if not r["lo"] < r["hi"]:
                raise ValueError(f"ring {r['hkl']}: lo must be below hi")
        order = np.argsort([r["lo"] for r in self.rings], kind="stable")
        lo = np.array([self.rings[i]["lo"] for i in order]); hi = np.array([self.rings[i]["hi"] for i in order])
        if np.any(lo[1:] < hi[:-1]):
            raise ValueError("ring windows overlap: merge the families into one ring or narrow the windows")

    @classmethod
    def from_material(cls, material, half_width, two_theta_max=None, two_theta_min=0.0):
        """One window of +- half_width (radians; a number or a function of two-theta) around each family of the
        material's reflections (material.compute_reflections first; remove extinct ones with filter_extinct), between
        two_theta_min and two_theta_max (radians). Families whose windows would overlap share one window (ring)."""
        tt = np.asarray(material.reflections["two_theta"], np.float64)
        hkl = np.asarray(material.reflections["hkl"])
        keep = (tt >= two_theta_min) & (tt <= (np.inf if two_theta_max is None else two_theta_max))
        idx = np.flatnonzero(keep)[np.argsort(tt[keep], kind="stable")]
        hw = (lambda t: float(half_width(t))) if callable(half_width) else (lambda t: float(half_width))
        rings = []
        for i in idx:
            t = float(tt[i])
            if rings and t - hw(t) < rings[-1]["hi"]:
                r = rings[-1]
                r["hkl"].append([int(v) for v in hkl[i]]); r["members_two_theta"].append(t)
                r["hi"] = max(r["hi"], t + hw(t))
            else:
                rings.append(dict(two_theta=t, lo=t - hw(t), hi=t + hw(t), hkl=[[int(v) for v in hkl[i]]],
                                  members_two_theta=[t]))
        return cls(rings)

    def __len__(self):
        return len(self.rings)

    def __getitem__(self, i):
        return self.rings[i]

    def __iter__(self):
        return iter(self.rings)

    def __repr__(self):
        return f"RingTable({len(self)} rings, two-theta {np.rad2deg(self.two_theta).round(3).tolist()} deg)"

    @property
    def two_theta(self):
        """(N,) radians."""
        return np.array([r["two_theta"] for r in self.rings])

    @property
    def windows(self):
        """(N, 2) radians: lo, hi."""
        return np.array([[r["lo"], r["hi"]] for r in self.rings])

    def select(self, keep):
        """The rings at the indices (or bool mask) keep, in that order."""
        k = np.asarray(keep)
        k = np.flatnonzero(k) if k.dtype == bool else k
        return RingTable([self.rings[int(i)] for i in k])

    def drop(self, indices):
        """All rings except those at indices."""
        out = set(int(i) for i in np.atleast_1d(indices))
        return RingTable([r for i, r in enumerate(self.rings) if i not in out])

    def operator_rings(self, material):
        """The ``rings`` argument of the forward operators: per ring the material's reflection indices of its
        families (weight 1)."""
        out = []
        for r in self.rings:
            idx = sorted({int(material.reflection_index(h)) for h in r["hkl"]})
            out.append((idx, [1.0] * len(idx)))
        return out

    def save(self, path):
        """JSON, angles in radians."""
        with open(path, "w") as f:
            json.dump({"unit": "rad", "rings": self.rings}, f, indent=1)

    @classmethod
    def load(cls, path):
        """A table written by save(), or the degree format of the ID11 scripts (keys tth, lo, hi, hkl, members_tth
        in degrees)."""
        d = json.load(open(path))
        rings = d["rings"] if isinstance(d, dict) else d
        if d.get("unit", None) == "rad" or (rings and "two_theta" in rings[0]):
            return cls(rings)
        conv = []
        for r in rings:
            hkl = r["hkl"] if np.ndim(r["hkl"]) == 2 else [r["hkl"]]
            conv.append(dict(two_theta=np.deg2rad(r["tth"]), lo=np.deg2rad(r["lo"]), hi=np.deg2rad(r["hi"]), hkl=hkl,
                             members_two_theta=np.deg2rad(r.get("members_tth", [r["tth"]])).tolist()))
        return cls(conv)


class RingBinner:
    """Sums detector frames over (azimuthal bin, ring window) cells, with pyFAI's geometry.

    ai : pyFAI AzimuthalIntegrator (or the path of a .poni file): the calibration.
    rings : RingTable (or its save() path): the windows.
    n_eta : number of azimuthal bins over pyFAI's chi range [-pi, pi) (as integrate2d's azimuthal bins).
    rotation_axis, rows, columns : as in geometry_from_pyfai (no defaults: state them); give cfg's eta_0_direction
        and eta_sign (``.cfg``; its eta_angles are pyFAI's chi as is).
    origin : deprecated, instead of rows and columns (geometry_from_pyfai's 0.5.0 form: ``.cfg`` then has eta_angles =
        chi or -chi and no eta_sign).
    mask : (H, W) bool, True = masked (pyFAI convention); masked pixels count neither in the sums nor in the live
        fraction of their cell.
    solid_angle : include each pixel's solid angle (relative to normal incidence, pyFAI's solidAngleArray) in the gain.
    polarization_factor : pyFAI's polarization factor (+1 horizontal, 0 unpolarized/circular; default 0.99, a
        synchrotron beam polarized in the horizontal plane); None: no polarization factor. Set it for your source.
    min_coverage : cells with a smaller live fraction get weight 0.
    shape : the frame shape (default: the detector's).

    Attributes: ``gain`` (n_eta, n_rings) = 1 / (live fraction x mean pixel factor of the live pixels) (1 where the
    cell has no live pixel; data / gain = photon counts), ``weights`` (n_eta, n_rings) 0/1, ``coverage`` (live fraction), ``n_pixels`` (pixels per
    cell, live or not), ``factor`` (mean solid angle x polarization of the live pixels), ``chi`` (bin centers,
    radians), ``cfg`` (eta_0_direction, eta_sign, eta_angles, wavelength for the operator's cfg: use all of them).
    """

    def __init__(self, ai, rings, n_eta, *, rotation_axis, rows=None, columns=None, origin=None, mask=None, solid_angle=True,
                 polarization_factor=0.99, min_coverage=0.9, shape=None):
        from scipy import sparse
        from ..utils.scan import geometry_from_pyfai
        if isinstance(ai, (str, bytes)) or hasattr(ai, "__fspath__"):
            import pyFAI
            ai = pyFAI.load(str(ai))
        if not isinstance(rings, RingTable):
            rings = RingTable.load(rings)
        self.rings, self.n_eta = rings, int(n_eta)
        self.chi = -np.pi + (np.arange(self.n_eta) + 0.5) * 2 * np.pi / self.n_eta
        if origin is not None:                        # deprecated (warns); raises with rows or columns
            geo = geometry_from_pyfai(ai, rotation_axis, self.chi, origin, rows=rows, columns=columns)
        else:
            geo = geometry_from_pyfai(ai, rotation_axis, rows=rows, columns=columns)
        self.shape = tuple(int(s) for s in (ai.detector.shape if shape is None else shape))
        NR = len(rings)
        tth = np.asarray(ai.center_array(self.shape, unit="2th_rad"), np.float64).ravel()
        chi = np.asarray(ai.center_array(self.shape, unit="chi_rad"), np.float64).ravel()
        ring = np.full(tth.size, -1, np.int64)
        for k, (lo, hi) in enumerate(rings.windows):
            ring[(tth >= lo) & (tth < hi)] = k
        inside = (ring >= 0) & np.isfinite(chi)
        e = np.clip(np.floor((chi + np.pi) / (2 * np.pi) * self.n_eta).astype(np.int64), 0, self.n_eta - 1)
        cell_all = e * NR + ring
        live = inside.copy()
        if mask is not None:
            m = np.asarray(mask, bool)
            if m.shape != self.shape:
                raise ValueError(f"mask shape {m.shape} is not the frame shape {self.shape}")
            live &= ~m.ravel()
        factor = np.ones(tth.size)
        if solid_angle:
            factor *= np.asarray(ai.solidAngleArray(self.shape), np.float64).ravel()
        if polarization_factor is not None:
            factor *= np.asarray(ai.polarization(self.shape, factor=polarization_factor), np.float64).ravel()
        live &= factor > 0
        ncell = self.n_eta * NR
        n_all = np.bincount(cell_all[inside], minlength=ncell)
        n_live = np.bincount(cell_all[live], minlength=ncell)
        fsum = np.bincount(cell_all[live], factor[live], minlength=ncell)
        self.n_pixels = n_all.reshape(self.n_eta, NR)
        self.coverage = (n_live / np.maximum(n_all, 1)).reshape(self.n_eta, NR)
        self.factor = (fsum / np.maximum(n_live, 1)).reshape(self.n_eta, NR)
        c = self.coverage * self.factor
        self.gain = np.where(c > 0, 1.0 / np.where(c > 0, c, 1.0), 1.0).astype(np.float32)
        self.weights = ((self.coverage >= min_coverage) & (n_live.reshape(self.n_eta, NR) > 0)).astype(np.float32)
        self._pix = np.flatnonzero(live)
        self._M = sparse.csr_matrix((np.ones(self._pix.size), (np.arange(self._pix.size), cell_all[self._pix])),
                                    shape=(self._pix.size, ncell))
        self.cfg = geo if origin is not None else {**geo, "eta_angles": self.chi}
        self.polarization_factor, self.solid_angle = polarization_factor, bool(solid_angle)

    @property
    def eta_angles(self):
        return self.cfg["eta_angles"]

    def __call__(self, frames, chunk=16, dtype=np.float32, raw=False):
        """(n, n_eta, n_rings) per frame: the counts of the live pixels of each cell times the gain (the data for
        ``Poisson(b, gain=self.gain)``), or with raw=True the counts themselves. frames: (n, H, W) or (H, W), any
        array-like that slices (e.g. an h5py dataset), read chunk frames at a time; counts are summed in float64."""
        single = np.ndim(frames) == 2
        if single:
            frames = np.asarray(frames)[None]
        n = len(frames)
        out = np.empty((n, self.n_eta, len(self.rings)), dtype)
        for i in range(0, n, chunk):
            a = np.asarray(frames[i:i + chunk])
            if a.shape[1:] != self.shape:
                raise ValueError(f"frames of shape {a.shape[1:]}, the binner was built for {self.shape}")
            v = a.reshape(a.shape[0], -1)[:, self._pix].astype(np.float64)
            c = (self._M.T @ v.T).T.reshape(a.shape[0], self.n_eta, len(self.rings))
            out[i:i + a.shape[0]] = c if raw else c * self.gain
        return out[0] if single else out

    def __repr__(self):
        return (f"RingBinner({len(self.rings)} rings x {self.n_eta} eta bins, {self._pix.size} live pixels, "
                f"solid_angle={self.solid_angle}, polarization_factor={self.polarization_factor})")
