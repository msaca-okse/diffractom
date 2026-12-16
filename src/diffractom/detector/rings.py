"""From detector frames to ring data: the ring table (integration windows) and the binning of frames into
(eta bin, ring) cells with pyFAI's geometry.

diffractom's Poisson loss reads a data value b as b / gain photons (``Poisson(b, gain=...)``). The binner sums the
counts of the live pixels of each cell and returns them in that convention: b = counts x gain, with
gain = 1 / (live fraction of the cell x mean solid angle x polarization of its live pixels). So b is corrected for the
detector's response and for masked pixels (the model sees a full, uniform cell), and b / gain is exactly the photon
count, which keeps the noise model right. ``raw=True`` returns the counts themselves. Cells with too few live pixels
get weight 0 (``RingBinner.weights``). Do not divide the data by a beam monitor without multiplying the gain by the
same factor (a data-shaped gain), and do not apply other normalizations.

The model predicts diffraction only. What lies under the rings besides it (air, Compton and thermal diffuse
scattering, fluorescence, electronic noise) is measured beside them: ``binner(frames, background=True)`` also returns
the expected background of every cell, from the counts in a window on each side of the ring
(``RingTable.side_windows``). It is a fixed weighted sum of those counts, so it does not need empty places between
diffraction spots: a powder and a few large grains with the same mean radial profile get the same background.

What stays with the user: reading the frames (file layout and motor names differ between beamlines), sorting the
frames of each scan by rotation angle (scans that run backwards), and choosing the rings.

Example::

    import pyFAI, diffractom as dt
    ai = pyFAI.load("calibration.poni")
    material = dt.Material.from_cif("phase.cif", energy_keV=65.0)
    material.compute_reflections(q_max=...)
    rings = dt.RingTable.from_material(material, half_width=np.deg2rad(0.05), two_theta_max=np.deg2rad(20))
    profile = ai.integrate1d(mean_frame, 4000, unit="2th_rad", mask=mask)       # the mean of many frames
    binner = dt.RingBinner(ai, rings, n_eta=360, mask=mask, rotation_axis="up", rows="up", columns="right",
                           side_windows=rings.side_windows(profile))
    b, background = binner(frames, background=True)      # (n_frames, n_eta, n_rings), b / binner.gain = photon counts
    cfg.update(binner.cfg)                  # eta_0_direction, eta_sign, eta_angles, wavelength
    op = dt.SinglePhaseForwardOperator(cfg=cfg, material=material, grid=grid, rings=rings.operator_rings(material))
    loss = dt.Poisson(b, gain=binner.gain, weights=binner.weights, background=background)
"""
from __future__ import annotations

import json

import numpy as np

__all__ = ["RingTable", "RingBinner"]


def _ring_box(a, half, axis=0):
    """Sum over 2 half + 1 neighbors along a periodic axis (the azimuth)."""
    if half == 0:
        return np.asarray(a, np.float64)
    n = a.shape[axis]
    a = np.moveaxis(np.asarray(a, np.float64), axis, 0)
    c = np.cumsum(np.concatenate([a[-half - 1:], a, a[:half]]), axis=0)
    return np.moveaxis(c[2 * half + 1:] - c[:n], 0, axis)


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

    def side_windows(self, profile=None, width=None, margin=None, max_distance=None, avoid=None):
        """(N, 2, 2) radians: for every ring a window below and one above it (lo, hi each) that hold background only.
        RingBinner measures the background there and interpolates it linearly in two-theta to the ring.

        profile : (two_theta in radians, intensity), the radial profile of the mean frame (e.g. pyFAI's
            ``ai.integrate1d(mean_frame, 4000, unit="2th_rad", mask=mask)``). Recommended: of all pairs of windows
            within max_distance, one on each side, the pair whose connecting line is lowest at the ring is taken. That
            keeps out of peaks, those of the table and those that are not in it (another phase, weak families), and
            of broad peak tails, and it also works where the rings are too crowded for free space beside each.
            Without it: the nearest place on each side that is free of the table's windows.
        width : of each side window (default: half the ring's window).
        margin : distance kept from the ring's own window, for the peak tails; without a profile from every window of
            the table (default: the width of that window; with a profile a quarter of it).
        max_distance : between a ring window's edge and the far edge of its side window (default: 3 x the ring's
            window). Small, because the background is taken as a straight line in between. Without a profile, a side
            that has no free place so close takes the nearest one within 5 x this distance.
        avoid : (M, 2) radians, or a RingTable: more two-theta ranges to stay out of, e.g. the full table when this
            one holds only the fitted rings and there is no profile.

        A side without a free place is NaN: the other side's level is then used as is. A ring with none raises."""
        win = self.windows
        full = win[:, 1] - win[:, 0]
        m = (full if profile is None else 0.25 * full) if margin is None else np.full(len(win), float(margin))
        block = [np.stack([win[:, 0] - m, win[:, 1] + m], 1) if profile is None else np.empty((0, 2))]
        if avoid is not None:
            block.append(avoid.windows if isinstance(avoid, RingTable) else np.asarray(avoid, np.float64).reshape(-1, 2))
        block = np.concatenate(block)
        out = np.full((len(win), 2, 2), np.nan)
        if profile is not None:
            t, y = (np.asarray(v, np.float64) for v in tuple(profile)[:2])
            ok = np.isfinite(y)
            t, y = t[ok], y[ok]
            if len(t) < 2 or np.any(np.diff(t) <= 0):
                raise ValueError("profile: two_theta must increase")
            c = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])
            mean = lambda a, b: (np.interp(b, t, c) - np.interp(a, t, c)) / (b - a)
        for k, (lo, hi) in enumerate(win):
            wd = 0.5 * full[k] if width is None else float(width)
            reach = 3.0 * full[k] if max_distance is None else float(max_distance)
            d = m[k] + np.arange(0.0, max(5.0 * reach - m[k] - wd, 0.0) + 1e-12, wd / 8.0)      # start positions
            cand = []
            for a in (lo - d - wd, hi + d):                                         # nearest first
                free = np.all((a[:, None] + wd <= block[None, :, 0] + 1e-12) | (a[:, None] >= block[None, :, 1] - 1e-12), 1) & (a > 0)
                if profile is not None:
                    free &= (a >= t[0]) & (a + wd <= t[-1])
                near = free & (d + wd <= reach + 1e-12)
                cand.append(a[near] if near.any() else a[free][:1])
            if not (len(cand[0]) or len(cand[1])):
                raise ValueError(f"ring {self.rings[k]['hkl']}: no free side window within {np.rad2deg(5 * reach):.3f} deg; "
                                 "change width, margin or max_distance, or drop the ring")
            if profile is None:
                pick = [a[:1] for a in cand]
            elif len(cand[0]) and len(cand[1]):
                ya, yb = (mean(a, a + wd) for a in cand)
                x0 = 0.5 * (lo + hi)
                xa, xb = cand[0] + 0.5 * wd, cand[1] + 0.5 * wd
                line = (ya[:, None] * (xb[None] - x0) + yb[None] * (x0 - xa[:, None])) / (xb[None] - xa[:, None])
                i, j = np.unravel_index(np.argmin(line), line.shape)
                pick = [cand[0][i:i + 1], cand[1][j:j + 1]]
            else:
                pick = [a[np.argmin(mean(a, a + wd))][None] if len(a) else a for a in cand]
            for side, a in enumerate(pick):
                if len(a):
                    out[k, side] = a[0], a[0] + wd
        return out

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
    side_windows : (N, 2, 2) radians, where the background beside each ring is measured, for
        ``binner(frames, background=True)``: ``rings.side_windows(profile=...)`` with the measured mean profile. Look
        at them on that profile once: a peak of another phase inside one is counted as background.
    background_eta_width : radians; the side counts of a frame are averaged over this range of azimuth (default 30
        degrees). The background is a few counts per cell and is used as if it were known, so it should rest on many
        more counts than one cell holds; it varies slowly with azimuth once solid angle and polarization are divided out.

    Attributes: ``gain`` (n_eta, n_rings) = 1 / (live fraction x mean pixel factor of the live pixels) (1 where the
    cell has no live pixel; data / gain = photon counts), ``weights`` (n_eta, n_rings) 0/1, ``coverage`` (live fraction), ``n_pixels`` (pixels per
    cell, live or not), ``factor`` (mean solid angle x polarization of the live pixels), ``chi`` (bin centers,
    radians), ``cfg`` (eta_0_direction, eta_sign, eta_angles, wavelength for the operator's cfg: use all of them).
    """

    def __init__(self, ai, rings, n_eta, *, rotation_axis, rows=None, columns=None, origin=None, mask=None, solid_angle=True,
                 polarization_factor=0.99, min_coverage=0.9, shape=None, side_windows=None,
                 background_eta_width=np.deg2rad(30)):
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
        self._side, self.side_windows = None, None
        if side_windows is not None:
            self._build_sides(side_windows, float(background_eta_width), tth, factor,
                              np.isfinite(chi) & (factor > 0) & (True if mask is None else ~m.ravel()), e, ring)

    def _build_sides(self, windows, width, tth, factor, live, e, ring):
        """The side windows' pixel sums and the fixed weights that turn them into the background of the cells."""
        from scipy import sparse
        NR, NE = len(self.rings), self.n_eta
        w = np.asarray(windows, np.float64)
        if w.shape != (NR, 2, 2):
            raise ValueError(f"side_windows of shape {w.shape}, expected {(NR, 2, 2)}")
        pix, col = [], []
        for k in range(NR):
            for s in range(2):
                if np.isfinite(w[k, s]).all():
                    p = np.flatnonzero(live & (tth >= w[k, s, 0]) & (tth < w[k, s, 1]))
                    pix.append(p); col.append((e[p] * NR + k) * 2 + s)
        pix, col = np.concatenate(pix), np.concatenate(col)
        self._side_pix, row = np.unique(pix, return_inverse=True)
        M = sparse.csr_matrix((np.ones(pix.size), (row.ravel(), col)), shape=(self._side_pix.size, NE * NR * 2))
        shape = (NE, NR, 2)
        G = (M.T @ factor[self._side_pix]).reshape(shape)                            # sum of the pixel factors
        T = (M.T @ (factor * tth)[self._side_pix]).reshape(shape)
        half = max(0, int(np.floor(0.5 * width / (2 * np.pi / NE) + 1e-9)))
        need = self.coverage > 0
        n_eta_avg = np.zeros((NE, NR), np.int64)
        Gs, Ts = np.zeros(shape), np.zeros(shape)
        todo = need.copy()
        used = (G > 0).any(0)                                                        # (NR, 2) sides with live pixels
        while True:                        # cells without live pixels on both sides in their azimuth range: a wider one
            h = min(half, (NE - 1) // 2)
            g, t = _ring_box(G, h), _ring_box(T, h)
            new = todo & used.any(1)[None] & ((g > 0) | ~used[None]).all(2)
            Gs[new], Ts[new], n_eta_avg[new] = g[new], t[new], h
            todo &= ~new
            if not todo.any() or h == (NE - 1) // 2:
                break
            half = 2 * half + 1
        if todo.any():
            raise ValueError(f"rings {np.flatnonzero(todo.any(0)).tolist()}: no live pixel in their side windows")
        has = Gs > 0
        ts = Ts / np.where(has, Gs, 1.0)
        cell = e[self._pix] * NR + ring[self._pix]
        F = np.bincount(cell, factor[self._pix], minlength=NE * NR).reshape(NE, NR)
        t0 = np.bincount(cell, (factor * tth)[self._pix], minlength=NE * NR).reshape(NE, NR) / np.where(F > 0, F, 1.0)
        a = np.where(has.all(2), (ts[..., 1] - t0) / np.where(has.all(2), ts[..., 1] - ts[..., 0], 1.0), has[..., 0].astype(float))
        share = np.stack([a, 1.0 - a], 2) * has
        # expected counts under the ring cell per count summed on each side, times the gain: the data's units
        self._side = dict(M=M, half=n_eta_avg, weight=share / np.where(has, Gs, 1.0) * (F * self.gain)[..., None])
        self.side_windows = w

    @property
    def eta_angles(self):
        return self.cfg["eta_angles"]

    def __call__(self, frames, chunk=16, dtype=np.float32, raw=False, background=False):
        """(n, n_eta, n_rings) per frame: the counts of the live pixels of each cell times the gain (the data for
        ``Poisson(b, gain=self.gain)``), or with raw=True the counts themselves. frames: (n, H, W) or (H, W), any
        array-like that slices (e.g. an h5py dataset), read chunk frames at a time; counts are summed in float64.

        background=True: returns (b, background), the background in the units of b, for ``Poisson(b, ...,
        background=background)``. It is the expected count level under each ring from the side windows of the same
        frame, linear in the counts: whatever is done to b afterwards (summing frames, merging azimuth bins, a factor
        per ring) is done to it too, and it may be averaged over neighboring rotation angles to lower its noise."""
        single = np.ndim(frames) == 2
        if single:
            frames = np.asarray(frames)[None]
        n = len(frames)
        out = np.empty((n, self.n_eta, len(self.rings)), dtype)
        if background:
            if self._side is None:
                raise ValueError("background=True needs RingBinner(..., side_windows=rings.side_windows(profile=...)): "
                                 "where the background beside the rings is measured")
            bg = np.empty(out.shape, dtype)
        for i in range(0, n, chunk):
            a = np.asarray(frames[i:i + chunk])
            if a.shape[1:] != self.shape:
                raise ValueError(f"frames of shape {a.shape[1:]}, the binner was built for {self.shape}")
            v = a.reshape(a.shape[0], -1)[:, self._pix].astype(np.float64)
            c = (self._M.T @ v.T).T.reshape(a.shape[0], self.n_eta, len(self.rings))
            out[i:i + a.shape[0]] = c if raw else c * self.gain
            if background:
                v = a.reshape(a.shape[0], -1)[:, self._side_pix].astype(np.float64)
                g = self._background((self._side["M"].T @ v.T).T.reshape(a.shape[0], self.n_eta, len(self.rings), 2))
                bg[i:i + a.shape[0]] = g / self.gain if raw else g
        if background:
            return (out[0], bg[0]) if single else (out, bg)
        return out[0] if single else out

    def _background(self, side):
        """side (n, n_eta, n_rings, 2), the side windows' counts -> (n, n_eta, n_rings) in the units of the data."""
        half, w = self._side["half"], self._side["weight"]
        out = np.zeros(side.shape[:3])
        for h in np.unique(half):
            out += np.where(half == h, (_ring_box(side, int(h), axis=1) * w).sum(-1), 0.0)
        return out

    def __repr__(self):
        return (f"RingBinner({len(self.rings)} rings x {self.n_eta} eta bins, {self._pix.size} live pixels, "
                f"solid_angle={self.solid_angle}, polarization_factor={self.polarization_factor})")
