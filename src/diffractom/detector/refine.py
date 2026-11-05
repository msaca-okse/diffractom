"""Refinement of the detector-layer parameters of a raw-detector model from the counts (the texture coefficients and
the background held fixed): Levenberg-Marquardt on the Poisson deviance with the Gauss-Newton matrix of
RawGradients.detector, the cells rebuilt from the parameters after every step.

Parameters (names in `free`):
    "U", "V", "W", "X", "Y"        pseudo-Voigt widths (PseudoVoigtProfiles)
    "shift:r" or "shifts"          the profile centre of ring r (or of all rings), radians
    "lattice"                      lattice parameters through a constraint (lattice = lattice0 + C p, e.g. cubic: one
                                   parameter, the a = b = c length); the profile centres follow the Bragg angles
    geometry names                 DetectorGeometry parameters (dist, poni1, poni2, rot1..3, p0..p5, phi0, phi1,
                                   parallax = sensor depth); the pixels' two-theta and eta are recomputed
    "scale:r" or "scales"          ring scales;  "B": a Debye-Waller factor on the ring scales (A^2)
    "kappa"                        the scale of the first-order sample-position parallax term (RawDetectorModel)
    "slab_scale"                   the scale of the depth slabs' parallax shifts (set_depth_slabs; 1 = the nominal
                                   geometry: a value away from 1 points to a wrong distance or depth frame)
As in DIALS: restraints (Gaussian priors on parameter values), parameter correlations and standard errors from the
inverse Gauss-Newton matrix (the deviance is the negative log-likelihood up to a constant), and parameters the data
cannot determine can be held fixed automatically (auto_fix: standard error above the given scale).
The operator's Bragg angles (pole-figure geometry) are not moved with the lattice: the ring position on the detector
is the sensitive part; RawGradients.pf(groups=("two_theta",)) gives the rest if needed.
"""
import numpy as np

from .cells import DetectorCells
from .geometry import GEOMETRY_PARAMETERS, DetectorPixels
from .gradients import Derivative, RawGradients, correlations, ring_scales_debye_waller, ring_two_theta

PV = ("U", "V", "W", "X", "Y")
LATTICE_CONSTRAINTS = {
    "cubic": np.array([[1, 1, 1, 0, 0, 0]], np.float64).T,
    "tetragonal": np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], np.float64).T,
    "hexagonal": np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], np.float64).T,
    "orthorhombic": np.eye(6)[:, :3],
    "monoclinic": np.eye(6)[:, [0, 1, 2, 4]],
    "triclinic": np.eye(6),
}


class DetectorRefinement:
    """model: RawDetectorModel / DenseRawDetectorModel (its cells are replaced); geometry: DetectorGeometry of the
    pixels (needed for geometry parameters); pixels: DetectorPixels (index, factor, extents; the angles are
    recomputed from the geometry when it is refined); profiles: PseudoVoigtProfiles; cells_kwargs: n_eta,
    eta_angle_range, cell_of_pixel (fixed_cells=True is set: the cell numbering must not change); ring_scales: the
    base ring scales s0; lattice: dict(hkl=(R, 3) one reflection per ring, params=(6,), system="cubic" or C=(6, m),
    wavelength=A); B0: starting Debye-Waller B (with "B" free); free: parameter names (module docstring);
    priors: {name: (target, sigma)} for scalar parameters (B and kappa absolute, the others as offsets from the
    start); auto_fix: None or {name: scale} (a parameter whose standard error exceeds its scale is held fixed)."""

    def __init__(self, model, pixels, profiles, cells_kwargs, free, geometry=None, ring_scales=None, lattice=None,
                 B0=0.0, priors=None, auto_fix=None, chunk=1 << 22):
        self.model = model
        self.rg = RawGradients(model, chunk=chunk)
        self.pix0, self.geo0 = pixels, geometry
        self.prof0 = profiles
        self.ckw = {**cells_kwargs, "fixed_cells": True}
        R = profiles.n_rings
        self.R = R
        self.s0 = np.ones(R) if ring_scales is None else np.asarray(ring_scales, np.float64).copy()
        self.lat = None
        if lattice is not None:
            C = lattice.get("C")
            if C is None:
                C = LATTICE_CONSTRAINTS[lattice.get("system", "cubic")]
            self.lat = dict(hkl=np.asarray(lattice["hkl"], np.float64), p0=np.asarray(lattice["params"], np.float64),
                            C=np.asarray(C, np.float64), wl=float(lattice["wavelength"]))
            self.lat["tt0"] = ring_two_theta(self.lat["hkl"], self.lat["p0"], self.lat["wl"])[0]
        self.names = []                  # (name, size)
        for n in free:
            if n == "shifts":
                self.names += [(f"shift:{r}", 1) for r in range(R)]
            elif n == "scales":
                self.names += [(f"scale:{r}", 1) for r in range(R)]
            elif n == "lattice":
                if self.lat is None:
                    raise ValueError("'lattice' needs lattice=")
                self.names.append(("lattice", self.lat["C"].shape[1]))
            elif n == "slab_scale":
                if model.slabs is None:
                    raise ValueError("'slab_scale' needs depth slabs (model.set_depth_slabs)")
                self.names.append((n, 1))
            elif n in PV or n in ("B", "kappa") or n.startswith("shift:") or n.startswith("scale:"):
                self.names.append((n, 1))
            elif n in GEOMETRY_PARAMETERS:
                if geometry is None:
                    raise ValueError(f"geometry parameter {n!r} needs geometry=")
                self.names.append((n, 1))
            else:
                raise ValueError(f"unknown parameter {n!r}")
        if any(n == "B" for n, _ in self.names) and any(n.startswith("scale:") for n, _ in self.names):
            raise ValueError("'B' and free ring scales are degenerate: refine one of them")
        self.values = {n: (np.zeros(k) if n == "lattice" else 0.0) for n, k in self.names}
        self.B = float(B0)
        self.kappa0 = None if model.parallax is None else float(model.parallax["kappa"])
        self.slab_sign0 = None if model.slabs is None else float(model.slabs["sign"])
        self.priors = dict(priors or {})
        self.auto_fix = auto_fix
        self.history = []
        self.rebuild()

    # ------------------------------------------------------------------ state -> model
    def _labels(self):
        out = []
        for n, k in self.names:
            out += [n] if k == 1 else [f"{n}[{i}]" for i in range(k)]
        return out

    def vector(self):
        return np.concatenate([np.atleast_1d(self.values[n]) for n, _ in self.names]) if self.names else np.zeros(0)

    def _set_vector(self, v):
        i = 0
        for n, k in self.names:
            self.values[n] = v[i:i + k].copy() if n == "lattice" else float(v[i])
            i += k

    def state(self):
        """The current parameters: pV, shifts, lattice, geometry, ring scales, kappa (absolute values)."""
        v = self.values
        p = {k: self.prof0.p[k] + v.get(k, 0.0) for k in PV}
        shifts = self.prof0.shifts.copy()
        for r in range(self.R):
            shifts[r] += v.get(f"shift:{r}", 0.0)
        lat = None
        if self.lat is not None:
            lat = self.lat["p0"] + self.lat["C"] @ np.atleast_1d(v.get("lattice", np.zeros(self.lat["C"].shape[1])))
            shifts = shifts + ring_two_theta(self.lat["hkl"], lat, self.lat["wl"])[0] - self.lat["tt0"]
        scales = self.s0.copy()
        for r in range(self.R):
            scales[r] += v.get(f"scale:{r}", 0.0)
        B = self.B + v.get("B", 0.0)
        if any(n == "B" for n, _ in self.names) or self.B:
            scales = ring_scales_debye_waller(self.prof0.centres, self._wl_any(), B, scales)[0]
        geo = None
        if self.geo0 is not None:
            geo = self.geo0.copy(**{n: self.geo0.params[n] + v[n] for n, _ in self.names if n in GEOMETRY_PARAMETERS})
        kappa = None if self.kappa0 is None else self.kappa0 + v.get("kappa", 0.0)
        slab = None if self.slab_sign0 is None else self.slab_sign0 * (1.0 + v.get("slab_scale", 0.0))
        return dict(pv=p, shifts=shifts, lattice=lat, scales=scales, B=B, geometry=geo, kappa=kappa, slab_sign=slab)

    def _wl(self):
        wl = self.geo0.params.get("wavelength") if self.geo0 is not None else None
        if wl is None or not np.isfinite(wl):
            raise ValueError("'B' needs the wavelength (lattice= or geometry with a wavelength)")
        return wl * 1e10

    def rebuild(self):
        """Cells (and parallax weights) of the current parameters into the model."""
        st = self.state()
        self.prof = self.prof0.copy(**st["pv"])
        self.prof.shifts = st["shifts"].copy()
        px = self.pix0
        if any(n in GEOMETRY_PARAMETERS for n, _ in self.names):
            tt, eta = st["geometry"].angles(px.index)
            px = DetectorPixels(tt, eta, px.factor, px.index, px.shape, px.eta_extent, px.two_theta_extent)
        self.pix = px
        self.cells = DetectorCells(px, self.prof, ring_scales=np.maximum(st["scales"], 0.0), **self.ckw)
        m = self.model
        m.cells = self.cells
        if m.parallax is not None:
            m.parallax["kappa"] = st["kappa"]
        if m.slabs is not None:
            m.slabs["sign"] = st["slab_sign"]
        m._upload_cells()
        return st

    # ------------------------------------------------------------------ derivatives
    def derivatives(self):
        """Derivative list of the free parameters at the current state (per slab with depth slabs)."""
        st = self.state()
        slabs = self.model.slabs
        cl = slabs["cells"] if slabs is not None else [self.cells]
        pack = (lambda vals: list(vals)) if slabs is not None else (lambda vals: vals[0])
        out = []
        shift_d = {}

        def sd(r):
            if r not in shift_d:
                shift_d[r] = [c.profile_derivative("shift", r) for c in cl]
            return shift_d[r]
        geo_names = [n for n, _ in self.names if n in GEOMETRY_PARAMETERS]
        if geo_names:
            dtt, deta = st["geometry"].jacobian(self.pix0.index, geo_names)
        for n, k in self.names:
            if n in PV:
                out.append(Derivative("W", pack([c.profile_derivative(n) for c in cl])))
            elif n.startswith("shift:"):
                out.append(Derivative("W", pack(sd(int(n.split(":")[1])))))
            elif n == "lattice":
                dtt_lat = ring_two_theta(self.lat["hkl"], st["lattice"], self.lat["wl"])[1] @ self.lat["C"]   # (R, m)
                for i in range(k):
                    out.append(Derivative("W", pack([sum(dtt_lat[r, i] * sd(r)[j] for r in range(self.R))
                                                     for j in range(len(cl))])))
            elif n in GEOMETRY_PARAMETERS:
                out.append(Derivative("W", pack([c.geometry_derivative(dtt[n], deta[n]) for c in cl])))
            elif n.startswith("scale:"):
                r = int(n.split(":")[1])
                e = np.zeros(self.R)
                e[r] = 1.0
                if self.B or any(m == "B" for m, _ in self.names):
                    e = e * ring_scales_debye_waller(self.prof0.centres, self._wl_any(), st["B"], np.ones(self.R))[0]
                out.append(Derivative("W", pack([c.scale_derivative(e) for c in cl])))
            elif n == "B":
                base = self.s0 + np.array([self.values.get(f"scale:{r}", 0.0) for r in range(self.R)])
                ds = ring_scales_debye_waller(self.prof0.centres, self._wl_any(), st["B"], base)[1]
                out.append(Derivative("W", pack([c.scale_derivative(ds) for c in cl])))
            elif n == "slab_scale":
                g = slabs["g"]
                out.append(Derivative("W", [self.slab_sign0 * dj * sum(g[r] * sd(r)[j] for r in range(self.R))
                                            for j, dj in enumerate(slabs["depths"])]))
            elif n == "kappa":
                if slabs is not None:
                    raise ValueError("'kappa' is the first-order parallax scale: not with depth slabs")
                out.append(Derivative("W1", self.model.parallax["w1_base"]))
        return out

    def _wl_any(self):
        return self.lat["wl"] if self.lat is not None else self._wl()

    def _priors(self):
        out = []
        i = 0
        for n, k in self.names:
            if n in self.priors and k == 1:
                target, sig = self.priors[n]
                cur = self.state()
                val = {"B": cur["B"], "kappa": cur["kappa"],
                       "slab_scale": None if cur["slab_sign"] is None else cur["slab_sign"] / self.slab_sign0}.get(n)
                if val is None:
                    val = self.values[n]        # offsets from the start for the other parameters
                out.append((i, val - target, sig))
            i += k
        return out

    # ------------------------------------------------------------------ steps
    def step(self, x, beta=None, lam=1e-2, max_tries=4):
        """One LM step at fixed (x, beta). Returns (new lam, info dict). The model keeps the accepted cells."""
        rg = self.rg
        f0 = rg.evaluate(x, beta, data_space=False)
        g, H = rg.detector(self.derivatives(), priors=self._priors())
        free = np.arange(len(g))
        if self.auto_fix:
            se = 1.0 / np.sqrt(np.maximum(np.diag(H), 1e-300))
            scale = np.array([self.auto_fix.get(lb.split("[")[0], np.inf) for lb in self._labels()])
            free = np.flatnonzero(se <= scale)
        v0 = self.vector()
        prior_f = sum(0.5 * (off / sig) ** 2 for _, off, sig in self._priors())
        D = np.sqrt(np.maximum(np.diag(H)[free], 1e-300))
        Hn = H[np.ix_(free, free)] / D[:, None] / D[None, :]
        info = dict(f0=f0 + prior_f, labels=self._labels(), grad=g, H=H, free=free)
        for t in range(max_tries):
            lt = lam * 10 ** t
            dv = np.zeros_like(v0)
            dv[free] = -np.linalg.solve(Hn + lt * np.eye(len(free)), g[free] / D) / D
            self._set_vector(v0 + dv)
            self.rebuild()
            f1 = rg.evaluate(x, beta, data_space=False) + sum(0.5 * (off / sig) ** 2 for _, off, sig in self._priors())
            if f1 < f0 + prior_f:
                info.update(f1=f1, lam=lt, step=dv, accepted=True)
                self.history.append(info)
                return max(lt / 10, 1e-6), info
        self._set_vector(v0)
        self.rebuild()
        info.update(f1=f0 + prior_f, lam=lam * 10 ** max_tries, step=np.zeros_like(v0), accepted=False)
        self.history.append(info)
        return lam * 10 ** max_tries, info

    def fit(self, x, beta=None, n_steps=10, lam=1e-2, tol=1e-9, callback=None):
        """LM steps until the relative decrease is below tol (or n_steps). Returns the last info."""
        info = None
        for _ in range(int(n_steps)):
            lam, info = self.step(x, beta, lam)
            if callback is not None:
                callback(self, info)
            if not info["accepted"] or (info["f0"] - info["f1"]) <= tol * abs(info["f0"]):
                break
        return info

    def report(self, info=None):
        """Standard errors, correlations and condition number from the last step's Gauss-Newton matrix."""
        info = info or self.history[-1]
        H = info["H"]
        corr, cond = correlations(H)
        cov = np.linalg.pinv(H)
        return dict(labels=info["labels"], values=self.vector(), se=np.sqrt(np.maximum(np.diag(cov), 0.0)),
                    corr=corr, cond=cond, state=self.state())
