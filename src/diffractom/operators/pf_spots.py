"""
The PF matrix of SinglePhaseForwardOperator from spot parameters (pf_mode="spots"): nothing but a list of spots is
stored, and the entries are computed in the PF products (pf_spots.cl).

A spot is a signed pole (+-poles[k, a]) of a ring over the rotation bins where it is within the kernel's cut of the
diffraction cone (an interval of omega, from the pole and the geometry in closed form). Along the spot the exact
amplitude exp(-(1 - cos psi) / sigma^2) (psi: the pole's distance from the cone) and the azimuth phi of its closest
approach are evaluated at the omega quadrature nodes of each bin; the azimuthal profile is the exact kernel's
Gaussian approximation (width sigma / sqrt(A), cut where the exact kernel is cut), integrated over the eta bins in
closed form. Compared with the dense or sparse PF (quadrature over eta), this is the same model up to that
approximation (prototype, README example: 0.05 % relative to a converged quadrature, sigma 0.4-2.4 deg).

The spots are listed in chunks of at most NR rotation bins, in two layouts per orientation batch: by orientation
(adjoint: row (r, k) gathers its chunks) and by (first bin, ring), sorted by the eta bin c0 of the chunk's center
(forward: row (r, c, ring) gathers the chunks within LC eta bins). Memory: ~16 bytes per chunk (README example:
~70 chunks per orientation; Al1050: ~600), instead of 6-12 bytes per non-zero of the sparse modes.
"""
import time
import weakref
from pathlib import Path

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray
from scipy.spatial.transform import Rotation

from .single_phase.constants import SPMM_TY

NR_DEFAULT = 8          # rotation bins per chunk
_PROGRAMS = {}
SPOTS_NYA = 4          # y lines per lane in spots_adjoint_g (the kernel's SPOTS_NYA default)


def _node_weights(op):
    """(S,) weights of the omega nodes of a bin (summing to 1)."""
    S = int(op.N_Omega_subdivisions)
    if op.quad_weights_cpu is None:
        return np.full(S, 1.0 / S)
    return np.asarray(op.quad_weights_cpu, np.float64).reshape(S, int(op.N_eta_subdivisions)).sum(axis=1)


def _sinusoid(n, kd, d):
    """(alpha, beta, gamma) of f(w) = (R(w) n).d = alpha cos w + beta sin w + gamma, R(w) = Rotation.from_rotvec(w kd)
    (the probed directions are R(w)^T v0, so n.v = (R(w) n).v0)."""
    kn = n @ kd
    kxn = np.cross(kd, n)
    gam = kn * (kd @ d)
    return n @ d - gam, kxn @ d, gam


def _rot(n, w, kd):
    c, s = np.cos(w)[:, None], np.sin(w)[:, None]
    return n * c + np.cross(kd, n) * s + kd * (n @ kd)[:, None] * (1 - c)


class SpotPF:
    """Spot lists of the orientation batches of an operator and the PF products computed from them."""

    @staticmethod
    def usable(op):
        """Whether pf_mode "spots" can represent this operator (else the constructor raises)."""
        R, S = int(op.N_Omega), int(op.N_Omega_subdivisions)
        if R > 65535 or op.N_axes > 32767:
            return False
        nodes = np.asarray(op.angles_subdivided, np.float64).reshape(R, S)
        lo, hi = nodes.min(axis=1), nodes.max(axis=1)
        return R <= 1 or bool(np.all(np.diff(lo) > 0) and np.all(np.diff(hi) > 0)) or SpotPF._decreasing(nodes)

    @staticmethod
    def _decreasing(nodes):
        """Whether the bins' node ranges decrease strictly (a scan in the negative sense)."""
        lo, hi = nodes.min(axis=1), nodes.max(axis=1)
        return len(nodes) > 1 and bool(np.all(np.diff(lo) < 0) and np.all(np.diff(hi) < 0))

    def __init__(self, op, nr=NR_DEFAULT, local=False):
        self.op = weakref.proxy(op)
        q = self.q = op.queue
        self.nr = int(nr)
        self.local = bool(local)     # the local-basis operator's variant: strips in, strips out (SPOTS_LOCAL)
        R, S = int(op.N_Omega), int(op.N_Omega_subdivisions)
        if R > 65535:
            raise ValueError("pf_mode='spots' supports up to 65535 rotation bins")
        if op.N_axes > 32767:
            raise ValueError("pf_mode='spots' supports up to 32767 pole axes")
        self.kd, self.d0, self.d90, self.p0 = (np.asarray(v, np.float64) for v in
                                               (op.rotation_axis, op.eta_0_direction, op.eta_90_direction,
                                                op.beam_direction))
        nodes = np.asarray(op.angles_subdivided, np.float64).reshape(R, S)
        # decreasing eta angles (e.g. a left-handed pair of eta directions upgraded to 0.4 keys): eta' = -eta about
        # d90' = -d90 (phi' = -phi), the bins in the same order; the kernels need increasing eta
        e0, e1 = (float(v) for v in op.eta_angle_range)
        self.eta_flipped = e1 < e0
        if self.eta_flipped:
            self.d90, e0, e1 = -self.d90, -e0, -e1
        # decreasing angles: the same rotations as the increasing angles -w about -kd (Rotation.from_rotvec(w kd));
        # the spot intervals and bin runs below need increasing angles
        self.flipped = self._decreasing(nodes)
        if self.flipped:
            nodes, self.kd = -nodes, -self.kd
        self.span = np.stack([nodes.min(axis=1), nodes.max(axis=1)], axis=1)
        if R > 1 and not (np.all(np.diff(self.span[:, 0]) > 0) and np.all(np.diff(self.span[:, 1]) > 0)):
            raise NotImplementedError("pf_mode='spots' needs increasing rotation angles")
        Rm = Rotation.from_rotvec(nodes.reshape(-1)[:, None] * self.kd).as_matrix()
        frames = np.concatenate([np.einsum("oij,i->oj", Rm, v) for v in (self.d0, self.d90, self.p0)], axis=1)
        theta = (op.axis_two_theta_cpu if op.reflection_two_theta
                 else np.asarray(op.two_theta_peaks)[self._axis_ring()]).astype(np.float64) / 2.0
        self.theta = theta
        self.C, self.P = int(op.N_eta), int(op.N_peaks)
        self.e_lo, self.de = e0, (e1 - e0) / self.C
        self.full = abs((e1 - e0) - 2 * np.pi) < 1e-6
        self.cut = 6.0 if op.pf_cutoff_sigma is None else float(op.pf_cutoff_sigma) ** 2 / 2
        dev = lambda a, t=np.float32: clarray.to_device(q, np.ascontiguousarray(a, dtype=t))
        self.frames = dev(frames)
        self.ow = dev(_node_weights(op))
        self.ax_th, self.ax_ct = dev(theta), dev(np.cos(theta))
        self.ax_ring = dev(self._axis_ring(), np.int32)
        self.sigma_gpu = dev(op.sigma_cpu)
        self.S = S
        self.ty = 40               # translations per work-item (y tile) in the forward kernels
        self.ty_a = SPMM_TY        # in the adjoint kernels
        self.trim = True           # adjoint: eta loops over the spot's support only (spot_bins)
        self.edge = True           # "vt" / "t": one erf per bin edge (SPOTS_EDGE)
        # forward: "simple", "tiled", "local" (entry lists), "v" (entries by candidate), "vt" (v with the sinogram
        # transposed: translations contiguous) or "vt2" (vt, several y tiles per work-group sharing the entries);
        # adjoint: "simple", "local" (entry lists), "t" (data transposed) or "g" (t with one work-group per
        # orientation and row: entries once, coalesced reads). Al1050 OB12 on an L40S: vt2 / g 0.25 / 0.16 s per
        # product, vt / t 0.38 / 0.28 s (prototypes/pf_spots/ab_spots.py).
        self.fwd_variant, self.adj_variant = "vt2", "g"
        self.nyt_max = 4           # vt2: y tiles per work-group (at most; entries computed once per group)
        self.nya = SPOTS_NYA       # g: y lines per lane (a work-group covers ls_g * nya lines)
        self._build_kernels()
        self.batches = []
        self._scr, self._dT_key = {}, None
        self.scratch_bytes = 256 * 2**20    # transposed operands: rows in blocks of at most this size
        self.n_spots = self.n_chunks = 0

    def frame_derivatives(self, groups):
        """Derivatives of the node frames (R S, 9; the rows f0, f1, f2 of self.frames) with respect to the eta offset
        (eta <- eta + offset) and the two tilts of the rotation axis (about ReferenceModel.e_tilt of the operator's
        axis), as differentiable.reference defines them; for PFGradient."""
        from ..differentiable.reference import perp_basis
        op = self.op
        nodes = np.asarray(op.angles_subdivided, np.float64).reshape(-1)
        k0 = np.asarray(op.rotation_axis, np.float64)
        Rm = Rotation.from_rotvec(nodes[:, None] * k0).as_matrix()          # the matrices of self.frames
        T = lambda v: np.einsum("oij,i->oj", Rm, v)
        dirs = (self.d0, self.d90, self.p0)                                 # d90: flipped with eta_flipped
        out = {}
        if "eta_offset" in groups:
            s = -1.0 if self.eta_flipped else 1.0
            out["eta_offset"] = np.concatenate([T(s * self.d90), T(-s * self.d0), np.zeros((len(nodes), 3))], axis=1)
        if "axis_tilt" in groups:
            for i, e in enumerate(perp_basis(k0)):
                out[("axis_tilt", i)] = np.concatenate([np.cross(e, T(v)) - T(np.cross(e, v)) for v in dirs], axis=1)
        return out

    def _build_kernels(self, source=None):
        """Compile the products (forward kernels with SPMM_TY = ty, adjoint kernels with ty_a); source: the
        program text instead of pf_spots.cl (tests)."""
        op, dv = self.op, self.q.device
        src = Path(__file__).with_name("pf_spots.cl").read_text() if source is None else source
        names = ("spots_forward", "spots_adjoint", "spots_forward_tiled", "spots_adjoint_l", "spots_forward_l",
                 "spots_forward_v", "spots_forward_vt", "spots_adjoint_t", "spots_transpose", "spots_forward_vt2", "spots_adjoint_g")
        names = names + ("spots_cells", "spots_strips_sino")
        if self.local:
            names = names + ("spots_scatter_strips",)
        kern = {}
        for ty in sorted({int(self.ty), int(self.ty_a)}):
            options = [f"-DSPMM_TY={ty}", f"-DSMAX={self.S}", *op.pf_cut_options, *getattr(op, "wp_options", [])]
            if self.local:
                options.append("-DSPOTS_LOCAL")
            if self.nya != SPOTS_NYA:
                options.append(f"-DSPOTS_NYA={int(self.nya)}")
            if self.trim:
                options.append("-DSPOTS_TRIM")
            if self.edge:
                options.append("-DSPOTS_EDGE")
            key = (op.ctx.int_ptr, tuple(options), None if source is None else hash(source))
            if key not in _PROGRAMS:
                prg = cl.Program(op.ctx, src).build(options=options)
                _PROGRAMS[key] = {n: cl.Kernel(prg, n) for n in names}
            kern[ty] = _PROGRAMS[key]
        kf, ka = kern[int(self.ty)], kern[int(self.ty_a)]
        self.k_adj_g = ka["spots_adjoint_g"]
        self.k_scatter = kf.get("spots_scatter_strips")
        self.k_cells, self.k_strips_sino = kf["spots_cells"], kf["spots_strips_sino"]
        (self.k_fwd, self.k_fwd_t, self.k_fwd_l, self.k_fwd_v, self.k_fwd_vt, self.k_tr, self.k_fwd_vt2) = (
            kf[n] for n in ("spots_forward", "spots_forward_tiled", "spots_forward_l", "spots_forward_v",
                            "spots_forward_vt", "spots_transpose", "spots_forward_vt2"))
        self.k_adj, self.k_adj_l, self.k_adj_t = (ka[n] for n in ("spots_adjoint", "spots_adjoint_l",
                                                                  "spots_adjoint_t"))
        My = int(op.My)
        self.MyP = -(-My // int(self.ty)) * int(self.ty)          # transposed rows: translations padded
        self.MyP_a = -(-My // int(self.ty_a)) * int(self.ty_a)
        info = cl.kernel_work_group_info.WORK_GROUP_SIZE
        wg = lambda k: k.get_work_group_info(info, dv)
        ls = min(128, wg(self.k_fwd), wg(self.k_adj))
        self.ls_g = int(min(64, wg(self.k_adj_g)))
        self.ls = max(32, 1 << (int(ls).bit_length() - 1))
        # tiled forward: spot parameters of TILE = ls_t candidates at a time in local memory (20 S + 8 bytes each)
        self.spot_bytes = 20 * self.S + 8
        self.ls_t = 64
        lm = dv.local_mem_size - 1024
        self.tiled = wg(self.k_fwd_t) >= self.ls_t and self.ls_t * (self.spot_bytes + 8) <= lm
        self.fwd_v_ok = wg(self.k_fwd_v) >= self.ls_t and 4 * self.ls_t * (self.ls_t + 2) <= lm
        # vt2: NYT y tiles per work-group (local size (ls_t, NYT))
        self.nyt = int(max(1, min(self.nyt_max, -(-My // int(self.ty)), wg(self.k_fwd_vt2) // self.ls_t)))
        self.t_ok = (int(self.ty) % 4 == 0 and int(self.ty_a) % 4 == 0 and self.fwd_v_ok
                     and wg(self.k_fwd_vt) >= self.ls_t)
        # entry lists in local memory (E per work-item, 8 bytes each)
        self.ls_l = 64
        self.E = int(min(48, (dv.local_mem_size - 2048) // (8 * self.ls_l)))
        self.adj_l_ok = self.E >= 8 and wg(self.k_adj_l) >= self.ls_l
        self.n_cu = int(dv.max_compute_units)
        self.Ef = int(min(32, (dv.local_mem_size - 2048 - self.ls_t * (self.spot_bytes + 8)) // (8 * self.ls_t)))
        self.fwd_l_ok = self.tiled and self.Ef >= 8 and wg(self.k_fwd_l) >= self.ls_t

    def _axis_ring(self):
        st = np.asarray(self.op.axis_start_cpu)
        return np.repeat(np.arange(len(st) - 1), np.diff(st))

    # ---- spot lists ----
    def _intervals(self, poles, sigma):
        """Omega intervals where the signed poles are within the cut of the cone (|psi| < psi_c, relaxed slightly):
        arrays (spot id = (k * A + a) * 2 + sign, lo, hi) in radians; poles (Kb, A, 3), sigma (Kb,)."""
        Kb, A = poles.shape[:2]
        n = np.concatenate([poles[:, :, None, :], -poles[:, :, None, :]], axis=2).reshape(-1, 3)   # (Kb A 2, 3)
        th = np.repeat(np.tile(self.theta, Kb), 2)
        sig = np.repeat(sigma, 2 * A)
        psic = np.arccos(np.clip(1.0 - self.cut * (1.0 + 1e-3) * sig ** 2, -1, 1)) + 1e-6
        zl = np.sin(np.clip(-th - psic, -np.pi / 2, np.pi / 2))
        zh = np.sin(np.clip(-th + psic, -np.pi / 2, np.pi / 2))
        az, bz, gz = _sinusoid(n, self.kd, self.p0)
        Rz = np.maximum(np.hypot(az, bz), 1e-12)
        phz = np.arctan2(bz, az)
        cl_, ch = (zl - gz) / Rz, (zh - gz) / Rz
        ok = (cl_ <= 1) & (ch >= -1)
        t1 = np.arccos(np.clip(ch, -1, 1))
        t2 = np.arccos(np.clip(cl_, -1, 1))
        m0 = ok & (t1 <= 0)                      # one interval about phz
        mp = ok & ~m0 & (t2 >= np.pi)            # one interval about phz + pi
        two = ok & ~m0 & ~mp
        ids = np.arange(len(n))
        parts = [(ids[m0], (phz - t2)[m0], (phz + t2)[m0]),
                 (ids[mp], (phz + t1)[mp], (phz + 2 * np.pi - t1)[mp]),
                 (ids[two], (phz + t1)[two], (phz + t2)[two]),
                 (ids[two], (phz - t2)[two], (phz - t1)[two])]
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))

    def _runs(self, sid, lo, hi):
        """Rotation-bin runs [first, last] of every interval (bins with a node inside it, mod 2 pi), merged per spot."""
        s0, s1 = self.span[:, 0], self.span[:, 1]
        out_id, out_f, out_l = [], [], []
        lo_m = np.floor((s0[0] - hi) / (2 * np.pi)).astype(np.int64)        # shifts that can reach the scan
        hi_m = np.ceil((s1[-1] - lo) / (2 * np.pi)).astype(np.int64)
        for m in range(int(lo_m.min()), int(hi_m.max()) + 1):
            a, b = lo + 2 * np.pi * m, hi + 2 * np.pi * m
            f = np.searchsorted(s1, a, side="left")
            l = np.searchsorted(s0, b, side="right") - 1
            keep = f <= l
            out_id.append(sid[keep]); out_f.append(f[keep]); out_l.append(l[keep])
        sid, f, l = (np.concatenate(v) for v in (out_id, out_f, out_l))
        o = np.argsort(sid * 65536 + f)             # ties (same spot and first bin): any order
        sid, f, l = sid[o], f[o], l[o]
        # merge overlapping or touching runs of the same spot (no bin may be listed twice)
        new = np.ones(len(sid), bool)
        if len(sid) > 1:
            # running max of l within each spot (a spot has few runs: a short loop over the run's position in it)
            start = np.r_[True, sid[1:] != sid[:-1]]
            pos = np.arange(len(sid)) - np.maximum.accumulate(np.where(start, np.arange(len(sid)), 0))
            run_max = l.copy()
            for i in range(1, int(pos.max()) + 1):
                idx = np.flatnonzero(pos == i)
                run_max[idx] = np.maximum(run_max[idx], run_max[idx - 1])
            new[1:] = start[1:] | (f[1:] > run_max[:-1] + 1)
        first = np.flatnonzero(new)
        return sid[first], np.minimum.reduceat(f, first), np.maximum.reduceat(l, first)

    def _batch_lists(self, k0, Kb, poles_all, sigma_all):
        """Host arrays of the spot lists of orientations k0 .. k0 + Kb - 1 (both layouts)."""
        op = self.op
        R, C, P, A, NR = int(op.N_Omega), self.C, self.P, int(op.N_axes), self.nr
        ring = self._axis_ring()
        s0, s1 = self.span[:, 0], self.span[:, 1]
        # bound of the eta drift of a chunk: |dphi/domega| <= 1 / rho, rho = sqrt(1 - z^2) >= cos(theta + psi_c)
        span_chunk = max(float(np.max(s1[min(NR, R) - 1:] - s0[:R - min(NR, R) + 1])), 0.0)
        poles = np.asarray(poles_all[k0:k0 + Kb], np.float64)
        sigma = np.asarray(sigma_all[k0:k0 + Kb], np.float64)
        sid, lo, hi = self._intervals(poles, sigma)
        sid, f, l = self._runs(sid, lo, hi)
        if R * P * 65536 * Kb >= 2 ** 62:
            raise ValueError("pf_mode='spots': batch too large for the sort key")
        nch = (l - f) // NR + 1
        cid = np.repeat(sid, nch)
        off = np.arange(nch.sum()) - np.repeat(np.cumsum(nch) - nch, nch)
        r_lo = np.repeat(f, nch) + NR * off
        nr = np.minimum(np.repeat(l, nch) - r_lo + 1, NR)
        k = cid // (2 * A)
        a = (cid // 2) % A
        sgn = cid % 2
        # c0: the eta bin of phi at the chunk's center angle
        wc = 0.5 * (s0[r_lo] + s1[r_lo + nr - 1])
        n = poles[k, a] * (1.0 - 2.0 * sgn)[:, None]
        m = _rot(n, wc, self.kd)
        phi = np.arctan2(m @ self.d90, m @ self.d0)
        c0 = np.floor((phi - self.e_lo) / self.de).astype(np.int64)
        if self.full:
            c0 = np.mod(c0, C)
        c0 = np.clip(c0, -32768, 32767)
        # window LC: drift of phi over half a chunk plus the eta half support, in bins, plus 1 (rounding of c0)
        th = float(self.theta.max())
        psic = float(np.arccos(np.clip(1.0 - self.cut * sigma.max() ** 2, -1, 1)))
        rho = max(np.cos(min(th + psic, np.pi / 2 - 1e-3)), 1e-3)
        half = sigma.max() / np.sqrt(np.cos(th) * rho) * np.sqrt(2.0 * self.cut)
        LC = int(np.ceil((0.5 * span_chunk / rho + half) / self.de)) + 1
        if self.full and 2 * LC + 1 >= C:
            LC = -1
        p = ring[a]
        asg = (a | (sgn << 15)).astype(np.uint16)
        # forward layout: buckets (r_lo, p), c0 ascending, then the generation order (k, a, sign, run, chunk)
        key = ((r_lo * P + p) * 65536 + (c0 + 32768)) * Kb + k
        o = np.argsort(key, kind="stable")
        bptr = np.zeros(R * P + 1, np.int64)
        np.cumsum(np.bincount(r_lo * P + p, minlength=R * P), out=bptr[1:])
        # adjoint layout: by orientation (the generation order is by orientation already), r_lo ascending
        o2 = np.argsort(k * R + r_lo, kind="stable")
        aptr = np.zeros(Kb + 1, np.int64)
        np.cumsum(np.bincount(k, minlength=Kb), out=aptr[1:])
        h = dict(bptr=(bptr, np.int32), fk=(k[o], np.int32), fa=(asg[o], np.uint16), fc0=(c0[o], np.int16),
                 fnr=(nr[o], np.uint8), aptr=(aptr, np.int32), aa=(asg[o2], np.uint16), ar=(r_lo[o2], np.uint16),
                 ac0=(c0[o2], np.int16), anr=(nr[o2], np.uint8))
        return {kk: np.ascontiguousarray(v, dtype=t) for kk, (v, t) in h.items()}, LC, len(sid), len(k)

    def build(self, batches, poles_all, sigma_all, verbose=False):
        """Spot lists of every batch (poles (K, A, 3) as the kernels read them, sigma (K,)); the batches' host arrays
        in threads (NumPy releases the GIL in its sorts and array arithmetic)."""
        from concurrent.futures import ThreadPoolExecutor
        import os
        t0 = time.perf_counter()
        self.release()
        op = self.op
        self.batches = []
        n_spots = n_chunks = 0
        try:
            ncpu = len(os.sched_getaffinity(0))
        except AttributeError:
            ncpu = os.cpu_count() or 1
        jobs = [(int(b["k_start"]), int(b["K_batch"])) for b in batches]
        dev = lambda x: clarray.to_device(self.q, x if len(x) else np.zeros(1, x.dtype))
        with ThreadPoolExecutor(max(1, min(8, ncpu, len(jobs)))) as ex:
            futs = [ex.submit(self._batch_lists, k0, Kb, poles_all, sigma_all) for k0, Kb in jobs]
            for (k0, Kb), fu in zip(jobs, futs):
                h, LC, ns, nc = fu.result()
                self.batches.append(dict(k0=k0, Kb=Kb, LC=LC, n=nc, **{kk: dev(v) for kk, v in h.items()}))
                n_spots += ns                   # a spot: a run of consecutive rotation bins of a signed pole
                n_chunks += nc
        self.q.finish()
        self.n_spots, self.n_chunks = n_spots, n_chunks
        self.build_seconds = time.perf_counter() - t0
        if verbose:
            print(f"PF spots: {n_spots} spots in {n_chunks} chunks of up to {self.nr} rotation bins "
                  f"({n_spots / max(op.K, 1):.0f} spots per orientation), window LC "
                  f"{[b['LC'] for b in self.batches][:4]}, {self.nbytes() / 1024**2:.1f} MB, "
                  f"built in {self.build_seconds:.1f} s")

    def nbytes(self):
        n = sum(a.nbytes for a in (self.frames, self.ow, self.ax_th, self.ax_ct, self.ax_ring, self.sigma_gpu))
        for b in self.batches:
            n += sum(v.nbytes for v in b.values() if isinstance(v, clarray.Array))
        return n

    def _scratch(self, name, n):
        """A float32 device scratch array of at least n elements (kept, grown when needed)."""
        a = self._scr.get(name)
        if a is None or a.size < n:
            if a is not None:
                a.base_data.release()
            a = self._scr[name] = clarray.empty(self.q, (int(n),), np.float32)
        return a

    def _transpose(self, src, dst, omegas, use_map, rs0, nrows, W, Wn, MyP):
        """dst[rl, x, y] = src[row(rs0 + rl), y, x] for nrows rows (x < Wn, translations padded to MyP with 0)."""
        My = int(self.op.My)
        self.k_tr(self.q, (-(-Wn // 32) * 32, 8 * -(-MyP // 32), nrows), (32, 8, 1), src.data, dst.data, omegas.data,
                  np.int32(use_map), np.int32(rs0), np.int32(My), np.int32(MyP), np.int32(W), np.int32(Wn))

    def release(self):
        for a in getattr(self, "_scr", {}).values():
            a.base_data.release()
        self._scr = {}
        self._dT_key = None
        for b in self.batches:
            for v in b.values():
                if isinstance(v, clarray.Array) and v.base_data is not None:
                    v.base_data.release()
        self.batches = []

    # ---- products ----
    def _spot_args(self):
        op = self.op
        return [op.poles_gpu.data, np.int32(op.N_axes), self.ax_th.data, self.ax_ct.data, op.axis_count_gpu.data,
                self.ax_ring.data, self.sigma_gpu.data, op.inv_sigma2_gpu.data, op.norm_factor_gpu.data,
                op.intens_gpu.data, np.int32(bool(op.normalized)), op.kfac_gpu_or_dummy().data,
                np.int32(op.ring_factors is not None), self.frames.data, self.ow.data, *op.wp_args()]

    def forward(self, ib, sino, Kstride, data, omegas=None, n_rows=None, fill=None):
        """data[r] += PF_batch(ib) sino[r] for all angles, or for the angles omegas (a device int32 array; sino rows
        compact: row s is angle omegas[s]; data compact too when it has fewer rows than N_Omega). fill(sT, rs0, nrows):
        writes the transposed rows itself instead of sino (local basis: from the strips; "vt" / "vt2" only)."""
        op = self.op
        b = self.batches[ib]
        CP = self.C * self.P
        Rs = int(op.N_Omega) if omegas is None else int(n_rows)
        om = omegas if omegas is not None else self.ax_ring       # dummy
        fv = self.fwd_variant
        if fv == "local" and self.fwd_l_ok:
            lt, My = self.ls_t, int(op.My)
            groups = -(-self.C // lt) * Rs * self.P
            nyg = max(1, min(-(-My // self.ty), -(-4 * self.n_cu // groups)))
            ypg = -(-My // nyg)
            ypg = -(-ypg // self.ty) * self.ty
            nyg = -(-My // ypg)
            self.k_fwd_l(self.q, (-(-self.C // lt) * lt, nyg, Rs * self.P), (lt, 1, 1),
                         sino.data, data.data, b["bptr"].data, b["fk"].data, b["fa"].data, b["fc0"].data,
                         b["fnr"].data, om.data, np.int32(omegas is not None),
                         np.int32(omegas is not None and int(data.shape[0]) < int(op.N_Omega)), np.int32(My),
                         np.int32(self.C), np.int32(self.P), np.int32(Kstride), np.int32(b["k0"]), np.int32(self.nr),
                         np.int32(b["LC"]), np.float32(self.e_lo), np.float32(self.de), np.int32(self.full),
                         *self._spot_args(), np.int32(self.Ef), np.int32(ypg),
                         cl.LocalMemory(lt * self.spot_bytes), cl.LocalMemory(4 * lt), cl.LocalMemory(4 * lt),
                         cl.LocalMemory(4 * self.Ef * lt), cl.LocalMemory(4 * self.Ef * lt))
            return
        if fv == "vt2" and self.t_ok and self.edge:
            lt, My, MyP, Kb, nyt = self.ls_t, int(op.My), self.MyP, int(b["Kb"]), self.nyt
            nyg = -(-(-(-My // self.ty)) // nyt)
            rb = max(1, min(Rs, self.scratch_bytes // (4 * Kb * MyP)))
            sT = self._scratch("sT", rb * Kb * MyP)
            for rs0 in range(0, Rs, rb):
                nrows = min(rb, Rs - rs0)
                if fill is None:
                    self._transpose(sino, sT, om, 0, rs0, nrows, Kstride, Kb, MyP)
                else:
                    fill(sT, rs0, nrows)
                self.k_fwd_vt2(self.q, (-(-self.C // lt) * lt, nyt * nyg, nrows * self.P), (lt, nyt, 1),
                               sT.data, data.data, b["bptr"].data, b["fk"].data, b["fa"].data, b["fc0"].data,
                               b["fnr"].data, om.data, np.int32(omegas is not None),
                               np.int32(omegas is not None and int(data.shape[0]) < int(op.N_Omega)), np.int32(My),
                               np.int32(self.C), np.int32(self.P), np.int32(Kb), np.int32(MyP), np.int32(rs0),
                               np.int32(b["k0"]), np.int32(self.nr), np.int32(b["LC"]), np.float32(self.e_lo),
                               np.float32(self.de), np.int32(self.full), *self._spot_args(),
                               cl.LocalMemory(4 * lt * (lt + 1)), cl.LocalMemory(4 * lt),
                               cl.LocalMemory(lt * self.spot_bytes), cl.LocalMemory(8 * lt))
            return
        if fv in ("vt", "vt2") and self.t_ok:
            lt, My, MyP, Kb = self.ls_t, int(op.My), self.MyP, int(b["Kb"])
            rb = max(1, min(Rs, self.scratch_bytes // (4 * Kb * MyP)))
            sT = self._scratch("sT", rb * Kb * MyP)
            for rs0 in range(0, Rs, rb):
                nrows = min(rb, Rs - rs0)
                if fill is None:
                    self._transpose(sino, sT, om, 0, rs0, nrows, Kstride, Kb, MyP)
                else:
                    fill(sT, rs0, nrows)
                self.k_fwd_vt(self.q, (-(-self.C // lt) * lt, -(-My // self.ty), nrows * self.P), (lt, 1, 1),
                              sT.data, data.data, b["bptr"].data, b["fk"].data, b["fa"].data, b["fc0"].data,
                              b["fnr"].data, om.data, np.int32(omegas is not None),
                              np.int32(omegas is not None and int(data.shape[0]) < int(op.N_Omega)), np.int32(My),
                              np.int32(self.C), np.int32(self.P), np.int32(Kb), np.int32(MyP), np.int32(rs0),
                              np.int32(b["k0"]), np.int32(self.nr), np.int32(b["LC"]), np.float32(self.e_lo),
                              np.float32(self.de), np.int32(self.full), *self._spot_args(),
                              cl.LocalMemory(4 * lt * (lt + 1)), cl.LocalMemory(4 * lt))
            return
        if fill is not None:
            raise NotImplementedError("pf_mode='spots' with the local basis needs the 'vt' or 'vt2' forward kernel")
        if fv == "v" and self.fwd_v_ok:
            lt = self.ls_t
            self.k_fwd_v(self.q, (-(-self.C // lt) * lt, -(-int(op.My) // self.ty), Rs * self.P), (lt, 1, 1),
                         sino.data, data.data, b["bptr"].data, b["fk"].data, b["fa"].data, b["fc0"].data,
                         b["fnr"].data, om.data, np.int32(omegas is not None),
                         np.int32(omegas is not None and int(data.shape[0]) < int(op.N_Omega)), np.int32(op.My),
                         np.int32(self.C), np.int32(self.P), np.int32(Kstride), np.int32(b["k0"]), np.int32(self.nr),
                         np.int32(b["LC"]), np.float32(self.e_lo), np.float32(self.de), np.int32(self.full),
                         *self._spot_args(), cl.LocalMemory(4 * lt * (lt + 1)), cl.LocalMemory(4 * lt))
            return
        if fv in ("tiled", "v", "local") and self.tiled:
            lt = self.ls_t
            self.k_fwd_t(self.q, (-(-self.C // lt) * lt, -(-int(op.My) // self.ty), Rs * self.P), (lt, 1, 1),
                         sino.data, data.data, b["bptr"].data, b["fk"].data, b["fa"].data, b["fc0"].data,
                         b["fnr"].data, om.data, np.int32(omegas is not None), np.int32(omegas is not None and int(data.shape[0]) < int(op.N_Omega)), np.int32(op.My), np.int32(self.C),
                         np.int32(self.P), np.int32(Kstride), np.int32(b["k0"]), np.int32(self.nr), np.int32(b["LC"]),
                         np.float32(self.e_lo), np.float32(self.de), np.int32(self.full), *self._spot_args(),
                         cl.LocalMemory(lt * self.spot_bytes), cl.LocalMemory(4 * lt), cl.LocalMemory(4 * lt))
            return
        self.k_fwd(self.q, (-(-CP // self.ls) * self.ls, -(-int(op.My) // self.ty), Rs), (self.ls, 1, 1),
                   sino.data, data.data, b["bptr"].data, b["fk"].data, b["fa"].data, b["fc0"].data, b["fnr"].data,
                   om.data, np.int32(omegas is not None), np.int32(omegas is not None and int(data.shape[0]) < int(op.N_Omega)), np.int32(op.My), np.int32(self.C), np.int32(self.P),
                   np.int32(Kstride), np.int32(b["k0"]), np.int32(self.nr), np.int32(b["LC"]),
                   np.float32(self.e_lo), np.float32(self.de), np.int32(self.full), *self._spot_args())

    def adjoint(self, ib, data, sino, Kstride, alpha, omegas=None, n_rows=None, local=None):
        """sino[r] = alpha PF_batch(ib)^T data[r] (rows as in forward). local: the local basis's strip arguments
        (kptr, W, soff, off, R) of the batch: sino is then its strips (written only inside them; "g" only)."""
        op = self.op
        b = self.batches[ib]
        Rs = int(op.N_Omega) if omegas is None else int(n_rows)
        om = omegas if omegas is not None else self.ax_ring
        if self.adj_variant in ("t", "g") and self.t_ok:
            My, MyP, Kb, CP = int(op.My), self.MyP_a, int(b["Kb"]), self.C * self.P
            compact = omegas is not None and int(data.shape[0]) < int(op.N_Omega)
            use_map = int(omegas is not None and not compact)
            rb = max(1, min(Rs, self.scratch_bytes // (4 * CP * MyP)))
            dT = self._scratch("dT", rb * CP * MyP)
            # one block holds every row: transposed once per product (at batch 0) and kept for the other batches
            key = (data.data.int_ptr, om.data.int_ptr, Rs, use_map)
            for rs0 in range(0, Rs, rb):
                nrows = min(rb, Rs - rs0)
                if rb < Rs or ib == 0 or key != self._dT_key:
                    self._transpose(data, dT, om, use_map, rs0, nrows, CP, CP, MyP)
                self._dT_key = key if rb >= Rs else None
                if self.adj_variant == "g":
                    lg = self.ls_g
                    self.k_adj_g(self.q, (Kb * lg, -(-My // (lg * self.nya)), nrows), (lg, 1, 1),
                                 dT.data, sino.data, np.float32(alpha), b["aptr"].data, b["aa"].data, b["ar"].data,
                                 b["ac0"].data, b["anr"].data, om.data, np.int32(omegas is not None), np.int32(My),
                                 np.int32(self.C), np.int32(self.P), np.int32(Kstride), np.int32(Kb), np.int32(MyP),
                                 np.int32(rs0), np.int32(b["k0"]), np.int32(self.nr), np.int32(b["LC"]),
                                 np.float32(self.e_lo), np.float32(self.de), np.int32(self.full), *self._spot_args(),
                                 cl.LocalMemory(lg * self.spot_bytes), cl.LocalMemory(4 * lg), cl.LocalMemory(4 * lg),
                                 cl.LocalMemory(4 * lg), cl.LocalMemory(4 * lg), cl.LocalMemory(4 * lg),
                                 *(() if local is None else local))
                    continue
                if local is not None:
                    raise NotImplementedError("pf_mode='spots' with the local basis needs the 'g' adjoint kernel")
                self.k_adj_t(self.q, (-(-Kb // self.ls) * self.ls, -(-My // self.ty_a), nrows), (self.ls, 1, 1),
                             dT.data, sino.data, np.float32(alpha), b["aptr"].data, b["aa"].data, b["ar"].data,
                             b["ac0"].data, b["anr"].data, om.data, np.int32(omegas is not None), np.int32(My),
                             np.int32(self.C), np.int32(self.P), np.int32(Kstride), np.int32(Kb), np.int32(MyP),
                             np.int32(rs0), np.int32(b["k0"]), np.int32(self.nr), np.int32(b["LC"]),
                             np.float32(self.e_lo), np.float32(self.de), np.int32(self.full), *self._spot_args())
            return
        if local is not None:
            raise NotImplementedError("pf_mode='spots' with the local basis needs the 'g' adjoint kernel")
        if self.adj_variant == "local" and self.adj_l_ok:
            My, ls = int(op.My), self.ls_l
            groups = -(-b["Kb"] // ls) * Rs
            nyg = max(1, min(-(-My // self.ty_a), -(-8 * self.n_cu // groups)))   # split y when there are few groups
            ypg = -(-My // nyg)
            ypg = -(-ypg // self.ty_a) * self.ty_a
            nyg = -(-My // ypg)
            self.k_adj_l(self.q, (-(-b["Kb"] // ls) * ls, nyg, Rs), (ls, 1, 1),
                         data.data, sino.data, np.float32(alpha), b["aptr"].data, b["aa"].data, b["ar"].data,
                         b["ac0"].data, b["anr"].data, om.data, np.int32(omegas is not None),
                         np.int32(omegas is not None and int(data.shape[0]) < int(op.N_Omega)), np.int32(My),
                         np.int32(self.C), np.int32(self.P), np.int32(Kstride), np.int32(b["Kb"]), np.int32(b["k0"]),
                         np.int32(self.nr), np.int32(b["LC"]), np.float32(self.e_lo), np.float32(self.de),
                         np.int32(self.full), *self._spot_args(), np.int32(self.E), np.int32(ypg),
                         cl.LocalMemory(4 * self.E * ls), cl.LocalMemory(4 * self.E * ls))
            return
        self.k_adj(self.q, (-(-b["Kb"] // self.ls) * self.ls, -(-int(op.My) // self.ty_a), Rs), (self.ls, 1, 1),
                   data.data, sino.data, np.float32(alpha), b["aptr"].data, b["aa"].data, b["ar"].data,
                   b["ac0"].data, b["anr"].data, om.data, np.int32(omegas is not None), np.int32(omegas is not None and int(data.shape[0]) < int(op.N_Omega)), np.int32(op.My),
                   np.int32(self.C), np.int32(self.P), np.int32(Kstride), np.int32(b["Kb"]), np.int32(b["k0"]),
                   np.int32(self.nr), np.int32(b["LC"]), np.float32(self.e_lo), np.float32(self.de),
                   np.int32(self.full), *self._spot_args())
