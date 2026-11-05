"""The forward model of raw detector counts: coefficients -> the expected counts of the detector cells of every
frame, through a forward operator whose eta bins are finer than the pixels' azimuthal extent.

    mu_cell(frame) = exposure(frame) * sum_seg w_cell,seg M[frame, seg] + background,    M = A x

A is the operator (SinglePhaseForwardOperator or LocalSinglePhaseForwardOperator: PF products and projections, with
its rings as the data channels), w the cell weights (cells.py: pixel factor x ring scale x radial profile x eta
interpolation). The data are an EventList (the cells with counts > 0); the negative Poisson log-likelihood of all
cells of all frames is

    sum_cells (mu - n log mu)  =  <s, x>  -  sum_events n_e log mu_e  +  const,    s = B^T 1 (the sensitivity)

B = W A the composed model, so only the events enter the data term; cells with zero counts are summed through s,
computed once with the operator's adjoint (sensitivity). The model lives on the GPU: the operator's data-sized work
array M (op.data_shape, float32) and the events (frame, cell, count; 12 bytes each) plus the solver's per-event
arrays.

Subsets of the rotation angles (set_subsets): the events are ordered by subset, and the subset forms of the
operator compute only those angles (op.set_omega_subsets; sparse or generated PF and the native or FFT projector).
"""
import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from ..utils.arrays import check_device

BG_LMAX = 2048        # largest background basis per frame group summed in local memory by bg_scatter

KERNELS = r"""
inline void atomic_add_f(volatile __global float *p, const float v) {
    union { unsigned int u; float f; } old, nw;
    do { old.f = *p; nw.f = old.f + v; } while (atomic_cmpxchg((volatile __global unsigned int *)p, old.u, nw.u) != old.u);
}

// mu[e] = exposure[frame] * sum_t w[t] M[frame * nseg + seg[t]] over the cell's entries, events e0 .. e0 + n - 1
__kernel void ev_gather(__global const float *M, __global const int *frame, __global const int *cell,
                        __global const int *ptr, __global const int *seg, __global const float *w,
                        __global const float *expo, __global float *mu, const ulong e0, const ulong n,
                        const ulong nseg)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const size_t e = e0 + i;
        const int f = frame[e], c = cell[e];
        const __global float *row = M + (size_t)f * nseg;
        float acc = 0.0f;
        for (int t = ptr[c]; t < ptr[c + 1]; ++t) acc += w[t] * row[seg[t]];
        mu[e] = expo[f] * acc;
    }
}

// M[frame * nseg + seg[t]] += exposure[frame] * w[t] * r[e]   (the transpose of ev_gather)
__kernel void ev_scatter(__global float *M, __global const int *frame, __global const int *cell,
                         __global const int *ptr, __global const int *seg, __global const float *w,
                         __global const float *expo, __global const float *r, const ulong e0, const ulong n,
                         const ulong nseg)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const size_t e = e0 + i;
        const float re = r[e];
        if (re == 0.0f) continue;
        const int f = frame[e], c = cell[e];
        const float v = expo[f] * re;
        __global float *row = M + (size_t)f * nseg;
        for (int t = ptr[c]; t < ptr[c + 1]; ++t) atomic_add_f(row + seg[t], w[t] * v);
    }
}

// background: mu[e] += exposure[frame] * sum_t bw[t] beta[group[frame] * L + bidx[t]]
__kernel void bg_gather(__global const float *beta, __global const int *frame, __global const int *cell,
                        __global const int *bptr, __global const int *bidx, __global const float *bw,
                        __global const int *grp, __global const float *expo, __global float *mu, const ulong e0,
                        const ulong n, const ulong L)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const size_t e = e0 + i;
        const int f = frame[e], c = cell[e];
        const __global float *bb = beta + (size_t)grp[f] * L;
        float acc = 0.0f;
        for (int t = bptr[c]; t < bptr[c + 1]; ++t) acc += bw[t] * bb[bidx[t]];
        mu[e] += expo[f] * acc;
    }
}

inline void atomic_add_l(volatile __local float *p, const float v) {
    union { unsigned int u; float f; } old, nw;
    do { old.f = *p; nw.f = old.f + v; } while (atomic_cmpxchg((volatile __local unsigned int *)p, old.u, nw.u) != old.u);
}

// gbeta[group * L + bidx[t]] += exposure * bw[t] * r[e]: a work-group sums a block of `chunk` events in local
// memory when the block lies in one frame group (events are ordered by frame), else adds to global memory directly
__kernel void bg_scatter(__global float *gbeta, __global const int *frame, __global const int *cell,
                         __global const int *bptr, __global const int *bidx, __global const float *bw,
                         __global const int *grp, __global const float *expo, __global const float *r,
                         const ulong e0, const ulong n, const ulong L, const ulong chunk)
{
    __local float acc[BG_LMAX];
    const size_t a = get_group_id(0) * chunk;
    if (a >= n) return;
    const size_t b = min(a + chunk, n);
    const size_t lid = get_local_id(0), ls = get_local_size(0);
    const int g0 = grp[frame[e0 + a]], g1 = grp[frame[e0 + b - 1]];
    if (g0 == g1 && L <= BG_LMAX) {
        for (size_t l = lid; l < L; l += ls) acc[l] = 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (size_t i = a + lid; i < b; i += ls) {
            const size_t e = e0 + i;
            const float re = r[e];
            if (re == 0.0f) continue;
            const int f = frame[e], c = cell[e];
            const float v = expo[f] * re;
            for (int t = bptr[c]; t < bptr[c + 1]; ++t) atomic_add_l(acc + bidx[t], bw[t] * v);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (size_t l = lid; l < L; l += ls) if (acc[l] != 0.0f) atomic_add_f(gbeta + (size_t)g0 * L + l, acc[l]);
    } else {
        for (size_t i = a + lid; i < b; i += ls) {
            const size_t e = e0 + i;
            const float re = r[e];
            if (re == 0.0f) continue;
            const int f = frame[e], c = cell[e];
            const float v = expo[f] * re;
            for (int t = bptr[c]; t < bptr[c + 1]; ++t)
                atomic_add_f(gbeta + (size_t)grp[f] * L + bidx[t], bw[t] * v);
        }
    }
}

// mu[e] += exposure[frame] * sum_t w[t] M[frame * nseg + seg[t]]   (a second channel, e.g. parallax)
__kernel void ev_gather_add(__global const float *M, __global const int *frame, __global const int *cell,
                            __global const int *ptr, __global const int *seg, __global const float *w,
                            __global const float *expo, __global float *mu, const ulong e0, const ulong n,
                            const ulong nseg)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const size_t e = e0 + i;
        const int f = frame[e], c = cell[e];
        const __global float *row = M + (size_t)f * nseg;
        float acc = 0.0f;
        for (int t = ptr[c]; t < ptr[c + 1]; ++t) acc += w[t] * row[seg[t]];
        mu[e] += expo[f] * acc;
    }
}

// rows of the angles omegas[0 .. n_om - 1]: M1 = (acc ? M1 : 0) + fac[omega] * T
__kernel void rows_combine(__global float *M1, __global const float *T, __global const int *omegas,
                           __global const float *fac, const int acc, const ulong row, const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        const size_t s = t / row;
        const size_t i = (size_t)omegas[s] * row + (t - s * row);
        const float v = fac[omegas[s]] * T[i];
        M1[i] = acc ? M1[i] + v : v;
    }
}

// coefficients times a per-pixel image (broadcast over the orientations): out = img[i % npix] * c
__kernel void coef_mul(__global float *out, __global const float *c, __global const float *img, const ulong npix,
                       const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) out[i] = img[i % npix] * c[i];
}

// rows of the angles omegas[0 .. n_om - 1] (all angles: omegas = 0 .. N_Omega - 1): M[i] = exposure[frame] * tot[seg]
__kernel void fill_sensitivity(__global float *M, __global const int *omegas, __global const float *expo,
                               __global const float *tot, const ulong My, const ulong nseg, const ulong n)
{
    const ulong row = My * nseg;
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        const size_t s = t / row, rem = t - s * row;
        const size_t i = (size_t)omegas[s] * row + rem;
        M[i] = expo[i / nseg] * tot[i % nseg];
    }
}
"""


class RawDetectorModel:
    """Raw-detector forward model (module docstring).

    operator : the forward operator (its rings = the cells' rings, its eta bins = the cells' eta bins)
    cells : DetectorCells; events : EventList (frames = the operator's (N_Omega, My) data rows)
    background : (E,) expected background counts of the events (input order), or None
    background_total : the background summed over all cells of all frames (enters the deviance only)
    subsets : number of interleaved rotation-angle subsets (or a list of index arrays), see set_subsets
    storage : "gpu" (the events and the solvers' per-event arrays on the GPU) or "host" (in host memory, sent to the
        GPU in chunks of chunk_events in every pass; a second data-sized GPU array holds the back-projection)
    """

    def __init__(self, operator, cells, events, background=None, background_total=None, subsets=1, storage="gpu",
                 chunk_events=1 << 24, background_basis=None, buffers=None):
        op = operator
        self.op = op
        self.queue = op.queue
        self.ctx = op.ctx
        if cells.n_eta != op.N_eta or cells.n_rings != op.N_peaks:
            raise ValueError(f"cells ({cells.n_eta} eta bins x {cells.n_rings} rings) do not match the operator "
                             f"({op.N_eta} x {op.N_peaks})")
        if not np.allclose(cells.eta_angle_range, op.eta_angle_range):
            raise ValueError("cells and operator have different eta ranges")
        if (events.n_omega, events.n_y) != (op.N_Omega, op.My):
            raise ValueError(f"events have {events.n_omega} x {events.n_y} frames, the operator "
                             f"{op.N_Omega} x {op.My}")
        if getattr(events, "unit", "cells") != "cells":
            raise ValueError("pixel events: map them onto the model's cells first (events.to_cells(cells))")
        if events.n_cells != cells.n_cells:
            raise ValueError("events and cells have different numbers of cells")
        if cells.nnz >= 2 ** 31:
            raise ValueError("too many cell weights for 32-bit indices")
        if storage not in ("gpu", "host"):
            raise ValueError("storage must be 'gpu' or 'host'")
        self.storage = storage
        self.chunk_events = int(chunk_events)
        self.cells, self.events = cells, events
        self.n_seg = int(op.N_seg)
        self.n_frames = int(op.N_Omega) * int(op.My)
        self.n_events = len(events)
        self._bg_in = None if background is None else np.asarray(background, dtype=np.float32)
        if self._bg_in is not None and self._bg_in.shape != (self.n_events,):
            raise ValueError("background: one value per event")
        self.background_total = float(background_total) if background_total is not None else (
            0.0 if background is None else float("nan"))
        self.prg = cl.Program(self.ctx, KERNELS).build(options=[f"-DBG_LMAX={BG_LMAX}"])
        self.k = {n: cl.Kernel(self.prg, n) for n in ("ev_gather", "ev_scatter", "fill_sensitivity", "bg_gather",
                                                      "bg_scatter", "ev_gather_add", "rows_combine", "coef_mul")}
        self.parallax = None
        self.slabs = None
        self.bgb = background_basis
        if background_basis is not None:
            bb = background_basis
            if bb.n_cells != cells.n_cells or len(bb.group_of_frame) != int(op.N_Omega) * int(op.My):
                raise ValueError("background basis: other cells or frames than the model")
            q = op.queue
            self.bptr_gpu = clarray.to_device(q, bb.ptr.astype(np.int32))
            self.bidx_gpu = clarray.to_device(q, bb.idx.astype(np.int32))
            self.bw_gpu = clarray.to_device(q, bb.w.astype(np.float32))
            self.grp_gpu = clarray.to_device(q, bb.group_of_frame.astype(np.int32))
        self.expo_gpu = clarray.to_device(self.queue, events.exposure.ravel().astype(np.float32))
        self._upload_cells()
        if buffers is not None:                  # data-sized work arrays shared with another model (not used at once)
            self.M, self.G = buffers[0], (buffers[1] if storage == "host" else buffers[0])
        else:
            self.M = clarray.zeros(self.queue, op.data_shape, np.float32)
            self.G = clarray.zeros(self.queue, op.data_shape, np.float32) if storage == "host" else self.M
        self._all_omegas = clarray.to_device(self.queue, np.arange(op.N_Omega, dtype=np.int32))
        self.set_subsets(subsets)

    # ---------------------------------------------------------------- setup
    def _upload_cells(self):
        if getattr(self, "parallax", None) is not None:
            self.update_parallax_weights()
        if getattr(self, "slabs", None) is not None:
            self._slab_cells()
        c = self.cells
        self.ptr_gpu = clarray.to_device(self.queue, c.ptr.astype(np.int32))
        self.seg_gpu = clarray.to_device(self.queue, c.seg.astype(np.int32))
        self.w_gpu = clarray.to_device(self.queue, c.w.astype(np.float32))
        self.tot_gpu = clarray.to_device(self.queue, c.seg_total.astype(np.float32))

    def set_ring_scales(self, ring_scales):
        """New ring scales s_r (cells.set_ring_scales); the sensitivity changes with them."""
        self.cells.set_ring_scales(ring_scales)
        self._upload_cells()

    def set_subsets(self, subsets):
        """Order the events by rotation-angle subset (M interleaved subsets for an int, or index arrays). Per-event
        arrays of event_array are dropped (their order changes)."""
        op = self.op
        if np.isscalar(subsets) and int(subsets) == 1:
            self.subsets = [np.arange(op.N_Omega)]
            self._op_subsets = False
        else:
            if getattr(self, "slabs", None) is not None:
                raise NotImplementedError("depth slabs need subsets=1")
            self.subsets = op.set_omega_subsets(subsets)
            self._op_subsets = True
        M = len(self.subsets)
        sub_of_omega = np.full(op.N_Omega, -1, dtype=np.int64)
        for m, s in enumerate(self.subsets):
            sub_of_omega[s] = m
        if np.any(sub_of_omega < 0):
            raise ValueError("the subsets must cover every rotation angle")
        ev = self.events
        sub = sub_of_omega[ev.frame // op.My]
        self.order = np.argsort(sub, kind="stable")
        self.ev_start = np.searchsorted(sub[self.order], np.arange(M + 1)).astype(np.int64)
        self._sub_omegas = [clarray.to_device(self.queue, s.astype(np.int32)) for s in self.subsets]
        q = self.queue
        if self.bgb is not None:
            om_of_frame = np.arange(self.n_frames) // op.My
            expo = ev.exposure.ravel()
            self.bg_sens_sub = [self.bgb.sensitivity(expo, np.flatnonzero(sub_of_omega[om_of_frame] == m))
                                for m in range(M)]
            self.bg_sens = self.bgb.sensitivity(expo)
        self._ev_arrays = {}
        self._work = None
        if self.storage == "gpu":
            self.frame_gpu = clarray.to_device(q, ev.frame[self.order])
            self.cell_gpu = clarray.to_device(q, ev.cell[self.order])
            self.count_gpu = clarray.to_device(q, ev.count[self.order])
            self.bg_gpu = None if self._bg_in is None else clarray.to_device(q, self._bg_in[self.order])
        else:
            self._host = {"frame": ev.frame[self.order], "cell": ev.cell[self.order], "count": ev.count[self.order]}
            if self._bg_in is not None:
                self._host["bg"] = self._bg_in[self.order]
            n = int(min(self.chunk_events, max(self.n_events, 1)))
            self._chunk_n = n
            self._dev = {name: clarray.empty(q, n, a.dtype) for name, a in self._host.items()}
            self._dev["mu"] = clarray.empty(q, n, np.float32)
            self.bg_gpu = self._dev.get("bg")

    @property
    def n_subsets(self):
        return len(self.subsets)

    @property
    def has_background(self):
        return self._bg_in is not None

    def ev_range(self, subset=None):
        if subset is None:
            return 0, self.n_events
        return int(self.ev_start[subset]), int(self.ev_start[subset + 1])

    def chunks(self, subset=None):
        """The event ranges (a, b) of one pass over the subset (one range on the GPU)."""
        a, b = self.ev_range(subset)
        if self.storage == "gpu":
            return [(a, b)] if b > a else []
        return [(i, min(i + self._chunk_n, b)) for i in range(a, b, self._chunk_n)]

    def _op_subset(self, subset):
        return subset if (subset is not None and self._op_subsets) else None

    def _launch(self, name, n, *args):
        if n == 0:
            return
        k = self.k[name]
        ls = 256
        gs = min(int(n) + (-int(n)) % ls, ls * 4096)
        k.set_args(*args)
        cl.enqueue_nd_range_kernel(self.queue, k, (gs,), (ls,))

    # ---------------------------------------------------------------- per-event arrays (for the solvers)
    def event_array(self, name, fill=0.0):
        """A float32 array with one value per event, in the model's order, kept with the events (GPU: a pyopencl
        array; host: a NumPy array, sent to the GPU chunk by chunk by event_pass)."""
        if self.storage == "gpu":
            a = clarray.empty(self.queue, self.n_events, np.float32)
            a.fill(np.float32(fill))
        else:
            a = np.full(self.n_events, fill, np.float32)
            if name not in self._dev:
                self._dev[name] = clarray.empty(self.queue, self._chunk_n, np.float32)
        self._ev_arrays[name] = a
        return a

    def _bind(self, a, b, names, upload=True):
        """{name: device buffer}, offset and length for the events a .. b - 1."""
        n = b - a
        if self.storage == "gpu":
            if self._work is None:
                self._work = clarray.empty(self.queue, self.n_events, np.float32)
            arr = {"frame": self.frame_gpu, "cell": self.cell_gpu, "count": self.count_gpu, "mu": self._work}
            if self.bg_gpu is not None:
                arr["bg"] = self.bg_gpu
            for nm in names:
                arr[nm] = self._ev_arrays[nm]
            return arr, a, n
        arr = {}
        for nm in ("frame", "cell", "count", "bg") + tuple(names):
            if nm == "bg" and "bg" not in self._host:
                continue
            src = self._host[nm] if nm in self._host else self._ev_arrays[nm]
            if upload:
                cl.enqueue_copy(self.queue, self._dev[nm].data, src[a:b])
            arr[nm] = self._dev[nm]
        arr["mu"] = self._dev["mu"]
        return arr, 0, n

    def _gather(self, arr, off, n):
        self._launch("ev_gather", n, self.M.data, arr["frame"].data, arr["cell"].data, self.ptr_gpu.data,
                     self.seg_gpu.data, self.w_gpu.data, self.expo_gpu.data, arr["mu"].data, np.uint64(off),
                     np.uint64(n), np.uint64(self.n_seg))

    def _scatter(self, arr, off, n, target):
        self._launch("ev_scatter", n, target.data, arr["frame"].data, arr["cell"].data, self.ptr_gpu.data,
                     self.seg_gpu.data, self.w_gpu.data, self.expo_gpu.data, arr["mu"].data, np.uint64(off),
                     np.uint64(n), np.uint64(self.n_seg))

    def _bg_gather(self, beta, arr, off, n):
        self._launch("bg_gather", n, beta.data, arr["frame"].data, arr["cell"].data, self.bptr_gpu.data,
                     self.bidx_gpu.data, self.bw_gpu.data, self.grp_gpu.data, self.expo_gpu.data, arr["mu"].data,
                     np.uint64(off), np.uint64(n), np.uint64(self.bgb.L))

    def _bg_scatter(self, beta_out, arr, off, n):
        if n == 0:
            return
        chunk = 8192
        ls = 256
        n_wg = (int(n) + chunk - 1) // chunk
        k = self.k["bg_scatter"]
        k.set_args(beta_out.data, arr["frame"].data, arr["cell"].data, self.bptr_gpu.data, self.bidx_gpu.data,
                   self.bw_gpu.data, self.grp_gpu.data, self.expo_gpu.data, arr["mu"].data, np.uint64(off),
                   np.uint64(n), np.uint64(self.bgb.L), np.uint64(chunk))
        cl.enqueue_nd_range_kernel(self.queue, k, (n_wg * ls,), (ls,))

    def _zero_rows(self, target, subset):
        sub = self._op_subset(subset)
        if sub is None:
            target.fill(0.0)
        else:
            self.op.zero_subset_rows(target, sub)

    # ---------------------------------------------------------------- parallax (first order)
    def set_parallax(self, depth_x, depth_y, cos_a, sin_a, distance, kappa=1.0):
        """Sample-position parallax to first order: a voxel at depth d along the beam (downstream > 0) puts its
        spots at the two-theta  2theta - (d / L) sin(2theta) cos(2theta)  (L = sample-detector distance), so a pixel
        sees  rho(2theta_p) + (d / L) sin 2theta cos 2theta rho'(2theta_p)  per unit of the ring's density. The
        depth of image pixel (row, col) at projection angle a is cos(a) X + sin(a) Y (depth_x, depth_y: (Ny, Nx)
        images in the units of `distance`; with the native projector's convention X = (col - c) dx, Y = (row - c) dx,
        and the sign of the downstream direction is the caller's: kappa = -1 flips it). The model gains
            mu += kappa * W' M1,   M1[omega] = cos(a) A(X c) + sin(a) A(Y c),
        with W' the cells' weights with rho replaced by rho' sin 2theta_r cos 2theta_r / L (rebuilt with the ring
        scales). The solvers use it in the predictions; ListModeMLEM back-projects only the non-negative part
        (a correction term, as scatter estimates in PET EM)."""
        q = self.queue
        op = self.op
        P = dict(X=clarray.to_device(q, np.ascontiguousarray(depth_x, np.float32).ravel()),
                 Y=clarray.to_device(q, np.ascontiguousarray(depth_y, np.float32).ravel()),
                 cos=clarray.to_device(q, np.asarray(cos_a, np.float32)), sin=clarray.to_device(q, np.asarray(sin_a, np.float32)),
                 L=float(distance), kappa=float(kappa))
        P["M1"] = clarray.zeros(q, op.data_shape, np.float32)
        P["T"] = clarray.zeros(q, op.data_shape, np.float32)
        P["tc"] = clarray.zeros(q, op.coeff_shape, np.float32)
        self.parallax = P
        self.update_parallax_weights()

    def update_parallax_weights(self):
        """Rebuild W' from the cells (after ring scales, profiles or geometry changed)."""
        P = self.parallax
        if P is None:
            return
        c = self.cells
        tt = c.pixels.two_theta[c._pixe]
        fac = c.pixels.factor[c._pixe]
        dv = np.zeros(len(c._cell))
        ring_tt = np.asarray(self.op.two_theta_peaks, np.float64)
        for r in range(c.n_rings):
            sel = c._ring == r
            if not sel.any():
                continue
            if hasattr(c.profiles, "gradients"):
                g = c.profiles.gradients(r, tt[sel], names=("two_theta",))["two_theta"]
            else:
                h = 1e-6
                g = (c.profiles(r, tt[sel] + h) - c.profiles(r, tt[sel] - h)) / (2 * h)
            dv[sel] = fac[sel] * g * np.sin(ring_tt[r]) * np.cos(ring_tt[r]) / P["L"]
        P["w1_base"] = c.entry_derivative(dvbase=dv)
        w1 = P["w1_base"] * P["kappa"]
        P["w1_cpu"] = w1
        P["w1"] = clarray.to_device(self.queue, w1.astype(np.float32))
        P["tot1"] = clarray.to_device(self.queue, np.bincount(c.seg, weights=w1, minlength=c.n_seg).astype(np.float32))

    def set_parallax_kappa(self, kappa):
        self.parallax["kappa"] = float(kappa)
        self.update_parallax_weights()

    def _parallax_M1(self, coeffs, subset):
        """M1 = cos(a) A(X c) + sin(a) A(Y c) on the rows of the subset."""
        P = self.parallax
        op = self.op
        sub = self._op_subset(subset)
        om = self._all_omegas if sub is None else self._sub_omegas[subset]
        n_om = op.N_Omega if sub is None else len(self.subsets[subset])
        row = op.My * self.n_seg
        npix = op.Nx * op.Ny
        for j, (img, f) in enumerate(((P["X"], P["cos"]), (P["Y"], P["sin"]))):
            self._launch("coef_mul", coeffs.size, P["tc"].data, coeffs.data, img.data, np.uint64(npix),
                         np.uint64(coeffs.size))
            op.direct_cl(P["tc"], P["T"], subset=sub)
            self._launch("rows_combine", n_om * row, P["M1"].data, P["T"].data, om.data, f.data, np.int32(j),
                         np.uint64(row), np.uint64(n_om * row))

    def _parallax_gather(self, arr, off, n):
        P = self.parallax
        self._launch("ev_gather_add", n, P["M1"].data, arr["frame"].data, arr["cell"].data, self.ptr_gpu.data,
                     self.seg_gpu.data, P["w1"].data, self.expo_gpu.data, arr["mu"].data, np.uint64(off),
                     np.uint64(n), np.uint64(self.n_seg))

    def parallax_total(self, coeffs):
        """sum over all cells of all frames of the parallax term at coeffs (for the objective's linear part)."""
        P = self.parallax
        if P is None:
            return 0.0
        self._parallax_M1(coeffs, None if self.n_subsets == 1 else None)
        e = self.expo_gpu.get().astype(np.float64)
        M1 = P["M1"].get().reshape(-1, self.n_seg)
        tot1 = P["tot1"].get().astype(np.float64)
        return float(e @ (M1.astype(np.float64) @ tot1))

    # ---------------------------------------------------------------- depth slabs (exact parallax)
    def set_depth_slabs(self, depth_x, depth_y, cos_a, sin_a, distance, depths, sign=1.0):
        """Sample-position parallax, exactly up to the depth discretisation: a voxel at depth d along the beam puts
        its spots at  2theta_r + sign * d * sin(2theta_r) cos(2theta_r) / L  (L = sample-detector distance; for
        the pixel-driven depth d = cos(a) X + sin(a) Y of image pixel (row, col) at projection angle a, X, Y:
        depth_x, depth_y (Ny, Nx) in the units of `distance`; sign: the direction of the beam in that frame).
        The sample is cut into J slabs by depth with hat weights on the nodes `depths` (piecewise-linear in depth;
        the end slabs take all beyond them): slab j has its own projection (the native projector weighted per angle
        and pixel by the hat) and its own cells (the profiles moved by the slab's shift), and
            mu = sum_j W_j A_j x + background,   sum_j A_j = A.
        Cost and memory: J projections and PF products per pass, J data-sized GPU arrays. The cells need a fixed
        numbering (built with cell_of_pixel, or each modelled pixel is kept as its cell). Rotation subsets, the
        first-order parallax term and the local operator are not supported with it."""
        from ..differentiable.absorption import AbsorptionOperator
        if self.parallax is not None:
            raise ValueError("the first-order parallax term and depth slabs exclude each other")
        if self.n_subsets > 1:
            raise NotImplementedError("depth slabs need subsets=1")
        if getattr(self.op, "coefficient_layout", "dense") != "dense":
            raise NotImplementedError("depth slabs need the (K, Ny, Nx) coefficient layout")
        op, q = self.op, self.queue
        X = np.asarray(depth_x, np.float64).ravel()
        Y = np.asarray(depth_y, np.float64).ravel()
        if X.size != op.Nx * op.Ny or Y.size != X.size:
            raise ValueError("depth_x, depth_y: (Ny, Nx) images")
        dep = np.asarray(cos_a, np.float64)[:, None] * X[None] + np.asarray(sin_a, np.float64)[:, None] * Y[None]
        d = np.sort(np.asarray(depths, np.float64).ravel())
        J = len(d)
        if J == 1:
            W = np.ones((1,) + dep.shape)
        else:
            W = np.stack([np.interp(dep, d, np.eye(J)[j]) for j in range(J)])
        ao = AbsorptionOperator(op, angle_chunk=1)
        ao.W = clarray.to_device(q, W.astype(np.float32).ravel())
        tt = np.asarray(op.two_theta_peaks, np.float64)
        self.slabs = dict(J=J, depths=d, ao=ao, sign=float(sign), L=float(distance),
                          g=np.sin(tt) * np.cos(tt) / float(distance), weights=W,
                          mask=clarray.to_device(q, np.ones(op.N_seg, np.uint8)),
                          M=[self.M] + [clarray.zeros(q, op.data_shape, np.float32) for _ in range(J - 1)])
        self._slab_cells()

    def _slab_cells(self):
        """The cells of every slab: the model's cells with the profiles moved by the slab's shift."""
        from .cells import DetectorCells
        from .profiles import ShiftedProfiles
        S, c, q = self.slabs, self.cells, self.queue
        S["cells"], S["gpu"] = [], []
        for dj in S["depths"]:
            delta = S["sign"] * dj * S["g"]
            if np.any(delta != 0):
                cj = DetectorCells(c.pixels, ShiftedProfiles(c.profiles, delta), c.n_eta, c.eta_angle_range,
                                   ring_scales=c.ring_scales, cell_of_pixel=c.pixel_cell, fixed_cells=True)
                if cj.n_cells != c.n_cells:
                    cj.n_cells = c.n_cells
                    cj.ptr = np.concatenate((cj.ptr, np.full(c.n_cells + 1 - len(cj.ptr), cj.ptr[-1])))
            else:
                cj = c
            S["cells"].append(cj)
            S["gpu"].append((clarray.to_device(q, cj.ptr.astype(np.int32)), clarray.to_device(q, cj.seg.astype(np.int32)),
                             clarray.to_device(q, cj.w.astype(np.float32)),
                             clarray.to_device(q, cj.seg_total.astype(np.float32))))

    def _slab_spmm_fwd(self, sb, ib, sino, data):
        from ..operators.single_phase_forward_operator import SPMM_TY
        op, ao = self.op, self.slabs["ao"]
        Kb, Kmax, CP, My = op.batches[ib]["K_batch"], op.K_batch_max, int(op.N_seg), int(op.My)
        ls, chunk = op._spmm_setup()
        kc = min(Kb, chunk)
        ao.k["spmm_forward_masked"](self.queue, (-(-CP // ls) * ls, -(-My // SPMM_TY), ao.R), (ls, 1, 1), sino.data,
                                    sb["row_ptr_f"].data, sb["col_k"].data, sb["val_f"].data, data.data,
                                    self.slabs["mask"].data, np.int32(ao.R), np.int32(My), np.int32(CP),
                                    np.int32(Kmax), np.int32(Kb), np.int32(kc), cl.LocalMemory(4 * SPMM_TY * kc))

    def _slab_spmm_adj(self, sb, ib, data, sino):
        from ..operators.single_phase_forward_operator import SPMM_TY
        op, ao = self.op, self.slabs["ao"]
        Kb, Kmax, CP, My = op.batches[ib]["K_batch"], op.K_batch_max, int(op.N_seg), int(op.My)
        ls, chunk = op._spmm_setup()
        jc = min(CP, chunk)
        ao.k["spmm_adjoint_masked"](self.queue, (-(-Kb // ls) * ls, -(-My // SPMM_TY), ao.R), (ls, 1, 1), data.data,
                                    sb["row_ptr_a"].data, sb["col_j"].data, sb["val_a"].data, sino.data,
                                    self.slabs["mask"].data, np.int32(ao.R), np.int32(My), np.int32(Kb), np.int32(CP),
                                    np.int32(Kmax), np.float32(ao.R / np.pi), np.int32(jc),
                                    cl.LocalMemory(4 * SPMM_TY * jc))

    def _slabs_direct(self, coeffs):
        """M_j = A_j x for every slab."""
        S, op = self.slabs, self.op
        ao = S["ao"]
        for M in S["M"]:
            M.fill(0.0)
        for ib, b in enumerate(op.batches):
            op.radon.gather(coeffs, op._img_k, b["k_start"], b["K_batch"], op.K_batch_max)
            sb = op._pf_batch(ib, forward=True)
            for j in range(S["J"]):
                ao._radon_fwd(op._img_k, op.coeffs_sino_C, j, op.K_batch_max)
                self._slab_spmm_fwd(sb, ib, op.coeffs_sino_C, S["M"][j])

    def _slabs_adjoint(self, targets, out):
        """out = sum_j A_j^T targets[j]."""
        S, op = self.slabs, self.op
        ao = S["ao"]
        for ib, b in enumerate(op.batches):
            sb = op._pf_batch(ib, forward=False)
            for j in range(S["J"]):
                self._slab_spmm_adj(sb, ib, targets[j], op.coeffs_sino_C)
                ao._radon_bwd(op.coeffs_sino_C, op._img_k, j, op.K_batch_max, j > 0)
            op.radon.scatter(op._img_k, out, b["k_start"], b["K_batch"], op.K_batch_max)

    # ---------------------------------------------------------------- the texture part (plain, first-order, slabs)
    def _tex_forward(self, coeffs, subset):
        if self.slabs is not None:
            self._slabs_direct(coeffs)
            return
        self.op.direct_cl(coeffs, self.M, subset=self._op_subset(subset))
        if self.parallax is not None:
            self._parallax_M1(coeffs, subset)

    def _tex_gather(self, arr, off, n, weights=None):
        """arr["mu"] = the texture part of the events (weights: other cell weights, a list per slab with slabs)."""
        if self.slabs is not None:
            S = self.slabs
            for j in range(S["J"]):
                ptr, seg, w, _ = S["gpu"][j]
                if weights is not None:
                    w = weights[j]
                self._launch("ev_gather" if j == 0 else "ev_gather_add", n, S["M"][j].data, arr["frame"].data,
                             arr["cell"].data, ptr.data, seg.data, w.data, self.expo_gpu.data, arr["mu"].data,
                             np.uint64(off), np.uint64(n), np.uint64(self.n_seg))
            return
        if weights is not None:
            self._launch("ev_gather", n, self.M.data, arr["frame"].data, arr["cell"].data, self.ptr_gpu.data,
                         self.seg_gpu.data, weights.data, self.expo_gpu.data, arr["mu"].data, np.uint64(off),
                         np.uint64(n), np.uint64(self.n_seg))
            return
        self._gather(arr, off, n)
        if self.parallax is not None:
            self._parallax_gather(arr, off, n)

    def _tex_targets(self, default):
        return self.slabs["M"] if self.slabs is not None else [default]

    def _tex_scatter(self, arr, off, n, targets):
        if self.slabs is not None:
            for j, t in enumerate(targets):
                ptr, seg, w, _ = self.slabs["gpu"][j]
                self._launch("ev_scatter", n, t.data, arr["frame"].data, arr["cell"].data, ptr.data, seg.data, w.data,
                             self.expo_gpu.data, arr["mu"].data, np.uint64(off), np.uint64(n), np.uint64(self.n_seg))
            return
        self._scatter(arr, off, n, targets[0])

    def _tex_adjoint(self, targets, out, subset):
        if self.slabs is not None:
            self._slabs_adjoint(targets, out)
            return
        self.op.adjoint_cl(targets[0], out, subset=self._op_subset(subset))

    def _host_vals(self):
        if getattr(self, "_hvals", None) is None or len(self._hvals) != self.n_events:
            self._hvals = np.empty(self.n_events, np.float32)
        return self._hvals

    def event_pass(self, coeffs, out, subset, fn, names=(), write_back=(), beta=None, beta_out=None):
        """One pass of a solver over the events of a subset:
            M = A_m x;  per chunk: mu = W M (arrays["mu"]), fn(arrays, off, n), back-projection of arrays["mu"];
            out = A_m^T (the back-projection).
        fn launches the per-event kernels on events off .. off + n - 1 of the device buffers in arrays ("frame",
        "cell", "count", "bg" if any, "mu" and the event arrays in names) and leaves the values to back-project in
        "mu". Event arrays in write_back are copied back to host memory (storage "host"). With a background basis:
        beta (GPU, (n_groups, L)) adds the background to mu before fn, and beta_out (if given) receives its
        back-projection (overwritten)."""
        sub = self._op_subset(subset)
        self._tex_forward(coeffs, subset)
        chunks = self.chunks(subset)
        if beta_out is not None:
            beta_out.fill(0.0)
        if self.storage == "gpu" or self.slabs is not None:
            vals = None if self.storage == "gpu" else self._host_vals()
            for a, b in chunks:
                arr, off, n = self._bind(a, b, names)
                self._tex_gather(arr, off, n)
                if beta is not None:
                    self._bg_gather(beta, arr, off, n)
                fn(arr, off, n)
                if vals is not None:          # host storage with slabs: the values wait on the host for the scatter
                    cl.enqueue_copy(self.queue, vals[a:b], arr["mu"].data)
                    for nm in write_back:
                        cl.enqueue_copy(self.queue, self._ev_arrays[nm][a:b], arr[nm].data)
            targets = self._tex_targets(self.M)
            for t in targets:
                self._zero_rows(t, subset)
            for a, b in chunks:
                arr, off, n = self._bind(a, b, names if vals is None else ())
                if vals is not None:
                    cl.enqueue_copy(self.queue, arr["mu"].data, vals[a:b])
                self._tex_scatter(arr, off, n, targets)
                if beta_out is not None:
                    self._bg_scatter(beta_out, arr, off, n)
            self._tex_adjoint(targets, out, subset)
            return
        self._zero_rows(self.G, subset)
        for a, b in chunks:
            arr, off, n = self._bind(a, b, names)
            self._gather(arr, off, n)
            if self.parallax is not None:
                self._parallax_gather(arr, off, n)
            if beta is not None:
                self._bg_gather(beta, arr, off, n)
            fn(arr, off, n)
            self._scatter(arr, off, n, self.G)
            if beta_out is not None:
                self._bg_scatter(beta_out, arr, off, n)
            for nm in write_back:
                cl.enqueue_copy(self.queue, self._ev_arrays[nm][a:b], arr[nm].data)
        self.op.adjoint_cl(self.G, out, subset=sub)

    def event_values(self, coeffs, fn, reduce, subset=None, beta=None):
        """sum over chunks of reduce(arrays, off, n) after mu = B x and fn(arrays, off, n) (fn may be None), over the
        subset's events (all events for None): e.g. the log-likelihood of the solvers' objective."""
        total = 0.0
        subs = range(self.n_subsets) if subset is None else [subset]
        for m in subs:
            msub = m if self.n_subsets > 1 else None
            self._tex_forward(coeffs, msub)
            for a, b in self.chunks(msub):
                arr, off, n = self._bind(a, b, ())
                self._tex_gather(arr, off, n)
                if beta is not None:
                    self._bg_gather(beta, arr, off, n)
                if fn is not None:
                    fn(arr, off, n)
                total += float(reduce(arr, off, n))
        return total

    # ---------------------------------------------------------------- the model as arrays
    def forward_cl(self, coeffs, mu, subset=None, beta=None, weights=None, compute_M=True):
        """mu[events of the subset] = (B x) there (no background), in the model's event order: mu is an
        (n_events,) float32 pyopencl array (storage "gpu") or NumPy array (storage "host")."""
        if self.storage == "gpu":
            check_device(mu, (self.n_events,), "mu")
        if compute_M:
            self._tex_forward(coeffs, subset)
        for a, b in self.chunks(subset):
            arr, off, n = self._bind(a, b, ())
            if self.storage == "gpu":
                arr["mu"] = mu
            # weights: other cell weights (e.g. a derivative) aligned with cells.w (a list per slab with slabs)
            self._tex_gather(arr, off, n, weights=weights)
            if beta is not None:
                self._bg_gather(beta, arr, off, n)
            if self.storage == "host":
                cl.enqueue_copy(self.queue, mu[a:b], arr["mu"].data)

    def adjoint_cl(self, r, coeffs, subset=None, beta_out=None):
        """coeffs = B_m^T r (r: (n_events,) in the model's order, a pyopencl array for storage "gpu", NumPy for
        "host"; only the subset's events are read)."""
        targets = self._tex_targets(self.G)
        for t in targets:
            self._zero_rows(t, subset)
        if beta_out is not None:
            beta_out.fill(0.0)
        for a, b in self.chunks(subset):
            arr, off, n = self._bind(a, b, ())
            if self.storage == "gpu":
                check_device(r, (self.n_events,), "r")
                arr["mu"] = r
            else:
                cl.enqueue_copy(self.queue, arr["mu"].data, np.ascontiguousarray(r[a:b], dtype=np.float32))
            self._tex_scatter(arr, off, n, targets)
            if beta_out is not None:
                self._bg_scatter(beta_out, arr, off, n)
        self._tex_adjoint(targets, coeffs, subset)

    def sensitivity_cl(self, coeffs, subset=None):
        """coeffs = B_m^T 1 over ALL cells of the subset's frames (zero counts included)."""
        om = self._all_omegas if (subset is None or not self._op_subsets) else self._sub_omegas[subset]
        n_om = self.op.N_Omega if (subset is None or not self._op_subsets) else len(self.subsets[subset])
        targets = self._tex_targets(self.M)
        tots = [g[3] for g in self.slabs["gpu"]] if self.slabs is not None else [self.tot_gpu]
        for t, tot in zip(targets, tots):
            self._launch("fill_sensitivity", n_om * self.op.My * self.n_seg, t.data, om.data, self.expo_gpu.data,
                         tot.data, np.uint64(self.op.My), np.uint64(self.n_seg),
                         np.uint64(n_om * self.op.My * self.n_seg))
        self._tex_adjoint(targets, coeffs, subset)

    # ---------------------------------------------------------------- NumPy
    def _host_events(self):
        return np.zeros(self.n_events, np.float32)

    def forward(self, coeffs, beta=None):
        """(n_events,) B x (+ the background for beta) in the model's event order (model.count_cpu has the counts
        in that order)."""
        x = clarray.to_device(self.queue, np.ascontiguousarray(coeffs, dtype=np.float32))
        bg = None if beta is None else clarray.to_device(self.queue, np.ascontiguousarray(beta, dtype=np.float32))
        if self.storage == "gpu":
            mu = clarray.zeros(self.queue, (self.n_events,), np.float32)
            for m in range(self.n_subsets):
                self.forward_cl(x, mu, subset=m if self.n_subsets > 1 else None, beta=bg)
            return mu.get()
        mu = self._host_events()
        for m in range(self.n_subsets):
            self.forward_cl(x, mu, subset=m if self.n_subsets > 1 else None, beta=bg)
        return mu

    def adjoint(self, r, background=False):
        """B^T r (and, with background=True, the background block's back-projection too: (coeffs, beta))."""
        out = clarray.zeros(self.queue, self.op.coeff_shape, np.float32)
        acc = np.zeros(self.op.coeff_shape)
        bout = clarray.zeros(self.queue, self.bgb.shape, np.float32) if background else None
        bacc = np.zeros(self.bgb.shape) if background else None
        rr = np.ascontiguousarray(r, dtype=np.float32)
        rd = clarray.to_device(self.queue, rr) if self.storage == "gpu" else rr
        for m in range(self.n_subsets):
            self.adjoint_cl(rd, out, subset=m if self.n_subsets > 1 else None, beta_out=bout)
            acc += out.get()
            if background:
                bacc += bout.get()
        return (acc.astype(np.float32), bacc.astype(np.float32)) if background else acc.astype(np.float32)

    def sensitivity(self):
        out = clarray.zeros(self.queue, self.op.coeff_shape, np.float32)
        self.sensitivity_cl(out)
        return out.get()

    @property
    def count_cpu(self):
        return self.events.count[self.order]

    @property
    def background_cpu(self):
        return None if self._bg_in is None else self._bg_in[self.order]

    def to_input_order(self, a):
        out = np.empty_like(a)
        out[self.order] = a
        return out

    def deviance(self, coeffs, eps=1e-6, beta=None):
        """Poisson deviance of all cells (>= 0): sum (mu - n + n log(n / mu)) = <s, x> + bg_total - sum n
        + sum_events n log(n / mu). NumPy, for checks (the solvers compute it on the GPU)."""
        mu = self.forward(coeffs, beta=beta).astype(np.float64)
        bg = self.background_cpu
        if bg is not None:
            mu += bg
        n = self.count_cpu.astype(np.float64)
        s = self.sensitivity().astype(np.float64)
        lin = float((s * np.asarray(coeffs, np.float64)).sum()) + self.background_total
        if beta is not None:
            lin += float((self.bg_sens * np.asarray(beta, np.float64)).sum())
        mu = np.maximum(mu, eps)
        return lin - n.sum() + float(np.sum(np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0) / mu), 0.0)))

    def frame_prediction(self, M_frame):
        """The model of every used pixel of one frame from that frame's data row M_frame (N_seg,) (e.g.
        op.direct(x)[i_omega, i_y]): (P,) expected counts per pixel (before exposure), for displays. With cells of
        several pixels, every pixel shows its cell's total."""
        if self.slabs is not None:
            raise NotImplementedError("frame_prediction with depth slabs")
        c = self.cells
        P = c.pixels.n_pixels
        out = np.zeros(P)
        if c.nnz:
            vals = c.w.astype(np.float64) * np.asarray(M_frame, np.float64)[c.seg]
            cell_mu = np.add.reduceat(vals, c.ptr[:-1].clip(max=len(vals) - 1))
            cell_mu[np.diff(c.ptr) == 0] = 0.0
            ok = c.pixel_cell >= 0
            out[ok] = cell_mu[c.pixel_cell[ok]]
        return out


def powder_ring_scales(cells, events):
    """Ring scales from the data: s_r = (counts in ring r) / (the ring's model weight summed over all frames), the
    scale at which a powder (the same density M in every channel) reproduces every ring's total; the counterpart of
    normalising integrated data per ring. Needs cells that lie in one ring each (disjoint windows)."""
    c = cells
    ring_of_entry = c.ring_of_seg[c.seg]
    cell_ring = np.full(c.n_cells, -1, dtype=np.int64)
    first = c.ptr[:-1]
    has = np.diff(c.ptr) > 0
    cell_ring[has] = ring_of_entry[first[has]]
    # every cell's entries in one ring
    if np.any(ring_of_entry != np.repeat(cell_ring, np.diff(c.ptr))):
        raise ValueError("a cell spans several rings: ring scales from totals need disjoint windows")
    counts = np.bincount(cell_ring[events.cell], weights=events.count.astype(np.float64), minlength=c.n_rings)
    unscaled = np.bincount(c.ring_of_seg, weights=c.seg_total, minlength=c.n_rings) / np.maximum(c.ring_scales, 1e-300)
    weight = unscaled * float(events.exposure.astype(np.float64).sum())
    return counts / np.maximum(weight, 1e-300)


class DenseRawDetectorModel(RawDetectorModel):
    """RawDetectorModel for counts of EVERY cell of every frame (background-dominated detectors, where nearly all
    cells count): counts (n_frames, n_cells) in host memory (NumPy, any numeric dtype; frame = i_omega * My + i_y),
    no frame / cell index per event. Events are the cells of the frames used, ordered by subset, then frame, then
    cell; the GPU receives blocks of whole frames (chunk_frames) in every pass. Only solvers without per-event state
    run on it (ListModeMLEM / OSEM).

    frames : the frames used (e.g. the training frames; default all); exposure (n_frames,) (0 for unused frames is
    set automatically).
    """

    def __init__(self, operator, cells, counts, exposure=None, frames=None, subsets=1, chunk_frames=32,
                 background_basis=None, buffers=None):
        from .events import EventList
        op = operator
        n_frames = int(op.N_Omega) * int(op.My)
        counts = counts.reshape(n_frames, -1)
        if counts.shape[1] != cells.n_cells:
            raise ValueError("counts: one column per cell")
        self.counts_host = counts
        self.frames_used = np.arange(n_frames) if frames is None else np.unique(np.asarray(frames, np.int64))
        expo = np.ones(n_frames, np.float32) if exposure is None else np.asarray(exposure, np.float32).ravel().copy()
        mask = np.zeros(n_frames, bool)
        mask[self.frames_used] = True
        expo[~mask] = 0.0
        self.chunk_frames = int(chunk_frames)
        # a stand-in EventList with no events carries the shape and the exposure for the base class
        stub = EventList(np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32), op.N_Omega, op.My,
                         cells.n_cells, expo.reshape(op.N_Omega, op.My))
        self._dense_ready = False
        super().__init__(op, cells, stub, subsets=subsets, storage="host", chunk_events=self.chunk_frames * cells.n_cells,
                         background_basis=background_basis, buffers=buffers)
        self.n_events = len(self.frames_used) * cells.n_cells
        self._dense_ready = True
        self.set_subsets(subsets)
        self.n_total = float(sum(np.asarray(counts[f], np.float64).sum() for f in self.frames_used))

    def set_subsets(self, subsets):
        if not getattr(self, "_dense_ready", False):
            return super().set_subsets(subsets)
        op = self.op
        if np.isscalar(subsets) and int(subsets) == 1:
            self.subsets = [np.arange(op.N_Omega)]
            self._op_subsets = False
        else:
            if getattr(self, "slabs", None) is not None:
                raise NotImplementedError("depth slabs need subsets=1")
            self.subsets = op.set_omega_subsets(subsets)
            self._op_subsets = True
        M = len(self.subsets)
        sub_of_omega = np.full(op.N_Omega, -1, np.int64)
        for m, s in enumerate(self.subsets):
            sub_of_omega[s] = m
        om = self.frames_used // op.My
        self.sub_frames = [self.frames_used[sub_of_omega[om] == m] for m in range(M)]
        nc = self.cells.n_cells
        self.ev_start = np.concatenate(([0], np.cumsum([len(f) * nc for f in self.sub_frames]))).astype(np.int64)
        self._sub_omegas = [clarray.to_device(self.queue, s.astype(np.int32)) for s in self.subsets]
        self._all_frames = np.concatenate(self.sub_frames)
        expo = self.events.exposure.ravel()
        if self.bgb is not None:
            om_all = np.arange(self.n_frames) // op.My
            self.bg_sens_sub = [self.bgb.sensitivity(expo, np.flatnonzero((sub_of_omega[om_all] == m) & (expo > 0)))
                                for m in range(M)]
            self.bg_sens = self.bgb.sensitivity(expo)
        self._ev_arrays = {}
        self._work = None
        n = self.chunk_frames * nc
        self._chunk_n = n
        q = self.queue
        self._dev = {"frame": clarray.empty(q, n, np.int32), "count": clarray.empty(q, n, np.float32),
                     "mu": clarray.empty(q, n, np.float32),
                     "cell": clarray.to_device(q, np.tile(np.arange(nc, dtype=np.int32), self.chunk_frames))}
        self.bg_gpu = None
        self.order = None

    def chunks(self, subset=None):
        a, b = self.ev_range(subset)
        step = self._chunk_n
        return [(i, min(i + step, b)) for i in range(a, b, step)]

    def _bind(self, a, b, names, upload=True):
        if names:
            raise NotImplementedError("per-event solver arrays (SPDHG) are not kept for dense counts: use OSEM / MLEM")
        nc = self.cells.n_cells
        frames = self._all_frames[a // nc: (b + nc - 1) // nc]
        if upload:
            cl.enqueue_copy(self.queue, self._dev["frame"].data, np.repeat(frames.astype(np.int32), nc))
            cl.enqueue_copy(self.queue, self._dev["count"].data,
                            np.ascontiguousarray(self.counts_host[frames], dtype=np.float32).ravel())
        return dict(self._dev), 0, b - a

    @property
    def count_cpu(self):
        raise NotImplementedError("dense counts: use counts_host")

    def event_array(self, name, fill=0.0):
        raise NotImplementedError("per-event solver arrays are not kept for dense counts: use OSEM / MLEM")

    def forward_frames(self, coeffs, beta=None):
        """(n_frames_used, n_cells) expected counts of the frames used (in the order of _all_frames), NumPy."""
        x = clarray.to_device(self.queue, np.ascontiguousarray(coeffs, dtype=np.float32))
        bg = None if beta is None else clarray.to_device(self.queue, np.ascontiguousarray(beta, dtype=np.float32))
        out = np.zeros((len(self._all_frames), self.cells.n_cells), np.float32)
        nc = self.cells.n_cells
        for m in range(self.n_subsets):
            msub = m if self.n_subsets > 1 else None
            self._tex_forward(x, msub)
            for a, b in self.chunks(msub):
                arr, off, n = self._bind(a, b, ())
                self._tex_gather(arr, off, n)
                if bg is not None:
                    self._bg_gather(bg, arr, off, n)
                out[a // nc: b // nc] = arr["mu"].get()[:n].reshape(-1, nc)
        return out
