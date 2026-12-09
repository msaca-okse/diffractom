"""EtaBinnedOperator: an operator computed on f-times coarser azimuthal (eta) bins, spread back to the data's bins.

    A x = S (B x)

    B   an operator built on the coarse eta bins (eta_binned_cfg(cfg, f): every coarse bin the union of f
        consecutive bins of the data); it predicts the MEAN over each coarse bin.
    S   spreads every coarse bin to its f fine bins (each gets the coarse mean); S^T sums the f fine bins.

The adjoint is the exact transpose, A^T r = B^T (S^T r). The data, losses, weights and held-out scores stay on the
fine bins: only the model is piecewise constant in eta. For a Poisson or least-squares loss with weights that are
equal within each coarse bin the fit is the same as fitting B to the data summed over the f bins; with zero weights
on some fine bins (masked eta ranges) the masked bins simply do not count.

Cost: B has about f times fewer data columns, so its PF matrix has fewer entries (fewer when the kernels are
narrower than f bins; a wide kernel spans fewer bins). The spread / sum are data-sized passes. Worth it where the
kernels are wide compared with the eta bins (aggregates, broad ODFs) or where the PF matrix does not fit.

Memory: the coarse prediction of one omega subset's rows at a time goes into a scratch array shared by all
EtaBinnedOperators of a context; calls on all rows run subset by subset (the subsets set with set_omega_subsets,
or n_chunks interleaved chunks, plus the rows in no subset). With subset=m the data array may hold all rows or only
the subset's (subset_data_shape(m)), as for the other operators.
"""
import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from ._cfg import uses_old_keys, upgrade_cfg

_SRC = r"""
__kernel void eb_spread(__global float *out, __global const float *inp, __global const int *rows, const int My,
                        const int Ns, const int Nc, const int f, const int cin, const int cout, const int add)
{   // out[o, y, e, c] (+)= inp[o, y, e / f, c]   (fine <- coarse)
    const int s = get_global_id(0), y = get_global_id(1), r = get_global_id(2);
    if (s >= Ns || y >= My) return;
    const long o = rows[r];
    const int Nsc = Ns / f, e = s / Nc, c = s - e * Nc;
    const long ib = ((cin ? (long)r : o) * My + y) * (long)Nsc + (long)(e / f) * Nc + c;
    const long ob = ((cout ? (long)r : o) * My + y) * (long)Ns + s;
    if (add) out[ob] += inp[ib];
    else out[ob] = inp[ib];
}
__kernel void eb_sum(__global float *out, __global const float *inp, __global const int *rows, const int My,
                     const int Ns, const int Nc, const int f, const int cin, const int cout)
{   // out[o, y, j, c] = sum_i inp[o, y, j f + i, c]   (coarse <- fine)
    const int Nsc = Ns / f;
    const int s = get_global_id(0), y = get_global_id(1), r = get_global_id(2);
    if (s >= Nsc || y >= My) return;
    const long o = rows[r];
    const int j = s / Nc, c = s - j * Nc;
    const long ib = ((cin ? (long)r : o) * My + y) * (long)Ns + (long)j * f * Nc + c;
    const long ob = ((cout ? (long)r : o) * My + y) * (long)Nsc + s;
    float acc = 0.0f;
    for (int i = 0; i < f; i++)
        acc += inp[ib + (long)i * Nc];
    out[ob] = acc;
}
__kernel void eb_zero(__global float *out, __global const int *rows, const long row)
{   // out[rows[r], :] = 0
    const long i = get_global_id(0), r = get_global_id(1);
    if (i < row) out[rows[r] * row + i] = 0.0f;
}
"""

_SCRATCH = {}      # context -> one subset's rows of coarse data, shared by every EtaBinnedOperator of the context
_PROGRAMS = {}
# attributes of the inner operator that must not show through: they would let a solver bypass the spreading
# (fused batch adjoints, coefficient streaming) or describe the coarse eta grid
_HIDDEN = {"adjoint_batches_cl", "_streamer", "release_streamer", "eta_angles", "eta_angle_range"}


def eta_binned_cfg(cfg, f):
    """The cfg of eta bins f times wider: every coarse bin the union of f consecutive bins of cfg["eta_angles"]
    (centers = their means). N_eta must be a multiple of f. A cfg with the keys of diffractom <= 0.3 is converted."""
    f = int(f)
    c = upgrade_cfg(cfg) if uses_old_keys(cfg) else dict(cfg)
    if f == 1:
        return c
    e = np.asarray(c["eta_angles"], np.float64)
    if f < 1 or e.size % f:
        raise ValueError(f"eta binning: f must divide N_eta ({e.size}), not {f}")
    c["eta_angles"] = e.reshape(-1, f).mean(axis=1)
    return c


class EtaBinnedOperator:
    """A x = S (B x): B on f-times coarser eta bins, spread back to the data's bins (module docstring).

    operator : B, any diffractom operator (SinglePhaseForwardOperator, LocalSinglePhaseForwardOperator,
        RayFactorOperator around one, ...) built on eta_binned_cfg(cfg, f), data (N_Omega, My, N_eta / f, N_ch).
    f : the number of data bins per coarse bin.
    n_chunks : the number of interleaved chunks for calls on all rows before set_omega_subsets is called.

    data_shape is (N_Omega, My, N_eta, N_ch) of the fine bins (or flat (N_Omega, My, N_eta x N_ch), as the inner one). Attributes not defined here (coefficient shapes,
    masks, K, ...) are the inner operator's.
    """

    def __init__(self, operator, f, *, n_chunks=8):
        self.op = operator
        self.f = int(f)
        if self.f < 1:
            raise ValueError(f"f must be >= 1, not {f}")
        self.queue, self.ctx = operator.queue, operator.ctx
        ds = tuple(int(n) for n in operator.data_shape)
        self.inner_data_shape = ds
        self.N_Omega, self.My = ds[:2]
        if len(ds) == 4:
            ne, self.N_ch = ds[2], ds[3]
        elif len(ds) == 3:      # flat segments (integration windows): eta-major, N_seg = N_eta x channels
            ne = int(operator.N_eta)
            if ne < 1 or ds[2] % ne:
                raise ValueError(f"flat data {ds} with N_eta = {ne}: the segments are not N_eta x channels")
            self.N_ch = ds[2] // ne
        else:
            raise ValueError(f"EtaBinnedOperator needs data (N_Omega, My, N_eta, N_ch) or (N_Omega, My, N_seg), not {ds}")
        self.N_eta = ne * self.f
        self.data_shape = (self.N_Omega, self.My, self.N_eta, self.N_ch) if len(ds) == 4 else \
            (self.N_Omega, self.My, self.N_eta * self.N_ch)
        self.N_seg = self.N_eta * self.N_ch
        key = self.ctx.int_ptr
        if key not in _PROGRAMS:
            _PROGRAMS[key] = cl.Program(self.ctx, _SRC).build()
        self._prg = _PROGRAMS[key]
        self._k = {n: cl.Kernel(self._prg, n) for n in ("eb_spread", "eb_sum", "eb_zero")}
        self._rows_all = clarray.to_device(self.queue, np.arange(self.N_Omega, dtype=np.int32))
        self._gacc = self._bacc = None
        self._chunking = False
        self.n_chunks = int(n_chunks)
        old = getattr(operator, "omega_subsets", None)
        if old is None:
            self.release_omega_subsets()
        else:
            self.set_omega_subsets([np.asarray(s) for s in old])

    # ---------------- omega subsets ----------------
    def set_omega_subsets(self, subsets):
        """As the inner operator's (a number: interleaved subsets); the inner operator also gets the rows in no
        subset as one more, for calls on all rows."""
        subsets = self._set(subsets)
        self.n_user = len(subsets)
        return subsets

    def _set(self, subsets):
        if np.isscalar(subsets):
            subsets = [np.arange(m, self.N_Omega, int(subsets)) for m in range(int(subsets))]
        subsets = [np.unique(np.asarray(s, np.int64)) for s in subsets]
        rest = np.setdiff1d(np.arange(self.N_Omega), np.concatenate(subsets))
        self._full = subsets + ([rest] if rest.size else [])
        self._apply_subsets(user=True)
        return subsets

    def _apply_subsets(self, user=False):
        self._whole = False
        old = getattr(self.op, "omega_subsets", None)
        if old is None or len(old) != len(self._full) or not all(np.array_equal(a, b) for a, b in zip(old, self._full)):
            try:
                self.op.set_omega_subsets(self._full)
            except NotImplementedError:
                if user and not self._chunking:
                    raise
                # an operator without omega subsets (pf_mode "dense"): calls on all rows in one piece
                self._full, self._whole = [np.arange(self.N_Omega)], True
        self._rows_sub = [clarray.to_device(self.queue, np.asarray(s, np.int32)) for s in self._full]
        n = max(len(s) for s in self._full) * self.My * (self.N_seg // self.f)
        key = self.ctx.int_ptr
        if key not in _SCRATCH or _SCRATCH[key].size < n:
            if key in _SCRATCH:
                _SCRATCH[key].base_data.release()
            _SCRATCH[key] = clarray.empty(self.queue, (n,), np.float32)

    def release_omega_subsets(self):
        """Drop the user's subsets: calls on all rows run over n_chunks interleaved chunks (in one piece for an
        inner operator without omega subsets)."""
        self._chunking = True
        try:
            self._set(min(self.n_chunks, self.N_Omega))
        finally:
            self._chunking = False
        self.n_user = 0

    def _ensure(self):
        if not self._whole and getattr(self.op, "omega_subsets", None) is None:
            self._apply_subsets()

    @property
    def omega_subsets(self):
        return self._full[:self.n_user] if self.n_user else None

    @property
    def _sub_omegas(self):
        return self._rows_sub[:self.n_user] if self.n_user else None

    def subset_data_shape(self, subset):
        return (len(self._full[int(subset)]),) + self.data_shape[1:]

    def zero_subset_rows(self, data, subset):
        rows = self._full[int(subset)]
        if int(data.shape[0]) == len(rows) < self.N_Omega:
            data.fill(0)
            return
        row = self.My * self.N_seg
        self._k["eb_zero"](self.queue, (-(-row // 256) * 256, len(rows)), (256, 1), data.data, self._rows_sub[int(subset)].data,
                          np.int64(row))

    # ---------------- products ----------------
    def _view(self, m):
        n = len(self._full[m])
        shp = (n,) + self.inner_data_shape[1:]
        return _SCRATCH[self.ctx.int_ptr][:int(np.prod(shp))].reshape(shp)

    def _spread(self, out, inp, rows, cin, cout, add):
        gs = (-(-self.N_seg // 64) * 64, self.My, int(rows.size))
        self._k["eb_spread"](self.queue, gs, (64, 1, 1), out.data, inp.data, rows.data, np.int32(self.My),
                            np.int32(self.N_seg), np.int32(self.N_ch), np.int32(self.f), np.int32(cin),
                            np.int32(cout), np.int32(add))

    def _sum(self, out, inp, rows, cin, cout):
        nsc = self.N_seg // self.f
        gs = (-(-nsc // 64) * 64, self.My, int(rows.size))
        self._k["eb_sum"](self.queue, gs, (64, 1, 1), out.data, inp.data, rows.data, np.int32(self.My),
                         np.int32(self.N_seg), np.int32(self.N_ch), np.int32(self.f), np.int32(cin), np.int32(cout))

    def _compact(self, a, subset):
        return subset is not None and int(a.shape[0]) == len(self._full[int(subset)]) < self.N_Omega

    def _subsets_of(self, subset):
        self._ensure()
        return range(len(self._full)) if subset is None else [int(subset)]

    def direct_cl(self, coeffs, data, subset=None, accumulate=False):
        """data = S B coeffs (subset m: only the subset's rows; accumulate: add to data)."""
        co = int(self._compact(data, subset))
        for m in self._subsets_of(subset):
            t = self._view(m)
            self.op.direct_cl(coeffs, t, subset=None if self._whole else m)
            self._spread(data, t, self._rows_sub[m], cin=1, cout=co, add=int(accumulate))
        return data

    def adjoint_cl(self, data, coeffs, subset=None):
        """coeffs = B^T S^T data (subset m: from the subset's rows)."""
        ci = int(self._compact(data, subset))
        for j, m in enumerate(self._subsets_of(subset)):
            t = self._view(m)
            self._sum(t, data, self._rows_sub[m], cin=ci, cout=1)
            if j == 0:
                self.op.adjoint_cl(t, coeffs, subset=None if self._whole else m)
            else:
                if self._gacc is None or self._gacc.shape != coeffs.shape:
                    self._gacc = clarray.empty_like(coeffs)
                self.op.adjoint_cl(t, self._gacc, subset=None if self._whole else m)
                coeffs += self._gacc
        return coeffs

    # batch-level products of batched operators (SinglePhaseForwardOperator: SPDHG, PDHG, FISTAPoisson use them)
    def _direct_batch(self, src, k_src, K_src, ib, data, subset=None):
        """Add S B_ib src to data (B_ib: orientation batch ib of the inner operator)."""
        co = int(self._compact(data, subset))
        for m in self._subsets_of(subset):
            t = self._view(m)
            t.fill(0.0)
            self.op._direct_batch(src, k_src, K_src, ib, t, None if self._whole else m)
            self._spread(data, t, self._rows_sub[m], cin=1, cout=co, add=1)

    def _adjoint_batch(self, data, ib, target, k_target, K_target, subset=None):
        """B_ib^T S^T data into orientations k_target ... of target (subset m: from its rows)."""
        ci = int(self._compact(data, subset))
        for j, m in enumerate(self._subsets_of(subset)):
            t = self._view(m)
            self._sum(t, data, self._rows_sub[m], cin=ci, cout=1)
            if j == 0:
                self.op._adjoint_batch(t, ib, target, k_target, K_target, None if self._whole else m)
                continue
            # all rows: the chunks' parts add up (the inner call overwrites its orientations)
            kb = int(self.op.batches[ib]["K_batch"])
            npix = int(self.op.Nx) * int(self.op.Ny)
            if self._bacc is None or self._bacc.size < kb * npix:
                self._bacc = clarray.empty(self.queue, (kb * npix,), np.float32)
            g = self._bacc[:kb * npix]
            self.op._adjoint_batch(t, ib, g, 0, kb, None if self._whole else m)
            tv = target.reshape(-1)[k_target * npix:(k_target + kb) * npix]
            tv += g

    def direct(self, coeffs):
        """NumPy in and out."""
        x = coeffs if isinstance(coeffs, clarray.Array) else \
            clarray.to_device(self.queue, np.ascontiguousarray(coeffs, np.float32))
        d = clarray.empty(self.queue, self.data_shape, np.float32)
        return self.direct_cl(x, d).get()

    def adjoint(self, data):
        """NumPy in and out."""
        d = data if isinstance(data, clarray.Array) else \
            clarray.to_device(self.queue, np.ascontiguousarray(data, np.float32))
        x = clarray.empty(self.queue, tuple(self.op.coeff_shape), np.float32)
        return self.adjoint_cl(d, x).get()

    def device_bytes(self):
        return int(self.op.device_bytes()) if hasattr(self.op, "device_bytes") else 0

    def resolved(self):
        """The resolved options of the wrapped operator (diffractom.provenance) and this wrapper's eta binning: the
        wrapped operator was built on eta_binned_cfg(cfg, f); rebuild it with its "replay" and wrap it again."""
        from ..utils.provenance import entry
        rec = dict(self.op.resolved())
        rec["eta_binning"] = entry(self.f, self.f, "given: EtaBinnedOperator(op, f) on eta_binned_cfg(cfg, f)", True)
        return rec

    def __getattr__(self, name):
        if name == "op" or name in _HIDDEN:
            raise AttributeError(name)
        return getattr(self.op, name)
