"""RayFactorOperator: known factors of the measurement applied to any operator's prediction, in data space.

    A' x = S . G [ T . X . (A x) ]

    T (N_Omega, My)            transmission of every ray (sample absorption on the way in, beam monitor, 1 / flux)
    X (N_Omega, My, N_seg)     a factor per ray and segment (absorption on the way out of the diffracted beams)
    S (N_seg,)                 a factor per segment (window or ring scales)
    G                          the lateral beam profile: a Gaussian blur along the translation axis (sigma in
                               translation steps, symmetric taps, zero outside the scan)

The adjoint is the exact transpose, A'^T r = A^T [ T . X . G (S . r) ] (G symmetric). Every factor is optional.

Memory: the inner operator writes one omega subset's rows at a time into a scratch array shared by all
RayFactorOperators of a context, so the wrapper needs no data-sized array. Calls on all rows run subset by subset
(the subsets set with set_omega_subsets, or n_chunks interleaved chunks, plus the rows in no subset). With subset=m
the data array may hold all rows or only the subset's (subset_data_shape(m)), as for the other operators.
"""
import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

_SRC = r"""
__kernel void rf_fwd(__global float *out, __global const float *inp, __global const float *T,
                     __global const int *rows, __constant float *k, const int R, const int My, const int Ns,
                     __global const float *S, __global const float *X, const int hx, const int cin, const int cout,
                     const int add)
{   // out[o, y, s] (+)= S[s] sum_d k[d] T[o, y + d] X[o, y + d, s] inp[o, y + d, s]
    const int s = get_global_id(0), y = get_global_id(1), r = get_global_id(2);
    if (s >= Ns || y >= My) return;
    const long o = rows[r];
    const long base = o * (long)My * Ns, ibase = (cin ? (long)r : o) * (long)My * Ns,
               obase = (cout ? (long)r : o) * (long)My * Ns;
    float acc = 0.0f;
    for (int d = -R; d <= R; d++) {
        const int yy = y + d;
        if (yy < 0 || yy >= My) continue;
        const float x = hx ? X[base + (long)yy * Ns + s] : 1.0f;
        acc += k[d + R] * T[o * My + yy] * x * inp[ibase + (long)yy * Ns + s];
    }
    if (add) out[obase + (long)y * Ns + s] += S[s] * acc;
    else out[obase + (long)y * Ns + s] = S[s] * acc;
}
__kernel void rf_adj(__global float *out, __global const float *inp, __global const float *T,
                     __global const int *rows, __constant float *k, const int R, const int My, const int Ns, const int p,
                     __global const float *S, __global const float *X, const int hx, const int cin, const int cout)
{   // out[o, y, s] = (S[s] T[o, y] X[o, y, s])^p sum_d k[d] inp[o, y + d, s]
    const int s = get_global_id(0), y = get_global_id(1), r = get_global_id(2);
    if (s >= Ns || y >= My) return;
    const long o = rows[r];
    const long base = o * (long)My * Ns, ibase = (cin ? (long)r : o) * (long)My * Ns,
               obase = (cout ? (long)r : o) * (long)My * Ns;
    float acc = 0.0f;
    for (int d = -R; d <= R; d++) {
        const int yy = y + d;
        if (yy < 0 || yy >= My) continue;
        acc += k[d + R] * inp[ibase + (long)yy * Ns + s];
    }
    const float t = T[o * My + y] * S[s] * (hx ? X[base + (long)y * Ns + s] : 1.0f);
    out[obase + (long)y * Ns + s] = (p == 2 ? t * t : t) * acc;
}
"""

_SCRATCH = {}      # context -> one subset's rows of data, shared by every RayFactorOperator of the context
_PROGRAMS = {}


def gaussian_taps(sigma, truncate=4.0):
    """Normalized Gaussian taps (2R + 1,) and R; sigma <= 0: no blur."""
    if sigma <= 0:
        return np.ones(1, np.float32), 0
    R = int(np.ceil(truncate * sigma))
    d = np.arange(-R, R + 1, dtype=np.float64)
    k = np.exp(-0.5 * (d / sigma) ** 2)
    return (k / k.sum()).astype(np.float32), R


class RayFactorOperator:
    """A' x = S . G [ T . X . (A x) ] around an operator A (module docstring).

    operator : any diffractom operator with omega subsets (SinglePhaseForwardOperator, LocalSinglePhaseForwardOperator).
    transmission : (N_Omega, My) or None (1).
    factors : (N_Omega, My, N_seg) or the data shape, NumPy (uploaded) or a pyopencl array (used as given, so several
        operators can share one), or None (1).
    segment_scale : (N_seg,) or None (1).
    beam_sigma : the lateral beam profile's standard deviation in translation steps (0: none).
    n_chunks : the number of interleaved chunks for calls on all rows before set_omega_subsets is called.

    Attributes not defined here (coefficient shapes, masks, ...) are the inner operator's.
    """

    def __init__(self, operator, transmission=None, factors=None, segment_scale=None, beam_sigma=0.0, *, n_chunks=8):
        self.op = operator
        self.queue, self.ctx = operator.queue, operator.ctx
        self.data_shape = tuple(int(n) for n in operator.data_shape)
        self.N_Omega, self.My = self.data_shape[:2]
        self.N_seg = int(np.prod(self.data_shape[2:]))
        key = self.ctx.int_ptr
        if key not in _PROGRAMS:
            _PROGRAMS[key] = cl.Program(self.ctx, _SRC).build()
        self._prg = _PROGRAMS[key]
        self._rows_all = clarray.to_device(self.queue, np.arange(self.N_Omega, dtype=np.int32))
        self._gacc = None
        self.set_transmission(transmission)
        self.set_factors(factors)
        self.set_segment_scale(segment_scale)
        self.set_beam_sigma(beam_sigma)
        self.n_chunks = int(n_chunks)
        old = getattr(operator, "omega_subsets", None)
        if old is None:
            self.release_omega_subsets()
        else:
            self.set_omega_subsets([np.asarray(s) for s in old])

    # ---------------- the factors ----------------
    def set_transmission(self, T):
        T = np.ones((self.N_Omega, self.My), np.float32) if T is None else np.asarray(T, np.float32)
        if T.shape != (self.N_Omega, self.My):
            raise ValueError(f"transmission shape {T.shape} != (N_Omega, My) = {(self.N_Omega, self.My)}")
        self.transmission = T
        self._T = clarray.to_device(self.queue, np.ascontiguousarray(T))

    def set_factors(self, X):
        if X is None:
            self._X, self._hx = clarray.zeros(self.queue, 1, np.float32), 0
            return
        if int(np.prod(X.shape)) != self.N_Omega * self.My * self.N_seg or X.shape[:2] != (self.N_Omega, self.My):
            raise ValueError(f"factors shape {tuple(X.shape)} != the data shape {self.data_shape}")
        self._own_X = not isinstance(X, clarray.Array)   # a pyopencl array given may be shared by several operators
        self._X = X if isinstance(X, clarray.Array) else \
            clarray.to_device(self.queue, np.ascontiguousarray(X, np.float32))
        self._hx = 1

    def set_segment_scale(self, S):
        S = np.ones(self.N_seg, np.float32) if S is None else np.asarray(S, np.float32).ravel()
        if S.size != self.N_seg:
            raise ValueError(f"segment_scale has {S.size} entries, N_seg = {self.N_seg}")
        self.segment_scale = S
        self._S = clarray.to_device(self.queue, np.ascontiguousarray(S))

    def set_beam_sigma(self, sigma):
        self.beam_sigma = float(sigma)
        k, self._R = gaussian_taps(self.beam_sigma)
        self._k = clarray.to_device(self.queue, k)

    # ---------------- omega subsets ----------------
    def set_omega_subsets(self, subsets):
        """As the inner operator's (a number: interleaved subsets); the inner operator also gets the rows in no
        subset as one more, for calls on all rows."""
        if np.isscalar(subsets):
            subsets = [np.arange(m, self.N_Omega, int(subsets)) for m in range(int(subsets))]
        subsets = [np.unique(np.asarray(s, np.int64)) for s in subsets]
        rest = np.setdiff1d(np.arange(self.N_Omega), np.concatenate(subsets))
        self._full = subsets + ([rest] if rest.size else [])
        self.n_user = len(subsets)
        self._apply_subsets()
        return subsets

    def _apply_subsets(self):
        old = getattr(self.op, "omega_subsets", None)
        if old is None or len(old) != len(self._full) or not all(np.array_equal(a, b) for a, b in zip(old, self._full)):
            self.op.set_omega_subsets(self._full)
        self._rows_sub = [clarray.to_device(self.queue, np.asarray(s, np.int32)) for s in self._full]
        n = max(len(s) for s in self._full) * self.My * self.N_seg
        key = self.ctx.int_ptr
        if key not in _SCRATCH or _SCRATCH[key].size < n:
            if key in _SCRATCH:
                _SCRATCH[key].base_data.release()
            _SCRATCH[key] = clarray.empty(self.queue, (n,), np.float32)

    def release_omega_subsets(self):
        """Drop the user's subsets: calls on all rows run over n_chunks interleaved chunks."""
        self.set_omega_subsets(self.n_chunks)
        self.n_user = 0

    def _ensure(self):
        # an inner operator may drop its subsets (differentiable.set_pf_parameters rebuilds the PF): restore them
        if getattr(self.op, "omega_subsets", None) is None:
            self._apply_subsets()

    @property
    def omega_subsets(self):
        return self._full[:self.n_user] if self.n_user else None

    def subset_data_shape(self, subset):
        return (len(self._full[int(subset)]),) + self.data_shape[1:]

    def zero_subset_rows(self, data, subset):
        if int(data.shape[0]) == len(self._full[int(subset)]) < self.N_Omega:
            data.fill(0)
        else:
            self.op.zero_subset_rows(data, subset)

    # ---------------- products ----------------
    def _view(self, m):
        n = len(self._full[m])
        return _SCRATCH[self.ctx.int_ptr][:n * self.My * self.N_seg].reshape((n,) + self.data_shape[1:])

    def _run(self, name, out, inp, rows, p=None, cin=0, cout=0, add=0):
        gs = (-(-self.N_seg // 64) * 64, self.My, int(rows.size))
        args = [out.data, inp.data, self._T.data, rows.data, self._k.data, np.int32(self._R), np.int32(self.My),
                np.int32(self.N_seg)]
        if p is not None:
            args.append(np.int32(p))
        args += [self._S.data, self._X.data, np.int32(self._hx), np.int32(cin), np.int32(cout)]
        if name == "rf_fwd":
            args.append(np.int32(add))
        getattr(self._prg, name)(self.queue, gs, (64, 1, 1), *args)

    def _compact(self, a, subset):
        return subset is not None and int(a.shape[0]) == len(self._full[int(subset)]) < self.N_Omega

    def _subsets_of(self, subset):
        self._ensure()
        return range(len(self._full)) if subset is None else [int(subset)]

    def direct_cl(self, coeffs, data, subset=None, accumulate=False):
        """data = A' coeffs (subset m: only the subset's rows; accumulate: add to data)."""
        co = int(self._compact(data, subset))
        for m in self._subsets_of(subset):
            t = self._view(m)
            self.op.direct_cl(coeffs, t, subset=m)
            self._run("rf_fwd", data, t, self._rows_sub[m], cin=1, cout=co, add=int(accumulate))
        return data

    def adjoint_cl(self, data, coeffs, subset=None):
        """coeffs = A'^T data (subset m: from the subset's rows)."""
        ci = int(self._compact(data, subset))
        for j, m in enumerate(self._subsets_of(subset)):
            t = self._view(m)
            self._run("rf_adj", t, data, self._rows_sub[m], p=1, cin=ci, cout=1)
            if j == 0:
                self.op.adjoint_cl(t, coeffs, subset=m)
            else:
                if self._gacc is None or self._gacc.shape != coeffs.shape:
                    self._gacc = clarray.empty_like(coeffs)
                self.op.adjoint_cl(t, self._gacc, subset=m)
                coeffs += self._gacc
        return coeffs

    def data_adjoint(self, r, out, power=1):
        """out = (T X S)^power G r on all rows: a data-space gradient (power 1, exact) or a diagonal curvature
        (power 2, the diagonal approximation of T X G S^2 G X T) of the factored prediction, mapped to the inner
        operator's prediction (for differentiable.PFGradient and Gauss-Newton steps)."""
        self._run("rf_adj", out, r, self._rows_all, p=int(power))
        return out

    def resolved(self):
        """The resolved options of the wrapped operator (SinglePhaseForwardOperator.resolved)."""
        return self.op.resolved()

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
        # factors given as a pyopencl array are the caller's (often one array shared by all phases): not counted, or
        # a SumOperator of n phases would count them n times (OSEM's memory plan then saw too little free memory)
        own = self._T.nbytes + self._S.nbytes + (self._X.nbytes if self._hx and self._own_X else 0)
        return own + (int(self.op.device_bytes()) if hasattr(self.op, "device_bytes") else 0)

    def __getattr__(self, name):
        if name == "op":
            raise AttributeError(name)
        return getattr(self.op, name)
