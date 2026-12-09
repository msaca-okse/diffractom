"""SumOperator: several phases (or components) predicting the same data, A x = sum_i A_i x_i.

The multi-phase model: one operator per phase (SinglePhaseForwardOperator or LocalSinglePhaseForwardOperator, with
``rings`` for windows shared by the phases, or any operator with the same interface), all with the same data shape.
The coefficients of the sum are those of the phases one after the other, flat: x = [x_0.ravel(), x_1.ravel(), ...]
(coefficient_layout "local"), so the solvers (FISTA, PDHG, SPDHG, OSEM) run on it with every array on the
GPU. split / join convert between the joint vector and the phases'.
"""
import numpy as np
import pyopencl as cl
import pyopencl.array as clarray
from pyopencl.elementwise import ElementwiseKernel

from ..utils.arrays import as_host


class SumOperator:
    """A x = sum_i A_i x_i for operators A_i with the same data shape; flat joint coefficients.

    The operators must share one OpenCL context and queue. Omega subsets (set_omega_subsets) are set on every
    operator, so they must be the same subsets. TV regularization (SPDHG with TV) needs local-basis operators
    (their patches), the hierarchical TV their (k, iy, ix) pairs.
    """

    coefficient_layout = "local"

    def __init__(self, operators):
        self.ops = list(operators)
        if not self.ops:
            raise ValueError("SumOperator needs at least one operator")
        self.queue, self.ctx = self.ops[0].queue, self.ops[0].ctx
        self.data_shape = tuple(self.ops[0].data_shape)
        for o in self.ops[1:]:
            if tuple(o.data_shape) != self.data_shape:
                raise ValueError(f"data shapes differ: {tuple(o.data_shape)} != {self.data_shape}")
            if o.queue.context.int_ptr != self.ctx.int_ptr:
                raise ValueError("the operators must share one OpenCL context")
        self.Nx, self.Ny = int(self.ops[0].Nx), int(self.ops[0].Ny)
        local = all(getattr(o, "coefficient_layout", "dense") == "local" for o in self.ops)
        if not local and any((int(o.Nx), int(o.Ny)) != (self.Nx, self.Ny) for o in self.ops):
            raise ValueError("the operators' images differ in size (Nx, Ny): allowed only for local-basis operators "
                             "(flat coefficients; Nx, Ny are then the first operator's)")
        self.shapes = [tuple(o.coeff_shape) for o in self.ops]
        self.n = [int(np.prod(s)) for s in self.shapes]
        self.off = np.r_[0, np.cumsum(self.n)].astype(np.int64)
        self.n_coef = int(self.off[-1])
        self.xs = [clarray.empty(self.queue, s, np.float32) for s in self.shapes]
        self.gs = [clarray.empty(self.queue, s, np.float32) for s in self.shapes]
        # operators that add into data (direct_cl(..., accumulate=True)) need no data-sized scratch array
        import inspect
        self._accumulate = all("accumulate" in inspect.signature(o.direct_cl).parameters for o in self.ops)
        self._acc = None
        No, My = self.data_shape[:2]
        self.N_Omega, self.My, self.N_seg = No, My, int(np.prod(self.data_shape[2:]))
        self._row = np.int64(My * self.N_seg)
        self._k_add = ElementwiseKernel(
            self.ctx, "__global float *out, __global const float *a, __global const int *rows, long row",
            "const long r = rows[i / row]; const long j = r * row + i % row; out[j] += a[j];", "sum_operator_add")
        self._rows_all = clarray.to_device(self.queue, np.arange(No, dtype=np.int32))
        self._rows_sub = None
        if all(hasattr(o, "_patches") for o in self.ops):
            P = [o._patches for o in self.ops]
            self._patches = {
                "coff": np.concatenate([np.asarray(p["coff"], np.int64) + self.off[i] for i, p in enumerate(P)]),
                "h": np.concatenate([np.asarray(p["h"]) for p in P]),
                "w": np.concatenate([np.asarray(p["w"]) for p in P]),
                "mask": np.concatenate([np.asarray(p["mask"]) for p in P]),
                "n_coef": self.n_coef}

    @property
    def coeff_shape(self):
        return (self.n_coef,)

    def __len__(self):
        return len(self.ops)

    # ---------------- the joint coefficient vector ----------------
    def split(self, x):
        """The phases' coefficients of the joint vector x: GPU views copied into the reused buffers (pyopencl x)
        or NumPy views reshaped to each operator's coeff_shape (NumPy x)."""
        if isinstance(x, clarray.Array):
            for i in range(len(self.ops)):
                cl.enqueue_copy(self.queue, self.xs[i].data, x.data, src_offset=int(4 * self.off[i]),
                                byte_count=int(4 * self.n[i]))
            return self.xs
        x = np.asarray(x)
        return [x[self.off[i]:self.off[i + 1]].reshape(s) for i, s in enumerate(self.shapes)]

    def join(self, parts, x=None):
        """The joint vector of the phases' coefficients (into x if given)."""
        if all(isinstance(p, clarray.Array) for p in parts):
            if x is None:
                x = clarray.empty(self.queue, self.coeff_shape, np.float32)
            for i, p in enumerate(parts):
                cl.enqueue_copy(self.queue, x.data, p.data, dst_offset=int(4 * self.off[i]),
                                byte_count=int(4 * self.n[i]))
            return x
        out = np.empty(self.n_coef, np.float32) if x is None else x
        for i, p in enumerate(parts):
            out[self.off[i]:self.off[i + 1]] = np.asarray(p, np.float32).ravel()
        return out

    def coefficient_mask(self, mask=None):
        """1 where a coefficient may be nonzero: the local operators' masks, the field of view of dense ones."""
        parts = []
        for o, s in zip(self.ops, self.shapes):
            if getattr(o, "coefficient_layout", "dense") == "dense":
                parts.append(np.broadcast_to(o.support_mask()[None], s).ravel().astype(np.float32))
            else:
                parts.append(np.asarray(o.coefficient_mask(mask)))
        return np.concatenate(parts)

    def _pairs(self):
        """(k, iy, ix, flat index) of all phases: k counted over the phases in order, flat indices of the joint vector
        (local-basis operators)."""
        ks, iys, ixs, pis, koff = [], [], [], [], 0
        for i, o in enumerate(self.ops):
            k, iy, ix, pi = o._pairs()
            ks.append(np.asarray(k, np.int64) + koff)
            iys.append(np.asarray(iy, np.int64))
            ixs.append(np.asarray(ix, np.int64))
            pis.append(np.asarray(pi, np.int64) + int(self.off[i]))
            koff += int(o.K_basis)
        return np.concatenate(ks), np.concatenate(iys), np.concatenate(ixs), np.concatenate(pis)

    # ---------------- omega subsets ----------------
    def set_omega_subsets(self, subsets):
        out = None
        for o in self.ops:
            out = o.set_omega_subsets(subsets)
        self._rows_sub = [clarray.to_device(self.queue, np.asarray(s, np.int32)) for s in self.ops[0].omega_subsets]
        return out

    def release_omega_subsets(self):
        for o in self.ops:
            if hasattr(o, "release_omega_subsets"):
                o.release_omega_subsets()
        self._rows_sub = None

    @property
    def omega_subsets(self):
        return self.ops[0].omega_subsets

    @property
    def _sub_omegas(self):
        return self.ops[0]._sub_omegas

    def zero_subset_rows(self, data, subset):
        self.ops[0].zero_subset_rows(data, subset)

    # ---------------- products ----------------
    def direct_cl(self, x, data, subset=None):
        """data = sum_i A_i x_i (subset m: only the rows of the subset's angles are written)."""
        xs = self.split(x)
        self.ops[0].direct_cl(xs[0], data, subset=subset)
        if self._accumulate:
            for i in range(1, len(self.ops)):
                self.ops[i].direct_cl(xs[i], data, subset=subset, accumulate=True)
            return data
        compact = subset is not None and int(data.shape[0]) < int(self.N_Omega)
        acc = self.acc if not compact else clarray.empty(self.queue, tuple(data.shape), np.float32)
        rows = self._rows_all if subset is None or compact else self._rows_sub[subset]
        for i in range(1, len(self.ops)):
            self.ops[i].direct_cl(xs[i], acc, subset=subset)
            self._k_add(data, acc, rows, self._row, range=slice(int(data.shape[0] if compact else rows.size) * int(self._row)))
        return data

    @property
    def acc(self):
        """Data-sized scratch for operators that cannot add into data (allocated on first use)."""
        if self._acc is None:
            self._acc = clarray.empty(self.queue, self.data_shape, np.float32)
        return self._acc

    def subset_data_shape(self, subset):
        return self.ops[0].subset_data_shape(subset)

    def adjoint_cl(self, data, x, subset=None):
        """x = [A_0^T data, A_1^T data, ...]."""
        for i, o in enumerate(self.ops):
            o.adjoint_cl(data, self.gs[i], subset=subset)
        return self.join(self.gs, x)

    def resolved(self):
        """{"operators": [the resolved() of each operator]} (SinglePhaseForwardOperator.resolved; each has its own
        "replay")."""
        return {"operators": [o.resolved() for o in self.ops]}

    def direct(self, x):
        """NumPy in and out: sum_i A_i x_i."""
        xg = clarray.to_device(self.queue, as_host(x, self.coeff_shape, "coeffs"))
        d = clarray.empty(self.queue, self.data_shape, np.float32)
        self.direct_cl(xg, d)
        return d.get()

    def adjoint(self, data):
        """NumPy in and out: the joint vector [A_0^T data, ...]."""
        dg = clarray.to_device(self.queue, as_host(data, self.data_shape, "data"))
        x = clarray.empty(self.queue, self.coeff_shape, np.float32)
        self.adjoint_cl(dg, x)
        return x.get()

    def device_bytes(self):
        own = sum(a.nbytes for a in self.xs + self.gs) + (self._acc.nbytes if self._acc is not None else 0)
        return own + sum(int(o.device_bytes()) for o in self.ops if hasattr(o, "device_bytes"))

    def free_memory(self):
        """Release the SumOperator's buffers (not the operators')."""
        for a in self.xs + self.gs + [self._rows_all] + ([self._acc] if self._acc is not None else []):
            if a.base_data is not None:
                a.base_data.release()
        self.xs, self.gs, self._acc = [], [], None
