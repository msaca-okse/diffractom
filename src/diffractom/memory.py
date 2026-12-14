"""
GPU memory plans: what a run will allocate, checked before anything is allocated.

Every solver (and the orientation refiner) plans its device memory before its first kernel: the data-sized arrays,
the coefficient-sized arrays, the staging buffers of streamed runs. The plan is a MemoryPlan: a list of named buffers
(owner, name, bytes, count) and the decisions taken from them (streamed or resident, sensitivities stored, ...).
It is checked against two limits of the device:

- the free memory: NVML (NVIDIA) or the driver's figure where known, else the device's total; minus the buffers the
  operator holds and a margin (MARGIN_GB) for the driver, the OpenCL context and fragmentation;
- the largest single buffer (CL_DEVICE_MAX_MEM_ALLOC_SIZE): NVIDIA's OpenCL allows one quarter of the device's
  memory per buffer (11.2 GB on a 46 GB L40S), so a data array that fits in total can still fail to allocate.

A plan that does not fit raises MemoryError naming the largest buffers and what reduces them, before the run starts.

Dry runs: ``solver.plan_memory(x0=None, device=None)`` returns the plan of the next run without allocating or running
anything; device may be a Device for another GPU (``Device.named("L40S")``), to ask whether a problem would fit
there. ``print(plan)`` gives a table.

    from diffractom import OSEM
    from diffractom.memory import Device
    plan = OSEM(op, loss, subsets=2).plan_memory(device=Device.named("V100-16"))
    print(plan)              # buffers, totals, fits / does not fit and why

Before the operator exists: ``estimate_memory(cfg, material, grid, ...)`` measures the operator's parts on small
operators built from a sample of the orientations, extrapolates them to all orientations, and runs the solver's own
``plan_memory`` against the full sizes (section "Estimates before building", below).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GB = 1024 ** 3
MARGIN_GB = 1.5   # device memory a plan leaves free (driver, OpenCL context, fragmentation)

# device memory as OpenCL reports it (CL_DEVICE_GLOBAL_MEM_SIZE, GiB) for the GPUs of the DTU cluster and common
# others; NVIDIA's OpenCL reports a quarter of it as CL_DEVICE_MAX_MEM_ALLOC_SIZE
KNOWN_GPUS = {
    "V100-16": 15.77, "V100-32": 31.74, "A40": 44.35, "L40S": 44.39, "A100-40": 39.39, "A100-80": 79.15,
    "H100-80": 79.11, "RTX6000ADA": 47.50, "RTX4090": 23.55, "A10": 22.06, "T4": 14.58,
}


@dataclass
class Device:
    """The memory limits of one device. total, max_alloc: bytes; free: bytes free before the run (None: unknown,
    then total minus the operator's buffers); name for messages."""
    total: int
    max_alloc: int
    free: int | None = None
    name: str = "device"

    @classmethod
    def of(cls, device):
        """The limits of a pyopencl device, with its free memory where the driver tells (utils.device_memory)."""
        from .utils.device_memory import free_device_bytes
        return cls(int(device.global_mem_size), int(device.max_mem_alloc_size), free_device_bytes(device),
                   str(getattr(device, "name", "device")).strip())

    @classmethod
    def named(cls, name, free=None):
        """A device from KNOWN_GPUS (NVIDIA: largest buffer a quarter of the memory), all of it free unless free
        (bytes) is given. For plans of a GPU other than the one at hand."""
        key = name.upper().replace(" ", "")
        if key not in KNOWN_GPUS:
            raise KeyError(f"unknown GPU {name!r}; known: {', '.join(KNOWN_GPUS)} (or Device(total, max_alloc))")
        total = int(KNOWN_GPUS[key] * GB)
        return cls(total, total // 4, total if free is None else int(free), key)

    def available(self, held=0, margin_gb=MARGIN_GB):
        """Bytes a run may allocate: the free memory (or the total minus held, the operator's buffers, when the
        driver does not tell; both bounds when it does) minus the margin."""
        avail = self.total - int(held)
        if self.free is not None:
            avail = min(avail, int(self.free))
        return avail - int(margin_gb * GB)


@dataclass
class Buffer:
    owner: str
    name: str
    nbytes: int        # bytes of ONE buffer
    count: int = 1     # how many of them

    @property
    def total(self):
        return self.nbytes * self.count


class MemoryPlan(dict):
    """The buffers of a run and its decisions. A dict of the decisions (backwards compatible: plan["streamed"], ...)
    with the buffer list, the device and the bytes the operator already holds as attributes."""

    def __init__(self, owner="", device=None, held=0, margin_gb=MARGIN_GB, **decisions):
        super().__init__(**decisions)
        self.owner, self.device, self.held, self.margin_gb = owner, device, int(held), float(margin_gb)
        self.buffers = []

    def add(self, name, nbytes, count=1, owner=None):
        """Record count buffers of nbytes each (zero-sized or zero-count entries are dropped)."""
        if int(nbytes) > 0 and int(count) > 0:
            self.buffers.append(Buffer(owner or self.owner, name, int(nbytes), int(count)))
        return self

    @property
    def need(self):
        """Bytes the run allocates (the operator's buffers not included)."""
        return sum(b.total for b in self.buffers)

    @property
    def largest(self):
        return max(self.buffers, key=lambda b: b.nbytes, default=None)

    @property
    def available(self):
        return None if self.device is None else self.device.available(self.held, self.margin_gb)

    def problems(self):
        """What does not fit, as sentences ([] when the plan fits)."""
        if self.device is None:
            return []
        out = []
        big = [b for b in self.buffers if b.nbytes > self.device.max_alloc]
        for b in big:
            out.append(f"{b.owner} {b.name} ({b.nbytes / GB:.2f} GB) is larger than the largest buffer "
                       f"{self.device.name} allows ({self.device.max_alloc / GB:.2f} GB)")
        if self.need > self.available:
            out.append(f"{self.owner} needs {self.need / GB:.2f} GB, {self.available / GB:.2f} GB available on "
                       f"{self.device.name} (operator {self.held / GB:.2f} GB held, {self.margin_gb} GB margin)")
        return out

    @property
    def fits(self):
        return not self.problems()

    def check(self, hint=""):
        """Raise MemoryError (with the table) when the plan does not fit; returns the plan otherwise."""
        p = self.problems()
        if p:
            raise fail(self, f"{'; '.join(p)}{'; ' + hint if hint else ''}\n{self.table()}")
        return self

    def table(self, top=8):
        rows = sorted(self.buffers, key=lambda b: -b.total)
        lines = [f"  {'buffer':<44} {'GB each':>8} {'count':>5} {'GB':>8}"]
        for b in rows[:top]:
            lines.append(f"  {(b.owner + ' ' + b.name)[:44]:<44} {b.nbytes / GB:8.3f} {b.count:5d} {b.total / GB:8.3f}")
        if len(rows) > top:
            lines.append(f"  {'(' + str(len(rows) - top) + ' more)':<44} {'':>8} {'':>5} "
                         f"{sum(b.total for b in rows[top:]) / GB:8.3f}")
        lines.append(f"  {'total of the run':<44} {'':>8} {'':>5} {self.need / GB:8.3f}")
        if self.device is not None:
            lines.append(f"  {self.device.name}: {self.available / GB:.2f} GB available, largest buffer "
                         f"{self.device.max_alloc / GB:.2f} GB, operator holds {self.held / GB:.2f} GB")
        if dict(self):
            lines.append("  decisions: " + ", ".join(f"{k}={v}" for k, v in dict(self).items()
                                                     if not k.endswith("_gb")))
        return "\n".join(lines)

    def __str__(self):
        head = f"MemoryPlan of {self.owner}: " + ("fits" if self.fits else "DOES NOT FIT: " + "; ".join(self.problems()))
        return head + "\n" + self.table()

    __repr__ = __str__


def fail(plan, message):
    """A MemoryError carrying the plan (err.plan), so that dry runs can return the plan that does not fit."""
    err = MemoryError(message)
    err.plan = plan
    return err


def dry(f):
    """Run f() (a planning call) and return its plan, also when it does not fit (the plan of the MemoryError)."""
    try:
        return f()
    except MemoryError as err:
        if getattr(err, "plan", None) is None:
            raise
        return err.plan


def device_for(queue_or_device, device=None):
    """The Device of a plan: device if given (a Device, or a name from KNOWN_GPUS), else the queue's own device."""
    if isinstance(device, Device):
        return device
    if isinstance(device, str):
        return Device.named(device)
    dev = getattr(queue_or_device, "device", queue_or_device)
    return Device.of(dev)


def operator_bytes(op):
    """Bytes the operator holds on the device (its device_bytes(), 0 if it has none)."""
    f = getattr(op, "device_bytes", None)
    return int(f()) if callable(f) else 0


# ---------------------------------------------------------------------------------------------- estimates before building

_REDUCE = {
    "pf": "pf_mode='spots' (often 10-100x smaller), narrower kernels, fewer eta bins or rings, fewer orientations "
          "(local basis, pruned grid)",
    "fixed": "quadrature='midpoint' or a looser tolerance; fewer rotation or eta bins",
    "batch": "max_gb (orientations per batch: smaller batches, more passes)",
    "solver": "SparseCounts (cells above background), data_storage='bfloat16', more subsets (compact rows), a NumPy "
              "x0 (coefficients streamed), fewer orientations or a local basis, binned angles / eta / translations",
}


@dataclass
class Part:
    """One part of an estimate: bytes on the GPU, what it grows with, how to shrink it."""
    name: str
    nbytes: int
    grows_with: str = ""
    reduce: str = ""


@dataclass
class MemoryEstimate:
    """A fit's GPU memory before its operator is built (estimate_memory): the operator's parts (measured on a sample
    of the orientations, extrapolated), the solver's own plan at full size (``plan``, a MemoryPlan, with its
    decisions: sensitivities stored, streamed, resident arrays), the PF matrix in each measured mode (``pf_modes``,
    GB) and the mode pf_mode="auto" would choose (``pf_mode``)."""
    operator_parts: list
    plan: MemoryPlan
    pf_modes: dict
    pf_mode: str
    host_bytes: int
    info: dict = field(default_factory=dict)

    @property
    def operator_gb(self):
        return sum(p.nbytes for p in self.operator_parts) / GB

    @property
    def device_gb(self):
        """GPU memory of the fit: the operator's parts and the solver's buffers, GB."""
        return self.operator_gb + self.plan.need / GB

    @property
    def host_gb(self):
        return self.host_bytes / GB

    @property
    def fits(self):
        """Whether the solver's plan fits the device it was made for, with the operator's estimated memory held."""
        return self.plan.fits

    def problems(self):
        return self.plan.problems()

    def table(self):
        rows = [(p.name, p.nbytes, p.grows_with) for p in self.operator_parts]
        rows += [(f"{b.owner} {b.name}" + (f" (x{b.count})" if b.count > 1 else ""), b.total, "")
                 for b in sorted(self.plan.buffers, key=lambda b: -b.total)]
        w = max(len(r[0]) for r in rows) + 2
        lines = [f"{'part':<{w}}{'GB':>8}   grows with", "-" * (w + 40)]
        lines += [f"{n:<{w}}{v / GB:8.2f}   {g}" for n, v, g in rows]
        lines.append("-" * (w + 40))
        dv = self.plan.device
        lines.append(f"{'total on the GPU':<{w}}{self.device_gb:8.2f}   host memory {self.host_gb:.2f} GB")
        if dv is not None:
            lines.append(f"{dv.name}: {'fits' if self.fits else 'does NOT fit'} ({dv.available(0, self.plan.margin_gb) / GB:.2f} GB "
                         f"available, largest buffer {dv.max_alloc / GB:.2f} GB)")
        dec = {k: v for k, v in dict(self.plan).items() if not k.endswith("_gb")}
        if dec:
            lines.append("solver decisions: " + ", ".join(f"{k}={v}" for k, v in dec.items()))
        lines.append("PF matrix by pf_mode: " + ", ".join(f"{m} {v:.2f} GB" for m, v in self.pf_modes.items())
                     + f"; pf_mode='auto' would choose {self.pf_mode!r}")
        for p in self.problems():
            lines.append(f"problem: {p}")
        big = max(self.operator_parts, key=lambda p: p.nbytes)
        if self.plan.need > big.nbytes:
            lines.append(f"to shrink the solver's buffers: {_REDUCE['solver']}")
        else:
            lines.append(f"to shrink the {big.name}: {big.reduce}")
        for n in self.info.get("notes", []):
            lines.append(f"note: {n}")
        return "\n".join(lines)

    __str__ = table
    __repr__ = table

    def as_dict(self):
        return {"operator": {p.name: p.nbytes / GB for p in self.operator_parts},
                "solver": {f"{b.owner} {b.name}": b.total / GB for b in self.plan.buffers},
                "decisions": {k: v for k, v in dict(self.plan).items()}, "device_gb": self.device_gb,
                "host_gb": self.host_gb, "fits": self.fits, "pf_modes": dict(self.pf_modes), "pf_mode": self.pf_mode,
                "info": dict(self.info)}


class _FullSize:
    """A sample operator as the memory plans see the full problem: coeff_shape, n_coef, K_batch_max and device_bytes()
    are the full problem's (estimated), everything else is the sample operator's (the plans read only sizes)."""

    def __init__(self, op, coeff_shape, k_batch_max, nbytes):
        object.__setattr__(self, "_op", op)
        object.__setattr__(self, "coeff_shape", tuple(int(s) for s in coeff_shape))
        object.__setattr__(self, "K_batch_max", int(k_batch_max))
        object.__setattr__(self, "_nbytes", int(nbytes))
        if len(coeff_shape) == 1:
            object.__setattr__(self, "n_coef", int(coeff_shape[0]))

    def device_bytes(self):
        return self._nbytes

    def __getattr__(self, name):
        return getattr(self._op, name)


def _planned_counts(shape, nnz):
    """A SparseCounts of the data shape with nnz counted cells spread evenly over the angles, without the cells (the
    memory plans read only the shape, the per-angle counts and nnz)."""
    from .optimization.sparse_counts import SparseCounts

    class PlannedCounts(SparseCounts):
        nnz = property(lambda self: self._nnz)

        def __init__(self, shape, nnz):
            self.shape = tuple(int(s) for s in shape)
            self.row = int(np.prod(self.shape[1:]))
            per = np.full(self.shape[0], nnz // self.shape[0], np.int64)
            per[:nnz % self.shape[0]] += 1
            self.indptr = np.concatenate([[0], np.cumsum(per)]).astype(np.int64)
            self._nnz = int(nnz)
            self.indices = np.zeros(0, np.int32)
            self.values = np.zeros(0, np.float32)

    return PlannedCounts(shape, int(nnz))


_BATCH = ("coeffs_sino_C", "_img_k", "_basis_batch_kmax")


def _pf_bytes(op):
    n = sum(sum(a.nbytes for a in (sb or {}).values()) for sb in (op.sparse_batches or []))
    if op.pf_gen is not None:
        n += op.pf_gen.nbytes()
    if getattr(op, "pf_spots", None) is not None:
        n += op.pf_spots.nbytes()
    return n


def _measure(op):
    batch = sum(getattr(op, n).nbytes for n in _BATCH if getattr(op, n, None) is not None)
    total = op.device_bytes()
    pf = _pf_bytes(op)
    if op.pf_mode == "dense":      # the dense PF batch is the PF matrix
        pf, batch = batch, 0
    return dict(pf=pf, batch=batch, rest=max(total - pf - batch, 0), kb=int(op.K_batch_max))


def _extrapolate(q1, n1, q2, n2, n):
    """q at n from (n1, q1), (n2, q2): linear with a slope >= 0; exact when n2 == n."""
    if n2 >= n:
        return float(q2)
    slope = (q2 - q1) / (n2 - n1) if n2 > n1 else q2 / max(n2, 1)
    return float(q2 + max(slope, 0.0) * (n - n2))


def _sub_support(support, ks):
    from .operators.local_support import LocalSupport
    m = np.isin(support.k, ks)
    return LocalSupport(np.searchsorted(ks, support.k[m]), support.iy[m], support.ix[m], len(ks),
                        (support.Ny, support.Nx))


def _kbatch(op, K):
    """K_batch_max of the operator with K orientations (the PF batching rule of pf_matrix)."""
    bytes_per_K = op.N_Omega * op.N_eta * op.N_peaks * 4
    kb = min(K, max(int(op.pf_batch_max_gb * GB // bytes_per_K), 1)) if bytes_per_K > 0.01 else 1
    return -(-kb // 4) * 4


def estimate_memory(cfg, material, grid, *, support=None, data=None, solver="osem", subsets=2, regularizer=None,
                    loss_options=None, solver_options=None, x0_on_gpu=False, pf_mode="auto", n_sample=32, seed=0,
                    device=None, ctx=None, queue=None, verbose=False, **op_kwargs) -> MemoryEstimate:
    """The GPU memory of a fit, estimated before its operator is built.

    cfg, material, grid, op_kwargs: as for SinglePhaseForwardOperator (with ``support``, a LocalSupport: the local
    basis, LocalSinglePhaseForwardOperator). data: None (dense data of the operator's data shape, as a host array), a
    SparseCounts, or the number of counted cells (int). solver: "osem" or "spdhg", built as
    ``OSEM / SPDHG(op, Poisson(b, **loss_options), regularizer, subsets=subsets, **solver_options)``; x0_on_gpu: the
    start given as a GPU array. pf_mode: "auto" measures "sparse" and "spots" and takes the one the operator would;
    or one mode. n_sample: orientations of the larger of the two sample operators built per mode. device: the GPU to
    plan for (a Device or a name from KNOWN_GPUS; default: the context's device and its free memory).

    The operator's parts (PF matrix, quadrature coordinates and geometry, the local operator's patch tables) are
    measured on two sample operators and extrapolated linearly in the orientations (the patch tables in the pairs);
    the orientation batch buffers are scaled to the full batch size; the coefficients of a local basis are counted
    exactly (local_layout). The solver's part is the solver's own plan_memory, run on the sample operator seen at full
    size: the same rules its run() checks. Returns a MemoryEstimate (print it for the table)."""
    from .operators.single_phase_forward_operator import SinglePhaseForwardOperator
    from .optimization.sparse_counts import SparseCounts
    from .optimization.losses import Poisson
    from .optimization.solvers import OSEM, SPDHG
    from .utils.context import context_and_queue

    solvers = {"osem": OSEM, "spdhg": SPDHG}
    if str(solver).lower() not in solvers:
        raise ValueError(f"solver must be one of {tuple(solvers)} (FISTA and PDHG: no memory plan yet), not {solver!r}")
    ctx, queue = context_and_queue(ctx, queue)
    dev = device_for(queue, device)
    K = len(grid)
    local = support is not None
    if local:
        from .operators.local_forward_operator import LocalSinglePhaseForwardOperator, local_layout
        used = support.orientations_used()
    else:
        used = np.arange(K)
    rng = np.random.default_rng(seed)
    n2 = int(min(n_sample, len(used)))
    n1 = max(1, n2 // 2)
    pick = np.sort(rng.choice(used, n2, replace=False))
    samples = [np.sort(pick[rng.permutation(n2)[:n1]]), pick]
    modes = ("sparse", "spots") if pf_mode == "auto" else (pf_mode,)
    notes = []

    def build(ks, mode):
        kw = dict(op_kwargs, pf_mode=mode, ctx=ctx, queue=queue)
        if local:
            return LocalSinglePhaseForwardOperator(cfg=cfg, material=material, grid=grid.subset(ks),
                                                   support=_sub_support(support, ks), **kw)
        return SinglePhaseForwardOperator(cfg=cfg, material=material, grid=grid.subset(ks), **kw)

    meas, keep, geo = {}, {}, None
    for mode in modes:
        ms = []
        for i, ks in enumerate(samples):
            try:
                op = build(ks, mode)
            except (ValueError, NotImplementedError) as e:      # e.g. spots cannot represent this operator
                notes.append(f"pf_mode={mode!r} not measured: {e}")
                ms = None
                break
            m = _measure(op)
            m["n"] = len(ks)
            if local:
                m["pairs"] = int(op.support.n_pairs)
            if geo is None:
                geo = dict(data_shape=tuple(int(s) for s in op.data_shape), Ny=int(op.Ny), Nx=int(op.Nx),
                           fov=op.support_mask() if local and op_kwargs.get("restrict_to_fov", True) else None)
                geo["batch_per_k"] = m["batch"] / max(m["kb"], 1)
                geo["kb"] = _kbatch(op, len(used))
            ms.append(m)
            if i == len(samples) - 1:
                keep[mode] = op            # the larger sample: the solver plans run on it, seen at full size
            else:
                op.free_memory()
                del op
        if ms:
            meas[mode] = ms
        if verbose:
            print(f"estimate_memory: pf_mode {mode!r} measured on {n1} and {n2} orientations")
    if not meas:
        raise RuntimeError("no pf_mode could be measured: " + "; ".join(notes))

    if local:      # the exact coefficient layout of the full support (CPU)
        sup = support if geo["fov"] is None else support.restrict(geo["fov"])
        _, P = local_layout(sup, spatial_order=op_kwargs.get("spatial_order", True),
                            split_patches=op_kwargs.get("split_patches", True),
                            merge_gap=op_kwargs.get("merge_gap", 2), min_box_fill=op_kwargs.get("min_box_fill", 0.5))
        n_coef, n_pairs, Ku = int(P["n_coef"]), int(sup.n_pairs), len(sup.orientations_used())
        cshape = (n_coef,)
    else:
        n_pairs, Ku = None, K
        cshape = (K, geo["Ny"], geo["Nx"])
        n_coef = int(np.prod(cshape))
    full = {}
    for mode, (a, b) in meas.items():
        rest = _extrapolate(a["rest"], a["pairs"], b["rest"], b["pairs"], n_pairs) if local else \
            _extrapolate(a["rest"], a["n"], b["rest"], b["n"], Ku)
        full[mode] = dict(pf=_extrapolate(a["pf"], a["n"], b["pf"], b["n"], Ku), rest=rest)
    batch = geo["batch_per_k"] * geo["kb"]
    pf_modes = {m: v["pf"] / GB for m, v in full.items()}

    # the data the solver gets
    dshape = geo["data_shape"]
    if isinstance(data, SparseCounts):
        b_plan, host = data, 8 * (data.shape[0] + 1) + 8 * data.nnz
    elif isinstance(data, (int, np.integer)):
        b_plan, host = _planned_counts(dshape, int(data)), 8 * (dshape[0] + 1) + 8 * int(data)
    elif data is None:
        b_plan, host = np.broadcast_to(np.float32(0), dshape), 4 * int(np.prod(dshape))
    else:
        raise TypeError("data: None (dense), a SparseCounts or the number of counted cells (int)")
    host += 2 * 4 * n_coef                     # x0 and the result in host memory

    def plan_for(mode):
        view = _FullSize(keep[mode], cshape, geo["kb"], full[mode]["pf"] + full[mode]["rest"] + batch)
        s = solvers[str(solver).lower()](view, Poisson(b_plan, **(loss_options or {})), regularizer, subsets=subsets,
                                         **(solver_options or {}))
        x0 = None
        if x0_on_gpu:
            import pyopencl.array as clarray
            x0 = clarray.empty(queue, 1, np.float32)      # the plans look only at where x0 is
        return s.plan_memory(x0=x0, device=dev)

    if pf_mode == "auto":
        chosen = "sparse" if "sparse" in full else next(iter(full))
        if "sparse" in full and "spots" in full:
            # the operator's default sparse budget: half of what is left after the solver's arrays and its buffers
            p = plan_for("spots")
            budget = 0.5 * max(dev.available(0, 1.0) - p.need - batch - full["spots"]["rest"], 0)
            if full["sparse"]["pf"] > budget:
                chosen = "spots"
                notes.append(f"the stored sparse PF ({pf_modes['sparse']:.2f} GB) exceeds the sparse budget "
                             f"({budget / GB:.2f} GB): auto takes spots (or stores part of the sparse matrix)")
    else:
        chosen = pf_mode
    plan = plan_for(chosen)
    for mode, op in keep.items():
        op.free_memory()
    op_parts = [Part(f"operator: PF matrix ({chosen})", int(full[chosen]["pf"]),
                     "orientations x poles x kernel width", _REDUCE["pf"]),
                Part("operator: coordinates, geometry, scratch" + (", patch tables" if local else ""),
                     int(full[chosen]["rest"]), "angles x eta x rings x quadrature nodes" + (" + pairs" if local else ""),
                     _REDUCE["fixed"]),
                Part(f"operator: orientation batch buffers ({geo['kb']} per batch)", int(batch),
                     "orientations per batch", _REDUCE["batch"])]
    info = dict(K=K, orientations_used=Ku, n_coef=n_coef, pairs=n_pairs, data_shape=dshape, solver=str(solver),
                subsets=subsets, sampled=[n1, n2], device=dev.name, notes=notes)
    return MemoryEstimate(op_parts, plan, pf_modes, chosen, int(host), info)
