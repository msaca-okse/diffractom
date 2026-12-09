"""What diffractom's "auto" options resolved to, and the environment of a run: for reproducibility and comparisons.

``op.resolved()`` (the forward operators) and ``solver.resolved()`` (FISTA, PDHG, SPDHG, OSEM) return one entry per
option that has an "auto" (or memory-derived) default::

    {"pf_mode": {"requested": "auto", "used": "sparse", "reason": "...", "affects_results": True}, ...,
     "replay": {"pf_mode": "sparse", "projector": "native", ...}}

``"replay"`` holds the keyword arguments that make the same result-affecting choices on any machine
(``SinglePhaseForwardOperator(cfg, material, grid, **op.resolved()["replay"])``); choices that only decide where
arrays live or how fast a kernel runs are recorded but not replayed. ``provenance(*objects, **extra)`` adds the
versions, the GPU and the time, as a JSON-serializable dict.
"""
from __future__ import annotations

import dataclasses
import datetime
import platform
import subprocess
from pathlib import Path

import numpy as np

__all__ = ["provenance", "jsonable"]


def entry(requested, used, reason, affects_results):
    """One option of a resolved() record."""
    return {"requested": jsonable(requested), "used": jsonable(used), "reason": str(reason),
            "affects_results": bool(affects_results)}


def jsonable(obj):
    """obj with NumPy scalars and arrays, tuples, dataclasses (QuadratureRule) and paths turned into plain Python
    values that json.dumps accepts (other objects: their repr)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return jsonable(dataclasses.asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    return repr(obj)


def _given(requested):
    return "given" if requested is not None else "default"


def operator_resolved(op):
    """SinglePhaseForwardOperator.resolved() (and the local operator's base part)."""
    from ..operators.single_phase.constants import AUTO_FFT_PIXELS
    req = getattr(op, "_requested", {})
    out = {}

    n_req = req.get("normalized", "auto")
    out["normalized"] = entry(n_req, op.normalized, (
        "auto: False for a material with atoms (structure-factor ring intensities), True for one without"
        if n_req == "auto" else "given"), True)

    rule = op.quadrature
    q_req = req.get("quadrature", "auto")
    how = {"auto": f"auto: the fewest nodes within quadrature_tol = {op.quadrature_tol:g} for these bins and the "
                   "narrowest kernel of the grid",
           "midpoint": "midpoint: cfg N_Omega_subdivisions x N_eta_subdivisions"}.get(q_req, "given") \
        if isinstance(q_req, str) else "given"
    out["quadrature"] = entry(q_req, dataclasses.asdict(rule), f"{how}; {rule.describe()}, error bound "
                              f"{100 * op.quadrature_bound:.2g} % of the peak", True)

    p_req = req.get("projector", "auto")
    if p_req == "auto":
        npx = op.Nx * op.Ny
        why = (f"auto: 'fft' above {AUTO_FFT_PIXELS} pixels if pyvkfft is installed; {op.Nx} x {op.Ny} pixels"
               + ("" if npx <= AUTO_FFT_PIXELS else
                  f", pyvkfft {'installed' if op.projector == 'fft' else 'not installed'} (depends on the machine)"))
    else:
        why = "given"
    out["projector"] = entry(p_req, op.projector, why + "; the native and FFT projectors differ slightly", True)

    radon = getattr(op, "radon", None)
    if op.projector == "native" and radon is not None and getattr(type(op), "_RADON_TILED", None) == "auto":
        modes = {d: None if m is None else {"tiled": bool(m[0]), "channels_per_launch": int(m[1]) if m[1] < 1 << 30
                                            else "all"} for d, m in radon.modes.items()}
        out["radon_tiled"] = entry("auto", modes, "the fastest kernel of each direction, timed at its first call "
                                   "(None: not called yet); every mode gives bitwise the same projections", False)

    r_req = req.get("reserve_coefficient_arrays", "auto")
    out["reserve_coefficient_arrays"] = entry(r_req, op.reserve_coefficient_arrays, (
        "auto: 3 when three coefficient-sized arrays take at most a quarter of the free device memory, else 0"
        if r_req == "auto" else "given") + "; memory only (the solvers stream the coefficients with 0; it enters "
        "the default sparse_max_gb)", False)

    m_req = req.get("max_gb")
    out["max_gb"] = entry(m_req, op.pf_batch_max_gb, (
        "default: min(2 GB, a quarter of the device's total memory)" if m_req is None else "given")
        + f"; with the PF mode it sets the orientation batches ({len(op.batches)} of up to {op.K_batch_max}), which "
        "order the sums over orientations", True)

    if req.get("pf_mode", "auto") != "dense":
        b_req = req.get("sparse_max_gb")
        budget = op._pf_build.get("max_gb")
        if b_req is None:
            info = getattr(op, "_pf_budget_info", None) or {}
            why = (f"default: half of {info.get('source', 'the device memory')} "
                   f"({info.get('available_gb', float('nan')):.3g} GB) after the solver's reserve, the operator's "
                   "buffers and 1 GB (depends on the machine and on what else runs on the GPU)")
        else:
            why = "given"
        out["sparse_max_gb"] = entry(b_req, budget, why + "; memory only: it decides pf_mode 'auto' and "
                                     "pf_storage (recorded there)", False)

    pf_req = req.get("pf_mode", "auto")
    out["pf_mode"] = entry(pf_req, op.pf_mode, getattr(op, "_pf_reason", None) or f"pf_mode={pf_req!r} given", True)
    if op.pf_mode in ("sparse", "generated"):
        sizes = getattr(op, "_pf_sizes", None)
        out["pf_storage"] = entry(None, op.pf_storage or "both", (getattr(op, "_pf_storage_reason", None) or "")
                                  + "; memory only: stored, transposed and generated batches give bitwise the same "
                                  "products", False)
        if sizes:
            out["pf_storage"]["sizes_gb"] = jsonable(sizes)

    out["replay"] = {"pf_mode": op.pf_mode, "projector": op.projector, "quadrature": dataclasses.asdict(rule),
                     "normalized": bool(op.normalized), "max_gb": float(op.pf_batch_max_gb)}
    return out


def _resolved(obj):
    fn = getattr(obj, "resolved", None)
    if fn is None:
        raise TypeError(f"provenance: {type(obj).__name__} has no resolved(); pass it as a keyword argument")
    return fn()


def _queues(obj, seen):
    q = getattr(obj, "queue", None)
    if q is None and getattr(obj, "op", None) is not None:
        q = getattr(obj.op, "queue", None)
    if q is not None:
        seen.setdefault(q.device.int_ptr, q.device)


def _device(dev):
    out = {"name": dev.name.strip(), "global_memory_gb": round(dev.global_mem_size / 1024**3, 2),
           "driver": dev.driver_version, "platform": dev.platform.name.strip()}
    try:
        from .device_memory import free_device_bytes
        free = free_device_bytes(dev)
        out["free_memory_gb"] = None if free is None else round(free / 1024**3, 2)
    except Exception:  # noqa: BLE001  (a record never fails on the device query)
        pass
    return out


def _git_commit():
    """The commit (and whether the tree has uncommitted changes) of the git checkout diffractom runs from; None for an
    installed package or when git is not there."""
    pkg = Path(__file__).resolve().parent.parent      # the diffractom package
    try:
        top = subprocess.run(["git", "-C", str(pkg), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                             timeout=10)
        if top.returncode != 0 or not (Path(top.stdout.strip()) / "src" / "diffractom" / "__init__.py").exists():
            return None
        head = subprocess.run(["git", "-C", str(pkg), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(pkg), "status", "--porcelain", "--untracked-files=no", "--", "."],
                               capture_output=True, text=True, timeout=30)
        return {"commit": head.stdout.strip(), "uncommitted_changes": bool(dirty.stdout.strip())}
    except Exception:  # noqa: BLE001
        return None


def _version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:  # noqa: BLE001
        return None


def provenance(*objects, **extra):
    """A JSON-serializable record of a run: the diffractom version (and the git commit when it runs from a checkout),
    Python, NumPy, PyOpenCL and pyvkfft versions, the GPU(s) of the given objects, the time (UTC), the resolved()
    of each object (operators, solvers) and, under "extra", the keyword arguments extra (NumPy values
    converted, other objects as their repr).

    json.dump(diffractom.provenance(op, solver, data="slice36.h5"), open("run.json", "w"), indent=1)
    """
    from .. import __version__
    devices = {}
    for o in objects:
        _queues(o, devices)
        for sub in getattr(o, "ops", None) or ():
            _queues(sub, devices)
    rec = {
        "diffractom": __version__,
        "git": _git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pyopencl": _version("pyopencl"),
        "pyvkfft": _version("pyvkfft"),
        "host": platform.platform(),
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "devices": [_device(d) for d in devices.values()],
        "objects": [{"type": type(o).__name__, "resolved": _resolved(o)} for o in objects],
    }
    if extra:
        rec["extra"] = extra
    return jsonable(rec)
