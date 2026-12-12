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
"""
from __future__ import annotations

from dataclasses import dataclass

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
