"""The OpenCL context and queue that diffractom's operators use when none is given.

One per process, created on first use and shared by every operator built without ctx/queue. Cluster GPUs often run
in exclusive-process compute mode, which allows a single context per device: a script that built two operators,
each with a context of its own (for example reconstruct_odf's bulk operator and then the tomography operator),
failed there with "Context failed" while it ran on a desktop GPU. Sharing one in-order queue also orders the work
of several operators on the same arrays. PYOPENCL_CTX selects the device, as for pyopencl.create_some_context.
Without it, a GPU is preferred: one from its vendor's driver, then any other GPU (e.g. PoCL's CUDA device), and a
CPU only when there is no GPU, with a warning (a CPU is about 80 times slower).
"""
import os
import sys
import warnings

import pyopencl as cl

_DEFAULT = {}


def default_context():
    """(ctx, queue): the process's default OpenCL context and in-order queue (created on the first call)."""
    if "ctx" not in _DEFAULT:
        if os.environ.get("PYOPENCL_CTX"):
            ctx = cl.create_some_context(interactive=False)
        else:
            ctx = cl.Context([choose_device(_all_devices())])
        _DEFAULT["queue"] = cl.CommandQueue(ctx)
        _DEFAULT["ctx"] = ctx
    return _DEFAULT["ctx"], _DEFAULT["queue"]


def context_and_queue(ctx=None, queue=None):
    """The (ctx, queue) an operator uses: both given, used as given; only a queue, its context; only a context, a
    new queue on it; neither, default_context()."""
    if ctx is None and queue is None:
        return default_context()
    if queue is None:
        return ctx, cl.CommandQueue(ctx)
    return (queue.context if ctx is None else ctx), queue


def _all_devices():
    devices = []
    for p in cl.get_platforms():
        try:
            devices += p.get_devices()
        except cl.Error:  # a platform without devices (an ICD whose driver finds no hardware)
            pass
    return devices


def device_rank(device):
    """0: a GPU from its vendor's driver; 1: another GPU or accelerator (e.g. PoCL's CUDA device); 2: a CPU."""
    if device.type & cl.device_type.CPU:
        return 2
    if "portable computing language" in device.platform.name.lower():
        return 1
    return 0


def _outside_package_level():
    """The warnings stacklevel of the first caller outside diffractom (the user's line), seen from choose_device."""
    package = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    frame, level = sys._getframe(2), 2
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package + os.sep):
        frame, level = frame.f_back, level + 1
    return level


def choose_device(devices):
    """The device default_context uses when PYOPENCL_CTX is not set: the first of the best rank (device_rank), with
    a warning when that is a CPU."""
    if not devices:
        raise RuntimeError("no OpenCL device found: install a GPU driver with OpenCL, or PoCL to run on the CPU "
                           "(docs: Running without a GPU)")
    best = min(devices, key=device_rank)
    if device_rank(best) == 2:
        warnings.warn(f"diffractom runs on the CPU ({best.platform.name.strip()}: {best.name.strip()}): no GPU "
                      "OpenCL device was found. A CPU is about 80 times slower than a GPU; on a cluster, run on a GPU "
                      "node. Set PYOPENCL_CTX to choose a device (this also silences the warning).",
                      RuntimeWarning, stacklevel=_outside_package_level())
    return best
