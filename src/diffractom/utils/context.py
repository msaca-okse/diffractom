"""The OpenCL context and queue that diffractom's operators use when none is given.

One per process, created on first use and shared by every operator built without ctx/queue. Cluster GPUs often run
in exclusive-process compute mode, which allows a single context per device: a script that built two operators,
each with a context of its own (for example reconstruct_odf's bulk operator and then the tomography operator),
failed there with "Context failed" while it ran on a desktop GPU. Sharing one in-order queue also orders the work
of several operators on the same arrays. PYOPENCL_CTX selects the device, as for pyopencl.create_some_context.
"""
import pyopencl as cl

_DEFAULT = {}


def default_context():
    """(ctx, queue): the process's default OpenCL context and in-order queue (created on the first call)."""
    if "ctx" not in _DEFAULT:
        ctx = cl.create_some_context(interactive=False)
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
