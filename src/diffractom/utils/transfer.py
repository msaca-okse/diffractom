"""Large copies between ordinary (pageable) host arrays and the GPU through page-locked staging buffers.

NVIDIA's OpenCL copies large pageable arrays device-to-host slowly, with one CPU thread: 2-3 GB/s on the V100 nodes
and 7-8 GB/s on the L40S nodes, against 12 and 25 GB/s from page-locked memory; into a freshly allocated host array
(np.zeros, np.empty) whose pages are touched for the first time during the copy, as little as 1 GB/s. Arrays of at
least MIN_BYTES therefore go in chunks through two page-locked buffers: the DMA of one chunk (in a worker thread, as
NVIDIA's OpenCL blocks the calling thread in a device-to-host copy) overlaps the multi-threaded CPU copy of the
other. The bytes copied are the same, so results do not change.

The staging buffers (2 x CHUNK_BYTES per context; page-locked allocation costs about 2 ms per MB) are made on first
use and kept: pyopencl.tools.clear_first_arg_caches() or release_staging() frees them. Smaller arrays,
non-contiguous ones, a transfer while another thread uses the staging buffers, and any failure to allocate them fall
back to the plain pyopencl copy.

to_host(a, out=None): as a.get(ary=out); to_device(queue, h): as clarray.to_device(queue, h); set_device(a, h): as
a.set(h).
"""
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray
from pyopencl.tools import first_arg_dependent_memoize

MIN_BYTES = 64 << 20    # smaller arrays: the plain copy
CHUNK_BYTES = 32 << 20  # size of each of the two staging buffers
UPLOADS = True          # host-to-device copies staged as well (pageable uploads are fast on some nodes)

_POOLS = {}
_POOLS_LOCK = threading.Lock()


def _threads():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # (not on Linux)
        n = os.cpu_count() or 1
    return max(1, min(8, n))


def _pools():
    """(CPU copy pool, DMA thread), created on first use and kept for the process."""
    with _POOLS_LOCK:
        if not _POOLS:
            _POOLS["cpu"] = ThreadPoolExecutor(_threads(), thread_name_prefix="diffractom-copy")
            _POOLS["io"] = ThreadPoolExecutor(1, thread_name_prefix="diffractom-dma")
    return _POOLS["cpu"], _POOLS["io"]


class _Staging:
    """Two page-locked host buffers of n bytes (mapped as uint8 NumPy arrays); lock: held by the transfer using them."""

    def __init__(self, queue, n):
        self.n, self.bufs, self.arrs, self.lock = n, [], [], threading.Lock()
        try:
            for _ in range(2):
                buf = cl.Buffer(queue.context, cl.mem_flags.READ_WRITE | cl.mem_flags.ALLOC_HOST_PTR, n)
                self.bufs.append(buf)
                arr, _ = cl.enqueue_map_buffer(queue, buf, cl.map_flags.READ | cl.map_flags.WRITE, 0, (n,), np.uint8)
                self.arrs.append(arr)
        except BaseException:
            self.release()
            raise

    def release(self):
        self.arrs = []
        for b in self.bufs:
            b.release()
        self.bufs = []


@first_arg_dependent_memoize
def _holder(context):
    """A per-context dict for the staging buffers (cleared with pyopencl's other per-context caches)."""
    return {}


def _staging(queue):
    """The context's staging buffers, locked for the caller (release st.lock when done), or None if they are in
    use by another thread or cannot be allocated."""
    h = _holder(queue.context)
    with _POOLS_LOCK:
        st = h.get("st")
        if st is None or st.n != CHUNK_BYTES:
            try:
                st = h["st"] = _Staging(queue, CHUNK_BYTES)
            except cl.Error:
                return None
    return st if st.lock.acquire(blocking=False) else None


def release_staging(context=None):
    """Free the staging buffers of a context (None: of every context)."""
    for ctx, d in list(getattr(_holder, "_pyopencl_first_arg_dep_memoize_dic", {}).items()):
        if context is not None and ctx != context:
            continue
        for h in d.values():
            st = h.pop("st", None)
            if st is not None:
                with st.lock:
                    st.release()


def _pcopy(pool, dst, src):
    """dst[:] = src (uint8 views) in parts on the pool (NumPy releases the GIL for large copies)."""
    parts = max(1, min(pool._max_workers, src.size // (2 << 20)))
    if parts == 1:
        np.copyto(dst, src)
        return
    e = np.linspace(0, src.size, parts + 1).astype(np.int64)
    list(pool.map(lambda i: np.copyto(dst[e[i]:e[i + 1]], src[e[i]:e[i + 1]]), range(parts)))


def _eligible(a, h):
    """Whether the copy between device array a and host array h may go through the staging buffers."""
    return (a.nbytes >= MIN_BYTES and a.flags.c_contiguous and h.flags.c_contiguous and a.base_data is not None
            and h.dtype == a.dtype and h.shape == a.shape)


def _staged(queue, a, h, down):
    """The chunked copy a -> h (down) or h -> a through the staging buffers. Returns False (nothing copied) if they
    are not available."""
    st = _staging(queue)
    if st is None:
        return False
    try:
        pool, io = _pools()
        n, chunk = a.nbytes, st.n
        hb, buf, off0 = h.reshape(-1).view(np.uint8), a.base_data, a.offset
        offs = list(range(0, n, chunk))
        wait = list(a.events) or None
        pending = None
        try:
            if down:
                def dma(i):
                    m = min(chunk, n - offs[i])
                    cl.enqueue_copy(queue, st.arrs[i % 2][:m], buf, src_offset=off0 + offs[i], wait_for=wait,
                                    is_blocking=True)
                pending = io.submit(dma, 0)
                for i, o in enumerate(offs):
                    pending.result()
                    pending = io.submit(dma, i + 1) if i + 1 < len(offs) else None   # into the other buffer
                    m = min(chunk, n - o)
                    _pcopy(pool, hb[o:o + m], st.arrs[i % 2][:m])
            else:
                def dma(i):
                    m = min(chunk, n - offs[i])
                    cl.enqueue_copy(queue, buf, st.arrs[i % 2][:m], dst_offset=off0 + offs[i], wait_for=wait,
                                    is_blocking=True)
                for i, o in enumerate(offs):
                    m = min(chunk, n - o)
                    _pcopy(pool, st.arrs[i % 2][:m], hb[o:o + m])   # its last DMA (chunk i - 2) has finished
                    if pending is not None:
                        pending.result()
                    pending = io.submit(dma, i)
                pending.result()
                pending = None
        finally:
            if pending is not None:  # (an exception) no DMA may still use the staging buffers
                try:
                    pending.result()
                except Exception:  # noqa: BLE001  (the first error is the one raised)
                    pass
    finally:
        st.lock.release()
    return True


def to_host(a, out=None, queue=None):
    """A NumPy copy of the pyopencl array a, as a.get(queue, ary=out) (out: a C-contiguous host array of a's shape
    and dtype to write into), through the page-locked staging buffers for large arrays."""
    queue = queue or a.queue
    h = np.empty(a.shape, a.dtype) if out is None else out
    if not (_eligible(a, h) and _staged(queue, a, h, down=True)):
        return a.get(queue=queue, ary=h)
    return h


def set_device(a, h, queue=None):
    """a[...] = h for a host array h of a's shape and dtype (as a.set(h)), through the page-locked staging buffers
    for large arrays."""
    queue = queue or a.queue
    h = np.asarray(h)
    if not (UPLOADS and _eligible(a, h) and _staged(queue, a, h, down=False)):
        a.set(h, queue=queue)
    return a


def to_device(queue, h):
    """A pyopencl array with a copy of the host array h, as clarray.to_device(queue, h)."""
    h = np.asarray(h)
    if not UPLOADS or h.nbytes < MIN_BYTES or not h.flags.c_contiguous:
        return clarray.to_device(queue, h)
    a = clarray.empty(queue, h.shape, h.dtype)
    if not _staged(queue, a, h, down=False):
        a.set(h, queue=queue)
    return a
