"""Batched strided matrix products in plain OpenCL (float32, row-major).

``gemm_strided_batched`` computes, for each batch ``b``,
``C_b = alpha * op(A_b) @ op(B_b) + beta * C_b`` with ``op(X) = X`` or ``X.T``; the same arguments as
CLBlast's ``gemmStridedBatched`` (which diffractom used before), so no compiled extension is needed.
The kernel is register-tiled with local-memory tiles (gemm.cl); it is built once per context, tile
configuration and transposition.
"""
from pathlib import Path

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

_SRC = None
_KERNELS = {}  # (context, config, a_transp, b_transp) -> kernel

# (TSM, TSN, TSK, WPTM, WPTN): tile of C per work-group, K chunk, outputs per work-item; 256 work-items each
_CONFIGS = {
    "xlarge": (128, 128, 16, 8, 8),
    "large": (64, 128, 16, 4, 8),
    "medium": (64, 64, 16, 4, 4),
    "small": (32, 32, 16, 2, 2),
}
_MAX_GROUPS_Z = 65535  # CUDA grid limit in y / z, which NVIDIA's OpenCL inherits


def _kernel(ctx, config, a_transp, b_transp):
    global _SRC
    key = (ctx.int_ptr, config, bool(a_transp), bool(b_transp))
    kern = _KERNELS.get(key)
    if kern is None:
        if _SRC is None:
            _SRC = Path(__file__).with_name("gemm.cl").read_text()
        tsm, tsn, tsk, wptm, wptn = _CONFIGS[config]
        opts = [f"-DTSM={tsm}", f"-DTSN={tsn}", f"-DTSK={tsk}", f"-DWPTM={wptm}", f"-DWPTN={wptn}",
                f"-DA_T={int(bool(a_transp))}", f"-DB_T={int(bool(b_transp))}"]
        kern = cl.Kernel(cl.Program(ctx, _SRC).build(options=opts), "gemm_batched")
        # typed scalars: pyopencl's generated invoker sets them in microseconds (Kernel.set_args with NumPy
        # scalars took ~0.2 ms per call)
        i32, i64, f32 = np.int32, np.int64, np.float32
        kern.set_scalar_arg_dtypes([i32, i32, i32, f32, f32, None, i64, i32, i64, None, i64, i32, i64,
                                    None, i64, i32, i64, i32])
        _KERNELS[key] = kern
    return kern


def _choose_config(m, n, batch, compute_units):
    """64 x 128 tiles, also where they pad M = 103 to 128 rows or leave compute units idle (the fastest in a sweep on
    V100 and L40S over the shapes diffractom uses); 64 x 64 for n <= 64, 32 x 32 for small matrices.
    batch and compute_units are kept for devices where that may differ."""
    if m <= 32 or n <= 32:
        return "small"
    return "large" if n > 64 else "medium"


def _buffer(x, name):
    """(buffer, element offset) of a pyopencl array or a buffer."""
    if isinstance(x, clarray.Array):
        if x.dtype != np.float32:
            raise TypeError(f"{name} must be float32, got {x.dtype}")
        return x.base_data, x.offset // 4
    if isinstance(x, cl.MemoryObjectHolder):
        return x, 0
    raise TypeError(f"{name} must be a pyopencl array or buffer, got {type(x).__name__}")


def gemm_strided_batched(queue, m, n, k, batch_count, a, b, c, a_ld, b_ld, c_ld, a_stride, b_stride, c_stride,
                         alpha=1.0, beta=0.0, a_transp=False, b_transp=False, a_offset=0, b_offset=0, c_offset=0,
                         config=None, wait_for=None):
    """C_b = alpha * op(A_b) @ op(B_b) + beta * C_b for b = 0 .. batch_count - 1 (float32, row-major).

    op(A_b) is (m, k): A_b is stored (m, k) with leading dimension a_ld, or (k, m) when ``a_transp``.
    op(B_b) is (k, n): B_b is stored (k, n) with leading dimension b_ld, or (n, k) when ``b_transp``.
    C_b is (m, n) with leading dimension c_ld. Batch b starts at element ``offset + b * stride`` of each
    buffer. a, b, c are float32 pyopencl arrays (any shape; their own offset is added) or buffers.
    beta = 0 overwrites C without reading it. ``config`` ("large", "medium", "small") overrides the tile
    choice. Returns the event of the last launch.
    """
    m, n, k, batch_count = int(m), int(n), int(k), int(batch_count)
    if min(m, n, k, batch_count) < 0:
        raise ValueError("m, n, k and batch_count must be non-negative")
    if m == 0 or n == 0 or batch_count == 0:
        return None
    a_buf, a_off = _buffer(a, "a")
    b_buf, b_off = _buffer(b, "b")
    c_buf, c_off = _buffer(c, "c")
    if config is None:
        config = _choose_config(m, n, batch_count, queue.device.max_compute_units)
    tsm, tsn, tsk, wptm, wptn = _CONFIGS[config]
    kern = _kernel(queue.context, config, a_transp, b_transp)
    local = (tsn // wptn, tsm // wptm, 1)
    gx, gy = -(-n // tsn) * local[0], -(-m // tsm) * local[1]
    event = None
    for b0 in range(0, batch_count, _MAX_GROUPS_Z):
        nb = min(_MAX_GROUPS_Z, batch_count - b0)
        event = kern(queue, (gx, gy, nb), local, m, n, k, alpha, beta,
                     a_buf, a_off + a_offset, a_ld, a_stride, b_buf, b_off + b_offset, b_ld, b_stride,
                     c_buf, c_off + c_offset, c_ld, c_stride, b0, wait_for=wait_for if b0 == 0 else None)
    return event
