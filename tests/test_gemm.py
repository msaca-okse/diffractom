"""The batched strided GEMM (diffractom.operators.gemm) against NumPy in float64."""
import itertools

import numpy as np
import pytest

from conftest import cl_context


def _layout(rng, batch, rows, cols, ld, stride, offset):
    """A random float32 buffer holding batch matrices (rows, cols) with leading dimension ld, batch stride and
    offset; returns the buffer and the (batch, rows, cols) float64 views."""
    size = offset + (batch - 1) * stride + (rows - 1) * ld + cols
    buf = rng.standard_normal(size).astype(np.float32)
    return buf, buf[_index(batch, rows, cols, ld, stride, offset)].astype(np.float64)


def _index(batch, rows, cols, ld, stride, offset):
    return (offset + np.arange(batch)[:, None, None] * stride + np.arange(rows)[None, :, None] * ld
            + np.arange(cols)[None, None, :])


def _run(queue, m, n, k, batch, a_t, b_t, alpha, beta, pad=0, offsets=(0, 0, 0), gap=0, nan_c=False, config=None):
    import pyopencl.array as cla
    from diffractom.operators.gemm import gemm_strided_batched

    rng = np.random.default_rng(m * 1000003 + n * 1009 + k * 17 + batch)
    a_rows, a_cols = (k, m) if a_t else (m, k)
    b_rows, b_cols = (n, k) if b_t else (k, n)
    a_ld, b_ld, c_ld = a_cols + pad, b_cols + pad, n + pad
    a_st, b_st, c_st = a_rows * a_ld + gap, b_rows * b_ld + gap, m * c_ld + gap
    abuf, A = _layout(rng, batch, a_rows, a_cols, a_ld, a_st, offsets[0])
    bbuf, B = _layout(rng, batch, b_rows, b_cols, b_ld, b_st, offsets[1])
    cbuf, C0 = _layout(rng, batch, m, n, c_ld, c_st, offsets[2])
    if nan_c:
        cbuf[:] = np.nan
    opA = A.transpose(0, 2, 1) if a_t else A
    opB = B.transpose(0, 2, 1) if b_t else B
    prod = opA @ opB
    ref = alpha * prod + (beta * C0 if beta != 0 else 0.0)
    bound = abs(alpha) * (np.abs(opA) @ np.abs(opB)) + (abs(beta) * np.abs(C0) if beta != 0 else 0.0)

    a_d, b_d, c_d = (cla.to_device(queue, x) for x in (abuf, bbuf, cbuf))
    gemm_strided_batched(queue, m, n, k, batch, a_d, b_d, c_d, a_ld, b_ld, c_ld, a_st, b_st, c_st,
                         alpha=alpha, beta=beta, a_transp=a_t, b_transp=b_t, a_offset=offsets[0],
                         b_offset=offsets[1], c_offset=offsets[2], config=config)
    out = c_d.get()
    idx = _index(batch, m, n, c_ld, c_st, offsets[2])
    got = out[idx]
    assert np.all(np.isfinite(got))
    err = np.abs(got - ref)
    assert np.all(err <= 1e-5 * bound + 1e-30), (m, n, k, batch, a_t, b_t, float((err / (bound + 1e-30)).max()))
    # elements outside the matrices are untouched
    mask = np.ones(out.size, bool)
    mask[idx.ravel()] = False
    if nan_c:
        assert np.all(np.isnan(out[mask]))
    else:
        np.testing.assert_array_equal(out[mask], cbuf[mask])


@pytest.mark.parametrize("a_t,b_t", list(itertools.product([False, True], repeat=2)))
@pytest.mark.parametrize("config", ["large", "medium", "small"])
def test_gemm_transposes_edges(a_t, b_t, config):
    _, queue = cl_context()
    for m, n, k in [(1, 1, 1), (3, 70, 17), (65, 129, 33), (70, 5, 70), (33, 31, 1), (17, 66, 2)]:
        _run(queue, m, n, k, 3, a_t, b_t, 1.0, 0.0, config=config)


@pytest.mark.parametrize("a_t,b_t", list(itertools.product([False, True], repeat=2)))
def test_gemm_alpha_beta_strides_offsets(a_t, b_t):
    _, queue = cl_context()
    _run(queue, 37, 53, 41, 4, a_t, b_t, 0.75, 1.0, pad=3, offsets=(5, 2, 7), gap=11)
    _run(queue, 37, 53, 41, 4, a_t, b_t, -2.0, 0.5, pad=1, offsets=(0, 9, 1), gap=0)
    _run(queue, 37, 53, 41, 2, a_t, b_t, 1.5, 0.0, pad=2, offsets=(1, 1, 3), gap=5, nan_c=True)


def test_gemm_sizes_1_to_70():
    _, queue = cl_context()
    rng = np.random.default_rng(0)
    for _ in range(25):
        m, n, k = (int(x) for x in rng.integers(1, 71, 3))
        a_t, b_t = (bool(x) for x in rng.integers(0, 2, 2))
        _run(queue, m, n, k, int(rng.integers(1, 4)), a_t, b_t, 1.0, float(rng.integers(0, 2)))


def test_gemm_auto_config_and_pyopencl_views():
    """Default tile choice on a dense-path like shape; arrays passed as reshaped views (as the operators do)."""
    import pyopencl.array as cla
    from diffractom.operators.gemm import gemm_strided_batched

    _, queue = cl_context()
    rng = np.random.default_rng(1)
    R, M, K, N = 5, 103, 77, 300
    A = rng.standard_normal((R, M, K)).astype(np.float32)
    B = rng.standard_normal((R, K, N)).astype(np.float32)
    C = rng.standard_normal((R, M, N)).astype(np.float32)
    a_d, b_d, c_d = (cla.to_device(queue, x) for x in (A, B, C))
    gemm_strided_batched(queue, M, N, K, R, a_d.reshape((R * M, K)), b_d.reshape((R * K, N)),
                         c_d.reshape((R * M, N)), K, N, N, M * K, K * N, M * N, alpha=1.0, beta=1.0)
    ref = A.astype(np.float64) @ B.astype(np.float64) + C
    np.testing.assert_allclose(c_d.get(), ref, rtol=0, atol=1e-4 * np.abs(ref).max())
