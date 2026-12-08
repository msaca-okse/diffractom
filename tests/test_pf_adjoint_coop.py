"""The cooperative adjoint PF kernel (several work-items per patch row) gives the chunked kernel's adjoint (up to the
order of the additions), for stored and generated PF matrices and for an omega subset."""
import numpy as np
import pytest

from test_subsets import _context, _local_operator


@pytest.mark.parametrize("chunk", [None, 7])
@pytest.mark.parametrize("mode", ["sparse", "generated"])
def test_coop_equals_chunked(mode, chunk):
    """chunk 7: the data lines staged in 16 chunks of 7 segments (each lane resumes its row across chunks)."""
    import pyopencl.array as clarray
    ctx, queue = _context()
    op = _local_operator(ctx, queue, mode)
    if chunk:
        op._jc = op._jc_coop = chunk
    y = clarray.to_device(queue, np.random.default_rng(2).random(op.data_shape).astype(np.float32))
    out = {}
    for m in ("chunked", "coop"):
        op._pfa_mode, op._pfa_coop = m, m != "chunked"
        x = clarray.empty(queue, op.coeff_shape, np.float32)
        op.adjoint_cl(y, x)
        xs = clarray.empty(queue, op.coeff_shape, np.float32)
        op.set_omega_subsets(3)
        op.adjoint_cl(y, xs, subset=1)
        op.release_omega_subsets()
        out[m] = (x.get(), xs.get())
    for a, b in zip(out["chunked"], out["coop"]):
        assert np.abs(a).max() > 0
        np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-6 * np.abs(a).max())
