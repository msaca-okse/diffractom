"""device_bfloat16 (the GPU conversion of bfloat16 data storage) gives the same bits as the host to_bfloat16."""
import numpy as np
import pyopencl.array as clarray

from diffractom.optimization.poisson_term import device_bfloat16, to_bfloat16


def test_device_bfloat16_equals_host():
    from conftest import cl_context
    ctx, q = cl_context()            # the suite's shared context (one per process under exclusive_process)
    rng = np.random.default_rng(0)
    a = (rng.standard_normal(100_003) * 10.0 ** rng.integers(-30, 30, 100_003)).astype(np.float32)
    a[:6] = [np.inf, -np.inf, np.nan, 0.0, -0.0, 3.4e38]
    a[6] = np.float32(1.0) + np.float32(2 ** -8)          # a tie: rounds to even
    ref = to_bfloat16(a)
    for chunk in (1 << 26, 1000):                         # one chunk; many chunks (last one partial)
        np.testing.assert_array_equal(device_bfloat16(q, a, a.shape, "a", chunk=chunk).get(), ref)
    np.testing.assert_array_equal(device_bfloat16(q, clarray.to_device(q, a), a.shape, "a").get(), ref)
