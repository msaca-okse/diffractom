"""Compact subset data arrays: with subset=m the operators also take an array of the subset's rows only
(subset_data_shape(m)); its values equal the full array's rows of the subset bitwise, the adjoint of it equals the
adjoint of the full array, a SumOperator adds its phases in place, and OSEM with compact buffers gives the same
iterates as with full ones."""
import numpy as np
import pytest

from test_subsets import _context, _operator, _local_operator


def _check_compact(op, queue, x, subs):
    import pyopencl.array as clarray
    rng = np.random.default_rng(3)
    y = rng.random(op.data_shape).astype(np.float32)
    xd, yd = clarray.to_device(queue, x), clarray.to_device(queue, y)
    for m, s in enumerate(subs):
        full = clarray.to_device(queue, np.full(op.data_shape, -7.0, np.float32))
        op.direct_cl(xd, full, subset=m)
        comp = clarray.to_device(queue, np.full(op.subset_data_shape(m), -7.0, np.float32))
        assert comp.shape[0] == len(s)
        op.direct_cl(xd, comp, subset=m)
        assert np.array_equal(comp.get(), full.get()[s])
        a_full = clarray.empty(queue, op.coeff_shape, np.float32)
        op.adjoint_cl(yd, a_full, subset=m)
        a_comp = clarray.empty(queue, op.coeff_shape, np.float32)
        op.adjoint_cl(clarray.to_device(queue, np.ascontiguousarray(y[s])), a_comp, subset=m)
        assert np.array_equal(a_comp.get(), a_full.get())
        # accumulate: adds to what is there
        acc = clarray.to_device(queue, np.ones(op.subset_data_shape(m), np.float32))
        op.direct_cl(xd, acc, subset=m, accumulate=True)
        np.testing.assert_allclose(acc.get(), full.get()[s] + 1, rtol=1e-6)


@pytest.mark.parametrize("pf_mode", ["sparse", "generated"])
def test_compact_single_phase(pf_mode):
    ctx, queue = _context()
    op = _operator(ctx, queue, pf_mode, max_gb=1e-4)
    subs = op.set_omega_subsets([np.arange(0, 7), np.arange(7, 20), np.arange(20, op.N_Omega)])
    x = (np.random.default_rng(1).random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    _check_compact(op, queue, x, subs)


@pytest.mark.parametrize("pf_mode", ["sparse", "generated"])
def test_compact_local(pf_mode):
    ctx, queue = _context()
    op = _local_operator(ctx, queue, pf_mode)
    subs = op.set_omega_subsets(4)
    x = (np.random.default_rng(2).random(op.coeff_shape) * op.coefficient_mask()).astype(np.float32)
    _check_compact(op, queue, x, subs)


def test_sum_operator_in_place():
    import pyopencl.array as clarray
    from diffractom.operators.sum_operator import SumOperator
    ctx, queue = _context()
    ops = [_local_operator(ctx, queue, "sparse"), _local_operator(ctx, queue, "generated")]
    S = SumOperator(ops)
    assert S._accumulate and S._acc is None
    rng = np.random.default_rng(4)
    xs = [(rng.random(o.coeff_shape) * o.coefficient_mask()).astype(np.float32) for o in ops]
    x = clarray.to_device(queue, np.concatenate(xs))
    out = clarray.empty(queue, S.data_shape, np.float32)
    S.direct_cl(x, out)
    ref = sum(o.direct(xi) if not isinstance(o.direct(xi), clarray.Array) else o.direct(xi).get() for o, xi in
              zip(ops, [clarray.to_device(queue, a) for a in xs]))
    ref = ref.get() if isinstance(ref, clarray.Array) else ref
    np.testing.assert_allclose(out.get(), ref, rtol=1e-5, atol=1e-6 * np.abs(ref).max())
    subs = S.set_omega_subsets(3)
    for m, s in enumerate(subs):
        comp = clarray.empty(queue, S.subset_data_shape(m), np.float32)
        S.direct_cl(x, comp, subset=m)
        np.testing.assert_allclose(comp.get(), ref[s], rtol=1e-5, atol=1e-6 * np.abs(ref).max())
    assert S._acc is None


def test_osem_compact_same_iterates():
    from diffractom import OSEM, Poisson
    ctx, queue = _context()
    op = _local_operator(ctx, queue, "sparse")
    rng = np.random.default_rng(7)
    xt = (rng.random(op.coeff_shape) * op.coefficient_mask()).astype(np.float32)
    mu = op.direct(xt)
    mu = mu.get() if hasattr(mu, "get") else mu
    b = rng.poisson(50 * mu / mu.max() + 1).astype(np.float32)
    res = {}
    for compact in (False, True):
        s = OSEM(op, Poisson(b, background=np.float32(1.0)), subsets=4, compact=compact)
        x = s.run(5, x0=np.ones(op.coeff_shape, np.float32))
        res[compact] = (x, s.final_f if hasattr(s, "final_f") else None)
    assert np.array_equal(res[True][0], res[False][0])


def test_osem_bfloat16_data():
    """bfloat16 storage of b and the background: the iterates of float32 data rounded to bfloat16 (bitwise), and close
    to float32 storage."""
    from diffractom import OSEM, Poisson
    from diffractom.optimization.poisson_term import to_bfloat16, from_bfloat16
    ctx, queue = _context()
    op = _local_operator(ctx, queue, "sparse")
    rng = np.random.default_rng(8)
    xt = (rng.random(op.coeff_shape) * op.coefficient_mask()).astype(np.float32)
    mu = op.direct(xt)
    mu = mu.get() if hasattr(mu, "get") else mu
    b = rng.poisson(5000 * mu / mu.max() + 10).astype(np.float32)
    bg = (rng.random(op.data_shape) + 1).astype(np.float32)
    assert np.array_equal(from_bfloat16(to_bfloat16(np.array([1.0, 3.0, 65535.0], np.float32))), [1.0, 3.0, 65536.0])
    out = {}
    for name, bb, bgg, st in (("bf16", b, bg, "bfloat16"), ("rounded", from_bfloat16(to_bfloat16(b)),
                                                             from_bfloat16(to_bfloat16(bg)), "float32"),
                              ("f32", b, bg, "float32")):
        s = OSEM(op, Poisson(bb, background=bgg), subsets=4, data_storage=st)
        out[name] = (s.run(5, x0=np.ones(op.coeff_shape, np.float32)), s.engine.final_f)
    assert np.array_equal(out["bf16"][0], out["rounded"][0])
    np.testing.assert_allclose(out["bf16"][0], out["f32"][0], rtol=0.02, atol=1e-3 * out["f32"][0].max())
