"""OSEM's memory plan: stored, partly stored and recomputed subset sensitivities and x streamed from host memory give
the same iterates; a problem that fits neither on the GPU nor streamed raises MemoryError before the run."""
import numpy as np
import pytest

GB = 1024 ** 3


def _setup():
    from test_subsets import _context, _operator
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse", max_gb=1e-4)
    rng = np.random.default_rng(3)
    x_true = (rng.random(op.coeff_shape) * (rng.random(op.coeff_shape) < 0.2) * op.support_mask()[None]).astype(np.float32)
    b = rng.poisson(op.direct(x_true) * 50).astype(np.float32)
    return op, b, rng


def _sizes(op):
    return 4 * int(np.prod(op.coeff_shape)), 4 * int(np.prod(op.data_shape)), 4 * op.Nx * op.Ny * op.K_batch_max


def _poisson_data(op, M=4):
    """(bytes of the data arrays of an OSEM Poisson run with M interleaved subsets: b and, compact, the prediction and
    the ratio of the largest subset's rows; bytes of one such compact array)."""
    _, data, _ = _sizes(op)
    n = int(op.data_shape[0])
    part = data // n * -(-n // M)
    return data + 2 * part, part


def _free(monkeypatch, nbytes):
    """The device pretends to have nbytes free beyond the plan's margin."""
    import diffractom.optimization.osem_poisson as om
    import diffractom.utils.device_memory as dm       # what diffractom.memory.Device.of asks
    monkeypatch.setattr(dm, "free_device_bytes", lambda dev: int(nbytes + om.MARGIN_GB * GB))


def test_osem_sensitivities_stored_or_recomputed(monkeypatch):
    from diffractom import OSEM, Poisson
    op, b, _ = _setup()
    xs = {}
    for store in (True, False, "auto"):
        em = OSEM(op, Poisson(b, gain=0.05), subsets=4, store_sensitivities=store)
        xs[store] = em.run(5, diagnostics_interval=0)
        assert em.engine.memory_plan["sensitivities_stored"] == {True: 4, False: 0, "auto": 4}[store]
        assert not em.engine.memory_plan["streamed"]
    coef, data, _ = _sizes(op)
    pdata, _ = _poisson_data(op)
    _free(monkeypatch, pdata + 5.5 * coef)   # b, compact pred and ratio; x, back-projection, one sensitivity + 2.5
    em = OSEM(op, Poisson(b, gain=0.05), subsets=4)
    x_part = em.run(5, diagnostics_interval=0)
    assert em.engine.memory_plan["sensitivities_stored"] == 2
    for x in (xs[False], xs["auto"], x_part):
        assert np.array_equal(x, xs[True])
    with pytest.raises(MemoryError, match="store_sensitivities=True"):
        OSEM(op, Poisson(b, gain=0.05), subsets=4, store_sensitivities=True).run(1)


@pytest.mark.parametrize("loss,subsets,opts", [
    ("poisson", 4, {}), ("poisson", None, {}), ("least_squares", 4, {}), ("least_squares", None, {}),
    ("poisson", 4, {"compact": False}), ("poisson", 4, {"data_storage": "bfloat16"})])
def test_osem_streamed_equals_resident(loss, subsets, opts):
    """x streamed from host memory batch by batch: the iterates and objectives of the GPU run, bitwise (from a
    positive start; from zero up to the rounding of the flat start level); compact subset arrays (the default) or
    full ones, float32 or bfloat16 data storage."""
    from diffractom import OSEM, LeastSquares, Poisson
    op, b, rng = _setup()
    assert len(op.batches) > 2
    make = (lambda: Poisson(b, gain=0.05)) if loss == "poisson" else (lambda: LeastSquares(b))
    x0 = rng.random(op.coeff_shape).astype(np.float32) + 0.1
    gpu = OSEM(op, make(), subsets=subsets, resident="all", **opts)
    x_gpu = gpu.run(4, x0=x0.copy(), diagnostics_interval=2)
    host = OSEM(op, make(), subsets=subsets, resident="none", **opts)
    x_host = host.run(4, x0=x0.copy(), diagnostics_interval=2)
    assert host.engine.memory_plan["streamed"] and not gpu.engine.memory_plan["streamed"]
    assert np.array_equal(x_host, x_gpu)
    assert [s.get("f") for s in host.engine.iter_stats] == [s.get("f") for s in gpu.engine.iter_stats]
    assert host.engine.final_f == gpu.engine.final_f
    z_gpu = OSEM(op, make(), subsets=subsets, resident="all", **opts).run(4)
    z_host = OSEM(op, make(), subsets=subsets, resident="none", **opts).run(4)
    np.testing.assert_allclose(z_host, z_gpu, rtol=1e-5, atol=1e-6 * np.abs(z_gpu).max())


def test_osem_memory_plan_auto(monkeypatch):
    """resident="auto" streams x when the coefficient arrays do not fit; MemoryError (before the run) when even the
    streamed run does not fit, or when resident="all" does not."""
    from diffractom import OSEM, Poisson
    op, b, _ = _setup()
    coef, data, batch = _sizes(op)
    pdata, part = _poisson_data(op)
    _free(monkeypatch, pdata + 3 * coef - 1)       # x, back-projection, one sensitivity: 1 byte short
    em = OSEM(op, Poisson(b, gain=0.05), subsets=4)
    if 15 * batch + part <= 3 * coef - 1:          # streaming: 12 staging + 3 work buffers of a batch, w / g rows
        x = em.run(2)
        assert em.engine.memory_plan["streamed"]
        assert np.isfinite(x).all()
    else:
        with pytest.raises(MemoryError):
            em.run(2)
    with pytest.raises(MemoryError, match="do not fit on the GPU"):
        OSEM(op, Poisson(b, gain=0.05), subsets=4, resident="all").run(1)
    _free(monkeypatch, data)
    with pytest.raises(MemoryError, match="even with x streamed"):
        OSEM(op, Poisson(b, gain=0.05), subsets=4).run(1)
