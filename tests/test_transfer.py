"""Staged host <-> device copies (utils.transfer) and the overlapped streamed power iteration give the same bytes and
the same estimate as the plain versions (GPU)."""
import numpy as np
import pytest


def test_staged_copies_round_trip(monkeypatch):
    from conftest import cl_context
    import pyopencl.array as clarray
    from diffractom.utils import transfer
    ctx, queue = cl_context()
    monkeypatch.setattr(transfer, "MIN_BYTES", 1 << 12)
    monkeypatch.setattr(transfer, "CHUNK_BYTES", 3 << 12)   # several chunks, the last one partial
    rng = np.random.default_rng(0)
    h = rng.standard_normal((7, 33, 101)).astype(np.float32)
    d = transfer.to_device(queue, h)
    assert np.array_equal(d.get(), h)
    assert np.array_equal(transfer.to_host(d), h)
    out = np.zeros_like(h)
    assert transfer.to_host(d, out=out) is out and np.array_equal(out, h)
    view = d[2:]                                             # a view with an offset
    assert np.array_equal(transfer.to_host(view), h[2:])
    transfer.set_device(view, -h[2:])
    assert np.array_equal(d.get()[2:], -h[2:]) and np.array_equal(d.get()[:2], h[:2])
    transfer.set_device(d, h)                                # (the checks below expect h again)
    assert np.array_equal(d.get(), h)
    small = clarray.to_device(queue, h[0, 0])                # below MIN_BYTES: the plain copy
    assert np.array_equal(transfer.to_host(small), h[0, 0])
    st = transfer._staging(queue)                            # staging busy (another thread): the plain copy
    try:
        assert np.array_equal(transfer.to_host(d), h)
    finally:
        st.lock.release()
    transfer.release_staging(ctx)
    assert np.array_equal(transfer.to_host(d), h)            # allocated again


def _reference_power(op, niter, seed=0, eps=1e-30):
    """estimate_L_power_streamed as it was (diffractom 0.4.0): random start one column at a time, the host work
    between the passes."""
    from diffractom.optimization import streaming as s
    st = s.streamer_for(op)
    x = np.empty(op.Nx * op.Ny * op.K, np.float32)
    z = np.empty_like(x)
    x3 = x.reshape(op.K, op.Ny, op.Nx)
    for ix in range(op.Nx):
        x3[:, :, ix] = np.random.default_rng([seed, ix]).standard_normal((op.Ny, op.K)).astype(np.float32).T
    s._scale(x, np.float32(1.0 / (np.sqrt(s._dot(x, x, pool=st.pool)) + eps)), st.pool)
    import pyopencl.array as clarray
    Ax = clarray.empty(op.queue, (op.N_Omega, op.My, op.N_seg), np.float32)
    L = 0.0
    for _ in range(niter):
        st.forward(x, Ax)
        st.adjoint_to_host(Ax, z)
        st.finish()
        L = s._dot(x, z, pool=st.pool) / (s._dot(x, x, pool=st.pool) + eps)
        znorm = float(np.sqrt(s._dot(z, z, pool=st.pool))) + eps
        s._scale(z, np.float32(1.0 / znorm), st.pool)
        x, z = z, x
    return L


def test_power_iteration_same_estimate(monkeypatch):
    from conftest import cl_context
    from diffractom import Material, OrientationSet, SinglePhaseForwardOperator
    from diffractom.optimization import streaming
    ctx, queue = cl_context()
    cfg = {"Nx": 12, "Ny": 12, "translations": np.arange(13), "rotation_angles": np.deg2rad((np.arange(8) + 0.5) * 22.5),
           "rotation_motion": "continuous", "eta_angles": np.deg2rad((np.arange(12) + 0.5) * 30),
           "eta_0_direction": [0, -1, 0]}
    mat = Material.from_lattice_parameters(a=4.05, crystal_system="cubic", wavelength_A=0.35,
                                           hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))
    np.random.seed(5)
    grid = OrientationSet.random_fundamental_zone(30, "cubic", np.deg2rad(6.0))
    op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, max_gb=8e-6, normalized=True,
                                    pf_mode="sparse", ctx=ctx, queue=queue)
    assert len(op.batches) > 2
    monkeypatch.setattr(streaming, "_DOT_CHUNK", 1000)       # chunks across the batch boundaries
    ref = _reference_power(op, 5)
    new = streaming.estimate_L_power_streamed(op, niter=5, seed=0)
    assert new == ref
