"""evaluation.null_model (2026-12-11): the texture-free reference model of the reports (density x one (eta, ring)
profile), fitted by EM on the GPU."""
import numpy as np

from test_subsets import _context, _operator


def test_null_model_recovers_a_texture_free_sample():
    """Data made by the null model itself (Poisson noise): the fit reaches the noise floor (deviance per point about
    0.5 or less) on held-out angles, and beats a flat profile."""
    from diffractom import Poisson
    from diffractom.evaluation import block_split, null_model, NullModel
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(0)
    d = (op.support_mask() * (0.5 + rng.random((op.Ny, op.Nx)))).astype(np.float64)
    p = 0.2 + rng.random(op.data_shape[2:])
    truth = NullModel(d, p, None, op.data_shape, None)
    from diffractom.operators.parallel_radon import ParallelRadon
    import pyopencl.array as clarray
    Rd = ParallelRadon(queue, (op.Nx, op.Ny), op.angles, op.My, image_width=op.image_width,
                       detector_width=float(op.My), detector_shift=op.cor_offset, angle_weights=1.0)
    img = np.zeros((op.Nx * op.Ny, 4), np.float32)
    img[:, 0] = d.ravel()
    sino = clarray.zeros(queue, (op.N_Omega, op.My, 4), np.float32)
    Rd.forward(clarray.to_device(queue, img), sino, 4)
    truth._sino = sino.get()[:, :, 0].astype(np.float64)
    G = 0.5
    bg = 0.3
    mu = truth.prediction() + bg
    b = (rng.poisson(mu / G) * G).astype(np.float32)
    rows = block_split(op.N_Omega)
    loss = Poisson(b, gain=G, background=bg, rows=rows)
    m = null_model(op, loss, n_iter=60)
    held = loss(m.prediction(), rows=~rows, per_point=True)
    ideal = loss(truth.prediction(), rows=~rows, per_point=True)
    assert held < 1.05 * ideal, (held, ideal)
    flat = NullModel(m.density, np.full(op.data_shape[2:], m.profile.mean()), m._sino, op.data_shape, None)
    assert held < 0.9 * loss(flat.prediction(), rows=~rows, per_point=True)
