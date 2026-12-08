"""ParallelRadon alone: the forward projection against a float64 NumPy reference (trapezoid and hat, pixels smaller and
larger than the bins), every kernel mode bitwise equal, the adjoint, the shared timing of tiled="auto", and where a
non-finite pixel goes."""
import numpy as np
import pytest

GEOMS = {  # name: (Nx, Ny, R, angle range, Ns, image width, detector width, shift)
    "rect": (24, 31, 17, 2 * np.pi, 40, 31.0, 40.0, 0.6),
    "bigpix": (20, 20, 13, np.pi, 45, 20.0, 22.5, -0.3),     # pixels larger than the bins: 3 taps
    "smallpix": (40, 40, 11, np.pi, 22, 20.0, 22.0, 0.2),    # bins larger than the pixels
}


def _setup(name, kernel="trapezoid", **kw):
    import pyopencl as cl
    from conftest import cl_context
    from diffractom.operators.parallel_radon import ParallelRadon
    ctx, queue = cl_context()
    Nx, Ny, R, ar, Ns, iw, dw, sh = GEOMS[name]
    angles = (np.arange(R) + 0.5) * ar / R + 0.05
    pr = ParallelRadon(queue, (Nx, Ny), angles, Ns, image_width=iw, detector_width=dw, detector_shift=sh,
                       kernel=kernel, **kw)
    assert isinstance(queue, cl.CommandQueue)
    return queue, pr


def _reference(pr, img, kernel, pad=0.0):
    """sino (R, Ns, K) in float64 from the float32 geometry of pr (footprints pad bins wider on each side)."""
    geo = pr.geo_gpu.get().astype(np.float64)
    x = np.arange(pr.Nx, dtype=np.float64)
    y = np.arange(pr.Ny, dtype=np.float64)
    out = np.zeros((pr.R, pr.Ns, img.shape[1]))
    s = np.arange(pr.Ns, dtype=np.float64)
    for a in range(pr.R):
        X, Y, T0 = geo[a, :3]
        t = (X * x[None, :] + Y * y[:, None] + T0).ravel()           # pixel p = x + Nx * y
        d = t[None, :] - s[:, None]
        if kernel == "trapezoid":
            A = max(abs(X), abs(Y))
            w = np.clip((1 + A) / 2 + pad - np.abs(d), 0, min(1.0, A)) / A
        else:
            w = np.maximum(1 - np.abs(d), 0)
        out[a] = w @ img.astype(np.float64)
    return float(pr.scale) * out


@pytest.mark.parametrize("name,kernel", [("rect", "trapezoid"), ("bigpix", "trapezoid"), ("smallpix", "trapezoid"),
                                         ("rect", "hat"), ("smallpix", "hat")])
def test_forward_reference_and_modes(name, kernel):
    import pyopencl.array as cla
    queue, pr = _setup(name, kernel, tiled=False)
    K = 12
    rng = np.random.default_rng(3)
    img = (2 * rng.random((pr.Nx * pr.Ny, K)) - 1).astype(np.float32)
    ref = _reference(pr, img, kernel)
    img_g = cla.to_device(queue, img)
    sino_in = cla.to_device(queue, (2 * rng.random((pr.R, pr.Ns, K)) - 1).astype(np.float32))
    outs = []
    for kw in ({"tiled": False}, {"tiled": False, "channels_per_launch": 4}, {"tiled": True}, {"tiled": "auto"},
               {"tiled": False, "bins_per_item": 1}, {"tiled": False, "bins_per_item": 5}):
        _, p = _setup(name, kernel, **kw)
        sino = cla.zeros(queue, (pr.R, pr.Ns, K), np.float32)
        back = cla.zeros(queue, (pr.Nx * pr.Ny, K), np.float32)
        p.forward(img_g, sino, K)
        p.backward(sino_in, back, K)
        outs.append((sino.get(), back.get()))
    f0, b0 = outs[0]
    assert np.abs(f0 - ref).max() <= 1e-5 * np.abs(ref).max()
    for f, b in outs[1:]:                     # every kernel, slice and strip width: bitwise the same
        assert np.array_equal(f.view(np.uint32), f0.view(np.uint32))
        assert np.array_equal(b.view(np.uint32), b0.view(np.uint32))
    # backward = transpose of the forward, weighted by angle weight / scale
    y = sino_in.get().astype(np.float64)
    lhs = np.sum(ref * y * (pr.angle_weights[:, None, None] / float(pr.scale)))
    assert abs(lhs - np.sum(img.astype(np.float64) * b0)) <= 1e-5 * np.abs(img).sum() * np.abs(b0).max()


def test_auto_timing_shared():
    """tiled="auto" times each direction at its first call; an instance built with tiled=<modes of another> shares
    the choice (and the timing of a direction neither has run yet)."""
    import pyopencl.array as cla
    from diffractom.operators.parallel_radon import ParallelRadon
    queue, p1 = _setup("rect")
    assert p1.modes == {"forward": None, "backward": None}
    p2 = ParallelRadon(queue, (p1.Nx, p1.Ny), p1.angles[::2], p1.Ns, image_width=31.0, detector_width=40.0,
                       tiled=p1.modes)
    K = 8
    img = cla.to_device(queue, np.ones((p1.Nx * p1.Ny, K), np.float32))
    sino = cla.zeros(queue, (p1.R, p1.Ns, K), np.float32)
    p1.forward(img, sino, K)
    assert p1.modes["forward"] is not None and p1.modes["backward"] is None
    assert p2.modes is p1.modes
    back = cla.zeros(queue, (p1.Nx * p1.Ny, K), np.float32)
    p2.backward(cla.zeros(queue, (p2.R, p2.Ns, K), np.float32) + 1, back, K)
    assert p1.modes["backward"] is not None
    assert any(k[0] == "forward" for k in p1.tune_times) and any(k[0] == "backward" for k in p2.tune_times)


def test_nonfinite_pixel_reaches_its_bins_only():
    """A NaN pixel makes NaN exactly the bins its footprint touches (zero weights are skipped, not multiplied)."""
    import pyopencl.array as cla
    queue, pr = _setup("rect", tiled=False)
    K = 4
    img = np.zeros((pr.Nx * pr.Ny, K), np.float32)
    p = 7 + pr.Nx * 11
    one = img.copy()
    one[p, 0] = 1.0
    inside = _reference(pr, one, "trapezoid", pad=-1e-4)[..., 0] != 0
    outside = _reference(pr, one, "trapezoid", pad=1e-4)[..., 0] == 0
    clear = inside | outside                       # bins not at the edge of the footprint (float32 rounding)
    img[p, 0] = np.nan
    for tiled in (False, True):
        _, q = _setup("rect", tiled=tiled)
        sino = cla.zeros(queue, (pr.R, pr.Ns, K), np.float32)
        q.forward(cla.to_device(queue, img), sino, K)
        f = sino.get()
        assert np.array_equal(np.isnan(f[..., 0])[clear], inside[clear])
        assert np.all(f[..., 1:] == 0)
