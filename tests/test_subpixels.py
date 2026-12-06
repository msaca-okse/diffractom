"""Pixel integration of the radial profile (DetectorPixels sub-pixel samples): samples all at the pixel centre give the
point-sampled cells; with a profile about one pixel wide, 8 x 8 samples agree with a 32 x 32 reference where point
sampling does not, and the profile derivative uses the samples."""
import numpy as np


def _detector():
    from diffractom.experimental import DetectorPixels
    from diffractom.detector.geometry import DetectorGeometry
    geo = DetectorGeometry(0.1, 100 * 150e-6, 100 * 150e-6, rot1=0.01, rot2=-0.02, pixel1=150e-6, pixel2=150e-6,
                           shape=(200, 200), wavelength=0.35e-10)
    idx = np.arange(200 * 200)
    tt, eta = geo.angles(idx)
    use = np.abs(tt - 0.15) < 0.012
    idx = idx[use]
    tt, eta = tt[use], eta[use]
    ext = np.full(len(idx), 1.5e-3)
    return geo, DetectorPixels(tt, eta, np.ones(len(idx)), idx, (200, 200), ext, ext)


def _cells(pix, prof, n_eta=72):
    from diffractom.experimental import DetectorCells
    return DetectorCells(pix, prof, n_eta, np.deg2rad([0.0, 360.0]), cell_of_pixel=np.arange(pix.n_pixels) // 4,
                         fixed_cells=True)


def _dense(c):
    W = np.zeros((c.n_cells, c.n_seg))
    for k in range(c.n_cells):
        W[k, c.seg[c.ptr[k]:c.ptr[k + 1]]] += c.w64[c.ptr[k]:c.ptr[k + 1]]
    return W


def test_centre_samples_equal_point_model():
    from dataclasses import replace
    from diffractom.detector.profiles import PseudoVoigtProfiles
    geo, pix = _detector()
    prof = PseudoVoigtProfiles([0.15], W=(1e-3) ** 2, X=3e-4, cut=6.0, taper=1.0)
    rep = replace(pix, sub_two_theta=np.repeat(pix.two_theta[:, None], 4, 1),
                  sub_eta=np.repeat(pix.eta[:, None], 4, 1))
    np.testing.assert_allclose(_dense(_cells(rep, prof)), _dense(_cells(pix, prof)), rtol=1e-12, atol=1e-15)


def test_pixel_integration_converges_and_derivative():
    from diffractom.detector.profiles import PseudoVoigtProfiles
    geo, pix = _detector()
    prof = PseudoVoigtProfiles([0.15], W=(0.6e-3) ** 2, X=2e-4, cut=6.0, taper=1.0)    # FWHM ~ one pixel
    ref = _dense(_cells(pix.with_subpixels(geo, 32), prof))
    big = ref.sum(axis=1) > 0.05 * ref.sum(axis=1).max()

    def err(W):
        return np.sqrt(((W - ref)[big] ** 2).sum() / (ref[big] ** 2).sum())
    e_point = err(_dense(_cells(pix, prof)))
    e8 = err(_dense(_cells(pix.with_subpixels(geo, 8), prof)))
    assert e_point > 0.03 and e8 < 0.2 * e_point, (e_point, e8)
    # profile derivative with samples == central difference of rebuilt cells (cells away from the cut)
    px8 = pix.with_subpixels(geo, 8)
    c = _cells(px8, prof)
    h = 2e-9
    fd = (_dense(_cells(px8, prof.copy(W=prof.p["W"] + h))) - _dense(_cells(px8, prof.copy(W=prof.p["W"] - h)))) / (2 * h)
    d = np.zeros_like(fd)
    dv = c.profile_derivative("W")
    for k in range(c.n_cells):
        d[k, c.seg[c.ptr[k]:c.ptr[k + 1]]] += dv[c.ptr[k]:c.ptr[k + 1]]
    inner = np.abs(pix.two_theta.reshape(-1)[::1] - 0.15) < 3 * prof.fwhm(0)
    cells_inner = np.zeros(c.n_cells, bool)
    np.logical_or.at(cells_inner, np.arange(pix.n_pixels) // 4, inner)
    np.logical_and.at(cells_inner, np.arange(pix.n_pixels) // 4, inner)
    assert np.abs(d - fd)[cells_inner].max() <= 2e-3 * np.abs(fd)[cells_inner].max()
