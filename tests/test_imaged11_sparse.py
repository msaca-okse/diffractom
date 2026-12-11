"""EventBuilder.add_imaged11_scan (2026-12-11, CPU only): an ImageD11 sparse segmentation scan (layout of
ImageD11.sparseframe: nnz, row, col, intensity, the rotation motor; attrs shape0, shape1) read into pixel events,
the same as adding the dense frames."""
import numpy as np
import pytest


def test_imaged11_sparse_scan_reads_as_dense_frames(tmp_path):
    h5py = pytest.importorskip("h5py")
    from diffractom.experimental import DetectorPixels, EventList
    rng = np.random.default_rng(3)
    shape = (6, 50)
    n_frames = 9
    frames = (rng.poisson(0.3, (n_frames,) + shape) * (rng.random((n_frames,) + shape) < 0.3)).astype(np.uint16)
    frames[frames <= 1] = 0                                   # as segmented with cut = 1
    rot_deg = 10.0 + 2.0 * np.arange(n_frames)                # bins of 4 deg from 9 deg: 2 frames per bin
    nnz = (frames.reshape(n_frames, -1) > 0).sum(1)
    rr, cc = np.nonzero(frames.reshape(n_frames, -1))[1] // shape[1], np.nonzero(frames.reshape(n_frames, -1))[1] % shape[1]
    vals = frames.reshape(n_frames, -1)[frames.reshape(n_frames, -1) > 0]
    p = tmp_path / "sparse.h5"
    with h5py.File(p, "w") as f:
        g = f.create_group("1.1")
        g.attrs.update(nframes=n_frames, shape0=shape[0], shape1=shape[1])
        g["nnz"], g["row"], g["col"], g["intensity"] = nnz, rr.astype(np.uint16), cc.astype(np.uint16), vals
        g["measurement/rot_center"] = rot_deg
    n_pix = shape[0] * shape[1]
    ext = np.full(n_pix // 2, 1e-3)
    used = np.arange(0, n_pix, 2)                             # every second pixel is modelled
    pix = DetectorPixels(np.full(n_pix // 2, 0.1), np.zeros(n_pix // 2), np.ones(n_pix // 2), used, shape, ext, ext)
    edges = np.radians(9.0 + 4.0 * np.arange(4))              # 3 bins: frames 0-1, 2-3, 4-5; 6-8 outside
    b1, b2 = EventList.builder(pix, 3, 2), EventList.builder(pix, 3, 2)
    info = b1.add_imaged11_scan(p, "1.1", 1, edges)
    for fr in range(n_frames):
        i = int(np.searchsorted(edges, np.radians(rot_deg[fr]), side="right") - 1)
        if 0 <= i < 3:
            b2.add_dense(i, 1, frames[fr])
    e1, e2 = b1.finish(), b2.finish()
    assert info["frames"] == 6 and info["skipped"] == 3
    np.testing.assert_array_equal(e1.frame, e2.frame)
    np.testing.assert_array_equal(e1.cell, e2.cell)
    np.testing.assert_allclose(e1.count, e2.count)
    np.testing.assert_allclose(e1.exposure, e2.exposure)
