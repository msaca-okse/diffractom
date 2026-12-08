"""Parallel-beam Radon transform on the GPU, vectorised over many channels (orientations)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray


def _round_up(n: int, m: int) -> int:
    return (n + m - 1) // m * m


class ParallelRadon:
    """
    Parallel-beam Radon transform of a stack of images that share one geometry.

    Built for the texture-tomography operators, where every orientation of the
    basis is a channel. The channel axis is the fastest axis of the images and
    sinograms, and each work item handles 4 channels, so the ray geometry is
    shared and all memory accesses are contiguous.

    Discretisation (pixel-centred image, detector bins of width delta_s):
    pixel (x, y) projects at angle theta_a to detector coordinate
    ``t = X_a x + Y_a y + T0_a`` (in bins) and contributes to bin s with the weight
    ``K(t - s)`` of the kernel (see ``kernel``). The forward projection is scaled by
    ``delta_x**2 / delta_s``; the backward projection is the transpose weighted by
    the angle weights, i.e. the adjoint up to ``w_a delta_s / delta_x**2``.
    With ``kernel="hat"`` this is the discretisation of gratopy's parallel-beam transform
    (K. Bredies and R. Huber), with the same parameters.

    Channel-fastest arrays ("_k" below) are flat float32 arrays: images
    (Nx*Ny, Kstride) with pixel index x + Nx*y, sinograms (R, n_detectors, Kstride),
    both C-order. Kstride must be a multiple of 4.

    Parameters
    ----------
    queue : pyopencl.CommandQueue
    img_shape : (Nx, Ny)
    angles : (R,) array, radians
    n_detectors : int
    image_width, detector_width : float
        Physical widths of the image and the detector line.
    detector_shift : float
        Physical shift of the detector along the detector line (centre-of-rotation offset).
    angle_weights : (R,) array or float, optional
        Weights of the backward projection, e.g. the angular width of each projection.
        Default: pi / R, i.e. R evenly spaced angles covering 180 degrees.
    bins_per_item : int, optional
        Detector bins computed per work item in the forward projection (the same projections for any
        value). Default: 4 for images of 200 x 200 pixels or more, 3 below.
    kernel : {"trapezoid", "hat"}
        How a pixel is spread over the detector bins.
        "trapezoid" (default): the footprint of the pixel, a box as wide as the spacing A of neighbouring pixel
        centres on the detector (A = max(|cos|, |sin|) delta_x / delta_s bins), averaged over the bin
        (distance-driven projection): ``K(d) = clip((1 + A) / 2 - |d|, 0, min(1, A)) / A``. Every bin gets the same
        total weight from a row of pixels at every angle. Pixels may be smaller or larger than the detector bins:
        for A <= 1 a pixel touches the two nearest bins, for larger pixels ceil(1 + A) bins.
        "hat": linear interpolation between the two bins nearest to the projected pixel centre, the discretisation
        above and gratopy's (diffractom's default until 0.2.0; identical to the trapezoid at 0 and 90 degrees when
        delta_x = delta_s). Its total weight per bin is constant only for A = 1 / integer: for delta_x = delta_s the
        projection of a smooth image is modulated from bin to bin by 6.7 % (rms) at exactly 45 degrees (a few
        percent within +-1.5 degrees of it for compact features), 1.3 % at 26.6 and 63.4, 0.9 % at 33.7 and 56.3
        degrees, and a reconstruction gets a diagonal cross-hatch pattern. It needs delta_x <= delta_s (larger
        pixels would leave bins empty).
    tiled : "auto", bool or dict
        The tiled kernels stage what a work-group shares in local memory (the image rows of a block
        of angles and bins in the forward projection, the sinogram bins of a pixel tile in the
        backward one) instead of reading it from the caches about twice per angle; the plain kernels
        do not. Both give bitwise the same results; which is faster depends on the GPU, the grid and
        the angles. "auto" (default): the forward and the backward projection each use the fastest of
        the tiled kernel (all channels at once) and the plain one in slices of 128 or 256 channels or
        all at once, timed at the first call of each direction on that call's arrays (``modes``,
        times in ``tune_times``). True / False: the tiled / plain kernels for both. A dict ``modes``
        of another instance: shared with it (a direction neither has timed yet is timed at the first
        call on either; e.g. for subsets of the same angles).
        Measured (500 angles over 360 degrees, 512 channels, ms): forward tiled / plain-128 on an
        A100 at 64, 115, 200, 400 pixels 5.9/2.1, 9.8/6.3, 27.7/19.0, 124/138, on a V100 6.0/2.9,
        17.5/9.3, 50/52, 225/268; backward tiled / plain on the A100 at 115 and 400 pixels
        7.9/5.5, 87/129. For every 8th angle (a subset of 63) the plain forward is 1.8-3.4x faster
        than the tiled one at 400 pixels (the tiled kernel's angle blocks then span 90 degrees).
        The tiled kernels were tuned on an A40 (with the hat kernel), where they were the faster
        ones at 120 pixels too.
    channels_per_launch : int, optional
        The projections run in slices of this many channels (a multiple of 4). Default: all at
        once with the tiled kernels, 128 with the plain kernels (tiled=False; a work-group spans 128
        channels, smaller slices leave lanes idle). One launch over all channels is up to 3.5x faster
        on small grids (99 x 99, 22 angles, 544 channels) and up to 3.5x slower on large ones (400 x
        400, 360 angles, 512 channels; L40S). Given, it applies to both kernels (and "auto" only
        chooses between them).
    """

    def __init__(self, queue, img_shape, angles, n_detectors, image_width, detector_width,
                 detector_shift=0.0, angle_weights=None, bins_per_item=None, channels_per_launch=None,
                 tiled="auto", kernel="trapezoid"):
        self.queue = queue
        self.Nx, self.Ny = (int(n) for n in img_shape)
        self.Ns = int(n_detectors)
        angles = np.asarray(angles, dtype=np.float64)
        self.R = len(angles)
        self.angles = angles

        if angle_weights is None:
            angle_weights = np.pi / self.R
        self.angle_weights = np.broadcast_to(np.asarray(angle_weights, dtype=np.float64), (self.R,)).copy()

        n_max = max(self.Nx, self.Ny)
        delta_x = image_width / float(n_max)
        delta_s = float(detector_width) / self.Ns
        rho = delta_s / delta_x                         # detector bin width in pixels
        X = np.cos(angles - 0.5 * np.pi) / rho
        Y = np.sin(angles - 0.5 * np.pi) / rho
        T0 = (self.Ns - 1) / 2.0 - X * (self.Nx - 1) / 2.0 - Y * (self.Ny - 1) / 2.0 - detector_shift / delta_s
        self.scale = np.float32(delta_x * delta_x / delta_s)

        if kernel not in ("hat", "trapezoid"):
            raise ValueError(f"kernel must be 'hat' or 'trapezoid', not {kernel!r}")
        a_max = float(np.maximum(np.abs(X), np.abs(Y)).max())       # largest spacing of pixel centres, in bins
        if kernel == "hat" and a_max > 1.0 + 1e-6:
            raise ValueError("kernel='hat' needs pixels no larger than the detector bins (delta_x <= delta_s); "
                             "use kernel='trapezoid'")
        self.kernel = kernel
        self.n_taps = max(2, int(np.ceil(1.0 + a_max - 1e-6)))      # bins a pixel touches (trapezoid)
        geo = np.stack([X, Y, T0, self.angle_weights], axis=1).astype(np.float32)
        self.geo_gpu = clarray.to_device(queue, np.ascontiguousarray(geo))

        if bins_per_item is None:   # interleaved A/B, V100 + A100: 4 is 10-20 % faster at 400 x 400, 3 at 99 x 99
            bins_per_item = 4 if self.Nx * self.Ny >= 200 * 200 else 3
        self.bins_per_item = int(bins_per_item)
        if channels_per_launch is not None and (channels_per_launch % 4 or channels_per_launch <= 0):
            raise ValueError("channels_per_launch must be a positive multiple of 4")
        self.channels_per_launch = channels_per_launch
        plain_cpl = channels_per_launch or 128
        self.tune_times = None
        if isinstance(tiled, dict):
            # shared with the instance it came from: a direction neither has timed yet is timed (once, for both) at
            # the first call of that direction on either
            for d in ("forward", "backward"):
                if tiled[d] is not None:
                    tiled[d] = (bool(tiled[d][0]), int(tiled[d][1]))
            self.modes = tiled
        elif tiled == "auto":
            self.modes = {"forward": None, "backward": None}   # timed at the first call of each direction
        elif tiled in (True, False):
            m = (True, channels_per_launch or 1 << 30) if tiled else (False, plain_cpl)
            self.modes = {"forward": m, "backward": m}
        else:
            raise ValueError(f"tiled must be 'auto', True, False or a modes dict, not {tiled!r}")
        self._use_tiled = any(m is None or m[0] for m in (self.modes["forward"], self.modes["backward"]))
        src = Path(__file__).with_name("radon_kernels.cl").read_text()
        options = [f"-DNB={self.bins_per_item}"]
        if kernel == "trapezoid":
            options += ["-DTRAPEZOID", f"-DNTAP={self.n_taps}"]
        if self._use_tiled:
            if self.FCQ * self.FSB * self.FAB > queue.device.max_work_group_size:
                self.FAB = max(1, queue.device.max_work_group_size // (self.FCQ * self.FSB))
            options += self._tiling(geo, queue.device, a_max)
        self.prg = cl.Program(queue.context, src).build(options=options)
        self._fwd = self.prg.radon_forward_k
        self._bwd = self.prg.radon_backward_k
        if self._use_tiled:
            self._fwd_t = self.prg.radon_forward_tiled
            self._bwd_t = self.prg.radon_backward_tiled
        self._gather = self.prg.gather_channels_k_fastest
        self._scatter = self.prg.scatter_channels_k_fastest

    # work-group shapes of the tiled kernels: forward (channel quads, strips, angles), backward
    # (channel quads, 8 x 8 pixels). Forward measured on an A40 (360 angles, us per channel at
    # 120 / 400 / 800 pixels): (4, 8, 16) 10.4 / 133 / 639, (8, 8, 8) 10.7 / 141 / 645,
    # (4, 8, 8) 10.9 / 164 / 787, (2, 16, 8) 14.6 / 241 / 922; plain kernel 14.2 / 228 / 2156.
    FCQ, FSB, FAB = 4, 8, 16
    BCQ, BAB, BT = 4, 16, 8

    def _tiling(self, geo, device, a_max=1.0):
        """Compile-time constants of the tiled kernels, from the geometry: the angle blocks of the
        forward projection (consecutive angles with the same row axis), the width W of the image
        segment a forward work-group needs per row (computed for every block, bin group and row,
        plus a margin; a pixel outside is read from global memory, so this only affects speed),
        the rows per local tile, and the sinogram bins of a backward pixel tile."""
        X, Y, T0 = (geo[:, i].astype(np.float32) for i in range(3))
        rows_are_y = np.abs(X) >= np.abs(Y)
        blocks = []
        a = 0
        while a < self.R:
            b = a
            while b < self.R and b - a < self.FAB and rows_are_y[b] == rows_are_y[a]:
                b += 1
            blocks.append((a, b - a))
            a = b
        self.blocks_gpu = clarray.to_device(self.queue, np.asarray(blocks, dtype=np.int32))
        self.n_blocks = len(blocks)

        NB = self.bins_per_item
        W = 1
        S0 = np.arange(0, self.Ns, self.FSB * NB, dtype=np.float64)[:, None]   # first bin of each group
        S1 = S0 + self.FSB * NB
        for a0, na in blocks:
            ry = rows_are_y[a0]
            A = np.where(ry, X, Y)[a0:a0 + na].astype(np.float64)
            B = np.where(ry, Y, X)[a0:a0 + na].astype(np.float64)
            Nu, Nv = (self.Nx, self.Ny) if ry else (self.Ny, self.Nx)
            v = np.arange(Nv, dtype=np.float64)
            c = B[:, None] * v[None, :] + T0[a0:a0 + na, None]                  # (angles, rows)
            hw = (0.5 * (1.0 + np.abs(A)) if self.kernel == "trapezoid" else np.ones_like(A))[None, :, None]   # half width
            e1 = (S0[:, :, None, None] - hw - c[None]) / A[None, :, None]        # (groups, 1, angles, rows)
            e2 = (S1[:, :, None, None] - 1 + hw - c[None]) / A[None, :, None]
            lo = np.clip(np.floor(np.minimum(e1, e2)), 0, Nu - 1).min(axis=(1, 2))   # (groups, rows)
            hi = np.clip(np.ceil(np.maximum(e1, e2)), 0, Nu - 1).max(axis=(1, 2))
            W = max(W, int((hi - lo).max()) + 4)
        budget = min(40 * 1024, device.local_mem_size - 2048)
        per_row = W * self.FCQ * 16
        self.FVR = max(1, min(8, budget // per_row))
        if self.FVR * per_row > budget:                  # very wide segments: fewer pixels in local memory
            W = budget // (self.FCQ * 16)
        self.W = int(W)
        span = np.max((self.BT - 1) * (np.abs(X.astype(np.float64)) + np.abs(Y.astype(np.float64))))
        hw_max = 0.5 * (1.0 + a_max) if self.kernel == "trapezoid" else 1.0
        self.BLMAX = int(np.ceil(span + 2.0 * hw_max)) + 2
        per_angle = self.BLMAX * self.BCQ * 16
        self.BAB = max(1, min(self.BAB, budget // per_angle))   # fewer angles per tile for narrow bins
        if self.BAB * per_angle > budget:                      # (bins beyond BLMAX: from global memory)
            self.BLMAX = budget // (self.BCQ * 16)
        return [f"-DFCQ={self.FCQ}", f"-DFSB={self.FSB}", f"-DFAB={self.FAB}", f"-DFVR={self.FVR}",
                f"-DBCQ={self.BCQ}", f"-DBAB={self.BAB}", f"-DBLMAX={self.BLMAX}"]

    def gather(self, coeffs, img_k, k0, Kb, Kstride, n_channels=None):
        """img_k[p, k] = coeffs[k0 + k, p] for k < Kb (p: flat pixel index), 0 for Kb <= k < Kstride (or only up to
        n_channels rounded up to 32, when given: the channels the projections will use).

        coeffs : (Ktot, Ny, Nx), C order: coeffs[k] is an image, pixel p = x + Nx * y.
        """
        Npix = self.Nx * self.Ny
        gsize = (_round_up(Npix, 32), _round_up(Kstride if n_channels is None else n_channels, 32) // 32 * 8)
        self._gather(self.queue, gsize, (32, 8), coeffs.data, img_k.data,
                     np.int32(Npix), np.int32(k0), np.int32(Kb), np.int32(Kstride))

    def scatter(self, img_k, coeffs, k0, Kb, Kstride, n_channels=None):
        """coeffs[k0 + k, p] = img_k[p, k] for k < Kb (the inverse of gather)."""
        Npix = self.Nx * self.Ny
        gsize = (_round_up(Npix, 32), _round_up(Kstride if n_channels is None else n_channels, 32) // 32 * 8)
        self._scatter(self.queue, gsize, (32, 8), img_k.data, coeffs.data,
                      np.int32(Npix), np.int32(k0), np.int32(Kb), np.int32(Kstride))

    def _candidates(self, nch):
        """The (tiled, channels per launch) modes tiled="auto" times for a call over nch channels: the tiled kernels
        over all channels at once, the plain kernels in slices of 128 or 256 channels or all at once (or both in
        slices of channels_per_launch, when given)."""
        cpl = self.channels_per_launch
        if cpl:
            return [(True, cpl), (False, cpl)]
        return [(True, 1 << 30)] + [(False, c) for c in (128, 256) if c < nch] + [(False, 1 << 30)]

    def _tune(self, d, run, nch):
        """Time the candidate modes of direction d on the arrays of this call (run(mode) launches the projection;
        every mode gives bitwise the same output, so the output is right after any successful run), best of 3 (of 1
        above 0.1 s per call), and keep the fastest in self.modes[d]."""
        q = self.queue
        q.finish()
        times = self.tune_times if self.tune_times is not None else {}
        best, tb, ok = None, np.inf, False
        for c in self._candidates(nch):
            try:
                t0 = time.perf_counter()
                run(c)                      # first run of this mode: not timed unless slow
                q.finish()
                tc = time.perf_counter() - t0
                if tc < 0.1:
                    tc = np.inf
                    for _ in range(3):
                        t0 = time.perf_counter()
                        run(c)
                        q.finish()
                        tc = min(tc, time.perf_counter() - t0)
                ok = True
            except cl.Error:     # e.g. OUT_OF_RESOURCES for the work-group of a tiled kernel
                tc, ok = np.inf, False
            times[(d, nch) + c] = tc
            if tc < tb:
                best, tb = c, tc
        self.modes[d] = best if best is not None else (False, 128)
        self.tune_times = times
        if not ok:                   # the last candidate failed: the output of the chosen one
            run(self.modes[d])

    def forward(self, img_k, sino_k, Kstride, n_channels=None):
        """sino_k (R, Ns, Kstride) = forward projection of img_k (Nx*Ny, Kstride): of its first n_channels channels
        (a multiple of 4; default all), the others are left as they are. Channels are independent: the projections
        of the computed ones do not depend on n_channels."""
        assert Kstride % 4 == 0, "Kstride must be a multiple of 4"
        nch = self._n_channels(Kstride, n_channels)
        run = lambda mode: self._forward(mode, img_k, sino_k, Kstride, nch)  # noqa: E731
        if self.modes["forward"] is None:
            self._tune("forward", run, nch)
        else:
            run(self.modes["forward"])

    def _forward(self, mode, img_k, sino_k, Kstride, nch):
        n_strips = -(-self.Ns // self.bins_per_item)
        tiled, cpl = mode
        if tiled:
            for k4, n4 in self._slices(nch, cpl):
                gsize = (_round_up(n4, self.FCQ), _round_up(n_strips, self.FSB), self.n_blocks * self.FAB)
                self._fwd_t(self.queue, gsize, (self.FCQ, self.FSB, self.FAB), img_k.data, sino_k.data,
                            self.geo_gpu.data, self.blocks_gpu.data, np.int32(self.Nx), np.int32(self.Ny),
                            np.int32(self.Ns), np.int32(self.R), np.int32(Kstride // 4), np.int32(k4),
                            np.int32(n4), self.scale, np.int32(self.W),
                            cl.LocalMemory(self.FVR * self.W * self.FCQ * 16), cl.LocalMemory(4 * self.FVR))
            return
        for k4, n4 in self._slices(nch, cpl):
            gsize = (_round_up(n4, 32), _round_up(n_strips, 4), self.R)
            self._fwd(self.queue, gsize, (32, 4, 1), img_k.data, sino_k.data, self.geo_gpu.data,
                      np.int32(self.Nx), np.int32(self.Ny), np.int32(self.Ns), np.int32(self.R),
                      np.int32(Kstride // 4), np.int32(k4), np.int32(n4), self.scale)

    def backward(self, sino_k, img_k, Kstride, n_channels=None):
        """img_k (Nx*Ny, Kstride) = backward projection of sino_k (R, Ns, Kstride), of its first n_channels channels
        (as forward)."""
        assert Kstride % 4 == 0, "Kstride must be a multiple of 4"
        nch = self._n_channels(Kstride, n_channels)
        run = lambda mode: self._backward(mode, sino_k, img_k, Kstride, nch)  # noqa: E731
        if self.modes["backward"] is None:
            self._tune("backward", run, nch)
        else:
            run(self.modes["backward"])

    def _backward(self, mode, sino_k, img_k, Kstride, nch):
        tiled, cpl = mode
        if tiled:
            for k4, n4 in self._slices(nch, cpl):
                gsize = (_round_up(n4, self.BCQ), _round_up(self.Nx, self.BT), _round_up(self.Ny, self.BT))
                self._bwd_t(self.queue, gsize, (self.BCQ, self.BT, self.BT), sino_k.data, img_k.data,
                            self.geo_gpu.data, np.int32(self.Nx), np.int32(self.Ny), np.int32(self.Ns),
                            np.int32(self.R), np.int32(Kstride // 4), np.int32(k4), np.int32(n4))
            return
        for k4, n4 in self._slices(nch, cpl):
            gsize = (_round_up(n4, 32), _round_up(self.Nx, 4), self.Ny)
            self._bwd(self.queue, gsize, (32, 4, 1), sino_k.data, img_k.data, self.geo_gpu.data,
                      np.int32(self.Nx), np.int32(self.Ny), np.int32(self.Ns), np.int32(self.R),
                      np.int32(Kstride // 4), np.int32(k4), np.int32(n4))

    def backward_list(self, sino_k, out, pix, rows, n_rows, Kstride, Kb):
        """out (Kb, npix) = the backward projection of sino_k (R, Ns, Kstride) at the pixels pix (int32 device array,
        p = x + Nx*y) over the projection angles rows (int32 device array, ascending, n_rows of them): the values of
        backward() of the sinogram with the other angles' rows set to zero, at these pixels, bitwise."""
        assert Kstride % 4 == 0, "Kstride must be a multiple of 4"
        if getattr(self, "_bwd_l", None) is None:
            self._bwd_l = cl.Kernel(self.prg, "radon_backward_list")
        npix = int(pix.size)
        K4 = Kstride // 4
        self._bwd_l(self.queue, (_round_up(K4, 32), npix), (32, 1), sino_k.data, out.data, self.geo_gpu.data, pix.data,
                    rows.data, np.int32(n_rows), np.int32(self.Nx), np.int32(self.Ns), np.int32(K4), np.int32(Kb),
                    np.int32(npix))

    @staticmethod
    def _n_channels(Kstride, n_channels):
        if n_channels is None:
            return Kstride
        if n_channels % 4 or not 0 < n_channels <= Kstride:
            raise ValueError(f"n_channels must be a positive multiple of 4 up to Kstride = {Kstride}, not {n_channels}")
        return int(n_channels)

    def _slices(self, Kstride, cpl):
        """(first, count) of the channel slices of cpl channels, in float4 units."""
        K4, c4 = Kstride // 4, min(cpl, Kstride) // 4
        return [(k4, min(c4, K4 - k4)) for k4 in range(0, K4, c4)]
