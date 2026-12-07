/* The geometry of diffractom's forward model, for the figures in the documentation.
   Same formulas as SinglePhaseForwardOperator and differentiable.reference.ReferenceModel; checked against the
   operator by docs/figures/verify_geometry.py + verify_geometry.test.js. Works in the browser (window.DTGeom)
   and in Node (module.exports). */
(function (root) {
  "use strict";
  const D2R = Math.PI / 180;

  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const add = (a, b, s = 1) => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const norm = (a) => { const n = Math.hypot(a[0], a[1], a[2]); return [a[0] / n, a[1] / n, a[2] / n]; };
  /* 3 x 3 matrices as flat arrays, row by row */
  const mv = (M, v) => [M[0] * v[0] + M[1] * v[1] + M[2] * v[2], M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
    M[6] * v[0] + M[7] * v[1] + M[8] * v[2]];
  const mm = (A, B) => { const R = new Array(9); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
    R[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j]; return R; };
  const tr = (M) => [M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]];

  /* rotation by angle a (radians) about the unit vector k (Rodrigues) */
  function rotAxis(k, a) {
    const c = Math.cos(a), s = Math.sin(a), t = 1 - c, [x, y, z] = k;
    return [t * x * x + c, t * x * y - s * z, t * x * z + s * y,
      t * x * y + s * z, t * y * y + c, t * y * z - s * x,
      t * x * z - s * y, t * y * z + s * x, t * z * z + c];
  }

  /* the unit scattering vector of azimuth eta in the lab frame (= the sample frame at omega = 0) */
  function scatteringDir(eta, theta, cfg) {
    const e = add(scale(cfg.d0, Math.cos(eta)), cfg.d90, Math.sin(eta));
    return add(scale(e, Math.cos(theta)), cfg.p0, -Math.sin(theta));
  }

  /* the diffracted beam direction: k_out = cos(2 theta) p0 + sin(2 theta) e(eta) */
  function diffractedDir(eta, theta, cfg) {
    const e = add(scale(cfg.d0, Math.cos(eta)), cfg.d90, Math.sin(eta));
    return add(scale(cfg.p0, Math.cos(2 * theta)), e, Math.sin(2 * theta));
  }

  /* the direction probed in the sample frame at rotation omega: v = R(omega)^T u */
  function probedDir(omega, eta, theta, cfg) {
    return mv(tr(rotAxis(cfg.k0, omega)), scatteringDir(eta, theta, cfg));
  }

  /* Centres of N equal bins over [a0, a1] (radians or degrees; a decreasing range gives decreasing centres) */
  function binCentres(a0, a1, N) {
    const d = (a1 - a0) / N, out = new Array(N);
    for (let i = 0; i < N; i++) out[i] = a0 + (i + 0.5) * d;
    return out;
  }

  /* Detector (translation) bin of pixel (ix, iy) at omega, as the projector computes it:
     t = p + sin(omega) (ix - (Nx - 1) / 2) - cos(omega) (iy - (Ny - 1) / 2), p = rotation_axis_position = (My - 1) / 2 - cor
     (translations = arange(My); cor: the axis's offset from the middle, the cor_offset of diffractom <= 0.3) */
  function pixelBin(ix, iy, omega, g) {
    return (g.My - 1) / 2 + Math.sin(omega) * (ix - (g.Nx - 1) / 2) - Math.cos(omega) * (iy - (g.Ny - 1) / 2) - g.cor;
  }

  /* The Gaussian kernel of the pole-figure entry for d = n . v (two terms: the pole and its antipode) */
  const CUT_DEFAULT = 8.0;       /* pf_cutoff_sigma = 4: exponent cut at 4^2 / 2 */
  function kernelG(d, sigma, cut = CUT_DEFAULT) {
    const s = 1 / (sigma * sigma), a = Math.abs(d);
    const e1 = (1 - a) * s, e2 = (1 + a) * s;
    return (e1 < cut ? Math.exp(-e1) : 0) + (e2 < cut ? Math.exp(-e2) : 0);
  }

  /* The distinct directions (one of each +- pair) of a cubic reflection family, as unit vectors */
  function cubicFamily(hkl) {
    const [a, b, c] = hkl, perms = [[a, b, c], [a, c, b], [b, a, c], [b, c, a], [c, a, b], [c, b, a]];
    const seen = new Map();
    for (const p of perms) for (const sx of [1, -1]) for (const sy of [1, -1]) for (const sz of [1, -1]) {
      const v = [sx * p[0], sy * p[1], sz * p[2]];
      let f = 1; for (const x of v) { if (x !== 0) { f = x > 0 ? 1 : -1; break; } }
      const w = scale(v, f), key = w.join(",");
      if (!seen.has(key)) seen.set(key, norm(w));
    }
    return Array.from(seen.values());
  }

  /* Pole-figure value of orientation U (crystal -> sample) in the probed direction v, up to the ring's constant */
  function pfValue(U, axes, v, sigma, cut) {
    let f = 0;
    for (const h of axes) f += kernelG(dot(mv(U, h), v), sigma, cut);
    return f;
  }

  const api = { D2R, dot, cross, add, scale, norm, mv, mm, tr, rotAxis, scatteringDir, diffractedDir, probedDir,
    binCentres, pixelBin, kernelG, cubicFamily, pfValue, CUT_DEFAULT };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.DTGeom = api;
})(typeof window !== "undefined" ? window : globalThis);
