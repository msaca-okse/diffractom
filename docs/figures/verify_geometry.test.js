// node docs/figures/verify_geometry.test.js OUT.json : compares dt_geom.js with what the operator computed
const fs = require("fs"), path = require("path");
const G = require(path.join(__dirname, "..", "_static", "widgets", "dt_geom.js"));
const data = JSON.parse(fs.readFileSync(process.argv[2]));
const U = data.U, sigma = data.sigma; let bad = 0;
const HKL = [[1, 1, 1], [2, 0, 0]];
for (const c of data.cases) {
  const f = c.cfg, cfg = { k0: f.k_direction_0, p0: f.p_direction_0, d0: f.detector_direction_origin, d90: f.detector_direction_positive_90 };
  const om = G.binCentres(f.angle_range[0] * G.D2R, f.angle_range[1] * G.D2R, f.N_Omega);
  const eta = G.binCentres(f.eta_angle_range[0] * G.D2R, f.eta_angle_range[1] * G.D2R, f.N_eta);
  // detector position of the voxel
  // (the footprint of a pixel on integer bins does not keep the centroid exactly: up to ~0.13 bins, oscillating with omega)
  let maxd = 0, sum = 0, n = 0;
  c.centroid.forEach((v, i) => { if (v === null) return;
    const t = G.pixelBin(data.ix, data.iy, om[i], { Nx: f.Nx, Ny: f.Ny, My: f.My, cor: f.cor_offset });
    maxd = Math.max(maxd, Math.abs(t - v)); sum += t - v; n++; });
  const mean = sum / n;
  // pole figure: top entries of every ring, up to one constant per ring
  let line = `${c.name.padEnd(11)} bin error max ${maxd.toFixed(3)} mean ${mean.toExponential(1)}`;
  if (maxd > 0.2 || Math.abs(mean) > 0.01) bad++;
  c.pf.forEach((p, r) => {
    const axes = G.cubicFamily(HKL[r]), theta = c.two_theta[r] / 2;
    if (axes.length !== c.axes.length && r === 0) { /* axes of all rings are concatenated in the operator */ }
    const js = p.v.map((_, i) => G.pfValue(U, axes, G.probedDir(om[p.o[i]], eta[p.e[i]], theta, cfg), sigma));
    let sxy = 0, sxx = 0; js.forEach((x, i) => { sxy += x * p.v[i]; sxx += x * x; });
    const a = sxy / sxx; let e = 0, n = 0; js.forEach((x, i) => { e += (a * x - p.v[i]) ** 2; n += p.v[i] ** 2; });
    const rel = Math.sqrt(e / n); line += `   ring ${r}: PF rel err ${rel.toExponential(2)}`; if (rel > 0.01) bad++;
  });
  console.log(line);
}
console.log(bad ? `FAILED: ${bad}` : "ALL OK"); process.exit(bad ? 1 : 0);
