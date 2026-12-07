/* Interactive figure: the scan geometry and its conventions. A voxel of the coefficient array, where it is in the lab
   at every rotation and translation, and where it appears in the data array. Formulas in dt_geom.js (checked against the
   operator). data-mode="scan": only the rotation and the translation; data-mode="full": all conventions. */
(function () {
  "use strict";
  const G = window.DTGeom, V = window.DTViz, D2R = G.D2R;
  const N = 31, MY = 41, NOM = 180, TH_SHOW = 0.5 * Math.atan(0.68 * 28 / 62);      /* theta is exaggerated in the drawing only; the ring fits the detector */
  const CX = (N - 1) / 2, L = 62, DET = 31;
  const RANGES = { "0-180": [0, 180], "0-360": [0, 360], "180-0": [180, 0] };
  /* the rotation_angles of each range (bin centers), as printed in the cfg */
  const ANGLES_PY = { "0-180": `np.deg2rad(np.arange(${NOM}) + 0.5)`, "0-360": `np.deg2rad((np.arange(${NOM}) + 0.5) * 2)`,
                      "180-0": `np.deg2rad(180 - (np.arange(${NOM}) + 0.5))` };
  const AXIS0 = (MY - 1) / 2;   /* rotation_axis_position with the axis in the middle (translations = np.arange(My)) */
  const DETS = {
    a: { label: "η = 0 along −y, η = 90° along −z", d0: [0, -1, 0], d90: [0, 0, -1] },
    b: { label: "η = 0 along +y, η = 90° along +z", d0: [0, 1, 0], d90: [0, 0, 1] },
    c: { label: "η = 0 along +z, η = 90° along −y", d0: [0, 0, 1], d90: [0, -1, 0] },
  };
  const P0 = [1, 0, 0], K0 = [0, 0, 1];
  const vstr = (v) => "[" + v.join(", ") + "]";

  function init(el) {
    const full = el.dataset.mode !== "scan", h = V.hashParams();
    const st = { i: +(h.se_i ?? 40), j: +(h.se_j ?? 11), eta: +(h.se_eta ?? 40), iy: +(h.se_iy ?? 21), ix: +(h.se_ix ?? 8),
      range: h.se_range ?? "0-180", cor: +(h.se_cor ?? 0), det: h.se_det ?? "a", yaw: -0.62, pitch: 0.34, playing: false };
    el.innerHTML = "";
    const ctls = document.createElement("div"); ctls.className = "dt-ctls"; el.append(ctls);
    const c3 = document.createElement("canvas"); c3.setAttribute("role", "img");
    c3.setAttribute("aria-label", "Three-dimensional view of the beam, the sample slice, the rotation axis and the detector"); el.append(c3);
    const note3 = document.createElement("p"); note3.className = "dt-panel-note";
    note3.textContent = "The lab frame. The sample (grey box: the rod; grid: the measured slice; arrows x, y: the sample axes) turns about the rotation axis and steps sideways between measurements; the beam and the detector stay fixed. Purple circle: one diffraction ring, the cone of directions at the scattering angle 2θ of one family of lattice planes (2θ exaggerated here). η is the angle around the ring. Dashed line: where a voxel on the beam would diffract at the chosen η; purple line when the chosen voxel is on the beam. Arrow v: the plane normal that has to lie along this direction for the voxel to diffract there (it points along the diffracted direction minus the beam direction). Ringed square: the chosen voxel; black dot: voxel [0, 0]. Drag to change the view.";
    el.append(note3);
    const grid = document.createElement("div"); grid.className = "dt-grid2"; grid.style.marginTop = "0.9rem"; el.append(grid);
    const panel = (title, note, label) => { const d = document.createElement("div");
      d.innerHTML = `<p class="dt-panel-title">${title}</p><canvas role="img" aria-label="${label}"></canvas><p class="dt-panel-note">${note}</p>`; grid.append(d); return d.querySelector("canvas"); };
    const cI = panel("One orientation's coefficient image, x[k]", "x[k] holds, for orientation number k, one value per voxel, as rows (iy) and columns (ix) in this layout. Click to pick a voxel. The blue line is the beam's path through the slice at this rotation and translation. The arrows x, y are the sample axes of the 3D view.",
      "The image array with the chosen voxel and the beam path");
    const cS = panel("Where this voxel appears in the data", "At each rotation the voxel is in the beam at one translation: a sine curve (a sinogram trace). The dot marks the current measurement (rotation step, translation index); the last two indices of the data array are the azimuth bin η and the ring. With decreasing rotation_angles the bins run from the larger angle to the smaller one, so the axis reads backwards and the rotation arrow in the 3D view turns the other way.",
      "Curve of the translation index at which the chosen voxel is in the beam against the rotation step");
    const ro = document.createElement("div"); ro.className = "dt-readout"; el.append(ro);

    const angles = () => { const r = RANGES[st.range]; return G.binCentres(r[0], r[1], NOM); };
    const omega = () => angles()[st.i];
    const geo = () => ({ Nx: N, Ny: N, My: MY, cor: st.cor });
    const cfg = () => ({ k0: K0, p0: P0, d0: DETS[st.det].d0, d90: DETS[st.det].d90 });
    const sAxis = () => (MY - 1) / 2 - st.cor;

    let playBtn;
    const iS = V.slider(ctls, "rotation bin", 0, NOM - 1, 1, st.i, (v) => `${v} (ω = ${angles()[v].toFixed(1)}°)`, (v) => { st.i = v; draw(); });
    const jS = V.slider(ctls, "translation", 0, MY - 1, 1, st.j, (v) => String(v), (v) => { st.j = v; draw(); });
    playBtn = V.button(ctls, "Play", () => { st.playing = !st.playing; playBtn.textContent = st.playing ? "Pause" : "Play"; if (st.playing) tick(); });
    function tick() { if (!st.playing) return; st.i = (st.i + 1) % NOM; iS.set(st.i); draw(); setTimeout(() => requestAnimationFrame(tick), 60); }
    if (full) {
      V.slider(ctls, "azimuth η", 0, 355, 5, st.eta, (v) => v + "°", (v) => { st.eta = v; draw(); });
      V.select(ctls, "rotation range", Object.keys(RANGES).map((k) => [k, vstr(RANGES[k])]), st.range, (v) => { st.range = v; iS.set(st.i); draw(); });
      V.slider(ctls, "rotation_axis_position", AXIS0 - 6, AXIS0 + 6, 0.5, AXIS0 - st.cor, (v) => v.toFixed(1), (v) => { st.cor = AXIS0 - v; draw(); });
      V.select(ctls, "detector", Object.keys(DETS).map((k) => [k, DETS[k].label]), st.det, (v) => { st.det = v; draw(); });
    }

    function view3(p, c) {
      const R = G.mm(G.rotAxis([1, 0, 0], st.pitch), G.rotAxis([0, 0, 1], st.yaw)), q = G.mv(R, p);
      return [c.cx + c.s * q[0], c.cy - c.s * q[2]];
    }
    /* sample coordinates: x_s = -(ix - c), y_s = iy - c; lab = R(omega) sample + (0, j - s_axis, 0) */
    function labOf(xs, ys, zs) {
      const a = omega() * D2R, R = G.rotAxis(K0, a), r = G.mv(R, [xs, ys, zs]);
      return [r[0], r[1] + (st.j - sAxis()), r[2]];
    }
    const voxelLab = (ix, iy) => labOf(-(ix - CX), iy - CX, 0);
    function poly(ctx, pts, fill, stroke, lw = 1, dash) {
      ctx.save(); ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; if (dash) ctx.setLineDash(dash); ctx.stroke(); } ctx.restore();
    }
    function draw3() {
      const { ctx, w, h } = V.setup(c3, 0.52), C = V.colors(), c = { cx: w * 0.41, cy: h * 0.5, s: Math.min(w / 172, h / 100) };
      const P = (p) => view3(p, c), a3 = (p, q, col, lw, hd) => { const A = P(p), B = P(q); V.arrow(ctx, A[0], A[1], B[0], B[1], col, lw, hd); };
      const lab = (p, s, col, align, font) => { const A = P(p); V.text(ctx, A[0], A[1], s, col, align || "left", font); };
      /* detector */
      const dc = (u, v) => [L, u, v];
      poly(ctx, [dc(-DET, -DET), dc(DET, -DET), dc(DET, DET), dc(-DET, DET)].map(P), V.isDark() ? "rgba(111,211,255,0.05)" : "rgba(22,99,196,0.04)", C.muted, 1.2);
      const cf = cfg(), ring = []; const Rr = 0.68 * DET;
      const at = (e, r) => G.add(G.add([L, 0, 0], cf.d0, r * Math.cos(e)), cf.d90, r * Math.sin(e));
      for (let e = 0; e <= 360; e += 4) ring.push(P(at(e * D2R, Rr)));
      V.line(ctx, ring, C.c3, 1.6);
      a3([L, 0, 0], at(0, Rr), C.c2, 2.2, 9); a3([L, 0, 0], at(Math.PI / 2, Rr), C.c4, 2.2, 9);
      const labBg = (p, s, col) => { const A = P(p); ctx.save(); ctx.font = "12px " + V.FONT; const wd = ctx.measureText(s).width;
        ctx.globalAlpha = 0.88; ctx.fillStyle = C.surface; ctx.fillRect(A[0] - wd / 2 - 3, A[1] - 12, wd + 6, 16); ctx.restore(); V.text(ctx, A[0], A[1], s, col, "center"); };
      lab([L, -DET, DET + 6], "detector", C.muted);
      /* rotation axis at the sample's position */
      const Yc = st.j - sAxis();
      /* the rod around the slice, faint */
      const corner = (sx, sy, z) => labOf(sx * (CX + 0.5), sy * (CX + 0.5), z);
      const sq = (z) => [corner(-1, -1, z), corner(1, -1, z), corner(1, 1, z), corner(-1, 1, z)].map(P);
      for (const z of [-24, 24]) poly(ctx, sq(z), null, C.line, 1);
      for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) V.line(ctx, [P(corner(sx, sy, -24)), P(corner(sx, sy, 24))], C.line, 1);
      /* beam before the sample */
      V.line(ctx, [P([-62, 0, 0]), P([0, 0, 0])], C.accent, 3);
      /* slice with grid lines */
      poly(ctx, sq(0), V.isDark() ? "rgba(227,233,242,0.13)" : "rgba(24,32,44,0.07)", C.fg, 1.4);
      ctx.save(); ctx.globalAlpha = 0.4;
      for (let t = -15; t <= 15; t += 5) { V.line(ctx, [P(corner(t / (CX + 0.5), -1, 0)), P(corner(t / (CX + 0.5), 1, 0))], C.muted, 0.7); V.line(ctx, [P(corner(-1, t / (CX + 0.5), 0)), P(corner(1, t / (CX + 0.5), 0))], C.muted, 0.7); }
      ctx.restore();
      /* chosen voxel */
      const onBeam = Math.abs(G.pixelBin(st.ix, st.iy, omega() * D2R, geo()) - st.j) < 0.5;
      const vx = (dx, dy) => labOf(-(st.ix + dx - CX), st.iy + dy - CX, 0);
      poly(ctx, [vx(-0.5, -0.5), vx(0.5, -0.5), vx(0.5, 0.5), vx(-0.5, 0.5)].map(P), onBeam ? C.brand : C.c3, C.fg, 1);
      { const vc = P(vx(0, 0)); V.dot(ctx, vc[0], vc[1], 7, null, onBeam ? C.brand : C.c3, 2); }
      /* the voxel [0, 0] of the array */
      { const v00 = P(labOf(-(0 - CX), 0 - CX, 0)); V.dot(ctx, v00[0], v00[1], 3.6, C.fg, C.surface, 1); V.text(ctx, v00[0] - 6, v00[1] + 14, "[0, 0]", C.fg, "right"); }
      /* beam after the sample */
      V.line(ctx, [P([0, 0, 0]), P([L, 0, 0])], C.accent, 2);
      lab([-58, 0, 3], "beam", C.accent, "left", "500 12px " + V.FONT);
      /* sample-frame axes: k, x_s, y_s */
      const o = [0, Yc, 0]; a3([0, Yc, -34], [0, Yc, 34], C.muted, 1.4, 9);
      lab([0, Yc, 37], "rotation axis (+z)  ", C.muted, "right");
      { const pts = []; const sgn = RANGES[st.range][1] > RANGES[st.range][0] ? 1 : -1, r0 = 7, z0 = 30; for (let a = -1.3; a <= 1.3; a += 0.13) pts.push(P([r0 * Math.cos(a) * 1, Yc + r0 * Math.sin(a), z0]));
        V.line(ctx, pts, C.muted, 1.4); const e = sgn > 0 ? pts[pts.length - 1] : pts[0], f = sgn > 0 ? pts[pts.length - 2] : pts[1]; V.arrow(ctx, f[0], f[1], e[0], e[1], C.muted, 1.4, 7); }
      const xa = labOf(15, 0, 0), ya = labOf(0, 15, 0); a3(o, xa, C.fg, 1.6, 7); a3(o, ya, C.fg, 1.6, 7);
      lab(labOf(19, 0, 0), "x", C.fg, "center", "italic 12px " + V.FONT); lab(labOf(0, 19, 0), "y", C.fg, "center", "italic 12px " + V.FONT);
      /* scattered ray */
      const kout = G.diffractedDir(st.eta * D2R, TH_SHOW, cf), src = onBeam ? voxelLab(st.ix, st.iy) : [0, 0, 0];
      const tk = (L - src[0]) / kout[0], hit = G.add(src, kout, tk);
      if (onBeam) { V.line(ctx, [P(src), P(hit)], C.brand, 2.4); V.dot(ctx, ...P(hit), 5, C.brand, C.fg, 1.2); }
      else { V.line(ctx, [P(src), P(hit)], C.muted, 1.2, [3, 4]); V.dot(ctx, ...P(hit), 3.5, C.muted); }
      /* the plane normal that diffracts there (lab frame): cos(theta) u - sin(theta) p0 */
      { const u = G.add(G.scale(cf.d0, Math.cos(st.eta * D2R)), cf.d90, Math.sin(st.eta * D2R)), vl = G.add(G.scale(u, Math.cos(TH_SHOW)), P0, -Math.sin(TH_SHOW));
        a3(src, G.add(src, vl, 15), C.fg, 1.8, 7); lab(G.add(src, vl, 19), "v", C.fg, "center", "italic 600 13px " + V.FONT); }
      labBg(G.add(at(0, Rr * 1.32), [0, 0, -2.5]), "η = 0°", C.c2); labBg(G.add(at(Math.PI / 2, Rr * 1.32), [0, 3, -1]), "η = 90°", C.c4);
      /* lab axes */
      const t0 = [-46, -36, -30], dA = 13; a3(t0, G.add(t0, P0, dA), C.accent, 1.8, 7); a3(t0, G.add(t0, [0, 1, 0], dA), C.muted, 1.8, 7); a3(t0, G.add(t0, K0, dA), C.muted, 1.8, 7);
      lab(G.add(t0, P0, dA + 3), "x lab (beam)", C.muted); lab(G.add(t0, [0, 1, 0], dA + 3), "y lab", C.muted, "center"); lab(G.add(t0, K0, dA + 3), "z lab", C.muted, "center");
      V.text(ctx, w - 4, 14, `ω = ${omega().toFixed(1)}° (middle of rotation step ${st.i})`, C.fg, "right", "500 13px " + V.FONT);
      if (onBeam) { V.text(ctx, w - 4, 30, "chosen voxel is in the beam (purple line):", C.brand, "right");
        V.text(ctx, w - 4, 46, "it diffracts at this η only if orientation k has a {111} normal along v", C.brand, "right"); }
      else V.text(ctx, w - 4, 30, "chosen voxel is not in the beam", C.muted, "right");
    }
    function drawI() {
      const { ctx, w, h } = V.setup(cI, 0.92), C = V.colors(), side = Math.min(w - 60, h - 40), box = { x: (w - side) / 2 + 8, y: 24, w: side, h: side };
      const cell = side / N; ctx.save(); ctx.strokeStyle = C.line; ctx.lineWidth = 0.5; ctx.globalAlpha = 0.6;
      for (let t = 0; t <= N; t++) { ctx.beginPath(); ctx.moveTo(box.x + t * cell, box.y); ctx.lineTo(box.x + t * cell, box.y + side); ctx.moveTo(box.x, box.y + t * cell); ctx.lineTo(box.x + side, box.y + t * cell); ctx.stroke(); }
      ctx.restore();
      ctx.fillStyle = C.brand; ctx.fillRect(box.x + st.ix * cell, box.y + st.iy * cell, cell, cell);
      ctx.strokeStyle = C.fg; ctx.lineWidth = 1; ctx.strokeRect(box.x + 0.5, box.y + 0.5, side - 1, side - 1);
      const a = omega() * D2R, c0 = st.j - sAxis(), ox = CX + Math.sin(a) * c0, oy = CX - Math.cos(a) * c0, LL = N * 0.95;
      const X = (ix) => box.x + (ix + 0.5) * cell, Y = (iy) => box.y + (iy + 0.5) * cell;
      ctx.save(); ctx.beginPath(); ctx.rect(box.x, box.y, side, side); ctx.clip();
      V.line(ctx, [[X(ox - Math.cos(a) * LL), Y(oy - Math.sin(a) * LL)], [X(ox + Math.cos(a) * LL), Y(oy + Math.sin(a) * LL)]], C.accent, 2.4); ctx.restore();
      V.text(ctx, box.x, box.y - 7, "[0, 0]", C.fg); V.arrow(ctx, box.x + 46, box.y - 11, box.x + 96, box.y - 11, C.muted, 1.3, 6); V.text(ctx, box.x + 100, box.y - 7, "ix", C.muted, "left", "italic 12px " + V.FONT);
      V.arrow(ctx, box.x - 11, box.y + 6, box.x - 11, box.y + 56, C.muted, 1.3, 6); V.text(ctx, box.x - 11, box.y + 72, "iy", C.muted, "center", "italic 12px " + V.FONT);
      V.text(ctx, box.x + side, box.y + side + 13, `x[k, iy=${st.iy}, ix=${st.ix}]`, C.fg, "right", "12px " + V.MONO);
      /* the sample axes, from the centre: x_s = -(ix - c), y_s = iy - c */
      const cc = box.x + side / 2, cy = box.y + side / 2, La = side * 0.2;
      V.arrow(ctx, cc, cy, cc - La, cy, C.fg, 1.8, 8); V.text(ctx, cc - La - 9, cy + 4, "x", C.fg, "right", "italic 13px " + V.FONT);
      V.arrow(ctx, cc, cy, cc, cy + La, C.fg, 1.8, 8); V.text(ctx, cc + 6, cy + La + 2, "y", C.fg, "left", "italic 13px " + V.FONT);
      V.dot(ctx, box.x + cell / 2, box.y + cell / 2, 3.2, C.fg, null);
      cI._box = box; cI._cell = cell;
    }
    function drawS() {
      const { ctx, w, h } = V.setup(cS, 0.92), C = V.colors(), box = { x: 46, y: 24, w: w - 56, h: h - 72 };
      ctx.fillStyle = V.isDark() ? "rgba(111,211,255,0.04)" : "rgba(22,99,196,0.03)"; ctx.fillRect(box.x, box.y, box.w, box.h);
      const ang = angles(), pts = []; for (let i = 0; i < NOM; i++) { const t = G.pixelBin(st.ix, st.iy, ang[i] * D2R, geo());
        pts.push(t >= -0.5 && t <= MY - 0.5 ? [box.x + (i + 0.5) / NOM * box.w, box.y + (MY - 0.5 - t) / MY * box.h] : null); }
      V.line(ctx, pts, C.brand, 2.2);
      const x = box.x + (st.i + 0.5) / NOM * box.w, y = box.y + (MY - 0.5 - st.j) / MY * box.h;
      V.line(ctx, [[x, box.y], [x, box.y + box.h]], C.accent, 1); V.line(ctx, [[box.x, y], [box.x + box.w, y]], C.accent, 1); V.dot(ctx, x, y, 4.5, C.accent, C.surface, 1.5);
      const r = RANGES[st.range], xt = [[0, r[0] + "°"], [NOM, r[1] + "°"]];
      V.frame(ctx, box, [0, NOM], [0, MY], xt, [[0.5, "0"], [MY - 0.5, String(MY - 1)]], "rotation ω (from the first step to the last)", "translation index", C);
      V.text(ctx, box.x + box.w, box.y - 7, "data[rotation, translation, η, ring]", C.muted, "right", "11px " + V.MONO);
    }
    function drawRO() {
      const t = G.pixelBin(st.ix, st.iy, omega() * D2R, geo());
      const th111 = Math.asin(0.2479 * Math.sqrt(3) / (2 * 4.05)), v = G.probedDir(omega() * D2R, st.eta * D2R, th111, cfg());
      if (full) ro.textContent =
`cfg = {
    "Nx": ${N},  "Ny": ${N},
    "translations": np.arange(${MY}),
    "rotation_axis_position": ${(AXIS0 - st.cor).toFixed(1)},
    "rotation_angles": ${ANGLES_PY[st.range]},   # radians
    "rotation_motion": "continuous",
    "eta_0_direction": ${vstr(DETS[st.det].d0)},
    "eta_90_direction": ${vstr(DETS[st.det].d90)},
    ...  # and eta_angles, wavelength
}
The voxel x[k, iy=${st.iy}, ix=${st.ix}] is in the beam at translation index
t = p + sin ω (ix - (Nx - 1)/2) - cos ω (iy - (Ny - 1)/2) = ${t.toFixed(2)}   (now at ${st.j}: ${Math.abs(t - st.j) < 0.5 ? "in the beam" : "not in the beam"}).
At this (ω, η) the detector ring of the 111 reflection probes the sample direction v = R(ω)ᵀ [cos θ (cos η d₀ + sin η d₉₀) − sin θ p₀] = (${v.map((c) => c.toFixed(3)).join(", ")}),
  with d₀ = eta_0_direction, d₉₀ = eta_90_direction, p₀ = +x (the beam), R(ω) the rotation by ω about +z
  (right-handed), θ = ${(th111 / D2R).toFixed(3)}° (aluminium 111 at 0.2479 Å; the 3D view exaggerates it).
p = rotation_axis_position: where the beam crosses the rotation axis, in the unit of translations (here the translation index, translations = np.arange(My)).`;
      else ro.textContent = `The voxel x[k, iy=${st.iy}, ix=${st.ix}] is in the beam at this ω for translation index ${t.toFixed(1)}. (Translation now: ${st.j}.)`;
    }
    function draw() { draw3(); drawI(); drawS(); drawRO(); }

    c3.addEventListener("pointerdown", (e) => { st.drag = [e.clientX, e.clientY, st.yaw, st.pitch]; c3.setPointerCapture(e.pointerId); });
    c3.addEventListener("pointermove", (e) => { if (!st.drag) return; st.yaw = st.drag[2] + (e.clientX - st.drag[0]) * 0.008;
      st.pitch = Math.max(-1.2, Math.min(1.2, st.drag[3] + (e.clientY - st.drag[1]) * 0.008)); draw3(); });
    c3.addEventListener("pointerup", () => { st.drag = null; });
    cI.addEventListener("click", (e) => { const r = cI.getBoundingClientRect(), b = cI._box, c = cI._cell; if (!b) return;
      const ix = Math.floor((e.clientX - r.left - b.x) / c), iy = Math.floor((e.clientY - r.top - b.y) / c);
      if (ix >= 0 && ix < N && iy >= 0 && iy < N) { st.ix = ix; st.iy = iy; draw(); } });
    V.watch(el, draw); draw();
  }
  function boot() { document.querySelectorAll('[data-widget="scan-explorer"]').forEach(init); }
  if (document.readyState !== "loading") boot(); else document.addEventListener("DOMContentLoaded", boot);
})();
