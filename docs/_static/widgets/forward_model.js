/* Interactive figure: how the forward model predicts the data from one orientation in one region of the slice.
   d[omega, y, eta] = PF[omega, eta] * S[omega, y]. Formulas in dt_geom.js, checked against the operator. */
(function () {
  "use strict";
  const G = window.DTGeom, V = window.DTViz, D2R = G.D2R;
  /* the README geometry; Al at the example's wavelength */
  const CFG = { k0: [0, 0, 1], p0: [1, 0, 0], d0: [0, -1, 0], d90: [0, 0, -1] };
  const WAVELENGTH = 0.2479, A = 4.05;
  const RINGS = [{ name: "111", hkl: [1, 1, 1] }, { name: "200", hkl: [2, 0, 0] }, { name: "220", hkl: [2, 2, 0] }];
  for (const r of RINGS) { r.axes = G.cubicFamily(r.hkl); r.theta = Math.asin(WAVELENGTH * Math.hypot(...r.hkl) / (2 * A)); }
  const NI = 96, NY = 128, NO = 360, NE = 360, GEO = { Nx: NI, Ny: NI, My: NY, cor: 0 };

  /* a blob-shaped region in the slice (the voxels with this orientation) */
  const MASK = (() => { const m = new Float32Array(NI * NI);
    for (let iy = 0; iy < NI; iy++) for (let ix = 0; ix < NI; ix++) {
      const x = (ix - 60) / 19, y = (iy - 36) / 26, u = (ix - 38) / 13, w = (iy - 58) / 17;
      m[iy * NI + ix] = (x * x + y * y < 1 || u * u + w * w < 1) ? 1 : 0;
    } return m; })();

  function rotFromSeed(seed) { const r = V.rng(seed), a = 2 * Math.PI * r(), b = Math.acos(2 * r() - 1), c = 2 * Math.PI * r();
    return G.mm(G.rotAxis([0, 0, 1], a), G.mm(G.rotAxis([0, 1, 0], b), G.rotAxis([0, 0, 1], c))); }

  function init(el) {
    const h = V.hashParams();
    const st = { om: +(h.fm_om ?? 62), s: +(h.fm_s ?? 74), ring: +(h.fm_ring ?? 0), sigma: +(h.fm_sigma ?? 3), seed: +(h.fm_seed ?? 7),
      yaw: -0.65, pitch: 0.38, playing: false, pf: null };
    el.innerHTML = "";
    const ctls = document.createElement("div"); ctls.className = "dt-ctls"; el.append(ctls);
    const grid = document.createElement("div"); grid.className = "dt-grid2"; el.append(grid);
    const panel = (n, title, note, label) => { const d = document.createElement("div");
      d.innerHTML = `<p class="dt-panel-title"><b>${n}</b>${title}</p><canvas role="img" aria-label="${label}"></canvas><p class="dt-panel-note">${note}</p>`;
      grid.append(d); return d.querySelector("canvas"); };
    const cvS = panel(1, "The crystal's poles on a sphere",
      "Each dot is a pole: the normal of one set of lattice planes of this ring's family, for this crystal orientation (aluminium, cubic: 8 poles for {111}), on a sphere fixed to the sample. Filled dots and the solid arc are on the near side; hollow, faded dots and the dashed arc on the far side. The blue circle is the set of plane normals for which this ring's diffraction (Bragg) condition holds at this rotation ω, marked with the azimuth η where each would hit the detector (η = 0 horizontal, η = 90° down along the rotation axis; see Geometry and conventions); it moves as the sample turns. A pole diffracts when the circle passes over it: such poles are drawn orange, and the one with a ring is followed in the other panels. A near-side dot can look as if it sat on the far-side (dashed) arc: the line at the bottom gives the angle from the nearest pole to the circle. Drag to turn the view.",
      "Sphere with the poles of one crystal orientation and the circle of directions probed at the current rotation angle");
    const cvP = panel(2, "Pole-figure factor: PF(ω, η)",
      "Not a stereographic pole figure: the pole density of this orientation read along the circle, for every ω. As ω turns, the circle passes over every pole twice, and each crossing is a spot at one (ω, η). Colour: intensity, white = none, dark = strongest. Blue line: the current ω (click to move it). The spot width is set by σ, the orientation spread of this basis function (a Gaussian kernel around the orientation), and by the angle at which the circle crosses the pole: near η = 90° and 270° the circle moves slowly with ω, so spots stretch along ω.",
      "Map of the intensity of this orientation over rotation angle and azimuth");
    const cvI = panel(3, "Projection of the image x[k]: S(ω, y)",
      "Where in the slice this orientation is present: x[k], the coefficient image of orientation k. The beam adds up the voxels along its path (blue line: the translation y chosen above; arrows: the beam direction and the direction in which the path moves as y grows). The curve S is the amount seen at each translation. The projection does not depend on the orientation; whether the region diffracts at this ω is decided by step 2.",
      "Image of a region in the slice with the beam path and the projection below");
    const cvD = panel(4, "Prediction at this ω: PF(ω, η) × S(ω, y)",
      "The predicted intensity for this orientation at this ω (colours as in step 2): rows are translations y (0 at the bottom), columns azimuths η. The curves on the margins are the two factors: the column profile is the pole-figure factor along the circle (step 2; dashed orange: the followed spot), the row profile is the projection S (step 3).",
      "Image of the predicted intensity over azimuth and translation for the current rotation angle");
    const f = document.createElement("p"); f.className = "dt-formula";
    f.innerHTML = "For one orientation the prediction is this product. For the whole sample, it is the sum over all orientations <i>k</i>: d[ω, y, η, ring] = Σ<sub>k</sub> PF<sub>k</sub>[ω, η, ring] · S<sub>k</sub>[ω, y]. The reconstruction finds the coefficient images x[k] that reproduce the measured data.";
    el.append(f);

    let playBtn;
    const om = V.slider(ctls, "rotation ω", 0, 359, 1, st.om, (v) => v + "°", (v) => { st.om = v; draw(); });
    const yy = V.slider(ctls, "translation y", 0, NY - 1, 1, st.s, (v) => String(v), (v) => { st.s = v; drawPanels34(); });
    V.select(ctls, "ring", RINGS.map((r, i) => [i, "{" + r.name + "}"]), st.ring, (v) => { st.ring = +v; st.pf = null; draw(); });
    V.slider(ctls, "kernel width σ", 1, 8, 0.5, st.sigma, (v) => v.toFixed(1) + "°", (v) => { st.sigma = v; st.pf = null; draw(); });
    V.button(ctls, "New orientation", () => { st.seed = (st.seed * 13 + 5) % 1009; st.pf = null; snap(); draw(); });
    playBtn = V.button(ctls, "Play", () => { st.playing = !st.playing; playBtn.textContent = st.playing ? "Pause" : "Play"; if (st.playing) tick(); });
    function tick() { if (!st.playing) return; st.om = (st.om + 1) % 360; om.set(st.om); draw(); setTimeout(() => requestAnimationFrame(tick), 40); }

    const ring = () => RINGS[st.ring], U = () => rotFromSeed(st.seed);
    const pfVal = (o, e) => G.pfValue(U(), ring().axes, G.probedDir(o * D2R, e * D2R, ring().theta, CFG), st.sigma * D2R);
    function computePF() {
      const pf = new Float32Array(NO * NE), Uo = U(), r = ring(); let mx = 1e-30;
      for (let e = 0; e < NE; e++) for (let o = 0; o < NO; o++) {
        const v = G.pfValue(Uo, r.axes, G.probedDir((o + 0.5) * D2R, (e + 0.5) * D2R, r.theta, CFG), st.sigma * D2R);
        pf[e * NO + o] = v; if (v > mx) mx = v;
      }
      for (let i = 0; i < pf.length; i++) pf[i] /= mx;
      st.pf = pf;
    }
    function projection(omDeg) {
      const a = (omDeg + 0.5) * D2R, s = new Float32Array(NY);
      for (let iy = 0; iy < NI; iy++) for (let ix = 0; ix < NI; ix++) if (MASK[iy * NI + ix]) {
        const t = G.pixelBin(ix, iy, a, GEO), i = Math.floor(t), f = t - i;
        if (i >= 0 && i < NY) s[i] += 1 - f; if (i + 1 >= 0 && i + 1 < NY) s[i + 1] += f;
      }
      return s;
    }
    const proj3 = (v, c) => { const R = G.mm(G.rotAxis([1, 0, 0], st.pitch), G.rotAxis([0, 0, 1], st.yaw)), p = G.mv(R, v);
      return { x: c.cx + c.R * p[0], y: c.cy - c.R * p[2], front: p[1] <= 0 }; };
    function drawSphere() {
      const { ctx, w, h } = V.setup(cvS, 0.82), C = V.colors(), c = { cx: w / 2, cy: h / 2 + 4, R: Math.min(w, h) * 0.4 };
      V.dot(ctx, c.cx, c.cy, c.R, null, C.line, 1);
      const a = proj3([0, 0, 1.2], c), b = proj3([0, 0, -1.2], c);
      V.line(ctx, [[b.x, b.y], [a.x, a.y]], C.muted, 1, [4, 4]); V.text(ctx, a.x + 8, a.y - 16, "rotation axis", C.muted);
      /* beam direction in the sample frame at this omega */
      const bm = G.mv(G.tr(G.rotAxis(CFG.k0, st.om * D2R)), CFG.p0), p0 = proj3(G.scale(bm, 0.72), c), q0 = proj3(G.scale(bm, 1.32), c);
      V.arrow(ctx, p0.x, p0.y, q0.x, q0.y, C.muted, 1.6, 8); V.text(ctx, q0.x + 4, q0.y + 4, "beam", C.muted);
      const r = ring(), Uo = U(), pts = [], th = r.theta;
      for (let e = 0; e <= 360; e += 2) pts.push(G.probedDir(st.om * D2R, e * D2R, th, CFG));
      for (let pass = 0; pass < 2; pass++) {
        const seg = []; for (const v of pts) { const p = proj3(v, c); seg.push((pass ? p.front : !p.front) ? [p.x, p.y] : null); }
        V.line(ctx, seg, C.accent, pass ? 2.4 : 1.2, pass ? null : [3, 4]);
      }
      const poles = []; for (const h of r.axes) { const n = G.mv(Uo, h); poles.push(n, G.scale(n, -1)); }
      let near = 180;
      for (const n of poles) {
        let best = 0, dm = -2; for (const v of pts) { best = Math.max(best, G.kernelG(G.dot(n, v), st.sigma * D2R)); dm = Math.max(dm, G.dot(n, v)); }
        near = Math.min(near, Math.acos(Math.min(1, dm)) / D2R);
        const p = proj3(n, c), rad = 4.2 + 2.6 * Math.min(1, best), col = best > 0.1 ? C.c2 : C.c3;
        if (p.front) V.dot(ctx, p.x, p.y, rad, col, C.surface, 1);
        else { ctx.save(); ctx.globalAlpha = best > 0.1 ? 0.9 : 0.45; V.dot(ctx, p.x, p.y, rad - 1, null, col, 1.3); ctx.restore(); }
      }
      /* the followed spot: the pole (of each +/- pair, the one on the circle) nearest to the circle point at its eta */
      if (st.follow) {
        const v = G.probedDir(st.om * D2R, st.follow.e * D2R, r.theta, CFG); let bp = null, bd = -2;
        for (const n of poles) { const d = G.dot(n, v); if (d > bd) { bd = d; bp = n; } }
        const p = proj3(bp, c), q = proj3(v, c); V.dot(ctx, p.x, p.y, 10, null, C.c2, 2.4); V.dot(ctx, q.x, q.y, 3, C.c2, null);
      }
      /* eta ticks on the circle */
      for (const e of [0, 90, 180, 270]) { const v = G.probedDir(st.om * D2R, e * D2R, th, CFG), q = proj3(v, c), o = proj3(G.scale(v, 1.2), c);
        V.dot(ctx, q.x, q.y, 2.6, C.accent, C.surface, 1); V.text(ctx, o.x, o.y + 4, `η ${e}°`, C.accent, "center", "11px " + V.FONT); }
      V.text(ctx, 2, 14, `{${r.name}}: ${poles.length} poles`, C.muted);
      V.text(ctx, 2, h - 6, near < 1.5 ? "a pole lies on the circle" : `nearest pole: ${near.toFixed(0)}° from the circle`, near < 1.5 ? C.c2 : C.muted);
    }
    function drawPF() {
      if (!st.pf) computePF();
      const { ctx, w, h } = V.setup(cvP, 0.82), C = V.colors(), box = { x: 44, y: 8, w: w - 52, h: h - 48 };
      V.drawField(ctx, box, st.pf, NE, NO, true, 0.6);
      const x = box.x + st.om / 360 * box.w;
      V.line(ctx, [[x, box.y], [x, box.y + box.h]], C.accent, 1.6);
      const t = [0, 90, 180, 270, 360].map((v) => [v, v + "°"]);
      V.frame(ctx, box, [0, 360], [0, 360], t, t, "rotation ω", "azimuth η", C);
      if (st.follow) V.dot(ctx, x, box.y + box.h - st.follow.e / 360 * box.h, 9, null, C.c2, 2.4);
      cvP._box = box;
    }
    function imageBox(w, h) { const side = Math.min(w - 44, h - 92); return { x: (w - side) / 2 + 12, y: 6, w: side, h: side }; }
    function drawImage(S) {
      const { ctx, w, h } = V.setup(cvI, 0.82), C = V.colors(), box = imageBox(w, h), a = (st.om + 0.5) * D2R;
      const shown = new Float32Array(NI * NI); for (let i = 0; i < shown.length; i++) shown[i] = MASK[i] * 0.72;
      V.drawField(ctx, box, shown, NI, NI, false);
      V.frame(ctx, box, [0, 1], [0, 1], null, null, null, null, C);
      V.text(ctx, box.x + box.w + 4, box.y + box.h, "x[k]", C.muted);
      /* the ray at bin s: in image coordinates, t(px, py) = (My-1)/2 + sin a px - cos a py; direction (cos a, sin a) */
      const px2 = (ix) => box.x + (ix + 0.5) / NI * box.w, py2 = (iy) => box.y + (iy + 0.5) / NI * box.h;
      const c0 = st.s - (NY - 1) / 2, cx = (NI - 1) / 2, ox = cx + Math.sin(a) * c0, oy = cx - Math.cos(a) * c0, L = NI * 0.9;
      ctx.save(); ctx.beginPath(); ctx.rect(box.x, box.y, box.w, box.h); ctx.clip();
      V.line(ctx, [[px2(ox - Math.cos(a) * L), py2(oy - Math.sin(a) * L)], [px2(ox + Math.cos(a) * L), py2(oy + Math.sin(a) * L)]], C.accent, 2);
      ctx.restore();
      /* beam direction in the image: -(cos a, sin a) in (ix, iy); the path moves along (sin a, -cos a) as y grows */
      { const qx = box.x + box.w + 26, qy = box.y + 30, La = 18;
        V.arrow(ctx, qx + Math.cos(a) * La, qy + Math.sin(a) * La, qx - Math.cos(a) * La, qy - Math.sin(a) * La, C.accent, 1.6, 7);
        V.text(ctx, qx, qy + 34, "beam", C.accent, "center", "11px " + V.FONT);
        const ry = box.y + 96; V.arrow(ctx, qx - Math.sin(a) * La * 0.8, ry + Math.cos(a) * La * 0.8, qx + Math.sin(a) * La * 0.8, ry - Math.cos(a) * La * 0.8, C.muted, 1.6, 7);
        V.text(ctx, qx, ry + 30, "y", C.muted, "center", "italic 12px " + V.FONT); }
      const pb = { x: 44, y: box.y + box.h + 10, w: w - 52, h: h - (box.y + box.h) - 44 }, mx = 1.05 * Math.max(...S, 1e-9), pts = [];
      for (let i = 0; i < NY; i++) pts.push([pb.x + (i + 0.5) / NY * pb.w, pb.y + pb.h - S[i] / mx * pb.h]);
      V.line(ctx, pts, C.c1, 1.8); V.frame(ctx, pb, [0, NY], [0, 1], [[0, "0"], [NY, String(NY)]], null, "translation y", null, C);
      const sx = pb.x + (st.s + 0.5) / NY * pb.w; V.line(ctx, [[sx, pb.y], [sx, pb.y + pb.h]], C.accent, 1.6);
      V.text(ctx, pb.x - 6, pb.y + 10, "S", C.muted, "right");
    }
    function drawProduct(S) {
      const { ctx, w, h } = V.setup(cvD, 0.82), C = V.colors(), box = { x: 86, y: 44, w: w - 120, h: h - 84 };
      const i0 = Math.min(NO - 1, Math.max(0, Math.floor(st.om))), prof = new Float32Array(NE);
      for (let e = 0; e < NE; e++) prof[e] = st.pf[e * NO + i0];
      const sm = Math.max(...S, 1e-9), field = new Float32Array(NY * NE);
      for (let y = 0; y < NY; y++) for (let e = 0; e < NE; e++) field[y * NE + e] = S[y] / sm * prof[e];
      V.drawField(ctx, box, field, NY, NE, true, 0.6);
      const t = [0, 180, 360].map((v) => [v, v + "°"]);
      V.frame(ctx, box, [0, 360], [0, NY], t, null, "azimuth η", null, C);
      const pm = Math.max(...prof, 1e-9), p1 = []; for (let e = 0; e < NE; e += 1) p1.push([box.x + (e + 0.5) / NE * box.w, box.y - 4 - prof[e] / pm * 32]);
      V.line(ctx, p1, C.c3, 1.6); V.text(ctx, box.x, 12, "PF(ω, η)", C.c3);
      const p2 = []; for (let y = 0; y < NY; y++) p2.push([box.x - 8 - S[y] / sm * 32, box.y + box.h - (y + 0.5) / NY * box.h]);
      V.line(ctx, p2, C.c1, 1.6); V.text(ctx, 2, box.y + box.h + 14, "S(ω, y)", C.c1);
      const sy = box.y + box.h - (st.s + 0.5) / NY * box.h; V.line(ctx, [[box.x, sy], [box.x + box.w, sy]], C.accent, 1.2, [4, 3]);
      V.text(ctx, box.x + box.w + 5, box.y + 9, String(NY), C.muted, "left", "11px " + V.FONT);
      V.text(ctx, box.x + box.w + 5, box.y + box.h, "0", C.muted, "left", "11px " + V.FONT);
      V.text(ctx, box.x + box.w + 5, box.y + box.h / 2 + 4, "y", C.muted, "left", "italic 12px " + V.FONT);
      if (st.follow) {
        const ex = box.x + st.follow.e / 360 * box.w;
        V.line(ctx, [[ex, box.y - 40], [ex, box.y + box.h]], C.c2, 1.6, [5, 4]);
      } else {
        ctx.save(); ctx.fillStyle = C.surface; ctx.globalAlpha = 0.9; ctx.fillRect(box.x + 6, box.y + box.h / 2 - 18, box.w - 12, 34); ctx.restore();
        V.text(ctx, box.x + box.w / 2, box.y + box.h / 2 - 2, "No pole lies on the circle at this ω:", C.fg, "center");
        V.text(ctx, box.x + box.w / 2, box.y + box.h / 2 + 13, "nothing diffracts.", C.fg, "center");
      }
    }
    /* go to the rotation with a spot closest to the current one, so that the prediction is not empty */
    function snap() {
      if (!st.pf) computePF();
      let best = st.om, bd = 1e9;
      for (let o = 0; o < NO; o++) { let m = 0; for (let e = 0; e < NE; e++) m = Math.max(m, st.pf[e * NO + o]);
        const d = Math.min(Math.abs(o - st.om), 360 - Math.abs(o - st.om)); if (m > 0.85 && d < bd) { bd = d; best = o; } }
      st.om = best; om.set(st.om);
    }
    function drawPanels34() { const S = projection(st.om); drawImage(S); drawProduct(S); }
    function updateFollow() {
      if (!st.pf) computePF();
      const i0 = Math.min(NO - 1, Math.max(0, Math.floor(st.om))); let m = 0, me = 0;
      for (let e = 0; e < NE; e++) { const v = st.pf[e * NO + i0]; if (v > m) { m = v; me = e + 0.5; } }
      st.follow = m > 0.08 ? { e: me, s: m } : null;
    }
    function draw() { updateFollow(); drawSphere(); drawPF(); drawPanels34(); }

    cvS.addEventListener("pointerdown", (e) => { st.drag = [e.clientX, e.clientY, st.yaw, st.pitch]; cvS.setPointerCapture(e.pointerId); });
    cvS.addEventListener("pointermove", (e) => { if (!st.drag) return; st.yaw = st.drag[2] + (e.clientX - st.drag[0]) * 0.01;
      st.pitch = Math.max(-1.4, Math.min(1.4, st.drag[3] + (e.clientY - st.drag[1]) * 0.01)); drawSphere(); });
    cvS.addEventListener("pointerup", () => { st.drag = null; });
    cvP.addEventListener("click", (e) => { const r = cvP.getBoundingClientRect(), b = cvP._box; if (!b) return;
      st.om = Math.max(0, Math.min(359, Math.round((e.clientX - r.left - b.x) / b.w * 360))); om.set(st.om); draw(); });
    if (h.fm_om === undefined) snap();
    V.watch(el, draw); draw();
  }
  function boot() { document.querySelectorAll('[data-widget="forward-model"]').forEach(init); }
  if (document.readyState !== "loading") boot(); else document.addEventListener("DOMContentLoaded", boot);
})();
