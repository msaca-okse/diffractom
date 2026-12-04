/* Drawing helpers shared by the interactive figures of the documentation. */
(function (root) {
  "use strict";
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const hex = (h) => { h = h.replace("#", ""); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; };
  const FONT = "-apple-system, \"Segoe UI\", Roboto, \"Helvetica Neue\", Arial, sans-serif";
  const MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";

  function isDark() { return document.documentElement.dataset.theme === "dark"; }
  function colors() {
    const dark = isDark();
    return { fg: css("--pst-color-text-base"), muted: css("--pst-color-text-muted"), line: css("--pst-color-border"), surface: css("--pst-color-background"),
      bg: css("--pst-color-background"), accent: css("--pst-color-primary"), brand: css("--pst-color-secondary"), soft: css("--pst-color-primary-bg"),
      c1: dark ? "#2f97dc" : "#1663c4", c2: dark ? "#c98414" : "#b35a00", c3: dark ? "#b457c9" : "#8c2981", c4: dark ? "#17a087" : "#00876c" };
  }
  /* magma-like scale; 0 fades into the page's surface */
  function lut() {
    const stops = isDark() ? ["#14181e", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"]
      : ["#ffffff", "#fcd9b6", "#f8765c", "#b73779", "#51127c", "#120a2e"];
    const s = stops.map(hex), t = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const u = i / 255 * (s.length - 1), a = Math.min(s.length - 2, Math.floor(u)), f = u - a;
      for (let c = 0; c < 3; c++) t[3 * i + c] = s[a][c] + (s[a + 1][c] - s[a][c]) * f;
    }
    return t;
  }
  function setup(cv, aspect, fixedH) {
    const w = Math.max(160, cv.clientWidth), h = fixedH || Math.round(w * aspect), dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + "px";
    const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
    ctx.font = "12px " + FONT; ctx.lineJoin = "round"; ctx.lineCap = "round";
    return { ctx, w, h };
  }
  /* image from a Float32Array of n0 rows x n1 columns (values 0..1); flipY: row 0 at the bottom */
  function drawField(ctx, box, values, n0, n1, flipY, gamma = 1) {
    const L = lut(), off = document.createElement("canvas"); off.width = n1; off.height = n0;
    const oc = off.getContext("2d"), im = oc.createImageData(n1, n0);
    for (let r = 0; r < n0; r++) for (let c = 0; c < n1; c++) {
      const v = Math.max(0, Math.min(1, values[r * n1 + c])), k = Math.round(255 * (gamma === 1 ? v : Math.pow(v, gamma)));
      const o = 4 * ((flipY ? n0 - 1 - r : r) * n1 + c);
      im.data[o] = L[3 * k]; im.data[o + 1] = L[3 * k + 1]; im.data[o + 2] = L[3 * k + 2]; im.data[o + 3] = 255;
    }
    oc.putImageData(im, 0, 0);
    ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(off, box.x, box.y, box.w, box.h); ctx.restore();
  }
  function text(ctx, x, y, s, color, align = "left", font) {
    ctx.save(); if (font) ctx.font = font; ctx.fillStyle = color; ctx.textAlign = align; ctx.fillText(s, x, y); ctx.restore();
  }
  function arrow(ctx, x0, y0, x1, y1, color, width = 2, head = 8) {
    const a = Math.atan2(y1 - y0, x1 - x0);
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - Math.cos(a) * head * 0.7, y1 - Math.sin(a) * head * 0.7); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - head * Math.cos(a - 0.42), y1 - head * Math.sin(a - 0.42));
    ctx.lineTo(x1 - head * Math.cos(a + 0.42), y1 - head * Math.sin(a + 0.42)); ctx.closePath(); ctx.fill(); ctx.restore();
  }
  /* a frame with ticks; xt / yt: [value, label] pairs in axis units */
  function frame(ctx, box, xr, yr, xt, yt, xlab, ylab, c, yDown) {
    ctx.save(); ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(box.x + 0.5, box.y + 0.5, box.w - 1, box.h - 1);
    ctx.fillStyle = c.muted; ctx.font = "11px " + FONT;
    ctx.textAlign = "center";
    for (const [v, l] of xt || []) { const x = box.x + (v - xr[0]) / (xr[1] - xr[0]) * box.w;
      ctx.textAlign = v === xr[1] ? "right" : (v === xr[0] ? "left" : "center"); ctx.fillText(l, x, box.y + box.h + 14); }
    ctx.textAlign = "right";
    for (const [v, l] of yt || []) { const f = (v - yr[0]) / (yr[1] - yr[0]), y = yDown ? box.y + f * box.h : box.y + box.h - f * box.h; ctx.fillText(l, box.x - 5, y + 4); }
    if (xlab) { ctx.textAlign = "center"; ctx.fillText(xlab, box.x + box.w / 2, box.y + box.h + 29); }
    if (ylab) { ctx.save(); ctx.translate(box.x - 34, box.y + box.h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText(ylab, 0, 0); ctx.restore(); }
    ctx.restore();
  }
  function line(ctx, pts, color, width = 2, dash) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; if (dash) ctx.setLineDash(dash);
    ctx.beginPath(); let on = false;
    for (const p of pts) { if (p === null) { on = false; continue; } if (on) ctx.lineTo(p[0], p[1]); else { ctx.moveTo(p[0], p[1]); on = true; } }
    ctx.stroke(); ctx.restore();
  }
  function dot(ctx, x, y, r, fill, stroke, sw = 1.5) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = sw; ctx.stroke(); } ctx.restore();
  }
  /* call cb when the page theme changes, the element resizes or the web fonts arrive */
  function watch(el, cb) {
    new MutationObserver(cb).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    if (window.ResizeObserver) { let w = 0; new ResizeObserver(() => { if (el.clientWidth !== w) { w = el.clientWidth; cb(); } }).observe(el); }
    if (document.fonts && document.fonts.load) {
      /* the fonts of the canvas text are requested explicitly: nothing in the DOM may have asked for these weights yet */
      Promise.all([].map((f) => document.fonts.load(f, "ηωabc")))
        .then(cb, cb);
    }
  }
  function hashParams() {
    const out = {}; (location.hash || "").replace(/^#/, "").split("&").forEach((p) => { const [k, v] = p.split("="); if (k) out[k] = decodeURIComponent(v || ""); });
    return out;
  }
  /* A labelled range slider; returns { el, value(), set(v) } */
  function slider(parent, label, min, max, step, value, fmt, oninput) {
    const w = document.createElement("label"); w.className = "dt-ctl";
    const s = document.createElement("span"); s.textContent = label;
    const r = document.createElement("input"); r.type = "range"; r.min = min; r.max = max; r.step = step; r.value = value;
    const o = document.createElement("output"); const up = () => { o.textContent = fmt(+r.value); };
    r.addEventListener("input", () => { up(); oninput(+r.value); }); up();
    w.append(s, r, o); parent.append(w);
    return { el: r, value: () => +r.value, set: (v) => { r.value = v; up(); } };
  }
  function select(parent, label, options, value, oninput) {
    const w = document.createElement("label"); w.className = "dt-ctl";
    const s = document.createElement("span"); s.textContent = label;
    const r = document.createElement("select");
    for (const [v, t] of options) { const o = document.createElement("option"); o.value = v; o.textContent = t; r.append(o); }
    r.value = value; r.addEventListener("change", () => oninput(r.value)); w.append(s, r); parent.append(w);
    return { el: r, value: () => r.value, set: (v) => { r.value = v; } };
  }
  function button(parent, label, onclick) {
    const b = document.createElement("button"); b.type = "button"; b.className = "dt-btn"; b.textContent = label;
    b.addEventListener("click", onclick); parent.append(b); return b;
  }
  /* mulberry32 */
  function rng(seed) { return function () { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  root.DTViz = { css, colors, isDark, lut, setup, drawField, text, arrow, frame, line, dot, watch, hashParams, slider, select, button, rng, FONT, MONO };
})(window);
