/* Interactive chart: seconds per iteration and peak GPU memory of the benchmark cases, by version (docs/figures/export_benchmarks.py). */
(function () {
  "use strict";
  const V = window.DTViz;
  const MODES = [["gpu", "arrays on the GPU"], ["stream", "coefficients streamed from host memory"]];
  const STATUS = { oom: "out of memory", timeout: "over 5 minutes", skipped: "not run (an easier case failed)", crashed: "crashed", error: "error", wrong_tree: "error" };
  function caseLabel(c) {
    const p = `K = ${c.K.toLocaleString("en").replace(/,/g, " ")}, ${c.N} × ${c.N}, σ = ${c.sigma}°`;
    return c.title ? `${c.title}: ${p}` : p;
  }
  function init(el, data) {
    const st = { ci: 0, hover: -1 };
    el.innerHTML = "";
    const ctls = document.createElement("div"); ctls.className = "dt-ctls"; el.append(ctls);
    V.select(ctls, "case", data.cases.map((c, i) => [i, caseLabel(c)]), 0, (v) => { st.ci = +v; draw(); });
    const legend = document.createElement("div"); legend.className = "dt-legend"; el.append(legend);
    const wrap = document.createElement("div"); wrap.style.position = "relative"; el.append(wrap);
    const cv = document.createElement("canvas"); cv.setAttribute("role", "img");
    cv.setAttribute("aria-label", "Seconds per iteration and peak GPU memory against diffractom version for the chosen case"); wrap.append(cv);
    const tip = document.createElement("div"); tip.className = "dt-tip"; tip.hidden = true; wrap.append(tip);
    const note = document.createElement("p"); note.className = "dt-panel-note"; note.textContent = data.note + " × marks a failed run (reason written at the first one); a gap means the case was not measured for that version (streaming exists from 1 October on). Hover over a version for its change; the table below lists the numbers."; el.append(note);
    const det = document.createElement("details"); det.className = "dt-table"; det.innerHTML = "<summary>Table of this case</summary><div></div>"; el.append(det);
    const nV = data.versions.length;
    function series(c, mode, key) { return data.versions.map((v) => { const r = c.runs[`${v.sha}|${mode}`]; return r ? r : null; }); }
    function draw() {
      const c = data.cases[st.ci], C = V.colors(), col = { gpu: C.c1, stream: C.c2 };
      legend.innerHTML = MODES.map(([m, l]) => `<span><i style="background:${col[m]};border-radius:${m === "gpu" ? "50%" : "2px"}"></i>${l}</span>`).join("") +
        `<span><i class="x">×</i>failed</span>`;
      const { ctx, w, h } = V.setup(cv, 0.62, Math.max(340, Math.min(460, cv.clientWidth * 0.62)));
      const L = 62, R = 12, top = { x: L, y: 18, w: w - L - R, h: (h - 92) * 0.58 }, bot = { x: L, y: top.y + top.h + 30, w: w - L - R, h: (h - 92) * 0.42 };
      const xs = (i) => top.x + (i + 0.5) / nV * top.w;
      let lo = Infinity, hi = 0, mhi = 0;
      for (const [m] of MODES) for (const r of series(c, m)) if (r && r.s_it) { lo = Math.min(lo, r.s_it); hi = Math.max(hi, r.s_it); if (r.gpu_mib) mhi = Math.max(mhi, r.gpu_mib / 1024); }
      if (!isFinite(lo)) { lo = 0.01; hi = 1; }
      const l0 = Math.floor(Math.log10(lo) * 2) / 2 - 0.1, l1 = Math.ceil(Math.log10(hi) * 2) / 2 + 0.1;
      const ys = (v) => top.y + top.h - (Math.log10(v) - l0) / (l1 - l0) * top.h;
      const mmax = Math.max(2, Math.ceil(mhi / 8) * 8), ym = (v) => bot.y + bot.h - v / mmax * bot.h;
      ctx.save(); ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.fillStyle = C.muted; ctx.font = "11px " + V.FONT; ctx.textAlign = "right";
      for (let e = Math.floor(l0); e <= Math.ceil(l1); e++) for (const m of [1, 2, 5]) { const v = m * 10 ** e, lv = Math.log10(v); if (lv < l0 || lv > l1) continue;
        const y = ys(v); ctx.globalAlpha = m === 1 ? 0.9 : 0.4; ctx.beginPath(); ctx.moveTo(top.x, y); ctx.lineTo(top.x + top.w, y); ctx.stroke(); ctx.globalAlpha = 1;
        ctx.fillText(v >= 1 ? String(v) : v.toPrecision(1), top.x - 6, y + 4); }
      for (let g = 0; g <= mmax; g += mmax / 4) { const y = ym(g); ctx.globalAlpha = 0.5; ctx.beginPath(); ctx.moveTo(bot.x, y); ctx.lineTo(bot.x + bot.w, y); ctx.stroke(); ctx.globalAlpha = 1; ctx.fillText(g.toFixed(0), bot.x - 6, y + 4); }
      ctx.restore();
      V.text(ctx, 4, top.y - 6, "seconds per iteration (log scale)", C.muted, "left", "11px " + V.FONT);
      V.text(ctx, 4, bot.y - 8, "peak GPU memory (GiB; the A40 has 48)", C.muted, "left", "11px " + V.FONT);
      if (st.hover >= 0) { ctx.save(); ctx.fillStyle = V.isDark() ? "rgba(111,211,255,0.08)" : "rgba(22,99,196,0.06)"; ctx.fillRect(xs(st.hover) - top.w / nV / 2, top.y, top.w / nV, bot.y + bot.h - top.y); ctx.restore(); }
      const shown = {};
      for (const [m] of MODES) {
        const s = series(c, m), pts = [], mp = [];
        s.forEach((r, i) => { pts.push(r && r.s_it ? [xs(i), ys(r.s_it)] : null); mp.push(r && r.gpu_mib ? [xs(i), ym(r.gpu_mib / 1024)] : null); });
        V.line(ctx, pts, col[m], 2); V.line(ctx, mp, col[m], 2);
        s.forEach((r, i) => {
          if (!r) return;
          if (r.s_it) { for (const [P] of [[pts[i]], [mp[i]]]) if (P) { if (m === "gpu") V.dot(ctx, P[0], P[1], 4.5, col[m], C.surface, 2); else { ctx.save(); ctx.fillStyle = col[m]; ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.rect(P[0] - 4.2, P[1] - 4.2, 8.4, 8.4); ctx.stroke(); ctx.fill(); ctx.restore(); } } }
          else { const y = top.y + 9 + (m === "gpu" ? 0 : 12); V.text(ctx, xs(i), y + 4, "×", col[m], "center", "600 13px " + V.FONT);
            if (!shown[m]) { shown[m] = true; V.text(ctx, xs(i) + 9, y + 4, STATUS[r.status] || r.status, col[m], "left", "11px " + V.FONT); } }
        });
      }
      ctx.save(); ctx.fillStyle = C.muted; ctx.font = "11px " + V.MONO; ctx.textAlign = "center";
      let last = "", lx = -1e9; data.versions.forEach((v, i) => { const d = v.date.slice(5); if (d !== last && xs(i) - lx > 44) { ctx.fillText(d, xs(i), bot.y + bot.h + 15); lx = xs(i); } last = d; });
      ctx.restore();
      V.text(ctx, top.x + top.w / 2, bot.y + bot.h + 32, "version, oldest to newest (dates: month-day of the first version that day)", C.muted, "center", "11px " + V.FONT);
      cv._geo = { xs, nV, top, bot };
      /* table */
      const rows = data.versions.map((v) => { const g = c.runs[`${v.sha}|gpu`], s = c.runs[`${v.sha}|stream`];
        const f = (r) => !r ? "" : r.s_it ? `${r.s_it.toPrecision(3)} s, ${(r.gpu_mib / 1024).toFixed(1)} GiB` : (STATUS[r.status] || r.status);
        return `<tr><td>${v.date}</td><td><code>${v.sha}</code></td><td>${f(g)}</td><td>${f(s)}</td><td>${v.label}</td></tr>`; }).join("");
      det.querySelector("div").innerHTML = `<table class="table"><thead><tr><th>date</th><th>version</th><th>GPU arrays</th><th>streamed</th><th>change</th></tr></thead><tbody>${rows}</tbody></table>`;
    }
    function hover(e) {
      const g = cv._geo; if (!g) return; const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
      const i = Math.floor((x - g.top.x) / g.top.w * g.nV);
      if (i < 0 || i >= g.nV) { st.hover = -1; tip.hidden = true; draw(); return; }
      st.hover = i; draw();
      const v = data.versions[i], c = data.cases[st.ci], C = V.colors();
      const line = (m, l) => { const q = c.runs[`${v.sha}|${m}`]; return `<div><b>${l}:</b> ${!q ? "not measured" : q.s_it ? `${q.s_it.toPrecision(3)} s per iteration, ${(q.gpu_mib / 1024).toFixed(1)} GiB` : (STATUS[q.status] || q.status)}</div>`; };
      tip.innerHTML = `<div class="dt-tip-h"><code>${v.sha}</code> · ${v.date}</div><div class="dt-tip-l">${v.label}</div>${line("gpu", "GPU arrays")}${line("stream", "streamed")}`;
      tip.hidden = false; const tx = Math.min(Math.max(8, g.xs(i) + 14), r.width - tip.offsetWidth - 8); tip.style.left = tx + "px"; tip.style.top = "8px";
    }
    cv.addEventListener("pointermove", hover); cv.addEventListener("pointerleave", () => { st.hover = -1; tip.hidden = true; draw(); });
    V.watch(el, draw); draw();
  }
  function boot() {
    document.querySelectorAll('[data-widget="benchmarks"]').forEach((el) => {
      const inline = document.getElementById("dt-bench-data");          /* data embedded in the page (screenshot checks) */
      if (inline) { init(el, JSON.parse(inline.textContent)); return; }
      fetch(el.dataset.src).then((r) => r.json()).then((d) => init(el, d)).catch(() => { el.textContent = "The benchmark data could not be loaded."; });
    });
  }
  if (document.readyState !== "loading") boot(); else document.addEventListener("DOMContentLoaded", boot);
})();
