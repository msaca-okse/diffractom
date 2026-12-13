// Vector-Jacobian product of the spot model (pf_mode "spots", operators/pf_spots.cl; this file is compiled after it)
// with respect to the PF parameters, as pf_grad.cl does for the sparse PF: for every entry (r, k, c, p) of the spot
// lists (the entries the spot products visit, spot_bins of every chunk of orientation k at bin r)
//     G = sum_y res[r, y, c P + p] S[r, y, k]                    (S: the batch's projections, (R, My, Kstride))
// times the derivative of the spot's entry, summed per row (r, k); rows_to_orientations (pf_grad.cl) sums the rows.
// With HESS also the Gauss-Newton block of the orientation, sum_y curv[r, y, j] S[r, y, k]^2 q q^T, q = the derivative
// of the ENTRY (the sum over the spots of orientation k, ring p that reach eta bin c at bin r; spots that overlap
// there are summed before the outer product, so the block is exact).
//
// The derivative of a spot's entry (one node s; the cut's boundaries frozen in eta, as the sparse path ignores
// entries entering or leaving the cut): E = (scale / de) amp I, amp = w_s exp(-e), I = int_lo^hi exp(-u^2 / (2 sd^2))
// du over u = eta - phi in the bin (and inside the cut):
//     dI/dphi = g(lo) - g(hi),  dI/dsd = (I - hi g(hi) + lo g(lo)) / sd,  g(u) = exp(-u^2 / (2 sd^2));
//     phi = atan2(y, x), sd = sigma / sqrt(cos(theta) rho), rho^2 = x^2 + y^2, e = (1 - cos psi) / sigma^2,
//     psi = theta + asin(z), scale ~ 1 / sigma^2 (the normalization).
// x, y, z = n.f0, n.f1, n.f2 (the node's rotated frame): a rotation increment w of the orientation gives
// dn = w x n (gradient n x (cx f0 + cy f1 + cz f2)); the eta offset and the axis tilt move the frames (dframes: their
// derivatives per node, (R S, 9)); two-theta moves theta (by half the change) for every axis of the ring.
//
// Output per row (NQ floats): rotation (3), sigma (1), [Hessian block (10)], eta offset (1), axis tilt (2), two-theta
// of every ring (P). Compile-time: SMAX, PF_CUT, [WINDOW_PARALLAX] (as pf_spots.cl), PMAX = P, HESS (0 / 1), LS.

#define NH (HESS ? 10 : 0)
#define Q_ETA (4 + NH)
#define Q_TILT (Q_ETA + 1)
#define Q_TTH (Q_TILT + 2)
#define NQ (Q_TTH + PMAX)

// dq[0..2] rotation, dq[3] sigma, dq[4] eta offset, dq[5..6] axis tilt, dq[7] two-theta (of the ring): the derivatives
// of the entry at eta bin center eta_c of signed pole n at bin r (with its scale; flags: 1 eta, 2 tilt)
inline void spot_entry_grad(float *dq, const float nx, const float ny, const float nz, const float th, const float ct,
                            const float sig, const float inv_sig2, const float scale, const int r, const float eta_c,
                            const float de, const int full, const int flags, __global const float *frames,
                            __global const float *ow, __global const float *dfe, __global const float *dft1,
                            __global const float *dft2)
{
    for (int i = 0; i < 8; ++i) dq[i] = 0.0f;
    const float tth = tan(th);
    for (int s = 0; s < SMAX; ++s) {
        const size_t fo = (size_t)(r * SMAX + s) * 9;
        __global const float *f = frames + fo;
        const float x = nx * f[0] + ny * f[1] + nz * f[2];
        const float y = nx * f[3] + ny * f[4] + nz * f[5];
        const float z = nx * f[6] + ny * f[7] + nz * f[8];
        const float psi = th + asin(clamp(z, -1.0f, 1.0f));
        const float sh = sin(0.5f * psi);
        const float e = 2.0f * sh * sh * inv_sig2;
        if (!(e < PF_CUT)) continue;
        const float r2 = x * x + y * y;
        const float A = ct * sqrt(r2);
        const float amp = ow[s] * exp(-e);
        const float phi = atan2(y, x);
        const float sd = sig * rsqrt(A);
        const float hw = sd * sqrt(2.0f * (PF_CUT - e));
        const float q = 0.70710678118654752f / sd;
        float d = eta_c - phi;
        if (full) d -= TWO_PI * rint(d / TWO_PI);
        const float lo = fmax(d - 0.5f * de, -hw), hi = fmin(d + 0.5f * de, hw);
        if (hi <= lo) continue;
        const float zl = lo * q, zh = hi * q;
        const float fr = (zl > 0.0f) ? erfc(zl) - erfc(zh) : (zh < 0.0f) ? erfc(-zh) - erfc(-zl) : erf(zh) - erf(zl);
        const float I = SQRT_HALF_PI * sd * fr;
        const float gl = exp(-zl * zl), gh = exp(-zh * zh);
        const float W = scale * amp / de;
        const float E = W * I, Bphi = W * (gl - gh), Bsd = W * (I - hi * gh + lo * gl);
        const float ir2 = 1.0f / r2;
        const float sp = sin(psi);
        // dE = cx dx + cy dy + cz dz + (sigma, theta terms)
        const float cx = (-Bphi * y - 0.5f * Bsd * x) * ir2;
        const float cy = (Bphi * x - 0.5f * Bsd * y) * ir2;
        const float cz = -E * sp * inv_sig2 * rsqrt(fmax(1.0f - z * z, 1e-12f));
        const float Vx = cx * f[0] + cy * f[3] + cz * f[6];
        const float Vy = cx * f[1] + cy * f[4] + cz * f[7];
        const float Vz = cx * f[2] + cy * f[5] + cz * f[8];
        dq[0] += ny * Vz - nz * Vy;
        dq[1] += nz * Vx - nx * Vz;
        dq[2] += nx * Vy - ny * Vx;
        dq[3] += (Bsd + 2.0f * E * e - 2.0f * E) / sig;
        dq[7] += 0.5f * (0.5f * Bsd * tth - E * sp * inv_sig2);
        if (flags & 1) {
            __global const float *g = dfe + fo;
            dq[4] += cx * (nx * g[0] + ny * g[1] + nz * g[2]) + cy * (nx * g[3] + ny * g[4] + nz * g[5])
                     + cz * (nx * g[6] + ny * g[7] + nz * g[8]);
        }
        if (flags & 2) {
            __global const float *g = dft1 + fo;
            dq[5] += cx * (nx * g[0] + ny * g[1] + nz * g[2]) + cy * (nx * g[3] + ny * g[4] + nz * g[5])
                     + cz * (nx * g[6] + ny * g[7] + nz * g[8]);
            g = dft2 + fo;
            dq[6] += cx * (nx * g[0] + ny * g[1] + nz * g[2]) + cy * (nx * g[3] + ny * g[4] + nz * g[5])
                     + cz * (nx * g[6] + ny * g[7] + nz * g[8]);
        }
    }
}

// whether eta bin c (canonical) is one of the nb bins from ca (unwrapped) of a chunk
inline int chunk_has(const int c, const int ca, const int nb, const int C, const int full)
{
    int o = c - ca;
    if (full) o = ((o % C) + C) % C;
    return o >= 0 && o < nb;
}

// One work-group per row (r, k) of a batch: range (R Kb LS), local (LS). The active chunks of orientation k at bin r
// (at most 2 A: one per signed pole) are listed in local memory (in list order), then their entries are enumerated,
// LS at a time.
__kernel void spots_param_vjp(
    __global const int *aptr, __global const ushort *aa, __global const ushort *ar, __global const short *ac0,
    __global const uchar *anr,
    __global const float *res, __global const float *curv, __global const float *sino,
    __global const float *dfe, __global const float *dft1, __global const float *dft2, __global float *out,
    const int My, const int Kb, const int Kstride, const int k0, const int C, const int P, const int NR, const int LC,
    const float e_lo, const float de, const int full, const int flags,
    SPOT_ARGS, __local float *lS, __local int *lch, __local int *lca, __local int *lnb, __local float *lsc,
    __local int *lpe, __global const int *omegas, const int use_om
#ifdef CELLS
    , __global const long *colptr, __global const ushort *col_y, __global const int *col_c, __global const long *cdelta,
    __global const float *pwg, const int use_pwg, __global const float *pcurv, const int use_pc
#endif
    )
{
    __local float red[LS];
    __local int lpre[LS];
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    // use_om: the rows of the angle subset omegas only (row rs of res, curv, sino and out = angle omegas[rs])
    const int rs = row / Kb, k = row - (row / Kb) * Kb, kg = k0 + k;
    const int r = use_om ? omegas[rs] : rs;
    const int CP = C * P;
    for (int y = lid; y < My; y += LS) lS[y] = sino[((size_t)rs * My + y) * Kstride + k];
#ifdef CELLS
    barrier(CLK_LOCAL_MEM_FENCE);
    float ssum = 0.0f;
    const long cdl = cdelta[rs];
    if (use_pwg) {
        float part = 0.0f;
        for (int y = lid; y < My; y += LS) part += lS[y];
        red[lid] = part;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int h = LS / 2; h > 0; h >>= 1) {
            if (lid < h) red[lid] += red[lid + h];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        ssum = red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#endif

    // the active chunks, compacted in list order
    const int ea = aptr[k + 1];
    const int ib = lower_bound_us(ar, aptr[k], ea, r - NR + 1);
    const int ie = lower_bound_us(ar, ib, ea, r + 1);
    int na = 0;
    for (int i0 = ib; i0 < ie; i0 += LS) {
        const int i = i0 + lid;
        int nb = 0, ca = 0;
        float sc = 0.0f;
        if (i < ie && r - (int)ar[i] < (int)anr[i]) {
            spot_t sp;
            const int as = aa[i];
            spot_setup(&sp, kg, as & 0x7fff, as >> 15, r, P, SPOT_PASS);
            if (sp.active) {
                const int2 cr = spot_bins(&sp, ac0[i], LC, C, e_lo, de, full);
                nb = max(0, cr.y - cr.x + 1);
                ca = cr.x;
                sc = sp.scale;
            }
        }
        lpre[lid] = nb > 0 ? 1 : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int o = 1; o < LS; o <<= 1) {
            const int add = lid >= o ? lpre[lid - o] : 0;
            barrier(CLK_LOCAL_MEM_FENCE);
            lpre[lid] += add;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (nb > 0) {
            const int pos = na + lpre[lid] - 1;
            lch[pos] = i; lca[pos] = ca; lnb[pos] = nb; lsc[pos] = sc;
        }
        na += lpre[LS - 1];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        int t = 0;
        for (int j = 0; j < na; ++j) { t += lnb[j]; lpe[j] = t; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int T = na > 0 ? lpe[na - 1] : 0;

    const float sinv = inv_sigma2[kg];
    const float sig = sigma[kg];
    float acc[NQ];
    for (int q = 0; q < NQ; ++q) acc[q] = 0.0f;
    for (int t = lid; t < T; t += LS) {
        int lo = 0, hi = na - 1;                       // chunk j: the first with lpe[j] > t
        while (lo < hi) {
            const int m = (lo + hi) >> 1;
            if (lpe[m] > t) hi = m; else lo = m + 1;
        }
        const int j = lo;
        const int cc = lca[j] + t - (j ? lpe[j - 1] : 0);
        const int c = full ? ((cc % C) + C) % C : cc;
        const int as = aa[lch[j]];
        const int a = as & 0x7fff;
        const int p = ax_ring[a];
        const float sg = (as >> 15) ? -1.0f : 1.0f;
        __global const float *n = poles + ((size_t)kg * A + a) * 3;
        const float eta_c = e_lo + ((float)c + 0.5f) * de;
        float G = 0.0f, Hs = 0.0f;
#ifdef CELLS
        {
            const int jj = c * P + p;
            if (use_pwg) G = pwg[jj] * ssum;
#if HESS
            if (use_pc)
                for (int y = 0; y < My; ++y) Hs += pcurv[(size_t)y * CP + jj] * lS[y] * lS[y];
#endif
            for (long cc = colptr[(size_t)r * CP + jj]; cc < colptr[(size_t)r * CP + jj + 1]; ++cc) {
                const float sv = lS[col_y[cc]];
                const long t = (long)col_c[cc] + cdl;
                G += res[t] * sv;
#if HESS
                Hs += curv[t] * sv * sv;
#endif
            }
        }
#else
        for (int y = 0; y < My; ++y) {
            const size_t di = ((size_t)rs * My + y) * CP + (size_t)c * P + p;
            G += res[di] * lS[y];
#if HESS
            Hs += curv[di] * lS[y] * lS[y];
#endif
        }
#endif
        float dq[8];
        spot_entry_grad(dq, sg * n[0], sg * n[1], sg * n[2], ax_th[a], ax_ct[a], sig, sinv, lsc[j], r, eta_c, de,
                        full, flags, frames, ow, dfe, dft1, dft2);
        acc[0] += G * dq[0]; acc[1] += G * dq[1]; acc[2] += G * dq[2]; acc[3] += G * dq[3];
        acc[Q_ETA] += G * dq[4];
        acc[Q_TILT] += G * dq[5];
        acc[Q_TILT + 1] += G * dq[6];
        for (int pp = 0; pp < PMAX; ++pp) if (pp == p) acc[Q_TTH + pp] += G * dq[7];
#if HESS
        // q of the entry: this spot's plus those of the other spots of ring p that reach bin c
        float qt0 = dq[0], qt1 = dq[1], qt2 = dq[2], qt3 = dq[3];
        for (int jj = 0; jj < na; ++jj) {
            if (jj == j || !chunk_has(c, lca[jj], lnb[jj], C, full)) continue;
            const int as2 = aa[lch[jj]];
            const int a2 = as2 & 0x7fff;
            if (ax_ring[a2] != p) continue;
            const float sg2 = (as2 >> 15) ? -1.0f : 1.0f;
            __global const float *n2 = poles + ((size_t)kg * A + a2) * 3;
            float dq2[8];
            spot_entry_grad(dq2, sg2 * n2[0], sg2 * n2[1], sg2 * n2[2], ax_th[a2], ax_ct[a2], sig, sinv, lsc[jj], r,
                            eta_c, de, full, 0, frames, ow, dfe, dft1, dft2);
            qt0 += dq2[0]; qt1 += dq2[1]; qt2 += dq2[2]; qt3 += dq2[3];
        }
        // sum over the entry's spots of q_spot qt^T (symmetrized) = qt qt^T
        const float h = 0.5f * Hs;
        acc[4] += Hs * dq[0] * qt0;
        acc[5] += h * (dq[0] * qt1 + qt0 * dq[1]);
        acc[6] += h * (dq[0] * qt2 + qt0 * dq[2]);
        acc[7] += h * (dq[0] * qt3 + qt0 * dq[3]);
        acc[8] += Hs * dq[1] * qt1;
        acc[9] += h * (dq[1] * qt2 + qt1 * dq[2]);
        acc[10] += h * (dq[1] * qt3 + qt1 * dq[3]);
        acc[11] += Hs * dq[2] * qt2;
        acc[12] += h * (dq[2] * qt3 + qt2 * dq[3]);
        acc[13] += Hs * dq[3] * qt3;
#endif
    }
    for (int q = 0; q < NQ; ++q) {
        red[lid] = acc[q];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int h = LS / 2; h > 0; h >>= 1) {
            if (lid < h) red[lid] += red[lid + h];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) out[(size_t)row * NQ + q] = red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
