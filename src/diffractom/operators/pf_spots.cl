// PF products with the PF matrix computed from spot parameters (pf_mode "spots", pf_spots.py).
//
// A signed pole n (= +-poles[k, a]) of ring p, Bragg angle theta, at an omega quadrature node with the frame
// (d0, d90, p0) rotated like the probed directions: x, y, z = n.d0, n.d90, n.p0 and
//     n.v(eta) = A cos(eta - phi) - B,   A = cos(theta) sqrt(x^2 + y^2),  B = sin(theta) z,  phi = atan2(y, x).
// With x^2 + y^2 + z^2 = 1 the closest approach to the cone is psi = theta + asin(z) (n.v = cos psi at eta = phi), and
// the kernel exp(-(1 - n.v) / sigma^2) of the exact operator is exp(-e) exp(-A (1 - cos(eta - phi)) / sigma^2),
// e = (1 - cos psi) / sigma^2. Here the eta factor is the Gaussian of the same width, sd = sigma / sqrt(A), cut where the
// exact kernel is cut (e + (eta - phi)^2 / (2 sd^2) = PF_CUT), and integrated over the eta bin in closed form (erf):
//     pf[r, k, c, p] = norm_k count_a [intens_p] [kfac_kp] sum_s w_s exp(-e_s) (1/d_eta) int_bin(c) exp(-(eta - phi_s)^2 / (2 sd_s^2))
// summed over the spots (signed poles) of ring p, s over the omega nodes of bin r (weights w_s, summing to 1).
//
// A spot is listed in chunks of at most NR consecutive omega bins (r_lo .. r_lo + nr - 1) with c0, the eta bin of phi at
// the chunk's center angle. The entries of a chunk are those with |c - c0| <= LC (circular for a full eta range; LC < 0:
// every c). Both products visit exactly these entries and evaluate them with the same function (spot_entry), so the
// adjoint is the transpose of the forward. FP_CONTRACT OFF: the same arithmetic in both kernels.
#pragma OPENCL FP_CONTRACT OFF
#ifndef PF_CUT
#define PF_CUT 6.0f
#endif
#ifndef SPMM_TY
#define SPMM_TY 24
#endif
#ifndef SMAX
#define SMAX 1
#endif
#define TWO_PI 6.283185307179586f
#define SQRT_HALF_PI 1.2533141373155003f

typedef struct {
    float amp[SMAX], phi[SMAX], sd[SMAX], hw[SMAX], q[SMAX];
    float scale;
    int active;
} spot_t;

// the node parameters of signed pole n at omega bin r (frames (R * S, 9), node weights ow (S,))
inline void spot_nodes(spot_t *sp, float nx, float ny, float nz, float th, float ct, float sig, float inv_sig2,
                       __global const float *frames, __global const float *ow, int r)
{
    sp->active = 0;
    for (int s = 0; s < SMAX; ++s) {
        __global const float *f = frames + (r * SMAX + s) * 9;
        const float x = nx * f[0] + ny * f[1] + nz * f[2];
        const float y = nx * f[3] + ny * f[4] + nz * f[5];
        const float z = nx * f[6] + ny * f[7] + nz * f[8];
        const float psi = th + asin(clamp(z, -1.0f, 1.0f));
        const float sh = sin(0.5f * psi);
        const float e = 2.0f * sh * sh * inv_sig2;
        sp->amp[s] = 0.0f;
        sp->phi[s] = 0.0f;
        sp->sd[s] = 1.0f;
        sp->hw[s] = 0.0f;
        sp->q[s] = 0.0f;
        if (e < PF_CUT) {
            const float A = ct * sqrt(x * x + y * y);
            sp->amp[s] = ow[s] * exp(-e);
            sp->phi[s] = atan2(y, x);
            sp->sd[s] = sig * rsqrt(A);
            sp->hw[s] = sp->sd[s] * sqrt(2.0f * (PF_CUT - e));
            sp->q[s] = 0.70710678118654752f / sp->sd[s];
            sp->active = 1;
        }
    }
}

// the entry of eta bin c (center eta_c) of the spot (one body for private and local copies: the same arithmetic)
#define SPOT_ENTRY_BODY                                                                                              \
    float v = 0.0f;                                                                                                  \
    for (int s = 0; s < SMAX; ++s) {                                                                                 \
        if (sp->amp[s] == 0.0f) continue;                                                                            \
        float d = eta_c - sp->phi[s];                                                                                \
        if (full) d -= TWO_PI * rint(d / TWO_PI);                                                                    \
        const float lo = fmax(d - 0.5f * de, -sp->hw[s]);                                                            \
        const float hi = fmin(d + 0.5f * de, sp->hw[s]);                                                             \
        if (hi <= lo) continue;                                                                                      \
        const float zl = lo * sp->q[s], zh = hi * sp->q[s];                                                          \
        const float fr = (zl > 0.0f) ? erfc(zl) - erfc(zh) : (zh < 0.0f) ? erfc(-zh) - erfc(-zl) : erf(zh) - erf(zl); \
        v += sp->amp[s] * sp->sd[s] * fr;                                                                            \
    }                                                                                                                \
    return sp->scale * v * (SQRT_HALF_PI / de);

inline float spot_entry(const spot_t *sp, float eta_c, float de, int full) { SPOT_ENTRY_BODY }
inline float spot_entry_l(__local const spot_t *sp, float eta_c, float de, int full) { SPOT_ENTRY_BODY }

// WINDOW_PARALLAX (set_window_parallax; the block of pf_entry in pf_generate.cl): the fraction of the radial profile of
// axis a inside the window of its ring at the mean depth of orientation kg along the beam at bin r (wp_b[r]), widened by
// the depth variance. It depends on (kg, r, a) only: one factor on the scale of both signed spots of the axis, the same
// arithmetic as pf_entry (forward and adjoint evaluate it with this one function).
#ifdef WINDOW_PARALLAX
#define WP_DECL , __global const float2 *wp_pos, __global const float4 *wp_cov, __global const float2 *wp_b, \
                __global const float4 *wp_ax, __global const float2 *wp_ch, const float wp_invD, const float wp_eta
#define WP_PASS , wp_pos, wp_cov, wp_b, wp_ax, wp_ch, wp_invD, wp_eta
inline float wp_fraction(int kg, int r, int a, int p, __global const float2 *wp_pos, __global const float4 *wp_cov,
                         __global const float2 *wp_b, __global const float4 *wp_ax, __global const float2 *wp_ch,
                         const float wp_invD, const float wp_eta)
{
    const float2 wb = wp_b[r], wq = wp_pos[kg];
    const float4 wc = wp_cov[kg];
    const float wx = wq.x * wb.x + wq.y * wb.y;
    const float wvar = wc.x * wb.x * wb.x + 2.0f * wc.y * wb.x * wb.y + wc.z * wb.y * wb.y;
    const float2 wlh = wp_ch[p];
    const float4 aw = wp_ax[a];
    const float sh = aw.x - wx * wp_invD * aw.y;
    const float g = aw.y * wp_invD;
    const float is = rsqrt(2.0f * (aw.z + g * g * wvar));
    const float zh = (wlh.y - sh) * is, zl = (wlh.x - sh) * is;
    float fr = (zl > 0.0f) ? 0.5f * (erfc(zl) - erfc(zh)) : (zh < 0.0f) ? 0.5f * (erfc(-zh) - erfc(-zl))
                                                    : 0.5f * (erf(zh) - erf(zl));
    if (wp_eta > 0.0f)
        fr = (1.0f - wp_eta) * fr + wp_eta * (atan((wlh.y - sh) / aw.w) - atan((wlh.x - sh) / aw.w)) * 0.31830988618f;
    return fr;
}
#else
#define WP_DECL
#define WP_PASS
#endif

// spot (orientation kg, axis a, sign) at omega bin r: node parameters and the entry scale
inline void spot_setup(spot_t *sp, int kg, int a, int sgn, int r, int P,
                       __global const float *poles, int A, __global const float *ax_th, __global const float *ax_ct,
                       __global const float *ax_count, __global const int *ax_ring, __global const float *sigma,
                       __global const float *inv_sigma2, __global const float *norm, __global const float *intens,
                       const int normalized, __global const float *kfac, const int use_kfac,
                       __global const float *frames, __global const float *ow WP_DECL)
{
    __global const float *n = poles + ((long)kg * A + a) * 3;
    const float s = sgn ? -1.0f : 1.0f;
    spot_nodes(sp, s * n[0], s * n[1], s * n[2], ax_th[a], ax_ct[a], sigma[kg], inv_sigma2[kg], frames, ow, r);
    const int p = ax_ring[a];
    float scale = norm[kg] * ax_count[a];
    if (!normalized) scale *= intens[p];
    if (use_kfac) scale *= kfac[(long)kg * P + p];
#ifdef WINDOW_PARALLAX
    if (sp->active) scale *= wp_fraction(kg, r, a, p, wp_pos, wp_cov, wp_b, wp_ax, wp_ch, wp_invD, wp_eta);
#endif
    sp->scale = scale;
}

#define SPOT_ARGS __global const float *poles, const int A, __global const float *ax_th, __global const float *ax_ct, \
    __global const float *ax_count, __global const int *ax_ring, __global const float *sigma, \
    __global const float *inv_sigma2, __global const float *norm, __global const float *intens, const int normalized, \
    __global const float *kfac, const int use_kfac, __global const float *frames, __global const float *ow WP_DECL
#define SPOT_PASS poles, A, ax_th, ax_ct, ax_count, ax_ring, sigma, inv_sigma2, norm, intens, normalized, kfac, use_kfac, \
    frames, ow WP_PASS

// eta bins [b.x, b.y] of the spot's support (|eta_c - phi_s| < hw_s + de / 2 at some node), unwrapped about c0 and
// cut to the chunk's window [c0 - LC, c0 + LC] (LC < 0: all C bins; not full: [0, C - 1]). Outside it every entry
// is 0, so the trimmed loops visit the same non-zero entries as the window loops.
inline int2 spot_bins(const spot_t *sp, int c0, int LC, int C, float e_lo, float de, int full)
{
    float ref = 0.0f, lo = 0.0f, hi = -1.0f;
    int first = 1;
    for (int s = 0; s < SMAX; ++s) {
        if (sp->amp[s] == 0.0f) continue;
        float ph = sp->phi[s];
        if (first) ref = ph;
        else ph = ref + (ph - ref - TWO_PI * rint((ph - ref) / TWO_PI));
        const float a = ph - sp->hw[s], b = ph + sp->hw[s];
        lo = first ? a : fmin(lo, a);
        hi = first ? b : fmax(hi, b);
        first = 0;
    }
    if (first) return (int2)(0, -1);
    int ca = (int)floor((lo - e_lo) / de) - 1, cb = (int)floor((hi - e_lo) / de) + 1;
    if (full) {
        if (cb - ca + 1 > C) cb = ca + C - 1;
        if (LC < 0) {
            const int m = (int)floor((float)ca / (float)C);
            ca -= m * C; cb -= m * C;
        } else {
            const int m = (int)rint((0.5f * (float)(ca + cb) - (float)c0) / (float)C);
            ca -= m * C; cb -= m * C;
        }
    }
    if (LC >= 0) { ca = max(ca, c0 - LC); cb = min(cb, c0 + LC); }
    if (!full) { ca = max(ca, 0); cb = min(cb, C - 1); }
    return (int2)(ca, cb);
}


// SPOTS_EDGE: the entries of a run of eta bins from the profile's integral at the bin edges, each edge evaluated
// once (one erf per bin and node instead of two). Edge e (canonical: e mod C for a full circle, so both products
// evaluate every edge with the same arithmetic) at eta = e_lo + e de; F[s] = erf(clamp(eta - phi_s, -hw_s, hw_s) q_s).
inline void spot_edge(const spot_t *sp, int e, int C, float e_lo, float de, int full, float *F)
{
    if (full) e = ((e % C) + C) % C;
    const float eta = e_lo + (float)e * de;
    for (int s = 0; s < SMAX; ++s) {
        float d = eta - sp->phi[s];
        if (full) d -= TWO_PI * rint(d / TWO_PI);
        d = clamp(d, -sp->hw[s], sp->hw[s]);
        F[s] = erf(d * sp->q[s]);
    }
}

inline float spot_bin(const spot_t *sp, const float *F0, const float *F1, float de)
{
    float v = 0.0f;
    for (int s = 0; s < SMAX; ++s)
        if (sp->amp[s] != 0.0f) v += sp->amp[s] * sp->sd[s] * (F1[s] - F0[s]);
    return sp->scale * v * (SQRT_HALF_PI / de);
}

// first index i in [b, e) with key[i] >= v (keys ascending)
inline int lower_bound_s(__global const short *key, int b, int e, int v)
{
    while (b < e) {
        const int m = (b + e) >> 1;
        if ((int)key[m] < v) b = m + 1; else e = m;
    }
    return b;
}

inline int lower_bound_us(__global const ushort *key, int b, int e, int v)
{
    while (b < e) {
        const int m = (b + e) >> 1;
        if ((int)key[m] < v) b = m + 1; else e = m;
    }
    return b;
}

// data[r, y, j] += sum over the chunks covering (r, c, p): entry * sino[rs, y, k]      j = c P + p
// chunks of the batch in buckets (r_lo, p) (bptr), sorted by c0 within a bucket
// range (round_up(C P, ls), ceil(My / SPMM_TY), Rs); rs: subset row (use_om: r = omegas[rs], sino compact) or r
__kernel void spots_forward(
    __global const float *sino, __global float *data,
    __global const int *bptr, __global const int *fk, __global const ushort *fa, __global const short *fc0,
    __global const uchar *fnr,
    __global const int *omegas, const int use_om, const int data_compact,
    const int My, const int C, const int P, const int Kstride, const int k0, const int NR, const int LC,
    const float e_lo, const float de, const int full,
    SPOT_ARGS)
{
    const int j = get_global_id(0);
    const int y0 = get_group_id(1) * SPMM_TY;
    const int rs = get_group_id(2);
    if (j >= C * P) return;
    const int r = use_om ? omegas[rs] : rs;
    const int ny = min(SPMM_TY, My - y0);
    const int c = j / P, p = j % P;
    const float eta_c = e_lo + ((float)c + 0.5f) * de;
    const size_t sline0 = (size_t)rs * My + y0, dline0 = (size_t)(data_compact ? rs : r) * My + y0;
    float acc[SPMM_TY];
    #pragma unroll
    for (int t = 0; t < SPMM_TY; ++t) acc[t] = 0.0f;
    int any = 0;
    // the c0 windows: [c - LC, c + LC], circular for a full eta range (at most two ranges); LC < 0: everything
    int w0[2], w1[2], nw;
    if (LC < 0) { w0[0] = -32768; w1[0] = 32767; nw = 1; }
    else if (!full) { w0[0] = c - LC; w1[0] = c + LC; nw = 1; }
    else if (c - LC < 0) { w0[0] = 0; w1[0] = c + LC; w0[1] = c - LC + C; w1[1] = C - 1; nw = 2; }
    else if (c + LC >= C) { w0[0] = c - LC; w1[0] = C - 1; w0[1] = 0; w1[1] = c + LC - C; nw = 2; }
    else { w0[0] = c - LC; w1[0] = c + LC; nw = 1; }
    for (int d = 0; d < NR; ++d) {
        const int rl = r - d;
        if (rl < 0) break;
        const int b0 = bptr[rl * P + p], b1 = bptr[rl * P + p + 1];
        for (int w = 0; w < nw; ++w) {
            for (int i = lower_bound_s(fc0, b0, b1, w0[w]); i < b1 && (int)fc0[i] <= w1[w]; ++i) {
                if (d >= (int)fnr[i]) continue;
                const int k = fk[i];
                const int as = fa[i];
                spot_t sp;
                spot_setup(&sp, k0 + k, as & 0x7fff, as >> 15, r, P, SPOT_PASS);
                if (!sp.active) continue;
                const float v = spot_entry(&sp, eta_c, de, full);
                if (v == 0.0f) continue;
                any = 1;
                #pragma unroll
                for (int t = 0; t < SPMM_TY; ++t)
                    if (t < ny) acc[t] += v * sino[(sline0 + t) * Kstride + k];
            }
        }
    }
    if (any) {
        #pragma unroll
        for (int t = 0; t < SPMM_TY; ++t)
            if (t < ny) data[(dline0 + t) * (size_t)(C * P) + j] += acc[t];
    }
}

// sino[rs, y, k] = alpha * sum over the chunks of k covering r and their c window: entry * data[r, y, c P + p]
// chunks of orientation k (aptr), sorted by r_lo; range (round_up(Kb, ls), ceil(My / SPMM_TY), Rs)
__kernel void spots_adjoint(
    __global const float *data, __global float *sino, const float alpha,
    __global const int *aptr, __global const ushort *aa, __global const ushort *ar, __global const short *ac0,
    __global const uchar *anr,
    __global const int *omegas, const int use_om, const int data_compact,
    const int My, const int C, const int P, const int Kstride, const int Kb, const int k0, const int NR, const int LC,
    const float e_lo, const float de, const int full,
    SPOT_ARGS)
{
    const int k = get_global_id(0);
    const int y0 = get_group_id(1) * SPMM_TY;
    const int rs = get_group_id(2);
    if (k >= Kb) return;
    const int r = use_om ? omegas[rs] : rs;
    const int ny = min(SPMM_TY, My - y0);
    const size_t sline0 = (size_t)rs * My + y0, dline0 = (size_t)(data_compact ? rs : r) * My + y0;
    const int CP = C * P;
    float acc[SPMM_TY];
    #pragma unroll
    for (int t = 0; t < SPMM_TY; ++t) acc[t] = 0.0f;
    const int e = aptr[k + 1];
    for (int i = lower_bound_us(ar, aptr[k], e, r - NR + 1); i < e && (int)ar[i] <= r; ++i) {
        if (r - (int)ar[i] >= (int)anr[i]) continue;
        const int as = aa[i];
        const int a = as & 0x7fff;
        spot_t sp;
        spot_setup(&sp, k0 + k, a, as >> 15, r, P, SPOT_PASS);
        if (!sp.active) continue;
        const int p = ax_ring[a];
#ifdef SPOTS_TRIM
        const int2 cr = spot_bins(&sp, ac0[i], LC, C, e_lo, de, full);
        for (int cc = cr.x; cc <= cr.y; ++cc) {
            const int c = full ? ((cc % C) + C) % C : cc;
#else
        const int c0 = ac0[i];
        int ca, cb;
        if (LC < 0) { ca = 0; cb = C - 1; }
        else { ca = c0 - LC; cb = c0 + LC; if (!full) { ca = max(ca, 0); cb = min(cb, C - 1); } }
        for (int cc = ca; cc <= cb; ++cc) {
            const int c = (full && LC >= 0) ? ((cc % C) + C) % C : cc;
#endif
            const float v = spot_entry(&sp, e_lo + ((float)c + 0.5f) * de, de, full);
            if (v == 0.0f) continue;
            const size_t jj = (size_t)c * P + p;
            #pragma unroll
            for (int t = 0; t < SPMM_TY; ++t)
                if (t < ny) acc[t] += v * data[(dline0 + t) * CP + jj];
        }
    }
    #pragma unroll
    for (int t = 0; t < SPMM_TY; ++t)
        if (t < ny) sino[(sline0 + t) * Kstride + k] = alpha * acc[t];
}

// spots_forward with the spot parameters shared by a work-group: group (c tile of get_local_size(0) eta bins, y tile,
// rs * P + p). The candidate chunks of the tile (c0 within LC of a bin of the tile) are set up once per tile, in local
// memory (TILE = local size of them at a time), instead of once per eta bin. Same entries as spots_forward.
__kernel void spots_forward_tiled(
    __global const float *sino, __global float *data,
    __global const int *bptr, __global const int *fk, __global const ushort *fa, __global const short *fc0,
    __global const uchar *fnr,
    __global const int *omegas, const int use_om, const int data_compact,
    const int My, const int C, const int P, const int Kstride, const int k0, const int NR, const int LC,
    const float e_lo, const float de, const int full,
    SPOT_ARGS, __local spot_t *lsp, __local int *lk, __local int *lc0)
{
    const int lid = get_local_id(0), ls = get_local_size(0);
    const int ca = get_group_id(0) * ls, cb = min(ca + ls, C) - 1;
    const int c = ca + lid;
    const int y0 = get_group_id(1) * SPMM_TY;
    const int rs = get_group_id(2) / P, p = get_group_id(2) % P;
    const int r = use_om ? omegas[rs] : rs;
    const int ny = min(SPMM_TY, My - y0);
    const float eta_c = e_lo + ((float)c + 0.5f) * de;
    const size_t sline0 = (size_t)rs * My + y0, dline0 = (size_t)(data_compact ? rs : r) * My + y0;
    float acc[SPMM_TY];
    #pragma unroll
    for (int t = 0; t < SPMM_TY; ++t) acc[t] = 0.0f;
    int any = 0;
    // c0 ranges of the tile's candidates
    int w0[2], w1[2], nw;
    if (LC < 0 || (full && (cb - ca) + 2 * LC + 1 >= C)) { w0[0] = -32768; w1[0] = 32767; nw = 1; }
    else if (!full) { w0[0] = ca - LC; w1[0] = cb + LC; nw = 1; }
    else if (ca - LC < 0) { w0[0] = 0; w1[0] = cb + LC; w0[1] = ca - LC + C; w1[1] = C - 1; nw = 2; }
    else if (cb + LC >= C) { w0[0] = ca - LC; w1[0] = C - 1; w0[1] = 0; w1[1] = cb + LC - C; nw = 2; }
    else { w0[0] = ca - LC; w1[0] = cb + LC; nw = 1; }
    for (int d = 0; d < NR; ++d) {
        const int rl = r - d;
        if (rl < 0) break;
        const int b0 = bptr[rl * P + p], b1 = bptr[rl * P + p + 1];
        for (int w = 0; w < nw; ++w) {
            const int i0 = lower_bound_s(fc0, b0, b1, w0[w]);
            const int i1 = lower_bound_s(fc0, i0, b1, w1[w] + 1);
            for (int it = i0; it < i1; it += ls) {
                const int i = it + lid;
                int ok = 0;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (i < i1 && d < (int)fnr[i]) {
                    spot_t sp;
                    const int as = fa[i];
                    spot_setup(&sp, k0 + fk[i], as & 0x7fff, as >> 15, r, P, SPOT_PASS);
                    ok = sp.active;
                    lsp[lid] = sp;
                    lk[lid] = fk[i];
                    lc0[lid] = fc0[i];
                }
                if (!ok) lk[lid] = -1;
                barrier(CLK_LOCAL_MEM_FENCE);
                const int n = min(ls, i1 - it);
                if (c <= cb) {
                    for (int u = 0; u < n; ++u) {
                        const int k = lk[u];
                        if (k < 0) continue;
                        int dc = c - lc0[u];
                        if (full && LC >= 0) { dc = abs(dc); dc = min(dc, C - dc); }
                        if (LC >= 0 && abs(dc) > LC) continue;
                        const float v = spot_entry_l(lsp + u, eta_c, de, full);
                        if (v == 0.0f) continue;
                        any = 1;
                        #pragma unroll
                        for (int t = 0; t < SPMM_TY; ++t)
                            if (t < ny) acc[t] += v * sino[(sline0 + t) * Kstride + k];
                    }
                }
            }
        }
    }
    if (c <= cb && any) {
        #pragma unroll
        for (int t = 0; t < SPMM_TY; ++t)
            if (t < ny) data[(dline0 + t) * (size_t)(C * P) + (size_t)c * P + p] += acc[t];
    }
}

// spots_adjoint with the entries of (k, r) computed once and kept in local memory (E per work-item, lane-private
// slots: no barriers), then applied to every y tile of the group's y range [yb, ye); more than E entries: further
// passes (recomputing the skipped ones), added to the output. Trimmed eta loops (spot_bins). Range
// (round_up(Kb, ls), n_ygroups, Rs); YPG translations per group.
__kernel void spots_adjoint_l(
    __global const float *data, __global float *sino, const float alpha,
    __global const int *aptr, __global const ushort *aa, __global const ushort *ar, __global const short *ac0,
    __global const uchar *anr,
    __global const int *omegas, const int use_om, const int data_compact,
    const int My, const int C, const int P, const int Kstride, const int Kb, const int k0, const int NR, const int LC,
    const float e_lo, const float de, const int full,
    SPOT_ARGS, const int E, const int YPG, __local float *lv, __local int *lj)
{
    const int lid = get_local_id(0), ls = get_local_size(0);
    const int k = get_global_id(0);
    const int yb = get_group_id(1) * YPG, ye = min(My, yb + YPG);
    const int rs = get_group_id(2);
    if (k >= Kb) return;
    const int r = use_om ? omegas[rs] : rs;
    const size_t sline = (size_t)rs * My, dline = (size_t)(data_compact ? rs : r) * My;
    const int CP = C * P;
    const int e = aptr[k + 1];
    const int ib = lower_bound_us(ar, aptr[k], e, r - NR + 1);
    for (int skip = 0;; skip += E) {
        int n = 0, seen = 0, more = 0;
        for (int i = ib; i < e && (int)ar[i] <= r && !more; ++i) {
            if (r - (int)ar[i] >= (int)anr[i]) continue;
            const int as = aa[i];
            const int a = as & 0x7fff;
            spot_t sp;
            spot_setup(&sp, k0 + k, a, as >> 15, r, P, SPOT_PASS);
            if (!sp.active) continue;
            const int p = ax_ring[a];
            const int2 cr = spot_bins(&sp, ac0[i], LC, C, e_lo, de, full);
            for (int cc = cr.x; cc <= cr.y; ++cc) {
                const int c = full ? ((cc % C) + C) % C : cc;
                const float v = spot_entry(&sp, e_lo + ((float)c + 0.5f) * de, de, full);
                if (v == 0.0f) continue;
                if (seen++ < skip) continue;
                if (n == E) { more = 1; break; }
                lv[n * ls + lid] = v;
                lj[n * ls + lid] = c * P + p;
                ++n;
            }
        }
        for (int y0 = yb; y0 < ye; y0 += SPMM_TY) {
            const int ny = min(SPMM_TY, ye - y0);
            float acc[SPMM_TY];
            #pragma unroll
            for (int t = 0; t < SPMM_TY; ++t) acc[t] = 0.0f;
            for (int u = 0; u < n; ++u) {
                const float v = lv[u * ls + lid];
                __global const float *dp = data + (dline + y0) * CP + lj[u * ls + lid];
                #pragma unroll
                for (int t = 0; t < SPMM_TY; ++t)
                    if (t < ny) acc[t] += v * dp[(size_t)t * CP];
            }
            #pragma unroll
            for (int t = 0; t < SPMM_TY; ++t)
                if (t < ny) {
                    const size_t o = (sline + y0 + t) * Kstride + k;
                    sino[o] = skip ? sino[o] + alpha * acc[t] : alpha * acc[t];
                }
        }
        if (!more) break;
    }
}

// data[r, y, c P + p] += sum_u lv[u] sino[rs, y, lk[u]] over the translations [yb, ye) (a work-item's entry list)
inline void spots_flush_f(__global const float *sino, __global float *data, size_t sline, size_t dline, int yb, int ye,
                          int Kstride, size_t CP, size_t j, int n, __local const float *lv, __local const int *lkk,
                          int lid, int ls)
{
    for (int y0 = yb; y0 < ye; y0 += SPMM_TY) {
        const int ny = min(SPMM_TY, ye - y0);
        float acc[SPMM_TY];
        #pragma unroll
        for (int t = 0; t < SPMM_TY; ++t) acc[t] = 0.0f;
        for (int u = 0; u < n; ++u) {
            const float v = lv[u * ls + lid];
            __global const float *sp_ = sino + (sline + y0) * Kstride + lkk[u * ls + lid];
            #pragma unroll
            for (int t = 0; t < SPMM_TY; ++t)
                if (t < ny) acc[t] += v * sp_[(size_t)t * Kstride];
        }
        #pragma unroll
        for (int t = 0; t < SPMM_TY; ++t)
            if (t < ny) data[(dline + y0 + t) * CP + j] += acc[t];
    }
}

// spots_forward_tiled with the entries of each output column (r, c, p) computed once for the translations [yb, ye)
// of the group (YPG per group): a work-item lists its non-zero entries (lane-private slots in local memory, E of
// them) and adds them to data when the list is full and at the end. Range (round_up(C, ls), n_ygroups, Rs * P).
__kernel void spots_forward_l(
    __global const float *sino, __global float *data,
    __global const int *bptr, __global const int *fk, __global const ushort *fa, __global const short *fc0,
    __global const uchar *fnr,
    __global const int *omegas, const int use_om, const int data_compact,
    const int My, const int C, const int P, const int Kstride, const int k0, const int NR, const int LC,
    const float e_lo, const float de, const int full,
    SPOT_ARGS, const int E, const int YPG, __local spot_t *lsp, __local int *lk, __local int *lc0,
    __local float *lv, __local int *lkk)
{
    const int lid = get_local_id(0), ls = get_local_size(0);
    const int ca = get_group_id(0) * ls, cb = min(ca + ls, C) - 1;
    const int c = ca + lid;
    const int yb = get_group_id(1) * YPG, ye = min(My, yb + YPG);
    const int rs = get_group_id(2) / P, p = get_group_id(2) % P;
    const int r = use_om ? omegas[rs] : rs;
    const float eta_c = e_lo + ((float)c + 0.5f) * de;
    const size_t sline = (size_t)rs * My, dline = (size_t)(data_compact ? rs : r) * My;
    const size_t CP = (size_t)C * P, j = (size_t)c * P + p;
    int n = 0;
    int w0[2], w1[2], nw;
    if (LC < 0 || (full && (cb - ca) + 2 * LC + 1 >= C)) { w0[0] = -32768; w1[0] = 32767; nw = 1; }
    else if (!full) { w0[0] = ca - LC; w1[0] = cb + LC; nw = 1; }
    else if (ca - LC < 0) { w0[0] = 0; w1[0] = cb + LC; w0[1] = ca - LC + C; w1[1] = C - 1; nw = 2; }
    else if (cb + LC >= C) { w0[0] = ca - LC; w1[0] = C - 1; w0[1] = 0; w1[1] = cb + LC - C; nw = 2; }
    else { w0[0] = ca - LC; w1[0] = cb + LC; nw = 1; }
    for (int d = 0; d < NR; ++d) {
        const int rl = r - d;
        if (rl < 0) break;
        const int b0 = bptr[rl * P + p], b1 = bptr[rl * P + p + 1];
        for (int w = 0; w < nw; ++w) {
            const int i0 = lower_bound_s(fc0, b0, b1, w0[w]);
            const int i1 = lower_bound_s(fc0, i0, b1, w1[w] + 1);
            for (int it = i0; it < i1; it += ls) {
                const int i = it + lid;
                int ok = 0;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (i < i1 && d < (int)fnr[i]) {
                    spot_t sp;
                    const int as = fa[i];
                    spot_setup(&sp, k0 + fk[i], as & 0x7fff, as >> 15, r, P, SPOT_PASS);
                    ok = sp.active;
                    lsp[lid] = sp;
                    lk[lid] = fk[i];
                    lc0[lid] = fc0[i];
                }
                if (!ok) lk[lid] = -1;
                barrier(CLK_LOCAL_MEM_FENCE);
                const int nu = min(ls, i1 - it);
                if (c <= cb) {
                    for (int u = 0; u < nu; ++u) {
                        const int k = lk[u];
                        if (k < 0) continue;
                        int dc = c - lc0[u];
                        if (full && LC >= 0) { dc = abs(dc); dc = min(dc, C - dc); }
                        if (LC >= 0 && abs(dc) > LC) continue;
                        const float v = spot_entry_l(lsp + u, eta_c, de, full);
                        if (v == 0.0f) continue;
                        if (n == E) {
                            spots_flush_f(sino, data, sline, dline, yb, ye, Kstride, CP, j, n, lv, lkk, lid, ls);
                            n = 0;
                        }
                        lv[n * ls + lid] = v;
                        lkk[n * ls + lid] = k;
                        ++n;
                    }
                }
            }
        }
    }
    if (c <= cb && n > 0) spots_flush_f(sino, data, sline, dline, yb, ye, Kstride, CP, j, n, lv, lkk, lid, ls);
}

// spots_forward_tiled with the entries computed by the candidates' work-items: work-item u sets up candidate u of the
// round and writes its entries for the tile's eta bins (support from spot_bins) into V[c - ca][u] (local, padded
// rows); then work-item c adds V[c - ca][u] sino[rs, y, k_u] over the round. Every entry is evaluated once per
// group (no lane idles in the window while others evaluate erf), with the same function as the adjoint.
__kernel void spots_forward_v(
    __global const float *sino, __global float *data,
    __global const int *bptr, __global const int *fk, __global const ushort *fa, __global const short *fc0,
    __global const uchar *fnr,
    __global const int *omegas, const int use_om, const int data_compact,
    const int My, const int C, const int P, const int Kstride, const int k0, const int NR, const int LC,
    const float e_lo, const float de, const int full,
    SPOT_ARGS, __local float *V, __local int *lk)
{
    const int lid = get_local_id(0), ls = get_local_size(0), lw = ls + 1;
    const int ca = get_group_id(0) * ls, cb = min(ca + ls, C) - 1;
    const int c = ca + lid;
    const int y0 = get_group_id(1) * SPMM_TY;
    const int rs = get_group_id(2) / P, p = get_group_id(2) % P;
    const int r = use_om ? omegas[rs] : rs;
    const int ny = min(SPMM_TY, My - y0);
    const size_t sline0 = (size_t)rs * My + y0, dline0 = (size_t)(data_compact ? rs : r) * My + y0;
    float acc[SPMM_TY];
    #pragma unroll
    for (int t = 0; t < SPMM_TY; ++t) acc[t] = 0.0f;
    int any = 0;
    int w0[2], w1[2], nw;
    if (LC < 0 || (full && (cb - ca) + 2 * LC + 1 >= C)) { w0[0] = -32768; w1[0] = 32767; nw = 1; }
    else if (!full) { w0[0] = ca - LC; w1[0] = cb + LC; nw = 1; }
    else if (ca - LC < 0) { w0[0] = 0; w1[0] = cb + LC; w0[1] = ca - LC + C; w1[1] = C - 1; nw = 2; }
    else if (cb + LC >= C) { w0[0] = ca - LC; w1[0] = C - 1; w0[1] = 0; w1[1] = cb + LC - C; nw = 2; }
    else { w0[0] = ca - LC; w1[0] = cb + LC; nw = 1; }
    for (int d = 0; d < NR; ++d) {
        const int rl = r - d;
        if (rl < 0) break;
        const int b0 = bptr[rl * P + p], b1 = bptr[rl * P + p + 1];
        for (int w = 0; w < nw; ++w) {
            const int i0 = lower_bound_s(fc0, b0, b1, w0[w]);
            const int i1 = lower_bound_s(fc0, i0, b1, w1[w] + 1);
            for (int it = i0; it < i1; it += ls) {
                const int i = it + lid;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int cc = 0; cc < ls; ++cc) V[cc * lw + lid] = 0.0f;
                int kk = -1;
                if (i < i1 && d < (int)fnr[i]) {
                    spot_t sp;
                    const int as = fa[i];
                    spot_setup(&sp, k0 + fk[i], as & 0x7fff, as >> 15, r, P, SPOT_PASS);
                    if (sp.active) {
                        kk = fk[i];
                        const int2 cr = spot_bins(&sp, fc0[i], LC, C, e_lo, de, full);
                        for (int m = full ? -1 : 0; m <= (full ? 1 : 0); ++m) {
                            const int a0 = max(cr.x + m * C, ca), a1 = min(cr.y + m * C, cb);
                            for (int cc = a0; cc <= a1; ++cc)
                                V[(cc - ca) * lw + lid] = spot_entry(&sp, e_lo + ((float)cc + 0.5f) * de, de, full);
                        }
                    }
                }
                lk[lid] = kk;
                barrier(CLK_LOCAL_MEM_FENCE);
                const int nu = min(ls, i1 - it);
                if (c <= cb) {
                    __local const float *Vc = V + lid * lw;
                    for (int u = 0; u < nu; ++u) {
                        const float v = Vc[u];
                        if (v == 0.0f) continue;
                        const int k = lk[u];
                        any = 1;
                        #pragma unroll
                        for (int t = 0; t < SPMM_TY; ++t)
                            if (t < ny) acc[t] += v * sino[(sline0 + t) * Kstride + k];
                    }
                }
            }
        }
    }
    if (c <= cb && any) {
        #pragma unroll
        for (int t = 0; t < SPMM_TY; ++t)
            if (t < ny) data[(dline0 + t) * (size_t)(C * P) + (size_t)c * P + p] += acc[t];
    }
}

// ---- products with the translations contiguous (transposed operands) ----
// dst[rl, x, y] = src[row, y, x] (y < My, x < Wn; 0 for My <= y < MyP), row = omegas[rs0 + rl] (use_map) or rs0 + rl.
// Local size (32, 8); range (round_up(Wn, 32), 8 ceil(MyP / 32), rows).
__kernel void spots_transpose(__global const float *src, __global float *dst, __global const int *omegas,
                              const int use_map, const int rs0, const int My, const int MyP, const int W, const int Wn)
{
    __local float tile[32][33];
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int x0 = get_group_id(0) * 32, y0 = get_group_id(1) * 32, rl = get_group_id(2);
    const int row = use_map ? omegas[rs0 + rl] : rs0 + rl;
    for (int j = ly; j < 32; j += 8) {
        const int y = y0 + j, x = x0 + lx;
        tile[j][lx] = (y < My && x < Wn) ? src[((size_t)row * My + y) * W + x] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = ly; j < 32; j += 8) {
        const int x = x0 + j, y = y0 + lx;
        if (x < Wn && y < MyP) dst[((size_t)rl * Wn + x) * MyP + y] = tile[lx][j];
    }
}

// spots_forward_v reading the batch's sinogram rows transposed: sT[rs - rs0, k, y] (Kb columns, MyP >= every y0 +
// SPMM_TY, zero padded), SPMM_TY a multiple of 4. Rows rs0 .. rs0 + get_num_groups(2) / P - 1.
__kernel void spots_forward_vt(
    __global const float *sT, __global float *data,
    __global const int *bptr, __global const int *fk, __global const ushort *fa, __global const short *fc0,
    __global const uchar *fnr,
    __global const int *omegas, const int use_om, const int data_compact,
    const int My, const int C, const int P, const int Kb, const int MyP, const int rs0, const int k0, const int NR,
    const int LC, const float e_lo, const float de, const int full,
    SPOT_ARGS, __local float *V, __local int *lk)
{
    const int lid = get_local_id(0), ls = get_local_size(0), lw = ls + 1;
    const int ca = get_group_id(0) * ls, cb = min(ca + ls, C) - 1;
    const int c = ca + lid;
    const int y0 = get_group_id(1) * SPMM_TY;
    const int rl = get_group_id(2) / P, p = get_group_id(2) % P;
    const int rs = rs0 + rl;
    const int r = use_om ? omegas[rs] : rs;
    const int ny = min(SPMM_TY, My - y0);
    const size_t dline0 = (size_t)(data_compact ? rs : r) * My + y0;
    __global const float *srow = sT + (size_t)rl * Kb * MyP + y0;
    float4 acc[SPMM_TY / 4];
    #pragma unroll
    for (int t = 0; t < SPMM_TY / 4; ++t) acc[t] = (float4)(0.0f);
    int any = 0;
    int w0[2], w1[2], nw;
    if (LC < 0 || (full && (cb - ca) + 2 * LC + 1 >= C)) { w0[0] = -32768; w1[0] = 32767; nw = 1; }
    else if (!full) { w0[0] = ca - LC; w1[0] = cb + LC; nw = 1; }
    else if (ca - LC < 0) { w0[0] = 0; w1[0] = cb + LC; w0[1] = ca - LC + C; w1[1] = C - 1; nw = 2; }
    else if (cb + LC >= C) { w0[0] = ca - LC; w1[0] = C - 1; w0[1] = 0; w1[1] = cb + LC - C; nw = 2; }
    else { w0[0] = ca - LC; w1[0] = cb + LC; nw = 1; }
    for (int d = 0; d < NR; ++d) {
        const int rlo = r - d;
        if (rlo < 0) break;
        const int b0 = bptr[rlo * P + p], b1 = bptr[rlo * P + p + 1];
        for (int w = 0; w < nw; ++w) {
            const int i0 = lower_bound_s(fc0, b0, b1, w0[w]);
            const int i1 = lower_bound_s(fc0, i0, b1, w1[w] + 1);
            for (int it = i0; it < i1; it += ls) {
                const int i = it + lid;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int cc = 0; cc < ls; ++cc) V[cc * lw + lid] = 0.0f;
                int kk = -1;
                if (i < i1 && d < (int)fnr[i]) {
                    spot_t sp;
                    const int as = fa[i];
                    spot_setup(&sp, k0 + fk[i], as & 0x7fff, as >> 15, r, P, SPOT_PASS);
                    if (sp.active) {
                        kk = fk[i];
                        const int2 cr = spot_bins(&sp, fc0[i], LC, C, e_lo, de, full);
                        for (int m = full ? -1 : 0; m <= (full ? 1 : 0); ++m) {
                            const int a0 = max(cr.x + m * C, ca), a1 = min(cr.y + m * C, cb);
#ifdef SPOTS_EDGE
                            float F0[SMAX], F1[SMAX];
                            if (a0 <= a1) spot_edge(&sp, a0, C, e_lo, de, full, F0);
                            for (int cc = a0; cc <= a1; ++cc) {
                                spot_edge(&sp, cc + 1, C, e_lo, de, full, F1);
                                V[(cc - ca) * lw + lid] = spot_bin(&sp, F0, F1, de);
                                for (int s = 0; s < SMAX; ++s) F0[s] = F1[s];
                            }
#else
                            for (int cc = a0; cc <= a1; ++cc)
                                V[(cc - ca) * lw + lid] = spot_entry(&sp, e_lo + ((float)cc + 0.5f) * de, de, full);
#endif
                        }
                    }
                }
                lk[lid] = kk;
                barrier(CLK_LOCAL_MEM_FENCE);
                const int nu = min(ls, i1 - it);
                if (c <= cb) {
                    __local const float *Vc = V + lid * lw;
                    for (int u = 0; u < nu; ++u) {
                        const float v = Vc[u];
                        if (v == 0.0f) continue;
                        __global const float *s4 = srow + (size_t)lk[u] * MyP;
                        any = 1;
                        #pragma unroll
                        for (int t = 0; t < SPMM_TY / 4; ++t) acc[t] += v * vload4(t, s4);
                    }
                }
            }
        }
    }
    if (c <= cb && any) {
        __global float *o = data + dline0 * (size_t)(C * P) + (size_t)c * P + p;
        #pragma unroll
        for (int t = 0; t < SPMM_TY / 4; ++t) {
            if (4 * t < ny) o[(size_t)(4 * t) * C * P] += acc[t].s0;
            if (4 * t + 1 < ny) o[(size_t)(4 * t + 1) * C * P] += acc[t].s1;
            if (4 * t + 2 < ny) o[(size_t)(4 * t + 2) * C * P] += acc[t].s2;
            if (4 * t + 3 < ny) o[(size_t)(4 * t + 3) * C * P] += acc[t].s3;
        }
    }
}

// spots_adjoint (trimmed eta loops) reading the data rows transposed: dT[rs - rs0, j, y] (C P columns, MyP as above).
__kernel void spots_adjoint_t(
    __global const float *dT, __global float *sino, const float alpha,
    __global const int *aptr, __global const ushort *aa, __global const ushort *ar, __global const short *ac0,
    __global const uchar *anr,
    __global const int *omegas, const int use_om,
    const int My, const int C, const int P, const int Kstride, const int Kb, const int MyP, const int rs0,
    const int k0, const int NR, const int LC, const float e_lo, const float de, const int full,
    SPOT_ARGS)
{
    const int k = get_global_id(0);
    const int y0 = get_group_id(1) * SPMM_TY;
    const int rl = get_group_id(2);
    const int rs = rs0 + rl;
    if (k >= Kb) return;
    const int r = use_om ? omegas[rs] : rs;
    const int ny = min(SPMM_TY, My - y0);
    const size_t sline0 = (size_t)rs * My + y0;
    const int CP = C * P;
    __global const float *drow = dT + (size_t)rl * CP * MyP + y0;
    float4 acc[SPMM_TY / 4];
    #pragma unroll
    for (int t = 0; t < SPMM_TY / 4; ++t) acc[t] = (float4)(0.0f);
    const int e = aptr[k + 1];
    for (int i = lower_bound_us(ar, aptr[k], e, r - NR + 1); i < e && (int)ar[i] <= r; ++i) {
        if (r - (int)ar[i] >= (int)anr[i]) continue;
        const int as = aa[i];
        const int a = as & 0x7fff;
        spot_t sp;
        spot_setup(&sp, k0 + k, a, as >> 15, r, P, SPOT_PASS);
        if (!sp.active) continue;
        const int p = ax_ring[a];
        const int2 cr = spot_bins(&sp, ac0[i], LC, C, e_lo, de, full);
#ifdef SPOTS_EDGE
        float F0[SMAX], F1[SMAX];
        if (cr.x <= cr.y) spot_edge(&sp, cr.x, C, e_lo, de, full, F0);
#endif
        for (int cc = cr.x; cc <= cr.y; ++cc) {
            const int c = full ? ((cc % C) + C) % C : cc;
#ifdef SPOTS_EDGE
            spot_edge(&sp, cc + 1, C, e_lo, de, full, F1);
            const float v = spot_bin(&sp, F0, F1, de);
            for (int s = 0; s < SMAX; ++s) F0[s] = F1[s];
#else
            const float v = spot_entry(&sp, e_lo + ((float)c + 0.5f) * de, de, full);
#endif
            if (v == 0.0f) continue;
            __global const float *d4 = drow + (size_t)(c * P + p) * MyP;
            #pragma unroll
            for (int t = 0; t < SPMM_TY / 4; ++t) acc[t] += v * vload4(t, d4);
        }
    }
    __global float *o = sino + sline0 * Kstride + k;
    #pragma unroll
    for (int t = 0; t < SPMM_TY / 4; ++t) {
        if (4 * t < ny) o[(size_t)(4 * t) * Kstride] = alpha * acc[t].s0;
        if (4 * t + 1 < ny) o[(size_t)(4 * t + 1) * Kstride] = alpha * acc[t].s1;
        if (4 * t + 2 < ny) o[(size_t)(4 * t + 2) * Kstride] = alpha * acc[t].s2;
        if (4 * t + 3 < ny) o[(size_t)(4 * t + 3) * Kstride] = alpha * acc[t].s3;
    }
}

// spots_forward_vt with NYT y tiles in one work-group (local size (ls, NYT)): a candidate is set up once per group
// (work-items (u, 0), parameters in local memory) and its entries for the tile's eta bins are split among the
// work-items (u, 0..NYT-1) in contiguous pieces (edges shared within a piece: the same values as spots_forward_vt);
// work-item (c, yt) accumulates y tile yt. Range (round_up(C, ls), NYT n_ygroups, rows * P).
__kernel void spots_forward_vt2(
    __global const float *sT, __global float *data,
    __global const int *bptr, __global const int *fk, __global const ushort *fa, __global const short *fc0,
    __global const uchar *fnr,
    __global const int *omegas, const int use_om, const int data_compact,
    const int My, const int C, const int P, const int Kb, const int MyP, const int rs0, const int k0, const int NR,
    const int LC, const float e_lo, const float de, const int full,
    SPOT_ARGS, __local float *V, __local int *lk, __local spot_t *lsp, __local int *lcr)
{
    const int lid = get_local_id(0), ls = get_local_size(0), lw = ls + 1;
    const int yt = get_local_id(1), nyt = get_local_size(1);
    const int ca = get_group_id(0) * ls, cb = min(ca + ls, C) - 1;
    const int c = ca + lid;
    const int y0 = (get_group_id(1) * nyt + yt) * SPMM_TY;
    const int rl = get_group_id(2) / P, p = get_group_id(2) % P;
    const int rs = rs0 + rl;
    const int r = use_om ? omegas[rs] : rs;
    const int ny = min(SPMM_TY, My - y0);
    const size_t dline0 = (size_t)(data_compact ? rs : r) * My + y0;
    __global const float *srow = sT + (size_t)rl * Kb * MyP + y0;
    float4 acc[SPMM_TY / 4];
    #pragma unroll
    for (int t = 0; t < SPMM_TY / 4; ++t) acc[t] = (float4)(0.0f);
    int any = 0;
    int w0[2], w1[2], nw;
    if (LC < 0 || (full && (cb - ca) + 2 * LC + 1 >= C)) { w0[0] = -32768; w1[0] = 32767; nw = 1; }
    else if (!full) { w0[0] = ca - LC; w1[0] = cb + LC; nw = 1; }
    else if (ca - LC < 0) { w0[0] = 0; w1[0] = cb + LC; w0[1] = ca - LC + C; w1[1] = C - 1; nw = 2; }
    else if (cb + LC >= C) { w0[0] = ca - LC; w1[0] = C - 1; w0[1] = 0; w1[1] = cb + LC - C; nw = 2; }
    else { w0[0] = ca - LC; w1[0] = cb + LC; nw = 1; }
    for (int d = 0; d < NR; ++d) {
        const int rlo = r - d;
        if (rlo < 0) break;
        const int b0 = bptr[rlo * P + p], b1 = bptr[rlo * P + p + 1];
        for (int w = 0; w < nw; ++w) {
            const int i0 = lower_bound_s(fc0, b0, b1, w0[w]);
            const int i1 = lower_bound_s(fc0, i0, b1, w1[w] + 1);
            for (int it = i0; it < i1; it += ls) {
                barrier(CLK_LOCAL_MEM_FENCE);
                if (yt == 0) {
                    const int i = it + lid;
                    int kk = -1;
                    if (i < i1 && d < (int)fnr[i]) {
                        spot_t sp;
                        const int as = fa[i];
                        spot_setup(&sp, k0 + fk[i], as & 0x7fff, as >> 15, r, P, SPOT_PASS);
                        if (sp.active) {
                            kk = fk[i];
                            const int2 cr = spot_bins(&sp, fc0[i], LC, C, e_lo, de, full);
                            lcr[2 * lid] = cr.x;
                            lcr[2 * lid + 1] = cr.y;
                        }
                        lsp[lid] = sp;
                    }
                    lk[lid] = kk;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                // entries of candidate lid: bins of the tile in nyt contiguous pieces, piece yt here
                for (int cc = yt; cc < ls; cc += nyt) V[cc * lw + lid] = 0.0f;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (lk[lid] >= 0) {
                    spot_t sp = lsp[lid];
                    const int cx = lcr[2 * lid], cy = lcr[2 * lid + 1];
                    for (int m = full ? -1 : 0; m <= (full ? 1 : 0); ++m) {
                        const int a0 = max(cx + m * C, ca), a1 = min(cy + m * C, cb);
                        if (a0 > a1) continue;
                        const int len = (a1 - a0 + nyt) / nyt;            // ceil((a1 - a0 + 1) / nyt)
                        const int q0 = a0 + yt * len, q1 = min(a1, q0 + len - 1);
                        float F0[SMAX], F1[SMAX];
                        if (q0 <= q1) spot_edge(&sp, q0, C, e_lo, de, full, F0);
                        for (int cc = q0; cc <= q1; ++cc) {
                            spot_edge(&sp, cc + 1, C, e_lo, de, full, F1);
                            V[(cc - ca) * lw + lid] = spot_bin(&sp, F0, F1, de);
                            for (int s = 0; s < SMAX; ++s) F0[s] = F1[s];
                        }
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                const int nu = min(ls, i1 - it);
                if (c <= cb && ny > 0) {
                    __local const float *Vc = V + lid * lw;
                    for (int u = 0; u < nu; ++u) {
                        const float v = Vc[u];
                        if (v == 0.0f) continue;
                        __global const float *s4 = srow + (size_t)lk[u] * MyP;
                        any = 1;
                        #pragma unroll
                        for (int t = 0; t < SPMM_TY / 4; ++t) acc[t] += v * vload4(t, s4);
                    }
                }
            }
        }
    }
    if (c <= cb && any && ny > 0) {
        __global float *o = data + dline0 * (size_t)(C * P) + (size_t)c * P + p;
        #pragma unroll
        for (int t = 0; t < SPMM_TY / 4; ++t) {
            if (4 * t < ny) o[(size_t)(4 * t) * C * P] += acc[t].s0;
            if (4 * t + 1 < ny) o[(size_t)(4 * t + 1) * C * P] += acc[t].s1;
            if (4 * t + 2 < ny) o[(size_t)(4 * t + 2) * C * P] += acc[t].s2;
            if (4 * t + 3 < ny) o[(size_t)(4 * t + 3) * C * P] += acc[t].s3;
        }
    }
}

#ifndef SPOTS_NYA
#define SPOTS_NYA 4
#endif
// Adjoint with one work-group per (orientation k, row, block of ls * SPOTS_NYA y lines): the lanes set up k's chunks
// at this row (one chunk per lane), enumerate their eta bins (prefix sum in local memory), compute the entries ls at
// a time (one bin per lane: the same entry functions as the other kernels, so still the exact transpose) and apply
// each entry to their y lines of the transposed data dT (rows, C P, MyP): coalesced reads, every entry computed once
// per row and y block (spots_adjoint_t computes it once per y tile). Range (Kb ls, n_yblocks, rows), local (ls, 1, 1).
__kernel void spots_adjoint_g(
    __global const float *dT, __global float *sino, const float alpha,
    __global const int *aptr, __global const ushort *aa, __global const ushort *ar, __global const short *ac0,
    __global const uchar *anr,
    __global const int *omegas, const int use_om,
    const int My, const int C, const int P, const int Kstride, const int Kb, const int MyP, const int rs0,
    const int k0, const int NR, const int LC, const float e_lo, const float de, const int full,
    SPOT_ARGS, __local spot_t *lsp, __local int *lpre, __local int *lcx, __local int *lrow, __local float *lv,
    __local int *lidx
#ifdef SPOTS_LOCAL
    , __global const int *kptr, __global const int *pW, __global const int *psoff, __global const int *poff, const int R
#endif
    )
{
    const int lid = get_local_id(0), ls = get_local_size(0);
    const int k = get_group_id(0);
    const int yb = get_group_id(1) * ls * SPOTS_NYA + lid;
    const int rl = get_group_id(2);
    const int rs = rs0 + rl;
    const int r = use_om ? omegas[rs] : rs;
    const int CP = C * P;
#ifdef SPOTS_LOCAL
    // local basis: sino = the batch's patch strips; skip y blocks that no strip of orientation k reaches at angle r
    {
        const int ylo = get_group_id(1) * ls * SPOTS_NYA, yhi = ylo + ls * SPOTS_NYA;
        int hit = 0;
        for (int pp = kptr[k]; pp < kptr[k + 1]; ++pp) {
            const int o = poff[(size_t)pp * R + r];
            hit |= (o < yhi) & (o + pW[pp] > ylo);
        }
        if (!hit) return;                              // uniform over the work-group
    }
#endif
    __global const float *drow = dT + (size_t)rl * CP * MyP + yb;
    float acc[SPOTS_NYA];
    #pragma unroll
    for (int t = 0; t < SPOTS_NYA; ++t) acc[t] = 0.0f;
    const int e = aptr[k + 1];
    const int ib = lower_bound_us(ar, aptr[k], e, r - NR + 1);
    const int ie = lower_bound_us(ar, ib, e, r + 1);
    for (int i0 = ib; i0 < ie; i0 += ls) {
        const int nc = min(ls, ie - i0);
        int nb = 0;
        if (lid < nc) {
            const int i = i0 + lid;
            if (r - (int)ar[i] < (int)anr[i]) {
                spot_t sp;
                const int as = aa[i];
                const int a = as & 0x7fff;
                spot_setup(&sp, k0 + k, a, as >> 15, r, P, SPOT_PASS);
                if (sp.active) {
                    const int2 cr = spot_bins(&sp, ac0[i], LC, C, e_lo, de, full);
                    nb = max(0, cr.y - cr.x + 1);
                    lcx[lid] = cr.x;
                    lrow[lid] = ax_ring[a];
                    lsp[lid] = sp;
                }
            }
        }
        lpre[lid] = nb;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int o = 1; o < ls; o <<= 1) {               // inclusive prefix sum of the bin counts
            const int add = lid >= o ? lpre[lid - o] : 0;
            barrier(CLK_LOCAL_MEM_FENCE);
            lpre[lid] += add;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const int T = lpre[nc - 1];
        for (int q0 = 0; q0 < T; q0 += ls) {
            const int q = q0 + lid;
            float v = 0.0f;
            int idx = 0;
            if (q < T) {
                int lo = 0, hi = nc - 1;                   // chunk j: the first with lpre[j] > q
                while (lo < hi) {
                    const int m = (lo + hi) >> 1;
                    if (lpre[m] > q) hi = m; else lo = m + 1;
                }
                const int cc = lcx[lo] + q - (lo ? lpre[lo - 1] : 0);
                const int c = full ? ((cc % C) + C) % C : cc;
                spot_t sp = lsp[lo];
#ifdef SPOTS_EDGE
                float F0[SMAX], F1[SMAX];
                spot_edge(&sp, cc, C, e_lo, de, full, F0);
                spot_edge(&sp, cc + 1, C, e_lo, de, full, F1);
                v = spot_bin(&sp, F0, F1, de);
#else
                v = spot_entry(&sp, e_lo + ((float)c + 0.5f) * de, de, full);
#endif
                idx = c * P + lrow[lo];
            }
            lv[lid] = v;
            lidx[lid] = idx;
            barrier(CLK_LOCAL_MEM_FENCE);
            const int nu = min(ls, T - q0);
            for (int u = 0; u < nu; ++u) {
                const float w = lv[u];
                if (w == 0.0f) continue;
                __global const float *dl = drow + (size_t)lidx[u] * MyP;
                #pragma unroll
                for (int t = 0; t < SPOTS_NYA; ++t)
                    if (yb + t * ls < My) acc[t] += w * dl[t * ls];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        barrier(CLK_LOCAL_MEM_FENCE);                      // lpre / lsp of this block read by every lane
    }
#ifdef SPOTS_LOCAL
    // the value of line y goes to every strip of orientation k that holds it (the transpose of the scatter's sum)
    for (int t = 0; t < SPOTS_NYA; ++t) {
        const int y = yb + t * ls;
        if (y >= My) continue;
        const float v = alpha * acc[t];
        for (int pp = kptr[k]; pp < kptr[k + 1]; ++pp) {
            const int Wp = pW[pp], j = y - poff[(size_t)pp * R + r];
            if (j >= 0 && j < Wp) sino[psoff[pp] + (size_t)r * Wp + j] = v;
        }
    }
#else
    #pragma unroll
    for (int t = 0; t < SPOTS_NYA; ++t) {
        const int y = yb + t * ls;
        if (y < My) sino[((size_t)rs * My + y) * Kstride + k] = alpha * acc[t];
    }
#endif
}

#ifdef SPOTS_LOCAL
// Local basis, forward: the batch's patch strips summed per orientation into the transposed sinogram
// sT[rl, k, y] (y < MyP, 0 outside the strips and for y >= My), row rl = angle omegas[rs0 + rl] (use_om) or rs0 + rl.
// Range (round_up(MyP, ls), Kb, rows).
__kernel void spots_scatter_strips(__global const float *strips, __global float *sT,
                                   __global const int *kptr, __global const int *pW, __global const int *psoff,
                                   __global const int *poff, __global const int *omegas, const int use_om,
                                   const int rs0, const int R, const int My, const int MyP, const int Kb)
{
    const int y = get_global_id(0), k = get_global_id(1), rl = get_global_id(2);
    if (y >= MyP) return;
    const int r = use_om ? omegas[rs0 + rl] : rs0 + rl;
    float v = 0.0f;
    if (y < My) {
        for (int pp = kptr[k]; pp < kptr[k + 1]; ++pp) {
            const int Wp = pW[pp], j = y - poff[(size_t)pp * R + r];
            if (j >= 0 && j < Wp) v += strips[psoff[pp] + (size_t)r * Wp + j];
        }
    }
    sT[((size_t)rl * Kb + k) * MyP + y] = v;
}
#endif


// ---------------------------------------------------------------------------------------------------------------
// Cell lists (operators/cells.py): the column view lists the cells of (angle r, segment j) (colptr over r * C P + j,
// col_y the line, col_c the global position; a cell's value at col_c + cdelta[rs]). sino[(rs * My + y) * Kstride + k]:
// the batch's projections of the listed angles (row rs = angle omegas[rs]).
//   mode 0: out[c + dl] += sum over the chunks covering (r, c, p): entry * sino[rs, y, k]              (forward)
//   mode 1: sino[rs, y, k] += alpha * entry * v[c + dl] over the cells                                (adjoint)
//   mode 2: sino[rs, 0, k] += alpha * entry * v[j] over every segment (a pattern on every line; the caller spreads
//           row 0 over the lines)
// The chunks and entries are those of spots_forward (the same function), so the adjoint is the forward's transpose.
inline void spots_atomic_add(volatile __global float *p, const float v) {
    union { unsigned int u; float f; } old, nw;
    do { old.f = *p; nw.f = old.f + v; } while (atomic_cmpxchg((volatile __global unsigned int *)p, old.u, nw.u) != old.u);
}
__kernel void spots_cells(
    __global float *sino, __global float *out, __global const float *v,
    __global const int *bptr, __global const int *fk, __global const ushort *fa, __global const short *fc0,
    __global const uchar *fnr, __global const int *omegas,
    const int My, const int C, const int P, const int Kstride, const int k0, const int NR, const int LC,
    const float e_lo, const float de, const int full,
    __global const long *colptr, __global const ushort *col_y, __global const int *col_c, __global const long *cdelta,
    const int mode, const float alpha,
    SPOT_ARGS)
{
    const int j = get_global_id(0);
    const int rs = get_global_id(1);
    if (j >= C * P) return;
    const int r = omegas[rs];
    long cb = 0, ce = 0;
    if (mode != 2) {
        cb = colptr[(size_t)r * C * P + j]; ce = colptr[(size_t)r * C * P + j + 1];
        if (cb == ce) return;
    }
    const long dl = mode != 2 ? cdelta[rs] : 0;
    const int c = j / P, p = j % P;
    const float eta_c = e_lo + ((float)c + 0.5f) * de;
    const float pv = mode == 2 ? alpha * v[j] : 0.0f;
    if (mode == 2 && pv == 0.0f) return;
    int w0[2], w1[2], nw;
    if (LC < 0) { w0[0] = -32768; w1[0] = 32767; nw = 1; }
    else if (!full) { w0[0] = c - LC; w1[0] = c + LC; nw = 1; }
    else if (c - LC < 0) { w0[0] = 0; w1[0] = c + LC; w0[1] = c - LC + C; w1[1] = C - 1; nw = 2; }
    else if (c + LC >= C) { w0[0] = c - LC; w1[0] = C - 1; w0[1] = 0; w1[1] = c + LC - C; nw = 2; }
    else { w0[0] = c - LC; w1[0] = c + LC; nw = 1; }
    for (int d = 0; d < NR; ++d) {
        const int rl = r - d;
        if (rl < 0) break;
        const int b0 = bptr[rl * P + p], b1 = bptr[rl * P + p + 1];
        for (int w = 0; w < nw; ++w) {
            for (int i = lower_bound_s(fc0, b0, b1, w0[w]); i < b1 && (int)fc0[i] <= w1[w]; ++i) {
                if (d >= (int)fnr[i]) continue;
                const int k = fk[i];
                const int as = fa[i];
                spot_t sp;
                spot_setup(&sp, k0 + k, as & 0x7fff, as >> 15, r, P, SPOT_PASS);
                if (!sp.active) continue;
                const float e = spot_entry(&sp, eta_c, de, full);
                if (e == 0.0f) continue;
                if (mode == 2) {
                    spots_atomic_add(sino + (size_t)rs * My * Kstride + k, pv * e);
                    continue;
                }
                for (long cc = cb; cc < ce; ++cc) {
                    const size_t si = ((size_t)rs * My + col_y[cc]) * Kstride + k;
                    const long t = (long)col_c[cc] + dl;
                    if (mode == 0) out[t] += e * sino[si];
                    else spots_atomic_add(sino + si, alpha * e * v[t]);
                }
            }
        }
    }
}

// local basis: sino[rs, s, pk[p]] (+)= strips[soff[p] + a * W[p] + i], s = off[p * R + a] + i inside the detector, for the
// angles a with rowmap[a] = rs >= 0 (to_sino = 1: strips -> sino, atomic; 0: sino -> strips, every strip bin of
// those angles written; bcast: sino row (rs, 0) for every line)
__kernel void spots_strips_sino(__global float *strips, __global float *sino, __global const int *W,
                                __global const int *soff, __global const int *off, __global const int *pk,
                                const int NP, const int R, const int My, const int Kstride, const int n,
                                __global const int *rowmap, const int to_sino, const int bcast)
{
    const int i = get_global_id(0);
    if (i >= n) return;
    int lo = 0, hi = NP - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (soff[mid] <= i) lo = mid; else hi = mid - 1; }
    const int p = lo, rem = i - soff[p], a = rem / W[p], jj = rem - a * W[p];
    const int rs = rowmap[a];
    if (rs < 0) return;
    const int s = off[p * R + a] + jj;
    const int inside = s >= 0 && s < My;
    const size_t si = ((size_t)rs * My + (bcast ? 0 : s)) * Kstride + pk[p];
    if (to_sino) { if (inside) spots_atomic_add(sino + si, strips[i]); }
    else strips[i] = inside ? sino[si] : 0.0f;
}
