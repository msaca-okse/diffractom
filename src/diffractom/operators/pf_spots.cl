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
    float amp[SMAX], phi[SMAX], sd[SMAX], hw[SMAX];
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
        if (e < PF_CUT) {
            const float A = ct * sqrt(x * x + y * y);
            sp->amp[s] = ow[s] * exp(-e);
            sp->phi[s] = atan2(y, x);
            sp->sd[s] = sig * rsqrt(A);
            sp->hw[s] = sp->sd[s] * sqrt(2.0f * (PF_CUT - e));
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
        const float q = 0.70710678118654752f / sp->sd[s];                                                            \
        const float zl = lo * q, zh = hi * q;                                                                        \
        const float fr = (zl > 0.0f) ? erfc(zl) - erfc(zh) : (zh < 0.0f) ? erfc(-zh) - erfc(-zl) : erf(zh) - erf(zl); \
        v += sp->amp[s] * sp->sd[s] * fr;                                                                            \
    }                                                                                                                \
    return sp->scale * v * (SQRT_HALF_PI / de);

inline float spot_entry(const spot_t *sp, float eta_c, float de, int full) { SPOT_ENTRY_BODY }
inline float spot_entry_l(__local const spot_t *sp, float eta_c, float de, int full) { SPOT_ENTRY_BODY }

// spot (orientation kg, axis a, sign) at omega bin r: node parameters and the entry scale
inline void spot_setup(spot_t *sp, int kg, int a, int sgn, int r, int P,
                       __global const float *poles, int A, __global const float *ax_th, __global const float *ax_ct,
                       __global const float *ax_count, __global const int *ax_ring, __global const float *sigma,
                       __global const float *inv_sigma2, __global const float *norm, __global const float *intens,
                       const int normalized, __global const float *kfac, const int use_kfac,
                       __global const float *frames, __global const float *ow)
{
    __global const float *n = poles + ((long)kg * A + a) * 3;
    const float s = sgn ? -1.0f : 1.0f;
    spot_nodes(sp, s * n[0], s * n[1], s * n[2], ax_th[a], ax_ct[a], sigma[kg], inv_sigma2[kg], frames, ow, r);
    const int p = ax_ring[a];
    float scale = norm[kg] * ax_count[a];
    if (!normalized) scale *= intens[p];
    if (use_kfac) scale *= kfac[(long)kg * P + p];
    sp->scale = scale;
}

#define SPOT_ARGS __global const float *poles, const int A, __global const float *ax_th, __global const float *ax_ct, \
    __global const float *ax_count, __global const int *ax_ring, __global const float *sigma, \
    __global const float *inv_sigma2, __global const float *norm, __global const float *intens, const int normalized, \
    __global const float *kfac, const int use_kfac, __global const float *frames, __global const float *ow
#define SPOT_PASS poles, A, ax_th, ax_ct, ax_count, ax_ring, sigma, inv_sigma2, norm, intens, normalized, kfac, use_kfac, \
    frames, ow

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
        const int c0 = ac0[i];
        int ca, cb;
        if (LC < 0) { ca = 0; cb = C - 1; }
        else { ca = c0 - LC; cb = c0 + LC; if (!full) { ca = max(ca, 0); cb = min(cb, C - 1); } }
        for (int cc = ca; cc <= cb; ++cc) {
            const int c = (full && LC >= 0) ? ((cc % C) + C) % C : cc;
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
