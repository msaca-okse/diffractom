"""OpenCL source of the dense pole-figure matrix evaluation (pfmatrix_eval_poles)."""
PF_KERNEL_SRC = r"""
// PF_CUT: the Gaussian of a pole is cut where (1 - |cos angle|) / sigma^2 reaches PF_CUT, i.e. at an
// angle of about sqrt(2 PF_CUT) sigma (default 6: 3.46 sigma, exp(-6) = 0.25 % of the peak).
#ifndef PF_CUT
#define PF_CUT 6.0f
#endif
// The dense PF matrix of a batch of orientations, from precomputed poles:
// PF[r, k, c, p] = norm_k sum_g [exp(-(1 - d_g) / sigma_k^2) + exp(-(1 + d_g) / sigma_k^2)], d_g = |dot(S_g h_p,
// U_k^-1 v)|, over the symmetry images g, at the probed directions v of bin (r, c), averaged over the bin's quadrature nodes.
//
// For reflection p, the symmetry images S_g h_p coincide in groups: they span only a few
// distinct axes (up to sign), and the summand is even in the sign of the
// axis. So each distinct axis a is evaluated once and weighted by axis_count[a], the number
// of images on it. The axes are rotated into the sample frame beforehand,
// poles[k, a] = U_k * axis_a, so dot(S_g h_p, U_k^-1 v) = dot(poles[k, a], v).
__kernel void pfmatrix_eval_poles(
    __global const float *coords,      // (R, S_omega, C, S_eta, P, 3) flattened
    __global const float *poles,       // (Ktot, A, 3): distinct pole axes rotated by every orientation
    __global const int *axis_start,    // (P+1,): axes of reflection p are axis_start[p] .. axis_start[p+1]-1
    __global const float *axis_count,  // (A,): number of symmetry images on each axis
    __global const float *inv_sigma2,  // (Ktot,) 1 / sigma_k^2
    __global const float *norm_factor, // (Ktot,) 1 / (8*pi*sigma_k^2)
    __global const float *qw,          // (S_omega * S_eta,) quadrature weights (used with QUAD_WEIGHTED)

    __global float *out,               // (R, Kmax, C, P) flattened

    const int R,
    const int Kmax,
    const int C,
    const int P,
    const int A,
    const int S,                       // number of omega subdivisions
    const int S_eta,                   // number of eta subdivisions
    const int k0,                      // first orientation of this batch
    const int Kb,                      // orientations in this batch; rows Kb .. Kmax-1 are set to zero
    __global const float *w,           // AXIS_THETA: (R * S, 3) the rotated p0; coords then (R, S_omega, C, S_eta, 3) = u
    __global const float *ax_st,       // AXIS_THETA: (A,) sin and cos of the Bragg angle of every axis
    __global const float *ax_ct
){
    int gid = get_global_id(0);
    int total = R * Kmax * C * P;
    if (gid >= total) return;

    // decode gid for layout out[r,k,c,p]
    int p = gid % P;
    int tmp = gid / P;
    int c = tmp % C;
    tmp /= C;
    int k = tmp % Kmax;
    int r = tmp / Kmax;

    if (k >= Kb) {
        out[gid] = 0.0f;
        return;
    }
    int kg = k0 + k;
    float inv_sig2 = inv_sigma2[kg];
    int a0 = axis_start[p];
    int a1 = axis_start[p + 1];
    int pole_base = kg * A * 3;

    float w_total = 0.0f;
    for (int s = 0; s < S; ++s) {
        for (int se = 0; se < S_eta; ++se) {
#ifdef AXIS_THETA
            long coord_base = (((long)(r * S + s) * C + c) * S_eta + se) * 3;
            __global const float *wv = w + (long)(r * S + s) * 3;
#else
            long coord_base = ((((long)(r * S + s) * C + c) * S_eta + se) * P + p) * 3;  // 64 bit: many nodes
#endif
#ifdef COORDS_FACTORED
            float vx, vy, vz;
#ifdef AXIS_THETA
            COORD_F(coords, r * S + s, (long)c * S_eta + se, vx, vy, vz)
#else
            COORD_F(coords, r * S + s, ((long)c * S_eta + se) * P + p, vx, vy, vz)
#endif
#else
            float vx = coords[coord_base + 0];
            float vy = coords[coord_base + 1];
            float vz = coords[coord_base + 2];
#endif
#ifdef QUAD_WEIGHTED
            float w_node = 0.0f;
#endif
            for (int a = a0; a < a1; ++a) {
                int b = pole_base + a * 3;
#ifdef AXIS_THETA
                float d = fabs(ax_ct[a] * (poles[b + 0]*vx + poles[b + 1]*vy + poles[b + 2]*vz)
                               - ax_st[a] * (poles[b + 0]*wv[0] + poles[b + 1]*wv[1] + poles[b + 2]*wv[2]));
#else
                float d = fabs(poles[b + 0]*vx + poles[b + 1]*vy + poles[b + 2]*vz);
#endif
                float t = 0.0f;
                float e1 = (1.0f - d) * inv_sig2;
                if (e1 < PF_CUT) t += exp(-e1);
                float e2 = (1.0f + d) * inv_sig2;
                if (e2 < PF_CUT) t += exp(-e2);
#ifdef QUAD_WEIGHTED
                w_node += axis_count[a] * t;
#else
                w_total += axis_count[a] * t;
#endif
            }
#ifdef QUAD_WEIGHTED
            w_total += qw[s * S_eta + se] * w_node;
#endif
        }
    }

#ifdef QUAD_WEIGHTED
    out[gid] = w_total * norm_factor[kg];
#else
    out[gid] = (w_total / (float)(S * S_eta)) * norm_factor[kg];
#endif
}
"""

import pyopencl as cl


def build_pf_program(ctx: cl.Context, options=()) -> cl.Program:
    """Build the dense PF-matrix evaluation OpenCL program (options: e.g. -DPF_CUT=4.5f)."""
    from pathlib import Path
    mac = (Path(__file__).parent / "coords_macro.cl").read_text()
    return cl.Program(ctx, mac + PF_KERNEL_SRC).build(options=list(options))
