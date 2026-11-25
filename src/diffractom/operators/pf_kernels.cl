// Kernels of the pole-figure (PF) matrix products of SinglePhaseForwardOperator:
// intensity scaling of a dense PF batch, its compaction into CSR rows, and the sparse products.

__kernel void SCALE_PF_BY_INTENSITY_INPLACE(
    __global float *PF,                 // (R, Kb, C, P) C-order
    __global const float *INTENSITY,    // (P,)
    const int R,
    const int Kb,
    const int C,
    const int P
){
    int gid = get_global_id(0);
    int total = R * Kb * C * P;
    if (gid >= total) return;

    int p = gid % P;
    PF[gid] *= INTENSITY[p];
}


// ---------------------------------------------------------------------------
// Sparse PF matrix
//
// The dense PF batch pf[r, k, j] (layout (R, Kmax, CP), j = c*P + p) is compacted
// into two CSR structures per omega r:
//   forward rows (r, j): the orientations k with pf[r, k, j] != 0
//   adjoint rows (r, k): the segments j with pf[r, k, j] != 0
// so that neither multiplication needs atomics. The count kernels give the row
// lengths; the row pointers are their prefix sums. Column indices are 16 bit
// (the operator checks that Kmax and CP are below 65536).
// ---------------------------------------------------------------------------

__kernel void pf_count_rows_fwd(
    __global const float *pf,    // (R, Kmax, CP)
    __global int *counts,        // (R*CP,)
    const int R, const int Kmax, const int CP, const int Kb
){
    int row = get_global_id(0);
    if (row >= R * CP) return;
    int r = row / CP;
    int j = row % CP;
    int n = 0;
    for (int k = 0; k < Kb; ++k)
        if (pf[(r * Kmax + k) * CP + j] != 0.0f) n++;
    counts[row] = n;
}

__kernel void pf_fill_rows_fwd(
    __global const float *pf,       // (R, Kmax, CP)
    __global const int *row_ptr,    // (R*CP + 1,)
    __global ushort *col_k,         // (nnz,)
    __global float *val,            // (nnz,)
    const int R, const int Kmax, const int CP, const int Kb
){
    int row = get_global_id(0);
    if (row >= R * CP) return;
    int r = row / CP;
    int j = row % CP;
    int i = row_ptr[row];
    for (int k = 0; k < Kb; ++k) {
        float v = pf[(r * Kmax + k) * CP + j];
        if (v != 0.0f) { col_k[i] = (ushort)k; val[i] = v; i++; }
    }
}

__kernel void pf_count_rows_adj(
    __global const float *pf,    // (R, Kmax, CP)
    __global int *counts,        // (R*Kb,)
    const int R, const int Kmax, const int CP, const int Kb
){
    int row = get_global_id(0);
    if (row >= R * Kb) return;
    int r = row / Kb;
    int k = row % Kb;
    int base = (r * Kmax + k) * CP;
    int n = 0;
    for (int j = 0; j < CP; ++j)
        if (pf[base + j] != 0.0f) n++;
    counts[row] = n;
}

__kernel void pf_fill_rows_adj(
    __global const float *pf,       // (R, Kmax, CP)
    __global const int *row_ptr,    // (R*Kb + 1,)
    __global ushort *col_j,         // (nnz,)
    __global float *val,            // (nnz,)
    const int R, const int Kmax, const int CP, const int Kb
){
    int row = get_global_id(0);
    if (row >= R * Kb) return;
    int r = row / Kb;
    int k = row % Kb;
    int base = (r * Kmax + k) * CP;
    int i = row_ptr[row];
    for (int j = 0; j < CP; ++j) {
        float v = pf[base + j];
        if (v != 0.0f) { col_j[i] = (ushort)j; val[i] = v; i++; }
    }
}


// ---------------------------------------------------------------------------
// Sparse PF products for the channel-fastest sinogram layout (R, My, Kstride)
// C-order, used with diffractom's own projector (ParallelRadon).
//
// A work-group handles one omega r and SPMM_TY detector positions y (a tile) for get_local_size
// rows: every matrix entry is read once per tile, not once per y. The dense operand (the tile's
// lines of the sinogram or of the data) goes through local memory a chunk at a time; the rows
// are sorted by column, so every work-item keeps its position in its row from chunk to chunk.
// Each output is summed in row order, as a plain row-by-row product would.
// Range (round_up(rows, ls), ceil(My / SPMM_TY), R); array offsets are 64 bit.
// ---------------------------------------------------------------------------
#ifndef SPMM_TY
#define SPMM_TY 24
#endif

// data[r, y, j] += sum_k pf[r, k, j] * sino[r, y, k]   (forward rows (r, j), sorted by k)
__kernel void spmm_pf_forward_c(
    __global const float *sino,         // (R, My, Kstride)
    __global const int *row_ptr,        // (R*CP + 1,)
    __global const ushort *col_k,
    __global const float *val,
    __global float *data,               // (R, My, CP)
    const int R, const int My, const int CP, const int Kstride, const int Kb,
    const int KC, __local float *lsino  // SPMM_TY * KC floats
){
    const int lid = get_local_id(0), ls = get_local_size(0);
    const int j = get_group_id(0) * ls + lid;
    const int y0 = get_group_id(1) * SPMM_TY;
    const int r = get_group_id(2);
    const int ny = min(SPMM_TY, My - y0);
    const size_t line0 = (size_t)r * My + y0;
    int i = 0, e = 0;
    if (j < CP) { i = row_ptr[r * CP + j]; e = row_ptr[r * CP + j + 1]; }
    const int nonempty = i < e;   // an empty row adds nothing: skip its read-modify-write of data
    float acc[SPMM_TY];
    #pragma unroll
    for (int t = 0; t < SPMM_TY; ++t) acc[t] = 0.0f;
    for (int k0 = 0; k0 < Kb; k0 += KC) {
        const int kn = min(KC, Kb - k0);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int t = 0; t < ny; ++t) {
            __global const float *src = sino + (line0 + t) * Kstride + k0;
            for (int kk = lid; kk < kn; kk += ls) lsino[t * KC + kk] = src[kk];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int k1 = k0 + kn;
        for (; i < e; ++i) {
            const int k = col_k[i];
            if (k >= k1) break;
            const float v = val[i];
            #pragma unroll
            for (int t = 0; t < SPMM_TY; ++t)
                if (t < ny) acc[t] += v * lsino[t * KC + (k - k0)];
        }
    }
    if (j < CP && nonempty) {
        #pragma unroll
        for (int t = 0; t < SPMM_TY; ++t)
            if (t < ny) data[(line0 + t) * CP + j] += acc[t];
    }
}

// sino[r, y, k] = alpha * sum_j pf[r, k, j] * data[r, y, j]   for k < Kb   (adjoint rows (r, k), sorted by j)
__kernel void spmm_pf_adjoint_c(
    __global const float *data,         // (R, My, CP)
    __global const int *row_ptr,        // (R*Kb + 1,)
    __global const ushort *col_j,
    __global const float *val,
    __global float *sino,               // (R, My, Kstride)
    const int R, const int My, const int Kb, const int CP, const int Kstride, const float alpha,
    const int JC, __local float *ldata  // SPMM_TY * JC floats
){
    const int lid = get_local_id(0), ls = get_local_size(0);
    const int k = get_group_id(0) * ls + lid;
    const int y0 = get_group_id(1) * SPMM_TY;
    const int r = get_group_id(2);
    const int ny = min(SPMM_TY, My - y0);
    const size_t line0 = (size_t)r * My + y0;
    int i = 0, e = 0;
    if (k < Kb) { i = row_ptr[r * Kb + k]; e = row_ptr[r * Kb + k + 1]; }
    float acc[SPMM_TY];
    #pragma unroll
    for (int t = 0; t < SPMM_TY; ++t) acc[t] = 0.0f;
    for (int j0 = 0; j0 < CP; j0 += JC) {
        const int jn = min(JC, CP - j0);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int t = 0; t < ny; ++t) {
            __global const float *src = data + (line0 + t) * CP + j0;
            for (int jj = lid; jj < jn; jj += ls) ldata[t * JC + jj] = src[jj];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int j1 = j0 + jn;
        for (; i < e; ++i) {
            const int j = col_j[i];
            if (j >= j1) break;
            const float v = val[i];
            #pragma unroll
            for (int t = 0; t < SPMM_TY; ++t)
                if (t < ny) acc[t] += v * ldata[t * JC + (j - j0)];
        }
    }
    if (k < Kb) {
        #pragma unroll
        for (int t = 0; t < SPMM_TY; ++t)
            if (t < ny) sino[(line0 + t) * Kstride + k] = alpha * acc[t];
    }
}
