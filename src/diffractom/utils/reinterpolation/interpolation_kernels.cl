// Sparse interpolation f_interp[..., m] = sum_k G[m, k] f[..., k] (CSR rows of G sorted by column, built on the host:
// neighbors.py). One work item per output entry; the rows are summed in column order.

__kernel void smooth_reinterpolate(
    __global const float *coefficients,
    __global const int *row_ptr,
    __global const int *col_indices,
    __global const float *weights,
    __global float *output,
    const int N,
    const int K,
    const int M
){
    int gid = get_global_id(0);

    int total = N * M;

    if (gid >= total)
        return;

    int m = gid % M;
    int n = gid / M;

    int start = row_ptr[m];
    int end   = row_ptr[m + 1];

    float sum = 0.0f;

    for (int j = start; j < end; ++j)
    {
        int k = col_indices[j];

        sum +=
            weights[j]
            * coefficients[n * K + k];
    }

    output[n * M + m] = sum;
}
