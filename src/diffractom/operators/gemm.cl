// Batched strided GEMM in float32, row-major: for each batch b,
//   C_b = alpha * op(A_b) @ op(B_b) + beta * C_b,   op(X) = X or X^T,
// with C_b (M, N), op(A_b) (M, K), op(B_b) (K, N). beta = 0 overwrites C (C is not read, so it may hold NaN).
//
// Compile-time parameters (-D): TSM, TSN, TSK (tile of C per work-group and the K chunk held in local memory),
// WPTM, WPTN (outputs per work-item in M and N), A_T, B_T (1 = transposed).
// Work-group (TSN / WPTN, TSM / WPTM); work-item (tn, tm) computes C rows tm + i * RTSM, columns tn + j * RTSN,
// so consecutive work-items read consecutive local-memory words and store consecutive columns of C.
//
// Edges: rows of A beyond M and columns of B beyond N are clamped to the last valid one (those outputs are
// never stored); K beyond the last chunk is zero-filled in both A and B.
// Accuracy: each K chunk is summed into its own partial sums, which are then added to the accumulators
// (two-level summation: error growth ~ TSK + K / TSK instead of K).

#define RTSM (TSM / WPTM)
#define RTSN (TSN / WPTN)
#define NTHREADS (RTSM * RTSN)
#define LPTA ((TSM * TSK) / NTHREADS)
#define LPTB ((TSN * TSK) / NTHREADS)

__kernel __attribute__((reqd_work_group_size(RTSN, RTSM, 1)))
void gemm_batched(const int M, const int N, const int K,
                  const float alpha, const float beta,
                  __global const float* restrict A, const long a_off, const int lda, const long a_stride,
                  __global const float* restrict B, const long b_off, const int ldb, const long b_stride,
                  __global float* restrict C, const long c_off, const int ldc, const long c_stride,
                  const int batch0)
{
    const int tn = get_local_id(0);
    const int tm = get_local_id(1);
    const int lid = tm * RTSN + tn;
    const int col0 = get_group_id(0) * TSN;
    const int row0 = get_group_id(1) * TSM;
    const long b = (long)batch0 + get_group_id(2);

    A += a_off + b * a_stride;
    B += b_off + b * b_stride;
    C += c_off + b * c_stride;

    // padding: tiles filled along k from global memory get a stride that is not a multiple of the banks
#if A_T
    __local float As[TSK][TSM];
#else
    __local float As[TSK][TSM + 1];
#endif
#if B_T
    __local float Bs[TSK][TSN + 1];
#else
    __local float Bs[TSK][TSN];
#endif

    float acc[WPTM][WPTN];
    #pragma unroll
    for (int i = 0; i < WPTM; i++) {
        #pragma unroll
        for (int j = 0; j < WPTN; j++) acc[i][j] = 0.0f;
    }

    for (int k0 = 0; k0 < K; k0 += TSK) {
        #pragma unroll
        for (int l = 0; l < LPTA; l++) {
            const int idx = lid + l * NTHREADS;
#if A_T
            const int mm = idx % TSM, kk = idx / TSM;      // A stored (K, M): contiguous along m
            const int r = min(row0 + mm, M - 1);
            const int kg = k0 + kk;
            As[kk][mm] = (kg < K) ? A[kg * lda + r] : 0.0f;
#else
            const int kk = idx % TSK, mm = idx / TSK;      // A stored (M, K): contiguous along k
            const int r = min(row0 + mm, M - 1);
            const int kg = k0 + kk;
            As[kk][mm] = (kg < K) ? A[r * lda + kg] : 0.0f;
#endif
        }
        #pragma unroll
        for (int l = 0; l < LPTB; l++) {
            const int idx = lid + l * NTHREADS;
#if B_T
            const int kk = idx % TSK, nn = idx / TSK;      // B stored (N, K): contiguous along k
            const int c = min(col0 + nn, N - 1);
            const int kg = k0 + kk;
            Bs[kk][nn] = (kg < K) ? B[c * ldb + kg] : 0.0f;
#else
            const int nn = idx % TSN, kk = idx / TSN;      // B stored (K, N): contiguous along n
            const int c = min(col0 + nn, N - 1);
            const int kg = k0 + kk;
            Bs[kk][nn] = (kg < K) ? B[kg * ldb + c] : 0.0f;
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float part[WPTM][WPTN];
        #pragma unroll
        for (int i = 0; i < WPTM; i++) {
            #pragma unroll
            for (int j = 0; j < WPTN; j++) part[i][j] = 0.0f;
        }
        #pragma unroll
        for (int k = 0; k < TSK; k++) {
            float a[WPTM], bb[WPTN];
            #pragma unroll
            for (int i = 0; i < WPTM; i++) a[i] = As[k][tm + i * RTSM];
            #pragma unroll
            for (int j = 0; j < WPTN; j++) bb[j] = Bs[k][tn + j * RTSN];
            #pragma unroll
            for (int i = 0; i < WPTM; i++) {
                #pragma unroll
                for (int j = 0; j < WPTN; j++) part[i][j] = fma(a[i], bb[j], part[i][j]);
            }
        }
        #pragma unroll
        for (int i = 0; i < WPTM; i++) {
            #pragma unroll
            for (int j = 0; j < WPTN; j++) acc[i][j] += part[i][j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int i = 0; i < WPTM; i++) {
        const int r = row0 + tm + i * RTSM;
        if (r < M) {
            #pragma unroll
            for (int j = 0; j < WPTN; j++) {
                const int c = col0 + tn + j * RTSN;
                if (c < N) {
                    const int o = r * ldc + c;
                    C[o] = (beta == 0.0f) ? alpha * acc[i][j] : fma(beta, C[o], alpha * acc[i][j]);
                }
            }
        }
    }
}
