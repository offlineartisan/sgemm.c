#include "kernel.h"
#include <immintrin.h>

#define min(x, y) ((x) < (y) ? (x) : (y))

#ifndef NTHREADS
    #define NTHREADS 8
#endif

#define MC (16 * (40 / NTHREADS) * NTHREADS)
#define NC (6 * (800 / NTHREADS) * NTHREADS)
#define KC 500

#ifndef OMP_SCHEDULE
    #define OMP_SCHEDULE auto
#endif

#define PRAGMA_OMP_PARALLEL_FOR _Pragma("omp parallel for schedule(OMP_SCHEDULE) num_threads(NTHREADS)")

static float blockA_packed[MC * KC] __attribute__((aligned(64)));
static float blockB_packed[NC * KC] __attribute__((aligned(64)));

void pack_panelB(float* restrict B, float* restrict blockB_packed, int nr, int kc, int K) {
    if (nr == 6) {
        const float* restrict b0 = B;
        const float* restrict b1 = B + K;
        const float* restrict b2 = B + 2 * K;
        const float* restrict b3 = B + 3 * K;
        const float* restrict b4 = B + 4 * K;
        const float* restrict b5 = B + 5 * K;
        int p = 0;
        for (; p + 4 <= kc; p += 4) {
            __m128 r0 = _mm_loadu_ps(b0 + p);
            __m128 r1 = _mm_loadu_ps(b1 + p);
            __m128 r2 = _mm_loadu_ps(b2 + p);
            __m128 r3 = _mm_loadu_ps(b3 + p);
            __m128 t0 = _mm_unpacklo_ps(r0, r1);
            __m128 t1 = _mm_unpackhi_ps(r0, r1);
            __m128 t2 = _mm_unpacklo_ps(r2, r3);
            __m128 t3 = _mm_unpackhi_ps(r2, r3);
            __m128 c0 = _mm_movelh_ps(t0, t2);
            __m128 c1 = _mm_movehl_ps(t2, t0);
            __m128 c2 = _mm_movelh_ps(t1, t3);
            __m128 c3 = _mm_movehl_ps(t3, t1);

            _mm_storeu_ps(blockB_packed + 0, c0);
            blockB_packed[4] = b4[p + 0];
            blockB_packed[5] = b5[p + 0];

            _mm_storeu_ps(blockB_packed + 6, c1);
            blockB_packed[10] = b4[p + 1];
            blockB_packed[11] = b5[p + 1];

            _mm_storeu_ps(blockB_packed + 12, c2);
            blockB_packed[16] = b4[p + 2];
            blockB_packed[17] = b5[p + 2];

            _mm_storeu_ps(blockB_packed + 18, c3);
            blockB_packed[22] = b4[p + 3];
            blockB_packed[23] = b5[p + 3];

            blockB_packed += 24;
        }
        for (; p < kc; p++) {
            blockB_packed[0] = b0[p];
            blockB_packed[1] = b1[p];
            blockB_packed[2] = b2[p];
            blockB_packed[3] = b3[p];
            blockB_packed[4] = b4[p];
            blockB_packed[5] = b5[p];
            blockB_packed += 6;
        }
        return;
    }

    for (int p = 0; p < kc; p++) {
        for (int j = 0; j < nr; j++) {
            *blockB_packed++ = B[j * K + p];
        }
        for (int j = nr; j < 6; j++) {
            *blockB_packed++ = 0;
        }
    }
}

void pack_blockB(float* B, float* blockB_packed, int nc, int kc, int K) {
    PRAGMA_OMP_PARALLEL_FOR
    for (int j = 0; j < nc; j += 6) {
        int nr = min(6, nc - j);
        pack_panelB(&B[j * K], &blockB_packed[j * kc], nr, kc, K);
    }
}

void pack_panelA(float* restrict A, float* restrict blockA_packed, int mr, int kc, int M) {
    if (mr == 16) {
        int p = 0;
        for (; p + 4 <= kc; p += 4) {
            const float* a0 = A + p * M;
            const float* a1 = a0 + M;
            const float* a2 = a1 + M;
            const float* a3 = a2 + M;
            _mm256_storeu_ps(blockA_packed + 0, _mm256_loadu_ps(a0));
            _mm256_storeu_ps(blockA_packed + 8, _mm256_loadu_ps(a0 + 8));
            _mm256_storeu_ps(blockA_packed + 16, _mm256_loadu_ps(a1));
            _mm256_storeu_ps(blockA_packed + 24, _mm256_loadu_ps(a1 + 8));
            _mm256_storeu_ps(blockA_packed + 32, _mm256_loadu_ps(a2));
            _mm256_storeu_ps(blockA_packed + 40, _mm256_loadu_ps(a2 + 8));
            _mm256_storeu_ps(blockA_packed + 48, _mm256_loadu_ps(a3));
            _mm256_storeu_ps(blockA_packed + 56, _mm256_loadu_ps(a3 + 8));
            blockA_packed += 64;
        }
        for (; p < kc; p++) {
            const float* ap = A + p * M;
            _mm256_storeu_ps(blockA_packed, _mm256_loadu_ps(ap));
            _mm256_storeu_ps(blockA_packed + 8, _mm256_loadu_ps(ap + 8));
            blockA_packed += 16;
        }
        return;
    }

    for (int p = 0; p < kc; p++) {
        for (int i = 0; i < mr; i++) {
            *blockA_packed++ = A[p * M + i];
        }
        for (int i = mr; i < 16; i++) {
            *blockA_packed++ = 0;
        }
    }
}

void pack_blockA(float* A, float* blockA_packed, int mc, int kc, int M) {
    PRAGMA_OMP_PARALLEL_FOR
    for (int i = 0; i < mc; i += 16) {
        int mr = min(16, mc - i);
        pack_panelA(&A[i], &blockA_packed[i * kc], mr, kc, M);
    }
}

void matmul(float* A, float* B, float* C, int M, int N, int K) {

    // The function computes C[M x N] = A[M x K] @ B[K x N]
    // All operands are stored in column-major format, with lda=M, ldb=K, ldc=M

    for (int j = 0; j < N; j += NC) {
        int nc = min(NC, N - j);
        int kc = min(KC, K);
        pack_blockB(&B[j * K], blockB_packed, nc, kc, K);
        for (int i = 0; i < M; i += MC) {
            int mc = min(MC, M - i);
            pack_blockA(&A[i], blockA_packed, mc, kc, M);
            PRAGMA_OMP_PARALLEL_FOR
            for (int jr = 0; jr < nc; jr += 6) {
                int nr = min(6, nc - jr);
                for (int ir = 0; ir < mc; ir += 16) {
                    int mr = min(16, mc - ir);
                    kernel_16x6_zero_init_accum(&blockA_packed[ir * kc],
                                                &blockB_packed[jr * kc],
                                                &C[(j + jr) * M + (i + ir)],
                                                mr,
                                                nr,
                                                kc,
                                                M);
                }
            }
        }
        for (int p = kc; p < K; p += KC) {
            int kc = min(KC, K - p);
            pack_blockB(&B[j * K + p], blockB_packed, nc, kc, K);
            for (int i = 0; i < M; i += MC) {
                int mc = min(MC, M - i);
                pack_blockA(&A[p * M + i], blockA_packed, mc, kc, M);
                PRAGMA_OMP_PARALLEL_FOR
                for (int jr = 0; jr < nc; jr += 6) {
                    int nr = min(6, nc - jr);
                    for (int ir = 0; ir < mc; ir += 16) {
                        int mr = min(16, mc - ir);
                        kernel_16x6_load_accum(&blockA_packed[ir * kc],
                                               &blockB_packed[jr * kc],
                                               &C[(j + jr) * M + (i + ir)],
                                               mr,
                                               nr,
                                               kc,
                                               M);
                    }
                }
            }
        }
    }
}

void matmul_naive(float* A, float* B, float* C, int m, int n, int k) {
#pragma omp parallel for collapse(2) num_threads(NTHREADS)
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float accumulator = 0;
            for (int p = 0; p < k; p++) {
                accumulator += A[p * m + i] * B[j * k + p];
            }
            C[j * m + i] = accumulator;
        }
    }
}
