#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void fill(float *M, int n, int seed) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            M[i * n + j] = (float)((i * 3 + j * 7 + seed) % 11) / 11.0f;
}

/* PASTE your gflops() from Day 3 here. */
static double gflops(int n, double seconds) {
    /* (2 * n^3) operations in n^2 iterations, divided by 1e9 for Giga */
    return (2.0 * n * n * n) / (1e9 * seconds);
    // “2.0 * n * n * n is in FLOPs. seconds is in seconds. Dividing the first by the second gives FLOPs/second. Dividing by 1e9 as well gives GFLOPs.”
}

static void matmul_ikj( const float *restrict A,  const float *restrict B, float *restrict C, int n) {
    memset(C, 0, sizeof(float) * n * n);
    // i indexes rows of A and C
    // k indexes columns of A and rows of B
    // j indexes columns of B and C
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            for (int j = 0; j < n; j++) {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

/* TODO: symmetric int8 quantization of an n x n matrix.
   1. Find the largest absolute value in X (fabsf gives a float's absolute value).
   2. scale = that value / 127.
   3. Q[i] = X[i] / scale, ROUNDED to the nearest integer (lrintf rounds).
   4. Return scale, so the result can be converted back later. */
static float quantize(const float *X, int8_t *Q, int n) {
    float max_val = 0.0f;
    for (int i = 0; i < n * n; i++) {
        float abs_val = fabsf(X[i]);
        if (abs_val > max_val) max_val = abs_val;
    }
    float scale = max_val / 127.0f;
    for (int i = 0; i < n * n; i++) {
        Q[i] = (int8_t)lrintf(X[i] / scale);
    }
    return scale;
}

/* TODO: the same i, k, j loop on int8 inputs, adding into 32-bit integers.
   Before writing it, compute the largest possible value of one C entry. */
static void matmul_ikj_int8( const int8_t *restrict A,  const int8_t *restrict B, int32_t *restrict C, int n) {
    memset(C, 0, sizeof(int32_t) * n * n);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            int8_t a_ik = A[i * n + k];
            for (int j = 0; j < n; j++) {
                C[i * n + j] += (int32_t)a_ik * (int32_t)B[k * n + j];
            }
        }
    }
}

/* Relative error: size of (Cq - C) divided by size of C, using the
   Frobenius norm (square root of the sum of squares of all entries). */
static double rel_error(const float *C, const float *Cq, int n) {
    double diff = 0.0, ref = 0.0;
    for (int i = 0; i < n * n; i++) {
        double d = (double)Cq[i] - C[i];
        diff += d * d;
        ref  += (double)C[i] * C[i];
    }
    return sqrt(diff / ref);
}

static void matmul_ijk( const float *restrict A,  const float *restrict B, float *restrict C, int n) {
    memset(C, 0, sizeof(float) * n * n);
    // i indexes rows of A and C
    // j indexes columns of B and C
    // k indexes columns of A and rows of B
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < n; k++) {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

static void tiled_ikj( const float *restrict A,  const float *restrict B, float *restrict C, int n, int T) {
    memset(C, 0, sizeof(float) * n * n);
    // ii: starting row of the current tile (0, T, 2T, ...)
    // kk: starting column of the current tile in A and starting row of the current tile in B
    // jj: starting column of the current tile (0, T, 2T, ...)
    for (int ii = 0; ii < n; ii += T) {
        for (int kk = 0; kk < n; kk += T) {
            for (int jj = 0; jj < n; jj += T) {
                // i:  actual matrix row, running from ii to ii + T - 1
                // k:  actual matrix column, running from kk to kk + T - 1
                // j:  actual matrix column, running from jj to jj + T - 1
                for (int i = ii; i < ii + T; i++) {
                    for (int k = kk; k < kk + T; k++) {
                        for (int j = jj; j < jj + T; j++) {
                            C[i * n + j] += A[i * n + k] * B[k * n + j];
                        }
                    }
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { printf("usage: ./bench N VERSION [T]\n"); return 1; }
    int n = atoi(argv[1]);
    const char *v = argv[2];
    int T = (argc > 3) ? atoi(argv[3]) : 0;

    if (strcmp(v, "tiled_ikj") == 0 && (T <= 0 || n % T != 0)) { printf("tiled versions need a tile size T that divides N\n"); return 1; }

    float *A = malloc(sizeof(float) * n * n), *B = malloc(sizeof(float) * n * n);
    float *C = malloc(sizeof(float) * n * n);
    int8_t *Aq = malloc(n * n), *Bq = malloc(n * n);
    int32_t *Ci = malloc(sizeof(int32_t) * n * n);

    fill(A, n, 1); fill(B, n, 2);

    float sa = 1, sb = 1;
    if (strcmp(v, "int8_ikj") == 0) { sa = quantize(A, Aq, n); sb = quantize(B, Bq, n); }

    double best = 1e30;
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_seconds();
        if      (strcmp(v, "ikj") == 0)       matmul_ikj(A, B, C, n);
        else if (strcmp(v, "ijk") == 0)       matmul_ijk(A, B, C, n);
        else if (strcmp(v, "tiled_ikj") == 0) tiled_ikj(A, B, C, n, T);
        else if (strcmp(v, "int8_ikj") == 0)  matmul_ikj_int8(Aq, Bq, Ci, n);
        else { printf("unknown version %s\n", v); return 1; }
        double t = now_seconds() - t0;
        if (t < best) best = t;
    }

    if (strcmp(v, "int8_ikj") == 0)
        for (int i = 0; i < n * n; i++) C[i] = Ci[i] * sa * sb;

    double checksum = 0.0;
    for (int i = 0; i < n * n; i++) checksum += C[i];

    printf("%s,%d,%d,%.6f,%.3f,%.6e\n", v, n, T, best, gflops(n, best), checksum);

    free(A); free(B); free(C); free(Aq); free(Bq); free(Ci);
}
