#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

/* PASTE your gflops() from Day 2 here (with the corrected comment). */
static double gflops(int n, double seconds) {
    /* (2 * n^3) operations in n^2 iterations, divided by 1e9 for Giga */
    return (2.0 * n * n * n) / (1e9 * seconds);
    // “2.0 * n * n * n is in FLOPs. seconds is in seconds. Dividing the first by the second gives FLOPs/second. Dividing by 1e9 as well gives GFLOPs.”
}

// static int T = 0;   /* tile size, set from the command line */

static void matmul_ijk(const float *A, const float *B, float *C, int n) {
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

static void matmul_ikj(const float *restrict A, const float *restrict B, float *restrict C, int n) {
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
/* TODO: tiled i, j, k. Outer loops ii, jj, kk step by T over tile starts;
   inner loops i, j, k run over the entries inside one tile.
   Label what ii and i each mean in a comment first. */
static void tiled_ijk(const float *A, const float *B, float *C, int n) {
    memset(C, 0, sizeof(float) * n * n);
    // ii: starting row of the current tile (0, T, 2T, ...)
    // jj: starting column of the current tile (0, T, 2T, ...)
    // kk: starting column of the current tile in A and starting row of the current tile in B
    for (int ii = 0; ii < n; ii += T) {
        for (int jj = 0; jj < n; jj += T) {
            for (int kk = 0; kk < n; kk += T) {
                // i:  actual matrix row, running from ii to ii + T - 1
                // j:  actual matrix column, running from jj to jj + T - 1
                // k:  column in A, row in B, running from kk to kk + T − 1
                for (int i = ii; i < ii + T; i++) {
                    for (int j = jj; j < jj + T; j++) {
                        for (int k = kk; k < kk + T; k++) {
                            C[i * n + j] += A[i * n + k] * B[k * n + j];
                        }
                    }
                }
            }
        }
    } 

/* TODO: tiled i, k, j. Same idea, with the tile loops in order ii, kk, jj
   and the entry loops in order i, k, j. */
static void tiled_ikj(restrict const float *A, restrict const float *B, restrict float *C, int n, int T) {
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
    if (argc < 3) { printf("usage: ./matmul3 N VERSION [T]\n"); return 1; }
    int n = atoi(argv[1]);
    const char *v = argv[2];
    T = (argc > 3) ? atoi(argv[3]) : 0;
    void (*f)(const float *, const float *, float *, int) = NULL;
    int tiled = 0;
    if      (strcmp(v, "ijk") == 0) f = matmul_ijk;
    else if (strcmp(v, "ikj") == 0) f = matmul_ikj;
    else if (strcmp(v, "tiled_ijk") == 0) { f = tiled_ijk; tiled = 1; }
    else if (strcmp(v, "tiled_ikj") == 0) { f = tiled_ikj; tiled = 1; }
    else { printf("unknown version %s\n", v); return 1; }
    if (tiled && (T <= 0 || n % T != 0)) { printf("tiled versions need a tile size T that divides N\n"); return 1; }

    float *A = malloc(sizeof(float) * n * n), *B = malloc(sizeof(float) * n * n), *C = malloc(sizeof(float) * n * n);
    fill(A, n, 1); fill(B, n, 2);
    double best = 1e30;
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_seconds(); f(A, B, C, n); double t = now_seconds() - t0;
        if (t < best) best = t;
    }
    double checksum = 0.0;
    for (int i = 0; i < n * n; i++) checksum += C[i];
    printf("version=%s  n=%d  T=%d  best_time=%.4f s  GFLOPS=%.3f  checksum=%.6e\n", v, n, T, best, gflops(n, best), checksum);
    free(A); free(B); free(C); return 0;
}
