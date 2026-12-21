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

static void matmul_ikj(const float *A, const float *B, float *C, int n) {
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
static void matmul_ikj_int8(const int8_t *A, const int8_t *B, int32_t *C, int n) {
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

int main(int argc, char **argv) {
    int n = (argc > 1) ? atoi(argv[1]) : 1024;
    float *A = malloc(sizeof(float) * n * n), *B = malloc(sizeof(float) * n * n);
    float *C = malloc(sizeof(float) * n * n), *Cq = malloc(sizeof(float) * n * n);
    int8_t *Aq = malloc(n * n), *Bq = malloc(n * n);
    int32_t *Ci = malloc(sizeof(int32_t) * n * n);
    fill(A, n, 1); fill(B, n, 2);

    double best_f = 1e30, best_q = 1e30;
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_seconds(); matmul_ikj(A, B, C, n); double t = now_seconds() - t0;
        if (t < best_f) best_f = t;
    }
    float sa = quantize(A, Aq, n), sb = quantize(B, Bq, n);
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_seconds(); matmul_ikj_int8(Aq, Bq, Ci, n); double t = now_seconds() - t0;
        if (t < best_q) best_q = t;
    }
    for (int i = 0; i < n * n; i++) Cq[i] = Ci[i] * sa * sb;   /* convert back to floats */

    double checksum = 0.0;
    for (int i = 0; i < n * n; i++) checksum += C[i];
    printf("n=%d  float: %.4f s, %.3f GFLOPS  |  int8: %.4f s, %.3f GOPS  |  speedup %.2fx  |  rel error %.3e  |  float checksum %.6e\n",
           n, best_f, gflops(n, best_f), best_q, gflops(n, best_q), best_f / best_q, rel_error(C, Cq, n), checksum);
    free(A); free(B); free(C); free(Cq); free(Aq); free(Bq); free(Ci);
    return 0;
}
