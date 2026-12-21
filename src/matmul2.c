/* Matmul Project Day 2: loop order experiment
 *
 * Save as ~/matmulproj/matmul2.c (leave your Day 1 file untouched).
 * Compile:  gcc -O2 matmul2.c -o matmul2
 * Run:      ./matmul2 512 ijk     (then every order, at 512 and 1024)
 */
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

/* PASTE your gflops() from Day 1 here (replace this stub). */
static double gflops(int n, double seconds) {
    /* (2 * n^3) operations in n^2 iterations, divided by 1e9 for Giga */
    return (2.0 * n * n * n) / (1e9 * seconds);
    // “2.0 * n * n * n is in FLOPs. seconds is in seconds. Dividing the first by the second gives FLOPs/second. Dividing by 1e9 as well gives GFLOPs.”
}

/* Every version must start by zeroing C, because the reordered loops
   add into C[i * n + j] a little at a time. */

/* Your Day 1 order: i, j, k. PASTE your Day 1 loop here. */
static void matmul_ijk(const float *A, const float *B, float *C, int n) {
    memset(C, 0, sizeof(float) * n * n);
    /* your Day 1 loop */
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

/* TODO: same body, loops in order i, k, j. */
static void matmul_ikj(const float *A, const float *B, float *C, int n) {
    memset(C, 0, sizeof(float) * n * n);
    /* your code here */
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

/* TODO: write matmul_jik, matmul_jki, matmul_kij, matmul_kji the same way. */
static void matmul_jik(const float *A, const float *B, float *C, int n) {
    memset(C, 0, sizeof(float) * n * n);
    // j indexes columns of B and C
    // i indexes rows of A and C
    // k indexes columns of A and rows of B
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < n; k++) {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

static void matmul_jki(const float *A, const float *B, float *C, int n) {
    memset(C, 0, sizeof(float) * n * n);
    // j indexes columns of B and C
    // k indexes columns of A and rows of B
    // i indexes rows of A and C
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < n; k++) {
            for (int i = 0; i < n; i++) {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

static void matmul_kij(const float *A, const float *B, float *C, int n) {
    memset(C, 0, sizeof(float) * n * n);
    // k indexes columns of A and rows of B
    // i indexes rows of A and C
    // j indexes columns of B and C
    for (int k = 0; k < n; k++) {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

static void matmul_kji(const float *A, const float *B, float *C, int n) {
    memset(C, 0, sizeof(float) * n * n);
    // k indexes columns of A and rows of B
    // j indexes columns of B and C
    // i indexes rows of A and C
    for (int k = 0; k < n; k++) {
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { printf("usage: ./matmul2 N ORDER   (e.g. ./matmul2 512 ikj)\n"); return 1; }
    int n = atoi(argv[1]);
    const char *order = argv[2];

    void (*f)(const float *, const float *, float *, int) = NULL;
    if      (strcmp(order, "ijk") == 0) f = matmul_ijk;
    else if (strcmp(order, "ikj") == 0) f = matmul_ikj;
    else if (strcmp(order, "jik") == 0) f = matmul_jik;
    else if (strcmp(order, "jki") == 0) f = matmul_jki;
    else if (strcmp(order, "kij") == 0) f = matmul_kij;
    else if (strcmp(order, "kji") == 0) f = matmul_kji;
    else { printf("unknown order %s\n", order); return 1; }

    float *A = malloc(sizeof(float) * n * n);
    float *B = malloc(sizeof(float) * n * n);
    float *C = malloc(sizeof(float) * n * n);
    fill(A, n, 1);
    fill(B, n, 2);

    double best = 1e30;
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_seconds();
        f(A, B, C, n);
        double t = now_seconds() - t0;
        if (t < best) best = t;
    }

    double checksum = 0.0;
    for (int i = 0; i < n * n; i++) checksum += C[i];

    printf("order=%s  n=%d  best_time=%.4f s  GFLOPS=%.3f  checksum=%.6e\n",
           order, n, best, gflops(n, best), checksum);
    free(A); free(B); free(C);
    return 0;
}


// i, k, j and k, i, j were fastest because their innermost loop walks ___ and ___ along rows at 4 bytes per step, so all ___ floats in each 64 byte cache line get used before the loop needs a new line, while A ___. They reached ___ and ___ GFLOPS at n = 1024.