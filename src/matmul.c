#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Seconds from a monotonic clock (not affected by system clock changes). */
static double now_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* Deterministic inputs so NumPy can rebuild the same matrices. */
static void fill(float *M, int n, int seed) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            M[i * n + j] = (float)((i * 3 + j * 7 + seed) % 11) / 11.0f;

}

/* TODO: naive triple loop computing C = A * B (all n x n, row-major).
   Before writing it, add a comment saying what i, j, and k each index. */
static void matmul_naive(const float *A, const float *B, float *C, int n) {
    /* your code here */
    // i indexes rows of A and C
    // j indexes columns of B and C
    // k indexes columns of A and rows of B
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            C[i * n + j] = 0.0f;
            for (int k = 0; k < n; k++) {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

/* TODO: return billions of floating-point operations per second.
   Label the units of each quantity in a comment. */
static double gflops(int n, double seconds) {
    /* (2 * n^3) operations in n^3 iterations, divided by 1e9 for Giga */
    return (2.0 * n * n * n) / (1e9 * seconds);
    // “2.0 * n * n * n is in FLOPs. seconds is in seconds. Dividing the first by the second gives FLOPs/second. Dividing by 1e9 as well gives GFLOPs.”
}

int main(int argc, char **argv) {
    int n = (argc > 1) ? atoi(argv[1]) : 512;
    float *A = malloc(sizeof(float) * n * n);
    float *B = malloc(sizeof(float) * n * n);
    float *C = malloc(sizeof(float) * n * n);
    fill(A, n, 1);
    fill(B, n, 2);

    double best = 1e30;              /* best of 3 runs, to reduce noise */
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_seconds();
        matmul_naive(A, B, C, n);
        double t = now_seconds() - t0;
        if (t < best) best = t;
    }

    double checksum = 0.0;           /* sum of all entries of C */
    for (int i = 0; i < n * n; i++) checksum += C[i];

    printf("n=%d  best_time=%.4f s  GFLOPS=%.3f  checksum=%.6e\n",
           n, best, gflops(n, best), checksum);
    free(A); free(B); free(C);
    return 0;
}


# At a stride of 4,096 bytes, each 64 byte line the loop loads gives it 64 useful bytes. At a stride of 4 bytes, each line gives it 16 useful bytes. So the orders that should be fastest are the ones whose innermost loop uses a stride of 64 bytes.

# I think reordering will help more, because it can improve cache locality, and the stride of 4 bytes shows it.