# Matmul

# The Goal

This project set out to find out how to make 1024 x 1024 matrix multiplication faster, and why loop ordering, tiling, compiler vectorization, int8 arithmetic, and BLAS affect its speed.

## 1. Setup

- Windows + WSL (Ubuntu)
- 13th Gen Intel Core i7-13700K
- the i7-13700K itself has 16 cores (8 performance cores and 8 efficiency cores) and 24 threads. lscpu in WSL reports 24 logical CPUs (12 cores × 2 threads)
- GCC 15.2
- AVX2: 32-byte registers, 8 floats per register
- FMA3 also available
- L1 data cache: 49,152 bytes, 64-byte lines, 12 ways
- L2 cache: 2,097,152 bytes, 16 ways
- L3 cache: 30 MiB
- Matrix size: n = 1024
- Compiler flags: `-O2` and `-O3 -march=native`
- C timing: best of 3 runs with `clock_gettime(CLOCK_MONOTONIC)`
- NumPy: 2.3.5, using OpenBLAS in a pthread build

Matrix multiplication performs `2 * n^3` floating-point operations:

```text
GFLOPS = (2 * n^3) / (seconds * 10^9)
```

## 2. Running

```bash
./run.sh
python3 scripts/plot.py
```

`run.sh` builds both C versions and runs NumPy with one BLAS thread and all BLAS threads:

```bash
gcc -O2 src/bench.c -o bench_O2 -lm
gcc -O3 -march=native src/bench.c -o bench_O3native -lm
```

## 3. Results

![Matrix multiplication performance at n=1024](results/chart.png)

GOPS means billions of operations per second.

| Flags | Version | T | Seconds | GOPS | Checksum |
|---|---|---:|---:|---:|---:|
| O2 | ijk | 0 | 2.221599 | 0.967 | 2.218472e+08 |
| O2 | ikj | 0 | 0.078764 | 27.265 | 2.218472e+08 |
| O2 | int8_ikj | 0 | 0.078264 | 27.439 | 2.221650e+08 |
| O2 | tiled_ikj | 256 | 0.094230 | 22.790 | 2.218472e+08 |
| O3 native | ijk | 0 | 2.205826 | 0.974 | 2.218472e+08 |
| O3 native | ikj | 0 | 0.056826 | 37.791 | 2.218472e+08 |
| O3 native | int8_ikj | 0 | 0.059173 | 36.292 | 2.221650e+08 |
| O3 native | tiled_ikj | 256 | 0.073600 | 29.178 | 2.218472e+08 |
| BLAS, 1 thread | NumPy | 0 | 0.013683 | 156.940 | 2.218473e+08 |
| BLAS, all threads | NumPy | 0 | 0.001913 | 1122.776 | 2.218473e+08 |

Every float version matched NumPy's checksum within float rounding. The int8 checksum was 2.221650e+08, 0.143% off. The int8 relative error was 1.788e-03.


## 4. What Changed the Performance

### Loop reordering, cache conflicts, and tiling

The naive `ijk` loop walks down a column of `B` in its innermost loop. At n = 1024, consecutive reads of `B[k * n + j]` jump 4,096 bytes. This equals the L1 repeat distance, so reads repeatedly land in the same set and evict each other. The `ikj` inner loop instead steps 4 bytes across a row of `B`, using all 16 floats in each 64-byte cache line.

These numbers come from an earlier test, before adding `restrict`, when each loop was called through a function pointer and processed one value at a time. Reordering alone gave 7.9x improvement, while tiling alone gave 5.8x, so reordering helped more. Tiled `ijk` still reads `B` down a column, because its innermost loop is `k`, so it did not fix the cache problem.

Tiling did not help on top of `ikj`. Plain `ikj` reached 7.929 GFLOPS in the same earlier test, while tiled `ikj` reached 7.747 GFLOPS. Plain `ikj` already walks each 64-byte cache line contiguously, using all 16 floats; tiling instead breaks the inner `j` loop into chunks and adds stop-and-restart overhead without fixing a locality problem.

For tiled `ijk`, T = 16 was best at 5.847 GFLOPS because one 1024-byte tile fits in L1. The measured speed fell to 3.135 GFLOPS at T = 256. These numbers also come from an earlier test.

At O3 native, tiling still lost: tiled `ikj` reached 29.178 GFLOPS, while plain `ikj` reached 37.791 GFLOPS. A T = 256 tile is 262,144 bytes, much larger than the 49,152-byte L1 cache.

### Compiler alias checking

At n = 1024 and O2, `matmul3` called `ikj` through a function pointer and reached 7.743 GFLOPS. The directly called loop in `matmul4` reached 30.148 GFLOPS, about 3.9 times faster, with the same checksum.

GCC vectorized `matmul4` but not `matmul3`. It could see in `matmul4` that three separate `malloc` calls produced `A`, `B`, and `C`, so they could not overlap. Through the function pointer, GCC could not prove that they did not overlap. It therefore used a scalar loop that processed one float at a time instead of 4 SIMD lanes at once.

Adding `restrict` to `matmul3` let GCC vectorize the loop. Speed increased from 7.743 to 28.368 GFLOPS at n = 1024. Function-pointer lookup was not the main cause; it happens once per run and costs only nanoseconds.

### SIMD and int8

At O2, GCC used 16-byte vectors, or 4 floats at once. AVX2 uses 32-byte vectors, or 8 floats. At O3 native, `ikj` reached 37.791 GFLOPS versus 27.265 GFLOPS at O2, about 1.39 times faster.

For int8, I quantized both inputs and accumulated products in int32. In the earlier Day 4 test, int8 reached 0.91x float speed at O2 and O3 native. In the final harness, int8 ran at 1.01x float speed at O2 and 0.96x at O3 native.

At O3 native, one AVX2 register holds 32 int8 values of B, but products must be added into 4-byte C values. Only 8 of these fit in a register, the same as for 8 floats.

### The gap to BLAS

One thread of OpenBLAS reached 156.940 GFLOPS, about 4.2 times faster than my best version, O3-native `ikj` at 37.791 GFLOPS. All-thread OpenBLAS reached 1122.776 GFLOPS, about 7.2 times faster than one-thread OpenBLAS.

In my inner loop, each multiply-add reads C and B and writes C back. Each C entry is read and written back 1024 times. Wider SIMD alone cannot explain the gap: GCC's vectorization report shows my O3 native `ikj` loop already uses 32-byte vectors, 8 floats at a time.

OpenBLAS could keep blocks of C in several registers, so each C entry would be read and written only once. It could also use smaller tiles that fit in L1, as opposed to my T = 256 tile. Packing a tile into a contiguous buffer may support this memory-access pattern.

## 5. Limitations

- **One machine:** All results come from one i7-13700K system, so these rankings may not apply to other CPUs or BLAS builds.
- **One matrix size:** Every run used n = 1024. At other sizes, cache behavior and tile effects can change, especially near the n = 1024 cache set conflict.
- **Single-core C code:** My C versions ran on one core, while OpenBLAS "all threads" used up to 24 logical CPUs, so the parallel BLAS speed is not a single-kernel comparison.
- **WSL and mixed cores:** The chip has 16 cores, while WSL shows 24 logical CPUs across 12 cores, so WSL thread placement and mixed-core scheduling can affect repeated runs.
- **Timing noise:** Each C result is the best of 3 runs and each NumPy result is the best of 5 runs, so the final values do not include variance or confidence intervals.
- **Run variability:** OpenBLAS on all threads ran at 1122.776 GOPS in one run and 602.379 GOPS in a fresh clone run, so the all-thread result can vary substantially between runs.

## 6. Next Steps

- **Study more matrix sizes:** I would run the benchmark across several n values, because cache conflicts and the best tile size can change with matrix size.
- **Test more tile sizes and repeats:** I would sweep tile sizes and run each case several times, because this would show whether small L1-fitting tiles improve speed and whether the timing differences are reliable.