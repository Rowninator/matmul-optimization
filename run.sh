#!/usr/bin/env bash
# Rebuild every version and regenerate results/results.csv (n = 1024).
set -e
N=1024
T=256
mkdir -p results
gcc -O2 src/bench.c -o bench_O2 -lm
gcc -O3 -march=native src/bench.c -o bench_O3native -lm
echo "flags,version,n,T,seconds,gops,checksum" > results/results.csv
for f in O2 O3native; do
  for v in ijk ikj int8_ikj; do
    echo "$f,$(./bench_$f $N $v)" >> results/results.csv
  done
  echo "$f,$(./bench_$f $N tiled_ikj $T)" >> results/results.csv
done
echo "blas_1thread,$(OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/blas.py $N)" >> results/results.csv
echo "blas_allthreads,$(python3 scripts/blas.py $N)" >> results/results.csv
cat results/results.csv
