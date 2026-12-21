import sys, time
import numpy as np

def fill(n, seed):
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return (((i * 3 + j * 7 + seed) % 11) / 11).astype(np.float32)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
A, B = fill(n, 1), fill(n, 2)
A @ B                                   # warm-up run, not timed
best = float("inf")
for _ in range(5):
    t0 = time.perf_counter()
    C = A @ B
    best = min(best, time.perf_counter() - t0)
print(f"numpy,{n},0,{best:.6f},{2 * n**3 / best / 1e9:.3f},{C.astype(np.float64).sum():.6e}")