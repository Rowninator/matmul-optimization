import sys
import numpy as np

def fill(n, seed):
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return (((i * 3 + j * 7 + seed) % 11) / 11).astype(np.float32)

n = int(sys.argv[1])
A, B = fill(n, 1), fill(n, 2)
C = A.astype(np.float64) @ B.astype(np.float64)
print(f"n={n}  numpy checksum={C.sum():.6e}")
if n <= 8:
    print(C.astype(np.float32))


# The last digit can differ at larger n because as the number of additions and multiplications increases, the accumulated rounding errors become more significant, which means the result becomes less precise.

# If conflicts cause the drop, then changing the data layout while keeping the total data about the same should make GFLOPS go up.

# in a 4×4 matrix, at what byte does row 1 (the second row) start?
# In a 4×4 matrix, assuming it is stored in row-major order (which is common in languages like C and Python with NumPy), each row contains 4 elements. If each element is a float32 (which takes 4 bytes), then:
# - Row 0 (the first row) starts at byte 0.
# - Row 1 (the second row) starts after the first row, which is 4 elements * 4 bytes/element = 16 bytes.

# how many floats fit in one 64 byte cache line?
# Since each float32 is 4 bytes, a 64-byte cache line can hold 64 / 4 = 16 floats.

# In a 4×4 matrix (n = 4), what is the column stride in bytes?
# In a 4×4 matrix stored in row-major order, the column stride refers to the number of bytes you need to move in memory to go from one element in a column to the next element in the same column.