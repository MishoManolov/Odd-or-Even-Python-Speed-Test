import random
import timeit
import array
import numpy as np
import fastops
from numba import njit

# Create a large array of random integers between 1 and 100 million
large_array = [random.randint(1, 100_000_000) for _ in range(10_000_000)]

# Create a large array of raw 64-bit integers
large_array_np = np.random.randint(1, 100_000_000, size=10_000_000, dtype=np.int64)

# Create a large array of raw 64-bit integers using the array module
c_large_array = array.array('q', (random.randint(1, 100_000_000) for _ in range(10_000_000)))

# Create a small array of raw 64-bit integers using the array module
c_small_array = array.array('q', (random.randint(1, 100) for _ in range(1000)))

def simple_modulo():
  res = 0
  for n in large_array:
    res += n % 2
  return res

def simple_bitwise():
  res = 0
  for n in large_array:
    res += n & 1
  return res

def numpy_modulo():
    return np.sum(large_array_np % 2)

def numpy_bitwise():
    return np.sum(large_array_np & 1)

@njit
def numba_modulo(arr):
    res = 0
    for n in arr:
        res += n % 2
    return res

@njit
def numba_bitwise(arr):
    res = 0
    for n in arr:
        res += n & 1
    return res

def main():
    retries = 200
    print(f"Naive modulo:\t\t\t{timeit.timeit(simple_modulo, number=50) / 50 * 1000 :.4f} ms")
    print(f"Bitwise:\t\t\t{timeit.timeit(simple_bitwise, number=50) / 50 * 1000 :.4f} ms")
    print(f"Numpy modulo:\t\t\t{timeit.timeit(numpy_modulo, number=100) / 100 * 1000 :.4f} ms")
    print(f"Numpy bitwise:\t\t\t{timeit.timeit(numpy_bitwise, number=100) / 100 * 1000 :.4f} ms")
    print(f"Numba modulo:\t\t\t{timeit.timeit(lambda: numba_modulo(c_large_array), number=1000) / 1000 * 1000 :.4f} ms")
    print(f"Numba bitwise:\t\t\t{timeit.timeit(lambda: numba_bitwise(c_large_array), number=1000) / 1000 * 1000 :.4f} ms")
    print(f"C extension modulo:\t\t{timeit.timeit(lambda: fastops.c_modulo_count(c_large_array), number=2000) / 2000 * 1000 :.4f} ms")
    print(f"C extension bitwise:\t\t{timeit.timeit(lambda: fastops.c_bitwise_count(c_large_array), number=2000) / 2000 * 1000 :.4f} ms")
    print(f"C extension modulo hardware:\t{timeit.timeit(lambda: fastops.c_modulo_count_hardware(c_large_array), number=2000) / 2000 * 1000 :.4f} ms")
    print(f"C extension bitwise hardware:\t{timeit.timeit(lambda: fastops.c_bitwise_count_hardware(c_large_array), number=2000) / 2000 * 1000 :.4f} ms")

if __name__ == "__main__":
    # "Warm up" Numba so compilation time isn't included in the benchmark
    numba_modulo(c_small_array)
    numba_bitwise(c_small_array)
    
    main()