# Beyond Bitwise: 140x Single-Threaded Performance Optimizations in Python & C

Welcome to the repository for the companion article: **"Beyond Bitwise: How I Sped Up a Simple Python Operation by 140x On a Single Thread"**. 

This project explores the micro-architectural boundaries of single-threaded computational performance. What started as a validation of the classic programming myth—*“bitwise AND (`& 1`) is faster than modulo (`% 2`)"*—evolved into a deep dive into Python C Extensions, Just-In-Time (JIT) compilation, compiler branchless optimization behavior, and explicit AVX2 SIMD hardware vectorization.

## 📊 The Master Leaderboard

The benchmarks evaluate the time taken to process an array of **10 million random 64-bit integers** to check for odd/even values, averaged over 10 consecutive iterations.

| Implementation Stack | Operation | Avg. Execution Time | Speedup vs. Baseline | Inside-Stack Gain (Bitwise vs. Modulo) |
| :--- | :---: | :---: | :---: | :---: |
| **Pure Python** | Modulo (`% 2`) <br> Bitwise (`& 1`) | 498.43 ms <br> 422.74 ms | Baseline (1.0x) <br> **1.18x** | — <br> **1.18x faster** |
| **NumPy** | Modulo (`% 2`) <br> Bitwise (`& 1`) | 104.36 ms <br> 27.04 ms | 4.78x <br> **18.44x** | — <br> **3.86x faster** |
| **Numba JIT** | Modulo (`% 2`) <br> Bitwise (`& 1`) | 6.25 ms <br> 6.26 ms | 79.75x <br> **79.68x** | — <br> *No Change (1.0x)* |
| **Custom C Extension** | Modulo (`% 2`) <br> Bitwise (`& 1`) | 5.09 ms <br> 5.14 ms | **97.87x** <br> 96.89x | — <br> *0.99x (Modulo wins)* |
| **Hardware-Optimized C** | Modulo (`% 2`) <br> Bitwise (`& 1`) | **3.55 ms** <br> 3.57 ms | **140.34x** <br> 139.44x | — <br> *0.99x (Modulo wins)* |

## 🧠 Key Insights Discovered

1. **The Python Interpreter Ceiling:** Pure Python loops crawl because of `PyObject` type headers, reference-counting baggage (24 bytes per integer), and dynamic type checking on every iteration.
2. **The NumPy RAM Bottleneck:** Standard NumPy vectorization (`arr & 1`) suffers heavy performance penalties because it allocates and writes an entirely new 10-million-element temporary array back to RAM. Switching to `np.count_nonzero` bypasses this penalty.
3. **The Silent Compiler Optimization:** In compiled environments (Numba / native C), modulo and bitwise execution speeds converge. Modern compilers automatically rewrite an unsigned `% 2` check into an unrolled bitwise AND instruction behind your back. 
4. **Hardware-Level Gains:** Dropping to raw C allows manual control of the instruction pipeline. By casting to unsigned types (eliminating signed-division sign-fixing branches), unrolling the loops, forcing software-prefetching (`_mm_prefetch`), and running AVX2 SIMD vectors, we process 4 elements simultaneously per clock cycle, breaking through the memory bus bottleneck.

---

## 🛠️ Repository Structure

* `extension.c`: Core C Extension source file containing basic loops, unrolled loops, and explicit AVX2 SIMD implementation with data prefetching.
* `setup.py`: Build configuration for compiling the native dynamic C module with architecture-specific compiler flags (`/O2`, `/arch:AVX2`).
* `benchmark.py`: Complete Python testing suite showcasing pure Python, NumPy optimization techniques, Numba JIT, and C integration benchmarking utilizing `timeit`.

---

## 🚀 Setup and Installation

### Prerequisites
* Python 3.11+
* C Compiler tools (e.g., **Microsoft Visual C++ Build Tools** for Windows
