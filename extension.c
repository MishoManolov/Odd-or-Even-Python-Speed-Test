#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <immintrin.h> // Required for AVX2 and prefetch hardware intrinsics

// 1. Core Logic: Naive Modulo Loop
static PyObject* c_modulo_count(PyObject* self, PyObject* args) {
    Py_buffer view;
    
    // Parse Python arguments: "y*" expects a contiguous buffer (like array.array)
    if (!PyArg_ParseTuple(args, "y*", &view)) {
        return NULL;
    }

    // Direct pointer to the raw 64-bit signed integers ('q' format)
    unsigned long long* data = (unsigned long long*)view.buf;
    Py_ssize_t size = view.len / sizeof(unsigned long long);
    unsigned long long count = 0;

    Py_ssize_t i = 0;
    // Process elements in blocks of 4
    for (; i <= size - 4; i += 4) {
        count += (data[i] % 2);
        count += (data[i+1] % 2);
        count += (data[i+2] % 2);
        count += (data[i+3] % 2);
    }

    // Clean up any remaining elements if size isn't perfectly divisible by 4
    for (; i < size; i++) {
        count += (data[i] % 2);
    }

    PyBuffer_Release(&view);
    return PyLong_FromLongLong(count);
}

// 2. Core Logic: Bitwise AND Loop
static PyObject* c_bitwise_count(PyObject* self, PyObject* args) {
    Py_buffer view;
    
    if (!PyArg_ParseTuple(args, "y*", &view)) {
        return NULL;
    }

    unsigned long long* data = (unsigned long long*)view.buf;
    Py_ssize_t size = view.len / sizeof(unsigned long long);
    unsigned long long count = 0;

    Py_ssize_t i = 0;
    // Process elements in blocks of 4
    for (; i <= size - 4; i += 4) {
        count += (data[i] & 1);
        count += (data[i+1] & 1);
        count += (data[i+2] & 1);
        count += (data[i+3] & 1);
    }

    // Clean up any remaining elements if size isn't perfectly divisible by 4
    for (; i < size; i++) {
        count += (data[i] & 1);
    }

    PyBuffer_Release(&view);
    return PyLong_FromLongLong(count);
}

// 1.2 Hardware Optimized: Vectorized + Prefetched Modulo Loop
static PyObject* c_modulo_count_hardware(PyObject* self, PyObject* args) {
    Py_buffer view;
    if (!PyArg_ParseTuple(args, "y*", &view)) {
        return NULL;
    }

    unsigned long long* data = (unsigned long long*)view.buf;
    Py_ssize_t size = view.len / sizeof(unsigned long long);
    unsigned long long count = 0;

    // Create our 256-bit SIMD registers
    __m256i mask = _mm256_set1_epi64x(1);          // Equivalent to '% 2' or '& 1'
    __m256i total_counts = _mm256_setzero_si256(); // Vector accumulator filled with 0

    Py_ssize_t i = 0;
    // Main SIMD loop: Processes 4 elements (256 bits) per iteration
    for (; i <= size - 4; i += 4) {
        // Prefetch data 64 elements ahead directly into L1 cache
        _mm_prefetch((char*)&data[i + 64], _MM_HINT_T0);

        // Load 4 integers simultaneously into a 256-bit register
        __m256i chunk = _mm256_loadu_si256((__m256i*)&data[i]);

        // Bitwise logic (Compiler optimizes % 2 to an AND operation)
        __m256i result = _mm256_and_si256(chunk, mask);

        // Add results to the independent 64-bit parallel counters inside the register
        total_counts = _mm256_add_epi64(total_counts, result);
    }

    // Extract the 4 separate parallel counters and sum them up
    unsigned long long counts[4];
    _mm256_storeu_si256((__m256i*)counts, total_counts);
    count = counts[0] + counts[1] + counts[2] + counts[3];

    // Clean up loop for any leftover trailing elements
    for (; i < size; i++) {
        count += (data[i] % 2);
    }

    PyBuffer_Release(&view);
    return PyLong_FromLongLong(count);
}

// 2.2 Hardware Optimized: Vectorized + Prefetched Bitwise Loop
static PyObject* c_bitwise_count_hardware(PyObject* self, PyObject* args) {
    Py_buffer view;
    if (!PyArg_ParseTuple(args, "y*", &view)) {
        return NULL;
    }

    unsigned long long* data = (unsigned long long*)view.buf;
    Py_ssize_t size = view.len / sizeof(unsigned long long);
    unsigned long long count = 0;

    __m256i mask = _mm256_set1_epi64x(1);
    __m256i total_counts = _mm256_setzero_si256();

    Py_ssize_t i = 0;
    for (; i <= size - 4; i += 4) {
        _mm_prefetch((char*)&data[i + 64], _MM_HINT_T0);

        __m256i chunk = _mm256_loadu_si256((__m256i*)&data[i]);
        __m256i result = _mm256_and_si256(chunk, mask);
        total_counts = _mm256_add_epi64(total_counts, result);
    }

    unsigned long long counts[4];
    _mm256_storeu_si256((__m256i*)counts, total_counts);
    count = counts[0] + counts[1] + counts[2] + counts[3];

    for (; i < size; i++) {
        count += (data[i] & 1);
    }

    PyBuffer_Release(&view);
    return PyLong_FromLongLong(count);
}

// 3. Map Python function names to our C functions
static PyMethodDef FastMethods[] = {
    {"c_modulo_count",  c_modulo_count,  METH_VARARGS, "Counts odd numbers using modulo % 2."},
    {"c_bitwise_count", c_bitwise_count, METH_VARARGS, "Counts odd numbers using bitwise & 1."},
    {"c_modulo_count_hardware",  c_modulo_count_hardware,  METH_VARARGS, "Counts odd numbers using hardware-optimized modulo % 2."},
    {"c_bitwise_count_hardware", c_bitwise_count_hardware, METH_VARARGS, "Counts odd numbers using hardware-optimized bitwise & 1."},
    {NULL, NULL, 0, NULL}        /* Sentinel indicating end of array */
};

// 4. Define the Module structure
static struct PyModuleDef fastopsmodule = {
    PyModuleDef_HEAD_INIT,
    "fastops",   // Module name
    "C extension for comparing modulo and bitwise loop performance.",
    -1,
    FastMethods
};

// 5. Initialize the Module (Python checks for this exact function name pattern)
PyMODINIT_FUNC PyInit_fastops(void) {
    return PyModule_Create(&fastopsmodule);
}