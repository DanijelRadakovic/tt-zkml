// The peak rate of int8 multiply-adds of this CPU with VPDPBUSD (AVX-512 VNNI): what cnn/summarize.py compares the forward pass
// of the CPU with. A loop of dot products on data that stays in the first-level cache, eight accumulators in registers, on 1
// thread, on a thread per core and on every hardware thread. One VPDPBUSD of 64 bytes is 64 multiply-adds.
//
//     gcc -O2 -march=native -fopenmp cnn/vnni_peak.c -o /tmp/vnni_peak && /tmp/vnni_peak
//
// Two kernels:
//   shared   one vector of activations against eight vectors of weights from memory (a position of a layer against eight of its
//            outputs: the shape of the benchmark's own kernel, which shares a vector of activations between four outputs)
//   both     activations and weights both from memory for every VPDPBUSD
// (With both operands in registers the loop runs at more than twice the rate of `shared`; no dot product of a network is that.)
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t run(int shared, double secs) {
    uint8_t* x = aligned_alloc(64, 4096); int8_t* w = aligned_alloc(64, 4096);
    for (int i = 0; i < 4096; i++) { x[i] = (uint8_t)(i * 7); w[i] = (int8_t)(i * 13); }
    __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    uint64_t ops = 0; const double t0 = now();
#define SHARED(k) a##k = _mm512_dpbusd_epi32(a##k, xv, _mm512_load_si512(w + i + 64 * k));
#define BOTH(k) a##k = _mm512_dpbusd_epi32(a##k, _mm512_load_si512(x + i + 64 * k), _mm512_load_si512(w + i + 64 * k));
    do {
        for (int rep = 0; rep < 20000; rep++)
            for (int i = 0; i < 4096; i += 512) {
                if (shared) {
                    const __m512i xv = _mm512_load_si512(x + (i >> 3));
                    SHARED(0) SHARED(1) SHARED(2) SHARED(3) SHARED(4) SHARED(5) SHARED(6) SHARED(7)
                } else {
                    BOTH(0) BOTH(1) BOTH(2) BOTH(3) BOTH(4) BOTH(5) BOTH(6) BOTH(7)
                }
            }
        ops += 20000ull * 4096;
    } while (now() - t0 < secs);
    volatile int sink = _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(_mm512_add_epi32(a2, a3), _mm512_add_epi32(_mm512_add_epi32(a4, a5), _mm512_add_epi32(a6, a7)))));
    (void)sink;
    free(x); free(w);
    return ops;
}
int main(void) {
    const int all = omp_get_max_threads();
    const int counts[3] = {1, all / 2 > 0 ? all / 2 : 1, all};
    for (int shared = 1; shared >= 0; shared--) {
        for (int c = 0; c < 3; c++) {
            const int threads = counts[c];
            if (c > 0 && threads == counts[c - 1]) continue;
            uint64_t total = 0; const double t0 = now();
            #pragma omp parallel num_threads(threads) reduction(+ : total)
            total += run(shared, 2.0);
            const double s = now() - t0;
            printf("%-6s %2d threads: %6.0f G multiply-adds per second (%.0f G per thread)\n", shared ? "shared" : "both", threads, total / s / 1e9, total / s / 1e9 / threads);
        }
    }
    return 0;
}
