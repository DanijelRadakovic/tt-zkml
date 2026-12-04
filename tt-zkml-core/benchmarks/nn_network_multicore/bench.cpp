// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The chained quantized network of execute_network on a CPU with hand-written SIMD on a thread pool, against the device (see README.md).
// This is the CPU side of the multi-core device work: the best the host can do with every core and its vector unit, for the same job
// and the same bits (x and every weight quantized per tensor to 8 bits, exact int8 matmul into int32, ReLU, per-tensor requantization).
//
//   zkml_nn_network_multicore_bench cpu      <threads> <M> <width> <L> <reps>   scalar C++ (the reference; the compiler may vectorize it)
//   zkml_nn_network_multicore_bench cpusimd  <threads> <M> <width> <L> <reps>   AVX2: every stage vectorized by hand
//   zkml_nn_network_multicore_bench simdcheck                                   the SIMD network against the scalar one (no device)
//   zkml_nn_network_multicore_bench device   <fp32|bf16> <M> <width> <L> <reps> one execute_network call (program cached)
//   zkml_nn_network_multicore_bench check    <M> <width> <L>                    the SIMD network against the device: bytes, accumulators, scalers
//   zkml_nn_network_multicore_bench mc       <fp32|bf16> <M> <width> <L> <R> <C> <reps>   the network on R x C cores (mc_program.hpp):
//                                                                                         1 x C column split, R x 1 batch split, R x C both
//   zkml_nn_network_multicore_bench mccheck  <fp32|bf16> <M> <width> <L> <R> <C>   R x C cores against the SIMD network (fp32) or against
//                                                                                   execute_network on one core (bf16)
//   zkml_nn_network_multicore_bench op       <fp32|bf16> <M> <width> <L> <act> <auto|RxC> <reps>   the execute_network operation on the
//                                                                                   grid it chooses (auto) or on R x C cores (1x1: one core)
//   zkml_nn_network_multicore_bench opcheck  <fp32|bf16> <M> <width> <L> <act> <auto|RxC>   the operation on that grid against the operation
//                                                                                   on one core: bytes, accumulators, scalers
// <act>: relu, none, sigmoid, tanh, swish, gelu, leaky (on every layer but the last), softmax (ReLU, the last layer a softmax), softmaxmid
// (the first layer a softmax), mix (all of them in turn).
// All layers are `width` x `width` (x is M x width); M a multiple of 32, width a multiple of 32.
// The Pool and the scalar network are the ones of benchmarks/nn_network/bench.cpp.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "device/operations/network_execution/execute_network.hpp"
#include "mc_program.hpp"

#ifndef __AVX2__
#error "this benchmark needs AVX2 (build with -march=native on a CPU that has it)"
#endif

using Clock = std::chrono::steady_clock;

namespace {

// ----------------------------------------------------------------------------------------------------------------------------
// A small persistent thread pool: `run(fn)` executes fn(thread_index) on every thread (the calling thread is index 0)
// and returns when all are done. Workers spin (yielding) between jobs, so a dispatch costs about a microsecond.
class Pool {
public:
    explicit Pool(unsigned n) : n_(n) {
        for (unsigned t = 1; t < n_; t++) {
            threads_.emplace_back([this, t] {
                uint64_t seen = 0;
                while (true) {
                    uint64_t g;
                    while ((g = gen_.load(std::memory_order_acquire)) == seen) {
                        if (stop_.load(std::memory_order_relaxed)) {
                            return;
                        }
                        std::this_thread::yield();
                    }
                    seen = g;
                    (*job_)(t);
                    done_.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }
    ~Pool() {
        stop_ = true;
        for (auto& t : threads_) {
            t.join();
        }
    }
    unsigned size() const { return n_; }
    void run(const std::function<void(unsigned)>& fn) {
        if (n_ == 1) {
            fn(0);
            return;
        }
        job_ = &fn;
        done_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        fn(0);
        while (done_.load(std::memory_order_acquire) != n_ - 1) {
            std::this_thread::yield();
        }
    }
    // Static split of [0, n) over the threads.
    void parallel_for(size_t n, const std::function<void(size_t, size_t)>& body) {
        run([&](unsigned t) {
            const size_t lo = n * t / n_, hi = n * (t + 1) / n_;
            if (lo < hi) {
                body(lo, hi);
            }
        });
    }

private:
    unsigned n_;
    std::vector<std::thread> threads_;
    const std::function<void(unsigned)>* job_ = nullptr;
    std::atomic<uint64_t> gen_{0};
    std::atomic<unsigned> done_{0};
    std::atomic<bool> stop_{false};
};

// ----------------------------------------------------------------------------------------------------------------------------
// The chained network on the CPU.

constexpr int kQ = 127;

int32_t pot_k(float absmax) {
    int32_t k = 127;
    while (std::ldexp(static_cast<double>(absmax), k) > kQ) {
        k--;
    }
    return k;
}

inline int8_t quant1(float v, float scale) {
    return static_cast<int8_t>(std::nearbyintf(v * scale));  // v * 2^k is exact; nearbyint = round half to even
}

struct Scratch {
    std::vector<float> partial;
    std::vector<int32_t> part_i;
    std::vector<int8_t> q_in, q_next, qwT;  // activations [M, K], [M, N]; q_w transposed [N, K]
    std::vector<int32_t> acc;
};

struct NetResult {
    float scaler_x;
    std::vector<float> scaler_w, scaler_out;
    std::vector<std::vector<int32_t>> acc;  // only with keep_acc
    std::vector<uint8_t> out;               // sign-magnitude bytes of the last layer
};

float absmax_parallel(Pool& pool, Scratch& s, const float* x, size_t n) {
    s.partial.assign(pool.size(), 0.0f);
    pool.run([&](unsigned t) {
        const size_t lo = n * t / pool.size(), hi = n * (t + 1) / pool.size();
        float m = 0.0f;
        for (size_t i = lo; i < hi; i++) {
            m = std::max(m, std::fabs(x[i]));
        }
        s.partial[t] = m;
    });
    return *std::max_element(s.partial.begin(), s.partial.end());
}

inline void dot4(
    const int8_t* x, const int8_t* w0, const int8_t* w1, const int8_t* w2, const int8_t* w3, size_t K, int32_t* out) {
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (size_t k = 0; k < K; k++) {
        const int32_t xv = x[k];
        s0 += xv * w0[k];
        s1 += xv * w1[k];
        s2 += xv * w2[k];
        s3 += xv * w3[k];
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

// The whole network: x [M, W], L weights [W, W]; relu after every layer but the last.
void run_network(
    Pool& pool,
    Scratch& s,
    const float* x,
    const std::vector<std::vector<float>>& ws,
    size_t M,
    size_t W,
    NetResult& r,
    bool keep_acc) {
    const size_t L = ws.size();
    s.q_in.resize(M * W);
    s.q_next.resize(M * W);
    s.qwT.resize(W * W);
    s.acc.resize(M * W);
    r.scaler_w.assign(L, 0.f);
    r.scaler_out.assign(L, 0.f);
    r.acc.clear();
    r.out.resize(M * W);

    // the only quantization of the input
    const int32_t kx = pot_k(absmax_parallel(pool, s, x, M * W));
    const float sx = std::ldexp(1.0f, kx);
    r.scaler_x = sx;
    pool.parallel_for(M * W, [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; i++) {
            s.q_in[i] = quant1(x[i], sx);
        }
    });

    for (size_t l = 0; l < L; l++) {
        const bool relu = l + 1 < L, last = l + 1 == L;
        const float* w = ws[l].data();
        const int32_t kw = pot_k(absmax_parallel(pool, s, w, W * W));
        const float sw = std::ldexp(1.0f, kw);
        r.scaler_w[l] = sw;
        pool.parallel_for(W, [&](size_t lo, size_t hi) {
            for (size_t k = lo; k < hi; k++) {
                for (size_t n = 0; n < W; n++) {
                    s.qwT[n * W + k] = quant1(w[k * W + n], sw);
                }
            }
        });
        const int8_t* qw = s.qwT.data();

        s.part_i.assign(pool.size(), 0);
        pool.run([&](unsigned t) {
            const size_t lo = M * t / pool.size(), hi = M * (t + 1) / pool.size();
            int32_t m = 0;
            for (size_t i = lo; i < hi; i++) {
                int32_t* row = &s.acc[i * W];
                size_t j = 0;
                for (; j + 4 <= W; j += 4) {
                    dot4(&s.q_in[i * W], &qw[j * W], &qw[(j + 1) * W], &qw[(j + 2) * W], &qw[(j + 3) * W], W, row + j);
                }
                for (; j < W; j++) {
                    int32_t a = 0;
                    for (size_t k = 0; k < W; k++) {
                        a += static_cast<int32_t>(s.q_in[i * W + k]) * qw[j * W + k];
                    }
                    row[j] = a;
                }
                for (size_t j2 = 0; j2 < W; j2++) {
                    m = std::max(m, relu ? std::max(row[j2], 0) : std::abs(row[j2]));
                }
            }
            s.part_i[t] = m;
        });
        const int32_t A = *std::max_element(s.part_i.begin(), s.part_i.end());
        if (keep_acc) {
            r.acc.push_back(s.acc);
        }

        int32_t ko = 127;
        if (A != 0) {
            int t = 0;
            while ((static_cast<int64_t>(A) >> t) != 0) {
                t++;
            }
            ko = 7 - t;
            if (ko < 0 && static_cast<int64_t>(A) > (int64_t{127} << -ko)) {
                ko--;
            }
        }
        r.scaler_out[l] = std::ldexp(1.0f, ko);
        // requantize: the output is the next layer's quantized input (signed int8), or the sign-magnitude bytes of the result
        pool.parallel_for(M * W, [&](size_t lo, size_t hi) {
            for (size_t i = lo; i < hi; i++) {
                const int32_t a = s.acc[i];
                const int64_t mag = a < 0 ? -static_cast<int64_t>(a) : a;
                int64_t q;
                if (ko >= 0) {
                    q = ko > 40 ? 0 : mag << ko;
                } else {
                    const int sh = -ko;
                    q = (mag + (int64_t{1} << (sh - 1)) - 1 + ((mag >> sh) & 1)) >> sh;
                }
                if (relu && a < 0) {
                    q = 0;
                }
                if (last) {
                    r.out[i] = static_cast<uint8_t>((a < 0 && q != 0) ? (0x80 | q) : q);
                } else {
                    s.q_next[i] = static_cast<int8_t>(a < 0 ? -q : q);
                }
            }
        });
        if (!last) {
            std::swap(s.q_in, s.q_next);
        }
    }
}

std::vector<float> uniform(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& e : v) {
        e = d(rng);
    }
    return v;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

std::vector<std::vector<float>> make_ws(size_t W, int L) {
    std::vector<std::vector<float>> ws;
    for (int l = 0; l < L; l++) {
        ws.push_back(uniform(W * W, 100 + l, -2.f, 2.f));
    }
    return ws;
}

void report(const char* what, const std::string& cfg, size_t M, size_t W, int L, double us, int reps) {
    std::printf("net %s %sM=%zu W=%zu L=%d: net_us=%.1f layer_us=%.1f (median of %d)\n", what, cfg.c_str(), M, W, L, us, us / L, reps);
}

template <typename F>
double median_us(int reps, F&& f) {
    f();
    f();
    std::vector<double> runs;
    for (int i = 0; i < reps; i++) {
        const auto t0 = Clock::now();
        f();
        runs.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
    return median(runs);
}

// Median and minimum of `reps` runs. On a shared host the median of a multi-threaded run includes the other tenants' load; the minimum is
// the closest to what the CPU does undisturbed.
template <typename F>
std::pair<double, double> median_min_us(int reps, F&& f) {
    f();
    f();
    std::vector<double> runs;
    for (int i = 0; i < reps; i++) {
        const auto t0 = Clock::now();
        f();
        runs.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
    return {median(runs), *std::min_element(runs.begin(), runs.end())};
}

void report_cpu(const char* what, unsigned threads, size_t M, size_t W, int L, std::pair<double, double> us, int reps) {
    std::printf(
        "net %s threads=%u M=%zu W=%zu L=%d: net_us=%.1f layer_us=%.1f min_us=%.1f (median and minimum of %d)\n", what, threads, M, W, L, us.first,
        us.first / L, us.second, reps);
}

int run_cpu(unsigned threads, size_t M, size_t W, int L, int reps) {
    Pool pool(threads);
    const auto x = uniform(M * W, 7, -2.f, 2.f);
    const auto ws = make_ws(W, L);
    Scratch s;
    NetResult r;
    report_cpu("cpu", threads, M, W, L, median_min_us(reps, [&] { run_network(pool, s, x.data(), ws, M, W, r, false); }), reps);
    return 0;
}

// ----------------------------------------------------------------------------------------------------------------------------
// The same network with every stage in AVX2.
//
// Matmul. AVX2 has no int8 dot product that is exact for two signed operands (vpmaddubsw saturates), so the operands are kept as int16
// and vpmaddwd is used: it multiplies 16 pairs of int16 and adds neighbours into 8 int32 lanes, exactly (|x w| <= 127^2). The 8 lanes are
// 8 output columns, the two products of a lane are two consecutive k. So the activations are stored as int16 [M, K] (the pair
// (x[k], x[k + 1]) is one 32-bit broadcast) and the weights are packed as [block of 8 columns][k / 2][column in block][k % 2] int16: one
// 32-byte load holds two k values of 8 columns. A task is 4 rows x 16 columns (8 accumulators; each weight load is reused for 4 rows, each
// broadcast for two column blocks); the tasks are shared by the threads.
// Quantization: v * 2^k is exact, vcvtps2dq rounds half to even (the default rounding mode), as nearbyint does. The weights are quantized
// straight into the packed layout. Requantization: |acc| shifted with round half to even in 32-bit lanes (|acc| <= 2^30 and the shift is at
// most 25, so the rounding add cannot overflow).

inline float absmax_avx2(const float* v, size_t lo, size_t hi) {
    const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 m = _mm256_setzero_ps();
    size_t i = lo;
    for (; i + 8 <= hi; i += 8) {
        m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(v + i), mask));
    }
    alignas(32) float t[8];
    _mm256_store_ps(t, m);
    float r = 0.0f;
    for (float e : t) {
        r = std::max(r, e);
    }
    for (; i < hi; i++) {
        r = std::max(r, std::fabs(v[i]));
    }
    return r;
}

struct SimdScratch {
    std::vector<float> partial;
    std::vector<int32_t> part_i;
    std::vector<int16_t> xq, xq_next;  // activations as int16, [M, W]
    std::vector<int16_t> wp;           // packed weights, see above
    std::vector<int32_t> acc;          // [M, W]
};

void simd_network(
    Pool& pool,
    SimdScratch& s,
    const float* x,
    const std::vector<std::vector<float>>& ws,
    size_t M,
    size_t W,
    NetResult& r,
    bool keep_acc) {
    constexpr size_t kRows = 4;
    const size_t L = ws.size();
    s.xq.resize(M * W);
    s.xq_next.resize(M * W);
    s.wp.resize(W * W);
    s.acc.resize(M * W);
    r.scaler_w.assign(L, 0.f);
    r.scaler_out.assign(L, 0.f);
    r.acc.clear();
    r.out.resize(M * W);
    auto absmax = [&](const float* v, size_t n) {
        s.partial.assign(pool.size(), 0.0f);
        pool.run([&](unsigned t) {
            // chunks of whole vectors, so that only the last thread has a scalar tail
            const size_t lo = (n / 8 * t / pool.size()) * 8, hi = t + 1 == pool.size() ? n : (n / 8 * (t + 1) / pool.size()) * 8;
            s.partial[t] = absmax_avx2(v, lo, hi);
        });
        return *std::max_element(s.partial.begin(), s.partial.end());
    };

    // the only quantization of the input: 16 floats -> 16 int16
    const int32_t kx = pot_k(absmax(x, M * W));
    const float sx = std::ldexp(1.0f, kx);
    r.scaler_x = sx;
    pool.parallel_for(M * W / 16, [&](size_t lo, size_t hi) {
        const __m256 sc = _mm256_set1_ps(sx);
        for (size_t i = lo * 16; i < hi * 16; i += 16) {
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), sc));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8), sc));
            const __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&s.xq[i]), p);
        }
    });

    const size_t col_blocks = W / 8, k_pairs = W / 2;
    const size_t tasks = (M / kRows) * (col_blocks / 2);
    for (size_t l = 0; l < L; l++) {
        const bool relu = l + 1 < L, last = l + 1 == L;
        const float* w = ws[l].data();
        const int32_t kw = pot_k(absmax(w, W * W));
        const float sw = std::ldexp(1.0f, kw);
        r.scaler_w[l] = sw;
        // quantize and pack: wp[cb][k / 2][column in block][k % 2]; rows k and k + 1 of 8 columns make one 32-byte block
        pool.parallel_for(k_pairs, [&](size_t lo, size_t hi) {
            const __m256 sc = _mm256_set1_ps(sw);
            const __m256i low16 = _mm256_set1_epi32(0xFFFF);
            for (size_t k2 = lo; k2 < hi; k2++) {
                const float* r0 = w + (2 * k2) * W;
                const float* r1 = r0 + W;
                for (size_t cb = 0; cb < col_blocks; cb++) {
                    const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r0 + cb * 8), sc));
                    const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r1 + cb * 8), sc));
                    const __m256i v = _mm256_or_si256(_mm256_and_si256(q0, low16), _mm256_slli_epi32(q1, 16));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&s.wp[cb * (k_pairs * 16) + k2 * 16]), v);
                }
            }
        });
        const int16_t* wpd = s.wp.data();
        const int16_t* xqd = s.xq.data();

        s.part_i.assign(pool.size(), 0);
        pool.run([&](unsigned t) {
            const size_t t_lo = tasks * t / pool.size(), t_hi = tasks * (t + 1) / pool.size();
            __m256i vmax = _mm256_setzero_si256();
            const __m256i zero = _mm256_setzero_si256();
            for (size_t task = t_lo; task < t_hi; task++) {
                const size_t rb = task / (col_blocks / 2), cb = (task % (col_blocks / 2)) * 2;
                const size_t m0 = rb * kRows;
                const int16_t* wb0 = wpd + cb * (k_pairs * 16);
                const int16_t* wb1 = wb0 + k_pairs * 16;
                __m256i a0[kRows], a1[kRows];
                for (size_t i = 0; i < kRows; i++) {
                    a0[i] = zero;
                    a1[i] = zero;
                }
                for (size_t k2 = 0; k2 < k_pairs; k2++) {
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb0 + k2 * 16));
                    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb1 + k2 * 16));
                    for (size_t i = 0; i < kRows; i++) {
                        int32_t xb;
                        std::memcpy(&xb, xqd + (m0 + i) * W + k2 * 2, 4);
                        const __m256i xv = _mm256_set1_epi32(xb);
                        a0[i] = _mm256_add_epi32(a0[i], _mm256_madd_epi16(xv, w0));
                        a1[i] = _mm256_add_epi32(a1[i], _mm256_madd_epi16(xv, w1));
                    }
                }
                for (size_t i = 0; i < kRows; i++) {
                    int32_t* row = &s.acc[(m0 + i) * W + cb * 8];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(row), a0[i]);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + 8), a1[i]);
                    vmax = _mm256_max_epi32(vmax, relu ? _mm256_max_epi32(a0[i], zero) : _mm256_abs_epi32(a0[i]));
                    vmax = _mm256_max_epi32(vmax, relu ? _mm256_max_epi32(a1[i], zero) : _mm256_abs_epi32(a1[i]));
                }
            }
            alignas(32) int32_t tmp[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), vmax);
            s.part_i[t] = *std::max_element(tmp, tmp + 8);
        });
        const int32_t A = *std::max_element(s.part_i.begin(), s.part_i.end());
        if (keep_acc) {
            r.acc.push_back(s.acc);
        }

        int32_t ko = 127;
        if (A != 0) {
            int t = 0;
            while ((static_cast<int64_t>(A) >> t) != 0) {
                t++;
            }
            ko = 7 - t;
            if (ko < 0 && static_cast<int64_t>(A) > (int64_t{127} << -ko)) {
                ko--;
            }
        }
        r.scaler_out[l] = std::ldexp(1.0f, ko);
        // requantize 8 accumulators at a time: the next layer's int16 activations, or the sign-magnitude bytes of the result
        pool.parallel_for(M * W / 8, [&](size_t lo, size_t hi) {
            const __m256i zero = _mm256_setzero_si256();
            const int sh = -ko;
            const __m128i shv = _mm_cvtsi32_si128(ko >= 0 ? ko : sh);
            const __m256i bias = _mm256_set1_epi32(ko < 0 ? (int32_t{1} << (sh - 1)) - 1 : 0);
            const __m256i one = _mm256_set1_epi32(1);
            const __m256i sign_bit = _mm256_set1_epi32(0x80);
            for (size_t i = lo * 8; i < hi * 8; i += 8) {
                const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&s.acc[i]));
                const __m256i neg = _mm256_cmpgt_epi32(zero, a);
                const __m256i mag = _mm256_abs_epi32(a);
                __m256i q;
                if (ko >= 0) {
                    q = ko > 31 ? zero : _mm256_sll_epi32(mag, shv);
                } else {
                    const __m256i tie = _mm256_and_si256(_mm256_srl_epi32(mag, shv), one);
                    q = _mm256_srl_epi32(_mm256_add_epi32(_mm256_add_epi32(mag, bias), tie), shv);
                }
                if (relu) {
                    q = _mm256_andnot_si256(neg, q);
                }
                if (last) {
                    const __m256i nonzero = _mm256_cmpgt_epi32(q, zero);
                    const __m256i b = _mm256_or_si256(q, _mm256_and_si256(_mm256_and_si256(neg, nonzero), sign_bit));
                    const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(&r.out[i]), _mm_packus_epi16(p16, p16));
                } else {
                    const __m256i v = _mm256_sub_epi32(_mm256_xor_si256(q, neg), neg);  // neg ? -q : q
                    const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(&s.xq_next[i]), p16);
                }
            }
        });
        if (!last) {
            std::swap(s.xq, s.xq_next);
        }
    }
}

int run_cpu_simd(unsigned threads, size_t M, size_t W, int L, int reps) {
    Pool pool(threads);
    const auto x = uniform(M * W, 7, -2.f, 2.f);
    const auto ws = make_ws(W, L);
    SimdScratch s;
    NetResult r;
    report_cpu("cpu-simd", threads, M, W, L, median_min_us(reps, [&] { simd_network(pool, s, x.data(), ws, M, W, r, false); }), reps);
    return 0;
}

bool same(const NetResult& a, const NetResult& b) {
    return a.out == b.out && a.scaler_x == b.scaler_x && a.scaler_w == b.scaler_w && a.scaler_out == b.scaler_out && a.acc == b.acc;
}

// The SIMD network against the scalar one: every output byte, accumulator and scaler, for several shapes, depths, thread counts and input
// ranges. Random data always requantizes with a negative exponent (the per-tensor quantization normalizes the magnitudes), so three sparse
// cases are built by hand for the other branches: a tiny accumulator (the requantization shifts left), a tiny negative one in the last layer
// (sign-magnitude byte), and an all-zero accumulator (exponent 127).
int run_simd_check() {
    int bad_total = 0;
    struct Case {
        size_t M, W, L;
        unsigned threads;
        float x_range, w_range;
    };
    for (const Case& c : std::vector<Case>{{32, 64, 3, 1, 2.f, 2.f},   {32, 128, 8, 4, 2.f, 2.f},     {128, 256, 6, 24, 2.f, 2.f}, {64, 512, 4, 7, 2.f, 2.f},
                                           {32, 32, 2, 3, 2.f, 2.f},   {96, 96, 5, 5, 1e-3f, 300.f}, {32, 64, 32, 2, 2.f, 2.f},   {32, 32, 3, 1, 1e-6f, 1e-6f},
                                           {160, 320, 3, 16, 50.f, 0.01f}}) {
        Pool pool(c.threads);
        Scratch a;
        SimdScratch b;
        NetResult ra, rb;
        const auto x = uniform(c.M * c.W, 7, -c.x_range, c.x_range);
        std::vector<std::vector<float>> ws;
        for (size_t l = 0; l < c.L; l++) {
            ws.push_back(uniform(c.W * c.W, 100 + static_cast<uint32_t>(l), -c.w_range, c.w_range));
        }
        run_network(pool, a, x.data(), ws, c.M, c.W, ra, true);
        simd_network(pool, b, x.data(), ws, c.M, c.W, rb, true);
        const bool bad = !same(ra, rb);
        int ko_min = 1000, ko_max = -1000;  // the exponents of the requantization that the case exercised (>= 0: the left-shift branch)
        for (float so : ra.scaler_out) {
            int e;
            std::frexp(so, &e);
            ko_min = std::min(ko_min, e - 1);
            ko_max = std::max(ko_max, e - 1);
        }
        std::printf(
            "simdcheck M=%zu W=%zu L=%zu threads=%u x in +-%g w in +-%g (requant exponents %d..%d): %s\n", c.M, c.W, c.L, c.threads, c.x_range,
            c.w_range, ko_min, ko_max, bad ? "DIFFERENT" : "identical (bytes, accumulators, scalers)");
        bad_total += bad;
    }
    // Sparse cases. x has its absmax 1.0 at (1, 5) (quantized to 64) and 2/64 at (0, 3) (quantized to 2); a weight has its absmax 1.0 at
    // (7, 9) and `v` at (3, 4). Row 5 of the weight is zero, so the only non-zero accumulator of layer 0 is acc[0][4] = 2 * q(v).
    struct Sparse {
        const char* what;
        float v0;   // layer 0: weight at (3, 4)
        size_t L;   // layers; a second layer has 3/64 at (4, 6) and its absmax at (7, 9)
    };
    for (const Sparse& c : std::vector<Sparse>{{"tiny accumulator, 2 layers", 3.f / 64, 2}, {"tiny negative accumulator, last layer", -3.f / 64, 1},
                                               {"all-zero accumulator", 0.f, 2}}) {
        const size_t M = 32, W = 32;
        std::vector<float> x(M * W, 0.f);
        x[1 * W + 5] = 1.0f;
        x[0 * W + 3] = 2.f / 64;
        std::vector<std::vector<float>> ws(c.L, std::vector<float>(W * W, 0.f));
        ws[0][7 * W + 9] = 1.0f;
        ws[0][3 * W + 4] = c.v0;
        if (c.L > 1) {
            ws[1][7 * W + 9] = 1.0f;
            ws[1][4 * W + 6] = 3.f / 64;
        }
        Pool pool(3);
        Scratch a;
        SimdScratch b;
        NetResult ra, rb;
        run_network(pool, a, x.data(), ws, M, W, ra, true);
        simd_network(pool, b, x.data(), ws, M, W, rb, true);
        const bool bad = !same(ra, rb);
        int e0;
        std::frexp(ra.scaler_out[0], &e0);
        std::printf(
            "simdcheck sparse, %s (layer 0: acc[0][4] = %d, requant exponent %d): %s\n", c.what, ra.acc[0][0 * W + 4], e0 - 1,
            bad ? "DIFFERENT" : "identical (bytes, accumulators, scalers)");
        bad_total += bad;
    }
    return bad_total ? 1 : 0;
}

using tt::tt_metal::DataType;
using ttnn::Tensor;

struct DeviceCtx {
    std::shared_ptr<ttnn::MeshDevice> dev;
    Tensor tx;
    std::vector<Tensor> tw;
};

DeviceCtx make_device(const std::string& dt, size_t M, size_t W, int L) {
    DeviceCtx c;
    tt::tt_metal::SetRootDir(ZKML_TT_METAL_HOME);
    c.dev = ttnn::open_mesh_device(0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE);
    const DataType type = dt == "bf16" ? DataType::BFLOAT16 : DataType::FLOAT32;
    auto spec = [&](size_t h, size_t wd) {
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({static_cast<uint32_t>(h), static_cast<uint32_t>(wd)}),
            tt::tt_metal::TensorLayout(type, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{}));
    };
    c.tx = Tensor::from_vector(uniform(M * W, 7, -2.f, 2.f), spec(M, W), c.dev.get());
    const auto ws = make_ws(W, L);
    for (int l = 0; l < L; l++) {
        c.tw.push_back(Tensor::from_vector(ws[l], spec(W, W), c.dev.get()));
    }
    return c;
}

int run_device(const std::string& dt, size_t M, size_t W, int L, int reps) {
    DeviceCtx c = make_device(dt, M, W, L);
    auto sync = [&] { tt::tt_metal::distributed::Finish(c.dev->mesh_command_queue()); };
    std::vector<zkml::prim::Activation> acts(L, zkml::prim::Activation::ReLU);
    acts.back() = zkml::prim::Activation::None;
    auto network = [&] {
        (void)zkml::prim::execute_network(c.tx, c.tw, acts);
        sync();
    };
    network();  // compile
    network();
    std::vector<double> runs;
    for (int i = 0; i < reps; i++) {
        const auto t0 = Clock::now();
        network();
        runs.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
    report("device", dt + " ", M, W, L, median(runs), reps);
    tt::tt_metal::ReadMeshDeviceProfilerResults(*c.dev);  // with TT_METAL_DEVICE_PROFILER=1: writes profile_log_device.csv
    c.dev->close();
    return 0;
}

// The SIMD CPU network against the device: every output byte, every accumulator, every scaler.
int run_check(size_t M, size_t W, int L) {
    DeviceCtx c = make_device("fp32", M, W, L);
    std::vector<zkml::prim::Activation> acts(L, zkml::prim::Activation::ReLU);
    acts.back() = zkml::prim::Activation::None;
    const auto got = zkml::prim::execute_network(c.tx, c.tw, acts);
    Pool pool(4);
    SimdScratch s;
    NetResult want;
    simd_network(pool, s, uniform(M * W, 7, -2.f, 2.f).data(), make_ws(W, L), M, W, want, true);
    size_t bad = 0;
    const auto out = got.out.to_vector<uint8_t>();
    for (size_t i = 0; i < out.size(); i++) {
        bad += out[i] != want.out[i];
    }
    bad += got.scaler_x() != want.scaler_x;
    for (int l = 0; l < L; l++) {
        bad += got.scaler_w(l) != want.scaler_w[l];
        bad += got.scaler_out(l) != want.scaler_out[l];
        const auto acc = got.acc_values(l);
        for (size_t i = 0; i < acc.size(); i++) {
            bad += acc[i] != want.acc[l][i];
        }
    }
    std::printf("check M=%zu W=%zu L=%d: %zu differences (output bytes, scalers, accumulators)\n", M, W, L, bad);
    c.dev->close();
    return bad ? 1 : 0;
}

// The network on R x C cores (mc_program.hpp): wall time of one run (median and minimum) and the run time the first core measured.
int run_mc(const std::string& dt, size_t M, size_t W, int L, uint32_t R, uint32_t C, int reps) {
    DeviceCtx c = make_device(dt, M, W, L);
    int rc = 0;
    try {
        zkml::mc::Network net(c.dev.get(), c.tx, c.tw, R, C);
        net.run();  // compile
        net.run();
        std::vector<double> wall, dev;
        const double mhz = c.dev->get_clock_rate_mhz();
        for (int i = 0; i < reps; i++) {
            const auto t0 = Clock::now();
            net.run();
            wall.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
            dev.push_back(static_cast<double>(net.read_scalers().cycles) / mhz);
        }
        std::printf(
            "net mc %s R=%u C=%u cores=%u M=%zu W=%zu L=%d: net_us=%.1f layer_us=%.1f min_us=%.1f dev_us=%.1f dev_layer_us=%.2f l1_kb=%llu "
            "(median and minimum of %d)\n",
            dt.c_str(), R, C, R * C, M, W, L, median(wall), median(wall) / L, *std::min_element(wall.begin(), wall.end()), median(dev),
            median(dev) / L, static_cast<unsigned long long>(net.l1_bytes / 1024), reps);
        tt::tt_metal::ReadMeshDeviceProfilerResults(*c.dev);  // with TT_METAL_DEVICE_PROFILER=1: writes profile_log_device.csv
    } catch (const std::exception& e) {
        std::printf("net mc %s R=%u C=%u cores=%u M=%zu W=%zu L=%d: n/a (%s)\n", dt.c_str(), R, C, R * C, M, W, L, e.what());
        rc = 3;
    }
    c.tx = Tensor();
    c.tw.clear();
    c.dev->close();
    return rc;
}

// R x C cores against the SIMD CPU network (fp32) or against execute_network on one core (bf16): bytes, accumulators, scalers.
int run_mc_check(const std::string& dt, size_t M, size_t W, int L, uint32_t R, uint32_t C) {
    DeviceCtx c = make_device(dt, M, W, L);
    size_t bad = 0, bad_out = 0, bad_sc = 0, bad_acc = 0;
    try {
        zkml::mc::Network net(c.dev.get(), c.tx, c.tw, R, C);
        net.run();
        net.run();  // a second run: the mailboxes were left clean by the first
        const auto out = net.out.to_vector<uint8_t>();
        const auto sc = net.read_scalers();
        const auto acc_all = net.acc.to_vector<uint32_t>();
        if (dt == "fp32") {
            Pool pool(4);
            SimdScratch s;
            NetResult want;
            simd_network(pool, s, uniform(M * W, 7, -2.f, 2.f).data(), make_ws(W, L), M, W, want, true);
            for (size_t i = 0; i < out.size(); i++) {
                bad_out += out[i] != want.out[i];
            }
            bad_sc += sc.x != want.scaler_x;
            if (std::getenv("MC_DEBUG")) {
                std::printf("x %g/%g cycles %llu\n", sc.x, want.scaler_x, (unsigned long long)sc.cycles);
                for (int l = 0; l < L; l++) {
                    std::printf("l%d w %g/%g out %g/%g\n", l, sc.w[l], want.scaler_w[l], sc.out[l], want.scaler_out[l]);
                }
            }
            for (int l = 0; l < L; l++) {
                bad_sc += sc.w[l] != want.scaler_w[l];
                bad_sc += sc.out[l] != want.scaler_out[l];
                const auto acc = net.acc_values(l, acc_all);
                for (size_t i = 0; i < acc.size(); i++) {
                    bad_acc += acc[i] != want.acc[l][i];
                }
            }
        } else {
            std::vector<zkml::prim::Activation> acts(L, zkml::prim::Activation::ReLU);
            acts.back() = zkml::prim::Activation::None;
            const auto want = zkml::prim::execute_network(c.tx, c.tw, acts);
            const auto want_out = want.out.to_vector<uint8_t>();
            for (size_t i = 0; i < out.size(); i++) {
                bad_out += out[i] != want_out[i];
            }
            bad_sc += sc.x != want.scaler_x();
            for (int l = 0; l < L; l++) {
                bad_sc += sc.w[l] != want.scaler_w(l);
                bad_sc += sc.out[l] != want.scaler_out(l);
                const auto acc = net.acc_values(l, acc_all);
                const auto want_acc = want.acc_values(l);
                for (size_t i = 0; i < acc.size(); i++) {
                    bad_acc += acc[i] != want_acc[i];
                }
            }
        }
        bad = bad_out + bad_sc + bad_acc;
        std::printf(
            "mccheck %s R=%u C=%u M=%zu W=%zu L=%d against %s: %zu differences (output bytes %zu, scalers %zu, accumulators %zu)\n", dt.c_str(), R,
            C, M, W, L, dt == "fp32" ? "the SIMD network" : "execute_network", bad, bad_out, bad_sc, bad_acc);
    } catch (const std::exception& e) {
        std::printf("mccheck %s R=%u C=%u M=%zu W=%zu L=%d: n/a (%s)\n", dt.c_str(), R, C, M, W, L, e.what());
    }
    c.tx = Tensor();
    c.tw.clear();
    c.dev->close();
    return bad ? 1 : 0;
}

// ---- the execute_network operation on one core or on a grid of cores ----

// The activations of a network of L layers by name: `relu`, `sigmoid`, `tanh`, `swish`, `gelu`, `leaky` on every layer but the last (which has
// none), `softmax` = ReLU with a softmax as the last layer, `softmaxmid` = a softmax as the first layer, `mix` = all of them in turn.
std::vector<zkml::prim::Activation> acts_of(const std::string& name, int L) {
    using A = zkml::prim::Activation;
    std::vector<A> acts(L, A::ReLU);
    acts.back() = A::None;
    const std::vector<std::pair<std::string, A>> one = {
        {"sigmoid", A::Sigmoid}, {"tanh", A::Tanh}, {"swish", A::Swish}, {"gelu", A::Gelu}, {"leaky", A::LeakyReLU}};
    for (const auto& [n, a] : one) {
        if (n == name) {
            std::fill(acts.begin(), acts.end() - 1, a);
        }
    }
    if (name == "softmax") {
        acts.back() = A::Softmax;
    } else if (name == "softmaxmid") {
        acts.front() = A::Softmax;
    } else if (name == "mix") {
        const std::vector<A> cycle = {A::ReLU, A::Sigmoid, A::Softmax, A::Swish, A::LeakyReLU, A::Tanh, A::None, A::Gelu};
        for (int l = 0; l < L; l++) {
            acts[l] = cycle[l % cycle.size()];
        }
        acts.back() = A::Softmax;
    } else if (name == "none") {
        std::fill(acts.begin(), acts.end(), A::None);
    }
    return acts;
}

// The line of an exception of execute_network that says why (the message of its TT_FATAL).
std::string reason_of(const std::exception& e) {
    const std::string why = e.what();
    for (const char* key : {"execute_network on ", "execute_network: ", "The circular buffers"}) {
        const auto at = why.find(key);
        if (at != std::string::npos) {
            return why.substr(at, why.find('\n', at) - at);
        }
    }
    return why.substr(0, 120);
}

// "auto" -> nothing (the operation chooses), "RxC" -> that grid.
std::optional<zkml::prim::NetworkGrid> grid_of(const std::string& s) {
    uint32_t r = 0, c = 0;
    if (std::sscanf(s.c_str(), "%ux%u", &r, &c) == 2) {
        return zkml::prim::NetworkGrid{r, c};
    }
    return std::nullopt;
}

// Wall time of execute_network (median and minimum of `reps` runs) on the grid asked for, or on the one the operation chooses.
int run_op(const std::string& dt, size_t M, size_t W, int L, const std::string& act, const std::string& grid_arg, int reps) {
    DeviceCtx c = make_device(dt, M, W, L);
    const auto acts = acts_of(act, L);
    const std::vector<float> slopes(L, 0.1f);
    const auto bank = zkml::prim::make_activation_bank(c.dev.get(), acts, slopes);
    auto grid = grid_of(grid_arg);
    const auto chosen = zkml::prim::network_grid(c.tx, c.tw, acts);
    const auto used = grid.value_or(chosen);
    char cfg[160];
    std::snprintf(cfg, sizeof cfg, "%s act=%s grid=%s R=%u C=%u cores=%u ", dt.c_str(), act.c_str(), grid_arg.c_str(), used.rows, used.cols, used.cores());
    auto network = [&] {
        (void)zkml::prim::execute_network(c.tx, c.tw, acts, std::nullopt, slopes, bank, grid);
        tt::tt_metal::distributed::Finish(c.dev->mesh_command_queue());
    };
    try {
        network();  // compile
    } catch (const std::exception& e) {
        std::printf("net op %sM=%zu W=%zu L=%d: n/a (%s)\n", cfg, M, W, L, reason_of(e).c_str());
        c.dev->close();
        return 0;
    }
    network();
    std::vector<double> runs;
    for (int i = 0; i < reps; i++) {
        const auto t0 = Clock::now();
        network();
        runs.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
    const double med = median(runs), mn = *std::min_element(runs.begin(), runs.end());
    std::printf("net op %sM=%zu W=%zu L=%d: net_us=%.1f layer_us=%.2f min_us=%.1f reps=%d\n", cfg, M, W, L, med, med / L, mn, reps);
    tt::tt_metal::ReadMeshDeviceProfilerResults(*c.dev);
    c.dev->close();
    return 0;
}

// execute_network on a grid against execute_network on one core: every output byte, every accumulator, every scaler.
int run_op_check(const std::string& dt, size_t M, size_t W, int L, const std::string& act, const std::string& grid_arg) {
    DeviceCtx c = make_device(dt, M, W, L);
    const auto acts = acts_of(act, L);
    const std::vector<float> slopes(L, 0.1f);
    const auto bank = zkml::prim::make_activation_bank(c.dev.get(), acts, slopes);
    const auto grid = grid_of(grid_arg);
    const auto used = grid.value_or(zkml::prim::network_grid(c.tx, c.tw, acts));
    size_t bad = 0;
    std::string note;
    try {
        const auto want = zkml::prim::execute_network(c.tx, c.tw, acts, std::nullopt, slopes, bank, zkml::prim::NetworkGrid{1, 1});
        const auto wo = want.out.to_vector<uint8_t>();
        const auto wa = want.acc.to_vector<uint32_t>();
        const auto got = zkml::prim::execute_network(c.tx, c.tw, acts, std::nullopt, slopes, bank, grid);
        const auto go = got.out.to_vector<uint8_t>();
        const auto ga = got.acc.to_vector<uint32_t>();
        size_t bo = 0, ba = 0, bs = 0;
        for (size_t i = 0; i < wo.size(); i++) {
            bo += wo[i] != go[i];
        }
        for (size_t i = 0; i < wa.size(); i++) {
            ba += wa[i] != ga[i];
        }
        bs += want.scaler_x() != got.scaler_x();
        for (int l = 0; l < L; l++) {
            bs += want.scaler_w(l) != got.scaler_w(l);
            bs += want.scaler_out(l) != got.scaler_out(l);
        }
        bad = bo + ba + bs;
        char buf[120];
        std::snprintf(buf, sizeof buf, "%zu differences (%zu output bytes, %zu accumulators, %zu scalers)", bad, bo, ba, bs);
        note = buf;
    } catch (const std::exception& e) {
        note = "n/a (" + reason_of(e) + ")";
    }
    std::printf(
        "opcheck %s act=%s grid=%s R=%u C=%u M=%zu W=%zu L=%d: %s\n", dt.c_str(), act.c_str(), grid_arg.c_str(), used.rows, used.cols, M, W, L,
        note.c_str());
    c.dev->close();
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "cpu" && argc >= 7) {
        return run_cpu(std::stoul(argv[2]), std::stoul(argv[3]), std::stoul(argv[4]), std::atoi(argv[5]), std::atoi(argv[6]));
    }
    if (cmd == "cpusimd" && argc >= 7) {
        return run_cpu_simd(std::stoul(argv[2]), std::stoul(argv[3]), std::stoul(argv[4]), std::atoi(argv[5]), std::atoi(argv[6]));
    }
    if (cmd == "simdcheck") {
        return run_simd_check();
    }
    if (cmd == "device" && argc >= 7) {
        return run_device(argv[2], std::stoul(argv[3]), std::stoul(argv[4]), std::atoi(argv[5]), std::atoi(argv[6]));
    }
    if (cmd == "check" && argc >= 5) {
        return run_check(std::stoul(argv[2]), std::stoul(argv[3]), std::atoi(argv[4]));
    }
    if (cmd == "mc" && argc >= 9) {
        return run_mc(
            argv[2], std::stoul(argv[3]), std::stoul(argv[4]), std::atoi(argv[5]), std::stoul(argv[6]), std::stoul(argv[7]), std::atoi(argv[8]));
    }
    if (cmd == "mccheck" && argc >= 8) {
        return run_mc_check(argv[2], std::stoul(argv[3]), std::stoul(argv[4]), std::atoi(argv[5]), std::stoul(argv[6]), std::stoul(argv[7]));
    }
    if (cmd == "op" && argc >= 9) {
        return run_op(argv[2], std::stoul(argv[3]), std::stoul(argv[4]), std::atoi(argv[5]), argv[6], argv[7], std::atoi(argv[8]));
    }
    if (cmd == "opcheck" && argc >= 8) {
        return run_op_check(argv[2], std::stoul(argv[3]), std::stoul(argv[4]), std::atoi(argv[5]), argv[6], argv[7]);
    }
    std::fprintf(stderr, "usage: see the top of bench.cpp\n");
    return 2;
}
