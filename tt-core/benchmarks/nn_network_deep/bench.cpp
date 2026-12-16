// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// The network of execute_network, of any depth, any layer widths and any activation, on the best CPU setup of an AVX-512 machine against the
// device on the grid of cores the operation chooses (see README.md).
//
//   zkml_nn_deep_bench cpu   <threads> <M> <widths> <L> <act> <reps>          the CPU network: AVX-512 VNNI, every stage vectorized
//   zkml_nn_deep_bench dev   <fp32|bf16> <M> <widths> <L> <act> <auto|RxC> <reps>   one execute_network call on that grid (1x1: one core)
//   zkml_nn_deep_bench check <fp32|bf16> <M> <widths> <L> <act> <auto|RxC> [threads]   the CPU network against the device: every output byte,
//                                                                              every accumulator of every layer, every scaler
//
// <widths>: the widths of the tensors in turn, a comma list that is repeated: x is M x widths[0], layer l is widths[l % n] x widths[(l + 1) % n].
//           "512" is the square network; "512,256" alternates 512 x 256 and 256 x 512; "1024,512,256,512" is a bottleneck that repeats.
// <act>:    relu, none, sigmoid, tanh, swish, gelu, leaky (on every layer but the last), softmax (ReLU, the last layer a softmax), mix (ReLU,
//           sigmoid, softmax, swish, leaky ReLU, tanh, none, gelu in turn, the last layer a softmax): the names of benchmarks/nn_network_multicore.
// M and every width are multiples of 32. The data is the same on both sides (seeded), so `check` compares the same network.
//
// The CPU network does the job of the operation bit for bit: x and every weight tensor quantized per tensor to 8 bits with a power-of-two
// scaler, an exact int8 matmul into int32, the scaler of the requantization from the accumulator, the requantization (round half to even),
// and the activation: ReLU on the accumulator, a table on the requantized byte, or the softmax of every row (common/activation.hpp, the
// tables the device uses).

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
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "common/activation.hpp"
#include "device/operations/network_execution/activation_bank.hpp"
#include "device/operations/network_execution/execute_network.hpp"

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VNNI__) || !defined(__AVX512VBMI__)
#error "this benchmark needs AVX-512 F, BW, VNNI and VBMI (build with -march=native on a CPU that has them)"
#endif

using Clock = std::chrono::steady_clock;
using zkml::prim::Activation;

namespace {

// ----------------------------------------------------------------------------------------------------------------------------
// The thread pool of benchmarks/nn_network: `run(fn)` executes fn(thread) on every thread (the caller is thread 0). Workers spin between
// jobs, so a dispatch costs about a microsecond.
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
// The network: shapes, activations, data.

struct Net {
    size_t M = 0;
    std::vector<size_t> dims;  // dims[0] = features of x, dims[l + 1] = output features of layer l
    std::vector<Activation> acts;
    std::vector<float> slopes;
    std::string widths, act;  // as given, for the report
    size_t layers() const { return acts.size(); }
    double macs() const {
        double s = 0;
        for (size_t l = 0; l < layers(); l++) {
            s += static_cast<double>(M) * dims[l] * dims[l + 1];
        }
        return s;
    }
};

std::vector<Activation> acts_of(const std::string& name, size_t L) {
    using A = Activation;
    std::vector<A> acts(L, A::ReLU);
    acts.back() = A::None;
    const std::vector<std::pair<std::string, A>> one = {
        {"sigmoid", A::Sigmoid}, {"tanh", A::Tanh}, {"swish", A::Swish}, {"gelu", A::Gelu}, {"leaky", A::LeakyReLU}};
    bool known = name == "relu";
    for (const auto& [n, a] : one) {
        if (n == name) {
            std::fill(acts.begin(), acts.end() - 1, a);
            known = true;
        }
    }
    if (name == "softmax") {
        acts.back() = A::Softmax;
    } else if (name == "mix") {
        const std::vector<A> cycle = {A::ReLU, A::Sigmoid, A::Softmax, A::Swish, A::LeakyReLU, A::Tanh, A::None, A::Gelu};
        for (size_t l = 0; l < L; l++) {
            acts[l] = cycle[l % cycle.size()];
        }
        acts.back() = A::Softmax;
    } else if (name == "none") {
        std::fill(acts.begin(), acts.end(), A::None);
    } else if (!known) {
        std::fprintf(stderr, "unknown activation '%s'\n", name.c_str());
        std::exit(2);
    }
    return acts;
}

Net make_net(size_t M, const std::string& widths, size_t L, const std::string& act) {
    Net n;
    n.M = M;
    n.widths = widths;
    n.act = act;
    std::vector<size_t> cycle;
    for (size_t at = 0; at < widths.size();) {
        const size_t comma = std::min(widths.find(',', at), widths.size());
        cycle.push_back(std::stoul(widths.substr(at, comma - at)));
        at = comma + 1;
    }
    for (size_t l = 0; l <= L; l++) {
        n.dims.push_back(cycle[l % cycle.size()]);
    }
    n.acts = acts_of(act, L);
    n.slopes.assign(L, 0.1f);
    if (M == 0 || M % 32 != 0 || L == 0 || std::any_of(n.dims.begin(), n.dims.end(), [](size_t d) { return d == 0 || d % 32 != 0; })) {
        std::fprintf(stderr, "M and every width must be non-zero multiples of 32, and there must be a layer\n");
        std::exit(2);
    }
    return n;
}

// Uniform floats in [lo, hi) from a counter-based generator (fast: a 200-layer network of 1024 x 1024 layers has 200 million weights).
std::vector<float> uniform(size_t n, uint64_t seed, float lo, float hi) {
    std::vector<float> v(n);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    for (auto& e : v) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        e = lo + static_cast<float>((s >> 40)) * (1.0f / 16777216.0f) * (hi - lo);
    }
    return v;
}

// The value a bf16 device sees: rounded to bf16, half to even.
void round_bf16(std::vector<float>& v) {
    for (auto& f : v) {
        uint32_t b;
        std::memcpy(&b, &f, 4);
        b += 0x7FFF + ((b >> 16) & 1);
        b &= 0xFFFF0000u;
        std::memcpy(&f, &b, 4);
    }
}

struct Data {
    std::vector<float> x;
    std::vector<std::vector<float>> ws;
};

// x in [-2, 2), weights in [-2, 2) as in benchmarks/nn_network_multicore; `bf16`: the values a bf16 device sees.
Data make_data(const Net& n, bool bf16) {
    Data d;
    d.x = uniform(n.M * n.dims[0], 7, -2.f, 2.f);
    for (size_t l = 0; l < n.layers(); l++) {
        d.ws.push_back(uniform(n.dims[l] * n.dims[l + 1], 100 + l, -2.f, 2.f));
    }
    if (bf16) {
        round_bf16(d.x);
        for (auto& w : d.ws) {
            round_bf16(w);
        }
    }
    return d;
}

// ----------------------------------------------------------------------------------------------------------------------------
// The CPU network: AVX-512.
//
// Matmul: VNNI `vpdpbusd` adds four products u8 x s8 into an int32 lane, without saturation. The activations are kept as u8 = value + 128
// (a byte per value), the weights as s8, so   sum (x + 128) w = sum x w + 128 sum w   and the second term is one constant per output column
// of a layer. A lane is an output column, the four products of a lane are four consecutive k; the weights are quantized straight into that
// layout, `wp[block of 16 columns][k / 4][column][k % 4]`: one 64-byte vector per block and four rows of the weights. A task is 4 rows of
// the batch x 32 columns (8 accumulators); the tasks are shared by the threads.
// Quantization: v * 2^k is exact and vcvtps2dq rounds half to even, as the device does. Requantization: |acc| shifted with round half to
// even in 16 lanes. Table activation: a 255-entry byte table looked up 64 bytes at a time (VBMI `vpermi2b`). Softmax: per row.

constexpr int kQ = 127;

int32_t pot_k(float absmax) {
    int32_t k = 127;
    while (std::ldexp(static_cast<double>(absmax), k) > kQ) {
        k--;
    }
    return k;
}

struct NetResult {
    float scaler_x = 0;
    std::vector<float> scaler_w, scaler_out;
    std::vector<std::vector<int32_t>> acc;  // only with keep_acc
    std::vector<uint8_t> out;               // sign-magnitude bytes of the last layer
};

struct Scratch {
    std::vector<float> partial;
    std::vector<int32_t> part_i;
    std::vector<uint8_t> xu;     // the activations as value + 128, [M, K]
    std::vector<int8_t> r;       // the requantized values of a layer, [M, N]
    std::vector<int8_t> wp;      // the packed weights
    std::vector<int32_t> corr;   // 128 * sum_k w[k][column], [N]
    std::vector<int32_t> acc;    // [M, N]
};

inline float absmax_avx512(const float* v, size_t lo, size_t hi) {
    __m512 m = _mm512_setzero_ps();
    size_t i = lo;
    for (; i + 16 <= hi; i += 16) {
        m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(v + i)));
    }
    float r = _mm512_reduce_max_ps(m);
    for (; i < hi; i++) {
        r = std::max(r, std::fabs(v[i]));
    }
    return r;
}

// out[i] = table[in[i] + 127] for `n` bytes (n a multiple of 64): the 255 entries in four registers, two two-table permutes and a blend on
// the top bit of the index.
inline void lut_bytes(const int8_t* table255, const int8_t* in, int8_t* out, size_t n) {
    alignas(64) int8_t t[256] = {};
    std::memcpy(t, table255, 255);
    const __m512i t0 = _mm512_load_si512(t), t1 = _mm512_load_si512(t + 64), t2 = _mm512_load_si512(t + 128), t3 = _mm512_load_si512(t + 192);
    const __m512i bias = _mm512_set1_epi8(127);
    for (size_t i = 0; i < n; i += 64) {
        const __m512i idx = _mm512_add_epi8(_mm512_loadu_si512(in + i), bias);
        const __m512i lo = _mm512_permutex2var_epi8(t0, idx, t1), hi = _mm512_permutex2var_epi8(t2, idx, t3);
        _mm512_storeu_si512(out + i, _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), lo, hi));
    }
}

// The softmax of one row in place (common/activation.hpp): m = max, E = exp_table[m - r], S = sum E, out = min(127, (256 E + S) / (2 S)).
// The quotient depends on the distance to the maximum only, so a wide row computes it once per distance and looks it up.
inline void softmax_row_inplace(const uint16_t* exp_table, int8_t* r, size_t n) {
    int8_t m = -127;
    for (size_t j = 0; j < n; j++) {
        m = std::max(m, r[j]);
    }
    uint32_t sum = 0;
    for (size_t j = 0; j < n; j++) {
        sum += exp_table[m - r[j]];
    }
    const uint32_t twice = 2 * sum;
    auto quotient = [&](uint32_t d) { return static_cast<int8_t>(std::min<uint32_t>(127, (256u * exp_table[d] + sum) / twice)); };
    if (n < 192) {
        for (size_t j = 0; j < n; j++) {
            r[j] = quotient(static_cast<uint32_t>(m - r[j]));
        }
        return;
    }
    // table[v + 127] = quotient(m - v) for the values v <= m of the row
    int8_t table[255] = {};
    for (int v = -127; v <= m; v++) {
        table[v + 127] = quotient(static_cast<uint32_t>(m - v));
    }
    size_t j = 0;
    const size_t whole = n / 64 * 64;
    lut_bytes(table, r, r, whole);
    for (j = whole; j < n; j++) {
        r[j] = table[r[j] + 127];
    }
}

// `relu_positive`: take the scaler of the requantization of a ReLU layer from max(0, acc) instead of |acc|. The device did that until
// 2026-12; it now uses the raw accumulators for every activation, as the proof of an execution requires. Only `DEEP_RELU_POSITIVE=1 check`
// sets it, to see how often the two rules differ.
void cpu_network(Pool& pool, Scratch& s, const Net& net, const Data& data, NetResult& res, bool keep_acc, bool relu_positive = false) {
    constexpr size_t kRows = 4;
    const size_t M = net.M, L = net.layers();
    size_t max_w = 0, max_kn = 0;
    for (size_t l = 0; l <= L; l++) {
        max_w = std::max(max_w, net.dims[l]);
        if (l < L) {
            max_kn = std::max(max_kn, net.dims[l] * net.dims[l + 1]);
        }
    }
    s.xu.resize(M * max_w);
    s.r.resize(M * max_w);
    s.wp.resize(max_kn);
    s.corr.resize(max_w);
    s.acc.resize(M * max_w);
    res.scaler_w.assign(L, 0.f);
    res.scaler_out.assign(L, 0.f);
    res.acc.clear();
    res.out.resize(M * net.dims[L]);
    auto absmax = [&](const float* v, size_t n) {
        s.partial.assign(pool.size(), 0.0f);
        pool.run([&](unsigned t) {
            const size_t lo = (n / 16 * t / pool.size()) * 16, hi = t + 1 == pool.size() ? n : (n / 16 * (t + 1) / pool.size()) * 16;
            s.partial[t] = absmax_avx512(v, lo, hi);
        });
        return *std::max_element(s.partial.begin(), s.partial.end());
    };

    // the only quantization of the input: 16 floats -> 16 bytes (value + 128)
    const float* x = data.x.data();
    const int32_t kx = pot_k(absmax(x, M * net.dims[0]));
    const float sx = std::ldexp(1.0f, kx);
    res.scaler_x = sx;
    pool.parallel_for(M * net.dims[0] / 16, [&](size_t lo, size_t hi) {
        const __m512 sc = _mm512_set1_ps(sx);
        const __m128i flip = _mm_set1_epi8(static_cast<char>(0x80));
        for (size_t i = lo * 16; i < hi * 16; i += 16) {
            const __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i), sc));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(&s.xu[i]), _mm_xor_si128(_mm512_cvtepi32_epi8(q), flip));
        }
    });

    int64_t e = kx;  // the exponent of the activations (for the table activations)
    for (size_t l = 0; l < L; l++) {
        const size_t K = net.dims[l], N = net.dims[l + 1];
        const Activation act = net.acts[l];
        const bool relu = act == Activation::ReLU, last = l + 1 == L;
        const float* w = data.ws[l].data();
        const int32_t kw = pot_k(absmax(w, K * N));
        const float sw = std::ldexp(1.0f, kw);
        res.scaler_w[l] = sw;
        const size_t col_blocks = N / 16, k_quads = K / 4;
        // quantize and pack: four rows of the weights and 16 columns make one 64-byte vector, lane = column, byte = k % 4
        pool.parallel_for(k_quads, [&](size_t lo, size_t hi) {
            const __m512 sc = _mm512_set1_ps(sw);
            const __m512i low8 = _mm512_set1_epi32(0xFF);
            for (size_t k4 = lo; k4 < hi; k4++) {
                const float* r0 = w + (4 * k4) * N;
                for (size_t cb = 0; cb < col_blocks; cb++) {
                    const __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(r0 + cb * 16), sc));
                    const __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(r0 + N + cb * 16), sc));
                    const __m512i q2 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(r0 + 2 * N + cb * 16), sc));
                    const __m512i q3 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(r0 + 3 * N + cb * 16), sc));
                    const __m512i v = _mm512_or_si512(
                        _mm512_or_si512(_mm512_and_si512(q0, low8), _mm512_slli_epi32(_mm512_and_si512(q1, low8), 8)),
                        _mm512_or_si512(_mm512_slli_epi32(_mm512_and_si512(q2, low8), 16), _mm512_slli_epi32(q3, 24)));
                    _mm512_storeu_si512(&s.wp[(cb * k_quads + k4) * 64], v);
                }
            }
        });
        // 128 * the column sums of the quantized weights
        pool.parallel_for(col_blocks, [&](size_t lo, size_t hi) {
            const __m512i all128 = _mm512_set1_epi8(static_cast<char>(0x80));
            for (size_t cb = lo; cb < hi; cb++) {
                __m512i c = _mm512_setzero_si512();
                const int8_t* wb = &s.wp[cb * k_quads * 64];
                for (size_t k4 = 0; k4 < k_quads; k4++) {
                    c = _mm512_dpbusd_epi32(c, all128, _mm512_loadu_si512(wb + k4 * 64));
                }
                _mm512_storeu_si512(&s.corr[cb * 16], c);
            }
        });

        const size_t tasks = (M / kRows) * (col_blocks / 2);
        s.part_i.assign(pool.size(), 0);
        const bool fold_positive = relu && relu_positive;
        pool.run([&](unsigned t) {
            const size_t t_lo = tasks * t / pool.size(), t_hi = tasks * (t + 1) / pool.size();
            __m512i vmax = _mm512_setzero_si512();
            const __m512i zero = _mm512_setzero_si512();
            const uint8_t* xud = s.xu.data();
            for (size_t task = t_lo; task < t_hi; task++) {
                const size_t rb = task / (col_blocks / 2), cb = (task % (col_blocks / 2)) * 2;
                const size_t m0 = rb * kRows;
                const int8_t* wb0 = &s.wp[cb * k_quads * 64];
                const int8_t* wb1 = wb0 + k_quads * 64;
                __m512i a0[kRows], a1[kRows];
                for (size_t i = 0; i < kRows; i++) {
                    a0[i] = zero;
                    a1[i] = zero;
                }
                for (size_t k4 = 0; k4 < k_quads; k4++) {
                    const __m512i w0 = _mm512_loadu_si512(wb0 + k4 * 64);
                    const __m512i w1 = _mm512_loadu_si512(wb1 + k4 * 64);
                    for (size_t i = 0; i < kRows; i++) {
                        int32_t xb;
                        std::memcpy(&xb, xud + (m0 + i) * K + k4 * 4, 4);
                        const __m512i xv = _mm512_set1_epi32(xb);
                        a0[i] = _mm512_dpbusd_epi32(a0[i], xv, w0);
                        a1[i] = _mm512_dpbusd_epi32(a1[i], xv, w1);
                    }
                }
                const __m512i c0 = _mm512_loadu_si512(&s.corr[cb * 16]), c1 = _mm512_loadu_si512(&s.corr[cb * 16 + 16]);
                for (size_t i = 0; i < kRows; i++) {
                    a0[i] = _mm512_sub_epi32(a0[i], c0);
                    a1[i] = _mm512_sub_epi32(a1[i], c1);
                    int32_t* row = &s.acc[(m0 + i) * N + cb * 16];
                    _mm512_storeu_si512(row, a0[i]);
                    _mm512_storeu_si512(row + 16, a1[i]);
                    vmax = _mm512_max_epi32(vmax, fold_positive ? _mm512_max_epi32(a0[i], zero) : _mm512_abs_epi32(a0[i]));
                    vmax = _mm512_max_epi32(vmax, fold_positive ? _mm512_max_epi32(a1[i], zero) : _mm512_abs_epi32(a1[i]));
                }
            }
            s.part_i[t] = _mm512_reduce_max_epi32(vmax);
        });
        const int32_t A = *std::max_element(s.part_i.begin(), s.part_i.end());
        if (keep_acc) {
            res.acc.emplace_back(s.acc.begin(), s.acc.begin() + M * N);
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
        res.scaler_out[l] = std::ldexp(1.0f, ko);
        e += kw + ko;

        // The table of a table activation at the exponent of the layer; the softmax's table of exp.
        const auto lut = zkml::prim::lut_of(act);
        const bool softmax = act == Activation::Softmax;
        std::array<int8_t, 255> table{};
        const uint16_t* exp_table = nullptr;
        if (softmax) {
            exp_table = zkml::activation_tables::SOFTMAX_TABLES[zkml::activation::softmax_exponent_index(e)];
        } else if (lut) {
            table = zkml::activation::table(*lut, zkml::activation::exponent_index(e), net.slopes[l]);
        }
        if (lut && zkml::activation::has_fixed_exponent(*lut)) {
            e = zkml::activation::fixed_output_exponent;
        }

        // Requantize 16 accumulators at a time into signed bytes, apply the activation, and write the next layer's activations (value + 128)
        // or the sign-magnitude bytes of the result. A thread takes whole rows (the softmax works on rows); a row is a multiple of 32 bytes.
        pool.parallel_for(M, [&](size_t row_lo, size_t row_hi) {
            const __m512i zero = _mm512_setzero_si512();
            const int sh = -ko;
            const __m128i shv = _mm_cvtsi32_si128(ko >= 0 ? ko : sh);
            const __m512i bias = _mm512_set1_epi32(ko < 0 ? (int32_t{1} << (sh - 1)) - 1 : 0);
            const __m512i one = _mm512_set1_epi32(1);
            const size_t lo = row_lo * N, hi = row_hi * N;
            for (size_t i = lo; i < hi; i += 16) {
                const __m512i a = _mm512_loadu_si512(&s.acc[i]);
                const __mmask16 neg = _mm512_cmplt_epi32_mask(a, zero);
                const __m512i mag = _mm512_abs_epi32(a);
                __m512i q;
                if (ko >= 0) {
                    q = ko > 31 ? zero : _mm512_sll_epi32(mag, shv);
                } else {
                    const __m512i tie = _mm512_and_si512(_mm512_srl_epi32(mag, shv), one);
                    q = _mm512_srl_epi32(_mm512_add_epi32(_mm512_add_epi32(mag, bias), tie), shv);
                }
                // ReLU: a negative accumulator gives 0; otherwise the sign goes back on
                const __m512i v = relu ? _mm512_maskz_mov_epi32(static_cast<__mmask16>(~neg), q) : _mm512_mask_sub_epi32(q, neg, zero, q);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(&s.r[i]), _mm512_cvtepi32_epi8(v));
            }
            int8_t* r = &s.r[lo];
            const size_t n = hi - lo;
            if (softmax) {
                for (size_t m = row_lo; m < row_hi; m++) {
                    softmax_row_inplace(exp_table, &s.r[m * N], N);
                }
            } else if (lut) {
                const size_t whole = n / 64 * 64;
                lut_bytes(table.data(), r, r, whole);
                for (size_t i = whole; i < n; i++) {
                    r[i] = table[r[i] + 127];
                }
            }
            const __m256i flip = _mm256_set1_epi8(static_cast<char>(0x80));
            if (last) {
                // sign-magnitude: v >= 0 ? v : 0x80 | -v
                for (size_t i = 0; i < n; i += 32) {
                    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + i));
                    const __m256i sm = _mm256_or_si256(_mm256_abs_epi8(v), _mm256_and_si256(_mm256_cmpgt_epi8(_mm256_setzero_si256(), v), flip));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&res.out[lo + i]), sm);
                }
            } else {
                for (size_t i = 0; i < n; i += 32) {
                    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + i));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&s.xu[lo + i]), _mm256_xor_si256(v, flip));
                }
            }
        });
    }
}

// ----------------------------------------------------------------------------------------------------------------------------

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Median and minimum of up to `reps` runs after two warm-up runs; stops early (at least 3 runs) once the timed runs have taken `budget_s`.
template <typename F>
std::pair<std::pair<double, double>, int> time_runs(int reps, double budget_s, F&& f) {
    f();
    f();
    std::vector<double> runs;
    double total = 0;
    for (int i = 0; i < reps; i++) {
        const auto t0 = Clock::now();
        f();
        runs.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        total += runs.back();
        if (i >= 2 && total > budget_s * 1e6) {
            break;
        }
    }
    return {{median(runs), *std::min_element(runs.begin(), runs.end())}, static_cast<int>(runs.size())};
}

std::string describe(const Net& n) {
    char buf[200];
    std::snprintf(buf, sizeof buf, "M=%zu widths=%s L=%zu act=%s", n.M, n.widths.c_str(), n.layers(), n.act.c_str());
    return buf;
}

int run_cpu(unsigned threads, const Net& net, int reps) {
    Pool pool(threads);
    const Data data = make_data(net, false);
    Scratch s;
    NetResult r;
    const auto [us, n] = time_runs(reps, 20.0, [&] { cpu_network(pool, s, net, data, r, false); });
    std::printf(
        "deep cpu threads=%u %s: net_us=%.1f layer_us=%.2f min_us=%.1f reps=%d macs=%.0f\n", threads, describe(net).c_str(), us.first,
        us.first / net.layers(), us.second, n, net.macs());
    return 0;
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
    return why.substr(0, 160);
}

std::optional<zkml::prim::NetworkGrid> grid_of(const std::string& s) {
    uint32_t r = 0, c = 0;
    if (std::sscanf(s.c_str(), "%ux%u", &r, &c) == 2) {
        return zkml::prim::NetworkGrid{r, c};
    }
    return std::nullopt;
}

struct DeviceCtx {
    std::shared_ptr<ttnn::MeshDevice> dev;
    ttnn::Tensor tx;
    std::vector<ttnn::Tensor> tw;
    std::optional<zkml::prim::ActivationBank> bank;
};

DeviceCtx make_device(const std::string& dt, const Net& net, const Data& data) {
    DeviceCtx c;
    tt::tt_metal::SetRootDir(ZKML_TT_METAL_HOME);
    c.dev = ttnn::open_mesh_device(0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE);
    const auto type = dt == "bf16" ? tt::tt_metal::DataType::BFLOAT16 : tt::tt_metal::DataType::FLOAT32;
    auto spec = [&](size_t h, size_t w) {
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({static_cast<uint32_t>(h), static_cast<uint32_t>(w)}),
            tt::tt_metal::TensorLayout(type, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{}));
    };
    c.tx = ttnn::Tensor::from_vector(data.x, spec(net.M, net.dims[0]), c.dev.get());
    for (size_t l = 0; l < net.layers(); l++) {
        c.tw.push_back(ttnn::Tensor::from_vector(data.ws[l], spec(net.dims[l], net.dims[l + 1]), c.dev.get()));
    }
    c.bank = zkml::prim::make_activation_bank(c.dev.get(), net.acts, net.slopes);
    return c;
}

// Wall time of one execute_network call (until the device has finished; the results stay on the device) on the grid asked for, or on the
// one the operation chooses.
int run_dev(const std::string& dt, const Net& net, const std::string& grid_arg, int reps) {
    DeviceCtx c = make_device(dt, net, make_data(net, false));
    const auto grid = grid_of(grid_arg);
    char cfg[200];
    auto network = [&] {
        (void)zkml::prim::execute_network(c.tx, c.tw, net.acts, std::nullopt, net.slopes, c.bank, grid);
        tt::tt_metal::distributed::Finish(c.dev->mesh_command_queue());
    };
    try {
        const auto used = grid.value_or(zkml::prim::network_grid(c.tx, c.tw, net.acts));
        std::snprintf(cfg, sizeof cfg, "%s grid=%s R=%u C=%u cores=%u", dt.c_str(), grid_arg.c_str(), used.rows, used.cols, used.cores());
        network();  // compile
    } catch (const std::exception& e) {
        std::printf("deep dev %s grid=%s %s: n/a (%s)\n", dt.c_str(), grid_arg.c_str(), describe(net).c_str(), reason_of(e).c_str());
        c.dev->close();
        return 0;
    }
    const auto [us, n] = time_runs(reps, 20.0, network);
    std::printf(
        "deep dev %s %s: net_us=%.1f layer_us=%.2f min_us=%.1f reps=%d macs=%.0f\n", cfg, describe(net).c_str(), us.first,
        us.first / net.layers(), us.second, n, net.macs());
    c.dev->close();
    return 0;
}

// The CPU network against the device: every output byte, every accumulator of every layer, every scaler.
int run_check(const std::string& dt, const Net& net, const std::string& grid_arg, unsigned threads) {
    const Data data = make_data(net, dt == "bf16");
    Pool pool(threads);
    Scratch s;
    NetResult cpu;
    // DEEP_RELU_POSITIVE=1: the scaler of a ReLU layer from max(0, acc), the device's rule until 2026-12 (differences then show how often
    // the two rules disagree)
    cpu_network(pool, s, net, data, cpu, true, std::getenv("DEEP_RELU_POSITIVE") != nullptr);
    DeviceCtx c = make_device(dt, net, data);
    const auto grid = grid_of(grid_arg);
    std::string note;
    size_t bad = 0;
    uint32_t rows = 0, cols = 0;
    try {
        const auto used = grid.value_or(zkml::prim::network_grid(c.tx, c.tw, net.acts));
        rows = used.rows;
        cols = used.cols;
        const auto got = zkml::prim::execute_network(c.tx, c.tw, net.acts, std::nullopt, net.slopes, c.bank, grid);
        const auto out = got.out.to_vector<uint8_t>();
        const auto acc = got.acc.to_vector<uint32_t>();
        const auto scalers = got.scalers.to_vector<float>();
        auto scaler = [&](size_t tile) { return scalers[tile * 32 * 32]; };
        const size_t L = net.layers(), M = net.M;
        size_t bo = out.size() != cpu.out.size(), ba = 0, bs = 0, total_n = 0;
        for (size_t i = 0; i < std::min(out.size(), cpu.out.size()); i++) {
            bo += out[i] != cpu.out[i];
        }
        for (size_t l = 0; l < L; l++) {
            total_n += net.dims[l + 1];
        }
        size_t off = 0;
        int first_acc = -1, first_scaler = -1;  // the first layer whose accumulator / scaler differs
        for (size_t l = 0; l < L; l++) {
            const size_t N = net.dims[l + 1];
            const size_t ba_before = ba, bs_before = bs;
            for (size_t i = 0; i < M; i++) {
                for (size_t j = 0; j < N; j++) {
                    const uint32_t raw = acc[i * total_n + off + j];
                    const int32_t v = (raw >> 31) ? -static_cast<int32_t>(raw & 0x7FFFFFFFu) : static_cast<int32_t>(raw);
                    ba += v != cpu.acc[l][i * N + j];
                }
            }
            off += N;
            bs += scaler(1 + l) != cpu.scaler_w[l];
            bs += scaler(1 + L + l) != cpu.scaler_out[l];
            if (ba != ba_before && first_acc < 0) {
                first_acc = static_cast<int>(l);
            }
            if (bs != bs_before && first_scaler < 0) {
                first_scaler = static_cast<int>(l);
            }
        }
        bs += scaler(0) != cpu.scaler_x;
        bad = bo + ba + bs;
        // how alive the network still is at its end: a network whose activations have died would be measured on zeros
        size_t nonzero = 0;
        for (const uint8_t b : cpu.out) {
            nonzero += (b & 0x7f) != 0;
        }
        char buf[300];
        std::snprintf(
            buf, sizeof buf, "%zu differences (%zu output bytes, %zu accumulators, %zu scalers); %.0f%% of the output is not zero", bad, bo, ba, bs,
            100.0 * nonzero / cpu.out.size());
        note = buf;
        if (bad != 0) {
            std::snprintf(buf, sizeof buf, "; first layer with a wrong accumulator: %d, with a wrong scaler: %d", first_acc, first_scaler);
            note += buf;
        }
    } catch (const std::exception& e) {
        note = "n/a (" + reason_of(e) + ")";
    }
    std::printf("deep check %s grid=%s R=%u C=%u %s: %s\n", dt.c_str(), grid_arg.c_str(), rows, cols, describe(net).c_str(), note.c_str());
    c.dev->close();
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "cpu" && argc >= 8) {
        return run_cpu(std::stoul(argv[2]), make_net(std::stoul(argv[3]), argv[4], std::stoul(argv[5]), argv[6]), std::stoi(argv[7]));
    }
    if (cmd == "dev" && argc >= 9) {
        return run_dev(argv[2], make_net(std::stoul(argv[3]), argv[4], std::stoul(argv[5]), argv[6]), argv[7], std::stoi(argv[8]));
    }
    if (cmd == "check" && argc >= 8) {
        return run_check(
            argv[2], make_net(std::stoul(argv[3]), argv[4], std::stoul(argv[5]), argv[6]), argv[7], argc > 8 ? std::stoul(argv[8]) : std::thread::hardware_concurrency());
    }
    std::fprintf(
        stderr,
        "usage:\n  %s cpu <threads> <M> <widths> <L> <act> <reps>\n  %s dev <fp32|bf16> <M> <widths> <L> <act> <auto|RxC> <reps>\n"
        "  %s check <fp32|bf16> <M> <widths> <L> <act> <auto|RxC> [threads]\n",
        argv[0], argv[0], argv[0]);
    return 2;
}
