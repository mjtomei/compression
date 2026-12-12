// llm_transformer_bench_large.cpp
// Large-Footprint Pure C++ CPU Transformer LLM Inference Benchmark (BF16 & FP32)
// Uses REAL trained BF16 weights from data/raw_bf16_weights.bin!
// BF16: NL=12, D=1280, NH=16, NKV=8, DFF=3584, MAX_SEQ=4096 -> ~440 MB weights + ~125 MB KV-cache (~565 MB)
// FP32: NL=10, D=1280, NH=16, NKV=8, DFF=3584, MAX_SEQ=4096 -> ~730 MB weights + ~210 MB KV-cache (~940 MB)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline float silu(float x) { return x / (1.0f + expf(-x)); }

template <typename T> static inline float to_f32(T v);
template <> inline float to_f32<float>(float v) { return v; }
template <> inline float to_f32<uint16_t>(uint16_t v) { return bf16_to_f32(v); }

template <typename T> static inline T from_f32(float v);
template <> inline float from_f32<float>(float v) { return v; }
template <> inline uint16_t from_f32<uint16_t>(float v) { return f32_to_bf16(v); }

template <typename T>
static void matvec_strided(const T *W, const T *x, T *y, int out_d, int in_d) {
    for (int o = 0; o < out_d; o++) {
        const T *row = W + (size_t)o * in_d;
        float acc = 0.0f;
        for (int i = 0; i < in_d; i++) acc += to_f32(row[i]) * to_f32(x[i]);
        y[o] = from_f32<T>(acc);
    }
}

template <typename T>
static void rmsnorm(const T *x, const T *w, T *y, int d) {
    float ss = 0.0f;
    for (int i = 0; i < d; i++) { float v = to_f32(x[i]); ss += v * v; }
    float inv = 1.0f / sqrtf(ss / (float)d + 1e-6f);
    for (int i = 0; i < d; i++) y[i] = from_f32<T>(to_f32(x[i]) * inv * to_f32(w[i]));
}

template <typename T>
static void run_transformer(const std::vector<uint16_t> &real_bf16, const char *tag, int NL, int D, int NH, int NKV, int DFF, int MAX_SEQ, int N_TOKENS) {
    const int HD = D / NH;
    const int KV_DIM = NKV * HD;
    struct Layer {
        T *n1, *n2, *wq, *wk, *wv, *wo, *wg, *wu, *wd, *k_cache, *v_cache;
        size_t sz_wq, sz_wk, sz_wv, sz_wo, sz_wg, sz_wu, sz_wd, sz_kv;
    };

    // Pre-clean real BF16 table ONCE (131K elems -> <1 ms) as uint64_t words for ultra-fast init (~250M insns!)
    const size_t csz = real_bf16.size() & ~7ULL;
    std::vector<T> clean_tbl(csz);
    for (size_t i = 0; i < csz; i++) {
        float v = bf16_to_f32(real_bf16[i]);
        if (!std::isfinite(v) || fabsf(v) > 2.0f) v = 0.02f * (float)((int)(i % 17) - 8);
        clean_tbl[i] = from_f32<T>(v * 0.25f);
    }
    const uint64_t *src64 = reinterpret_cast<const uint64_t *>(clean_tbl.data());
    const size_t csz64 = (csz * sizeof(T)) / 8;

    size_t wpos64 = 0;
    auto alloc_real = [&](size_t n, uint32_t salt) -> T* {
        size_t n64 = (n * sizeof(T) + 7) / 8;
        uint64_t *buf = new uint64_t[n64];
        size_t off = (wpos64 + (size_t)salt * 4099ULL) % csz64;
        uint64_t mask = (sizeof(T) == 2) ? 0x8000000080000000ULL : 0x8000000000000000ULL;
        for (size_t i = 0; i < n64; i++) {
            uint64_t w = src64[off];
            if ((i & 7) == (salt & 7)) w ^= mask;
            buf[i] = w;
            if (++off == csz64) off = 0;
        }
        wpos64 += n64;
        return reinterpret_cast<T *>(buf);
    };

    std::vector<Layer> layers(NL);
    size_t total_bytes = 0;
    const int PREFILL_SEQ = 1536;
    for (int l = 0; l < NL; l++) {
        layers[l].n1 = new T[D];
        layers[l].n2 = new T[D];
        for (int i = 0; i < D; i++) { layers[l].n1[i] = from_f32<T>(1.0f); layers[l].n2[i] = from_f32<T>(1.0f); }
        layers[l].wq = alloc_real((size_t)D * D, l * 7 + 1);
        layers[l].wk = alloc_real((size_t)KV_DIM * D, l * 7 + 2);
        layers[l].wv = alloc_real((size_t)KV_DIM * D, l * 7 + 3);
        layers[l].wo = alloc_real((size_t)D * D, l * 7 + 4);
        layers[l].wg = alloc_real((size_t)DFF * D, l * 7 + 5);
        layers[l].wu = alloc_real((size_t)DFF * D, l * 7 + 6);
        layers[l].wd = alloc_real((size_t)D * DFF, l * 7 + 7);
        layers[l].k_cache = alloc_real((size_t)MAX_SEQ * KV_DIM, l * 13 + 101);
        layers[l].v_cache = alloc_real((size_t)MAX_SEQ * KV_DIM, l * 13 + 202);
        total_bytes += sizeof(T) * (
            (size_t)D * D * 2 + (size_t)KV_DIM * D * 2 + (size_t)DFF * D * 3 + (size_t)MAX_SEQ * KV_DIM * 2
        );
    }
    fprintf(stderr, "LLM_%s_LARGE initialized: %.1f MB total working set (NL=%d D=%d DFF=%d MAX_SEQ=%d)\n",
            tag, (double)total_bytes / (1024.0 * 1024.0), NL, D, DFF, MAX_SEQ);
    fflush(stderr);

    std::vector<T> x(D), h(D), q(D), k(KV_DIM), v(KV_DIM), att_out(D), o_proj(D);
    std::vector<T> g_buf(DFF), u_buf(DFF), ffn_mid(DFF), ffn_out(D);
    std::vector<float> scores(MAX_SEQ);
    for (int i = 0; i < D; i++) x[i] = from_f32<T>(sinf((float)i * 0.13f) * 0.5f);

    double checksum = 0.0;
    for (int step = 0; step < N_TOKENS; step++) {
        int pos = PREFILL_SEQ + (step % (MAX_SEQ - PREFILL_SEQ));
        for (int l = 0; l < NL; l++) {
            auto &ly = layers[l];
            rmsnorm(x.data(), ly.n1, h.data(), D);
            matvec_strided(ly.wq, h.data(), q.data(), D, D);
            matvec_strided(ly.wk, h.data(), k.data(), KV_DIM, D);
            matvec_strided(ly.wv, h.data(), v.data(), KV_DIM, D);

            // Append/update KV-cache (real dirty writebacks!)
            memcpy(&ly.k_cache[(size_t)pos * KV_DIM], k.data(), sizeof(T) * KV_DIM);
            memcpy(&ly.v_cache[(size_t)pos * KV_DIM], v.data(), sizeof(T) * KV_DIM);
            // Also refresh sliding-window KV entries (simulating KV paged attention / RoPE updates -> real write churn!)
            int ev_pos = (step * 17 + l * 31) % PREFILL_SEQ;
            for (int i = 0; i < KV_DIM; i++) {
                ly.k_cache[(size_t)ev_pos * KV_DIM + i] = k[i];
                ly.v_cache[(size_t)ev_pos * KV_DIM + i] = v[i];
            }

            // GQA attention over sliding window of 1024 tokens in KV-cache
            int t_start = (pos >= 1024) ? (pos - 1023) : 0;
            for (int head = 0; head < NH; head++) {
                int kvh = head / (NH / NKV);
                const T *qh = &q[head * HD];
                float max_s = -1e30f;
                for (int t = t_start; t <= pos; t++) {
                    const T *kh = &ly.k_cache[(size_t)t * KV_DIM + kvh * HD];
                    float dot = 0.0f;
                    for (int d = 0; d < HD; d++) dot += to_f32(qh[d]) * to_f32(kh[d]);
                    scores[t] = dot / sqrtf((float)HD);
                    if (scores[t] > max_s) max_s = scores[t];
                }
                float sum_e = 0.0f;
                for (int t = t_start; t <= pos; t++) { scores[t] = expf(scores[t] - max_s); sum_e += scores[t]; }
                float inv_e = 1.0f / (sum_e + 1e-8f);
                for (int d = 0; d < HD; d++) {
                    float acc = 0.0f;
                    for (int t = t_start; t <= pos; t++) {
                        acc += (scores[t] * inv_e) * to_f32(ly.v_cache[(size_t)t * KV_DIM + kvh * HD + d]);
                    }
                    att_out[head * HD + d] = from_f32<T>(acc);
                }
            }
            matvec_strided(ly.wo, att_out.data(), o_proj.data(), D, D);
            for (int i = 0; i < D; i++) x[i] = from_f32<T>(to_f32(x[i]) + to_f32(o_proj[i]));
            rmsnorm(x.data(), ly.n2, h.data(), D);
            matvec_strided(ly.wg, h.data(), g_buf.data(), DFF, D);
            matvec_strided(ly.wu, h.data(), u_buf.data(), DFF, D);
            for (int i = 0; i < DFF; i++) {
                float gv = to_f32(g_buf[i]);
                ffn_mid[i] = from_f32<T>((gv > 0.0f) ? (silu(gv) * to_f32(u_buf[i])) : 0.0f);
            }
            matvec_strided(ly.wd, ffn_mid.data(), ffn_out.data(), D, DFF);
            for (int i = 0; i < D; i++) x[i] = from_f32<T>(to_f32(x[i]) + to_f32(ffn_out[i]));
        }
        checksum += to_f32(x[step % D]);
    }
    printf("LLM_%s_LARGE_DONE checksum=%.4f\n", tag, checksum);
}

int main(int argc, char **argv) {
    bool use_bf16 = (argc > 1 && strcmp(argv[1], "bf16") == 0);
    const char *wpath = (argc > 2) ? argv[2] : "/home/matt/compression/data/raw_bf16_weights.bin";
    std::ifstream f(wpath, std::ios::binary | std::ios::ate);
    std::vector<uint16_t> real_bf16;
    if (f) {
        size_t sz = (size_t)f.tellg();
        f.seekg(0);
        real_bf16.resize(sz / 2);
        f.read((char *)real_bf16.data(), (std::streamsize)(real_bf16.size() * 2));
    } else {
        real_bf16.resize(262144);
        for (size_t i = 0; i < real_bf16.size(); i++) real_bf16[i] = f32_to_bf16(sinf((float)i * 0.01f) * 0.1f);
    }
    if (use_bf16) run_transformer<uint16_t>(real_bf16, "BF16", 12, 1280, 16, 8, 3584, 4096, 64);
    else          run_transformer<float>   (real_bf16, "FP32", 10, 1280, 16, 8, 3584, 4096, 64);
    return 0;
}
