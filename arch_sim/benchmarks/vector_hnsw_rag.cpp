// vector_hnsw_rag.cpp
// Real Vector Search / RAG Workload using official nmslib/hnswlib!
// Indexes 60,000 x 384-D realistic clustered semantic embeddings (FP32 + BF16 store)
// with HNSW graph (M=16, ef_construction=100, ef_search=64) and executes 50,000 ANN RAG queries.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "hnswlib/hnswlib.h"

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

int main() {
    constexpr int DIM = 384;
    constexpr int N_VECS = 50000;
    constexpr int N_CLUSTERS = 128;
    constexpr int N_QUERIES = 35000;

    uint64_t rng = 0xD1B54A32D192ED03ULL;
    auto randf = [&]() -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        uint64_t x = rng * 2685821657736338717ULL;
        return ((float)(x >> 40) / (float)(1ULL << 24)) * 2.0f - 1.0f;
    };

    // Build realistic clustered unit-normalized semantic embeddings (like BGE/OpenAI 384-D)
    std::vector<float> centroids(N_CLUSTERS * DIM);
    for (int c = 0; c < N_CLUSTERS; c++) {
        float norm = 0.0f;
        for (int d = 0; d < DIM; d++) {
            float v = randf();
            centroids[c * DIM + d] = v;
            norm += v * v;
        }
        float inv = 1.0f / sqrtf(norm + 1e-8f);
        for (int d = 0; d < DIM; d++) centroids[c * DIM + d] *= inv;
    }

    // Store both FP32 HNSW index (~95 MB) and BF16 quantized rerank store (~38 MB)
    hnswlib::InnerProductSpace space(DIM);
    hnswlib::HierarchicalNSW<float> index(&space, N_VECS, 16, 80);
    std::vector<uint16_t> bf16_store((size_t)N_VECS * DIM);
    std::vector<float> vec(DIM);

    for (int i = 0; i < N_VECS; i++) {
        int c = i % N_CLUSTERS;
        float norm = 0.0f;
        for (int d = 0; d < DIM; d++) {
            float v = 0.75f * centroids[c * DIM + d] + 0.25f * randf();
            vec[d] = v;
            norm += v * v;
        }
        float inv = 1.0f / sqrtf(norm + 1e-8f);
        for (int d = 0; d < DIM; d++) {
            vec[d] *= inv;
            bf16_store[(size_t)i * DIM + d] = f32_to_bf16(vec[d]);
        }
        index.addPoint(vec.data(), i);
    }

    // ROI: ANN HNSW graph traversal + BF16 embedding reranking!
    index.setEf(64);
    double checksum = 0.0;
    std::vector<float> qvec(DIM);
    for (int q = 0; q < N_QUERIES; q++) {
        int c = (q * 13) % N_CLUSTERS;
        float norm = 0.0f;
        for (int d = 0; d < DIM; d++) {
            float v = 0.7f * centroids[c * DIM + d] + 0.3f * randf();
            qvec[d] = v;
            norm += v * v;
        }
        float inv = 1.0f / sqrtf(norm + 1e-8f);
        for (int d = 0; d < DIM; d++) qvec[d] *= inv;

        auto res = index.searchKnn(qvec.data(), 10);
        // Rerank top-10 candidates using BF16 store (touches both HNSW graph + BF16 embeddings!)
        while (!res.empty()) {
            auto top = res.top();
            res.pop();
            size_t id = (size_t)top.second;
            const uint16_t *bptr = &bf16_store[id * DIM];
            float dot = 0.0f;
            for (int d = 0; d < DIM; d++) {
                dot += qvec[d] * bf16_to_f32(bptr[d]);
            }
            checksum += (double)dot;
        }
    }

    printf("HNSW_RAG_DONE n=%d queries=%d checksum=%.4f\n", N_VECS, N_QUERIES, checksum);
    return 0;
}
