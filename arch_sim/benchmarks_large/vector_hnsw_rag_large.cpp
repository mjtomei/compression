// vector_hnsw_rag_large.cpp
// Large-Footprint Vector Search / RAG Workload using official nmslib/hnswlib (~660 MB working set!).
// Mode 1: --build <prefix> (runs natively in ~15s to build & save 260K x 384-D HNSW + BF16 store)
// Mode 2: --run   <prefix> (loads instantly under DynamoRIO, then runs 150K ANN queries + live updates!)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "hnswlib/hnswlib.h"

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}

int main(int argc, char **argv) {
    constexpr int DIM = 384;
    constexpr int N_VECS = 260000;
    constexpr int MAX_VECS = 280000;
    constexpr int N_CLUSTERS = 256;
    constexpr int N_QUERIES = 160000;

    bool do_build = (argc > 1 && strcmp(argv[1], "--build") == 0);
    std::string prefix = (argc > 2) ? argv[2] : "/home/matt/arch_sim/large_bench/inputs/hnsw_260k";
    std::string idx_path = prefix + ".hnsw";
    std::string bf16_path = prefix + ".bf16";
    std::string cent_path = prefix + ".cent";

    uint64_t rng = 0xD1B54A32D192ED03ULL;
    auto randf = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint64_t x = rng * 2685821657736338717ULL;
        return ((float)(x >> 40) / (float)(1ULL << 24)) * 2.0f - 1.0f;
    };

    hnswlib::InnerProductSpace space(DIM);
    std::vector<float> centroids(N_CLUSTERS * DIM);
    std::vector<uint16_t> bf16_store((size_t)MAX_VECS * DIM);

    if (do_build) {
        for (int c = 0; c < N_CLUSTERS; c++) {
            float norm = 0.0f;
            for (int d = 0; d < DIM; d++) { float v = randf(); centroids[c * DIM + d] = v; norm += v * v; }
            float inv = 1.0f / sqrtf(norm + 1e-8f);
            for (int d = 0; d < DIM; d++) centroids[c * DIM + d] *= inv;
        }
        hnswlib::HierarchicalNSW<float> index(&space, MAX_VECS, 16, 64);
        std::vector<float> vec(DIM);
        for (int i = 0; i < N_VECS; i++) {
            int c = i % N_CLUSTERS;
            float norm = 0.0f;
            for (int d = 0; d < DIM; d++) {
                float v = 0.75f * centroids[c * DIM + d] + 0.25f * randf();
                vec[d] = v; norm += v * v;
            }
            float inv = 1.0f / sqrtf(norm + 1e-8f);
            for (int d = 0; d < DIM; d++) {
                vec[d] *= inv;
                bf16_store[(size_t)i * DIM + d] = f32_to_bf16(vec[d]);
            }
            index.addPoint(vec.data(), i);
        }
        index.saveIndex(idx_path);
        std::ofstream fb(bf16_path, std::ios::binary);
        fb.write((const char *)bf16_store.data(), (std::streamsize)(bf16_store.size() * sizeof(uint16_t)));
        std::ofstream fc(cent_path, std::ios::binary);
        fc.write((const char *)centroids.data(), (std::streamsize)(centroids.size() * sizeof(float)));
        printf("HNSW_BUILD_OK: %s + %s (N=%d)\n", idx_path.c_str(), bf16_path.c_str(), N_VECS);
        return 0;
    }

    // Load prebuilt index & BF16 store (~660 MB working set!)
    {
        std::ifstream fc(cent_path, std::ios::binary);
        fc.read((char *)centroids.data(), (std::streamsize)(centroids.size() * sizeof(float)));
        std::ifstream fb(bf16_path, std::ios::binary);
        fb.read((char *)bf16_store.data(), (std::streamsize)(bf16_store.size() * sizeof(uint16_t)));
    }
    hnswlib::HierarchicalNSW<float> index(&space, idx_path, false, MAX_VECS);
    index.setEf(64);

    // Also maintain metadata/score table (dirty writebacks!)
    std::vector<uint64_t> hit_meta((size_t)MAX_VECS * 8, 1ULL);
    double checksum = 0.0;
    std::vector<float> qvec(DIM);
    int next_id = N_VECS;
    for (int q = 0; q < N_QUERIES; q++) {
        int c = (q * 13 + (q >> 4)) % N_CLUSTERS;
        float norm = 0.0f;
        for (int d = 0; d < DIM; d++) {
            float v = 0.70f * centroids[c * DIM + d] + 0.30f * randf();
            qvec[d] = v; norm += v * v;
        }
        float inv = 1.0f / sqrtf(norm + 1e-8f);
        for (int d = 0; d < DIM; d++) qvec[d] *= inv;

        auto res = index.searchKnn(qvec.data(), 10);
        while (!res.empty()) {
            auto top = res.top(); res.pop();
            size_t id = (size_t)top.second;
            const uint16_t *bptr = &bf16_store[id * DIM];
            float dot = 0.0f;
            for (int d = 0; d < DIM; d++) dot += qvec[d] * bf16_to_f32(bptr[d]);
            checksum += (double)dot;
            hit_meta[id * 8]++;
            hit_meta[id * 8 + 1] = (uint64_t)q;
        }
        // Live RAG ingestion / embedding refresh (10% write churn!)
        if ((q % 10) == 0 && next_id < MAX_VECS) {
            for (int d = 0; d < DIM; d++) bf16_store[(size_t)next_id * DIM + d] = f32_to_bf16(qvec[d]);
            index.addPoint(qvec.data(), next_id);
            next_id++;
        } else if ((q % 5) == 0) {
            size_t upd_id = (size_t)((q * 7919ULL) % N_VECS);
            for (int d = 0; d < DIM; d += 4) bf16_store[upd_id * DIM + d] = f32_to_bf16(0.95f * bf16_to_f32(bf16_store[upd_id * DIM + d]) + 0.05f * qvec[d]);
        }
    }
    printf("HNSW_RAG_LARGE_DONE n=%d queries=%d checksum=%.4f\n", next_id, N_QUERIES, checksum);
    return 0;
}
