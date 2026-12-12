// json_kv_bench.cpp
// Realistic In-Memory JSONL Document Ingestion, Parsing, & Hash/KV Store Workload (~40 MB heap).
// Reads real JSONL records (agy_raw.jsonl / heldout_loghub), builds a multi-bucket KV document store
// with parsed fields, string slices, timestamps, inverted tag indices, and runs mixed read/update queries.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

struct DocRecord {
    uint64_t doc_id;
    uint64_t ts_ns;
    uint32_t user_id;
    uint32_t flags;
    double   score;
    std::string key;
    std::string role;
    std::string payload;
    std::vector<uint32_t> tag_hashes;
};

static uint32_t fnv1a(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

int main(int argc, char **argv) {
    const char *in_path = (argc > 1) ? argv[1] : "/home/matt/compression/data/agy_raw.jsonl";
    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        fprintf(stderr, "Cannot open %s\n", in_path);
        return 1;
    }
    std::vector<std::string> raw_lines;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.size() >= 16) raw_lines.push_back(line);
    }
    if (raw_lines.empty()) {
        fprintf(stderr, "Empty input\n");
        return 1;
    }

    // Build ~40 MB in-memory KV store of parsed JSON/log records
    constexpr size_t N_DOCS = 65536;
    std::vector<DocRecord> store;
    store.reserve(N_DOCS);
    std::unordered_map<std::string, uint32_t> kv_index;
    kv_index.reserve(N_DOCS * 2);
    std::unordered_map<uint32_t, std::vector<uint32_t>> tag_index;

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_rng = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    char kbuf[64];
    for (size_t i = 0; i < N_DOCS; i++) {
        const std::string &src = raw_lines[i % raw_lines.size()];
        DocRecord r;
        r.doc_id = 1000000ULL + i;
        r.ts_ns = 1764500000000000000ULL + i * 150000ULL + (next_rng() & 0xFFFF);
        r.user_id = (uint32_t)(next_rng() % 8192);
        r.flags = (uint32_t)(next_rng() & 0xFF);
        r.score = (double)(next_rng() % 10000) / 100.0;
        snprintf(kbuf, sizeof(kbuf), "doc:%08zu:u%u", i, r.user_id);
        r.key = kbuf;
        r.role = (i % 3 == 0) ? "assistant" : ((i % 3 == 1) ? "user" : "tool");
        size_t take = src.size() > 384 ? 384 : src.size();
        size_t off = (src.size() > take) ? (i * 17) % (src.size() - take) : 0;
        r.payload.assign(src.data() + off, take);

        // Extract JSON-like tokens & index tags
        size_t p = 0;
        while (p < r.payload.size() && r.tag_hashes.size() < 6) {
            size_t q = r.payload.find('"', p);
            if (q == std::string::npos) break;
            size_t q2 = r.payload.find('"', q + 1);
            if (q2 == std::string::npos) break;
            if (q2 > q + 1 && q2 - q <= 32) {
                uint32_t th = fnv1a(r.payload.data() + q + 1, q2 - q - 1) & 4095u;
                r.tag_hashes.push_back(th);
                tag_index[th].push_back((uint32_t)i);
            }
            p = q2 + 1;
        }
        kv_index.emplace(r.key, (uint32_t)i);
        store.push_back(std::move(r));
    }

    // ROI: Mixed Zipf-like KV lookups, JSON field scans, updates, & inverted-index joins
    uint64_t acc = 0;
    constexpr size_t N_QUERIES = 300000;
    for (size_t q = 0; q < N_QUERIES; q++) {
        uint64_t r = next_rng();
        size_t idx = (size_t)(r % N_DOCS);
        const DocRecord &target = store[idx];
        auto it = kv_index.find(target.key);
        if (it != kv_index.end()) {
            DocRecord &doc = store[it->second];
            acc += fnv1a(doc.payload.data(), doc.payload.size());
            acc += doc.ts_ns;
            if ((q & 7) == 0) {
                // In-place update (dirty cache lines!)
                doc.flags ^= (uint32_t)(q & 0xF);
                doc.score += 0.25;
                if (!doc.payload.empty()) {
                    doc.payload[q % doc.payload.size()] = (char)('a' + (q % 26));
                }
            }
            if ((q & 15) == 0 && !doc.tag_hashes.empty()) {
                uint32_t th = doc.tag_hashes[0];
                const auto &plist = tag_index[th];
                size_t scan = plist.size() > 16 ? 16 : plist.size();
                for (size_t j = 0; j < scan; j++) {
                    acc += store[plist[j]].user_id;
                }
            }
        }
    }
    printf("JSON_KV_DONE docs=%zu acc=%llu\n", store.size(), (unsigned long long)acc);
    return 0;
}
