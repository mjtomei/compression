// rpc_protobuf_lpm_large.cpp
// Large-Footprint Microservice Workload: 2.2M LPM Radix-Trie (~280 MB) + 1M Protobuf Wire Msgs (~280 MB) + Outbound Ring (~64 MB)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static inline size_t encode_varint(uint64_t v, uint8_t *out) {
    size_t n = 0;
    while (v >= 0x80) { out[n++] = (uint8_t)((v & 0x7F) | 0x80); v >>= 7; }
    out[n++] = (uint8_t)v;
    return n;
}
static inline uint64_t decode_varint(const uint8_t *in, size_t &pos, size_t lim) {
    uint64_t res = 0; int sh = 0;
    while (pos < lim) {
        uint8_t b = in[pos++];
        res |= (uint64_t)(b & 0x7F) << sh;
        if (!(b & 0x80)) break;
        sh += 7;
    }
    return res;
}

struct alignas(64) TrieNode {
    uint32_t child[16];
    uint32_t next_hop;
    uint32_t flags;
    uint64_t pkt_bytes;
    uint64_t pkt_cnt;
    uint32_t pad[10];
};

int main() {
    uint64_t rng = 0xCAFEBABE12345678ULL;
    auto nrng = [&]() -> uint64_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    // 1. Build ~280 MB LPM routing trie (2.2M nodes x 128B)
    constexpr size_t MAX_NODES = 2200000;
    std::vector<TrieNode> trie(1);
    trie.reserve(MAX_NODES);
    memset(&trie[0], 0, sizeof(TrieNode));
    for (int p = 0; p < 1200000; p++) {
        uint32_t ip = (uint32_t)nrng();
        int prefix_nibbles = 4 + (int)(nrng() % 4); // /16 to /28
        uint32_t cur = 0;
        for (int lv = 0; lv < prefix_nibbles; lv++) {
            int nib = (ip >> (28 - lv * 4)) & 0xF;
            if (trie[cur].child[nib] == 0) {
                if (trie.size() >= MAX_NODES) break;
                uint32_t nn = (uint32_t)trie.size();
                trie.push_back({});
                memset(&trie.back(), 0, sizeof(TrieNode));
                trie[cur].child[nib] = nn;
            }
            cur = trie[cur].child[nib];
        }
        trie[cur].next_hop = 0x0A000000u | (uint32_t)(p & 0xFFFFF);
        trie[cur].flags = 1u;
    }

    // 2. Build 1,000,000 Protobuf-encoded RPC wire packets (~256 MB flat slab + offsets!)
    static const char *svcs[8] = {"auth.v2", "billing.v1", "search.rag", "kv.store",
                                  "ml.infer", "telemetry", "edge.proxy", "catalog.v3"};
    static const char *meths[8] = {"GetItem", "BatchQuery", "PutMetric", "VerifyToken",
                                   "StreamEmbed", "CommitTx", "RouteLookup", "HealthCheck"};
    constexpr size_t N_MSGS = 1000000;
    constexpr size_t MSG_STRIDE = 256;
    std::vector<uint8_t> wire_slab(N_MSGS * MSG_STRIDE);
    std::vector<uint16_t> wire_len(N_MSGS);
    for (size_t i = 0; i < N_MSGS; i++) {
        uint8_t *tmp = &wire_slab[i * MSG_STRIDE];
        size_t pos = 0;
        tmp[pos++] = (1 << 3) | 0; pos += encode_varint(1000000000ULL + i * 7, tmp + pos);
        tmp[pos++] = (2 << 3) | 0; pos += encode_varint(1764500000000000ULL + i * 250, tmp + pos);
        tmp[pos++] = (3 << 3) | 5; uint32_t sip = (uint32_t)nrng(); memcpy(tmp + pos, &sip, 4); pos += 4;
        tmp[pos++] = (4 << 3) | 5; uint32_t dip = (uint32_t)nrng(); memcpy(tmp + pos, &dip, 4); pos += 4;
        const char *sv = svcs[i & 7]; size_t svl = strlen(sv);
        tmp[pos++] = (5 << 3) | 2; pos += encode_varint(svl, tmp + pos); memcpy(tmp + pos, sv, svl); pos += svl;
        const char *mt = meths[(i >> 3) & 7]; size_t mtl = strlen(mt);
        tmp[pos++] = (6 << 3) | 2; pos += encode_varint(mtl, tmp + pos); memcpy(tmp + pos, mt, mtl); pos += mtl;
        tmp[pos++] = (7 << 3) | 2;
        uint8_t mbuf[200]; size_t mpos = 0;
        for (int k = 0; k < 64 && mpos < 180; k++) mpos += encode_varint((nrng() & 0x7FF) + k * 4, mbuf + mpos);
        pos += encode_varint(mpos, tmp + pos);
        memcpy(tmp + pos, mbuf, mpos); pos += mpos;
        wire_len[i] = (uint16_t)pos;
    }

    // 3. Outbound 64 MB response slab (real writeback churn!)
    constexpr size_t OUT_SLOTS = 262144;
    std::vector<uint8_t> out_slab(OUT_SLOTS * MSG_STRIDE, 0x20);
    fprintf(stderr, "RPC_PROTOBUF_LPM_LARGE ready: nodes=%zu (%.1f MB) + wire=%.1f MB + out=%.1f MB\n",
            trie.size(), (double)(trie.size() * sizeof(TrieNode)) / 1e6,
            (double)wire_slab.size() / 1e6, (double)out_slab.size() / 1e6);

    uint64_t checksum = 0;
    for (int iter = 0; iter < 8000000; iter++) {
        size_t idx = (size_t)(nrng() % N_MSGS);
        const uint8_t *msg = &wire_slab[idx * MSG_STRIDE];
        size_t pos = 0, lim = wire_len[idx];
        uint64_t tid = 0, ts = 0; uint32_t dip = 0;
        while (pos < lim) {
            uint64_t tag = decode_varint(msg, pos, lim);
            uint32_t fn = (uint32_t)(tag >> 3), wt = (uint32_t)(tag & 7);
            if (wt == 0) {
                uint64_t v = decode_varint(msg, pos, lim);
                if (fn == 1) tid = v; else if (fn == 2) ts = v;
            } else if (wt == 5 && pos + 4 <= lim) {
                uint32_t v; memcpy(&v, msg + pos, 4); pos += 4;
                if (fn == 4) dip = v;
            } else if (wt == 2) {
                uint64_t ln = decode_varint(msg, pos, lim);
                if (pos + ln > lim) break;
                if (fn == 7) {
                    size_t mp = pos, mlim = pos + (size_t)ln;
                    while (mp < mlim) checksum += decode_varint(msg, mp, mlim);
                }
                pos += (size_t)ln;
            } else break;
        }
        uint32_t cur = 0, best_hop = 0;
        for (int lv = 0; lv < 8; lv++) {
            if (trie[cur].flags) best_hop = trie[cur].next_hop;
            int nib = (dip >> (28 - lv * 4)) & 0xF;
            uint32_t nxt = trie[cur].child[nib];
            if (!nxt) break;
            cur = nxt;
        }
        trie[cur].pkt_cnt++;
        trie[cur].pkt_bytes += lim;
        // Re-serialize response into outbound ring slab (dirty writes!)
        uint8_t *ob = &out_slab[((size_t)iter % OUT_SLOTS) * MSG_STRIDE];
        size_t op = 0;
        ob[op++] = (1 << 3) | 0; op += encode_varint(tid, ob + op);
        ob[op++] = (2 << 3) | 0; op += encode_varint(ts + (uint64_t)iter, ob + op);
        ob[op++] = (3 << 3) | 5; memcpy(ob + op, &best_hop, 4); op += 4;
        if (lim > op) memcpy(ob + op, msg + op, lim - op);
        checksum += tid ^ ts ^ best_hop;
    }
    printf("RPC_PROTOBUF_LPM_LARGE_DONE checksum=%llu\n", (unsigned long long)checksum);
    return 0;
}
