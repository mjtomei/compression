// rpc_protobuf_lpm.cpp
// Realistic Datacenter Microservice Workload: Protobuf Varint Serialization/Deserialization
// + IPv4/IPv6 Longest-Prefix-Match (LPM) Multi-bit Radix Trie Packet Router (~45 MB working set!).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Protobuf-compatible varint encoder/decoder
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

// 4-bit stride (16-way) LPM Radix Trie node (128 bytes aligned)
struct alignas(64) TrieNode {
    uint32_t child[16];
    uint32_t next_hop;
    uint32_t flags;
    uint64_t pkt_bytes;
    uint64_t pkt_cnt;
    uint32_t pad[10];
};

struct RpcEnvelope {
    uint64_t trace_id;
    uint64_t ts_us;
    uint32_t src_ip;
    uint32_t dst_ip;
    uint32_t status_code;
    uint32_t latency_us;
    char service[24];
    char method[24];
    uint8_t payload[192];
    uint32_t payload_len;
};

int main() {
    uint64_t rng = 0xCAFEBABE12345678ULL;
    auto nrng = [&]() -> uint64_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    // 1. Build ~30 MB LPM routing trie (240K nodes, 128B each)
    std::vector<TrieNode> trie(1);
    trie.reserve(260000);
    memset(&trie[0], 0, sizeof(TrieNode));
    for (int p = 0; p < 120000; p++) {
        uint32_t ip = (uint32_t)nrng();
        int prefix_nibbles = 3 + (int)(nrng() % 5); // /12 to /28
        uint32_t cur = 0;
        for (int lv = 0; lv < prefix_nibbles; lv++) {
            int nib = (ip >> (28 - lv * 4)) & 0xF;
            if (trie[cur].child[nib] == 0) {
                if (trie.size() >= 250000) break;
                uint32_t nn = (uint32_t)trie.size();
                trie.push_back({});
                memset(&trie.back(), 0, sizeof(TrieNode));
                trie[cur].child[nib] = nn;
            }
            cur = trie[cur].child[nib];
        }
        trie[cur].next_hop = 0x0A000000u | (uint32_t)(p & 0xFFFF);
        trie[cur].flags = 1u;
    }

    // 2. Build 65,536 Protobuf-encoded RPC packets (~18 MB wire buffer)
    static const char *svcs[8] = {"auth.v2", "billing.v1", "search.rag", "kv.store",
                                  "ml.infer", "telemetry", "edge.proxy", "catalog.v3"};
    static const char *meths[8] = {"GetItem", "BatchQuery", "PutMetric", "VerifyToken",
                                   "StreamEmbed", "CommitTx", "RouteLookup", "HealthCheck"};
    std::vector<std::vector<uint8_t>> wire_msgs(65536);
    uint8_t tmp[512];
    for (size_t i = 0; i < wire_msgs.size(); i++) {
        size_t pos = 0;
        // Field 1: trace_id (varint)
        tmp[pos++] = (1 << 3) | 0; pos += encode_varint(1000000000ULL + i * 7, tmp + pos);
        // Field 2: ts_us
        tmp[pos++] = (2 << 3) | 0; pos += encode_varint(1764500000000000ULL + i * 250, tmp + pos);
        // Field 3: src_ip, Field 4: dst_ip
        tmp[pos++] = (3 << 3) | 5; uint32_t sip = (uint32_t)nrng(); memcpy(tmp + pos, &sip, 4); pos += 4;
        tmp[pos++] = (4 << 3) | 5; uint32_t dip = (uint32_t)nrng(); memcpy(tmp + pos, &dip, 4); pos += 4;
        // Field 5: service string
        const char *sv = svcs[i & 7]; size_t svl = strlen(sv);
        tmp[pos++] = (5 << 3) | 2; pos += encode_varint(svl, tmp + pos); memcpy(tmp + pos, sv, svl); pos += svl;
        // Field 6: method string
        const char *mt = meths[(i >> 3) & 7]; size_t mtl = strlen(mt);
        tmp[pos++] = (6 << 3) | 2; pos += encode_varint(mtl, tmp + pos); memcpy(tmp + pos, mt, mtl); pos += mtl;
        // Field 7: repeated int32 metrics (varint packed!)
        tmp[pos++] = (7 << 3) | 2;
        uint8_t mbuf[256]; size_t mpos = 0;
        for (int k = 0; k < 48; k++) mpos += encode_varint((nrng() & 0x3FF) + k * 4, mbuf + mpos);
        pos += encode_varint(mpos, tmp + pos);
        memcpy(tmp + pos, mbuf, mpos); pos += mpos;
        wire_msgs[i].assign(tmp, tmp + pos);
    }

    // ROI: Deserialize protobuf RPCs, perform LPM radix-trie routing lookups, update counters, re-encode!
    uint64_t checksum = 0;
    std::vector<uint8_t> re_enc(512);
    for (int iter = 0; iter < 500000; iter++) {
        size_t idx = (size_t)(nrng() % wire_msgs.size());
        const auto &msg = wire_msgs[idx];
        size_t pos = 0, lim = msg.size();
        uint64_t tid = 0, ts = 0; uint32_t dip = 0;
        while (pos < lim) {
            uint64_t tag = decode_varint(msg.data(), pos, lim);
            uint32_t fn = (uint32_t)(tag >> 3), wt = (uint32_t)(tag & 7);
            if (wt == 0) {
                uint64_t v = decode_varint(msg.data(), pos, lim);
                if (fn == 1) tid = v; else if (fn == 2) ts = v;
            } else if (wt == 5 && pos + 4 <= lim) {
                uint32_t v; memcpy(&v, msg.data() + pos, 4); pos += 4;
                if (fn == 4) dip = v;
            } else if (wt == 2) {
                uint64_t ln = decode_varint(msg.data(), pos, lim);
                if (pos + ln > lim) break;
                if (fn == 7) {
                    size_t mp = pos, mlim = pos + (size_t)ln;
                    while (mp < mlim) checksum += decode_varint(msg.data(), mp, mlim);
                }
                pos += (size_t)ln;
            } else break;
        }
        // LPM lookup in 30 MB radix trie + counter update (dirty cache line!)
        uint32_t cur = 0, best_hop = 0;
        for (int lv = 0; lv < 8; lv++) {
            if (trie[cur].flags) best_hop = trie[cur].next_hop;
            int nib = (dip >> (28 - lv * 4)) & 0xF;
            uint32_t nxt = trie[cur].child[nib];
            if (!nxt) break;
            cur = nxt;
        }
        trie[cur].pkt_cnt++;
        trie[cur].pkt_bytes += msg.size();
        checksum += tid ^ ts ^ best_hop;
    }
    printf("RPC_PROTOBUF_LPM_DONE nodes=%zu msgs=%zu checksum=%llu\n",
           trie.size(), wire_msgs.size(), (unsigned long long)checksum);
    return 0;
}
