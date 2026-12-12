// =============================================================================
// hbm_dram_cache_3wall_dualmode_sim.cpp — 3-Wall Hardware Roofline
// (Latency + HBM Tag+Data BW + Full-Duplex Backing BW) + 9-Bit PSEL + Fair
// 4K-Entry WayPred for End-to-End True-Tag v2 Dual-Mode Chunk Set-Dueling
//
// Exports TWO clean C entry points sharing the exact same JEDEC HBM3E + Full-Duplex
// BackingTier + 64-Core SimpleO3 + Zero-Snowball `issue_dram_serial_after`:
//   1. `run_hbm_truetag_v2_standalone` (Part A reference)
//   2. `run_hbm_3wall_dualmode`        (3-Wall Roofline + 9-bit PSEL + 4K WayPred)
// =============================================================================

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <unordered_set>
#include <vector>

namespace {

static constexpr int N_PC = 32;
static constexpr int BANKS_PER_PC = 32;
static constexpr int N_CHUNKS = 32;
static constexpr double HBM_T_REFI = 3120.0;
static constexpr double HBM_T_RFC  = 360.0;

static constexpr uint8_t WAY_UNCOMP = 0;
static constexpr uint8_t WAY_COMP   = 1;
static constexpr uint8_t WAY_ZERO   = 2;

static constexpr uint8_t MODE_1W64 = 0;
static constexpr uint8_t MODE_Q4   = 1;

static inline int popcnt8(uint8_t m) {
    return __builtin_popcount(static_cast<unsigned int>(m));
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double u01(uint64_t x) {
    return (splitmix64(x) >> 11) * (1.0 / 9007199254740992.0);
}

// =============================================================================
// On-Controller 16 KB/PC Write-Back 512B Decoded-Block Cache (DBC) SRAM
// =============================================================================
struct TinyDbcEntry {
    uint64_t blk_id = 0;
    uint8_t  valid = 0;
    uint32_t lru = 0;
};

struct TinyDbc {
    int n_sets = 0;
    int ways = 4;
    uint32_t clock = 1;
    std::vector<TinyDbcEntry> entries;

    void init(int kb_per_pc) {
        int n_ent = (kb_per_pc > 0) ? ((kb_per_pc * 1024) / 512) : 0;
        if (n_ent <= 0) { n_sets = 0; entries.clear(); return; }
        ways = std::min(4, n_ent);
        n_sets = std::max(1, n_ent / ways);
        entries.assign(static_cast<size_t>(n_sets) * ways, TinyDbcEntry{});
        clock = 1;
    }

    inline size_t set_base(uint64_t blk_id) const {
        uint64_t idx = (((blk_id >> 8) ^ (blk_id >> 17)) << 3) | (blk_id & 7ULL);
        return static_cast<size_t>(idx % static_cast<uint64_t>(n_sets)) * ways;
    }

    bool enabled() const { return n_sets > 0; }

    bool lookup(uint64_t blk_id) {
        if (n_sets == 0) return false;
        size_t base = set_base(blk_id);
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].blk_id == blk_id) {
                entries[base + w].lru = ++clock;
                return true;
            }
        }
        return false;
    }

    void insert(uint64_t blk_id) {
        if (n_sets == 0) return;
        size_t base = set_base(blk_id);
        int victim = 0;
        uint32_t best_lru = UINT32_MAX;
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].blk_id == blk_id) {
                entries[base + w].lru = ++clock;
                return;
            }
            if (!entries[base + w].valid) { victim = w; break; }
            if (entries[base + w].lru < best_lru) { best_lru = entries[base + w].lru; victim = w; }
        }
        entries[base + victim].valid = 1;
        entries[base + victim].blk_id = blk_id;
        entries[base + victim].lru = ++clock;
    }

    void invalidate_page(uint64_t page_id) {
        if (n_sets == 0) return;
        for (uint64_t s = 0; s < 8; ++s) {
            uint64_t blk_id = (page_id << 3) | s;
            size_t base = set_base(blk_id);
            for (int w = 0; w < ways; ++w) {
                if (entries[base + w].valid && entries[base + w].blk_id == blk_id) {
                    entries[base + w].valid = 0;
                }
            }
        }
    }
};

// =============================================================================
// Real Finite 4-Way LRU On-Chip SRAM Metadata/Tag Cache (MTC) Indexed by 4KB Page
// =============================================================================
struct FiniteMtcEntry {
    uint64_t page_id = 0;
    uint8_t  valid = 0;
    uint32_t lru = 0;
};

struct FiniteMtc {
    int n_sets = 0;
    int ways = 4;
    int total_entries = 0;
    uint32_t clock = 1;
    std::vector<FiniteMtcEntry> entries;

    void init(int num_entries) {
        if (num_entries <= 0) {
            n_sets = 0;
            total_entries = 0;
            entries.clear();
            return;
        }
        ways = 4;
        n_sets = std::max(1, (num_entries + ways - 1) / ways);
        total_entries = n_sets * ways;
        entries.assign(static_cast<size_t>(total_entries), FiniteMtcEntry{});
        clock = 1;
    }

    inline size_t set_base(uint64_t page_id) const {
        uint64_t idx = splitmix64(page_id ^ 0x3141592653589793ULL);
        return static_cast<size_t>(idx % static_cast<uint64_t>(n_sets)) * ways;
    }

    bool enabled() const { return n_sets > 0; }

    bool lookup(uint64_t page_id) {
        if (n_sets == 0) return false;
        size_t base = set_base(page_id);
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].page_id == page_id) {
                entries[base + w].lru = ++clock;
                return true;
            }
        }
        return false;
    }

    void insert(uint64_t page_id) {
        if (n_sets == 0) return;
        size_t base = set_base(page_id);
        int victim = 0;
        uint32_t best_lru = UINT32_MAX;
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].page_id == page_id) {
                entries[base + w].lru = ++clock;
                return;
            }
            if (!entries[base + w].valid) { victim = w; break; }
            if (entries[base + w].lru < best_lru) { best_lru = entries[base + w].lru; victim = w; }
        }
        entries[base + victim].valid = 1;
        entries[base + victim].page_id = page_id;
        entries[base + victim].lru = ++clock;
    }

    void invalidate(uint64_t page_id) {
        if (n_sets == 0) return;
        size_t base = set_base(page_id);
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].page_id == page_id) {
                entries[base + w].valid = 0;
            }
        }
    }
};

// =============================================================================
// Parameterized Direct-Mapped Way Predictor (e.g., 4K-entry = 8x MTC density,
// or 16K-entry; each 2-byte entry holds: 1b valid + 9b partial tag + 6b way_idx)
// =============================================================================
struct WayPred16K {
    bool en = false;
    size_t n_ent = 0;
    size_t mask = 0;
    std::vector<uint16_t> tbl; // bit15=valid, bits[14:6]=9-bit tag, bits[5:0]=way_idx

    void init(bool enable, size_t entries = 16384) {
        if (!enable || entries == 0) {
            en = false;
            n_ent = 0;
            mask = 0;
            tbl.clear();
            return;
        }
        size_t p2 = 1;
        while (p2 < entries) p2 <<= 1;
        en = true;
        n_ent = p2;
        mask = p2 - 1;
        tbl.assign(n_ent, 0);
    }

    inline size_t idx_of(uint64_t page_id) const {
        return static_cast<size_t>(splitmix64(page_id ^ 0xCAFEBABE12345678ULL) & mask);
    }

    inline uint16_t ptag_of(uint64_t page_id) const {
        return static_cast<uint16_t>((page_id ^ (page_id >> 14)) & 0x1FFULL);
    }

    bool predict_match(uint64_t page_id, int actual_way_idx) const {
        if (!en || actual_way_idx < 0 || actual_way_idx >= 64) return false;
        uint16_t e = tbl[idx_of(page_id)];
        if ((e & 0x8000u) == 0) return false;
        uint16_t pt = (e >> 6) & 0x1FFu;
        int w = static_cast<int>(e & 0x3Fu);
        return (pt == ptag_of(page_id)) && (w == actual_way_idx);
    }

    void update(uint64_t page_id, int way_idx) {
        if (!en || way_idx < 0 || way_idx >= 64) return;
        tbl[idx_of(page_id)] = static_cast<uint16_t>(0x8000u | (ptag_of(page_id) << 6) | (way_idx & 0x3F));
    }

    void invalidate(uint64_t page_id) {
        if (!en) return;
        size_t i = idx_of(page_id);
        uint16_t e = tbl[i];
        if ((e & 0x8000u) && (((e >> 6) & 0x1FFu) == ptag_of(page_id))) {
            tbl[i] = 0;
        }
    }
};

// =============================================================================
// Realistic 64K-Entry 2-Bit Counting Miss-Bypass Filter (16 KB SRAM / Stack)
// =============================================================================
struct CountingMissFilter {
    static constexpr size_t N_ENTRIES = 65536;
    std::array<uint8_t, N_ENTRIES> cnt{};
    uint64_t ops = 0;

    void reset() {
        cnt.fill(0);
        ops = 0;
    }

    bool check_and_update(uint64_t key, int k_prom) {
        if (k_prom <= 1) return true;
        if ((++ops & 0x1FFFFULL) == 0) {
            for (auto &v : cnt) v >>= 1;
        }
        size_t idx = static_cast<size_t>(splitmix64(key ^ 0x55AA55AA12345678ULL) & (N_ENTRIES - 1));
        int next_c = static_cast<int>(cnt[idx]) + 1;
        if (next_c >= k_prom) {
            cnt[idx] = 0;
            return true;
        }
        cnt[idx] = static_cast<uint8_t>(std::min(3, next_c));
        return false;
    }
};

// =============================================================================
// ISO-BYTE HBM DRAM-Cache Set (Supports 1-Way, 8-Way, and 64-Tag Q4!)
// =============================================================================
struct CacheWay {
    uint64_t tag = 0;
    uint32_t lru = 0;
    uint16_t phys_bytes = 0;
    uint8_t  valid = 0;
    uint8_t  state = WAY_UNCOMP;
    uint8_t  valid_mask = 0;
    uint8_t  dirty_mask = 0;
    uint8_t  incomp_bypass = 0;
    uint8_t  sub_bursts[8] = {16, 16, 16, 16, 16, 16, 16, 16};
};

struct CacheSet {
    int max_phys_bytes = 32768;
    int used_phys_bytes = 0;
    int valid_cnt = 0;
    int max_tags = 64;
    uint8_t duel_role = 0;
    std::vector<CacheWay> ways;

    void init(int phys_bytes_budget, int tags, uint8_t role) {
        max_phys_bytes = phys_bytes_budget;
        max_tags = tags;
        duel_role = role;
        used_phys_bytes = 0;
        valid_cnt = 0;
        ways.assign(max_tags, CacheWay{});
    }

    // MANDATORY 100% STALE CACHE PRE-FILL (unreachable 0xDEAD00000000ULL | id)
    void prefill_stale(int set_idx, int frame_bytes) {
        int rem = max_phys_bytes;
        int i = 0;
        while (rem > 0 && i < max_tags) {
            int chunk = std::min(frame_bytes, rem);
            CacheWay &w = ways[i];
            w.valid = 1;
            w.tag = 0xDEAD00000000ULL | (static_cast<uint64_t>(set_idx) << 8) | static_cast<uint64_t>(i);
            w.lru = 1;
            w.state = WAY_UNCOMP;
            w.phys_bytes = static_cast<uint16_t>(chunk);
            w.valid_mask = 0xFFu;
            w.dirty_mask = 0;
            w.incomp_bypass = 1;
            used_phys_bytes += chunk;
            valid_cnt++;
            rem -= chunk;
            i++;
        }
    }

    int find(uint64_t tag) const {
        for (int i = 0; i < max_tags; ++i) {
            if (ways[i].valid && ways[i].tag == tag) return i;
        }
        return -1;
    }

    int find_free_slot() const {
        for (int i = 0; i < max_tags; ++i) {
            if (!ways[i].valid) return i;
        }
        return -1;
    }

    int find_lru_compressible_uncomp(int exclude_idx = -1) const {
        int best = -1;
        uint32_t best_lru = UINT32_MAX;
        for (int i = 0; i < max_tags; ++i) {
            if (i == exclude_idx) continue;
            const auto &w = ways[i];
            if (w.valid && w.state == WAY_UNCOMP && !w.incomp_bypass && w.valid_mask != 0) {
                if (w.lru < best_lru) { best_lru = w.lru; best = i; }
            }
        }
        return best;
    }

    int find_lru_valid(int exclude_idx = -1) const {
        int best = -1;
        uint32_t best_lru = UINT32_MAX;
        for (int i = 0; i < max_tags; ++i) {
            if (i == exclude_idx) continue;
            if (ways[i].valid && ways[i].lru < best_lru) {
                best_lru = ways[i].lru;
                best = i;
            }
        }
        return best;
    }
};

// Direct-mapped 1-way 64B slot & ChunkState for Part B Dual-Mode
struct Slot1W64 {
    uint64_t line_id = 0;
    uint8_t  valid = 0;
    uint8_t  dirty = 0;
    uint8_t  inner_role = 0;
};

struct ChunkState {
    int id = 0;
    int phys_bytes = 32768;
    int q4_usable_bytes = 31232;
    uint8_t mode = MODE_1W64;
    uint8_t locked = 0;

    int n_1w_slots = 512;
    std::vector<Slot1W64> slots_1w;

    int n_q4_sets = 1;
    int q4_set_phys_bytes = 31232;
    int q4_max_tags = 64;
    std::vector<CacheSet> sets_q4;

    void configure(int cid, int bytes_per_chunk, double q4_tag_deduct_frac, uint8_t init_mode, uint8_t is_locked, bool stale_prefill) {
        id = cid;
        phys_bytes = bytes_per_chunk;
        double ded = (q4_tag_deduct_frac > 0.0 && q4_tag_deduct_frac < 0.50) ? q4_tag_deduct_frac : 0.0;
        q4_usable_bytes = std::max(4096, static_cast<int>((static_cast<int64_t>(std::llround(static_cast<double>(phys_bytes) * (1.0 - ded))) / 512LL) * 512LL));
        mode = init_mode;
        locked = is_locked;
        n_1w_slots = std::max(64, phys_bytes / 64);

        if (q4_usable_bytes < 49152) {
            n_q4_sets = 1;
            q4_set_phys_bytes = q4_usable_bytes;
        } else {
            n_q4_sets = std::max(1, static_cast<int>(std::llround(static_cast<double>(q4_usable_bytes) / 32768.0)));
            q4_set_phys_bytes = std::max(4096, ((q4_usable_bytes / n_q4_sets) / 512) * 512);
        }
        q4_max_tags = 64;
        reinit_mode(init_mode, stale_prefill);
    }

    void reinit_mode(uint8_t new_mode, bool stale_prefill) {
        mode = new_mode;
        if (mode == MODE_1W64) {
            sets_q4.clear();
            slots_1w.assign(n_1w_slots, Slot1W64{});
            int n_each = std::min(128, std::max(2, n_1w_slots / 32));
            int stride = std::max(2, n_1w_slots / n_each);
            for (int i = 0; i < n_each; ++i) {
                int s1 = (i * stride) % n_1w_slots;
                int s2 = (s1 + 1) % n_1w_slots;
                slots_1w[s1].inner_role = 1;
                slots_1w[s2].inner_role = 2;
            }
            if (stale_prefill) {
                for (int i = 0; i < n_1w_slots; ++i) {
                    slots_1w[i].valid = 1;
                    slots_1w[i].dirty = 0;
                    slots_1w[i].line_id = 0xDEAD00000000ULL | (static_cast<uint64_t>(id) << 20) | static_cast<uint64_t>(i);
                }
            }
        } else {
            slots_1w.clear();
            sets_q4.resize(n_q4_sets);
            for (int s = 0; s < n_q4_sets; ++s) {
                uint8_t r = 0;
                if (n_q4_sets >= 16) {
                    int n_each = std::min(4, std::max(1, n_q4_sets / 32));
                    int stride = std::max(2, n_q4_sets / n_each);
                    for (int i = 0; i < n_each; ++i) {
                        if (s == (i * stride) % n_q4_sets) r = 1;
                        else if (s == ((i * stride) + 1) % n_q4_sets) r = 2;
                    }
                } else {
                    if (s == 0 && (id == 2 || id == 18)) r = 1;
                    else if (s == 0 && (id == 3 || id == 19)) r = 2;
                }
                sets_q4[s].init(q4_set_phys_bytes, q4_max_tags, r);
                if (stale_prefill) {
                    sets_q4[s].prefill_stale(id * 256 + s, 4096);
                    assert(sets_q4[s].used_phys_bytes == sets_q4[s].max_phys_bytes);
                }
            }
        }
    }
};

// =============================================================================
// Ramulator 2.0-Validated 32-Bank/PC Non-HoL JEDEC HBM3E + Zero-Snowball Serial
// =============================================================================
struct BankState {
    int64_t open_row = -1;
    double free_ns = 0.0;
    double ras_done_ns = 0.0;
};

struct PcState {
    std::array<BankState, BANKS_PER_PC> banks;
    double dram_bus_free_ns = 0.0;
    double codec_free_ns = 0.0;
    double ext_bus_free_ns = 0.0;
    double next_ref_ns = HBM_T_REFI;
    double last_act_ns = -100.0;
    double faw_ring[4] = {-100.0, -100.0, -100.0, -100.0};
    int faw_ptr = 0;
    int wr_buf_cnt = 0;
    int wr_buf_bursts = 0;
    TinyDbc tiny_dbc;

    void init(int dbc_512_kb) {
        for (auto &b : banks) { b.open_row = -1; b.free_ns = 0.0; b.ras_done_ns = 0.0; }
        dram_bus_free_ns = codec_free_ns = ext_bus_free_ns = 0.0;
        next_ref_ns = HBM_T_REFI;
        last_act_ns = -100.0;
        for (int i = 0; i < 4; ++i) faw_ring[i] = -100.0;
        faw_ptr = wr_buf_cnt = wr_buf_bursts = 0;
        tiny_dbc.init(dbc_512_kb);
    }

    double issue_dram(double arr_ns, uint64_t phys_addr, int bursts, bool is_wr,
                      uint64_t &row_hits, uint64_t &row_misses, uint64_t &row_conflicts) {
        if (bursts <= 0) return arr_ns;
        if (arr_ns >= next_ref_ns) {
            double k = std::floor((arr_ns - next_ref_ns) / HBM_T_REFI) + 1.0;
            double ref_start = next_ref_ns + (k - 1.0) * HBM_T_REFI;
            double ref_end = std::max(dram_bus_free_ns, ref_start) + HBM_T_RFC;
            if (arr_ns >= ref_start && arr_ns < ref_end) {
                dram_bus_free_ns = std::max(dram_bus_free_ns, ref_end);
                for (auto &b : banks) {
                    b.free_ns = std::max(b.free_ns, ref_end);
                    b.open_row = -1;
                }
            }
            next_ref_ns = ref_start + HBM_T_REFI;
        }

        if (is_wr) {
            wr_buf_cnt++;
            wr_buf_bursts += std::max(1, bursts);
            if (wr_buf_cnt < 26) return arr_ns + 4.0;
            int drain_b = (wr_buf_bursts * 20) / wr_buf_cnt;
            wr_buf_cnt -= 20;
            wr_buf_bursts = std::max(0, wr_buf_bursts - drain_b);
            double bus_start = std::max(arr_ns, dram_bus_free_ns + 4.0);
            double xfer_ns = static_cast<double>(std::max(1, drain_b)) * 1.0;
            dram_bus_free_ns = bus_start + xfer_ns + 4.0;
            return bus_start + xfer_ns;
        }

        int bank = static_cast<int>((phys_addr >> 15) & (BANKS_PER_PC - 1));
        int64_t row = static_cast<int64_t>(phys_addr >> 20);
        BankState &bk = banks[bank];

        double cas_ready = 0.0;
        if (bk.open_row == row) {
            row_hits++;
            cas_ready = std::max(arr_ns, bk.free_ns);
        } else {
            double pre_done = std::max(arr_ns, bk.free_ns);
            if (bk.open_row < 0) row_misses++;
            else { row_conflicts++; pre_done = std::max(pre_done, bk.ras_done_ns) + 12.0; }
            double act_slot = std::max({arr_ns, last_act_ns + 2.0, faw_ring[faw_ptr] + 12.0});
            last_act_ns = act_slot;
            faw_ring[faw_ptr] = act_slot;
            faw_ptr = (faw_ptr + 1) & 3;
            double act_t = std::max(pre_done, act_slot);
            bk.open_row = row;
            bk.ras_done_ns = act_t + 30.0;
            cas_ready = act_t + 12.0;
        }

        double xfer_ns = static_cast<double>(std::max(1, bursts)) * 1.0;
        double dq_slot = std::max(arr_ns, dram_bus_free_ns);
        dram_bus_free_ns = dq_slot + xfer_ns;
        double bus_start = std::max(cas_ready, dq_slot);
        double data_done = bus_start + 15.0 + xfer_ns;
        bk.free_ns = bus_start + std::max(xfer_ns, 2.0);
        bk.ras_done_ns = std::max(bk.ras_done_ns, bus_start + 4.5);
        return data_done;
    }

    // Zero-snowball strictly serial Stage-2 DRAM op after Stage-1 completed at `dep_ready_ns`!
    double issue_dram_serial_after(double arr_ns, double dep_ready_ns, uint64_t phys_addr, int bursts, bool is_wr,
                                   uint64_t &row_hits, uint64_t &row_misses, uint64_t &row_conflicts) {
        if (bursts <= 0) return dep_ready_ns;
        if (is_wr) {
            issue_dram(arr_ns, phys_addr, bursts, true, row_hits, row_misses, row_conflicts);
            return dep_ready_ns + 4.0;
        }
        int bank = static_cast<int>((phys_addr >> 15) & (BANKS_PER_PC - 1));
        int64_t row = static_cast<int64_t>(phys_addr >> 20);
        BankState &bk = banks[bank];

        double bank_lat = 0.0;
        if (bk.open_row == row) bank_lat = 0.0;
        else if (bk.open_row < 0) bank_lat = 12.0;
        else bank_lat = 24.0;

        double dq_before = dram_bus_free_ns;
        double t_at_arr = issue_dram(arr_ns, phys_addr, bursts, false, row_hits, row_misses, row_conflicts);
        double xfer_ns = static_cast<double>(std::max(1, bursts)) * 1.0;
        double extra_q = std::max(0.0, dq_before - dep_ready_ns);
        double serial_done = dep_ready_ns + extra_q + bank_lat + 15.0 + xfer_ns;
        return std::max(t_at_arr, serial_done);
    }
};

struct BackingTier {
    double rd_free_ns = 0.0;
    double wr_free_ns = 0.0;
    double bw_gbs = 64.0;
    double rtt_ns = 300.0;

    double access(double arr_ns, int bytes, bool is_wr) {
        if (bytes <= 0) return arr_ns;
        double xfer_ns = static_cast<double>(bytes) / std::max(1.0, bw_gbs);
        if (is_wr) {
            double slot = std::max(arr_ns, wr_free_ns);
            wr_free_ns = slot + xfer_ns;
            return slot + rtt_ns + xfer_ns;
        }
        double slot = std::max(arr_ns, rd_free_ns);
        rd_free_ns = slot + xfer_ns;
        return slot + rtt_ns + xfer_ns;
    }
};

// =============================================================================
// Ramulator 2.0-Validated 64-Core SimpleO3 Core (512-ROB, 4-wide, 32 MSHRs)
// =============================================================================
struct PendingMem {
    int64_t cyc;
    uint64_t addr;
    uint8_t is_mshr;
    bool operator>(const PendingMem &o) const { return cyc > o.cyc; }
};

struct SimpleO3Core {
    int rob_depth = 512, width = 4, max_mshrs = 32;
    std::vector<uint8_t> ready;
    std::vector<uint64_t> rob_addr;
    int head = 0, tail = 0, load = 0, mshr_used = 0;
    int64_t target_insts = 0, inst_retired = 0, recorded_cyc = 0;
    bool done = false;

    const uint64_t *tr_addr = nullptr;
    const uint8_t  *tr_wr = nullptr;
    const uint16_t *tr_bub = nullptr;
    const uint8_t  *tr_zero = nullptr;
    uint32_t tr_len = 0, tr_pos = 0;
    int32_t cur_bub = 0;
    int64_t cur_ld = -1, cur_st = -1;
    uint8_t cur_st_zero = 0;

    std::array<uint64_t, 16> pf_buf{};
    std::array<int64_t, 16> pf_ready_cyc{};
    int pf_ptr = 0;
    uint64_t last_pf_addr = 0;
    int64_t last_stride = 0;
    int stride_conf = 0;
    std::priority_queue<PendingMem, std::vector<PendingMem>, std::greater<PendingMem>> pending;

    void init(int rob, int w, int mshrs, int64_t tgt,
              const uint64_t *a, const uint8_t *wr, const uint16_t *b, const uint8_t *z, uint32_t len) {
        rob_depth = rob; width = w; max_mshrs = mshrs; target_insts = tgt;
        ready.assign(rob, 0); rob_addr.assign(rob, 0);
        head = tail = load = mshr_used = 0;
        inst_retired = recorded_cyc = 0; done = false;
        tr_addr = a; tr_wr = wr; tr_bub = b; tr_zero = z; tr_len = len; tr_pos = 0;
        pf_buf.fill(0); pf_ready_cyc.fill(0);
        pf_ptr = 0; last_pf_addr = 0; last_stride = 0; stride_conf = 0;
        load_next_record();
    }

    void load_next_record() {
        cur_ld = -1; cur_st = -1; cur_st_zero = 0;
        uint32_t idx = tr_pos++;
        if (tr_pos >= tr_len) tr_pos = 0;
        cur_bub = static_cast<int32_t>(tr_bub[idx]);
        if (tr_wr[idx]) { cur_st = static_cast<int64_t>(tr_addr[idx]); cur_st_zero = tr_zero ? tr_zero[idx] : 0; }
        else { cur_ld = static_cast<int64_t>(tr_addr[idx]); }
    }

    int drain_completions(int64_t clk) {
        int mshrs_freed = 0;
        while (!pending.empty() && pending.top().cyc <= clk) {
            PendingMem pm = pending.top(); pending.pop();
            if (pm.is_mshr && mshr_used > 0) { mshr_used--; mshrs_freed++; }
            int idx = tail;
            for (int k = 0; k < load; ++k) {
                if (!ready[idx] && rob_addr[idx] == pm.addr) ready[idx] = 1;
                if (++idx == rob_depth) idx = 0;
            }
        }
        return mshrs_freed;
    }

    void retire(int64_t clk) {
        int n = 0;
        while (n < width && load > 0 && ready[tail]) {
            if (++tail == rob_depth) tail = 0;
            load--; n++;
            if (++inst_retired >= target_insts && !done) {
                done = true;
                recorded_cyc = std::max<int64_t>(1, clk);
                break;
            }
        }
    }

    inline void insert_rob(uint8_t is_rdy, uint64_t addr) {
        ready[head] = is_rdy;
        rob_addr[head] = addr;
        if (++head == rob_depth) head = 0;
        load++;
    }

    int64_t check_pf_hit(uint64_t ln) const {
        for (int i = 0; i < 16; ++i)
            if (pf_buf[i] == ln && pf_ready_cyc[i] > 0) return pf_ready_cyc[i];
        return -1;
    }

    void record_pf(uint64_t ln, int64_t ready_c) {
        pf_buf[pf_ptr] = ln;
        pf_ready_cyc[pf_ptr] = ready_c;
        pf_ptr = (pf_ptr + 1) & 15;
    }
};

} // namespace

extern "C" {

struct TrueTagV2Output {
    double   agg_ipc;
    double   ipc_per_core;
    double   sim_time_ns;
    double   avg_read_lat_ns;
    double   p99_read_lat_ns;
    double   hbm_read_bw_gbs;
    double   hbm_write_bw_gbs;
    double   hbm_total_phys_bw_gbs;
    double   backing_rd_bw_gbs;
    double   backing_wr_bw_gbs;
    double   backing_total_bw_gbs;
    double   dram_cache_hit_pct;
    double   backing_miss_rate_pct;
    double   backing_bypass_pct;
    double   hot_uncomp_hit_pct;
    double   cold_comp_hit_pct;
    double   tiny_dbc_hit_pct;
    double   eff_resident_bytes_x;
    double   mtc_hit_pct;
    double   waypred_hit_pct;
    double   mean_mlp_live;
    double   final_q4_follower_pct;
    double   mean_q4_follower_pct;
    int32_t  pred_counter_after_p0;
    int32_t  pred_counter_final;
    uint64_t total_accesses;
    uint64_t backing_misses;
    uint64_t codec_ops;
    uint64_t mtc_lookups;
    uint64_t mtc_hits;
    uint32_t mtc_entries;
    uint64_t tag_hbm_rd_bursts;
    uint64_t chunk_switches_p0;
    uint64_t chunk_switches_p1;
    uint64_t chunk_flush_bytes_p1;
    uint64_t cache_total_phys_bytes;
    uint32_t cache_num_sets;
};

// =============================================================================
// PART A: True-Tag v2 Standalone Simulator (9 ISO-total-HBM Architectures)
// =============================================================================
void run_hbm_truetag_v2_standalone(
    const uint64_t *all_addrs,
    const uint8_t  *all_is_wr,
    const uint16_t *all_bubbles,
    const uint8_t  *all_is_zero,
    int n_cores,
    uint32_t seg_len,
    uint32_t active_recs_per_core,
    int64_t expected_insts_per_core,
    int is_64b_baseline,
    int ways_64b,
    int enable_comp,
    int duel_mode,
    int k_hi,
    int tier_mode,
    double ws_oversub_ratio,
    int dbc_512_kb_per_pc,
    int ext_fixed_blk_bytes,
    double fixed_block_ratio_x,
    // True-Tag v2 Controls
    int true_tag_mode,             // 0 = inline ECC (1w_64B bit-exact), 1 = real finite MTC + serial tag
    int mtc_min_entries,           // 0 (floor), 256 (4/core), 512 (8/core)
    int mtc_pct,                   // 0, 2, or 4 (% of HBM 4KB frames)
    int tag_bursts_miss,           // 2 (64B), 4 (Q4 64-way compact hash-tag vector)
    int tag_bursts_hit,            // 2 (64B), 5 (Q4 4B hash-tag + 1B pointer read on match!)
    int tag_same_row,              // 0 = SepRow, 1 = SameRow Unison
    int use_way_pred,              // 1 = 16K-entry (32 KB) direct-mapped Way Predictor for WAY_UNCOMP hot hits
    double tag_cap_overhead_frac,  // 0.0, 0.128, 0.024, 0.040
    // Backing Tier & Codec
    double backing_bw_gbs,
    double backing_rtt_ns,
    int placement_id,
    double ucie_rt_ns,
    double ctrl_extra_ns,
    double codec_dec_ns,
    double codec_bw_scale,
    const uint16_t *cdf_512_bursts,
    uint32_t cdf_512_len,
    uint64_t seed,
    TrueTagV2Output *out
) {
    std::memset(out, 0, sizeof(TrueTagV2Output));
    const double cpu_ghz = 3.0;
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;
    const double codec_gbs_per_pc = 32.0 * std::max(0.25, codec_bw_scale);
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs_per_core));

    std::unordered_set<uint64_t> uniq_64, uniq_512;
    uniq_64.reserve(static_cast<size_t>(n_cores) * 1024);
    uniq_512.reserve(static_cast<size_t>(n_cores) * 512);
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        for (uint32_t i = 0; i < active_len; ++i) {
            uint64_t a = all_addrs[off + i];
            uniq_64.insert(a >> 6);
            uniq_512.insert(a >> 9);
        }
    }
    const uint64_t u_64b  = std::max<uint64_t>(64ULL, static_cast<uint64_t>(uniq_64.size()));
    const uint64_t u_512b = std::max<uint64_t>(64ULL, static_cast<uint64_t>(uniq_512.size()));

    double raw_hbm_bytes = (tier_mode == 1)
                               ? (static_cast<double>(u_512b) * 512.0 * 2.0)
                               : ((static_cast<double>(u_64b) * 64.0) / std::max(0.25, ws_oversub_ratio));
    const double cap_deduct = (tag_cap_overhead_frac > 0.0 && tag_cap_overhead_frac < 0.50) ? tag_cap_overhead_frac : 0.0;
    double target_hbm_bytes = raw_hbm_bytes * (1.0 - cap_deduct);

    const bool is_ext_fixed = (ext_fixed_blk_bytes == 64 || ext_fixed_blk_bytes == 128);
    const bool is_64b_base  = (is_64b_baseline != 0) && !is_ext_fixed;
    const bool use_true_tag = (true_tag_mode != 0);
    const int assoc_64b     = (ways_64b <= 1) ? 1 : 8;
    const bool do_comp      = (enable_comp != 0) && !is_64b_base;
    const bool use_duel     = (duel_mode != 0) && (k_hi >= 2);
    const int ext_blk_b     = is_ext_fixed ? ext_fixed_blk_bytes : 64;
    const int blk_shift     = is_ext_fixed ? ((ext_blk_b == 128) ? 7 : 6) : (is_64b_base ? 6 : 12);
    const int set_phys_bytes = is_ext_fixed ? (8 * ext_blk_b) : (is_64b_base ? (64 * assoc_64b) : 32768);
    const int max_tags      = is_ext_fixed ? 32 : (is_64b_base ? assoc_64b : 64);
    const int stale_frame_b = is_ext_fixed ? ext_blk_b : (is_64b_base ? 64 : 4096);
    const int tb_miss       = std::max(1, tag_bursts_miss);
    const int tb_hit        = std::max(1, tag_bursts_hit);
    const bool same_row_tag = (tag_same_row != 0);

    int n_sets = std::max(1, static_cast<int>(std::llround(target_hbm_bytes / static_cast<double>(set_phys_bytes))));
    if (n_sets > 1) n_sets |= 1;
    const uint64_t actual_total_phys_bytes = static_cast<uint64_t>(n_sets) * static_cast<uint64_t>(set_phys_bytes);

    // Fair Finite 4-Way LRU MTC: max(mtc_min_entries, mtc_pct% of HBM 4K frames)
    FiniteMtc finite_mtc;
    if (use_true_tag && (mtc_min_entries > 0 || mtc_pct > 0)) {
        uint64_t n_4k_frames = std::max<uint64_t>(1ULL, static_cast<uint64_t>(std::llround(raw_hbm_bytes / 4096.0)));
        int pct_ent = static_cast<int>(std::llround(static_cast<double>(n_4k_frames) * static_cast<double>(mtc_pct) / 100.0));
        finite_mtc.init(std::max(mtc_min_entries, pct_ent));
    } else {
        finite_mtc.init(0);
    }

    WayPred16K way_pred;
    way_pred.init(use_true_tag && use_way_pred != 0 && !is_64b_base && !is_ext_fixed);

    std::vector<uint8_t> roles(n_sets, 0);
    if (use_duel && n_sets >= 8) {
        int max_leaders = (is_64b_base || is_ext_fixed) ? 4096 : 32;
        int n_each = std::min(max_leaders, std::max(2, n_sets / 32));
        int stride = std::max(2, n_sets / n_each);
        for (int i = 0; i < n_each; ++i) {
            int s1 = (i * stride) % n_sets;
            int s2 = (s1 + 1) % n_sets;
            roles[s1] = 1;
            roles[s2] = 2;
        }
    }

    std::vector<CacheSet> dc_sets(n_sets);
    for (int s = 0; s < n_sets; ++s) {
        dc_sets[s].init(set_phys_bytes, max_tags, roles[s]);
        dc_sets[s].prefill_stale(s, stale_frame_b);
        assert(dc_sets[s].used_phys_bytes == dc_sets[s].max_phys_bytes);
    }

    std::array<PcState, N_PC> pcs;
    for (int p = 0; p < N_PC; ++p) pcs[p].init(dbc_512_kb_per_pc);

    BackingTier backing;
    backing.bw_gbs = std::max(1.0, backing_bw_gbs);
    backing.rtt_ns = std::max(1.0, backing_rtt_ns);

    CountingMissFilter miss_filter;
    miss_filter.reset();

    int psel = 512;
    auto update_psel = [&](uint8_t role, int backing_64b_units) {
        if (!use_duel || role == 0 || backing_64b_units <= 0) return;
        if (role == 1) psel = std::min(1023, psel + backing_64b_units);
        else           psel = std::max(0,    psel - backing_64b_units);
    };
    auto effective_k_prom = [&](uint8_t role) -> int {
        if (!use_duel) return k_hi;
        if (role == 1) return 1;
        if (role == 2) return k_hi;
        return (psel >= 512) ? k_hi : 1;
    };

    auto sample_512_bursts = [&](uint64_t blk512_id) -> uint8_t {
        uint32_t idx = std::min(cdf_512_len - 1, static_cast<uint32_t>(u01(blk512_id ^ seed ^ 0x987654321ULL) * cdf_512_len));
        return static_cast<uint8_t>(std::max<uint16_t>(1, std::min<uint16_t>(16, cdf_512_bursts[idx])));
    };

    auto sample_fixed_bytes = [&](uint64_t blk_id, uint64_t salt) -> int {
        if (fixed_block_ratio_x <= 1.005) return ext_blk_b;
        double jitter = 0.85 + 0.30 * u01(blk_id ^ salt ^ seed ^ 0xA1B2C3D4ULL);
        double r = 1.0 + std::max(0.0, fixed_block_ratio_x - 1.0) * jitter;
        int cb = static_cast<int>(std::ceil(static_cast<double>(ext_blk_b) / std::max(1.0, r)));
        cb = ((cb + 7) / 8) * 8;
        return std::max(8, std::min(ext_blk_b, cb));
    };

    const int core_shift_in_tag = 26 - blk_shift;
    const uint64_t low_tag_mask = (1ULL << core_shift_in_tag) - 1ULL;
    auto tag_set_idx = [&](uint64_t tag) -> int {
        uint64_t core_tag = tag >> core_shift_in_tag;
        uint64_t h = (tag & low_tag_mask) + core_tag * 2654435761ULL;
        return static_cast<int>(h % static_cast<uint64_t>(n_sets));
    };
    auto blk_pc_idx = [&](uint64_t page_or_blk, uint64_t addr, bool is_uncomp_access) -> int {
        if (is_uncomp_access) return static_cast<int>(((addr >> 6) ^ (addr >> 26)) & (N_PC - 1));
        return static_cast<int>((page_or_blk ^ (page_or_blk >> 5) ^ (page_or_blk >> 14)) & (N_PC - 1));
    };

    uint32_t lru_clock = 10;
    bool timed_phase = false;
    uint64_t tot_acc = 0, tot_rd = 0, tot_wr = 0;
    uint64_t hit_uncomp = 0, hit_comp = 0, hit_zero = 0;
    uint64_t backing_misses = 0, backing_bypasses = 0;
    uint64_t codec_ops = 0, tiny_dbc_lookups = 0, tiny_dbc_hits = 0;
    uint64_t hbm_rd_bursts = 0, hbm_wr_bursts = 0;
    uint64_t backing_rd_bytes = 0, backing_wr_bytes = 0;
    uint64_t row_hits = 0, row_misses = 0, row_conflicts = 0;
    uint64_t mtc_lookups = 0, mtc_hits = 0, tag_hbm_rd_bursts = 0;
    uint64_t wp_lookups = 0, wp_hits = 0;
    std::vector<double> rd_lats;
    rd_lats.reserve(65536);
    uint64_t lat_ctr = 0;

    auto charge_codec = [&](PcState &pc, double arr_ns, double xfer_bytes, bool add_dec_lat) -> double {
        double svc = xfer_bytes / codec_gbs_per_pc;
        if (timed_phase) codec_ops++;
        double slot = std::max(arr_ns, pc.codec_free_ns);
        pc.codec_free_ns = slot + svc;
        return slot + (add_dec_lat ? codec_dec_ns : svc);
    };

    auto compress_one_victim = [&](CacheSet &set, int v_idx, double arr_ns) {
        CacheWay &v = set.ways[v_idx];
        int vpc = blk_pc_idx(v.tag, v.tag << 12, false);
        int valid_secs = popcnt8(v.valid_mask);
        int valid_b = valid_secs * 512;
        int total_comp_bursts = 0;
        uint8_t new_sb[8] = {16, 16, 16, 16, 16, 16, 16, 16};
        for (int s = 0; s < 8; ++s) {
            if (v.valid_mask & (1u << s)) {
                uint8_t cb5 = sample_512_bursts((v.tag << 3) | static_cast<uint64_t>(s));
                new_sb[s] = cb5;
                total_comp_bursts += cb5;
            }
        }
        int comp_b = std::min(valid_b, total_comp_bursts * 32);
        double ratio = static_cast<double>(valid_b) / static_cast<double>(std::max(32, comp_b));

        if (timed_phase) {
            int rd_b = std::max(1, valid_b / 32);
            hbm_rd_bursts += static_cast<uint64_t>(rd_b);
            pcs[vpc].issue_dram(arr_ns + ctrl_extra_ns, v.tag << 12, rd_b, false, row_hits, row_misses, row_conflicts);
            charge_codec(pcs[vpc], arr_ns + ctrl_extra_ns, static_cast<double>(valid_b), false);
        }
        if (ratio < 1.15) {
            v.incomp_bypass = 1;
        } else {
            int old_b = v.phys_bytes;
            v.phys_bytes = static_cast<uint16_t>(comp_b);
            for (int s = 0; s < 8; ++s) v.sub_bursts[s] = new_sb[s];
            v.state = WAY_COMP;
            set.used_phys_bytes -= (old_b - comp_b);
            if (way_pred.en) way_pred.invalidate(v.tag);
            if (timed_phase) {
                int wr_b = std::max(1, comp_b / 32);
                hbm_wr_bursts += static_cast<uint64_t>(wr_b);
                pcs[vpc].issue_dram(arr_ns + ctrl_extra_ns, v.tag << 12, wr_b, true, row_hits, row_misses, row_conflicts);
            }
        }
    };

    auto make_room = [&](CacheSet &set, int need_bytes, bool need_tag, int exclude_idx, double arr_ns) {
        int guard = 0;
        while (((set.max_phys_bytes - set.used_phys_bytes) < need_bytes ||
                (need_tag && set.valid_cnt >= set.max_tags)) && guard++ < 128) {
            int e_idx = set.find_lru_valid(exclude_idx);
            if (do_comp && !is_ext_fixed && (!need_tag || set.valid_cnt < set.max_tags)) {
                int v_idx = set.find_lru_compressible_uncomp(exclude_idx);
                bool older_incomp_at_lru = (e_idx >= 0 &&
                                            set.ways[e_idx].state == WAY_UNCOMP &&
                                            set.ways[e_idx].incomp_bypass &&
                                            (v_idx < 0 || set.ways[e_idx].lru < set.ways[v_idx].lru));
                if (v_idx >= 0 && !older_incomp_at_lru) {
                    compress_one_victim(set, v_idx, arr_ns);
                    continue;
                }
            }
            if (e_idx < 0) break;
            CacheWay &e = set.ways[e_idx];
            int epc = blk_pc_idx(e.tag, e.tag << blk_shift, e.state == WAY_UNCOMP);
            int dirty_bytes = 0;
            if (e.state != WAY_ZERO && e.dirty_mask != 0) {
                dirty_bytes = is_ext_fixed ? ext_blk_b : (is_64b_base ? 64 : (popcnt8(e.dirty_mask) * 512));
            }
            if (dirty_bytes > 0) {
                update_psel(set.duel_role, dirty_bytes / 64);
                if (timed_phase) {
                    int rd_b = (e.state == WAY_UNCOMP)
                                   ? std::max(1, dirty_bytes / 32)
                                   : std::max(1, (static_cast<int>(e.phys_bytes) + 31) / 32);
                    hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                    pcs[epc].issue_dram(arr_ns + ctrl_extra_ns, e.tag << blk_shift, rd_b, false, row_hits, row_misses, row_conflicts);
                    if (e.state == WAY_COMP) {
                        charge_codec(pcs[epc], arr_ns + ctrl_extra_ns, static_cast<double>(dirty_bytes), false);
                    }
                    backing_wr_bytes += static_cast<uint64_t>(dirty_bytes);
                    backing.access(arr_ns, dirty_bytes, true);
                }
            }
            if (!is_64b_base && !is_ext_fixed) {
                if (pcs[epc].tiny_dbc.enabled()) pcs[epc].tiny_dbc.invalidate_page(e.tag);
                if (use_true_tag && finite_mtc.enabled()) finite_mtc.invalidate(e.tag);
                if (way_pred.en) way_pred.invalidate(e.tag);
            }
            set.used_phys_bytes -= e.phys_bytes;
            set.valid_cnt--;
            e.valid = 0;
            e.phys_bytes = 0;
            e.valid_mask = 0;
            e.dirty_mask = 0;
        }
    };

    auto resolve_true_tag = [&](double arr_ns, uint64_t addr, int set_idx, int pc_i,
                                int n_bursts, bool insert_on_miss, bool &was_mtc_hit) -> double {
        uint64_t page_id = addr >> 12;
        if (timed_phase) mtc_lookups++;
        if (finite_mtc.enabled() && finite_mtc.lookup(page_id)) {
            if (timed_phase) mtc_hits++;
            was_mtc_hit = true;
            return arr_ns + 2.0;
        }
        was_mtc_hit = false;
        double t_tag = arr_ns + 25.0;
        if (timed_phase) {
            uint64_t tag_dram_addr = same_row_tag
                                         ? (addr & ~0x7FFFULL)
                                         : ((static_cast<uint64_t>(set_idx) << 12) ^ 0xF0000000ULL);
            hbm_rd_bursts += static_cast<uint64_t>(n_bursts);
            tag_hbm_rd_bursts += static_cast<uint64_t>(n_bursts);
            t_tag = pcs[pc_i].issue_dram(arr_ns, tag_dram_addr, n_bursts, false, row_hits, row_misses, row_conflicts);
        }
        if (insert_on_miss && finite_mtc.enabled()) {
            finite_mtc.insert(page_id);
        }
        return t_tag;
    };

    auto probe_miss_tag_lat = [&](double arr_ns, uint64_t addr, uint64_t blk_key, int set_idx) -> double {
        int pc_i = blk_pc_idx(blk_key, addr, true);
        if (use_true_tag) {
            bool mh = false;
            double t_tag = resolve_true_tag(arr_ns, addr, set_idx, pc_i, tb_miss, false, mh);
            return std::max(0.0, t_tag - arr_ns);
        }
        if (!timed_phase) return 0.0;
        hbm_rd_bursts += 2;
        double t_tag = pcs[pc_i].issue_dram(arr_ns, addr, 2, false, row_hits, row_misses, row_conflicts);
        return std::max(0.0, t_tag - arr_ns);
    };

    auto do_64b_backing_bypass = [&](CacheSet &set, double arr_ns, double tag_probe_ns, bool is_wr) -> double {
        update_psel(set.duel_role, 1);
        if (!timed_phase) return arr_ns + backing.rtt_ns + (64.0 / backing.bw_gbs);
        backing_misses++;
        backing_bypasses++;
        if (is_wr) {
            backing_wr_bytes += 64;
            return backing.access(arr_ns, 64, true) + tag_probe_ns + ucie_rt_ns;
        }
        backing_rd_bytes += 64;
        return backing.access(arr_ns, 64, false) + tag_probe_ns + ucie_rt_ns;
    };

    auto access_mem = [&](double arr_ns, uint64_t addr, bool is_wr, bool is_zero) -> double {
        uint64_t tag = addr >> blk_shift;
        uint64_t blk512_id = addr >> 9;
        uint64_t page_id = addr >> 12;
        int sec_idx = static_cast<int>(blk512_id & 7ULL);
        uint8_t sec_bit = (is_64b_base || is_ext_fixed) ? 0xFFu : static_cast<uint8_t>(1u << sec_idx);
        const int set_idx = tag_set_idx(tag);
        CacheSet &set = dc_sets[set_idx];
        int w_idx = set.find(tag);
        int k_eff = effective_k_prom(set.duel_role);

        if (timed_phase) {
            tot_acc++;
            if (is_wr) tot_wr++;
            else tot_rd++;
        }

        if (w_idx >= 0) {
            CacheWay &w = set.ways[w_idx];
            w.lru = ++lru_clock;

            // 512B sector sub-miss inside resident 4KB tag
            if (!is_64b_base && !is_ext_fixed && (w.valid_mask & sec_bit) == 0) {
                double tag_probe_ns = probe_miss_tag_lat(arr_ns, addr, tag, set_idx);
                if (k_eff >= 2 && !miss_filter.check_and_update(blk512_id, k_eff)) {
                    return do_64b_backing_bypass(set, arr_ns, tag_probe_ns, is_wr);
                }
                if (use_true_tag && finite_mtc.enabled()) finite_mtc.insert(page_id);
                update_psel(set.duel_role, 8);
                double t_bk_done = arr_ns + backing.rtt_ns + (512.0 / backing.bw_gbs);
                if (timed_phase) {
                    backing_misses++;
                    backing_rd_bytes += 512;
                    t_bk_done = backing.access(arr_ns, 512, false);
                }
                w.valid_mask |= sec_bit;
                if (is_wr) w.dirty_mask |= sec_bit;
                if (w.state == WAY_ZERO) { w.state = WAY_UNCOMP; w.phys_bytes = 0; }
                if (w.state == WAY_UNCOMP) {
                    make_room(set, 512, false, w_idx, arr_ns);
                    set.used_phys_bytes += 512;
                    w.phys_bytes = static_cast<uint16_t>(w.phys_bytes + 512);
                    if (way_pred.en) way_pred.update(page_id, w_idx);
                    if (timed_phase) {
                        int pc_i = blk_pc_idx(tag, addr, true);
                        hbm_wr_bursts += 16;
                        pcs[pc_i].issue_dram(arr_ns, addr, 16, true, row_hits, row_misses, row_conflicts);
                    }
                } else {
                    uint8_t cb5 = sample_512_bursts(blk512_id);
                    int add_b = static_cast<int>(cb5) * 32;
                    make_room(set, add_b, false, w_idx, arr_ns);
                    set.used_phys_bytes += add_b;
                    w.phys_bytes = static_cast<uint16_t>(std::min(4096, static_cast<int>(w.phys_bytes) + add_b));
                    w.sub_bursts[sec_idx] = cb5;
                    if (timed_phase) {
                        int pc_i = blk_pc_idx(blk512_id, addr, false);
                        charge_codec(pcs[pc_i], arr_ns, 512.0, false);
                        hbm_wr_bursts += static_cast<uint64_t>(cb5);
                        pcs[pc_i].issue_dram(arr_ns, addr, cb5, true, row_hits, row_misses, row_conflicts);
                    }
                }
                return t_bk_done + tag_probe_ns + ucie_rt_ns;
            }

            // Zero-fill
            if (do_comp && is_wr && is_zero && (w.valid_mask == sec_bit || w.state == WAY_ZERO)) {
                double t_after = arr_ns + 2.0;
                if (use_true_tag) {
                    bool mh = false;
                    t_after = resolve_true_tag(arr_ns, addr, set_idx, blk_pc_idx(tag, addr, true), tb_hit, true, mh);
                }
                set.used_phys_bytes -= w.phys_bytes;
                w.phys_bytes = 0;
                w.state = WAY_ZERO;
                w.valid_mask |= sec_bit;
                w.dirty_mask |= sec_bit;
                w.incomp_bypass = 0;
                if (timed_phase) hit_zero++;
                return t_after + ucie_rt_ns;
            }

            if (w.state == WAY_ZERO) {
                double t_after = arr_ns + 2.0;
                if (use_true_tag) {
                    bool mh = false;
                    t_after = resolve_true_tag(arr_ns, addr, set_idx, blk_pc_idx(tag, addr, true), tb_hit, true, mh);
                }
                if (!is_wr) {
                    if (timed_phase) hit_zero++;
                    return t_after + ucie_rt_ns;
                }
                int need_b = is_ext_fixed ? ext_blk_b : (popcnt8(w.valid_mask) * 512);
                make_room(set, need_b, false, w_idx, arr_ns);
                w.phys_bytes = static_cast<uint16_t>(need_b);
                w.state = WAY_UNCOMP;
                w.dirty_mask |= sec_bit;
                set.used_phys_bytes += need_b;
                if (way_pred.en) way_pred.update(page_id, w_idx);
                if (timed_phase) {
                    hit_uncomp++;
                    int pc_i = blk_pc_idx(tag, addr, true);
                    hbm_wr_bursts += 2;
                    if (use_true_tag) {
                        return pcs[pc_i].issue_dram_serial_after(arr_ns, t_after + 1.2 + 0.5 * ucie_rt_ns, addr, 2, true, row_hits, row_misses, row_conflicts) + 0.5 * ucie_rt_ns;
                    }
                    return pcs[pc_i].issue_dram(arr_ns + 1.2 + 0.5 * ucie_rt_ns, addr, 2, true, row_hits, row_misses, row_conflicts) + 0.5 * ucie_rt_ns;
                }
                return arr_ns + 20.0;
            }

            // HOT UNCOMPRESSED HIT
            if (w.state == WAY_UNCOMP) {
                if (timed_phase) hit_uncomp++;
                if (is_wr) w.dirty_mask |= sec_bit;
                int pc_i = blk_pc_idx(tag, addr, true);
                double hop = (!do_comp) ? 0.0 : (1.2 + ucie_rt_ns);
                if (use_true_tag) {
                    // Check finite MTC first; on MTC miss, check 16K WayPred if enabled!
                    if (finite_mtc.enabled() && finite_mtc.lookup(page_id)) {
                        if (timed_phase) { mtc_lookups++; mtc_hits++; }
                        if (!timed_phase) return arr_ns + 22.0;
                        if (is_wr) hbm_wr_bursts += 2;
                        else hbm_rd_bursts += 2;
                        return pcs[pc_i].issue_dram_serial_after(arr_ns, arr_ns + 2.0 + 0.5 * hop, addr, 2, is_wr, row_hits, row_misses, row_conflicts) + 0.5 * hop;
                    }
                    if (timed_phase) mtc_lookups++;
                    // MTC MISS -> check 16K WayPred for WAY_UNCOMP hot hit!
                    if (way_pred.en) {
                        if (timed_phase) wp_lookups++;
                        if (way_pred.predict_match(page_id, w_idx)) {
                            if (timed_phase) wp_hits++;
                            if (finite_mtc.enabled()) finite_mtc.insert(page_id);
                            if (!timed_phase) return arr_ns + 22.0;
                            // Single SameRow HBM access: 2B data + 1B tag-confirm = 3 bursts, ZERO serial 4B tag delay!
                            if (is_wr) {
                                hbm_rd_bursts += 1;
                                tag_hbm_rd_bursts += 1;
                                hbm_wr_bursts += 2;
                                double tc = pcs[pc_i].issue_dram(arr_ns + 2.0, addr & ~0x7FFFULL, 1, false, row_hits, row_misses, row_conflicts);
                                return pcs[pc_i].issue_dram_serial_after(arr_ns, tc + 0.5 * hop, addr, 2, true, row_hits, row_misses, row_conflicts) + 0.5 * hop;
                            }
                            hbm_rd_bursts += 3;
                            tag_hbm_rd_bursts += 1;
                            return pcs[pc_i].issue_dram(arr_ns + 2.0 + 0.5 * hop, addr, 3, false, row_hits, row_misses, row_conflicts) + 0.5 * hop;
                        }
                        way_pred.update(page_id, w_idx);
                    }
                    // Full serial tag read on MTC (+ WayPred) miss
                    double t_tag = arr_ns + 25.0;
                    if (timed_phase) {
                        uint64_t tag_dram_addr = same_row_tag
                                                     ? (addr & ~0x7FFFULL)
                                                     : ((static_cast<uint64_t>(set_idx) << 12) ^ 0xF0000000ULL);
                        hbm_rd_bursts += static_cast<uint64_t>(tb_hit);
                        tag_hbm_rd_bursts += static_cast<uint64_t>(tb_hit);
                        t_tag = pcs[pc_i].issue_dram(arr_ns, tag_dram_addr, tb_hit, false, row_hits, row_misses, row_conflicts);
                    }
                    if (finite_mtc.enabled()) finite_mtc.insert(page_id);
                    if (!timed_phase) return t_tag + 20.0;
                    if (is_wr) hbm_wr_bursts += 2;
                    else hbm_rd_bursts += 2;
                    return pcs[pc_i].issue_dram_serial_after(arr_ns, t_tag + 0.5 * hop, addr, 2, is_wr, row_hits, row_misses, row_conflicts) + 0.5 * hop;
                }
                if (!timed_phase) return arr_ns + 20.0;
                if (is_wr) hbm_wr_bursts += 2;
                else hbm_rd_bursts += 2;
                return pcs[pc_i].issue_dram(arr_ns + 0.5 * hop, addr, 2, is_wr, row_hits, row_misses, row_conflicts) + 0.5 * hop;
            }

            // COLD COMPRESSED HIT
            if (timed_phase) hit_comp++;
            if (is_wr) w.dirty_mask |= sec_bit;

            if (is_ext_fixed) {
                int pc_i = blk_pc_idx(tag, addr, false);
                PcState &pc = pcs[pc_i];
                int cb = std::max(1, (static_cast<int>(w.phys_bytes) + 31) / 32);
                double blk_xfer_b = static_cast<double>(ext_blk_b);
                bool mh = false;
                double t_after = use_true_tag
                                     ? resolve_true_tag(arr_ns, addr, set_idx, blk_pc_idx(tag, addr, true), tb_hit, true, mh)
                                     : arr_ns;
                double t_done = arr_ns + 25.0;
                if (timed_phase) {
                    double dep_t = t_after + ctrl_extra_ns + 0.5 * ucie_rt_ns;
                    hbm_rd_bursts += static_cast<uint64_t>(cb);
                    double t_dram = use_true_tag
                                        ? pc.issue_dram_serial_after(arr_ns, dep_t, addr, cb, false, row_hits, row_misses, row_conflicts)
                                        : pc.issue_dram(dep_t, addr, cb, false, row_hits, row_misses, row_conflicts);
                    double t_dec = use_true_tag
                                       ? std::max(t_dram + codec_dec_ns, charge_codec(pc, arr_ns, blk_xfer_b, true))
                                       : charge_codec(pc, std::max(t_dram, dep_t), blk_xfer_b, true);
                    if (is_wr) {
                        double bg_t = arr_ns + ctrl_extra_ns;
                        charge_codec(pc, bg_t, blk_xfer_b, false);
                        hbm_wr_bursts += static_cast<uint64_t>(cb);
                        pc.issue_dram(bg_t, addr, cb, true, row_hits, row_misses, row_conflicts);
                        int new_b = sample_fixed_bytes(tag, tot_wr * 0x517cc1b7ULL);
                        if (new_b > static_cast<int>(w.phys_bytes)) {
                            int grow = new_b - static_cast<int>(w.phys_bytes);
                            make_room(set, grow, false, w_idx, arr_ns);
                            set.used_phys_bytes += grow;
                            w.phys_bytes = static_cast<uint16_t>(new_b);
                        }
                    }
                    t_done = t_dec + 0.5 * ucie_rt_ns;
                }
                return t_done;
            }

            int pc_i = blk_pc_idx(blk512_id, addr, false);
            PcState &pc = pcs[pc_i];
            if (pc.tiny_dbc.enabled()) {
                if (timed_phase) tiny_dbc_lookups++;
                if (pc.tiny_dbc.lookup(blk512_id)) {
                    if (timed_phase) tiny_dbc_hits++;
                    return arr_ns + 2.0 + ucie_rt_ns;
                }
            }

            int cb = std::max<int>(1, w.sub_bursts[sec_idx]);
            bool mh = false;
            double t_tag = resolve_true_tag(arr_ns, addr, set_idx, blk_pc_idx(tag, addr, true), tb_hit, true, mh);
            double t_done = arr_ns + 25.0;
            if (timed_phase) {
                double dep_t = t_tag + ctrl_extra_ns + 0.5 * ucie_rt_ns;
                uint64_t comp_dram_addr = addr ^ 0x08000000ULL;
                hbm_rd_bursts += static_cast<uint64_t>(cb);
                double t_dram = pc.issue_dram_serial_after(arr_ns, dep_t, comp_dram_addr, cb, false, row_hits, row_misses, row_conflicts);
                double t_dec = std::max(t_dram + codec_dec_ns, charge_codec(pc, arr_ns, 512.0, true));
                if (placement_id == 1) {
                    double ext_x = 16.0;
                    double es = std::max(arr_ns, pc.ext_bus_free_ns);
                    pc.ext_bus_free_ns = es + ext_x;
                    t_dec = std::max(t_dec + ext_x, es + ext_x);
                }
                if (is_wr) {
                    double bg_t = arr_ns + ctrl_extra_ns;
                    charge_codec(pc, bg_t, 512.0, false);
                    hbm_wr_bursts += static_cast<uint64_t>(cb);
                    pc.issue_dram(bg_t, comp_dram_addr, cb, true, row_hits, row_misses, row_conflicts);
                    uint8_t new_cb5 = sample_512_bursts(blk512_id ^ (tot_wr * 0x517cc1b7ULL));
                    if (new_cb5 > w.sub_bursts[sec_idx]) {
                        int grow = static_cast<int>(new_cb5 - w.sub_bursts[sec_idx]) * 32;
                        int capped = std::min(4096 - static_cast<int>(w.phys_bytes), grow);
                        if (capped > 0) {
                            make_room(set, capped, false, w_idx, arr_ns);
                            set.used_phys_bytes += capped;
                            w.phys_bytes = static_cast<uint16_t>(w.phys_bytes + capped);
                        }
                        w.sub_bursts[sec_idx] = new_cb5;
                    }
                }
                t_done = t_dec + 0.5 * ucie_rt_ns;
            }
            if (pc.tiny_dbc.enabled()) pc.tiny_dbc.insert(blk512_id);
            return t_done;
        }

        // TAG MISS -> SET-DUELING / MISS FILTER
        double tag_probe_ns = probe_miss_tag_lat(arr_ns, addr, tag, set_idx);
        if (k_eff >= 2) {
            uint64_t fkey = (is_64b_base || is_ext_fixed) ? tag : blk512_id;
            if (!miss_filter.check_and_update(fkey, k_eff)) {
                return do_64b_backing_bypass(set, arr_ns, tag_probe_ns, is_wr);
            }
        }
        if (use_true_tag && finite_mtc.enabled()) finite_mtc.insert(page_id);

        const int fetch_bytes = is_ext_fixed ? ext_blk_b : (is_64b_base ? 64 : 512);
        update_psel(set.duel_role, fetch_bytes / 64);

        double t_bk_done = arr_ns + backing.rtt_ns + static_cast<double>(fetch_bytes) / backing.bw_gbs;
        if (timed_phase) {
            backing_misses++;
            backing_rd_bytes += static_cast<uint64_t>(fetch_bytes);
            t_bk_done = backing.access(arr_ns, fetch_bytes, false);
        }

        uint8_t new_state = WAY_UNCOMP;
        int need_bytes = fetch_bytes;
        uint8_t init_incomp = 0;
        if (do_comp && is_wr && is_zero) {
            new_state = WAY_ZERO;
            need_bytes = 0;
        } else if (is_ext_fixed && do_comp) {
            int comp_b = sample_fixed_bytes(tag, 0ULL);
            if (timed_phase) {
                int pc_i = blk_pc_idx(tag, addr, false);
                charge_codec(pcs[pc_i], arr_ns + ctrl_extra_ns, static_cast<double>(ext_blk_b), false);
            }
            if (comp_b < ext_blk_b) { new_state = WAY_COMP; need_bytes = comp_b; }
            else { new_state = WAY_UNCOMP; need_bytes = ext_blk_b; init_incomp = 1; }
        }

        make_room(set, need_bytes, true, -1, arr_ns);
        int slot = set.find_free_slot();
        if (slot >= 0) {
            CacheWay &nw = set.ways[slot];
            nw.valid = 1;
            nw.tag = tag;
            nw.lru = ++lru_clock;
            nw.state = new_state;
            nw.phys_bytes = static_cast<uint16_t>(need_bytes);
            nw.valid_mask = sec_bit;
            nw.dirty_mask = is_wr ? sec_bit : 0;
            nw.incomp_bypass = init_incomp;
            for (int s = 0; s < 8; ++s) nw.sub_bursts[s] = 16;
            set.used_phys_bytes += need_bytes;
            set.valid_cnt++;
            if (way_pred.en && new_state == WAY_UNCOMP) way_pred.update(page_id, slot);
        }
        if (timed_phase && need_bytes > 0) {
            int pc_i = blk_pc_idx(tag, addr, !is_ext_fixed || new_state == WAY_UNCOMP);
            int inst_b = std::max(1, (need_bytes + 31) / 32);
            hbm_wr_bursts += static_cast<uint64_t>(inst_b);
            pcs[pc_i].issue_dram(arr_ns, addr, inst_b, true, row_hits, row_misses, row_conflicts);
        }
        return t_bk_done + tag_probe_ns + ucie_rt_ns;
    };

    // PASS 0: 3-Epoch Warmup on 100% Stale Pre-Filled Cache
    timed_phase = false;
    for (int wp = 0; wp < 3; ++wp) {
        if (wp > 0) miss_filter.reset();
        for (uint32_t i = 0; i < active_len; ++i) {
            for (int c = 0; c < n_cores; ++c) {
                size_t idx = static_cast<size_t>(c) * seg_len + i;
                access_mem(0.0, all_addrs[idx], all_is_wr[idx] != 0, all_is_zero ? (all_is_zero[idx] != 0) : false);
            }
        }
    }
    const int psel_p0 = psel;

    for (int p = 0; p < N_PC; ++p) pcs[p].init(dbc_512_kb_per_pc);
    backing.rd_free_ns = 0.0;
    backing.wr_free_ns = 0.0;
    miss_filter.reset();
    timed_phase = true;

    // PASS 1: 64-Core SimpleO3
    std::vector<SimpleO3Core> cores(n_cores);
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        cores[c].init(512, 4, 32, expected_insts_per_core,
                      all_addrs + off, all_is_wr + off, all_bubbles + off,
                      all_is_zero ? (all_is_zero + off) : nullptr, active_len);
    }

    struct CoreEv {
        int64_t cyc; int cid;
        bool operator>(const CoreEv &o) const { return (cyc != o.cyc) ? (cyc > o.cyc) : (cid > o.cid); }
    };
    std::priority_queue<CoreEv, std::vector<CoreEv>, std::greater<CoreEv>> evq;
    for (int c = 0; c < n_cores; ++c) evq.push({0, c});

    int cores_done = 0;
    int64_t live_inflight = 0;
    double mlp_sum = 0.0;
    uint64_t mlp_cnt = 0;

    while (!evq.empty() && cores_done < n_cores) {
        CoreEv ev = evq.top(); evq.pop();
        int64_t clk = ev.cyc;
        SimpleO3Core &core = cores[ev.cid];
        if (core.done) continue;

        live_inflight -= core.drain_completions(clk);
        if (live_inflight < 0) live_inflight = 0;
        core.retire(clk);
        if (core.done) {
            live_inflight = std::max<int64_t>(0, live_inflight - core.mshr_used);
            cores_done++;
            continue;
        }

        int inserted = 0;
        while (core.cur_bub > 0 && inserted < core.width && core.load < core.rob_depth) {
            core.insert_rob(1, UINT64_MAX);
            inserted++; core.cur_bub--;
        }

        bool stalled = (core.cur_bub > 0 && core.load >= core.rob_depth);
        if (core.cur_bub == 0) {
            if (core.cur_ld != -1) {
                if (inserted < core.width && core.load < core.rob_depth) {
                    uint64_t ld_a = static_cast<uint64_t>(core.cur_ld);
                    int64_t pf_c = core.check_pf_hit(ld_a & ~63ULL);
                    if (pf_c > 0) {
                        core.insert_rob(0, ld_a);
                        core.pending.push({std::max(clk + 12, pf_c), ld_a, 0});
                        core.load_next_record();
                    } else if (core.mshr_used < core.max_mshrs) {
                        double arr_ns = static_cast<double>(clk + 12) * ns_per_cyc;
                        double done_ns = access_mem(arr_ns, ld_a, false, false);
                        if ((lat_ctr++ & 7ULL) == 0 && rd_lats.size() < 65536) rd_lats.push_back(done_ns - arr_ns);
                        int64_t dcyc = std::max(clk + 13, static_cast<int64_t>(std::llround(done_ns * cyc_per_ns)));
                        core.insert_rob(0, ld_a);
                        core.pending.push({dcyc, ld_a, 1});
                        core.mshr_used++;
                        live_inflight++;
                        mlp_sum += static_cast<double>(live_inflight) / static_cast<double>(std::max(1, n_cores - cores_done));
                        mlp_cnt++;

                        uint64_t cur_ln = ld_a & ~63ULL;
                        int64_t stride = static_cast<int64_t>(cur_ln) - static_cast<int64_t>(core.last_pf_addr);
                        if (stride != 0 && std::abs(stride) <= 256 && stride == core.last_stride)
                            core.stride_conf = std::min(3, core.stride_conf + 1);
                        else { core.last_stride = stride; core.stride_conf = 0; }
                        core.last_pf_addr = cur_ln;
                        if (core.stride_conf >= 1) {
                            for (int d = 1; d <= 2; ++d) {
                                uint64_t pf_a = static_cast<uint64_t>(static_cast<int64_t>(cur_ln) + d * stride);
                                if ((pf_a >> 12) == (cur_ln >> 12) && core.check_pf_hit(pf_a) < 0) {
                                    double pfd = access_mem(arr_ns + d * 1.0, pf_a, false, false);
                                    core.record_pf(pf_a, static_cast<int64_t>(std::llround(pfd * cyc_per_ns)));
                                }
                            }
                        }
                        core.load_next_record();
                    } else { stalled = true; }
                } else { stalled = true; }
            } else if (core.cur_st != -1) {
                if (inserted < core.width && core.load < core.rob_depth) {
                    double arr_ns = static_cast<double>(clk + 12) * ns_per_cyc;
                    access_mem(arr_ns, static_cast<uint64_t>(core.cur_st), true, core.cur_st_zero != 0);
                    core.insert_rob(1, UINT64_MAX);
                    core.load_next_record();
                } else { stalled = true; }
            }
        }

        int64_t next_c = clk + 1;
        bool rob_blocked = (core.load > 0 && !core.ready[core.tail]);
        if (stalled && rob_blocked && !core.pending.empty()) {
            next_c = std::max(clk + 1, core.pending.top().cyc);
        } else if (core.cur_bub >= 8 && !rob_blocked) {
            int64_t rem_insts = core.target_insts - core.inst_retired - core.load;
            int64_t max_skip = std::min<int64_t>(core.cur_bub / core.width, rem_insts / core.width);
            if (!core.pending.empty()) {
                int64_t until_pend = std::max<int64_t>(0, core.pending.top().cyc - clk);
                int rdy_run = 0, idx = core.tail;
                while (rdy_run < core.load && core.ready[idx]) {
                    rdy_run++;
                    if (++idx == core.rob_depth) idx = 0;
                }
                int64_t cap_rdy = (rdy_run == core.load) ? until_pend : std::min<int64_t>(until_pend, rdy_run / core.width);
                max_skip = std::min(max_skip, cap_rdy);
            }
            if (max_skip > 1) {
                int64_t adv = max_skip - 1;
                core.cur_bub -= static_cast<int32_t>(adv * core.width);
                core.inst_retired += adv * core.width;
                next_c = clk + adv + 1;
            }
        }
        evq.push({next_c, ev.cid});
    }

    uint64_t resident_logical_bytes = 0;
    for (const auto &s : dc_sets) {
        for (const auto &w : s.ways) {
            if (!w.valid || (w.tag & 0xFFFF00000000ULL) == 0xDEAD00000000ULL) continue;
            if (is_ext_fixed) resident_logical_bytes += static_cast<uint64_t>(ext_blk_b);
            else if (is_64b_base) resident_logical_bytes += 64ULL;
            else resident_logical_bytes += static_cast<uint64_t>(popcnt8(w.valid_mask)) * 512ULL;
        }
    }

    double sum_ipc = 0.0;
    int64_t max_cyc = 1;
    for (const auto &core : cores) {
        int64_t c = std::max<int64_t>(1, core.recorded_cyc);
        sum_ipc += static_cast<double>(core.inst_retired) / static_cast<double>(c);
        if (c > max_cyc) max_cyc = c;
    }
    double sim_ns = std::max(1.0, static_cast<double>(max_cyc) * ns_per_cyc);
    double bk_rd_span_ns = std::max(sim_ns, backing.rd_free_ns);
    double bk_wr_span_ns = std::max(sim_ns, backing.wr_free_ns);

    double mean_lat = 0.0, p99_lat = 0.0;
    if (!rd_lats.empty()) {
        double s = 0.0;
        for (double v : rd_lats) s += v;
        mean_lat = s / rd_lats.size();
        std::sort(rd_lats.begin(), rd_lats.end());
        p99_lat = rd_lats[static_cast<size_t>(0.99 * (rd_lats.size() - 1))];
    }

    uint64_t phys_rd_b = hbm_rd_bursts * 32ULL;
    uint64_t phys_wr_b = hbm_wr_bursts * 32ULL;
    uint64_t acc_denom = std::max<uint64_t>(1, tot_acc);
    const double total_hbm_incl_tags_bytes = static_cast<double>(actual_total_phys_bytes) / std::max(0.5, 1.0 - cap_deduct);

    out->agg_ipc = sum_ipc;
    out->ipc_per_core = sum_ipc / std::max(1, n_cores);
    out->sim_time_ns = sim_ns;
    out->avg_read_lat_ns = mean_lat;
    out->p99_read_lat_ns = p99_lat;
    out->hbm_read_bw_gbs = static_cast<double>(phys_rd_b) / sim_ns;
    out->hbm_write_bw_gbs = static_cast<double>(phys_wr_b) / sim_ns;
    out->hbm_total_phys_bw_gbs = static_cast<double>(phys_rd_b + phys_wr_b) / sim_ns;
    out->backing_rd_bw_gbs = static_cast<double>(backing_rd_bytes) / bk_rd_span_ns;
    out->backing_wr_bw_gbs = static_cast<double>(backing_wr_bytes) / bk_wr_span_ns;
    out->backing_total_bw_gbs = out->backing_rd_bw_gbs + out->backing_wr_bw_gbs;
    out->backing_miss_rate_pct = 100.0 * static_cast<double>(backing_misses) / static_cast<double>(acc_denom);
    out->backing_bypass_pct = 100.0 * static_cast<double>(backing_bypasses) / static_cast<double>(acc_denom);
    out->dram_cache_hit_pct = 100.0 - out->backing_miss_rate_pct;
    out->hot_uncomp_hit_pct = 100.0 * static_cast<double>(hit_uncomp) / static_cast<double>(acc_denom);
    out->cold_comp_hit_pct = 100.0 * static_cast<double>(hit_comp) / static_cast<double>(acc_denom);
    out->tiny_dbc_hit_pct = tiny_dbc_lookups ? (100.0 * static_cast<double>(tiny_dbc_hits) / static_cast<double>(tiny_dbc_lookups)) : 0.0;
    out->eff_resident_bytes_x = static_cast<double>(resident_logical_bytes) / std::max(1.0, total_hbm_incl_tags_bytes);
    out->mtc_hit_pct = mtc_lookups ? (100.0 * static_cast<double>(mtc_hits) / static_cast<double>(mtc_lookups)) : 0.0;
    out->waypred_hit_pct = wp_lookups ? (100.0 * static_cast<double>(wp_hits) / static_cast<double>(wp_lookups)) : 0.0;
    out->mean_mlp_live = mlp_cnt ? (mlp_sum / static_cast<double>(mlp_cnt)) : 0.0;
    out->final_q4_follower_pct = (!is_64b_base && !is_ext_fixed) ? 100.0 : 0.0;
    out->mean_q4_follower_pct = out->final_q4_follower_pct;
    out->pred_counter_after_p0 = psel_p0;
    out->pred_counter_final = psel;
    out->total_accesses = tot_acc;
    out->backing_misses = backing_misses;
    out->codec_ops = codec_ops;
    out->mtc_lookups = mtc_lookups;
    out->mtc_hits = mtc_hits;
    out->mtc_entries = static_cast<uint32_t>(finite_mtc.total_entries);
    out->tag_hbm_rd_bursts = tag_hbm_rd_bursts;
    out->cache_total_phys_bytes = actual_total_phys_bytes;
    out->cache_num_sets = static_cast<uint32_t>(n_sets);
}

// =============================================================================
// PART B: End-to-End 3-Wall Hardware Roofline + 9-Bit PSEL + Fair 4K WayPred
//         True-Tag v2 (64T, -4.0% Cap, 512-MTC, 4B+1B SameRow) Dual-Mode
// =============================================================================
void run_hbm_3wall_dualmode(
    const uint64_t *all_addrs,
    const uint8_t  *all_is_wr,
    const uint16_t *all_bubbles,
    const uint8_t  *all_is_zero,
    int n_cores,
    uint32_t seg_len,
    uint32_t active_recs_per_core,
    int64_t expected_insts_per_core,
    // Dual-Mode & True-Tag v2 Controls
    int pred_mode,                 // 0 = Static_1W64, 1 = Static_Q4_TrueTag, 2 = DualMode_3Wall_ChunkSD
    int init_follower_mode,        // 0 = MODE_1W64, 1 = MODE_Q4
    int drain_stride,              // Staggered switch stride (256 accesses)
    int tier_mode,                 // 0 = ISO-64B, 1 = ws_fit_ospage
    double ws_oversub_ratio,
    int dbc_512_kb_per_pc,         // 16 KB/PC
    int mtc_min_entries,           // 512 (8/core)
    int mtc_pct,                   // 4 (% of HBM 4K frames)
    int way_pred_entries,          // 0 = No WayPred, 4096 = Fair 4K WayPred (8x MTC density)
    double q4_tag_cap_frac,        // 0.040 (-4.0% total HBM meta for MODE_Q4 chunks!)
    double backing_bw_gbs,
    double backing_rtt_ns,
    int placement_id,
    double ucie_rt_ns,
    double ctrl_extra_ns,
    double codec_dec_ns,
    double codec_bw_scale,
    const uint16_t *cdf_512_bursts,
    uint32_t cdf_512_len,
    uint64_t seed,
    TrueTagV2Output *out
) {
    std::memset(out, 0, sizeof(TrueTagV2Output));
    const double cpu_ghz = 3.0;
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;
    const double codec_gbs_per_pc = 32.0 * std::max(0.25, codec_bw_scale);
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs_per_core));

    std::unordered_set<uint64_t> uniq_64, uniq_512;
    uniq_64.reserve(static_cast<size_t>(n_cores) * 1024);
    uniq_512.reserve(static_cast<size_t>(n_cores) * 512);
    double bub_sum = 0.0;
    uint64_t bub_cnt = 0;
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        for (uint32_t i = 0; i < active_len; ++i) {
            uint64_t a = all_addrs[off + i];
            uniq_64.insert(a >> 6);
            uniq_512.insert(a >> 9);
            bub_sum += static_cast<double>(all_bubbles[off + i]);
            bub_cnt++;
        }
    }
    const uint64_t u_64b  = std::max<uint64_t>(64ULL, static_cast<uint64_t>(uniq_64.size()));
    const uint64_t u_512b = std::max<uint64_t>(64ULL, static_cast<uint64_t>(uniq_512.size()));
    (void)bub_sum; (void)bub_cnt;

    double raw_hbm_bytes = (tier_mode == 1)
                               ? (static_cast<double>(u_512b) * 512.0 * 2.0)
                               : ((static_cast<double>(u_64b) * 64.0) / std::max(0.25, ws_oversub_ratio));
    int per_chunk_bytes = std::max(32768, static_cast<int>(((std::llround(raw_hbm_bytes / static_cast<double>(N_CHUNKS)) + 2048LL) / 4096LL) * 4096LL));
    const uint64_t actual_total_phys_bytes = static_cast<uint64_t>(N_CHUNKS) * static_cast<uint64_t>(per_chunk_bytes);

    const bool is_pred_a = (pred_mode == 2);
    const bool do_comp   = (pred_mode != 0);

    std::array<ChunkState, N_CHUNKS> chunks;
    uint8_t start_mode = (pred_mode == 0) ? MODE_1W64 : ((pred_mode == 1) ? MODE_Q4 : static_cast<uint8_t>(init_follower_mode ? MODE_Q4 : MODE_1W64));
    uint32_t tot_q4_sets = 0;
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        uint8_t cmode = start_mode;
        uint8_t locked = (pred_mode == 0 || pred_mode == 1) ? 1 : 0;
        if (is_pred_a) {
            if (ch == 0) { cmode = MODE_1W64; locked = 1; }
            else if (ch == 1) { cmode = MODE_Q4; locked = 1; }
            else { cmode = start_mode; locked = 0; }
        }
        chunks[ch].configure(ch, per_chunk_bytes, q4_tag_cap_frac, cmode, locked, true);
        tot_q4_sets += static_cast<uint32_t>(chunks[ch].n_q4_sets);
    }

    // Fair Finite 4-Way LRU MTC (shared across all Q4 chunks!)
    FiniteMtc finite_mtc;
    if (do_comp && (mtc_min_entries > 0 || mtc_pct > 0)) {
        uint64_t n_4k_frames = std::max<uint64_t>(1ULL, actual_total_phys_bytes / 4096ULL);
        int pct_ent = static_cast<int>(std::llround(static_cast<double>(n_4k_frames) * static_cast<double>(mtc_pct) / 100.0));
        finite_mtc.init(std::max(mtc_min_entries, pct_ent));
    } else {
        finite_mtc.init(0);
    }

    // Fair Scaled Direct-Mapped Way Predictor (0 = off, 4096 = 8x MTC density!)
    WayPred16K way_pred;
    way_pred.init(do_comp && way_pred_entries > 0, static_cast<size_t>(std::max(0, way_pred_entries)));

    std::array<PcState, N_PC> pcs;
    for (int p = 0; p < N_PC; ++p) pcs[p].init(do_comp ? dbc_512_kb_per_pc : 0);

    BackingTier backing;
    backing.bw_gbs = std::max(1.0, backing_bw_gbs);
    backing.rtt_ns = std::max(1.0, backing_rtt_ns);

    CountingMissFilter mf_1w, mf_q4;
    mf_1w.reset();
    mf_q4.reset();

    int psel_1w = 512, psel_q4 = 512;
    auto update_inner_psel = [&](int &ps, uint8_t role, int units_64b) {
        if (role == 0 || units_64b <= 0) return;
        if (role == 1) ps = std::min(1023, ps + units_64b);
        else           ps = std::max(0,    ps - units_64b);
    };
    auto inner_k_eff = [&](int ps, uint8_t role) -> int {
        if (role == 1) return 1;
        if (role == 2) return 4;
        return (ps >= 512) ? 4 : 1;
    };

    // Dual-Mode 3-Wall Hardware Roofline Predictor State (9-bit PSEL 0..511, init 256, hyst 232/280)
    int psel_mode = 256;
    bool timed_phase = false;
    bool allow_switching = true;
    uint8_t target_mode = start_mode;

    // Live Controller-Measured MLP (clamped to [2.0, 32.0])!
    // Neutral 12.0 starting estimate during Pass 0 functional warmup; replaced immediately in Pass 1 by live SimpleO3 MSHR occupancy!
    double mlp_live = 12.0;
    double mlp_p1_sum = 0.0;
    uint64_t mlp_p1_cnt = 0;

    // Exact 3-Wall Hardware Roofline Accumulators for Leader_1W64 (ch=0) vs Leader_Q4 (ch=1):
    //   lat_wall = (l_lat_sum / l_cnt) / mlp_live
    //   hbm_wall = (n_cores * (l_hbm_sum / l_cnt)) / HBM_EFF_BW_GBS  (640.0 GB/s sustained random HBM3E)
    //   bk_wall  = (n_cores * max(l_bk_rd_sum, l_bk_wr_sum) / l_cnt) / backing.bw_gbs  (full-duplex RX/TX!)
    //   cost_m   = max({lat_wall, hbm_wall, bk_wall})
    static constexpr double HBM_EFF_BW_GBS = 640.0;
    double l0_lat_sum = 0.0, l1_lat_sum = 0.0;
    double l0_hbm_sum = 0.0, l1_hbm_sum = 0.0;
    double l0_bk_rd_sum = 0.0, l1_bk_rd_sum = 0.0;
    double l0_bk_wr_sum = 0.0, l1_bk_wr_sum = 0.0;
    uint32_t l0_acc_cnt = 0, l1_acc_cnt = 0;
    const double bw_cores = static_cast<double>(n_cores);

    auto record_leader_cost = [&](int ch, double uncong_lat_ns, int hbm_bytes, int bk_rd_bytes, int bk_wr_bytes) {
        if (!is_pred_a || !allow_switching) return;
        if (ch == 0) {
            l0_lat_sum   += uncong_lat_ns;
            l0_hbm_sum   += static_cast<double>(hbm_bytes);
            l0_bk_rd_sum += static_cast<double>(bk_rd_bytes);
            l0_bk_wr_sum += static_cast<double>(bk_wr_bytes);
            l0_acc_cnt++;
        } else if (ch == 1) {
            l1_lat_sum   += uncong_lat_ns;
            l1_hbm_sum   += static_cast<double>(hbm_bytes);
            l1_bk_rd_sum += static_cast<double>(bk_rd_bytes);
            l1_bk_wr_sum += static_cast<double>(bk_wr_bytes);
            l1_acc_cnt++;
        }
        if (l0_acc_cnt >= 48 && l1_acc_cnt >= 48) {
            double mlp_eff = std::max(2.0, std::min(32.0, mlp_live));
            double c0_cnt = static_cast<double>(l0_acc_cnt);
            double c1_cnt = static_cast<double>(l1_acc_cnt);

            double lat0 = (l0_lat_sum / c0_cnt) / mlp_eff;
            double hbm0 = (bw_cores * (l0_hbm_sum / c0_cnt)) / HBM_EFF_BW_GBS;
            double bk0  = (bw_cores * (std::max(l0_bk_rd_sum, l0_bk_wr_sum) / c0_cnt)) / backing.bw_gbs;
            double cost0 = std::max({lat0, hbm0, bk0});

            double lat1 = (l1_lat_sum / c1_cnt) / mlp_eff;
            double hbm1 = (bw_cores * (l1_hbm_sum / c1_cnt)) / HBM_EFF_BW_GBS;
            double bk1  = (bw_cores * (std::max(l1_bk_rd_sum, l1_bk_wr_sum) / c1_cnt)) / backing.bw_gbs;
            double cost1 = std::max({lat1, hbm1, bk1});

            double diff = cost0 - cost1;
            double denom = std::max(0.5, std::max(cost0, cost1));
            double rel = diff / denom;
            if (std::abs(rel) > 0.03) {
                int step = static_cast<int>(std::llround(rel * 16.0));
                if (step == 0) step = (rel > 0.0) ? 1 : -1;
                step = std::max(-16, std::min(16, step));
                psel_mode = std::max(0, std::min(511, psel_mode + step));
            }
            l0_lat_sum = l1_lat_sum = 0.0;
            l0_hbm_sum = l1_hbm_sum = 0.0;
            l0_bk_rd_sum = l1_bk_rd_sum = 0.0;
            l0_bk_wr_sum = l1_bk_wr_sum = 0.0;
            l0_acc_cnt = l1_acc_cnt = 0;
            if (psel_mode >= 280) target_mode = MODE_Q4;
            else if (psel_mode <= 232) target_mode = MODE_1W64;
        }
    };

    auto sample_512_bursts = [&](uint64_t blk512_id) -> uint8_t {
        uint32_t idx = std::min(cdf_512_len - 1, static_cast<uint32_t>(u01(blk512_id ^ seed ^ 0x987654321ULL) * cdf_512_len));
        return static_cast<uint8_t>(std::max<uint16_t>(1, std::min<uint16_t>(16, cdf_512_bursts[idx])));
    };

    auto addr_chunk_id = [&](uint64_t addr) -> int {
        uint64_t page4k = addr >> 12;
        uint64_t core_tag = page4k >> 14;
        uint64_t h = (page4k & ((1ULL << 14) - 1ULL)) + core_tag * 2654435761ULL;
        return static_cast<int>(h & (N_CHUNKS - 1));
    };

    auto blk_pc_idx = [&](uint64_t key, uint64_t addr, bool is_uncomp_access) -> int {
        if (is_uncomp_access) return static_cast<int>(((addr >> 6) ^ (addr >> 26)) & (N_PC - 1));
        return static_cast<int>((key ^ (key >> 5) ^ (key >> 14)) & (N_PC - 1));
    };

    uint32_t lru_clock = 10;
    uint64_t tot_acc = 0, tot_rd = 0, tot_wr = 0;
    uint64_t hit_uncomp = 0, hit_comp = 0, hit_zero = 0;
    uint64_t backing_misses = 0, backing_bypasses = 0;
    uint64_t codec_ops = 0, tiny_dbc_lookups = 0, tiny_dbc_hits = 0;
    uint64_t hbm_rd_bursts = 0, hbm_wr_bursts = 0;
    uint64_t backing_rd_bytes = 0, backing_wr_bytes = 0;
    uint64_t row_hits = 0, row_misses = 0, row_conflicts = 0;
    uint64_t mtc_lookups = 0, mtc_hits = 0, tag_hbm_rd_bursts = 0;
    uint64_t wp_lookups = 0, wp_hits = 0;
    uint64_t switches_p0 = 0, switches_p1 = 0, flush_bytes_p1 = 0;
    uint64_t global_step_ctr = 0;
    int next_drain_ch = 0;
    std::array<uint64_t, N_CHUNKS> last_switch_step{};
    last_switch_step.fill(0);
    double q4_fol_frac_sum = 0.0;
    uint64_t q4_fol_samples = 0;
    std::vector<double> rd_lats;
    rd_lats.reserve(65536);
    uint64_t lat_ctr = 0;

    auto charge_codec = [&](PcState &pc, double arr_ns, double xfer_bytes, bool add_dec_lat) -> double {
        double svc = xfer_bytes / codec_gbs_per_pc;
        if (timed_phase) codec_ops++;
        double slot = std::max(arr_ns, pc.codec_free_ns);
        pc.codec_free_ns = slot + svc;
        return slot + (add_dec_lat ? codec_dec_ns : svc);
    };

    // Real staggered dirty-line writeback flush + 100% empty cold re-init!
    auto flush_and_switch_chunk = [&](int ch, uint8_t new_mode, double arr_ns) {
        ChunkState &ck = chunks[ch];
        if (ck.locked || ck.mode == new_mode) return;
        if (ck.mode == MODE_1W64) {
            for (const auto &sl : ck.slots_1w) {
                if (!sl.valid || !sl.dirty) continue;
                if ((sl.line_id & 0xFFFF00000000ULL) == 0xDEAD00000000ULL) continue;
                if (timed_phase) {
                    int epc = blk_pc_idx(sl.line_id, sl.line_id << 6, true);
                    hbm_rd_bursts += 2;
                    pcs[epc].issue_dram(arr_ns, sl.line_id << 6, 2, false, row_hits, row_misses, row_conflicts);
                    backing_wr_bytes += 64;
                    backing.access(arr_ns, 64, true);
                    flush_bytes_p1 += 64;
                }
            }
        } else {
            for (const auto &qset : ck.sets_q4) {
                for (const auto &w : qset.ways) {
                    if (!w.valid) continue;
                    if ((w.tag & 0xFFFF00000000ULL) == 0xDEAD00000000ULL) continue;
                    int epc = blk_pc_idx(w.tag, w.tag << 12, w.state == WAY_UNCOMP);
                    if (pcs[epc].tiny_dbc.enabled()) pcs[epc].tiny_dbc.invalidate_page(w.tag);
                    if (finite_mtc.enabled()) finite_mtc.invalidate(w.tag);
                    if (way_pred.en) way_pred.invalidate(w.tag);
                    if (w.state != WAY_ZERO && w.dirty_mask != 0) {
                        int dirty_b = popcnt8(w.dirty_mask) * 512;
                        if (timed_phase) {
                            int rd_b = (w.state == WAY_UNCOMP)
                                           ? std::max(1, dirty_b / 32)
                                           : std::max(1, (static_cast<int>(w.phys_bytes) + 31) / 32);
                            hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                            pcs[epc].issue_dram(arr_ns + ctrl_extra_ns, w.tag << 12, rd_b, false, row_hits, row_misses, row_conflicts);
                            if (w.state == WAY_COMP) {
                                charge_codec(pcs[epc], arr_ns + ctrl_extra_ns, static_cast<double>(dirty_b), false);
                            }
                            backing_wr_bytes += static_cast<uint64_t>(dirty_b);
                            backing.access(arr_ns, dirty_b, true);
                            flush_bytes_p1 += static_cast<uint64_t>(dirty_b);
                        }
                    }
                }
            }
        }
        ck.reinit_mode(new_mode, false); // 100% EMPTY (COLD)
        last_switch_step[ch] = global_step_ctr;
        if (timed_phase) switches_p1++;
        else switches_p0++;
    };

    const uint64_t eff_stride = static_cast<uint64_t>(std::max(16, drain_stride));
    const uint64_t chunk_dwell_steps = 32768ULL;
    auto maybe_drain_one_chunk = [&](double arr_ns) {
        global_step_ctr++;
        if (timed_phase && (global_step_ctr & 255ULL) == 0) {
            int n_fol = 0, n_q4 = 0;
            for (int c = 0; c < N_CHUNKS; ++c) {
                if (!chunks[c].locked) { n_fol++; if (chunks[c].mode == MODE_Q4) n_q4++; }
            }
            if (n_fol > 0) {
                q4_fol_frac_sum += static_cast<double>(n_q4) / static_cast<double>(n_fol);
                q4_fol_samples++;
            }
        }
        if (!allow_switching || !is_pred_a) return;
        if ((global_step_ctr % eff_stride) != 0) return;
        for (int tries = 0; tries < N_CHUNKS; ++tries) {
            int ch = next_drain_ch;
            next_drain_ch = (next_drain_ch + 1) & (N_CHUNKS - 1);
            if (!chunks[ch].locked && chunks[ch].mode != target_mode) {
                if (last_switch_step[ch] > 0 && (global_step_ctr - last_switch_step[ch]) < chunk_dwell_steps) continue;
                flush_and_switch_chunk(ch, target_mode, arr_ns);
                break;
            }
        }
    };

    struct RoomCost {
        int bk_wr_bytes = 0;
        int hbm_bytes = 0;
    };

    auto compress_one_q4_victim = [&](CacheSet &set, int v_idx, double arr_ns) -> int {
        CacheWay &v = set.ways[v_idx];
        int valid_secs = popcnt8(v.valid_mask);
        int valid_b = valid_secs * 512;
        int total_comp_bursts = 0;
        uint8_t new_sb[8] = {16, 16, 16, 16, 16, 16, 16, 16};
        for (int s = 0; s < 8; ++s) {
            if (v.valid_mask & (1u << s)) {
                uint8_t cb5 = sample_512_bursts((v.tag << 3) | static_cast<uint64_t>(s));
                new_sb[s] = cb5;
                total_comp_bursts += cb5;
            }
        }
        int comp_b = std::min(valid_b, total_comp_bursts * 32);
        double ratio = static_cast<double>(valid_b) / static_cast<double>(std::max(32, comp_b));

        int rd_b = std::max(1, valid_b / 32);
        int hbm_b = rd_b * 32;
        if (timed_phase) {
            int vpc = blk_pc_idx(v.tag, v.tag << 12, false);
            hbm_rd_bursts += static_cast<uint64_t>(rd_b);
            pcs[vpc].issue_dram(arr_ns + ctrl_extra_ns, v.tag << 12, rd_b, false, row_hits, row_misses, row_conflicts);
            charge_codec(pcs[vpc], arr_ns + ctrl_extra_ns, static_cast<double>(valid_b), false);
        }
        if (ratio < 1.15) {
            v.incomp_bypass = 1;
        } else {
            int old_b = v.phys_bytes;
            v.phys_bytes = static_cast<uint16_t>(comp_b);
            for (int s = 0; s < 8; ++s) v.sub_bursts[s] = new_sb[s];
            v.state = WAY_COMP;
            set.used_phys_bytes -= (old_b - comp_b);
            if (way_pred.en) way_pred.invalidate(v.tag);
            int wr_b = std::max(1, comp_b / 32);
            hbm_b += wr_b * 32;
            if (timed_phase) {
                int vpc = blk_pc_idx(v.tag, v.tag << 12, false);
                hbm_wr_bursts += static_cast<uint64_t>(wr_b);
                pcs[vpc].issue_dram(arr_ns + ctrl_extra_ns, v.tag << 12, wr_b, true, row_hits, row_misses, row_conflicts);
            }
        }
        return hbm_b;
    };

    auto make_q4_room = [&](CacheSet &set, int need_bytes, bool need_tag, int exclude_idx,
                            double arr_ns, uint8_t inner_role, int psel_mult) -> RoomCost {
        int guard = 0;
        RoomCost rc{};
        while (((set.max_phys_bytes - set.used_phys_bytes) < need_bytes ||
                (need_tag && set.valid_cnt >= set.max_tags)) && guard++ < 128) {
            int e_idx = set.find_lru_valid(exclude_idx);
            if (do_comp && (!need_tag || set.valid_cnt < set.max_tags)) {
                int v_idx = set.find_lru_compressible_uncomp(exclude_idx);
                bool older_incomp_at_lru = (e_idx >= 0 &&
                                            set.ways[e_idx].state == WAY_UNCOMP &&
                                            set.ways[e_idx].incomp_bypass &&
                                            (v_idx < 0 || set.ways[e_idx].lru < set.ways[v_idx].lru));
                if (v_idx >= 0 && !older_incomp_at_lru) {
                    rc.hbm_bytes += compress_one_q4_victim(set, v_idx, arr_ns);
                    continue;
                }
            }
            if (e_idx < 0) break;
            CacheWay &e = set.ways[e_idx];
            int dirty_b = (e.state != WAY_ZERO && e.dirty_mask != 0) ? (popcnt8(e.dirty_mask) * 512) : 0;
            if (dirty_b > 0) {
                rc.bk_wr_bytes += dirty_b;
                update_inner_psel(psel_q4, inner_role, (dirty_b / 64) * psel_mult);
                int rd_b = (e.state == WAY_UNCOMP)
                               ? std::max(1, dirty_b / 32)
                               : std::max(1, (static_cast<int>(e.phys_bytes) + 31) / 32);
                rc.hbm_bytes += rd_b * 32;
                if (timed_phase) {
                    int epc = blk_pc_idx(e.tag, e.tag << 12, e.state == WAY_UNCOMP);
                    hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                    pcs[epc].issue_dram(arr_ns + ctrl_extra_ns, e.tag << 12, rd_b, false, row_hits, row_misses, row_conflicts);
                    if (e.state == WAY_COMP) charge_codec(pcs[epc], arr_ns + ctrl_extra_ns, static_cast<double>(dirty_b), false);
                    backing_wr_bytes += static_cast<uint64_t>(dirty_b);
                    backing.access(arr_ns, dirty_b, true);
                }
            }
            int epc = blk_pc_idx(e.tag, e.tag << 12, e.state == WAY_UNCOMP);
            if (pcs[epc].tiny_dbc.enabled()) pcs[epc].tiny_dbc.invalidate_page(e.tag);
            if (finite_mtc.enabled()) finite_mtc.invalidate(e.tag);
            if (way_pred.en) way_pred.invalidate(e.tag);
            set.used_phys_bytes -= e.phys_bytes;
            set.valid_cnt--;
            e.valid = 0;
            e.phys_bytes = 0;
            e.valid_mask = 0;
            e.dirty_mask = 0;
        }
        return rc;
    };

    // Real finite 512-entry MTC + serial 4B+1B SameRow tag read for MODE_Q4!
    auto resolve_q4_true_tag = [&](double arr_ns, uint64_t addr, int pc_i,
                                   int n_bursts, bool insert_on_miss, bool &was_mtc_hit) -> double {
        uint64_t page_id = addr >> 12;
        if (timed_phase) mtc_lookups++;
        if (finite_mtc.enabled() && finite_mtc.lookup(page_id)) {
            if (timed_phase) mtc_hits++;
            was_mtc_hit = true;
            return arr_ns + 2.0;
        }
        was_mtc_hit = false;
        double t_tag = arr_ns + 30.0;
        if (timed_phase) {
            uint64_t tag_dram_addr = addr & ~0x7FFFULL; // SameRow Unison co-located tag vector
            hbm_rd_bursts += static_cast<uint64_t>(n_bursts);
            tag_hbm_rd_bursts += static_cast<uint64_t>(n_bursts);
            t_tag = pcs[pc_i].issue_dram(arr_ns, tag_dram_addr, n_bursts, false, row_hits, row_misses, row_conflicts);
        }
        if (insert_on_miss && finite_mtc.enabled()) finite_mtc.insert(page_id);
        return t_tag;
    };

    auto access_mem = [&](double arr_ns, uint64_t addr, bool is_wr, bool is_zero) -> double {
        maybe_drain_one_chunk(arr_ns);

        const int ch = addr_chunk_id(addr);
        ChunkState &ck = chunks[ch];
        const uint64_t line_id   = addr >> 6;
        const uint64_t blk512_id = addr >> 9;
        const uint64_t page_tag  = addr >> 12;

        if (timed_phase) {
            tot_acc++;
            if (is_wr) tot_wr++;
            else tot_rd++;
        }

        // ==================== CHUNK IN MODE_1W64 (Inline ECC, 0% Tag Cap, 1 Access!) ====================
        if (ck.mode == MODE_1W64) {
            uint64_t page_in_core = (line_id >> 6) & ((1ULL << 14) - 1ULL);
            uint64_t line_in_page = line_id & 63ULL;
            uint64_t compact_line = ((page_in_core >> 5) << 6) | line_in_page;
            uint64_t core_tag = line_id >> 20;
            uint64_t h = compact_line + core_tag * 2654435761ULL;
            int s_idx = static_cast<int>(h % static_cast<uint64_t>(ck.n_1w_slots));
            Slot1W64 &sl = ck.slots_1w[s_idx];

            if (sl.valid && sl.line_id == line_id) {
                if (is_wr) sl.dirty = 1;
                if (timed_phase) hit_uncomp++;
                double t_done = arr_ns + 25.0;
                if (timed_phase) {
                    int pc_i = blk_pc_idx(line_id, addr, true);
                    if (is_wr) hbm_wr_bursts += 2;
                    else hbm_rd_bursts += 2;
                    t_done = pcs[pc_i].issue_dram(arr_ns, addr, 2, is_wr, row_hits, row_misses, row_conflicts);
                }
                if (is_pred_a && ch == 0) record_leader_cost(0, 25.0, 64, 0, 0);
                return t_done;
            }

            double tag_probe_ns = 35.0;
            if (timed_phase) {
                int pc_i = blk_pc_idx(line_id, addr, true);
                hbm_rd_bursts += 2;
                double t_tag = pcs[pc_i].issue_dram(arr_ns, addr, 2, false, row_hits, row_misses, row_conflicts);
                tag_probe_ns = std::max(0.0, t_tag - arr_ns);
            }
            int k_eff = inner_k_eff(psel_1w, sl.inner_role);
            if (k_eff >= 2 && !mf_1w.check_and_update(line_id, k_eff)) {
                update_inner_psel(psel_1w, sl.inner_role, 1);
                double t_bk = arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
                if (timed_phase) {
                    backing_misses++;
                    backing_bypasses++;
                    if (is_wr) { backing_wr_bytes += 64; t_bk = backing.access(arr_ns, 64, true); }
                    else { backing_rd_bytes += 64; t_bk = backing.access(arr_ns, 64, false); }
                }
                if (is_pred_a && ch == 0) {
                    record_leader_cost(0, 35.0 + backing.rtt_ns + 64.0 / backing.bw_gbs, 64, is_wr ? 0 : 64, is_wr ? 64 : 0);
                }
                return t_bk + tag_probe_ns;
            }

            update_inner_psel(psel_1w, sl.inner_role, 1);
            double t_bk = arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
            if (timed_phase) {
                backing_misses++;
                backing_rd_bytes += 64;
                t_bk = backing.access(arr_ns, 64, false);
            }
            int dirty_wb_b = 0;
            if (sl.valid && sl.dirty && (sl.line_id & 0xFFFF00000000ULL) != 0xDEAD00000000ULL) {
                dirty_wb_b = 64;
                update_inner_psel(psel_1w, sl.inner_role, 1);
                if (timed_phase) {
                    int epc = blk_pc_idx(sl.line_id, sl.line_id << 6, true);
                    hbm_rd_bursts += 2;
                    pcs[epc].issue_dram(arr_ns, sl.line_id << 6, 2, false, row_hits, row_misses, row_conflicts);
                    backing_wr_bytes += 64;
                    backing.access(arr_ns, 64, true);
                }
            }
            sl.valid = 1;
            sl.line_id = line_id;
            sl.dirty = is_wr ? 1 : 0;
            if (timed_phase) {
                int pc_i = blk_pc_idx(line_id, addr, true);
                hbm_wr_bursts += 2;
                pcs[pc_i].issue_dram(arr_ns, addr, 2, true, row_hits, row_misses, row_conflicts);
            }
            if (is_pred_a && ch == 0) {
                int hbm_b = 64 + 64 + (dirty_wb_b > 0 ? 64 : 0);
                record_leader_cost(0, 35.0 + backing.rtt_ns + 64.0 / backing.bw_gbs, hbm_b, 64, dirty_wb_b);
            }
            return t_bk + tag_probe_ns;
        }

        // ==================== CHUNK IN MODE_Q4 (True-Tag v2: 64T, -4.0% Cap, 512-MTC, 4B+1B SameRow!) ====================
        int sec_idx = static_cast<int>(blk512_id & 7ULL);
        uint8_t sec_bit = static_cast<uint8_t>(1u << sec_idx);

        uint64_t core_tag = page_tag >> 14;
        uint64_t p_hi = (page_tag & ((1ULL << 14) - 1ULL)) >> 5;
        uint64_t h = p_hi + core_tag * 2654435761ULL;
        int q_idx = static_cast<int>(h % static_cast<uint64_t>(ck.n_q4_sets));
        CacheSet &qset = ck.sets_q4[q_idx];

        uint8_t inner_role = qset.duel_role;
        int inner_psel_mult = 1;
        if (is_pred_a && ch == 1 && chunks[2].mode == MODE_1W64) {
            uint64_t pr = splitmix64(page_tag ^ 0x13579BDFULL) & 15ULL;
            if (pr < 2) { inner_role = 1; inner_psel_mult = 4; }
            else if (pr < 4) { inner_role = 2; inner_psel_mult = 4; }
            else inner_role = 0;
        }
        int k_eff = inner_k_eff(psel_q4, inner_role);

        int w_idx = qset.find(page_tag);
        int tpc = blk_pc_idx(page_tag, addr, true);

        if (w_idx >= 0) {
            CacheWay &w = qset.ways[w_idx];
            w.lru = ++lru_clock;

            // 512B sector sub-miss inside resident 4KB tag
            if ((w.valid_mask & sec_bit) == 0) {
                bool mh = false;
                double t_tag = resolve_q4_true_tag(arr_ns, addr, tpc, 4, false, mh);
                double tag_probe_ns = std::max(0.0, t_tag - arr_ns);
                double uncong_tag = mh ? 2.0 : 31.0;
                int tag_hbm_b = mh ? 0 : 128;
                if (k_eff >= 2 && !mf_q4.check_and_update(blk512_id, k_eff)) {
                    update_inner_psel(psel_q4, inner_role, 1 * inner_psel_mult);
                    double t_bk = arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
                    if (timed_phase) {
                        backing_misses++;
                        backing_bypasses++;
                        if (is_wr) { backing_wr_bytes += 64; t_bk = backing.access(arr_ns, 64, true); }
                        else { backing_rd_bytes += 64; t_bk = backing.access(arr_ns, 64, false); }
                    }
                    if (is_pred_a && ch == 1) {
                        record_leader_cost(1, uncong_tag + ucie_rt_ns + backing.rtt_ns + 64.0 / backing.bw_gbs,
                                           tag_hbm_b, is_wr ? 0 : 64, is_wr ? 64 : 0);
                    }
                    return t_bk + tag_probe_ns + ucie_rt_ns;
                }
                if (finite_mtc.enabled()) finite_mtc.insert(page_tag);
                update_inner_psel(psel_q4, inner_role, 8 * inner_psel_mult);
                double t_bk = arr_ns + backing.rtt_ns + 512.0 / backing.bw_gbs;
                if (timed_phase) {
                    backing_misses++;
                    backing_rd_bytes += 512;
                    t_bk = backing.access(arr_ns, 512, false);
                }
                w.valid_mask |= sec_bit;
                if (is_wr) w.dirty_mask |= sec_bit;
                if (w.state == WAY_ZERO) { w.state = WAY_UNCOMP; w.phys_bytes = 0; }
                RoomCost rc{};
                int fill_hbm_b = 0;
                if (w.state == WAY_UNCOMP) {
                    rc = make_q4_room(qset, 512, false, w_idx, arr_ns, inner_role, inner_psel_mult);
                    qset.used_phys_bytes += 512;
                    w.phys_bytes = static_cast<uint16_t>(w.phys_bytes + 512);
                    if (way_pred.en) way_pred.update(page_tag, w_idx);
                    fill_hbm_b = 512;
                    if (timed_phase) {
                        hbm_wr_bursts += 16;
                        pcs[tpc].issue_dram(arr_ns, addr, 16, true, row_hits, row_misses, row_conflicts);
                    }
                } else {
                    uint8_t cb5 = sample_512_bursts(blk512_id);
                    int add_b = static_cast<int>(cb5) * 32;
                    rc = make_q4_room(qset, add_b, false, w_idx, arr_ns, inner_role, inner_psel_mult);
                    qset.used_phys_bytes += add_b;
                    w.phys_bytes = static_cast<uint16_t>(std::min(4096, static_cast<int>(w.phys_bytes) + add_b));
                    w.sub_bursts[sec_idx] = cb5;
                    fill_hbm_b = add_b;
                    if (timed_phase) {
                        int cpc = blk_pc_idx(blk512_id, addr, false);
                        charge_codec(pcs[cpc], arr_ns, 512.0, false);
                        hbm_wr_bursts += static_cast<uint64_t>(cb5);
                        pcs[cpc].issue_dram(arr_ns, addr, cb5, true, row_hits, row_misses, row_conflicts);
                    }
                }
                if (is_pred_a && ch == 1) {
                    record_leader_cost(1, uncong_tag + ucie_rt_ns + backing.rtt_ns + 512.0 / backing.bw_gbs,
                                       tag_hbm_b + fill_hbm_b + rc.hbm_bytes, 512, rc.bk_wr_bytes);
                }
                return t_bk + tag_probe_ns + ucie_rt_ns;
            }

            // Zero-fill
            if (do_comp && is_wr && is_zero && (w.valid_mask == sec_bit || w.state == WAY_ZERO)) {
                bool mh = false;
                double t_tag = resolve_q4_true_tag(arr_ns, addr, tpc, 5, true, mh);
                qset.used_phys_bytes -= w.phys_bytes;
                w.phys_bytes = 0;
                w.state = WAY_ZERO;
                w.valid_mask |= sec_bit;
                w.dirty_mask |= sec_bit;
                w.incomp_bypass = 0;
                if (timed_phase) hit_zero++;
                if (is_pred_a && ch == 1) record_leader_cost(1, (mh ? 2.0 : 32.0) + ucie_rt_ns, mh ? 0 : 160, 0, 0);
                return t_tag + ucie_rt_ns;
            }

            if (w.state == WAY_ZERO) {
                bool mh = false;
                double t_tag = resolve_q4_true_tag(arr_ns, addr, tpc, 5, true, mh);
                if (!is_wr) {
                    if (timed_phase) hit_zero++;
                    if (is_pred_a && ch == 1) record_leader_cost(1, (mh ? 2.0 : 32.0) + ucie_rt_ns, mh ? 0 : 160, 0, 0);
                    return t_tag + ucie_rt_ns;
                }
                int need_b = popcnt8(w.valid_mask) * 512;
                RoomCost rc = make_q4_room(qset, need_b, false, w_idx, arr_ns, inner_role, inner_psel_mult);
                w.phys_bytes = static_cast<uint16_t>(need_b);
                w.state = WAY_UNCOMP;
                w.dirty_mask |= sec_bit;
                qset.used_phys_bytes += need_b;
                if (way_pred.en) way_pred.update(page_tag, w_idx);
                int hbm_b = (mh ? 0 : 160) + 64 + rc.hbm_bytes;
                if (timed_phase) {
                    hit_uncomp++;
                    hbm_wr_bursts += 2;
                    double t_done = pcs[tpc].issue_dram_serial_after(arr_ns, t_tag + 1.2 + 0.5 * ucie_rt_ns, addr, 2, true, row_hits, row_misses, row_conflicts) + 0.5 * ucie_rt_ns;
                    if (is_pred_a && ch == 1) record_leader_cost(1, (mh ? 27.0 : 50.0) + 1.2 + ucie_rt_ns, hbm_b, 0, rc.bk_wr_bytes);
                    return t_done;
                }
                if (is_pred_a && ch == 1) record_leader_cost(1, (mh ? 27.0 : 50.0) + 1.2 + ucie_rt_ns, hbm_b, 0, rc.bk_wr_bytes);
                return arr_ns + 25.0;
            }

            // HOT UNCOMPRESSED HIT (True-Tag v2: finite 512-MTC -> optional 4K WayPred -> serial 4B+1B SameRow!)
            if (w.state == WAY_UNCOMP) {
                if (timed_phase) hit_uncomp++;
                if (is_wr) w.dirty_mask |= sec_bit;
                double hop = 1.2 + ucie_rt_ns;

                // 1) Check finite 512-entry MTC first
                if (finite_mtc.enabled() && finite_mtc.lookup(page_tag)) {
                    if (timed_phase) { mtc_lookups++; mtc_hits++; }
                    double t_done = arr_ns + 27.0 + hop;
                    if (timed_phase) {
                        if (is_wr) hbm_wr_bursts += 2;
                        else hbm_rd_bursts += 2;
                        t_done = pcs[tpc].issue_dram_serial_after(arr_ns, arr_ns + 2.0 + 0.5 * hop, addr, 2, is_wr, row_hits, row_misses, row_conflicts) + 0.5 * hop;
                    }
                    if (is_pred_a && ch == 1) record_leader_cost(1, 27.0 + hop, 64, 0, 0);
                    return t_done;
                }
                if (timed_phase) mtc_lookups++;

                // 2) MTC miss -> check Fair 4K WayPred (if enabled!) for WAY_UNCOMP hot hit!
                if (way_pred.en) {
                    if (timed_phase) wp_lookups++;
                    if (way_pred.predict_match(page_tag, w_idx)) {
                        if (timed_phase) wp_hits++;
                        if (finite_mtc.enabled()) finite_mtc.insert(page_tag);
                        double t_done = arr_ns + (is_wr ? 38.0 : 28.0) + hop;
                        if (timed_phase) {
                            if (is_wr) {
                                hbm_rd_bursts += 1;
                                tag_hbm_rd_bursts += 1;
                                hbm_wr_bursts += 2;
                                double tc = pcs[tpc].issue_dram(arr_ns + 2.0, addr & ~0x7FFFULL, 1, false, row_hits, row_misses, row_conflicts);
                                t_done = pcs[tpc].issue_dram_serial_after(arr_ns, tc + 0.5 * hop, addr, 2, true, row_hits, row_misses, row_conflicts) + 0.5 * hop;
                            } else {
                                hbm_rd_bursts += 3;
                                tag_hbm_rd_bursts += 1;
                                t_done = pcs[tpc].issue_dram(arr_ns + 2.0 + 0.5 * hop, addr, 3, false, row_hits, row_misses, row_conflicts) + 0.5 * hop;
                            }
                        }
                        // Single SameRow HBM access (1B tag-confirm + 2B data = 96 B, zero serial 4B tag delay!)
                        if (is_pred_a && ch == 1) record_leader_cost(1, (is_wr ? 38.0 : 28.0) + hop, 96, 0, 0);
                        return t_done;
                    }
                    way_pred.update(page_tag, w_idx);
                }

                // 3) Full serial 4B+1B SameRow tag read on MTC (+ WayPred) miss
                double t_tag = arr_ns + 30.0;
                if (timed_phase) {
                    uint64_t tag_dram_addr = addr & ~0x7FFFULL;
                    hbm_rd_bursts += 5;
                    tag_hbm_rd_bursts += 5;
                    t_tag = pcs[tpc].issue_dram(arr_ns, tag_dram_addr, 5, false, row_hits, row_misses, row_conflicts);
                }
                if (finite_mtc.enabled()) finite_mtc.insert(page_tag);
                double t_done = t_tag + 20.0 + hop;
                if (timed_phase) {
                    if (is_wr) hbm_wr_bursts += 2;
                    else hbm_rd_bursts += 2;
                    t_done = pcs[tpc].issue_dram_serial_after(arr_ns, t_tag + 0.5 * hop, addr, 2, is_wr, row_hits, row_misses, row_conflicts) + 0.5 * hop;
                }
                // Honest True-Tag miss-path cost: 5B tag + 2B data = 224 B HBM, 32 + 17 = 49ns + hop!
                if (is_pred_a && ch == 1) record_leader_cost(1, 49.0 + hop, 224, 0, 0);
                return t_done;
            }

            // COLD COMPRESSED HIT (16KB/PC Write-Back DBC -> True-Tag v2 4B+1B + zsmalloc slab + 68ns D2 decode!)
            if (timed_phase) hit_comp++;
            if (is_wr) w.dirty_mask |= sec_bit;
            int cpc = blk_pc_idx(blk512_id, addr, false);
            PcState &pc = pcs[cpc];
            if (pc.tiny_dbc.enabled()) {
                if (timed_phase) tiny_dbc_lookups++;
                if (pc.tiny_dbc.lookup(blk512_id)) {
                    if (timed_phase) tiny_dbc_hits++;
                    if (is_pred_a && ch == 1) record_leader_cost(1, 2.0 + ucie_rt_ns, 0, 0, 0);
                    return arr_ns + 2.0 + ucie_rt_ns;
                }
            }

            int cb = std::max<int>(1, w.sub_bursts[sec_idx]);
            bool mh = false;
            double t_tag = resolve_q4_true_tag(arr_ns, addr, tpc, 5, true, mh);
            double t_done = t_tag + 25.0 + ctrl_extra_ns + codec_dec_ns + ucie_rt_ns;
            RoomCost wr_rc{};
            if (timed_phase) {
                double dep_t = t_tag + ctrl_extra_ns + 0.5 * ucie_rt_ns;
                uint64_t comp_dram_addr = addr ^ 0x08000000ULL;
                hbm_rd_bursts += static_cast<uint64_t>(cb);
                double t_dram = pc.issue_dram_serial_after(arr_ns, dep_t, comp_dram_addr, cb, false, row_hits, row_misses, row_conflicts);
                double t_dec = std::max(t_dram + codec_dec_ns, charge_codec(pc, arr_ns, 512.0, true));
                if (placement_id == 1) {
                    double ext_x = 16.0;
                    double es = std::max(arr_ns, pc.ext_bus_free_ns);
                    pc.ext_bus_free_ns = es + ext_x;
                    t_dec = std::max(t_dec + ext_x, es + ext_x);
                }
                if (is_wr) {
                    double bg_t = arr_ns + ctrl_extra_ns;
                    charge_codec(pc, bg_t, 512.0, false);
                    hbm_wr_bursts += static_cast<uint64_t>(cb);
                    pc.issue_dram(bg_t, comp_dram_addr, cb, true, row_hits, row_misses, row_conflicts);
                    uint8_t new_cb5 = sample_512_bursts(blk512_id ^ (tot_wr * 0x517cc1b7ULL));
                    if (new_cb5 > w.sub_bursts[sec_idx]) {
                        int grow = static_cast<int>(new_cb5 - w.sub_bursts[sec_idx]) * 32;
                        int capped = std::min(4096 - static_cast<int>(w.phys_bytes), grow);
                        if (capped > 0) {
                            wr_rc = make_q4_room(qset, capped, false, w_idx, arr_ns, inner_role, inner_psel_mult);
                            qset.used_phys_bytes += capped;
                            w.phys_bytes = static_cast<uint16_t>(w.phys_bytes + capped);
                        }
                        w.sub_bursts[sec_idx] = new_cb5;
                    }
                }
                t_done = t_dec + 0.5 * ucie_rt_ns;
            }
            if (pc.tiny_dbc.enabled()) pc.tiny_dbc.insert(blk512_id);
            // Cold-decode ROB-head penalty: 1.5x weight on DBC-miss decode latency!
            double uncong_dec_hit = (mh ? 2.0 : 32.0) + 32.0 + ctrl_extra_ns + 1.5 * codec_dec_ns + ucie_rt_ns;
            int dec_hbm_b = (mh ? 0 : 160) + cb * 32 + (is_wr ? cb * 32 : 0) + wr_rc.hbm_bytes;
            if (is_pred_a && ch == 1) record_leader_cost(1, uncong_dec_hit, dec_hbm_b, 0, wr_rc.bk_wr_bytes);
            return t_done;
        }

        // Q4 TAG MISS
        bool mh = false;
        double t_tag = resolve_q4_true_tag(arr_ns, addr, tpc, 4, false, mh);
        double tag_probe_ns = std::max(0.0, t_tag - arr_ns);
        double uncong_tag = mh ? 2.0 : 31.0;
        int tag_hbm_b = mh ? 0 : 128;

        if (k_eff >= 2 && !mf_q4.check_and_update(blk512_id, k_eff)) {
            update_inner_psel(psel_q4, inner_role, 1 * inner_psel_mult);
            double t_bk = arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
            if (timed_phase) {
                backing_misses++;
                backing_bypasses++;
                if (is_wr) { backing_wr_bytes += 64; t_bk = backing.access(arr_ns, 64, true); }
                else { backing_rd_bytes += 64; t_bk = backing.access(arr_ns, 64, false); }
            }
            if (is_pred_a && ch == 1) {
                record_leader_cost(1, uncong_tag + ucie_rt_ns + backing.rtt_ns + 64.0 / backing.bw_gbs,
                                   tag_hbm_b, is_wr ? 0 : 64, is_wr ? 64 : 0);
            }
            return t_bk + tag_probe_ns + ucie_rt_ns;
        }
        if (finite_mtc.enabled()) finite_mtc.insert(page_tag);
        update_inner_psel(psel_q4, inner_role, 8 * inner_psel_mult);
        double t_bk = arr_ns + backing.rtt_ns + 512.0 / backing.bw_gbs;
        if (timed_phase) {
            backing_misses++;
            backing_rd_bytes += 512;
            t_bk = backing.access(arr_ns, 512, false);
        }
        uint8_t new_state = WAY_UNCOMP;
        int need_bytes = 512;
        if (do_comp && is_wr && is_zero) { new_state = WAY_ZERO; need_bytes = 0; }

        RoomCost rc = make_q4_room(qset, need_bytes, true, -1, arr_ns, inner_role, inner_psel_mult);
        int slot = qset.find_free_slot();
        if (slot >= 0) {
            CacheWay &nw = qset.ways[slot];
            nw.valid = 1;
            nw.tag = page_tag;
            nw.lru = ++lru_clock;
            nw.state = new_state;
            nw.phys_bytes = static_cast<uint16_t>(need_bytes);
            nw.valid_mask = sec_bit;
            nw.dirty_mask = is_wr ? sec_bit : 0;
            nw.incomp_bypass = 0;
            for (int s = 0; s < 8; ++s) nw.sub_bursts[s] = 16;
            qset.used_phys_bytes += need_bytes;
            qset.valid_cnt++;
            if (way_pred.en && new_state == WAY_UNCOMP) way_pred.update(page_tag, slot);
        }
        if (timed_phase && need_bytes > 0) {
            hbm_wr_bursts += 16;
            pcs[tpc].issue_dram(arr_ns, addr, 16, true, row_hits, row_misses, row_conflicts);
        }
        if (is_pred_a && ch == 1) {
            record_leader_cost(1, uncong_tag + ucie_rt_ns + backing.rtt_ns + 512.0 / backing.bw_gbs,
                               tag_hbm_b + (need_bytes > 0 ? 512 : 0) + rc.hbm_bytes, 512, rc.bk_wr_bytes);
        }
        return t_bk + tag_probe_ns + ucie_rt_ns;
    };

    // PASS 0: 3-Epoch Leader Warmup (Static) OR 6-Epoch Steady-State Convergence (DualMode)
    timed_phase = false;
    const int n_wp = is_pred_a ? 6 : 3;
    const int pred_start_wp = is_pred_a ? 3 : 99;
    for (int wp = 0; wp < n_wp; ++wp) {
        if (wp > 0) { mf_1w.reset(); mf_q4.reset(); }
        if (wp == pred_start_wp) {
            psel_mode = 256;
            target_mode = start_mode;
            l0_lat_sum = l1_lat_sum = 0.0;
            l0_hbm_sum = l1_hbm_sum = 0.0;
            l0_bk_rd_sum = l1_bk_rd_sum = 0.0;
            l0_bk_wr_sum = l1_bk_wr_sum = 0.0;
            l0_acc_cnt = l1_acc_cnt = 0;
        }
        allow_switching = (wp >= pred_start_wp);
        for (uint32_t i = 0; i < active_len; ++i) {
            for (int c = 0; c < n_cores; ++c) {
                size_t idx = static_cast<size_t>(c) * seg_len + i;
                access_mem(0.0, all_addrs[idx], all_is_wr[idx] != 0, all_is_zero ? (all_is_zero[idx] != 0) : false);
            }
        }
    }
    const int pred_p0 = psel_mode;

    for (int p = 0; p < N_PC; ++p) pcs[p].init(do_comp ? dbc_512_kb_per_pc : 0);
    backing.rd_free_ns = 0.0;
    backing.wr_free_ns = 0.0;
    mf_1w.reset();
    mf_q4.reset();
    global_step_ctr = 0;
    next_drain_ch = 0;
    last_switch_step.fill(0);
    allow_switching = is_pred_a;
    timed_phase = true;

    // PASS 1: 64-Core SimpleO3 with LIVE Controller-Measured MLP_live!
    std::vector<SimpleO3Core> cores(n_cores);
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        cores[c].init(512, 4, 32, expected_insts_per_core,
                      all_addrs + off, all_is_wr + off, all_bubbles + off,
                      all_is_zero ? (all_is_zero + off) : nullptr, active_len);
    }

    struct CoreEv {
        int64_t cyc; int cid;
        bool operator>(const CoreEv &o) const { return (cyc != o.cyc) ? (cyc > o.cyc) : (cid > o.cid); }
    };
    std::priority_queue<CoreEv, std::vector<CoreEv>, std::greater<CoreEv>> evq;
    for (int c = 0; c < n_cores; ++c) evq.push({0, c});

    int cores_done = 0;
    int64_t live_inflight = 0;
    double mlp_win_sum = 0.0;
    uint32_t mlp_win_cnt = 0;

    while (!evq.empty() && cores_done < n_cores) {
        CoreEv ev = evq.top(); evq.pop();
        int64_t clk = ev.cyc;
        SimpleO3Core &core = cores[ev.cid];
        if (core.done) continue;

        live_inflight -= core.drain_completions(clk);
        if (live_inflight < 0) live_inflight = 0;
        core.retire(clk);
        if (core.done) {
            live_inflight = std::max<int64_t>(0, live_inflight - core.mshr_used);
            cores_done++;
            continue;
        }

        int inserted = 0;
        while (core.cur_bub > 0 && inserted < core.width && core.load < core.rob_depth) {
            core.insert_rob(1, UINT64_MAX);
            inserted++; core.cur_bub--;
        }

        bool stalled = (core.cur_bub > 0 && core.load >= core.rob_depth);
        if (core.cur_bub == 0) {
            if (core.cur_ld != -1) {
                if (inserted < core.width && core.load < core.rob_depth) {
                    uint64_t ld_a = static_cast<uint64_t>(core.cur_ld);
                    int64_t pf_c = core.check_pf_hit(ld_a & ~63ULL);
                    if (pf_c > 0) {
                        core.insert_rob(0, ld_a);
                        core.pending.push({std::max(clk + 12, pf_c), ld_a, 0});
                        core.load_next_record();
                    } else if (core.mshr_used < core.max_mshrs) {
                        double arr_ns = static_cast<double>(clk + 12) * ns_per_cyc;
                        double done_ns = access_mem(arr_ns, ld_a, false, false);
                        if ((lat_ctr++ & 7ULL) == 0 && rd_lats.size() < 65536) rd_lats.push_back(done_ns - arr_ns);
                        int64_t dcyc = std::max(clk + 13, static_cast<int64_t>(std::llround(done_ns * cyc_per_ns)));
                        core.insert_rob(0, ld_a);
                        core.pending.push({dcyc, ld_a, 1});
                        core.mshr_used++;
                        live_inflight++;

                        // Update live controller-measured MLP_live!
                        double cur_mlp = static_cast<double>(live_inflight) / static_cast<double>(std::max(1, n_cores - cores_done));
                        mlp_p1_sum += cur_mlp;
                        mlp_p1_cnt++;
                        mlp_win_sum += cur_mlp;
                        if (++mlp_win_cnt >= 64) {
                            double w_mlp = mlp_win_sum / static_cast<double>(mlp_win_cnt);
                            mlp_live = std::max(2.0, std::min(32.0, 0.5 * mlp_live + 0.5 * w_mlp));
                            mlp_win_sum = 0.0;
                            mlp_win_cnt = 0;
                        }

                        uint64_t cur_ln = ld_a & ~63ULL;
                        int64_t stride = static_cast<int64_t>(cur_ln) - static_cast<int64_t>(core.last_pf_addr);
                        if (stride != 0 && std::abs(stride) <= 256 && stride == core.last_stride)
                            core.stride_conf = std::min(3, core.stride_conf + 1);
                        else { core.last_stride = stride; core.stride_conf = 0; }
                        core.last_pf_addr = cur_ln;
                        if (core.stride_conf >= 1) {
                            for (int d = 1; d <= 2; ++d) {
                                uint64_t pf_a = static_cast<uint64_t>(static_cast<int64_t>(cur_ln) + d * stride);
                                if ((pf_a >> 12) == (cur_ln >> 12) && core.check_pf_hit(pf_a) < 0) {
                                    double pfd = access_mem(arr_ns + d * 1.0, pf_a, false, false);
                                    core.record_pf(pf_a, static_cast<int64_t>(std::llround(pfd * cyc_per_ns)));
                                }
                            }
                        }
                        core.load_next_record();
                    } else { stalled = true; }
                } else { stalled = true; }
            } else if (core.cur_st != -1) {
                if (inserted < core.width && core.load < core.rob_depth) {
                    double arr_ns = static_cast<double>(clk + 12) * ns_per_cyc;
                    access_mem(arr_ns, static_cast<uint64_t>(core.cur_st), true, core.cur_st_zero != 0);
                    core.insert_rob(1, UINT64_MAX);
                    core.load_next_record();
                } else { stalled = true; }
            }
        }

        int64_t next_c = clk + 1;
        bool rob_blocked = (core.load > 0 && !core.ready[core.tail]);
        if (stalled && rob_blocked && !core.pending.empty()) {
            next_c = std::max(clk + 1, core.pending.top().cyc);
        } else if (core.cur_bub >= 8 && !rob_blocked) {
            int64_t rem_insts = core.target_insts - core.inst_retired - core.load;
            int64_t max_skip = std::min<int64_t>(core.cur_bub / core.width, rem_insts / core.width);
            if (!core.pending.empty()) {
                int64_t until_pend = std::max<int64_t>(0, core.pending.top().cyc - clk);
                int rdy_run = 0, idx = core.tail;
                while (rdy_run < core.load && core.ready[idx]) {
                    rdy_run++;
                    if (++idx == core.rob_depth) idx = 0;
                }
                int64_t cap_rdy = (rdy_run == core.load) ? until_pend : std::min<int64_t>(until_pend, rdy_run / core.width);
                max_skip = std::min(max_skip, cap_rdy);
            }
            if (max_skip > 1) {
                int64_t adv = max_skip - 1;
                core.cur_bub -= static_cast<int32_t>(adv * core.width);
                core.inst_retired += adv * core.width;
                next_c = clk + adv + 1;
            }
        }
        evq.push({next_c, ev.cid});
    }

    int n_fol_final = 0, n_fol_q4 = 0;
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        if (!chunks[ch].locked) {
            n_fol_final++;
            if (chunks[ch].mode == MODE_Q4) n_fol_q4++;
        }
    }
    double final_q4_pct = (n_fol_final > 0)
                              ? (100.0 * static_cast<double>(n_fol_q4) / static_cast<double>(n_fol_final))
                              : (pred_mode == 1 ? 100.0 : 0.0);
    double mean_q4_pct = (q4_fol_samples > 0)
                             ? (100.0 * q4_fol_frac_sum / static_cast<double>(q4_fol_samples))
                             : final_q4_pct;

    double sum_ipc = 0.0;
    int64_t max_cyc = 1;
    for (const auto &core : cores) {
        int64_t c = std::max<int64_t>(1, core.recorded_cyc);
        sum_ipc += static_cast<double>(core.inst_retired) / static_cast<double>(c);
        if (c > max_cyc) max_cyc = c;
    }
    double sim_ns = std::max(1.0, static_cast<double>(max_cyc) * ns_per_cyc);
    double bk_rd_span_ns = std::max(sim_ns, backing.rd_free_ns);
    double bk_wr_span_ns = std::max(sim_ns, backing.wr_free_ns);

    double mean_lat = 0.0, p99_lat = 0.0;
    if (!rd_lats.empty()) {
        double s = 0.0;
        for (double v : rd_lats) s += v;
        mean_lat = s / rd_lats.size();
        std::sort(rd_lats.begin(), rd_lats.end());
        p99_lat = rd_lats[static_cast<size_t>(0.99 * (rd_lats.size() - 1))];
    }

    uint64_t phys_rd_b = hbm_rd_bursts * 32ULL;
    uint64_t phys_wr_b = hbm_wr_bursts * 32ULL;
    uint64_t acc_denom = std::max<uint64_t>(1, tot_acc);

    out->agg_ipc = sum_ipc;
    out->ipc_per_core = sum_ipc / std::max(1, n_cores);
    out->sim_time_ns = sim_ns;
    out->avg_read_lat_ns = mean_lat;
    out->p99_read_lat_ns = p99_lat;
    out->hbm_read_bw_gbs = static_cast<double>(phys_rd_b) / sim_ns;
    out->hbm_write_bw_gbs = static_cast<double>(phys_wr_b) / sim_ns;
    out->hbm_total_phys_bw_gbs = static_cast<double>(phys_rd_b + phys_wr_b) / sim_ns;
    out->backing_rd_bw_gbs = static_cast<double>(backing_rd_bytes) / bk_rd_span_ns;
    out->backing_wr_bw_gbs = static_cast<double>(backing_wr_bytes) / bk_wr_span_ns;
    out->backing_total_bw_gbs = out->backing_rd_bw_gbs + out->backing_wr_bw_gbs;
    out->backing_miss_rate_pct = 100.0 * static_cast<double>(backing_misses) / static_cast<double>(acc_denom);
    out->backing_bypass_pct = 100.0 * static_cast<double>(backing_bypasses) / static_cast<double>(acc_denom);
    out->dram_cache_hit_pct = 100.0 - out->backing_miss_rate_pct;
    out->hot_uncomp_hit_pct = 100.0 * static_cast<double>(hit_uncomp) / static_cast<double>(acc_denom);
    out->cold_comp_hit_pct = 100.0 * static_cast<double>(hit_comp) / static_cast<double>(acc_denom);
    out->tiny_dbc_hit_pct = tiny_dbc_lookups ? (100.0 * static_cast<double>(tiny_dbc_hits) / static_cast<double>(tiny_dbc_lookups)) : 0.0;
    out->mtc_hit_pct = mtc_lookups ? (100.0 * static_cast<double>(mtc_hits) / static_cast<double>(mtc_lookups)) : 0.0;
    out->waypred_hit_pct = wp_lookups ? (100.0 * static_cast<double>(wp_hits) / static_cast<double>(wp_lookups)) : 0.0;
    out->mean_mlp_live = mlp_p1_cnt ? (mlp_p1_sum / static_cast<double>(mlp_p1_cnt)) : mlp_live;
    out->final_q4_follower_pct = final_q4_pct;
    out->mean_q4_follower_pct = mean_q4_pct;
    out->pred_counter_after_p0 = pred_p0;
    out->pred_counter_final = psel_mode;
    out->total_accesses = tot_acc;
    out->backing_misses = backing_misses;
    out->codec_ops = codec_ops;
    out->mtc_lookups = mtc_lookups;
    out->mtc_hits = mtc_hits;
    out->mtc_entries = static_cast<uint32_t>(finite_mtc.total_entries);
    out->tag_hbm_rd_bursts = tag_hbm_rd_bursts;
    out->chunk_switches_p0 = switches_p0;
    out->chunk_switches_p1 = switches_p1;
    out->chunk_flush_bytes_p1 = flush_bytes_p1;
    out->cache_total_phys_bytes = actual_total_phys_bytes;
    out->cache_num_sets = tot_q4_sets;
}

} // extern "C"
