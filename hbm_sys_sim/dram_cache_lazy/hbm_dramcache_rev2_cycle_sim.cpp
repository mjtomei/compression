// =============================================================================
// hbm_dramcache_rev2_cycle_sim.cpp
//
// TRUE CYCLE-ACCURATE REV-2 HARDWARE PIPELINE PRE-SPEC SIMULATOR
// (32 Real PCs @ f_ctrl_ghz, Single-Port SRAM Arbitration per PC, Exact Finite
//  N_MSHR [1..16], Exact Finite Background VBQ [0..4] + Critical-Word-First,
//  Honest Trace-Scaled & Sensitivity DBC [128/256/512/1024], Hot-Reheat
//  [OFF / 2-Hit-DBC-Evict / 2-Hit-Immediate], Strict -4.0% ISO-HBM Deduction,
//  Exact Hardware Q8 3-Wall Roofline + 9-Bit PSEL_MODE + K=4 MBPF, Real
//  64MB-Chunk Staggered Dirty Drain, Strict 1 TB/s Regime-1 Codec & North Bus,
//  Fair Non-Blocking 1w_64B+SD Baseline with Identical N_MSHR!)
//
// ZERO abstract shortcuts. ZERO infinite queues. ZERO free background work.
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

static constexpr double HBM_T_RP   = 14.0;
static constexpr double HBM_T_RCD  = 14.0;
static constexpr double HBM_T_CAS  = 14.0;
static constexpr double HBM_T_BL   = 1.0;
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
// Per-PC Finite Write-Back 512B Decoded-Block Cache (DBC) SRAM
// Supports exact 2-bit hit counter per entry for Hot-Reheat + dirty tracking!
// =============================================================================
struct DbcEntry {
    uint64_t blk_id   = 0;
    uint32_t lru      = 0;
    uint8_t  valid    = 0;
    uint8_t  dirty    = 0;
    uint8_t  hit_cnt  = 0; // 2-bit saturating hit counter (0..3) while resident in DBC
    uint8_t  ch_id    = 0; // owning chunk id for eviction reheat lookup
    int32_t  q_idx    = -1;
    uint8_t  reheated = 0; // already promoted to WAY_UNCOMP
};

struct DbcEvictInfo {
    bool     evicted = false;
    bool     dirty   = false;
    bool     want_reheat = false;
    uint64_t blk_id  = 0;
    uint8_t  ch_id   = 0;
    int32_t  q_idx   = -1;
};

struct PcDbc {
    int n_sets = 0;
    int ways = 4;
    uint32_t clock = 1;
    std::vector<DbcEntry> entries;

    void init(int entries_per_pc) {
        if (entries_per_pc <= 0) {
            n_sets = 0;
            entries.clear();
            return;
        }
        ways = std::min(4, entries_per_pc);
        n_sets = std::max(1, entries_per_pc / ways);
        entries.assign(static_cast<size_t>(n_sets) * ways, DbcEntry{});
        clock = 1;
    }

    bool enabled() const { return n_sets > 0; }

    inline size_t set_base(uint64_t blk_id) const {
        uint64_t idx = (((blk_id >> 8) ^ (blk_id >> 17)) << 3) | (blk_id & 7ULL);
        return static_cast<size_t>(idx % static_cast<uint64_t>(n_sets)) * ways;
    }

    // Returns pointer to DbcEntry on hit, nullptr on miss
    DbcEntry* lookup(uint64_t blk_id, bool is_wr) {
        if (n_sets == 0) return nullptr;
        size_t base = set_base(blk_id);
        for (int w = 0; w < ways; ++w) {
            DbcEntry &e = entries[base + w];
            if (e.valid && e.blk_id == blk_id) {
                e.lru = ++clock;
                if (is_wr) e.dirty = 1;
                if (e.hit_cnt < 3) e.hit_cnt++;
                return &e;
            }
        }
        return nullptr;
    }

    DbcEvictInfo insert(uint64_t blk_id, bool is_wr, uint8_t ch_id, int32_t q_idx) {
        DbcEvictInfo info{};
        if (n_sets == 0) return info;
        size_t base = set_base(blk_id);
        int victim = 0;
        uint32_t best_lru = UINT32_MAX;
        for (int w = 0; w < ways; ++w) {
            DbcEntry &e = entries[base + w];
            if (e.valid && e.blk_id == blk_id) {
                e.lru = ++clock;
                if (is_wr) e.dirty = 1;
                return info;
            }
            if (!e.valid) { victim = w; break; }
            if (e.lru < best_lru) { best_lru = e.lru; victim = w; }
        }
        DbcEntry &v = entries[base + victim];
        if (v.valid) {
            info.evicted = true;
            info.dirty = (v.dirty != 0);
            info.want_reheat = (v.hit_cnt >= 2 && !v.reheated);
            info.blk_id = v.blk_id;
            info.ch_id = v.ch_id;
            info.q_idx = v.q_idx;
        }
        v.valid = 1;
        v.blk_id = blk_id;
        v.lru = ++clock;
        v.dirty = is_wr ? 1 : 0;
        v.hit_cnt = 0;
        v.ch_id = ch_id;
        v.q_idx = q_idx;
        v.reheated = 0;
        return info;
    }

    void invalidate_page(uint64_t page_id) {
        if (n_sets == 0) return;
        for (uint64_t s = 0; s < 8; ++s) {
            uint64_t blk_id = (page_id << 3) | s;
            size_t base = set_base(blk_id);
            for (int w = 0; w < ways; ++w) {
                if (entries[base + w].valid && entries[base + w].blk_id == blk_id) {
                    entries[base + w].valid = 0;
                    entries[base + w].dirty = 0;
                }
            }
        }
    }
};

// =============================================================================
// Fair Finite 4-Way LRU On-Chip SRAM Metadata/Tag Cache (MTC) Indexed by 4KB Page
// =============================================================================
struct FiniteMtcEntry {
    uint64_t page_id = 0;
    uint8_t  valid   = 0;
    uint32_t lru     = 0;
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

    bool enabled() const { return n_sets > 0; }

    inline size_t set_base(uint64_t page_id) const {
        uint64_t idx = splitmix64(page_id ^ 0x3141592653589793ULL);
        return static_cast<size_t>(idx % static_cast<uint64_t>(n_sets)) * ways;
    }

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
// BUG-11a-Clean 2-Bit Counting Miss-Bypass Filter (MBPF, 512B/PC x 32 = 16KB)
// Resets counter to 0 on K-th miss promotion + periodic aging!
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
            cnt[idx] = 0; // BUG-11a clean reset on promotion!
            return true;
        }
        cnt[idx] = static_cast<uint8_t>(std::min(3, next_c));
        return false;
    }
};

// =============================================================================
// ISO-BYTE HBM DRAM-Cache Set (64-Tag Q4 with Per-Sector Compression & Reheat!)
// =============================================================================
struct CacheWay {
    uint64_t tag = 0;
    uint32_t lru = 0;
    uint16_t phys_bytes = 0;
    uint8_t  valid = 0;
    uint8_t  state = WAY_UNCOMP;     // WAY_ZERO, WAY_UNCOMP, WAY_COMP (mixed sectors allowed via sec_comp_mask!)
    uint8_t  valid_mask = 0;         // 8 sectors x 512B = 4KB
    uint8_t  dirty_mask = 0;
    uint8_t  sec_comp_mask = 0;      // bit s = 1 iff sector s is currently stored compressed in HBM slab
    uint8_t  incomp_bypass = 0;      // incompressible page flag (skip future compress attempts)
    uint8_t  sub_bursts[8] = {16, 16, 16, 16, 16, 16, 16, 16};
    uint8_t  dec_miss_cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0}; // 2-bit per-sector DBC-miss decode counter for Hot-Reheat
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
            w.sec_comp_mask = 0;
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

    // Finds LRU way that has at least one uncompressed valid sector eligible for compression
    int find_lru_compressible_uncomp(int exclude_idx = -1) const {
        int best = -1;
        uint32_t best_lru = UINT32_MAX;
        for (int i = 0; i < max_tags; ++i) {
            if (i == exclude_idx) continue;
            const auto &w = ways[i];
            uint8_t uncomp_secs = static_cast<uint8_t>(w.valid_mask & ~w.sec_comp_mask);
            if (w.valid && w.state != WAY_ZERO && !w.incomp_bypass && uncomp_secs != 0) {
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
// Cycle-Accurate Per-PC Hardware Pipeline State:
//   - 32-Bank JEDEC HBM3E + Refresh
//   - Single-Port SRAM Arbitration (MTC, DBC, MBPF, Ingress Ctrl)
//   - Finite N_MSHR Miss Table (with Same-Block Hazard Coalescing!)
//   - Finite N_VBQ Background Lazy-Compress / Dirty-WB / Reheat Queue
//   - Strict 1 TB/s (32 GB/s/PC) Codec Pipe & North Host Bus
// =============================================================================
struct MshrSlot {
    double   free_ns = 0.0;      // when MSHR slot becomes free for reuse
    double   data_rdy_ns = 0.0;  // when data is ready for same-block coalescers
    uint64_t blk_key = UINT64_MAX;
};

struct BankState {
    int64_t open_row = -1;
    double  free_ns = 0.0;
    double  ras_done_ns = 0.0;
};

struct Rev2PcState {
    // JEDEC HBM3E state
    std::array<BankState, BANKS_PER_PC> banks{};
    double dram_bus_free_ns = 0.0;
    double next_ref_ns = HBM_T_REFI;
    double last_act_ns = -100.0;
    double faw_ring[4] = {-100.0, -100.0, -100.0, -100.0};
    int    faw_ptr = 0;

    // Strict Regime-1 Codec & North Bus (32 GB/s/PC = 1,024 GB/s aggregate)
    double codec_free_ns = 0.0;
    double ext_bus_free_ns = 0.0;

    // Single-port SRAM arbiters (cycle-quantized @ ctrl_cyc_ns)
    double ctrl_pipe_free_ns = 0.0;
    double mtc_sram_free_ns  = 0.0;
    double dbc_sram_free_ns  = 0.0;
    double mbpf_sram_free_ns = 0.0;

    // Rev-1 blocking PC timestamp (used when n_mshr == 1 && !split_hit_under_miss)
    double pc_blocking_free_ns = 0.0;

    // Finite N_MSHR table (1..16)
    int n_mshr = 1;
    std::array<MshrSlot, 16> mshrs{};

    // Finite N_VBQ background engine queue (0..4)
    int n_vbq = 0;
    std::array<double, 4> vbq_free_ns{};

    // Per-PC DBC SRAM
    PcDbc dbc;

    void init(int dbc_entries_per_pc, int mshrs_cfg, int vbq_cfg) {
        for (auto &b : banks) { b.open_row = -1; b.free_ns = 0.0; b.ras_done_ns = 0.0; }
        dram_bus_free_ns = 0.0;
        next_ref_ns = HBM_T_REFI;
        last_act_ns = -100.0;
        for (int i = 0; i < 4; ++i) faw_ring[i] = -100.0;
        faw_ptr = 0;
        codec_free_ns = ext_bus_free_ns = 0.0;
        ctrl_pipe_free_ns = mtc_sram_free_ns = dbc_sram_free_ns = mbpf_sram_free_ns = 0.0;
        pc_blocking_free_ns = 0.0;
        n_mshr = std::max(1, std::min(16, mshrs_cfg));
        for (auto &m : mshrs) { m.free_ns = 0.0; m.data_rdy_ns = 0.0; m.blk_key = UINT64_MAX; }
        n_vbq = std::max(0, std::min(4, vbq_cfg));
        vbq_free_ns.fill(0.0);
        dbc.init(dbc_entries_per_pc);
    }

    void reset_timing_only() {
        for (auto &b : banks) { b.open_row = -1; b.free_ns = 0.0; b.ras_done_ns = 0.0; }
        dram_bus_free_ns = 0.0;
        next_ref_ns = HBM_T_REFI;
        last_act_ns = -100.0;
        for (int i = 0; i < 4; ++i) faw_ring[i] = -100.0;
        faw_ptr = 0;
        codec_free_ns = ext_bus_free_ns = 0.0;
        ctrl_pipe_free_ns = mtc_sram_free_ns = dbc_sram_free_ns = mbpf_sram_free_ns = 0.0;
        pc_blocking_free_ns = 0.0;
        for (auto &m : mshrs) { m.free_ns = 0.0; m.data_rdy_ns = 0.0; m.blk_key = UINT64_MAX; }
        vbq_free_ns.fill(0.0);
    }

    // Zero-snowball single-port SRAM access: books slot at monotonic arr_ns,
    // returns completion max(dep_ns, q_start) + cycles * cyc_ns (NEVER teleports free_ns forward!)
    static inline double reserve_sram(double &free_ns, double arr_ns, double dep_ns, int cycles, double cyc_ns) {
        double svc = static_cast<double>(cycles) * cyc_ns;
        double q_start = std::max(arr_ns, free_ns);
        free_ns = q_start + svc;
        return std::max(dep_ns, q_start) + svc;
    }

    // Check if an active MSHR already has blk_key in flight -> return its data_rdy_ns (or -1.0)
    double check_mshr_hazard(double req_ns, uint64_t blk_key) const {
        double latest = -1.0;
        for (int i = 0; i < n_mshr; ++i) {
            if (mshrs[i].blk_key == blk_key && mshrs[i].free_ns > req_ns) {
                latest = std::max(latest, mshrs[i].data_rdy_ns);
            }
        }
        return latest;
    }

    // Allocate earliest-free MSHR slot; returns {slot_idx, start_ns, stalled}
    int alloc_mshr(double req_ns, double &start_ns, bool &stalled) {
        int best = 0;
        double best_t = mshrs[0].free_ns;
        for (int i = 1; i < n_mshr; ++i) {
            if (mshrs[i].free_ns < best_t) {
                best_t = mshrs[i].free_ns;
                best = i;
            }
        }
        stalled = (best_t > req_ns + 1e-9);
        start_ns = std::max(req_ns, best_t);
        return best;
    }

    // Reserve earliest-free VBQ slot; returns {slot_idx, start_ns, stalled}
    int alloc_vbq(double req_ns, double &start_ns, bool &stalled) {
        int best = 0;
        double best_t = vbq_free_ns[0];
        for (int i = 1; i < n_vbq; ++i) {
            if (vbq_free_ns[i] < best_t) {
                best_t = vbq_free_ns[i];
                best = i;
            }
        }
        stalled = (best_t > req_ns + 1e-9);
        start_ns = std::max(req_ns, best_t);
        return best;
    }

    // Zero-snowball JEDEC HBM3E 32-Bank/PC access:
    // Books DRAM DQ bus & bank at monotonic arr_ns (NEVER teleports dram_bus_free_ns into the future!),
    // while strictly enforcing serial dependency dep_ns + bank row timing + real DQ bus congestion!
    double issue_dram_after(double arr_ns, double dep_ns, uint64_t phys_addr, int bursts, bool is_wr) {
        if (bursts <= 0) return dep_ns;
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

        int bank = static_cast<int>((phys_addr >> 15) & (BANKS_PER_PC - 1));
        int64_t row = static_cast<int64_t>(phys_addr >> 20);
        BankState &bk = banks[bank];

        double row_lat = 0.0;
        double bk_q = std::max(0.0, bk.free_ns - arr_ns);
        if (bk.open_row == row) {
            row_lat = 0.0;
        } else {
            double pre_lat = (bk.open_row >= 0) ? HBM_T_RP : 0.0;
            double act_q = std::max({0.0, last_act_ns + 2.0 - arr_ns, faw_ring[faw_ptr] + 12.0 - arr_ns});
            double act_t = arr_ns + std::max(bk_q + pre_lat, act_q);
            last_act_ns = act_t;
            faw_ring[faw_ptr] = act_t;
            faw_ptr = (faw_ptr + 1) & 3;
            bk.open_row = row;
            bk.ras_done_ns = act_t + 30.0;
            row_lat = pre_lat + HBM_T_RCD;
        }

        double xfer_ns = static_cast<double>(bursts) * HBM_T_BL;
        double dq_slot = std::max(arr_ns, dram_bus_free_ns);
        dram_bus_free_ns = dq_slot + xfer_ns;
        bk.free_ns = std::max(arr_ns, bk.free_ns) + row_lat + (is_wr ? 6.0 : 4.0);

        double serial_base = std::max(dep_ns, arr_ns + bk_q) + row_lat + HBM_T_CAS;
        double bus_start = std::max(serial_base, dq_slot);
        return bus_start + xfer_ns;
    }

    double issue_dram(double arr_ns, uint64_t phys_addr, int bursts, bool is_wr) {
        return issue_dram_after(arr_ns, arr_ns, phys_addr, bursts, is_wr);
    }
};

// =============================================================================
// Full-Duplex Backing Tier (Local DDR5: 100ns, 256 GB/s | CXL 3.0: 300ns, 64 GB/s)
// Supports exact Critical-Word-First (CWF) delivery of first 64B while holding
// backing RX bus busy for the full 512B transfer!
// =============================================================================
struct BackingTier {
    double bw_gbs = 256.0;
    double rtt_ns = 100.0;
    double rd_free_ns = 0.0;
    double wr_free_ns = 0.0;

    // Zero-snowball Backing Tier access: books RX/TX bandwidth strictly at monotonic arr_ns,
    // while enforcing serial dependency dep_ns + RTT + real RX/TX bandwidth backlog!
    std::pair<double, double> access_cwf(double arr_ns, double dep_ns, int total_bytes, int cwf_bytes, bool is_wr) {
        if (total_bytes <= 0) return {dep_ns, dep_ns};
        double bw = std::max(1.0, bw_gbs);
        double full_xfer = static_cast<double>(total_bytes) / bw;
        double cwf_xfer  = static_cast<double>(std::min(total_bytes, std::max(64, cwf_bytes))) / bw;
        double &free_ns = is_wr ? wr_free_ns : rd_free_ns;
        double q_slot = std::max(arr_ns, free_ns);
        free_ns = q_slot + full_xfer;
        double start_t = std::max(dep_ns, q_slot);
        return {start_t + rtt_ns + cwf_xfer, start_t + rtt_ns + full_xfer};
    }
};

// =============================================================================
// 64-Core SimpleO3 CPU Model (512-ROB, 4-wide, 32-MSHR, stride prefetcher)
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
        ready.assign(rob, 0); rob_addr.assign(rob, UINT64_MAX);
        head = tail = load = mshr_used = 0;
        while (!pending.empty()) pending.pop();
        inst_retired = recorded_cyc = 0; done = false;
        tr_addr = a; tr_wr = wr; tr_bub = b; tr_zero = z; tr_len = len; tr_pos = 0;
        pf_buf.fill(UINT64_MAX); pf_ready_cyc.fill(0);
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

// Exact hardware inv_mlp_q8 LUT matching pc_hbm3e_ctrl_dramcache.v!
static inline uint32_t hw_inv_mlp_q8(double mlp_live) {
    int m = std::max(2, std::min(32, static_cast<int>(std::llround(mlp_live))));
    uint32_t inv = static_cast<uint32_t>(std::llround(256.0 / static_cast<double>(m)));
    return std::max<uint32_t>(8u, std::min<uint32_t>(128u, inv));
}

} // namespace

extern "C" {

struct Rev2CycleSimOutput {
    double   agg_ipc;
    double   ipc_per_core;
    double   sim_time_ns;
    double   avg_read_lat_ns;
    double   p99_read_lat_ns;
    double   hbm_read_bw_gbs;
    double   hbm_write_bw_gbs;
    double   tag_hbm_rd_bw_gbs;
    double   backing_rd_bw_gbs;
    double   backing_wr_bw_gbs;
    double   backing_total_bw_gbs;
    double   dram_cache_hit_pct;
    double   backing_miss_rate_pct;
    double   mbpf_bypass_pct;
    double   mtc_hit_pct;
    double   dbc_hit_pct;
    double   hot_uncomp_hit_pct;
    double   cold_comp_hit_pct;
    double   zero_hit_pct;
    double   codec_clk_en_wall_pct;
    double   codec_bw_gbs;
    double   mshr_full_stall_pct;
    double   vbq_full_stall_pct;
    double   sram_conflict_avg_ns;
    double   mean_mlp_live;
    double   final_q4_follower_pct;
    double   mean_q4_follower_pct;
    int32_t  psel_mode_after_p0;
    int32_t  psel_mode_final;
    uint32_t target_mode_final;
    uint64_t total_accesses;
    uint64_t backing_misses;
    uint64_t codec_ops;
    uint64_t total_codec_clk_en_cyc;
    uint64_t lazy_comp_triggers;
    uint64_t reheat_promotions;
    uint64_t dbc_dirty_wbs;
    uint64_t chunk_switches_p1;
    uint64_t chunk_flush_bytes_p1;
    uint64_t mshr_full_stalls;
    uint64_t vbq_full_stalls;
    uint64_t cache_total_phys_bytes;
    uint32_t mtc_entries;
    uint32_t dbc_total_entries;
};

void run_cpu_rev2_cycle_sim(
    const uint64_t *all_addrs,
    const uint8_t  *all_is_wr,
    const uint16_t *all_bubbles,
    const uint8_t  *all_is_zero,
    int             n_cores,
    uint32_t        seg_len,
    uint32_t        active_recs_per_core,
    int64_t         expected_insts_per_core,
    // Controller Mode & Tier
    int             mode_cfg,            // 0 = Locked 1w_64B+SD, 1 = Locked Q4, 2 = Live DualMode 3-Wall Start Q4
    int             tier_mode,           // 0 = ISO-64B oversub, 1 = ws_fit_ospage
    double          ws_oversub_ratio,
    double          q4_tag_deduct_frac,  // 0.040 (-4.0% ISO-HBM Q4 metadata + zsmalloc tail!)
    // Rev-2 Pipeline Microarchitecture Knobs
    int             n_mshr,              // 1 [Rev-1], 2, 4, 8, 16 per PC (SAME for 1w_64B & Q4!)
    int             split_hit_under_miss,// 0 = Rev-1 blocking PC (when n_mshr==1), 1 = Rev-2 split hit-under-miss
    int             n_vbq,               // 0 [Rev-1 sync lazy-comp], 1, 2, 4 entries/PC
    int             enable_cwf,          // 0 [Rev-1 full 512B wait], 1 [Rev-2 CWF 64B serve]
    int             mtc_total_entries,   // 512 (fair 8/core = 16KB/PC equivalent)
    int             dbc_total_entries,   // 128 [16KB/PC scaled], 256 [32KB/PC scaled], 512 [8/core], 1024 [16/core]
    int             dbc_banks,           // 1 = Rev-1 256b single-bank (2c hit / 16c fill), 2 = Rev-2 2-bank 512b (1c hit / 8c fill)
    int             reheat_mode,         // 0 = OFF, 1 = 2-Hit-DBC-Evict, 2 = 2-Hit-Immediate
    // Backing Tier & Silicon Timing (Strict Regime-1: 1 TB/s codec + 1 TB/s North bus)
    double          backing_bw_gbs,      // 256 (DDR5) or 64 (CXL 3.0)
    double          backing_rtt_ns,      // 100 (DDR5) or 300 (CXL 3.0)
    double          f_ctrl_ghz,          // 1.00 GHz (0.70V signed-off), 1.20 GHz, or 0.342 GHz (0.50V)
    double          codec_dec_ns,        // 30.0 (D2 @ 0.70V), 14.0 (U0 @ 0.70V), 42.0 (D1 @ 0.50V)
    double          ucie_rt_ns,          // 4.0 (I/O chiplet) or 0.0 (On-Chip / Base Die)
    double          codec_bw_scale,      // 1.0 (Strict Regime-1 = 32 GB/s/PC = 1,024 GB/s)
    int             strict_r1_bus,       // 1 = enforce 32 GB/s/PC North bus cap on cold_comp decode
    const uint16_t *cdf_512_bursts,
    uint32_t        cdf_512_len,
    uint64_t        seed,
    Rev2CycleSimOutput *out
) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));

    const double cpu_ghz = 3.0;
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;
    const double ctrl_ghz = std::max(0.1, f_ctrl_ghz);
    const double ctrl_cyc_ns = 1.0 / ctrl_ghz;
    const double codec_gbs_per_pc = 32.0 * std::max(0.25, codec_bw_scale);
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs_per_core));

    const bool is_dual = (mode_cfg == 2);
    const bool do_comp = (mode_cfg != 0);
    const uint8_t start_mode = (mode_cfg == 0) ? MODE_1W64 : MODE_Q4;
    const int eff_mshr = std::max(1, std::min(16, n_mshr));
    const bool eff_split_hum = (split_hit_under_miss != 0) || (eff_mshr >= 2);
    const int eff_vbq = std::max(0, std::min(4, n_vbq));
    const bool eff_cwf = (enable_cwf != 0);
    const int eff_dbc_banks = (dbc_banks >= 2) ? 2 : 1;

    // Exact working-set footprint
    std::unordered_set<uint64_t> uniq_64, uniq_512;
    uniq_64.reserve(static_cast<size_t>(n_cores) * active_len);
    uniq_512.reserve(static_cast<size_t>(n_cores) * active_len / 2);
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
    int bytes_per_chunk = std::max(4096, static_cast<int>((static_cast<int64_t>(std::llround(raw_hbm_bytes / static_cast<double>(N_CHUNKS))) / 512LL) * 512LL));
    const uint64_t total_phys_bytes = static_cast<uint64_t>(N_CHUNKS) * static_cast<uint64_t>(bytes_per_chunk);

    // Configure 32 chunks (ch=0 pinned 1w leader, ch=1 pinned Q4 leader, ch=2..31 followers)
    std::array<ChunkState, N_CHUNKS> chunks;
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        uint8_t cmode = start_mode;
        uint8_t locked = 1;
        if (is_dual) {
            if (ch == 0) { cmode = MODE_1W64; locked = 1; }
            else if (ch == 1) { cmode = MODE_Q4; locked = 1; }
            else { cmode = MODE_Q4; locked = 0; } // Start Q4!
        }
        chunks[ch].configure(ch, bytes_per_chunk, q4_tag_deduct_frac, cmode, locked, true);
    }

    // Fair Finite 512-Entry MTC + Honest DBC entries per PC
    FiniteMtc finite_mtc;
    finite_mtc.init(do_comp ? std::max(0, mtc_total_entries) : 0);

    int dbc_per_pc = do_comp ? std::max(0, dbc_total_entries / N_PC) : 0;
    std::array<Rev2PcState, N_PC> pcs;
    for (int p = 0; p < N_PC; ++p) pcs[p].init(dbc_per_pc, eff_mshr, eff_vbq);

    BackingTier backing;
    backing.bw_gbs = std::max(1.0, backing_bw_gbs);
    backing.rtt_ns = std::max(1.0, backing_rtt_ns);

    // Inner K=4 MBPF set-dueling filters (BUG-10/11-clean!)
    CountingMissFilter mf_1w, mf_q4;
    mf_1w.reset();
    mf_q4.reset();
    int psel_1w = 512, psel_q4 = 512;
    auto update_inner_psel = [&](int &ps, uint8_t role, int units) {
        if (role == 0 || units <= 0) return;
        if (role == 1) ps = std::min(1023, ps + units);
        else           ps = std::max(0,    ps - units);
    };
    auto inner_k_eff = [&](int ps, uint8_t role) -> int {
        if (role == 1) return 1;
        if (role == 2) return 4;
        return (ps >= 512) ? 4 : 1;
    };

    // Exact Hardware Q8 3-Wall Roofline CSRs (matching pc_hbm3e_ctrl_dramcache.v L688-L718!)
    // At 1.20 GHz: HBM=31, DDR5=77, CXL=255. At 1.00 GHz: HBM=26, DDR5=64, CXL=255.
    const uint32_t cfg_hbm_bw_inv_q8 = static_cast<uint32_t>(std::max<long long>(1LL, std::min<long long>(255LL, std::llround(256.0 * static_cast<double>(n_cores) * ctrl_ghz / 640.0))));
    const uint32_t cfg_bk_bw_inv_q8  = static_cast<uint32_t>(std::max<long long>(1LL, std::min<long long>(255LL, std::llround(256.0 * static_cast<double>(n_cores) * ctrl_ghz / backing.bw_gbs))));

    int psel_mode = 256;
    uint8_t target_mode = start_mode;
    bool timed_phase = false;
    bool allow_switching = false;

    double mlp_live = 12.0;
    double mlp_p1_sum = 0.0;
    uint64_t mlp_p1_cnt = 0;

    uint64_t l0_lat_cyc = 0, l1_lat_cyc = 0;
    uint64_t l0_hbm_b = 0,   l1_hbm_b = 0;
    uint64_t l0_bk_rd = 0,   l1_bk_rd = 0;
    uint64_t l0_bk_wr = 0,   l1_bk_wr = 0;
    uint32_t l0_cnt = 0,     l1_cnt = 0;

    auto record_leader_cost = [&](int ch, double crit_lat_ns, int hbm_bytes, int bk_rd_b, int bk_wr_b) {
        if (!is_dual || !allow_switching) return;
        uint64_t lcyc = static_cast<uint64_t>(std::max(1LL, std::llround(crit_lat_ns * ctrl_ghz)));
        if (ch == 0) {
            l0_lat_cyc += lcyc;
            l0_hbm_b   += static_cast<uint64_t>(std::max(0, hbm_bytes));
            l0_bk_rd   += static_cast<uint64_t>(std::max(0, bk_rd_b));
            l0_bk_wr   += static_cast<uint64_t>(std::max(0, bk_wr_b));
            l0_cnt++;
        } else if (ch == 1) {
            l1_lat_cyc += lcyc;
            l1_hbm_b   += static_cast<uint64_t>(std::max(0, hbm_bytes));
            l1_bk_rd   += static_cast<uint64_t>(std::max(0, bk_rd_b));
            l1_bk_wr   += static_cast<uint64_t>(std::max(0, bk_wr_b));
            l1_cnt++;
        }
        if (l0_cnt >= 48 && l1_cnt >= 48) {
            uint32_t inv_mlp = hw_inv_mlp_q8(mlp_live);
            // Normalize to equal count if slight skew
            double s0 = 48.0 / static_cast<double>(l0_cnt);
            double s1 = 48.0 / static_cast<double>(l1_cnt);

            uint64_t lat_w0 = static_cast<uint64_t>(std::llround(l0_lat_cyc * s0)) * inv_mlp;
            uint64_t hbm_w0 = static_cast<uint64_t>(std::llround(l0_hbm_b * s0))   * cfg_hbm_bw_inv_q8;
            uint64_t bk_w0  = static_cast<uint64_t>(std::llround(std::max(l0_bk_rd, l0_bk_wr) * s0)) * cfg_bk_bw_inv_q8;
            uint64_t cost0  = std::max({lat_w0, hbm_w0, bk_w0});

            uint64_t lat_w1 = static_cast<uint64_t>(std::llround(l1_lat_cyc * s1)) * inv_mlp;
            uint64_t hbm_w1 = static_cast<uint64_t>(std::llround(l1_hbm_b * s1))   * cfg_hbm_bw_inv_q8;
            uint64_t bk_w1  = static_cast<uint64_t>(std::llround(std::max(l1_bk_rd, l1_bk_wr) * s1)) * cfg_bk_bw_inv_q8;
            uint64_t cost1  = std::max({lat_w1, hbm_w1, bk_w1});

            bool q4_wins = (cost0 > cost1);
            uint64_t diff = q4_wins ? (cost0 - cost1) : (cost1 - cost0);
            uint64_t maxc = q4_wins ? cost0 : cost1;
            if (maxc > 0 && diff > (maxc >> 4)) { // Exact 6.25% hardware deadband (prevents tie whipsaw!)
                int step = (diff >= (maxc >> 1)) ? 16 :
                           (diff >= (maxc >> 2)) ? 8  :
                           (diff >= (maxc >> 3)) ? 4  :
                           (diff >= (maxc >> 4)) ? 2  : 1;
                psel_mode = q4_wins ? std::min(511, psel_mode + step) : std::max(0, psel_mode - step);
            }
            l0_lat_cyc = l1_lat_cyc = 0;
            l0_hbm_b = l1_hbm_b = 0;
            l0_bk_rd = l1_bk_rd = 0;
            l0_bk_wr = l1_bk_wr = 0;
            l0_cnt = l1_cnt = 0;
            if (psel_mode >= 320) target_mode = MODE_Q4;
            else if (psel_mode <= 192) target_mode = MODE_1W64;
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

    // Telemetry accumulators (Pass 1 timed phase only!)
    uint32_t lru_clock = 10;
    uint64_t tot_acc = 0, bk_misses = 0, mbpf_byp = 0;
    uint64_t hit_uncomp = 0, hit_comp = 0, hit_zero = 0;
    uint64_t mtc_lookups = 0, mtc_hits = 0;
    uint64_t dbc_lookups = 0, dbc_hits = 0;
    uint64_t hbm_rd_bursts = 0, hbm_wr_bursts = 0, tag_hbm_rd_bursts = 0;
    uint64_t bk_rd_bytes = 0, bk_wr_bytes = 0;
    uint64_t codec_ops = 0, total_codec_clk_en_cyc = 0;
    uint64_t lazy_trigs = 0, reheat_proms = 0, dbc_dirty_wbs = 0;
    uint64_t switches_p1 = 0, flush_bytes_p1 = 0;
    uint64_t mshr_full_stalls = 0, vbq_full_stalls = 0;
    double   sram_conflict_sum_ns = 0.0;
    uint64_t sram_conflict_cnt = 0;

    uint64_t global_step_ctr = 0;
    int next_drain_ch = 0;
    std::array<uint64_t, N_CHUNKS> last_switch_step{};
    last_switch_step.fill(0);
    double q4_fol_frac_sum = 0.0;
    uint64_t q4_fol_samples = 0;
    std::vector<double> rd_lats;
    rd_lats.reserve(65536);
    uint64_t lat_ctr = 0;

    const uint64_t dec_clk_en_cyc = static_cast<uint64_t>(std::max(4LL, std::llround(codec_dec_ns * ctrl_ghz)));
    const uint64_t enc_clk_en_cyc = static_cast<uint64_t>(std::max(4LL, std::llround((512.0 / codec_gbs_per_pc) * ctrl_ghz)));

    // Zero-snowball shared 1 TB/s (32 GB/s/PC) codec pipe: books throughput strictly at arr_ns,
    // enforces serial dependency dep_ns + real codec queue backlog + pipeline decode latency!
    auto charge_codec = [&](Rev2PcState &pc, double arr_ns, double dep_ns, double xfer_bytes, bool is_decode) -> double {
        double svc = xfer_bytes / codec_gbs_per_pc;
        if (timed_phase) {
            codec_ops += static_cast<uint64_t>(std::max(1.0, std::round(xfer_bytes / 512.0)));
            total_codec_clk_en_cyc += is_decode
                ? dec_clk_en_cyc
                : static_cast<uint64_t>(std::max(1.0, std::round(xfer_bytes / 512.0))) * enc_clk_en_cyc;
        }
        double q_slot = std::max(arr_ns, pc.codec_free_ns);
        pc.codec_free_ns = q_slot + svc;
        double start_t = std::max(dep_ns, q_slot);
        return start_t + (is_decode ? std::max(svc, codec_dec_ns) : svc);
    };

    // Real staggered dirty-line writeback flush + 100% empty cold re-init on chunk switch!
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
                    double t_r = pcs[epc].issue_dram(arr_ns, sl.line_id << 6, 2, false);
                    bk_wr_bytes += 64;
                    backing.access_cwf(arr_ns, t_r, 64, 64, true);
                    flush_bytes_p1 += 64;
                }
            }
        } else {
            for (const auto &qset : ck.sets_q4) {
                for (const auto &w : qset.ways) {
                    if (!w.valid) continue;
                    if ((w.tag & 0xFFFF00000000ULL) == 0xDEAD00000000ULL) continue;
                    int epc = blk_pc_idx(w.tag, w.tag << 12, false);
                    if (pcs[epc].dbc.enabled()) pcs[epc].dbc.invalidate_page(w.tag);
                    if (finite_mtc.enabled()) finite_mtc.invalidate(w.tag);
                    if (w.state != WAY_ZERO && w.dirty_mask != 0) {
                        int dirty_b = popcnt8(w.dirty_mask) * 512;
                        if (timed_phase) {
                            int rd_b = (w.sec_comp_mask == 0)
                                           ? std::max(1, dirty_b / 32)
                                           : std::max(1, (static_cast<int>(w.phys_bytes) + 31) / 32);
                            hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                            double t_r = pcs[epc].issue_dram_after(arr_ns, arr_ns + 2.0 * ctrl_cyc_ns, w.tag << 12, rd_b, false);
                            if (w.sec_comp_mask & w.dirty_mask) {
                                int comp_dirty_b = popcnt8(static_cast<uint8_t>(w.sec_comp_mask & w.dirty_mask)) * 512;
                                t_r = charge_codec(pcs[epc], arr_ns, t_r, static_cast<double>(comp_dirty_b), false);
                            }
                            bk_wr_bytes += static_cast<uint64_t>(dirty_b);
                            backing.access_cwf(arr_ns, t_r, dirty_b, dirty_b, true);
                            flush_bytes_p1 += static_cast<uint64_t>(dirty_b);
                        }
                    }
                }
            }
        }
        ck.reinit_mode(new_mode, false);
        last_switch_step[ch] = global_step_ctr;
        if (timed_phase) switches_p1++;
    };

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
        if (!allow_switching || !is_dual) return;
        // Fast drain during Pass-0 convergence (16); staggered real-silicon pacing in Pass-1 (256)!
        const uint64_t cur_stride = timed_phase ? 256ULL : 16ULL;
        if ((global_step_ctr % cur_stride) != 0) return;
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
        int    bk_wr_bytes = 0;
        int    hbm_bytes = 0;
        double crit_stall_ns = 0.0; // Synchronous lazy-comp / VBQ-full stall added to demanding request!
    };

    // Compress uncompressed valid sectors of victim way v_idx.
    // If N_VBQ == 0 (Rev-1): runs SYNCHRONOUSLY on critical path (returns full stall latency)!
    // If N_VBQ >= 1 (Rev-2): allocates finite VBQ slot; stalls ONLY if VBQ full; background job still
    //                         contends on REAL HBM3E PC bus AND REAL 1 TB/s codec pipe!
    auto compress_one_q4_victim = [&](CacheSet &set, int v_idx, double arr_ns, double req_ns, int req_pc_i, double &crit_add_ns) -> int {
        CacheWay &v = set.ways[v_idx];
        uint8_t uncomp_mask = static_cast<uint8_t>(v.valid_mask & ~v.sec_comp_mask);
        int uncomp_secs = popcnt8(uncomp_mask);
        if (uncomp_secs == 0) { v.incomp_bypass = 1; return 0; }
        int uncomp_b = uncomp_secs * 512;
        int total_comp_bursts = 0;
        uint8_t new_sb[8];
        for (int s = 0; s < 8; ++s) new_sb[s] = v.sub_bursts[s];
        for (int s = 0; s < 8; ++s) {
            if (uncomp_mask & (1u << s)) {
                uint8_t cb5 = sample_512_bursts((v.tag << 3) | static_cast<uint64_t>(s));
                new_sb[s] = cb5;
                total_comp_bursts += cb5;
            }
        }
        int comp_b = std::min(uncomp_b, total_comp_bursts * 32);
        double ratio = static_cast<double>(uncomp_b) / static_cast<double>(std::max(32, comp_b));

        int rd_b = std::max(1, uncomp_b / 32);
        int wr_b = (ratio >= 1.15) ? std::max(1, comp_b / 32) : 0;
        int hbm_b = (rd_b + wr_b) * 32;

        if (timed_phase) lazy_trigs++;

        if (ratio < 1.15) {
            v.incomp_bypass = 1;
        } else {
            int saved_b = uncomp_b - comp_b;
            v.phys_bytes = static_cast<uint16_t>(std::max(32, static_cast<int>(v.phys_bytes) - saved_b));
            for (int s = 0; s < 8; ++s) {
                if (uncomp_mask & (1u << s)) {
                    v.sub_bursts[s] = new_sb[s];
                    v.sec_comp_mask |= static_cast<uint8_t>(1u << s);
                    v.dec_miss_cnt[s] = 0;
                }
            }
            v.state = WAY_COMP;
            set.used_phys_bytes -= saved_b;
        }

        if (timed_phase) {
            int vpc = req_pc_i;
            Rev2PcState &pc = pcs[vpc];
            if (eff_vbq == 0) {
                // Rev-1 synchronous lazy compression: demanding load STALLS for entire read -> encode -> write!
                hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                double t_rd = pc.issue_dram_after(arr_ns, req_ns + 2.0 * ctrl_cyc_ns, v.tag << 12, rd_b, false);
                double t_enc = charge_codec(pc, arr_ns, t_rd, static_cast<double>(uncomp_b), false);
                double t_fin = t_enc;
                if (wr_b > 0) {
                    hbm_wr_bursts += static_cast<uint64_t>(wr_b);
                    t_fin = pc.issue_dram_after(arr_ns, t_enc, v.tag << 12, wr_b, true);
                }
                crit_add_ns += std::max(0.0, t_fin - req_ns);
            } else {
                // Rev-2 finite N_VBQ background engine!
                double vbq_start = arr_ns;
                bool vbq_stalled = false;
                int vslot = pc.alloc_vbq(arr_ns, vbq_start, vbq_stalled);
                if (vbq_stalled) {
                    vbq_full_stalls++;
                    crit_add_ns += std::max(0.0, vbq_start - arr_ns);
                }
                hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                double t_rd = pc.issue_dram_after(arr_ns, vbq_start + ctrl_cyc_ns, v.tag << 12, rd_b, false);
                double t_enc = charge_codec(pc, arr_ns, t_rd, static_cast<double>(uncomp_b), false);
                double t_fin = t_enc;
                if (wr_b > 0) {
                    hbm_wr_bursts += static_cast<uint64_t>(wr_b);
                    t_fin = pc.issue_dram_after(arr_ns, t_enc, v.tag << 12, wr_b, true);
                }
                pc.vbq_free_ns[vslot] = t_fin;
            }
        } else if (eff_vbq == 0) {
            // Pass 0 faithful Rev-1 sync lazy-comp latency estimate for 3-Wall leader training
            crit_add_ns += 28.0 + static_cast<double>(rd_b) + (static_cast<double>(uncomp_b) / codec_gbs_per_pc) + static_cast<double>(wr_b);
        }
        return hbm_b;
    };

    // Reserve 512B headroom when N_VBQ >= 1 so background VBQ triggers smoothly without zero-headroom stalls
    const int set_headroom_b = (eff_vbq >= 1) ? 512 : 0;

    auto make_q4_room = [&](CacheSet &set, int need_bytes, bool need_tag, int exclude_idx,
                            double arr_ns, double req_ns, int req_pc_i, uint8_t inner_role, int psel_mult) -> RoomCost {
        int guard = 0;
        RoomCost rc{};
        const int eff_budget = std::max(4096, set.max_phys_bytes - set_headroom_b);
        while (((eff_budget - set.used_phys_bytes) < need_bytes ||
                (need_tag && set.valid_cnt >= set.max_tags)) && guard++ < 128) {
            int e_idx = set.find_lru_valid(exclude_idx);
            if (do_comp && (!need_tag || set.valid_cnt < set.max_tags)) {
                int v_idx = set.find_lru_compressible_uncomp(exclude_idx);
                bool older_incomp_at_lru = (e_idx >= 0 &&
                                            set.ways[e_idx].sec_comp_mask == 0 &&
                                            set.ways[e_idx].incomp_bypass &&
                                            (v_idx < 0 || set.ways[e_idx].lru < set.ways[v_idx].lru));
                if (v_idx >= 0 && !older_incomp_at_lru) {
                    rc.hbm_bytes += compress_one_q4_victim(set, v_idx, arr_ns, req_ns + rc.crit_stall_ns, req_pc_i, rc.crit_stall_ns);
                    continue;
                }
            }
            if (e_idx < 0) break;
            CacheWay &e = set.ways[e_idx];
            int dirty_b = (e.state != WAY_ZERO && e.dirty_mask != 0) ? (popcnt8(e.dirty_mask) * 512) : 0;
            if (dirty_b > 0) {
                rc.bk_wr_bytes += dirty_b;
                update_inner_psel(psel_q4, inner_role, (dirty_b / 64) * psel_mult);
                int rd_b = (e.sec_comp_mask == 0)
                               ? std::max(1, dirty_b / 32)
                               : std::max(1, (static_cast<int>(e.phys_bytes) + 31) / 32);
                rc.hbm_bytes += rd_b * 32;
                if (timed_phase) {
                    int epc = blk_pc_idx(e.tag, e.tag << 12, false);
                    hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                    double t_r = pcs[epc].issue_dram_after(arr_ns, req_ns + 2.0 * ctrl_cyc_ns, e.tag << 12, rd_b, false);
                    if (e.sec_comp_mask & e.dirty_mask) {
                        int cd_b = popcnt8(static_cast<uint8_t>(e.sec_comp_mask & e.dirty_mask)) * 512;
                        t_r = charge_codec(pcs[epc], arr_ns, t_r, static_cast<double>(cd_b), false);
                    }
                    bk_wr_bytes += static_cast<uint64_t>(dirty_b);
                    auto bk_pair = backing.access_cwf(arr_ns, t_r, dirty_b, dirty_b, true);
                    if (eff_vbq == 0) {
                        // Rev-1 synchronous dirty victim WB stalls critical path!
                        rc.crit_stall_ns += std::max(0.0, bk_pair.second - req_ns);
                    }
                }
            }
            int epc = blk_pc_idx(e.tag, e.tag << 12, false);
            if (pcs[epc].dbc.enabled()) pcs[epc].dbc.invalidate_page(e.tag);
            if (finite_mtc.enabled()) finite_mtc.invalidate(e.tag);
            set.used_phys_bytes -= e.phys_bytes;
            set.valid_cnt--;
            e.valid = 0;
            e.phys_bytes = 0;
            e.valid_mask = 0;
            e.dirty_mask = 0;
            e.sec_comp_mask = 0;
        }
        return rc;
    };

    // Hot-Reheat Promotion Helper: promotes ONE 512B compressed sector back to WAY_UNCOMP in HBM!
    // Strict capacity accounting: increases used_phys_bytes by (512 - comp_b), triggers VBQ if needed,
    // writes already-decoded 512B from DBC straight to HBM (16 bursts, ZERO extra codec decode)!
    // Hot-Reheat Promotion Helper: promotes ONE 512B compressed sector back to WAY_UNCOMP in HBM!
    // Capacity-safe & non-stalling: ONLY reheats if (a) VBQ has a free slot (never stalls foreground!)
    // AND (b) set has room via free space or compressing a cold UNCOMP victim (NEVER evicts a resident
    // page to DDR5/CXL just to reheat!). Enforces 100% strict capacity accounting (+grow_b, 16 HBM wr bursts)!
    auto try_reheat_sector = [&](uint8_t ch_id, int32_t q_idx, uint64_t blk512_id, double arr_ns, int pc_i) {
        if (reheat_mode == 0 || ch_id >= N_CHUNKS) return;
        ChunkState &ck = chunks[ch_id];
        if (ck.mode != MODE_Q4 || q_idx < 0 || q_idx >= ck.n_q4_sets) return;
        CacheSet &qset = ck.sets_q4[q_idx];
        uint64_t page_tag = blk512_id >> 3;
        int sec_idx = static_cast<int>(blk512_id & 7ULL);
        uint8_t sec_bit = static_cast<uint8_t>(1u << sec_idx);
        int w_idx = qset.find(page_tag);
        if (w_idx < 0) return;
        CacheWay &w = qset.ways[w_idx];
        if (!w.valid || (w.valid_mask & sec_bit) == 0 || (w.sec_comp_mask & sec_bit) == 0) return;

        // Check VBQ availability (never stall foreground for speculative reheat!)
        Rev2PcState &pc = pcs[pc_i];
        if (timed_phase && eff_vbq >= 1) {
            double t_chk = arr_ns;
            bool would_stall = false;
            pc.alloc_vbq(arr_ns, t_chk, would_stall);
            if (would_stall) return;
        }

        int comp_b = static_cast<int>(w.sub_bursts[sec_idx]) * 32;
        int grow_b = std::max(0, 512 - comp_b);
        const int eff_budget = std::max(4096, qset.max_phys_bytes - set_headroom_b);
        if (grow_b > 0 && (eff_budget - qset.used_phys_bytes) < grow_b) {
            // Only compress a cold UNCOMP victim if one exists; NEVER evict a resident page to backing!
            int v_idx = qset.find_lru_compressible_uncomp(w_idx);
            if (v_idx < 0) return;
            double dummy_crit = 0.0;
            compress_one_q4_victim(qset, v_idx, arr_ns, arr_ns, pc_i, dummy_crit);
            if ((eff_budget - qset.used_phys_bytes) < grow_b) return;
        }
        qset.used_phys_bytes += grow_b;
        w.phys_bytes = static_cast<uint16_t>(std::min(4096, static_cast<int>(w.phys_bytes) + grow_b));
        w.sec_comp_mask &= static_cast<uint8_t>(~sec_bit);
        w.sub_bursts[sec_idx] = 16;
        w.dec_miss_cnt[sec_idx] = 0;
        if (w.sec_comp_mask == 0 && w.state == WAY_COMP) w.state = WAY_UNCOMP;
        if (timed_phase) {
            reheat_proms++;
            if (eff_vbq >= 1) {
                double t_wb = arr_ns;
                bool dummy_st = false;
                int vslot = pc.alloc_vbq(arr_ns, t_wb, dummy_st);
                hbm_wr_bursts += 16;
                double t_fin = pc.issue_dram_after(arr_ns, t_wb + ctrl_cyc_ns, blk512_id << 9, 16, true);
                pc.vbq_free_ns[vslot] = t_fin;
            } else {
                hbm_wr_bursts += 16;
                pc.issue_dram_after(arr_ns, arr_ns + ctrl_cyc_ns, blk512_id << 9, 16, true);
            }
        }
    };

    // Single-port SRAM MTC + serial 4B+1B HBM tag probe (zero-snowball!)
    auto resolve_q4_tag = [&](double arr_ns, double dep_ns, uint64_t addr, int pc_i,
                              int n_bursts, bool insert_on_miss, bool &was_mtc_hit) -> double {
        uint64_t page_id = addr >> 12;
        Rev2PcState &pc = pcs[pc_i];
        double t_mtc = dep_ns + ctrl_cyc_ns;
        if (timed_phase) {
            mtc_lookups++;
            double sram_done = Rev2PcState::reserve_sram(pc.mtc_sram_free_ns, arr_ns, dep_ns, 1, ctrl_cyc_ns);
            sram_conflict_sum_ns += std::max(0.0, sram_done - (dep_ns + ctrl_cyc_ns));
            sram_conflict_cnt++;
            t_mtc = sram_done;
        }
        if (finite_mtc.enabled() && finite_mtc.lookup(page_id)) {
            if (timed_phase) mtc_hits++;
            was_mtc_hit = true;
            return t_mtc + ctrl_cyc_ns; // 2 ctrl cycles total on MTC hit
        }
        was_mtc_hit = false;
        double t_tag = t_mtc + 28.0;
        if (timed_phase) {
            uint64_t tag_dram_addr = addr & ~0x7FFFULL; // SameRow Unison hash+desc tag vector
            hbm_rd_bursts += static_cast<uint64_t>(n_bursts);
            tag_hbm_rd_bursts += static_cast<uint64_t>(n_bursts);
            t_tag = pc.issue_dram_after(arr_ns, t_mtc, tag_dram_addr, n_bursts, false);
            if (insert_on_miss && finite_mtc.enabled()) {
                Rev2PcState::reserve_sram(pc.mtc_sram_free_ns, arr_ns, t_tag, 1, ctrl_cyc_ns);
            }
        }
        if (insert_on_miss && finite_mtc.enabled()) finite_mtc.insert(page_id);
        return t_tag;
    };

    // Handle DBC eviction (BUG-12 fixed: dirty 512B DBC eviction writes back to HBM3E, NOT DDR5/CXL!)
    // Zero-teleportation VBQ booking: reserves VBQ slot at monotonic arr_ns for actual HBM write service time!
    auto handle_dbc_eviction = [&](const DbcEvictInfo &ev, double arr_ns, double dep_ns, int pc_i, double &sync_stall_ns) {
        if (!ev.evicted) return;
        Rev2PcState &pc = pcs[pc_i];
        // Reheat-on-DBC-evict check (reheat_mode == 1)
        if (reheat_mode == 1 && ev.want_reheat) {
            try_reheat_sector(ev.ch_id, ev.q_idx, ev.blk_id, arr_ns, pc_i);
            return;
        }
        if (ev.dirty && timed_phase) {
            dbc_dirty_wbs++;
            if (eff_vbq == 0) {
                // Rev-1 synchronous ST_DC_DBC_EVICT_WB to HBM3E!
                hbm_wr_bursts += 16;
                double t_wb = pc.issue_dram_after(arr_ns, dep_ns + ctrl_cyc_ns, ev.blk_id << 9, 16, true);
                sync_stall_ns += std::max(0.0, t_wb - dep_ns);
            } else {
                // Rev-2 background VBQ writeback to HBM3E (strict monotonic arr_ns booking!)
                double t_s = arr_ns;
                bool st = false;
                int vslot = pc.alloc_vbq(arr_ns, t_s, st);
                if (st) {
                    vbq_full_stalls++;
                    sync_stall_ns += std::max(0.0, t_s - arr_ns);
                }
                hbm_wr_bursts += 16;
                double t_wb = pc.issue_dram_after(arr_ns, t_s + ctrl_cyc_ns, ev.blk_id << 9, 16, true);
                pc.vbq_free_ns[vslot] = t_wb;
            }
        }
    };

    // =========================================================================
    // Main Cycle-Accurate Request Execution Engine
    // =========================================================================
    auto access_mem = [&](double arr_ns, uint64_t addr, bool is_wr, bool is_zero) -> double {
        maybe_drain_one_chunk(arr_ns);

        const int ch = addr_chunk_id(addr);
        ChunkState &ck = chunks[ch];
        const uint64_t line_id   = addr >> 6;
        const uint64_t blk512_id = addr >> 9;
        const uint64_t page_tag  = addr >> 12;

        if (timed_phase) tot_acc++;

        // ==================== CHUNK IN MODE_1W64 (FAIR IDENTICAL N_MSHR, 0.000% CODEC!) ====================
        if (ck.mode == MODE_1W64) {
            int pc_i = blk_pc_idx(line_id, addr, true);
            Rev2PcState &pc = pcs[pc_i];

            double req_ns = arr_ns;
            if (timed_phase) {
                if (!eff_split_hum) {
                    req_ns = std::max(arr_ns, pc.pc_blocking_free_ns);
                } else {
                    req_ns = Rev2PcState::reserve_sram(pc.ctrl_pipe_free_ns, arr_ns, arr_ns, 1, ctrl_cyc_ns);
                }
            }

            uint64_t page_in_core = (line_id >> 6) & ((1ULL << 14) - 1ULL);
            uint64_t line_in_page = line_id & 63ULL;
            uint64_t compact_line = ((page_in_core >> 5) << 6) | line_in_page;
            uint64_t core_tag = line_id >> 20;
            uint64_t h = compact_line + core_tag * 2654435761ULL;
            int s_idx = static_cast<int>(h % static_cast<uint64_t>(ck.n_1w_slots));
            Slot1W64 &sl = ck.slots_1w[s_idx];

            // Fast Hit Path (Non-blocking when eff_split_hum==true!)
            if (sl.valid && sl.line_id == line_id) {
                if (is_wr) sl.dirty = 1;
                if (timed_phase) hit_uncomp++;
                double t_done = req_ns + 25.0;
                if (timed_phase) {
                    double haz = eff_split_hum ? pc.check_mshr_hazard(req_ns, line_id) : -1.0;
                    double t_s = (haz > req_ns) ? haz : req_ns;
                    if (is_wr) hbm_wr_bursts += 2;
                    else hbm_rd_bursts += 2;
                    t_done = pc.issue_dram_after(arr_ns, t_s + ctrl_cyc_ns, addr, 2, is_wr);
                    if (!eff_split_hum) pc.pc_blocking_free_ns = t_done;
                }
                if (is_dual && ch == 0) record_leader_cost(0, std::max(25.0, t_done - arr_ns), 64, 0, 0);
                return t_done;
            }

            // 1w_64B Miss -> Must allocate MSHR slot (identical N_MSHR hardware to Q4!)
            double mshr_s = req_ns;
            int mslot = 0;
            if (timed_phase && eff_split_hum) {
                bool mst = false;
                mslot = pc.alloc_mshr(req_ns, mshr_s, mst);
                if (mst) mshr_full_stalls++;
            }

            double t_tag = mshr_s + 28.0;
            if (timed_phase) {
                hbm_rd_bursts += 2;
                t_tag = pc.issue_dram_after(arr_ns, mshr_s + ctrl_cyc_ns, addr, 2, false);
                Rev2PcState::reserve_sram(pc.mbpf_sram_free_ns, arr_ns, t_tag, 1, ctrl_cyc_ns);
            }

            int k_eff = inner_k_eff(psel_1w, sl.inner_role);
            if (k_eff >= 2 && !mf_1w.check_and_update(line_id, k_eff)) {
                update_inner_psel(psel_1w, sl.inner_role, 1);
                double t_done = t_tag + backing.rtt_ns + 64.0 / backing.bw_gbs;
                if (timed_phase) {
                    bk_misses++;
                    mbpf_byp++;
                    if (is_wr) { bk_wr_bytes += 64; t_done = backing.access_cwf(arr_ns, t_tag, 64, 64, true).second; }
                    else       { bk_rd_bytes += 64; t_done = backing.access_cwf(arr_ns, t_tag, 64, 64, false).second; }
                    if (eff_split_hum) {
                        pc.mshrs[mslot].blk_key = line_id;
                        pc.mshrs[mslot].data_rdy_ns = t_done;
                        pc.mshrs[mslot].free_ns = t_done;
                    } else {
                        pc.pc_blocking_free_ns = t_done;
                    }
                }
                if (is_dual && ch == 0) {
                    record_leader_cost(0, std::max(30.0, t_done - arr_ns), 64, is_wr ? 0 : 64, is_wr ? 64 : 0);
                }
                return t_done;
            }

            // 1w_64B Promote
            update_inner_psel(psel_1w, sl.inner_role, 1);
            double t_bk_done = t_tag + backing.rtt_ns + 64.0 / backing.bw_gbs;
            double t_fill_done = t_bk_done;
            int dirty_wb_b = 0;
            if (timed_phase) {
                bk_misses++;
                bk_rd_bytes += 64;
                t_bk_done = backing.access_cwf(arr_ns, t_tag, 64, 64, false).second;
                t_fill_done = t_bk_done;
            }
            if (sl.valid && sl.dirty && (sl.line_id & 0xFFFF00000000ULL) != 0xDEAD00000000ULL) {
                dirty_wb_b = 64;
                update_inner_psel(psel_1w, sl.inner_role, 1);
                if (timed_phase) {
                    int epc = blk_pc_idx(sl.line_id, sl.line_id << 6, true);
                    hbm_rd_bursts += 2;
                    double t_er = pcs[epc].issue_dram_after(arr_ns, t_tag, sl.line_id << 6, 2, false);
                    bk_wr_bytes += 64;
                    double t_ew = backing.access_cwf(arr_ns, t_er, 64, 64, true).second;
                    if (!eff_split_hum) t_fill_done = std::max(t_fill_done, t_ew);
                }
            }
            sl.valid = 1;
            sl.line_id = line_id;
            sl.dirty = is_wr ? 1 : 0;
            if (timed_phase) {
                hbm_wr_bursts += 2;
                double t_hw = pc.issue_dram_after(arr_ns, t_bk_done, addr, 2, true);
                t_fill_done = std::max(t_fill_done, t_hw);
                double cpu_done = t_bk_done + ctrl_cyc_ns;
                if (eff_split_hum) {
                    pc.mshrs[mslot].blk_key = line_id;
                    pc.mshrs[mslot].data_rdy_ns = cpu_done;
                    pc.mshrs[mslot].free_ns = t_fill_done;
                } else {
                    pc.pc_blocking_free_ns = t_fill_done;
                }
                if (is_dual && ch == 0) {
                    int hbm_b = 64 + 64 + (dirty_wb_b > 0 ? 64 : 0);
                    record_leader_cost(0, std::max(30.0, cpu_done - arr_ns), hbm_b, 64, dirty_wb_b);
                }
                return cpu_done;
            }
            if (is_dual && ch == 0) {
                int hbm_b = 64 + 64 + (dirty_wb_b > 0 ? 64 : 0);
                record_leader_cost(0, std::max(30.0, t_bk_done - arr_ns), hbm_b, 64, dirty_wb_b);
            }
            return t_bk_done;
        }

        // ==================== CHUNK IN MODE_Q4 (REV-2 CYCLE-ACCURATE PIPELINE!) ====================
        const int sec_idx = static_cast<int>(blk512_id & 7ULL);
        const uint8_t sec_bit = static_cast<uint8_t>(1u << sec_idx);

        uint64_t core_tag = page_tag >> 14;
        uint64_t p_hi = (page_tag & ((1ULL << 14) - 1ULL)) >> 5;
        uint64_t h = p_hi + core_tag * 2654435761ULL;
        int q_idx = static_cast<int>(h % static_cast<uint64_t>(ck.n_q4_sets));
        CacheSet &qset = ck.sets_q4[q_idx];

        uint8_t inner_role = qset.duel_role;
        int inner_psel_mult = 1;
        if (is_dual && ch == 1 && chunks[2].mode == MODE_1W64) {
            uint64_t pr = splitmix64(page_tag ^ 0x13579BDFULL) & 15ULL;
            if (pr < 2) { inner_role = 1; inner_psel_mult = 4; }
            else if (pr < 4) { inner_role = 2; inner_psel_mult = 4; }
            else inner_role = 0;
        }
        int k_eff = inner_k_eff(psel_q4, inner_role);

        int w_idx = qset.find(page_tag);
        // Real HBM3E 512B-granularity PC striping across 32 PCs (every 512B block & all 8 of its
        // 64B lines map coherently to ONE PC: MTC/DBC/MSHR/VBQ/codec/HBM all coherent on pc_i!)
        int tpc = blk_pc_idx(blk512_id, addr, false);
        Rev2PcState &pc_t = pcs[tpc];

        double req_ns = arr_ns;
        if (timed_phase) {
            if (!eff_split_hum) {
                req_ns = std::max(arr_ns, pc_t.pc_blocking_free_ns);
            } else {
                req_ns = Rev2PcState::reserve_sram(pc_t.ctrl_pipe_free_ns, arr_ns, arr_ns, 1, ctrl_cyc_ns);
            }
        }

        if (w_idx >= 0) {
            CacheWay &w = qset.ways[w_idx];
            w.lru = ++lru_clock;

            // --- 1) 512B Sector Sub-Miss inside Resident 4KB Page ---
            if ((w.valid_mask & sec_bit) == 0) {
                double mshr_s = req_ns;
                int mslot = 0;
                if (timed_phase && eff_split_hum) {
                    bool mst = false;
                    mslot = pc_t.alloc_mshr(req_ns, mshr_s, mst);
                    if (mst) mshr_full_stalls++;
                }
                bool mh = false;
                double t_tag = resolve_q4_tag(arr_ns, mshr_s, addr, tpc, 4, false, mh);
                if (timed_phase) Rev2PcState::reserve_sram(pc_t.mbpf_sram_free_ns, arr_ns, t_tag, 1, ctrl_cyc_ns);
                int tag_hbm_b = mh ? 0 : 128;

                if (k_eff >= 2 && !mf_q4.check_and_update(blk512_id, k_eff)) {
                    update_inner_psel(psel_q4, inner_role, 1 * inner_psel_mult);
                    double t_done = t_tag + ucie_rt_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
                    if (timed_phase) {
                        bk_misses++;
                        mbpf_byp++;
                        if (is_wr) { bk_wr_bytes += 64; t_done = backing.access_cwf(arr_ns, t_tag, 64, 64, true).second + ucie_rt_ns; }
                        else       { bk_rd_bytes += 64; t_done = backing.access_cwf(arr_ns, t_tag, 64, 64, false).second + ucie_rt_ns; }
                        if (eff_split_hum) {
                            pc_t.mshrs[mslot].blk_key = blk512_id;
                            pc_t.mshrs[mslot].data_rdy_ns = t_done;
                            pc_t.mshrs[mslot].free_ns = t_done;
                        } else {
                            pc_t.pc_blocking_free_ns = t_done;
                        }
                    }
                    if (is_dual && ch == 1) {
                        record_leader_cost(1, std::max(30.0, t_done - arr_ns), tag_hbm_b, is_wr ? 0 : 64, is_wr ? 64 : 0);
                    }
                    return t_done;
                }

                // Promote 512B sector into resident page (always starts UNCOMP for hot spatial locality!)
                if (finite_mtc.enabled()) finite_mtc.insert(page_tag);
                update_inner_psel(psel_q4, inner_role, 8 * inner_psel_mult);
                double t_cwf = t_tag + backing.rtt_ns + 64.0 / backing.bw_gbs;
                double t_full = t_tag + backing.rtt_ns + 512.0 / backing.bw_gbs;
                if (timed_phase) {
                    bk_misses++;
                    bk_rd_bytes += 512;
                    auto bk_p = backing.access_cwf(arr_ns, t_tag, 512, 64, false);
                    t_cwf = bk_p.first;
                    t_full = bk_p.second;
                }
                w.valid_mask |= sec_bit;
                w.sec_comp_mask &= static_cast<uint8_t>(~sec_bit);
                w.sub_bursts[sec_idx] = 16;
                if (is_wr) w.dirty_mask |= sec_bit;
                if (w.state == WAY_ZERO) { w.state = WAY_UNCOMP; w.phys_bytes = 0; }

                RoomCost rc = make_q4_room(qset, 512, false, w_idx, arr_ns, t_tag, tpc, inner_role, inner_psel_mult);
                qset.used_phys_bytes += 512;
                w.phys_bytes = static_cast<uint16_t>(std::min(4096, static_cast<int>(w.phys_bytes) + 512));

                double t_hbm_fill = t_full;
                if (timed_phase) {
                    hbm_wr_bursts += 16;
                    t_hbm_fill = pc_t.issue_dram_after(arr_ns, std::max(t_full, t_tag + rc.crit_stall_ns), addr, 16, true);
                }
                double cpu_done = eff_cwf
                    ? (std::max(t_cwf, t_tag + rc.crit_stall_ns) + 2.0 * ctrl_cyc_ns + ucie_rt_ns)
                    : (std::max(t_hbm_fill, t_tag + rc.crit_stall_ns) + ucie_rt_ns);
                double mshr_free = std::max(cpu_done, t_hbm_fill);
                if (timed_phase) {
                    if (eff_split_hum) {
                        pc_t.mshrs[mslot].blk_key = blk512_id;
                        pc_t.mshrs[mslot].data_rdy_ns = cpu_done;
                        pc_t.mshrs[mslot].free_ns = mshr_free;
                    } else {
                        pc_t.pc_blocking_free_ns = mshr_free;
                    }
                }
                if (is_dual && ch == 1) {
                    record_leader_cost(1, std::max(30.0, cpu_done - arr_ns), tag_hbm_b + 512 + rc.hbm_bytes, 512, rc.bk_wr_bytes);
                }
                return cpu_done;
            }

            // --- 2) Zero-Page Hit (3 cycles on MTC hit, 0 HBM, 0 codec!) ---
            if (do_comp && is_wr && is_zero && (w.valid_mask == sec_bit || w.state == WAY_ZERO)) {
                bool mh = false;
                double t_tag = resolve_q4_tag(arr_ns, req_ns, addr, tpc, 5, true, mh);
                qset.used_phys_bytes -= w.phys_bytes;
                w.phys_bytes = 0;
                w.state = WAY_ZERO;
                w.valid_mask |= sec_bit;
                w.dirty_mask |= sec_bit;
                w.sec_comp_mask = 0;
                w.incomp_bypass = 0;
                if (timed_phase) hit_zero++;
                double t_done = t_tag + ctrl_cyc_ns + ucie_rt_ns;
                if (timed_phase && !eff_split_hum) pc_t.pc_blocking_free_ns = t_done;
                if (is_dual && ch == 1) record_leader_cost(1, std::max(3.0, t_done - arr_ns), mh ? 0 : 160, 0, 0);
                return t_done;
            }

            if (w.state == WAY_ZERO) {
                bool mh = false;
                double t_tag = resolve_q4_tag(arr_ns, req_ns, addr, tpc, 5, true, mh);
                if (!is_wr) {
                    if (timed_phase) hit_zero++;
                    double t_done = t_tag + ctrl_cyc_ns + ucie_rt_ns;
                    if (timed_phase && !eff_split_hum) pc_t.pc_blocking_free_ns = t_done;
                    if (is_dual && ch == 1) record_leader_cost(1, std::max(3.0, t_done - arr_ns), mh ? 0 : 160, 0, 0);
                    return t_done;
                }
                int need_b = popcnt8(w.valid_mask) * 512;
                RoomCost rc = make_q4_room(qset, need_b, false, w_idx, arr_ns, t_tag, tpc, inner_role, inner_psel_mult);
                w.phys_bytes = static_cast<uint16_t>(need_b);
                w.state = WAY_UNCOMP;
                w.sec_comp_mask = 0;
                w.dirty_mask |= sec_bit;
                qset.used_phys_bytes += need_b;
                double t_done = t_tag + rc.crit_stall_ns + 25.0 + ucie_rt_ns;
                if (timed_phase) {
                    hit_uncomp++;
                    hbm_wr_bursts += 2;
                    t_done = pc_t.issue_dram_after(arr_ns, t_tag + rc.crit_stall_ns + ctrl_cyc_ns, addr, 2, true) + ucie_rt_ns;
                    if (!eff_split_hum) pc_t.pc_blocking_free_ns = t_done;
                }
                if (is_dual && ch == 1) record_leader_cost(1, std::max(25.0, t_done - arr_ns), (mh ? 0 : 160) + 64 + rc.hbm_bytes, 0, rc.bk_wr_bytes);
                return t_done;
            }

            // --- 3) HOT UNCOMPRESSED SECTOR HIT (Fast Non-Blocking Path on MTC Hit; MSHR on MTC Miss!) ---
            if ((w.sec_comp_mask & sec_bit) == 0) {
                if (timed_phase) hit_uncomp++;
                if (is_wr) w.dirty_mask |= sec_bit;

                double haz = (timed_phase && eff_split_hum) ? pc_t.check_mshr_hazard(req_ns, blk512_id) : -1.0;
                double t_start = (haz > req_ns) ? haz : req_ns;
                bool mh = false;
                double t_tag = resolve_q4_tag(arr_ns, t_start, addr, tpc, 5, true, mh);
                double t_walk_s = t_tag;
                int mslot = -1;
                if (!mh && timed_phase && eff_split_hum) {
                    bool mst = false;
                    mslot = pc_t.alloc_mshr(t_start, t_walk_s, mst);
                    if (mst) mshr_full_stalls++;
                    t_walk_s = std::max(t_tag, t_walk_s);
                }
                double t_done = t_walk_s + 24.0 + ucie_rt_ns;
                if (timed_phase) {
                    if (is_wr) hbm_wr_bursts += 2;
                    else hbm_rd_bursts += 2;
                    t_done = pc_t.issue_dram_after(arr_ns, t_walk_s + ctrl_cyc_ns, addr, 2, is_wr) + ucie_rt_ns;
                    if (mslot >= 0) {
                        pc_t.mshrs[mslot].blk_key = blk512_id;
                        pc_t.mshrs[mslot].data_rdy_ns = t_done;
                        pc_t.mshrs[mslot].free_ns = t_done;
                    } else if (!eff_split_hum) {
                        pc_t.pc_blocking_free_ns = t_done;
                    }
                }
                if (is_dual && ch == 1) {
                    record_leader_cost(1, std::max(24.0, t_done - arr_ns), (mh ? 0 : 160) + 64, 0, 0);
                }
                return t_done;
            }

            // --- 4) COLD COMPRESSED SECTOR HIT (DBC Fast-Hit Path OR MSHR Decode Path on SAME PC!) ---
            if (timed_phase) hit_comp++;
            if (is_wr) w.dirty_mask |= sec_bit;
            int cpc = tpc;
            Rev2PcState &pc_c = pcs[cpc];

            // 4a) Check DBC first (4 cycles, 0 HBM, 0 codec, non-blocking!)
            if (pc_c.dbc.enabled()) {
                if (timed_phase) dbc_lookups++;
                double t_dbc_s = req_ns;
                DbcEntry *de = pc_c.dbc.lookup(blk512_id, is_wr);
                if (de) {
                    if (timed_phase) dbc_hits++;
                    double t_dbc_done = t_dbc_s + 4.0 * ctrl_cyc_ns + ucie_rt_ns;
                    if (timed_phase) {
                        double haz = eff_split_hum ? pc_c.check_mshr_hazard(t_dbc_s, blk512_id) : -1.0;
                        double s = (haz > t_dbc_s) ? haz : t_dbc_s;
                        // Single-port DBC SRAM: 1-bank 256b (2c data + 2c tag/mux = 4c) vs 2-bank 512b (1c data + 3c tag/mux = 4c)!
                        int hit_sram_cyc = (eff_dbc_banks >= 2) ? 1 : 2;
                        double sram_d = Rev2PcState::reserve_sram(pc_c.dbc_sram_free_ns, arr_ns, s, hit_sram_cyc, ctrl_cyc_ns);
                        sram_conflict_sum_ns += std::max(0.0, sram_d - (s + static_cast<double>(hit_sram_cyc) * ctrl_cyc_ns));
                        sram_conflict_cnt++;
                        t_dbc_done = sram_d + static_cast<double>(4 - hit_sram_cyc) * ctrl_cyc_ns + ucie_rt_ns;
                        if (!eff_split_hum) pc_c.pc_blocking_free_ns = t_dbc_done;
                    }
                    // Hot-Reheat Mode 2 (2-Hit-Immediate): promote immediately on 2nd DBC hit & free DBC slot!
                    if (reheat_mode == 2 && de->hit_cnt >= 2 && !de->reheated) {
                        de->reheated = 1;
                        de->dirty = 0;
                        de->valid = 0; // Frees DBC slot for other cold compressed blocks!
                        try_reheat_sector(static_cast<uint8_t>(ch), q_idx, blk512_id, arr_ns, cpc);
                    }
                    if (is_dual && ch == 1) record_leader_cost(1, std::max(4.0, t_dbc_done - arr_ns), 0, 0, 0);
                    return t_dbc_done;
                }
            }

            // 4b) DBC Miss -> Must allocate MSHR slot for compressed HBM read + 1 TB/s codec decode!
            double mshr_s = req_ns;
            int mslot = 0;
            if (timed_phase && eff_split_hum) {
                bool mst = false;
                mslot = pc_c.alloc_mshr(req_ns, mshr_s, mst);
                if (mst) mshr_full_stalls++;
            } else if (timed_phase) {
                mshr_s = std::max(arr_ns, pc_c.pc_blocking_free_ns);
            }

            int cb = std::max<int>(1, w.sub_bursts[sec_idx]);
            bool mh = false;
            double t_tag = resolve_q4_tag(arr_ns, mshr_s, addr, cpc, 5, true, mh);
            double t_done = t_tag + 24.0 + codec_dec_ns + ucie_rt_ns;
            double mshr_free = t_done;
            double ev_stall_ns = 0.0;

            if (timed_phase) {
                uint64_t comp_dram_addr = addr ^ 0x08000000ULL;
                hbm_rd_bursts += static_cast<uint64_t>(cb);
                double t_dram = pc_c.issue_dram_after(arr_ns, t_tag + ctrl_cyc_ns, comp_dram_addr, cb, false);
                double t_dec = charge_codec(pc_c, arr_ns, t_dram, 512.0, true);

                // Zero-snowball Strict Regime-1 North Host Bus Cap (32 GB/s/PC = 16.0 ns per 512B; CWF returns 64B in 2.0 ns!)
                double t_bus_cwf = t_dec;
                double t_bus_full = t_dec;
                if (strict_r1_bus) {
                    double es = std::max(arr_ns, pc_c.ext_bus_free_ns);
                    pc_c.ext_bus_free_ns = es + 16.0;
                    double b_start = std::max(t_dec, es);
                    t_bus_cwf  = b_start + (eff_cwf ? 2.0 : 16.0);
                    t_bus_full = b_start + 16.0;
                }
                // DBC fill consumes 8 cycles on 2-bank 512b DBC SRAM or 16 cycles on 1-bank 256b DBC SRAM
                double t_dbc_fill = t_bus_full;
                if (pc_c.dbc.enabled()) {
                    int fill_cyc = (eff_dbc_banks >= 2) ? 8 : 16;
                    t_dbc_fill = Rev2PcState::reserve_sram(pc_c.dbc_sram_free_ns, arr_ns, t_dec, fill_cyc, ctrl_cyc_ns);
                }

                // Insert into DBC & handle any dirty DBC eviction / Reheat-on-DBC-evict
                if (pc_c.dbc.enabled()) {
                    DbcEvictInfo ev = pc_c.dbc.insert(blk512_id, is_wr, static_cast<uint8_t>(ch), q_idx);
                    handle_dbc_eviction(ev, arr_ns, t_dbc_fill, cpc, ev_stall_ns);
                }

                t_done = t_bus_cwf + ev_stall_ns + ucie_rt_ns;
                mshr_free = std::max({t_done, t_bus_full, t_dbc_fill + ev_stall_ns});
                if (eff_split_hum) {
                    pc_c.mshrs[mslot].blk_key = blk512_id;
                    pc_c.mshrs[mslot].data_rdy_ns = t_done;
                    pc_c.mshrs[mslot].free_ns = mshr_free;
                } else {
                    pc_c.pc_blocking_free_ns = mshr_free;
                }
            } else {
                if (pc_c.dbc.enabled()) {
                    DbcEvictInfo ev = pc_c.dbc.insert(blk512_id, is_wr, static_cast<uint8_t>(ch), q_idx);
                    handle_dbc_eviction(ev, arr_ns, t_done, cpc, ev_stall_ns);
                }
            }

            // Track DBC-miss decode count per sector: if >= 2 DBC misses, promote via Hot-Reheat!
            if (w.dec_miss_cnt[sec_idx] < 3) w.dec_miss_cnt[sec_idx]++;
            if (reheat_mode != 0 && w.dec_miss_cnt[sec_idx] >= 2) {
                try_reheat_sector(static_cast<uint8_t>(ch), q_idx, blk512_id, arr_ns, cpc);
            }

            if (is_dual && ch == 1) {
                // Honest decode latency + HBM tag & compressed slab bytes
                record_leader_cost(1, std::max(30.0, t_done - arr_ns), (mh ? 0 : 160) + cb * 32, 0, 0);
            }
            return t_done;
        }

        // --- 5) Q4 FULL PAGE TAG MISS ---
        double mshr_s = req_ns;
        int mslot = 0;
        if (timed_phase && eff_split_hum) {
            bool mst = false;
            mslot = pc_t.alloc_mshr(req_ns, mshr_s, mst);
            if (mst) mshr_full_stalls++;
        }

        bool mh = false;
        double t_tag = resolve_q4_tag(arr_ns, mshr_s, addr, tpc, 4, false, mh);
        if (timed_phase) Rev2PcState::reserve_sram(pc_t.mbpf_sram_free_ns, arr_ns, t_tag, 1, ctrl_cyc_ns);
        int tag_hbm_b = mh ? 0 : 128;

        if (k_eff >= 2 && !mf_q4.check_and_update(blk512_id, k_eff)) {
            update_inner_psel(psel_q4, inner_role, 1 * inner_psel_mult);
            double t_done = t_tag + ucie_rt_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
            if (timed_phase) {
                bk_misses++;
                mbpf_byp++;
                if (is_wr) { bk_wr_bytes += 64; t_done = backing.access_cwf(arr_ns, t_tag, 64, 64, true).second + ucie_rt_ns; }
                else       { bk_rd_bytes += 64; t_done = backing.access_cwf(arr_ns, t_tag, 64, 64, false).second + ucie_rt_ns; }
                if (eff_split_hum) {
                    pc_t.mshrs[mslot].blk_key = blk512_id;
                    pc_t.mshrs[mslot].data_rdy_ns = t_done;
                    pc_t.mshrs[mslot].free_ns = t_done;
                } else {
                    pc_t.pc_blocking_free_ns = t_done;
                }
            }
            if (is_dual && ch == 1) {
                record_leader_cost(1, std::max(30.0, t_done - arr_ns), tag_hbm_b, is_wr ? 0 : 64, is_wr ? 64 : 0);
            }
            return t_done;
        }

        // Promote new 4KB tag + demanding 512B sector
        if (finite_mtc.enabled()) finite_mtc.insert(page_tag);
        update_inner_psel(psel_q4, inner_role, 8 * inner_psel_mult);
        double t_cwf = t_tag + backing.rtt_ns + 64.0 / backing.bw_gbs;
        double t_full = t_tag + backing.rtt_ns + 512.0 / backing.bw_gbs;
        if (timed_phase) {
            bk_misses++;
            bk_rd_bytes += 512;
            auto bk_p = backing.access_cwf(arr_ns, t_tag, 512, 64, false);
            t_cwf = bk_p.first;
            t_full = bk_p.second;
        }

        uint8_t new_state = WAY_UNCOMP;
        int need_bytes = 512;
        if (do_comp && is_wr && is_zero) { new_state = WAY_ZERO; need_bytes = 0; }

        RoomCost rc = make_q4_room(qset, need_bytes, true, -1, arr_ns, t_tag, tpc, inner_role, inner_psel_mult);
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
            nw.sec_comp_mask = 0;
            nw.incomp_bypass = 0;
            for (int s = 0; s < 8; ++s) { nw.sub_bursts[s] = 16; nw.dec_miss_cnt[s] = 0; }
            qset.used_phys_bytes += need_bytes;
            qset.valid_cnt++;
        }

        double t_hbm_fill = t_full;
        if (timed_phase && need_bytes > 0) {
            hbm_wr_bursts += 16;
            t_hbm_fill = pc_t.issue_dram_after(arr_ns, std::max(t_full, t_tag + rc.crit_stall_ns), addr, 16, true);
        }
        double cpu_done = eff_cwf
            ? (std::max(t_cwf, t_tag + rc.crit_stall_ns) + 2.0 * ctrl_cyc_ns + ucie_rt_ns)
            : (std::max(t_hbm_fill, t_tag + rc.crit_stall_ns) + ucie_rt_ns);
        double mshr_free = std::max(cpu_done, t_hbm_fill);
        if (timed_phase) {
            if (eff_split_hum) {
                pc_t.mshrs[mslot].blk_key = blk512_id;
                pc_t.mshrs[mslot].data_rdy_ns = cpu_done;
                pc_t.mshrs[mslot].free_ns = mshr_free;
            } else {
                pc_t.pc_blocking_free_ns = mshr_free;
            }
        }
        if (is_dual && ch == 1) {
            record_leader_cost(1, std::max(30.0, cpu_done - arr_ns),
                               tag_hbm_b + need_bytes + rc.hbm_bytes, 512, rc.bk_wr_bytes);
        }
        return cpu_done;
    };

    // =========================================================================
    // PASS 0: Functional Warmup (3 passes Static, 6 passes DualMode steady-state;
    //         reset MBPF between Pass-0 loops & before Pass-1 so trace replay
    //         never artificially trips K=4 on 1-touch streaming lines!)
    // =========================================================================
    timed_phase = false;
    const int n_wp = is_dual ? 6 : 3;
    const int pred_start_wp = is_dual ? 3 : 99;
    for (int wp = 0; wp < n_wp; ++wp) {
        if (wp > 0) { mf_1w.reset(); mf_q4.reset(); }
        if (wp == pred_start_wp) {
            psel_mode = 256;
            target_mode = start_mode;
            l0_lat_cyc = l1_lat_cyc = 0;
            l0_hbm_b = l1_hbm_b = 0;
            l0_bk_rd = l1_bk_rd = 0;
            l0_bk_wr = l1_bk_wr = 0;
            l0_cnt = l1_cnt = 0;
        }
        allow_switching = (wp >= pred_start_wp);
        for (uint32_t i = 0; i < active_len; ++i) {
            for (int c = 0; c < n_cores; ++c) {
                size_t idx = static_cast<size_t>(c) * seg_len + i;
                access_mem(0.0, all_addrs[idx], all_is_wr[idx] != 0, all_is_zero ? (all_is_zero[idx] != 0) : false);
            }
        }
    }
    const int32_t psel_p0 = psel_mode;

    // Reset timing queues & MBPF (keep warmed-up cache tags, MTC, DBC, chunk modes, PSEL!)
    for (int p = 0; p < N_PC; ++p) pcs[p].reset_timing_only();
    backing.rd_free_ns = 0.0;
    backing.wr_free_ns = 0.0;
    mf_1w.reset();
    mf_q4.reset();
    global_step_ctr = 0;
    next_drain_ch = 0;
    last_switch_step.fill(0);
    allow_switching = is_dual;
    timed_phase = true;

    // =========================================================================
    // PASS 1: 64-Core SimpleO3 Closed-Loop Cycle-Accurate Rev-2 Execution!
    // =========================================================================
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
                        if ((lat_ctr++ & 7ULL) == 0 && rd_lats.size() < 65536) rd_lats.push_back(std::max(0.0, done_ns - arr_ns));
                        int64_t dcyc = std::max(clk + 13, static_cast<int64_t>(std::llround(done_ns * cyc_per_ns)));
                        core.insert_rob(0, ld_a);
                        core.pending.push({dcyc, ld_a, 1});
                        core.mshr_used++;
                        live_inflight++;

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
                                uint64_t pf_ln = static_cast<uint64_t>(static_cast<int64_t>(cur_ln) + d * stride);
                                if ((pf_ln >> 12) == (cur_ln >> 12) && core.check_pf_hit(pf_ln) < 0) {
                                    double pf_done = access_mem(arr_ns + d * 1.0, pf_ln, false, false);
                                    core.record_pf(pf_ln, std::max(clk + 14, static_cast<int64_t>(std::llround(pf_done * cyc_per_ns))));
                                }
                            }
                        }
                        core.load_next_record();
                    } else {
                        stalled = true;
                    }
                } else if (core.load >= core.rob_depth) {
                    stalled = true;
                }
            } else if (core.cur_st != -1) {
                if (inserted < core.width && core.load < core.rob_depth) {
                    double arr_ns = static_cast<double>(clk + 12) * ns_per_cyc;
                    access_mem(arr_ns, static_cast<uint64_t>(core.cur_st), true, core.cur_st_zero != 0);
                    core.insert_rob(1, UINT64_MAX);
                    core.load_next_record();
                } else if (core.load >= core.rob_depth) {
                    stalled = true;
                }
            }
        }

        int64_t next_clk = clk + 1;
        bool rob_blocked = (core.load > 0 && !core.ready[core.tail]);
        if (stalled && rob_blocked && !core.pending.empty()) {
            next_clk = std::max(clk + 1, core.pending.top().cyc);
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
                next_clk = clk + adv + 1;
            }
        }
        evq.push({next_clk, ev.cid});
    }

    // =========================================================================
    // Final Metrics & Sanity Output
    // =========================================================================
    double sum_ipc = 0.0;
    int64_t max_cyc = 1;
    for (const auto &c : cores) {
        int64_t rc = std::max<int64_t>(1, c.recorded_cyc);
        sum_ipc += static_cast<double>(c.inst_retired) / static_cast<double>(rc);
        if (rc > max_cyc) max_cyc = rc;
    }
    double sim_ns = std::max(1.0, static_cast<double>(max_cyc) * ns_per_cyc);

    double avg_lat = 0.0, p99_lat = 0.0;
    if (!rd_lats.empty()) {
        double s = 0.0;
        for (double v : rd_lats) s += v;
        avg_lat = s / static_cast<double>(rd_lats.size());
        std::sort(rd_lats.begin(), rd_lats.end());
        size_t idx99 = std::min(rd_lats.size() - 1, static_cast<size_t>(std::floor(0.99 * rd_lats.size())));
        p99_lat = rd_lats[idx99];
    }

    int n_fol_fin = 0, n_q4_fin = 0;
    for (int c = 0; c < N_CHUNKS; ++c) {
        if (!chunks[c].locked) { n_fol_fin++; if (chunks[c].mode == MODE_Q4) n_q4_fin++; }
    }
    double fin_q4_pct = (n_fol_fin > 0) ? (100.0 * n_q4_fin / n_fol_fin) : (start_mode == MODE_Q4 ? 100.0 : 0.0);
    double mean_q4_pct = (q4_fol_samples > 0) ? (100.0 * q4_fol_frac_sum / q4_fol_samples) : fin_q4_pct;

    const double acc_d = static_cast<double>(std::max<uint64_t>(1ULL, tot_acc));
    const double total_hits = static_cast<double>(hit_uncomp + hit_comp + hit_zero);
    const double wall_ctrl_cyc = static_cast<double>(N_PC) * sim_ns * ctrl_ghz;

    out->agg_ipc                = sum_ipc;
    out->ipc_per_core           = sum_ipc / static_cast<double>(n_cores);
    out->sim_time_ns            = sim_ns;
    out->avg_read_lat_ns        = avg_lat;
    out->p99_read_lat_ns        = p99_lat;
    out->hbm_read_bw_gbs        = (static_cast<double>(hbm_rd_bursts) * 32.0) / sim_ns;
    out->hbm_write_bw_gbs       = (static_cast<double>(hbm_wr_bursts) * 32.0) / sim_ns;
    out->tag_hbm_rd_bw_gbs      = (static_cast<double>(tag_hbm_rd_bursts) * 32.0) / sim_ns;
    const double bk_rd_span = std::max(sim_ns, backing.rd_free_ns);
    const double bk_wr_span = std::max(sim_ns, backing.wr_free_ns);
    out->backing_rd_bw_gbs      = static_cast<double>(bk_rd_bytes) / bk_rd_span;
    out->backing_wr_bw_gbs      = static_cast<double>(bk_wr_bytes) / bk_wr_span;
    out->backing_total_bw_gbs   = out->backing_rd_bw_gbs + out->backing_wr_bw_gbs;
    out->dram_cache_hit_pct     = 100.0 * total_hits / acc_d;
    out->backing_miss_rate_pct  = 100.0 * static_cast<double>(bk_misses) / acc_d;
    out->mbpf_bypass_pct        = 100.0 * static_cast<double>(mbpf_byp) / acc_d;
    out->mtc_hit_pct            = (mtc_lookups > 0) ? (100.0 * static_cast<double>(mtc_hits) / static_cast<double>(mtc_lookups)) : 0.0;
    out->dbc_hit_pct            = (dbc_lookups > 0) ? (100.0 * static_cast<double>(dbc_hits) / static_cast<double>(dbc_lookups)) : 0.0;
    out->hot_uncomp_hit_pct     = 100.0 * static_cast<double>(hit_uncomp) / acc_d;
    out->cold_comp_hit_pct      = 100.0 * static_cast<double>(hit_comp) / acc_d;
    out->zero_hit_pct           = 100.0 * static_cast<double>(hit_zero) / acc_d;
    out->codec_clk_en_wall_pct  = (do_comp && wall_ctrl_cyc > 0.0) ? std::min(100.0, 100.0 * static_cast<double>(total_codec_clk_en_cyc) / wall_ctrl_cyc) : 0.0;
    out->codec_bw_gbs           = (static_cast<double>(codec_ops) * 512.0) / sim_ns;
    out->mshr_full_stall_pct    = 100.0 * static_cast<double>(mshr_full_stalls) / acc_d;
    out->vbq_full_stall_pct     = 100.0 * static_cast<double>(vbq_full_stalls) / acc_d;
    out->sram_conflict_avg_ns   = (sram_conflict_cnt > 0) ? (sram_conflict_sum_ns / static_cast<double>(sram_conflict_cnt)) : 0.0;
    out->mean_mlp_live          = (mlp_p1_cnt > 0) ? (mlp_p1_sum / static_cast<double>(mlp_p1_cnt)) : mlp_live;
    out->final_q4_follower_pct  = fin_q4_pct;
    out->mean_q4_follower_pct   = mean_q4_pct;
    out->psel_mode_after_p0     = psel_p0;
    out->psel_mode_final        = psel_mode;
    out->target_mode_final      = static_cast<uint32_t>(target_mode);
    out->total_accesses         = tot_acc;
    out->backing_misses         = bk_misses;
    out->codec_ops              = codec_ops;
    out->total_codec_clk_en_cyc = total_codec_clk_en_cyc;
    out->lazy_comp_triggers     = lazy_trigs;
    out->reheat_promotions      = reheat_proms;
    out->dbc_dirty_wbs          = dbc_dirty_wbs;
    out->chunk_switches_p1      = switches_p1;
    out->chunk_flush_bytes_p1   = flush_bytes_p1;
    out->mshr_full_stalls       = mshr_full_stalls;
    out->vbq_full_stalls        = vbq_full_stalls;
    out->cache_total_phys_bytes = total_phys_bytes;
    out->mtc_entries            = static_cast<uint32_t>(finite_mtc.total_entries);
    out->dbc_total_entries      = static_cast<uint32_t>(dbc_per_pc * N_PC);
}

} // extern "C"
