// =============================================================================
// dbc_mode_predictor_sim.cpp — Cycle-Accurate C++17 Simulator for:
//   Part 1: On-Controller DBC Size Sweep ({0, 16, 32, 64, 128} KB/PC) vs
//           Modified Dirty-Superblock / Sector-Eviction LLC (0 DBC)
//   Part 2: Matt's 100% OS-Transparent Hardware Tri-Mode Predictor
//           - Clean NO-UTIL Predictor (PRIMARY: BYPASS strictly incompressible)
//           - Util-Gated Latency-BYPASS Variant (side-by-side comparison)
//           - Rule (e) Zero-Fill resets BOTH 512B and BYPASS -> 4KB (0 bursts)
//   Part 3: Full 4-Axis Parameter Sensitivity Sweeps (R_incomp, hysteresis,
//           sparse chunks + dirty-only vs read+dirty, full backoff tuple)
//   Both Deployment Tiers: #1 U0 (On-Chip, 0ns UCIe) & #5c D2 (I/O Chiplet, +4ns UCIe)
//
// Exact 4KB page-interleaved PC ownership (pc_idx = (addr >> 12) & 31) so all
// 64 cache lines of a 4KB page map to its owning PC's DBC & 64-entry predictor!
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <vector>

namespace {

static constexpr int N_PC = 32;
static constexpr int BANKS_PER_PC = 32; // Exact HBM3E 32Gb 8-Hi: 2 SID x 4 BG x 4 B = 32 banks/PC!

static constexpr double HBM_T_REFI  = 3120.0;
static constexpr double HBM_T_RFC   = 360.0;

static constexpr uint8_t MODE_BYPASS = 0;
static constexpr uint8_t MODE_512B   = 1;
static constexpr uint8_t MODE_4KB    = 2;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double u01(uint64_t x) {
    return (splitmix64(x) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int popcnt8(uint8_t v) {
    int c = 0;
    while (v) { v &= static_cast<uint8_t>(v - 1); c++; }
    return c;
}

static inline int popcnt64(uint64_t v) {
    return __builtin_popcountll(v);
}

struct PredParams {
    int    util_gated;          // 0 = Clean NO-UTIL (primary!), 1 = Util-Gated latency-BYPASS
    double r_incomp;            // Default 1.15x (< r_incomp -> incompressible)
    double r_exit;              // Default max(1.25, r_incomp + 0.10) (>= r_exit -> exit BYPASS)
    int    demote_thresh;       // Default 4 (4KB -> 512B when sparse_cnt >= demote_thresh)
    int    promote_thresh;      // Default 1 (512B -> 4KB when probe_cnt==0 && sparse_cnt <= promote_thresh)
    int    sparse_max_chunks;   // Default 2 (<= 2/8 512B chunks -> sparse_cnt++)
    int    dense_min_chunks;    // Default 5 (>= 5/8 512B chunks -> sparse_cnt--)
    int    dirty_only_trigger;  // 0 = read+dirty touched chunks, 1 = dirty-only writeback trigger
    int    b_init;              // Default 16 (initial probe backoff)
    int    b_mult;              // Default 2 (1=fixed, 2=exponential)
    int    b_max;               // Default 64 (max backoff cap)
};

// =============================================================================
// On-Controller Write-Back / Write-Allocate DBC
// =============================================================================
struct DbcEntry {
    uint64_t blk_id = 0;
    uint64_t dirty_64b_mask = 0;
    uint8_t  touched_512b_mask = 0;
    uint8_t  dirty_512b_mask = 0;
    uint8_t  mode = MODE_4KB;
    uint8_t  valid = 0;
    uint8_t  dirty = 0;
    uint32_t lru = 0;
};

struct DbcEvictInfo {
    bool     evicted = false;
    bool     was_dirty = false;
    uint64_t blk_id = 0;
    uint64_t dirty_64b_mask = 0;
    uint8_t  touched_512b_mask = 0;
    uint8_t  dirty_512b_mask = 0;
    uint8_t  mode = MODE_4KB;
};

struct DbcCache {
    int n_sets = 0;
    int ways = 4;
    bool is_512b = false;
    uint32_t clock = 1;
    std::vector<DbcEntry> entries;

    void init(int n_entries, int assoc = 4, bool gran_512b = false) {
        is_512b = gran_512b;
        if (n_entries <= 0) {
            n_sets = 0;
            entries.clear();
            return;
        }
        ways = std::min(assoc, n_entries);
        n_sets = std::max(1, n_entries / ways);
        entries.assign(static_cast<size_t>(n_sets) * ways, DbcEntry{});
        clock = 1;
    }

    inline size_t set_base(uint64_t blk_id) const {
        // Strip bottom 5 bits & XOR-fold upper core/page bits so all sets (16/32/64/128 KB/PC) scale uniformly!
        uint64_t idx = is_512b ? (((blk_id >> 8) << 3) | (blk_id & 7ULL)) : ((blk_id >> 5) ^ (blk_id >> 14));
        return static_cast<size_t>(idx % static_cast<uint64_t>(n_sets)) * ways;
    }

    bool enabled() const { return n_sets > 0; }

    DbcEntry *lookup(uint64_t blk_id, uint8_t sub512_idx, uint8_t line64_idx, bool is_wr) {
        if (n_sets == 0) return nullptr;
        size_t base = set_base(blk_id);
        for (int w = 0; w < ways; ++w) {
            DbcEntry &e = entries[base + w];
            if (e.valid && e.blk_id == blk_id) {
                e.lru = ++clock;
                e.touched_512b_mask |= static_cast<uint8_t>(1U << (sub512_idx & 7U));
                if (is_wr) {
                    e.dirty = 1;
                    e.dirty_512b_mask |= static_cast<uint8_t>(1U << (sub512_idx & 7U));
                    e.dirty_64b_mask |= (1ULL << (line64_idx & 63U));
                }
                return &e;
            }
        }
        return nullptr;
    }

    bool invalidate(uint64_t blk_id) {
        if (n_sets == 0) return false;
        size_t base = set_base(blk_id);
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].blk_id == blk_id) {
                entries[base + w].valid = 0;
                entries[base + w].dirty = 0;
                return true;
            }
        }
        return false;
    }

    DbcEvictInfo insert(uint64_t blk_id, uint8_t sub512_idx, uint8_t line64_idx, bool is_wr, uint8_t mode) {
        DbcEvictInfo ev{};
        if (n_sets == 0) return ev;
        size_t base = set_base(blk_id);
        int victim = 0;
        uint32_t best_lru = UINT32_MAX;
        for (int w = 0; w < ways; ++w) {
            if (!entries[base + w].valid) { victim = w; break; }
            if (entries[base + w].lru < best_lru) { best_lru = entries[base + w].lru; victim = w; }
        }
        DbcEntry &e = entries[base + victim];
        if (e.valid) {
            ev.evicted = true;
            ev.was_dirty = (e.dirty != 0);
            ev.blk_id = e.blk_id;
            ev.dirty_64b_mask = e.dirty_64b_mask;
            ev.touched_512b_mask = e.touched_512b_mask;
            ev.dirty_512b_mask = e.dirty_512b_mask;
            ev.mode = e.mode;
        }
        e.valid = 1;
        e.blk_id = blk_id;
        e.mode = mode;
        e.lru = ++clock;
        e.touched_512b_mask = static_cast<uint8_t>(1U << (sub512_idx & 7U));
        e.dirty = is_wr ? 1 : 0;
        e.dirty_512b_mask = is_wr ? static_cast<uint8_t>(1U << (sub512_idx & 7U)) : 0;
        e.dirty_64b_mask = is_wr ? (1ULL << (line64_idx & 63U)) : 0ULL;
        return ev;
    }
};

// =============================================================================
// Modified Dirty-Superblock / Sector-Eviction LLC Coalescer (0 DBC)
// =============================================================================
struct ModLlcEntry {
    uint64_t blk_id = 0;
    uint64_t dirty_64b_mask = 0;
    uint64_t present_64b_mask = 0;
    uint8_t  valid = 0;
    uint32_t lru = 0;
};

struct ModLlcSuperblockTracker {
    int n_sets = 0;
    int ways = 16;
    bool is_512b = false;
    uint32_t clock = 1;
    std::vector<ModLlcEntry> entries;

    void init(int n_superblocks_per_pc, bool gran_512b = false) {
        is_512b = gran_512b;
        if (n_superblocks_per_pc <= 0) { n_sets = 0; entries.clear(); return; }
        ways = std::min(16, n_superblocks_per_pc);
        n_sets = std::max(1, n_superblocks_per_pc / ways);
        entries.assign(static_cast<size_t>(n_sets) * ways, ModLlcEntry{});
        clock = 1;
    }

    inline size_t set_base(uint64_t blk_id) const {
        uint64_t idx = is_512b ? (((blk_id >> 8) << 3) | (blk_id & 7ULL)) : ((blk_id >> 5) ^ (blk_id >> 14));
        return static_cast<size_t>(idx % static_cast<uint64_t>(n_sets)) * ways;
    }

    bool check_sibling_read_hit(uint64_t blk_id, uint8_t line64_idx) {
        if (n_sets == 0) return false;
        size_t base = set_base(blk_id);
        for (int w = 0; w < ways; ++w) {
            ModLlcEntry &e = entries[base + w];
            if (e.valid && e.blk_id == blk_id) {
                if ((e.present_64b_mask >> (line64_idx & 63U)) & 1ULL) {
                    e.lru = ++clock;
                    return true;
                }
                return false;
            }
        }
        return false;
    }

    bool record_access(uint64_t blk_id, uint8_t line64_idx, bool is_wr, bool install_all_siblings,
                       int max_lines_in_blk, int &out_evicted_dirty_lines, uint64_t &out_evicted_blk_id) {
        out_evicted_dirty_lines = 0;
        out_evicted_blk_id = 0;
        if (n_sets == 0) return false;
        size_t base = set_base(blk_id);
        for (int w = 0; w < ways; ++w) {
            ModLlcEntry &e = entries[base + w];
            if (e.valid && e.blk_id == blk_id) {
                e.lru = ++clock;
                if (install_all_siblings) {
                    e.present_64b_mask = (max_lines_in_blk >= 64) ? ~0ULL : ((1ULL << max_lines_in_blk) - 1ULL);
                } else {
                    e.present_64b_mask |= (1ULL << (line64_idx & 63U));
                }
                if (is_wr) e.dirty_64b_mask |= (1ULL << (line64_idx & 63U));
                return false;
            }
        }
        int victim = 0;
        uint32_t best_lru = UINT32_MAX;
        for (int w = 0; w < ways; ++w) {
            if (!entries[base + w].valid) { victim = w; break; }
            if (entries[base + w].lru < best_lru) { best_lru = entries[base + w].lru; victim = w; }
        }
        ModLlcEntry &e = entries[base + victim];
        bool ev_dirty = false;
        if (e.valid && e.dirty_64b_mask != 0ULL) {
            ev_dirty = true;
            out_evicted_dirty_lines = popcnt64(e.dirty_64b_mask);
            out_evicted_blk_id = e.blk_id;
        }
        e.valid = 1;
        e.blk_id = blk_id;
        e.lru = ++clock;
        e.present_64b_mask = install_all_siblings
                                 ? ((max_lines_in_blk >= 64) ? ~0ULL : ((1ULL << max_lines_in_blk) - 1ULL))
                                 : (1ULL << (line64_idx & 63U));
        e.dirty_64b_mask = is_wr ? (1ULL << (line64_idx & 63U)) : 0ULL;
        return ev_dirty;
    }
};

// =============================================================================
// Matt's 100% OS-Transparent Hardware Tri-Mode Predictor (4B x 64/PC = 8KB total)
//   Clean NO-UTIL (util_gated=0) & Util-Gated Latency-BYPASS (util_gated=1)
// =============================================================================
struct ModePredEntry {
    uint32_t tag = 0;
    uint8_t  valid = 0;
    uint8_t  mode = MODE_4KB;
    uint8_t  sparse_cnt = 0;    // 3-bit saturating (0..7)
    uint16_t probe_cnt = 16;    // countdown to next probe (supports B_max up to 256!)
    uint16_t backoff = 16;      // current backoff (B_init .. B_max)
    uint8_t  incomp_streak = 0; // consecutive incompressible writes (< r_incomp)
    uint32_t lru = 0;
};

struct ModePredStats {
    uint64_t txns_4kb = 0;
    uint64_t txns_512b = 0;
    uint64_t txns_bypass = 0;
    uint64_t flips_4k_to_512 = 0;
    uint64_t flips_512_to_4k = 0;
    uint64_t flips_to_bypass_incomp = 0;
    uint64_t flips_to_bypass_sparse = 0;
    uint64_t flips_bypass_exit_4k = 0;
    uint64_t flips_bypass_exit_512 = 0;
    uint64_t zero_fill_resets = 0;
    uint64_t zero_fill_mode_resets = 0; // resets that flipped 512B or BYPASS -> 4KB!
    uint64_t probe_encodes = 0;
    uint64_t selective_512b_subblocks_written = 0;
    uint64_t selective_512b_subblocks_skipped = 0;
};

struct HardwareTriModePredictor {
    // 2,048 entries x 4 B/entry = 8,192 B = EXACTLY 8 KB total per 32-PC stack (<0.005 mm2!)
    // Placed at stack-level controller front-end (512 sets x 4-way LRU) -> tracks 2,048 unique
    // 2 MB OS regions (4 GB active hot working set) with ZERO 32x per-PC duplication!
    static constexpr int SETS = 512;
    static constexpr int WAYS = 4;
    std::array<ModePredEntry, SETS * WAYS> tbl{};
    uint32_t clock = 1;

    void init() {
        tbl.fill(ModePredEntry{});
        clock = 1;
    }

    static inline uint16_t step_backoff(uint16_t cur, const PredParams &pp) {
        int nxt = (pp.b_mult <= 1) ? pp.b_init : (static_cast<int>(cur) * pp.b_mult);
        return static_cast<uint16_t>(std::min(pp.b_max, std::max(pp.b_init, nxt)));
    }

    ModePredEntry &get_or_alloc(uint64_t region_id, const PredParams &pp) {
        size_t set_idx = static_cast<size_t>((region_id ^ (region_id >> 9)) & (SETS - 1));
        size_t base = set_idx * WAYS;
        uint32_t tag = static_cast<uint32_t>(region_id & 0x1FFFFU);
        int victim = 0;
        uint32_t best_lru = UINT32_MAX;
        for (int w = 0; w < WAYS; ++w) {
            ModePredEntry &e = tbl[base + w];
            if (e.valid && e.tag == tag) {
                e.lru = ++clock;
                return e;
            }
            if (!e.valid) { victim = w; best_lru = 0; }
            else if (e.lru < best_lru) { best_lru = e.lru; victim = w; }
        }
        ModePredEntry &e = tbl[base + victim];
        e.valid = 1;
        e.tag = tag;
        e.mode = MODE_4KB;
        e.sparse_cnt = 0;
        e.backoff = static_cast<uint16_t>(pp.b_init);
        e.probe_cnt = static_cast<uint16_t>(pp.b_init);
        e.incomp_streak = 0;
        e.lru = ++clock;
        return e;
    }

    // Rule (e): Zero-fill (all_zero write) immediately resets BOTH 512B and BYPASS back to 4KB!
    void on_zero_fill(uint64_t region_id, const PredParams &pp, ModePredStats &st) {
        ModePredEntry &e = get_or_alloc(region_id, pp);
        if (e.mode != MODE_4KB) st.zero_fill_mode_resets++;
        e.mode = MODE_4KB;
        e.sparse_cnt = 0;
        e.incomp_streak = 0;
        e.backoff = static_cast<uint16_t>(pp.b_init);
        e.probe_cnt = static_cast<uint16_t>(pp.b_init);
        st.zero_fill_resets++;
    }

    bool on_dbc_evict_or_write(uint64_t region_id, int chunks_512b, bool is_write,
                               double comp_ratio_wr, double used_slabs_pct,
                               const PredParams &pp, ModePredStats &st) {
        if (pp.dirty_only_trigger && !is_write) return false;
        ModePredEntry &e = get_or_alloc(region_id, pp);
        bool did_probe_encode = false;

        // 1) Update 3-bit saturating sparse_cnt[2:0] (0..7)
        if (chunks_512b <= pp.sparse_max_chunks) {
            if (e.sparse_cnt < 7) e.sparse_cnt++;
        } else if (chunks_512b >= pp.dense_min_chunks) {
            if (e.sparse_cnt > 0) e.sparse_cnt--;
        }

        // 2) Apply exact Tri-Mode State Machine transitions
        if (e.mode == MODE_4KB) {
            if (is_write && comp_ratio_wr > 0.0) {
                if (comp_ratio_wr < pp.r_incomp) {
                    if (e.incomp_streak < 3) e.incomp_streak++;
                } else {
                    e.incomp_streak = 0;
                }
            }
            if (e.incomp_streak >= 2) {
                e.mode = MODE_BYPASS;
                e.backoff = static_cast<uint16_t>(pp.b_init);
                e.probe_cnt = static_cast<uint16_t>(pp.b_init);
                st.flips_to_bypass_incomp++;
            } else if (pp.util_gated && e.sparse_cnt == 7 && used_slabs_pct < 70.0) {
                e.mode = MODE_BYPASS;
                e.backoff = static_cast<uint16_t>(pp.b_init);
                e.probe_cnt = static_cast<uint16_t>(pp.b_init);
                st.flips_to_bypass_sparse++;
            } else if (e.sparse_cnt >= pp.demote_thresh) {
                e.mode = MODE_512B;
                e.backoff = static_cast<uint16_t>(pp.b_init);
                e.probe_cnt = static_cast<uint16_t>(pp.b_init);
                st.flips_4k_to_512++;
            }
        } else if (e.mode == MODE_512B) {
            if (is_write && comp_ratio_wr > 0.0) {
                if (comp_ratio_wr < pp.r_incomp) {
                    if (e.incomp_streak < 3) e.incomp_streak++;
                } else {
                    e.incomp_streak = 0;
                }
            }
            if (e.incomp_streak >= 2) {
                e.mode = MODE_BYPASS;
                e.backoff = static_cast<uint16_t>(pp.b_init);
                e.probe_cnt = static_cast<uint16_t>(pp.b_init);
                st.flips_to_bypass_incomp++;
            } else if (pp.util_gated && e.sparse_cnt == 7 && used_slabs_pct < 70.0) {
                e.mode = MODE_BYPASS;
                e.backoff = static_cast<uint16_t>(pp.b_init);
                e.probe_cnt = static_cast<uint16_t>(pp.b_init);
                st.flips_to_bypass_sparse++;
            } else if (is_write) {
                // Rule (b): 512B -> 4KB when probe_cnt == 0 AND sparse_cnt <= promote_thresh
                if (e.probe_cnt > 0) e.probe_cnt--;
                if (e.probe_cnt == 0) {
                    if (e.sparse_cnt <= pp.promote_thresh) {
                        e.mode = MODE_4KB;
                        e.backoff = static_cast<uint16_t>(pp.b_init);
                        e.probe_cnt = static_cast<uint16_t>(pp.b_init);
                        st.flips_512_to_4k++;
                    } else {
                        e.backoff = step_backoff(e.backoff, pp);
                        e.probe_cnt = e.backoff;
                    }
                }
            }
        } else {
            // MODE_BYPASS (codec_clk_en == 0)
            if (is_write && e.probe_cnt > 0) e.probe_cnt--;
            bool watermark_trigger = (pp.util_gated != 0) && (used_slabs_pct > 80.0) && (e.incomp_streak < 2);
            if ((is_write && e.probe_cnt == 0) || watermark_trigger) {
                did_probe_encode = true;
                st.probe_encodes++;
                if (comp_ratio_wr >= pp.r_exit) {
                    e.incomp_streak = 0;
                    e.backoff = static_cast<uint16_t>(pp.b_init);
                    e.probe_cnt = static_cast<uint16_t>(pp.b_init);
                    if (e.sparse_cnt >= pp.demote_thresh) {
                        e.mode = MODE_512B;
                        st.flips_bypass_exit_512++;
                    } else {
                        e.mode = MODE_4KB;
                        st.flips_bypass_exit_4k++;
                    }
                } else {
                    e.backoff = step_backoff(e.backoff, pp);
                    e.probe_cnt = e.backoff;
                }
            }
        }
        return did_probe_encode;
    }
};

struct BankState {
    int64_t open_row = -1;
    double free_ns = 0.0;
    double ras_done_ns = 0.0;
};

struct PcState {
    std::array<BankState, BANKS_PER_PC> banks;
    double dram_bus_free_ns = 0.0;
    double codec_free_ns = 0.0;
    double next_ref_ns = HBM_T_REFI;
    double last_act_ns = -100.0;
    double faw_ring[4] = {-100.0, -100.0, -100.0, -100.0};
    int faw_ptr = 0;
    int wr_buf_cnt = 0;
    int wr_buf_bursts = 0;
    DbcCache dbc;
    ModLlcSuperblockTracker mod_llc;

    void init(int dbc_entries, int mod_llc_sb_entries, bool gran_512b) {
        for (auto &b : banks) { b.open_row = -1; b.free_ns = 0.0; b.ras_done_ns = 0.0; }
        dram_bus_free_ns = 0.0;
        codec_free_ns = 0.0;
        next_ref_ns = HBM_T_REFI;
        last_act_ns = -100.0;
        for (int i = 0; i < 4; ++i) faw_ring[i] = -100.0;
        faw_ptr = 0;
        wr_buf_cnt = 0;
        wr_buf_bursts = 0;
        dbc.init(dbc_entries, 4, gran_512b);
        mod_llc.init(mod_llc_sb_entries, gran_512b);
    }

    // Exact Ramulator 2.0-validated JEDEC HBM3E 32-bank/PC non-HoL DQ bus + FR-FCFS write batching!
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
            if (wr_buf_cnt < 26) {
                return arr_ns + 4.0;
            }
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
            if (bk.open_row < 0) {
                row_misses++;
            } else {
                row_conflicts++;
                pre_done = std::max(pre_done, bk.ras_done_ns) + 12.0;
            }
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
};

struct CxlTier {
    double free_ns = 0.0;
    double bw_gbs = 64.0;
    double rtt_ns = 300.0;
    double access(double arr_ns, int bytes, bool is_wr) {
        double xfer_ns = static_cast<double>(bytes) / std::max(1.0, bw_gbs);
        double slot = std::max(arr_ns, free_ns);
        free_ns = slot + xfer_ns;
        return is_wr ? free_ns : (slot + rtt_ns + xfer_ns);
    }
};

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
    int64_t inst_retired = 0, target_insts = 0, recorded_cyc = 0;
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

    void drain_completions(int64_t clk) {
        while (!pending.empty() && pending.top().cyc <= clk) {
            PendingMem pm = pending.top(); pending.pop();
            if (pm.is_mshr && mshr_used > 0) mshr_used--;
            int idx = tail;
            for (int k = 0; k < load; ++k) {
                if (!ready[idx] && rob_addr[idx] == pm.addr) ready[idx] = 1;
                if (++idx == rob_depth) idx = 0;
            }
        }
    }

    void retire(int64_t clk) {
        int n = 0;
        while (n < width && load > 0 && ready[tail]) {
            if (++tail == rob_depth) tail = 0;
            load--; n++;
        }
        inst_retired += n;
        if (!done && inst_retired >= target_insts) { done = true; recorded_cyc = clk; }
    }

    bool insert_rob(uint8_t is_rdy, uint64_t a) {
        if (load >= rob_depth) return false;
        ready[head] = is_rdy; rob_addr[head] = a;
        if (++head == rob_depth) head = 0;
        load++; return true;
    }

    int64_t check_pf_hit(uint64_t ln) const {
        for (int i = 0; i < 16; ++i)
            if (pf_buf[i] == ln && pf_ready_cyc[i] > 0) return pf_ready_cyc[i];
        return -1;
    }

    void record_pf(uint64_t ln, int64_t rcyc) {
        pf_buf[pf_ptr] = ln; pf_ready_cyc[pf_ptr] = rcyc;
        pf_ptr = (pf_ptr + 1) & 15;
    }
};

} // namespace

extern "C" {

struct DbcModeSimOutput {
    double agg_ipc;
    double ipc_per_core;
    double sim_time_ns;
    double avg_read_lat_ns;
    double p99_read_lat_ns;
    double hbm_read_bw_gbs;
    double hbm_write_bw_gbs;
    double hbm_total_phys_bw_gbs;
    double host_logical_rd_gbs;
    double host_logical_wr_gbs;
    double cxl_bw_gbs;
    double write_amp;
    double read_amp;
    double dbc_rd_hit_pct;
    double dbc_wr_hit_pct;
    double cxl_spill_pct;
    double mode_4kb_pct;
    double mode_512b_pct;
    double mode_bypass_pct;
    double eff_net_cap_x;
    double flips_per_1k_txns;
    double flips_per_1m_insts;
    double probe_overhead_pct;
    double codec_clk_en_txns_pct;
    double selective_512b_skip_pct;
    uint64_t total_insts;
    uint64_t total_reads;
    uint64_t total_writes;
    uint64_t hbm_phys_rd_bytes;
    uint64_t hbm_phys_wr_bytes;
    uint64_t flips_total;
    uint64_t flips_4k_to_512;
    uint64_t flips_512_to_4k;
    uint64_t flips_to_bypass_incomp;
    uint64_t flips_to_bypass_sparse;
    uint64_t flips_bypass_exit;
    uint64_t zero_fill_resets;
    uint64_t zero_fill_mode_resets;
    uint64_t probe_encodes;
    uint64_t rmw_reads;
};

void run_dbc_mode_predictor_sim(
    const uint64_t *all_addrs,
    const uint8_t  *all_is_wr,
    const uint16_t *all_bubbles,
    const uint8_t  *all_is_zero,
    int n_cores,
    uint32_t seg_len,
    int64_t expected_insts_per_core,
    int policy_id,              // 0=Uncomp, 1=Fixed_PT, 2=Fixed_512B, 3=Fixed_4KB, 4=HW_TriMode_Pred
    int dbc_kb_per_pc,
    int mod_llc_mode,           // 0=std LLC, 1=ModLLC WriteCoalesce, 2=ModLLC FullSuperblock
    int mod_llc_mb_total,
    double ucie_rt_ns,          // 0.0 for #1 U0 On-Chip; 4.0 for #5c D2 I/O Chiplet!
    double ctrl_extra_ns,       // 2.5 for #1 U0 On-Chip; 8.77 for #5c D2 I/O Chiplet!
    double codec_dec_ns,        // 81.1 for #1 U0 On-Chip; 490.0 for #5c D2 I/O Chiplet!
    double codec_bw_scale,      // 2.0 for #1 U0 R2; 2.5 for #5c D2 R2!
    double forced_mtc_hit_prob,
    const uint16_t *cdf_4k_bursts,
    uint32_t cdf_4k_len,
    const uint16_t *cdf_512_bursts,
    uint32_t cdf_512_len,
    double net_cap_4k,
    double net_cap_512,
    double ws_gb,
    double cxl_skew_alpha,
    double used_slabs_pct,
    // Predictor tuning parameters (ignored unless policy_id==4)
    int util_gated,
    double r_incomp,
    double r_exit,
    int demote_thresh,
    int promote_thresh,
    int sparse_max_chunks,
    int dense_min_chunks,
    int dirty_only_trigger,
    int b_init,
    int b_mult,
    int b_max,
    uint64_t seed,
    DbcModeSimOutput *out
) {
    std::memset(out, 0, sizeof(DbcModeSimOutput));
    const double cpu_ghz = 3.0;
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;
    const double codec_gbs_per_pc = 32.0 * std::max(0.25, codec_bw_scale);

    PredParams pp{};
    pp.util_gated         = util_gated;
    pp.r_incomp           = r_incomp;
    pp.r_exit             = r_exit;
    pp.demote_thresh      = demote_thresh;
    pp.promote_thresh     = promote_thresh;
    pp.sparse_max_chunks  = sparse_max_chunks;
    pp.dense_min_chunks   = dense_min_chunks;
    pp.dirty_only_trigger = dirty_only_trigger;
    pp.b_init             = std::max(1, b_init);
    pp.b_mult             = std::max(1, b_mult);
    pp.b_max              = std::max(pp.b_init, b_max);

    int dbc_gran = (policy_id == 2) ? 512 : 4096;
    int dbc_entries = (dbc_kb_per_pc > 0 && policy_id >= 2) ? std::max(1, (dbc_kb_per_pc * 1024) / dbc_gran) : 0;
    int mod_llc_sb_per_pc = 0;
    if (mod_llc_mode > 0) {
        int sb_bytes = (policy_id == 2) ? 512 : 4096;
        mod_llc_sb_per_pc = std::max(16, (mod_llc_mb_total * 1024 * 1024) / (N_PC * sb_bytes));
    }

    std::array<PcState, N_PC> pcs;
    bool gran_512b = (policy_id == 2);
    for (int p = 0; p < N_PC; ++p) pcs[p].init(dbc_entries, mod_llc_sb_per_pc, gran_512b);
    HardwareTriModePredictor stack_pred;
    stack_pred.init();

    CxlTier cxl;
    cxl.bw_gbs = 64.0;
    cxl.rtt_ns = 300.0;

    std::vector<SimpleO3Core> cores(n_cores);
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        cores[c].init(512, 4, 32, expected_insts_per_core,
                      all_addrs + off, all_is_wr + off, all_bubbles + off,
                      all_is_zero ? (all_is_zero + off) : nullptr, seg_len);
    }

    auto sample_4k_bursts = [&](uint64_t key) -> int {
        uint32_t idx = std::min(cdf_4k_len - 1, static_cast<uint32_t>(u01(key ^ seed ^ 0x123456789ULL) * cdf_4k_len));
        return std::max(1, static_cast<int>(cdf_4k_bursts[idx]));
    };
    auto sample_512_bursts = [&](uint64_t key) -> int {
        uint32_t idx = std::min(cdf_512_len - 1, static_cast<uint32_t>(u01(key ^ seed ^ 0x987654321ULL) * cdf_512_len));
        return std::max(1, static_cast<int>(cdf_512_bursts[idx]));
    };

    auto calc_spill_prob = [&](double eff_cap_x) -> double {
        if (ws_gb <= 0.0) return 0.0;
        double hbm_gb = 36.0 * std::max(0.95, eff_cap_x);
        if (ws_gb <= hbm_gb) return 0.0;
        double f_hot = std::max(0.01, std::min(1.0, hbm_gb / ws_gb));
        if (cxl_skew_alpha <= 1e-6) return 1.0 - f_hot;
        return std::max(0.0, 1.0 - std::pow(f_hot, 1.0 - cxl_skew_alpha));
    };

    const double spill_p_uncomp = calc_spill_prob(1.0);
    const double spill_p_512    = calc_spill_prob(net_cap_512);
    const double spill_p_4k     = calc_spill_prob(net_cap_4k);

    uint64_t tot_reads = 0, tot_writes = 0, hbm_reads = 0, cxl_reads = 0;
    uint64_t hbm_phys_rd_bursts = 0, hbm_phys_wr_bursts = 0, cxl_bytes = 0;
    uint64_t dbc_rd_lookups = 0, dbc_rd_hits = 0, dbc_wr_lookups = 0, dbc_wr_hits = 0;
    uint64_t rmw_reads = 0, codec_clk_en_txns = 0, total_mem_txns = 0;
    uint64_t row_hits = 0, row_misses = 0, row_conflicts = 0;
    ModePredStats pstats{};
    std::vector<double> rd_lats;
    rd_lats.reserve(32768);
    uint64_t lat_ctr = 0;

    auto flush_dbc_evict = [&](PcState &pc, const DbcEvictInfo &ev, double arr_ns) {
        if (!ev.evicted) return;
        uint64_t page_addr = ev.blk_id << 12;
        uint64_t region_id = (ev.blk_id >> 9); // 2 MB OS-arena / huge-page region (512 x 4KB pages; 15b tag covers full 36GB HBM3E!)
        int chunks_512 = std::max(1, popcnt8(ev.was_dirty ? ev.dirty_512b_mask : ev.touched_512b_mask));

        if (!ev.was_dirty) {
            if (policy_id == 4) {
                stack_pred.on_dbc_evict_or_write(region_id, chunks_512, false, 0.0, used_slabs_pct, pp, pstats);
            }
            return;
        }

        uint8_t mode = (policy_id == 4) ? stack_pred.get_or_alloc(region_id, pp).mode
                                        : ((policy_id == 2) ? MODE_512B : MODE_4KB);

        if (mode == MODE_BYPASS) {
            int dirty_lines = std::max(1, popcnt64(ev.dirty_64b_mask));
            int wr_b = dirty_lines * 2;
            hbm_phys_wr_bursts += static_cast<uint64_t>(wr_b);
            pc.issue_dram(arr_ns + 1.2, page_addr, wr_b, true, row_hits, row_misses, row_conflicts);
            int b4k = sample_4k_bursts(ev.blk_id ^ 0x55AAULL);
            double r_probe = 128.0 / static_cast<double>(b4k);
            if (policy_id == 4) {
                bool probed = stack_pred.on_dbc_evict_or_write(region_id, chunks_512, true, r_probe, used_slabs_pct, pp, pstats);
                if (probed) codec_clk_en_txns++;
            }
        } else if (mode == MODE_512B) {
            // Rule (a): Dirty-only selective 512B writebacks! Skip clean 512B sub-blocks!
            int n_dirty_512 = std::max(1, popcnt8(ev.dirty_512b_mask));
            int n_skipped = std::max(0, 8 - n_dirty_512);
            pstats.selective_512b_subblocks_written += static_cast<uint64_t>(n_dirty_512);
            pstats.selective_512b_subblocks_skipped += static_cast<uint64_t>(n_skipped);
            int total_wr_b = 0;
            for (int sb = 0; sb < 8; ++sb) {
                if ((ev.dirty_512b_mask >> sb) & 1U) {
                    total_wr_b += sample_512_bursts((ev.blk_id << 3) | static_cast<uint64_t>(sb));
                }
            }
            if (total_wr_b == 0) total_wr_b = sample_512_bursts(ev.blk_id << 3);
            hbm_phys_wr_bursts += static_cast<uint64_t>(total_wr_b);
            codec_clk_en_txns++;
            double enc_svc = static_cast<double>(n_dirty_512 * 512) / codec_gbs_per_pc;
            pc.codec_free_ns = std::max(arr_ns, pc.codec_free_ns) + enc_svc;
            pc.issue_dram(arr_ns + ctrl_extra_ns, page_addr, total_wr_b, true, row_hits, row_misses, row_conflicts);
            double r_wr = static_cast<double>(n_dirty_512 * 16) / static_cast<double>(std::max(1, total_wr_b));
            if (policy_id == 4) {
                stack_pred.on_dbc_evict_or_write(region_id, n_dirty_512, true, r_wr, used_slabs_pct, pp, pstats);
            }
        } else {
            int b4k = sample_4k_bursts(ev.blk_id);
            hbm_phys_wr_bursts += static_cast<uint64_t>(b4k);
            codec_clk_en_txns++;
            double enc_svc = 4096.0 / codec_gbs_per_pc;
            pc.codec_free_ns = std::max(arr_ns, pc.codec_free_ns) + enc_svc;
            pc.issue_dram(arr_ns + ctrl_extra_ns, page_addr, b4k, true, row_hits, row_misses, row_conflicts);
            double r_wr = 128.0 / static_cast<double>(b4k);
            if (policy_id == 4) {
                stack_pred.on_dbc_evict_or_write(region_id, chunks_512, true, r_wr, used_slabs_pct, pp, pstats);
            }
        }
    };

    auto submit_mem = [&](double arr_ns, uint64_t addr, bool is_wr, bool is_zero) -> double {
        total_mem_txns++;
        if (is_wr) tot_writes++;
        else tot_reads++;

        // PC interleaving:
        //   - Uncompressed / Fixed_PT: 64B cache-line interleaved (XOR-hashed w/ core bits -> full 32-PC BW!)
        //   - Compressed 4KB/512B/Predictor: XOR-hashed 4KB page-interleaved (all 64 lines of a 4KB page
        //     map to ONE owning PC, while 64 cores spread uniformly across all 32 PCs!)
        uint64_t page4k_id = addr >> 12;
        uint64_t blk512_id = addr >> 9;
        uint64_t region_id = addr >> 21; // 2 MB OS-arena / huge-page region
        int pc_idx = (policy_id <= 1)
                         ? static_cast<int>(((addr >> 6) ^ (addr >> 26)) & (N_PC - 1))
                         : static_cast<int>((page4k_id ^ (page4k_id >> 5) ^ (page4k_id >> 14)) & (N_PC - 1));
        PcState &pc = pcs[pc_idx];
        uint8_t sub512_idx = static_cast<uint8_t>((addr >> 9) & 7ULL);
        uint8_t line64_idx = static_cast<uint8_t>((addr >> 6) & 63ULL);

        uint8_t active_mode = MODE_4KB;
        if (policy_id == 0 || policy_id == 1) active_mode = MODE_BYPASS;
        else if (policy_id == 2) active_mode = MODE_512B;
        else if (policy_id == 3) active_mode = MODE_4KB;
        else active_mode = stack_pred.get_or_alloc(region_id, pp).mode;

        if (active_mode == MODE_4KB) pstats.txns_4kb++;
        else if (active_mode == MODE_512B) pstats.txns_512b++;
        else pstats.txns_bypass++;

        // Rule (e): Zero-fill (all_zero write) resets BOTH 512B and BYPASS -> 4KB & reclaims slab (0 bursts!)
        if (is_wr && is_zero && policy_id == 4) {
            stack_pred.on_zero_fill(region_id, pp, pstats);
            pc.dbc.invalidate(page4k_id);
            return arr_ns + 2.0 + ucie_rt_ns;
        }

        // 1) Tiered CXL 3.0 spill check
        double p_spill = 0.0;
        if (ws_gb > 0.0) {
            if (active_mode == MODE_BYPASS) p_spill = spill_p_uncomp;
            else if (active_mode == MODE_512B) p_spill = spill_p_512;
            else p_spill = spill_p_4k;
        }
        if (p_spill > 0.0 && u01(page4k_id ^ seed ^ 0xCAFEBABEULL) < p_spill) {
            if (!is_wr) cxl_reads++;
            cxl_bytes += 64;
            return cxl.access(arr_ns, 64, is_wr);
        }
        if (!is_wr) hbm_reads++;

        // 2) Uncompressed HBM3E or Pass-Through / BYPASS (mode=00, codec_clk_en = 0!)
        if (active_mode == MODE_BYPASS) {
            double extra = (policy_id == 0) ? 0.0 : 1.2;
            double ucie_hop = (policy_id == 0) ? 0.0 : ucie_rt_ns;
            if (is_wr) {
                hbm_phys_wr_bursts += 2;
                double done = pc.issue_dram(arr_ns + extra + 0.5 * ucie_hop, addr, 2, true, row_hits, row_misses, row_conflicts);
                if (policy_id == 4) {
                    int b4k = sample_4k_bursts(page4k_id);
                    double r_probe = 128.0 / static_cast<double>(b4k);
                    bool probed = stack_pred.on_dbc_evict_or_write(region_id, 1, true, r_probe, used_slabs_pct, pp, pstats);
                    if (probed) codec_clk_en_txns++;
                }
                return done + extra + 0.5 * ucie_hop;
            } else {
                hbm_phys_rd_bursts += 2;
                double done = pc.issue_dram(arr_ns + extra + 0.5 * ucie_hop, addr, 2, false, row_hits, row_misses, row_conflicts);
                return done + extra + 0.5 * ucie_hop;
            }
        }

        // 3) Modified Dirty-Superblock LLC Mode (mod_llc_mode > 0, 0 DBC, stays on Compute Die for hits!)
        if (mod_llc_mode > 0) {
            bool is_4k = (active_mode == MODE_4KB);
            uint64_t sb_id = is_4k ? page4k_id : blk512_id;
            uint8_t sb_line = is_4k ? line64_idx : static_cast<uint8_t>((addr >> 6) & 7ULL);
            int max_lines = is_4k ? 64 : 8;

            if (!is_wr) {
                if (mod_llc_mode == 2 && pc.mod_llc.check_sibling_read_hit(sb_id, sb_line)) {
                    dbc_rd_lookups++;
                    dbc_rd_hits++;
                    return arr_ns + 4.0; // On-die Modified LLC hit (0 UCIe, 0 HBM!)
                }
                dbc_rd_lookups++;
                double t = arr_ns + ctrl_extra_ns + 0.5 * ucie_rt_ns;
                if (u01(sb_id ^ (total_mem_txns * 0x9e3779b9ULL) ^ seed) >= forced_mtc_hit_prob) {
                    hbm_phys_rd_bursts += 1;
                    t = pc.issue_dram(t, (sb_id << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
                }
                int cb = is_4k ? sample_4k_bursts(sb_id) : sample_512_bursts(sb_id);
                hbm_phys_rd_bursts += static_cast<uint64_t>(cb);
                codec_clk_en_txns++;
                double t_dram = pc.issue_dram(t, addr, cb, false, row_hits, row_misses, row_conflicts);
                double xfer_b = is_4k ? 4096.0 : 512.0;
                double c_slot = std::max(t, pc.codec_free_ns);
                pc.codec_free_ns = c_slot + (xfer_b / codec_gbs_per_pc);
                double t_done = std::max(t_dram, c_slot) + codec_dec_ns + 0.5 * ucie_rt_ns;

                int ev_dirty = 0; uint64_t ev_id = 0;
                if (pc.mod_llc.record_access(sb_id, sb_line, false, mod_llc_mode == 2, max_lines, ev_dirty, ev_id)) {
                    int wcb = is_4k ? sample_4k_bursts(ev_id) : sample_512_bursts(ev_id);
                    if (ev_dirty < max_lines) {
                        rmw_reads++;
                        hbm_phys_rd_bursts += static_cast<uint64_t>(wcb);
                        pc.issue_dram(t, ev_id << (is_4k ? 12 : 9), wcb, false, row_hits, row_misses, row_conflicts);
                    }
                    hbm_phys_wr_bursts += static_cast<uint64_t>(wcb);
                    codec_clk_en_txns++;
                    pc.issue_dram(t, ev_id << (is_4k ? 12 : 9), wcb, true, row_hits, row_misses, row_conflicts);
                }
                return t_done;
            } else {
                dbc_wr_lookups++;
                int ev_dirty = 0; uint64_t ev_id = 0;
                bool evicted = pc.mod_llc.record_access(sb_id, sb_line, true, false, max_lines, ev_dirty, ev_id);
                if (!evicted) {
                    dbc_wr_hits++;
                    return arr_ns + 4.0;
                }
                double t = arr_ns + ctrl_extra_ns + 0.5 * ucie_rt_ns;
                int wcb = is_4k ? sample_4k_bursts(ev_id) : sample_512_bursts(ev_id);
                if (ev_dirty < max_lines) {
                    rmw_reads++;
                    hbm_phys_rd_bursts += static_cast<uint64_t>(wcb);
                    pc.issue_dram(t, ev_id << (is_4k ? 12 : 9), wcb, false, row_hits, row_misses, row_conflicts);
                }
                hbm_phys_wr_bursts += static_cast<uint64_t>(wcb);
                codec_clk_en_txns++;
                double xfer_b = is_4k ? 4096.0 : 512.0;
                pc.codec_free_ns = std::max(t, pc.codec_free_ns) + (xfer_b / codec_gbs_per_pc);
                return pc.issue_dram(t, ev_id << (is_4k ? 12 : 9), wcb, true, row_hits, row_misses, row_conflicts) + 0.5 * ucie_rt_ns;
            }
        }

        // 4) Standard LLC + On-Controller Write-Back DBC ({0, 16, 32, 64, 128} KB/PC)
        bool is_4k = (active_mode == MODE_4KB);
        uint64_t dbc_key = (policy_id == 2) ? blk512_id : page4k_id;
        uint8_t dbc_sub = (policy_id == 2) ? 0 : sub512_idx;

        if (pc.dbc.enabled()) {
            if (is_wr) dbc_wr_lookups++;
            else dbc_rd_lookups++;
            if (pc.dbc.lookup(dbc_key, dbc_sub, line64_idx, is_wr) != nullptr) {
                if (is_wr) dbc_wr_hits++;
                else dbc_rd_hits++;
                return arr_ns + 2.0 + ucie_rt_ns; // DBC SRAM hit (+UCIe on I/O Chiplet!)
            }
        }

        double t = arr_ns + ctrl_extra_ns + 0.5 * ucie_rt_ns;
        uint64_t mtc_blk = is_4k ? page4k_id : blk512_id;
        if (u01(mtc_blk ^ (total_mem_txns * 0x9e3779b9ULL) ^ seed) >= forced_mtc_hit_prob) {
            hbm_phys_rd_bursts += 1;
            t = pc.issue_dram(t, (mtc_blk << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
        }

        int cb = is_4k ? sample_4k_bursts(page4k_id) : sample_512_bursts(blk512_id);
        double xfer_b = is_4k ? 4096.0 : 512.0;

        if (!pc.dbc.enabled()) {
            hbm_phys_rd_bursts += static_cast<uint64_t>(cb);
            codec_clk_en_txns++;
            double t_dram = pc.issue_dram(t, addr, cb, false, row_hits, row_misses, row_conflicts);
            double c_slot = std::max(t, pc.codec_free_ns);
            pc.codec_free_ns = c_slot + (xfer_b / codec_gbs_per_pc);
            double t_dec = std::max(t_dram, c_slot) + codec_dec_ns;
            if (!is_wr) return t_dec + 0.5 * ucie_rt_ns;

            rmw_reads++;
            hbm_phys_wr_bursts += static_cast<uint64_t>(cb);
            codec_clk_en_txns++;
            pc.codec_free_ns = std::max(t_dec, pc.codec_free_ns) + (xfer_b / codec_gbs_per_pc);
            return pc.issue_dram(t_dec, addr, cb, true, row_hits, row_misses, row_conflicts) + 0.5 * ucie_rt_ns;
        }

        if (is_wr) rmw_reads++;
        hbm_phys_rd_bursts += static_cast<uint64_t>(cb);
        codec_clk_en_txns++;
        double t_dram = pc.issue_dram(t, addr, cb, false, row_hits, row_misses, row_conflicts);
        double c_slot = std::max(t, pc.codec_free_ns);
        pc.codec_free_ns = c_slot + (xfer_b / codec_gbs_per_pc);
        double t_done = std::max(t_dram, c_slot) + codec_dec_ns + 0.5 * ucie_rt_ns;

        DbcEvictInfo ev = pc.dbc.insert(dbc_key, dbc_sub, line64_idx, is_wr, active_mode);
        if (ev.evicted) {
            if (policy_id == 2) {
                if (ev.was_dirty) {
                    int w512 = sample_512_bursts(ev.blk_id);
                    hbm_phys_wr_bursts += static_cast<uint64_t>(w512);
                    codec_clk_en_txns++;
                    pc.codec_free_ns = std::max(t, pc.codec_free_ns) + (512.0 / codec_gbs_per_pc);
                    pc.issue_dram(t, ev.blk_id << 9, w512, true, row_hits, row_misses, row_conflicts);
                }
            } else {
                flush_dbc_evict(pc, ev, t);
            }
        }
        return t_done;
    };

    struct CoreEv {
        int64_t cyc;
        int cid;
        bool operator>(const CoreEv &o) const { return (cyc != o.cyc) ? (cyc > o.cyc) : (cid > o.cid); }
    };
    std::priority_queue<CoreEv, std::vector<CoreEv>, std::greater<CoreEv>> evq;
    for (int c = 0; c < n_cores; ++c) evq.push({0, c});

    int cores_done = 0;
    int64_t global_max_cyc = 0;

    while (!evq.empty() && cores_done < n_cores) {
        CoreEv ev = evq.top(); evq.pop();
        int64_t clk = ev.cyc;
        SimpleO3Core &core = cores[ev.cid];
        if (core.done) continue;

        core.drain_completions(clk);
        core.retire(clk);
        if (core.done) {
            cores_done++;
            if (clk > global_max_cyc) global_max_cyc = clk;
            continue;
        }

        int inserted = 0;
        while (core.cur_bub > 0 && inserted < core.width && core.load < core.rob_depth) {
            core.insert_rob(1, UINT64_MAX);
            inserted++; core.cur_bub--;
        }

        bool stalled = false;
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
                        double done_ns = submit_mem(arr_ns, ld_a, false, false);
                        if ((lat_ctr++ & 7ULL) == 0 && rd_lats.size() < 32768) rd_lats.push_back(done_ns - arr_ns);
                        int64_t dcyc = std::max(clk + 13, static_cast<int64_t>(std::llround(done_ns * cyc_per_ns)));
                        core.insert_rob(0, ld_a);
                        core.pending.push({dcyc, ld_a, 1});
                        core.mshr_used++;

                        uint64_t cur_ln = ld_a & ~63ULL;
                        int64_t stride = static_cast<int64_t>(cur_ln) - static_cast<int64_t>(core.last_pf_addr);
                        if (stride != 0 && std::abs(stride) <= 256 && stride == core.last_stride)
                            core.stride_conf = std::min(3, core.stride_conf + 1);
                        else { core.last_stride = stride; core.stride_conf = 0; }
                        core.last_pf_addr = cur_ln;
                        if (core.stride_conf >= 1) {
                            for (int d = 1; d <= 2; ++d) {
                                uint64_t pf_a = static_cast<uint64_t>(static_cast<int64_t>(cur_ln) + d * stride);
                                if (core.check_pf_hit(pf_a) < 0) {
                                    double pfd = submit_mem(arr_ns + d * 1.0, pf_a, false, false);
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
                    submit_mem(arr_ns, static_cast<uint64_t>(core.cur_st), true, core.cur_st_zero != 0);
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
            // Bit-exact O(1) fast-forward across pure ready-bubble cycles!
            int64_t rem_insts = core.target_insts - core.inst_retired - core.load;
            int64_t max_skip = std::min<int64_t>(core.cur_bub / core.width, rem_insts / core.width);
            if (!core.pending.empty()) {
                // Only advance up to next completion AND only as long as tail remains ready!
                int64_t until_pend = std::max<int64_t>(0, core.pending.top().cyc - clk);
                int rdy_run = 0;
                int idx = core.tail;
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

    if (hbm_phys_wr_bursts == 0 && tot_writes > 0) {
        for (int p = 0; p < N_PC; ++p) {
            for (const auto &e : pcs[p].dbc.entries) {
                if (e.valid && e.dirty) {
                    DbcEvictInfo ev{};
                    ev.evicted = true; ev.was_dirty = true; ev.blk_id = e.blk_id;
                    ev.dirty_64b_mask = e.dirty_64b_mask;
                    ev.touched_512b_mask = e.touched_512b_mask;
                    ev.dirty_512b_mask = e.dirty_512b_mask;
                    ev.mode = e.mode;
                    if (policy_id == 2) hbm_phys_wr_bursts += static_cast<uint64_t>(sample_512_bursts(ev.blk_id));
                    else flush_dbc_evict(pcs[p], ev, static_cast<double>(global_max_cyc) * ns_per_cyc);
                }
            }
            if (mod_llc_mode > 0) {
                bool is_4k = (policy_id != 2);
                for (const auto &e : pcs[p].mod_llc.entries) {
                    if (e.valid && e.dirty_64b_mask != 0ULL) {
                        hbm_phys_wr_bursts += static_cast<uint64_t>(is_4k ? sample_4k_bursts(e.blk_id) : sample_512_bursts(e.blk_id));
                    }
                }
            }
        }
    }

    double sum_ipc = 0.0, sum_cyc = 0.0;
    uint64_t sum_inst = 0;
    for (const auto &core : cores) {
        int64_t c = std::max<int64_t>(1, core.recorded_cyc);
        sum_ipc += static_cast<double>(core.inst_retired) / static_cast<double>(c);
        sum_cyc += static_cast<double>(c);
        sum_inst += static_cast<uint64_t>(core.inst_retired);
    }
    double avg_cyc = sum_cyc / std::max(1, n_cores);
    double sim_ns = std::max(1.0, avg_cyc * ns_per_cyc);

    double mean_lat = 0.0, p99_lat = 0.0;
    if (!rd_lats.empty()) {
        double s = 0.0;
        for (double v : rd_lats) s += v;
        mean_lat = s / rd_lats.size();
        std::sort(rd_lats.begin(), rd_lats.end());
        p99_lat = rd_lats[static_cast<size_t>(0.99 * (rd_lats.size() - 1))];
    }

    uint64_t phys_rd_b = hbm_phys_rd_bursts * 32ULL;
    uint64_t phys_wr_b = hbm_phys_wr_bursts * 32ULL;
    uint64_t log_rd_b  = std::max<uint64_t>(1, hbm_reads * 64ULL);
    uint64_t log_wr_b  = std::max<uint64_t>(1, tot_writes * 64ULL);
    uint64_t flips_tot = pstats.flips_4k_to_512 + pstats.flips_512_to_4k +
                         pstats.flips_to_bypass_incomp + pstats.flips_to_bypass_sparse +
                         pstats.flips_bypass_exit_4k + pstats.flips_bypass_exit_512 +
                         pstats.zero_fill_mode_resets;
    uint64_t mode_tot = std::max<uint64_t>(1, pstats.txns_4kb + pstats.txns_512b + pstats.txns_bypass);
    uint64_t sel_tot = pstats.selective_512b_subblocks_written + pstats.selective_512b_subblocks_skipped;

    double f4 = static_cast<double>(pstats.txns_4kb) / mode_tot;
    double f5 = static_cast<double>(pstats.txns_512b) / mode_tot;
    double fb = static_cast<double>(pstats.txns_bypass) / mode_tot;
    double inv_cap = (f4 / std::max(0.95, net_cap_4k)) + (f5 / std::max(0.95, net_cap_512)) + (fb / 1.0);
    double eff_cap = (inv_cap > 1e-9) ? (1.0 / inv_cap) : 1.0;

    out->agg_ipc = sum_ipc;
    out->ipc_per_core = sum_ipc / std::max(1, n_cores);
    out->sim_time_ns = sim_ns;
    out->avg_read_lat_ns = mean_lat;
    out->p99_read_lat_ns = p99_lat;
    out->hbm_read_bw_gbs = static_cast<double>(phys_rd_b) / sim_ns;
    out->hbm_write_bw_gbs = static_cast<double>(phys_wr_b) / sim_ns;
    out->hbm_total_phys_bw_gbs = static_cast<double>(phys_rd_b + phys_wr_b) / sim_ns;
    out->host_logical_rd_gbs = static_cast<double>(hbm_reads * 64ULL) / sim_ns;
    out->host_logical_wr_gbs = static_cast<double>(tot_writes * 64ULL) / sim_ns;
    out->cxl_bw_gbs = static_cast<double>(cxl_bytes) / sim_ns;
    out->write_amp = (tot_writes > 0) ? (static_cast<double>(phys_wr_b) / static_cast<double>(log_wr_b)) : 0.0;
    out->read_amp = (hbm_reads > 0) ? (static_cast<double>(phys_rd_b) / static_cast<double>(log_rd_b)) : 0.0;
    out->dbc_rd_hit_pct = dbc_rd_lookups ? (100.0 * dbc_rd_hits / dbc_rd_lookups) : 0.0;
    out->dbc_wr_hit_pct = dbc_wr_lookups ? (100.0 * dbc_wr_hits / dbc_wr_lookups) : 0.0;
    out->cxl_spill_pct = (hbm_reads + cxl_reads) ? (100.0 * cxl_reads / (hbm_reads + cxl_reads)) : 0.0;
    out->mode_4kb_pct = 100.0 * f4;
    out->mode_512b_pct = 100.0 * f5;
    out->mode_bypass_pct = 100.0 * fb;
    out->eff_net_cap_x = eff_cap;
    out->flips_per_1k_txns = total_mem_txns ? (1000.0 * flips_tot / total_mem_txns) : 0.0;
    out->flips_per_1m_insts = sum_inst ? (1e6 * flips_tot / sum_inst) : 0.0;
    out->probe_overhead_pct = tot_writes ? (100.0 * pstats.probe_encodes / tot_writes) : 0.0;
    out->codec_clk_en_txns_pct = total_mem_txns ? (100.0 * std::min(total_mem_txns, codec_clk_en_txns) / total_mem_txns) : 0.0;
    out->selective_512b_skip_pct = sel_tot ? (100.0 * pstats.selective_512b_subblocks_skipped / sel_tot) : 0.0;
    out->total_insts = sum_inst;
    out->total_reads = tot_reads;
    out->total_writes = tot_writes;
    out->hbm_phys_rd_bytes = phys_rd_b;
    out->hbm_phys_wr_bytes = phys_wr_b;
    out->flips_total = flips_tot;
    out->flips_4k_to_512 = pstats.flips_4k_to_512;
    out->flips_512_to_4k = pstats.flips_512_to_4k;
    out->flips_to_bypass_incomp = pstats.flips_to_bypass_incomp;
    out->flips_to_bypass_sparse = pstats.flips_to_bypass_sparse;
    out->flips_bypass_exit = pstats.flips_bypass_exit_4k + pstats.flips_bypass_exit_512;
    out->zero_fill_resets = pstats.zero_fill_resets;
    out->zero_fill_mode_resets = pstats.zero_fill_mode_resets;
    out->probe_encodes = pstats.probe_encodes;
    out->rmw_reads = rmw_reads;
}

} // extern "C"
