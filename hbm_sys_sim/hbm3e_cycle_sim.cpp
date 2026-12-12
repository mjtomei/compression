// =============================================================================
// hbm3e_cycle_sim.cpp — Fast Compiled C++17 (-O3) Cycle-Accurate HBM3E DRAM +
// Tri-Mode Design B Controller + 3-Placement Architecture Simulator
//
// Models with zero analytical shortcuts:
//   - 32 independent Pseudo-Channels x 16 DRAM banks/PC (4 bank groups x 4 banks)
//   - 2 KB DRAM row page size (64 x 32 B BL8 bursts/row), 64 KB row-aligned slabs
//   - Exact JEDEC HBM3E timing: tCL=14ns, tRCD=14ns, tRP=14ns, tRAS=28ns,
//     tCCD_S=1.67ns, tCCD_L=3.33ns, tRTW=4.0ns, tWTR=5.0ns, tREFI=3900ns, tRFC=260ns
//   - Single-Rail N-Way Bank-Interleaved Sub-Controllers (N=1/2/3/6 at
//     1.20 / 0.540 / 0.342 / 0.179 GHz), each owning 16/N banks + local 4-way PLRU MTC
//   - Serialized MTC-miss 32B BTT fetch + asynchronous dirty BTT writeback
//   - Dynamic 64 KB slab bump-pointer alloc, in-place vs grow-append, live background
//     GC slab compaction injected into the exact same HBM3E bank/bus queues
//   - Exact 3-Placement Dual-Bus Modeling:
//       0 = ON_CHIP      (+0 ns hop, compressed interposer + compressed DRAM)
//       1 = HBM_BASE_DIE (+0 ns hop, UNCOMPRESSED 2.5D interposer bus + compressed DRAM)
//       2 = IO_CHIPLET   (+ucie_rt_ns UCIe hop, compressed 2.5D interposer + compressed DRAM)
//   - Exact latency percentiles (mean, p50, p95, p99 via O(N) nth_element) +
//     5-component latency breakdown + delivered sustained bandwidth (GB/s)
// =============================================================================
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "rtl_cosim_bridge.h"

namespace {

constexpr int NUM_PCS = 32;
constexpr int BANKS_PER_PC = 16;
constexpr int BGS_PER_PC = 4;
constexpr int MAX_SUBCTRL = 6;
constexpr int SLAB_BURSTS = 2048; // 64 KB / 32 B
constexpr int MAX_WAYS = 4;
constexpr int MAX_MSHR_PER_PC = 256; // 64/PC in 4KB mode (256KB/PC), 256/PC in 512B mode (128KB/PC)

// Exact JEDEC HBM3E timing parameters (ns)
constexpr double T_CL     = 14.0;
constexpr double T_RCD    = 14.0;
constexpr double T_RP     = 14.0;
constexpr double T_RAS    = 28.0;
constexpr double T_CCD_S  = 1.67;
constexpr double T_CCD_L  = 3.33;
constexpr double T_RTW    = 4.0;
constexpr double T_WTR    = 5.0;
constexpr double T_REFI   = 3900.0;
constexpr double T_RFC    = 260.0;
// 32 B atomic BL8 burst transfer time @ 31.25 GB/s sustained per PC (1.0 TB/s stack)
constexpr double BURST_NS = 32.0 / 31.25; // 1.024 ns / 32B burst

// Reserved physical row base offsets inside each PC (2 KB rows)
constexpr int64_t BTT_BASE_ROW  = 0;
constexpr int64_t DATA_BASE_ROW = 4096; // 8 MB reserved BTT space -> 4096 x 2 KB rows

static inline uint8_t next_plru(uint8_t cur, uint8_t way) {
    if (way == 0) return static_cast<uint8_t>((cur & 0x01) | 0x06);
    if (way == 1) return static_cast<uint8_t>((cur & 0x01) | 0x04);
    if (way == 2) return static_cast<uint8_t>((cur & 0x02) | 0x01);
    return static_cast<uint8_t>(cur & 0x02);
}

static inline uint8_t plru_victim(uint8_t cur) {
    if (cur & 0x04) return (cur & 0x01) ? 3 : 2;
    return (cur & 0x02) ? 1 : 0;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double u64_to_unit(uint64_t x) {
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

static inline uint16_t lookup_cdf(const uint16_t *sorted_vals, uint32_t n_cdf, double u) {
    if (u < 0.0) u = 0.0;
    if (u >= 1.0) u = 0.9999999;
    uint32_t idx = static_cast<uint32_t>(u * static_cast<double>(n_cdf));
    if (idx >= n_cdf) idx = n_cdf - 1;
    return sorted_vals[idx];
}

struct BlkEntry {
    uint64_t key; // pc_blk + 1 (0 = empty)
    int32_t slab_id;
    uint16_t offset_32b;
    uint16_t len_bursts;
    uint8_t is_bypass;
    uint8_t is_const;
    float rank_u;
};

struct SlabInfo {
    uint16_t used_bursts;
    uint16_t live_bursts;
    uint16_t dead_bursts;
    uint16_t live_blocks;
    uint8_t sealed;
    uint8_t reclaimed;
};

struct MtcSlice {
    int n_sets = 64;
    std::vector<uint64_t> tags;
    std::vector<uint8_t> valid;
    std::vector<uint8_t> dirty;
    std::vector<uint8_t> plru;

    void init(int sets) {
        n_sets = std::max(1, sets);
        tags.assign(static_cast<size_t>(n_sets) * MAX_WAYS, 0ULL);
        valid.assign(static_cast<size_t>(n_sets) * MAX_WAYS, 0);
        dirty.assign(static_cast<size_t>(n_sets) * MAX_WAYS, 0);
        plru.assign(static_cast<size_t>(n_sets), 0);
    }

    // Returns 1 on hit, 0 on miss; sets *dirty_evict = 1 if dirty victim evicted
    int access(uint64_t btt_line, uint64_t sc_key, uint8_t is_wr, int *dirty_evict) {
        *dirty_evict = 0;
        uint32_t s = static_cast<uint32_t>(sc_key % static_cast<uint64_t>(n_sets));
        size_t base = static_cast<size_t>(s) * MAX_WAYS;
        for (int w = 0; w < MAX_WAYS; w++) {
            if (valid[base + w] && tags[base + w] == btt_line) {
                if (is_wr) dirty[base + w] = 1;
                plru[s] = next_plru(plru[s], static_cast<uint8_t>(w));
                return 1;
            }
        }
        int rep = -1;
        for (int w = 0; w < MAX_WAYS; w++) {
            if (!valid[base + w]) { rep = w; break; }
        }
        if (rep < 0) {
            rep = static_cast<int>(plru_victim(plru[s]));
            if (dirty[base + rep]) *dirty_evict = 1;
        }
        valid[base + rep] = 1;
        dirty[base + rep] = is_wr ? 1 : 0;
        tags[base + rep]  = btt_line;
        plru[s] = next_plru(plru[s], static_cast<uint8_t>(rep));
        return 0;
    }
};

struct DramOpResult {
    double first_beat_ns;
    double done_ns;
    double queue_wait_ns;
    double dram_service_ns; // ACT/PRE + tCL + burst transfer
    double gc_block_ns;     // portion of queue wait attributable to prior GC op
    int row_status;         // 0=hit, 1=empty_miss, 2=conflict
};

struct PcSim {
    // Open-addressed live block hash table
    std::vector<BlkEntry> tab;
    uint32_t cap = 0;
    uint32_t count = 0;

    // 64 KB Slabs
    std::vector<SlabInfo> slabs;
    int32_t active_slab = -1;

    // Single-Rail N-way sub-controllers & local MTC slices
    int n_sub = 1;
    MtcSlice mtc[MAX_SUBCTRL];
    double subctrl_free_ns[MAX_SUBCTRL];
    double codec_bank_free_ns = 0.0; // Regime 1 (1.0x) vs Regime 2 (R_eff x) codec-bank throughput limiter

    // Exact 16-bank HBM3E DRAM timing state
    int64_t open_row[BANKS_PER_PC];
    double bank_free_ns[BANKS_PER_PC];
    double bank_act_ns[BANKS_PER_PC];
    double bg_last_cas_ns[BGS_PER_PC];
    double last_any_cas_ns = -1e9;
    double dram_bus_free_ns = 0.0;
    double dram_bus_gc_until_ns = 0.0;
    int dram_last_dir = -1;
    double next_ref_ns = T_REFI;

    // Separate external 2.5D Interposer Bus (causal request-ordered, used in Placement 1 = HBM_BASE_DIE)
    double ext_bus_free_ns = 0.0;
    int ext_last_dir = -1;

    // Closed-loop per-PC MSHR ring buffer (64 outstanding requests/PC = 2,048 total across 32 PCs)
    // Per-PC clock shift prevents false cross-PC head-of-line blocking!
    double mshr_done_ns[MAX_MSHR_PER_PC];
    int mshr_head = 0;
    int mshr_mask = 63;
    double clock_shift_ns = 0.0;

    // Refresh counters
    uint64_t ref_events = 0;

    void init(int n_sub_in, int sets_per_sub, int pc_idx, int mshr_depth) {
        cap = 512;
        count = 0;
        tab.assign(cap, BlkEntry{0, -1, 0, 0, 0, 0, 0.0f});
        slabs.clear();
        slabs.reserve(256);
        active_slab = -1;

        n_sub = std::max(1, std::min(MAX_SUBCTRL, n_sub_in));
        for (int s = 0; s < MAX_SUBCTRL; s++) {
            subctrl_free_ns[s] = 0.0;
            if (s < n_sub) mtc[s].init(sets_per_sub);
        }
        codec_bank_free_ns = 0.0;
        for (int b = 0; b < BANKS_PER_PC; b++) {
            open_row[b] = -1;
            bank_free_ns[b] = 0.0;
            bank_act_ns[b] = -1e9;
        }
        for (int bg = 0; bg < BGS_PER_PC; bg++) bg_last_cas_ns[bg] = -1e9;
        last_any_cas_ns = -1e9;
        dram_bus_free_ns = 0.0;
        dram_bus_gc_until_ns = 0.0;
        dram_last_dir = -1;
        next_ref_ns = T_REFI * (0.25 + 0.75 * (static_cast<double>(pc_idx) / NUM_PCS));
        ext_bus_free_ns = 0.0;
        ext_last_dir = -1;
        for (int m = 0; m < MAX_MSHR_PER_PC; m++) mshr_done_ns[m] = 0.0;
        mshr_head = 0;
        mshr_mask = std::max(1, mshr_depth) - 1;
        clock_shift_ns = 0.0;
        ref_events = 0;
    }

    double mshr_acquire(double t_arr) {
        double oldest = mshr_done_ns[mshr_head];
        return std::max(t_arr, oldest);
    }

    void mshr_commit(double t_done) {
        mshr_done_ns[mshr_head] = t_done;
        mshr_head = (mshr_head + 1) & mshr_mask;
    }

    void rehash() {
        uint32_t ncap = cap << 1;
        std::vector<BlkEntry> ntab(ncap, BlkEntry{0, -1, 0, 0, 0, 0, 0.0f});
        uint32_t mask = ncap - 1;
        for (uint32_t i = 0; i < cap; i++) {
            if (tab[i].key != 0) {
                uint32_t h = static_cast<uint32_t>(splitmix64(tab[i].key) & mask);
                while (ntab[h].key != 0) h = (h + 1) & mask;
                ntab[h] = tab[i];
            }
        }
        tab.swap(ntab);
        cap = ncap;
    }

    BlkEntry *find_or_insert(uint64_t key_plus1, int *created) {
        if ((count + 1) * 10 >= cap * 7) rehash();
        uint32_t mask = cap - 1;
        uint32_t h = static_cast<uint32_t>(splitmix64(key_plus1) & mask);
        while (tab[h].key != 0) {
            if (tab[h].key == key_plus1) { *created = 0; return &tab[h]; }
            h = (h + 1) & mask;
        }
        tab[h].key = key_plus1;
        count++;
        *created = 1;
        return &tab[h];
    }

    int32_t open_new_slab() {
        int32_t sid = static_cast<int32_t>(slabs.size());
        slabs.push_back(SlabInfo{0, 0, 0, 0, 0, 0});
        active_slab = sid;
        return sid;
    }

    int32_t alloc_in_active(uint16_t bursts, uint16_t *out_offset, uint64_t *tail_slack_accum) {
        if (active_slab < 0) open_new_slab();
        SlabInfo *s = &slabs[active_slab];
        if (static_cast<uint32_t>(s->used_bursts) + static_cast<uint32_t>(bursts) > SLAB_BURSTS) {
            *tail_slack_accum += static_cast<uint64_t>(SLAB_BURSTS - s->used_bursts);
            s->sealed = 1;
            open_new_slab();
            s = &slabs[active_slab];
        }
        *out_offset = s->used_bursts;
        s->used_bursts += bursts;
        s->live_bursts += bursts;
        s->live_blocks += 1;
        return active_slab;
    }

    // Schedule an external 2.5D interposer transfer (Placement 1 HBM_BASE_DIE uncompressed bus)
    double schedule_ext_interposer(double ready_ns, uint16_t raw_bursts, int is_write, double *out_wait) {
        double turn = (ext_last_dir != -1 && ext_last_dir != is_write) ? (is_write ? T_RTW : T_WTR) : 0.0;
        double start = std::max(ready_ns, ext_bus_free_ns + turn);
        *out_wait = start - ready_ns;
        double done = start + static_cast<double>(raw_bursts) * BURST_NS;
        ext_bus_free_ns = done;
        ext_last_dir = is_write;
        return done;
    }

    // Cycle-accurate HBM3E DRAM bank + channel scheduler
    DramOpResult schedule_dram_op(
        double ready_ns, int bank, int64_t phys_row, uint16_t n_bursts, int is_write, bool is_gc
    ) {
        DramOpResult r{ready_ns, ready_ns, 0.0, 0.0, 0.0, 0};
        if (n_bursts == 0) return r;

        double t_req = ready_ns;
        // Periodic JEDEC Refresh (tREFI = 3.9 us, tRFC = 260 ns)
        if (t_req >= next_ref_ns) {
            uint64_t jumps = static_cast<uint64_t>((t_req - next_ref_ns) / T_REFI);
            next_ref_ns += static_cast<double>(jumps) * T_REFI;
            if (t_req < next_ref_ns + T_RFC) {
                t_req = next_ref_ns + T_RFC;
            }
            next_ref_ns += T_REFI;
            ref_events++;
            for (int b = 0; b < BANKS_PER_PC; b++) open_row[b] = -1;
            if (dram_bus_free_ns < t_req) dram_bus_free_ns = t_req;
        }

        int bg = bank >> 2; // 4 bank groups x 4 banks/BG
        double t_bank = std::max(t_req, bank_free_ns[bank]);
        double t_cas = t_bank;

        if (open_row[bank] == phys_row) {
            r.row_status = 0; // Row HIT
            t_cas = std::max(t_bank, std::max(bg_last_cas_ns[bg] + T_CCD_L, last_any_cas_ns + T_CCD_S));
        } else if (open_row[bank] < 0) {
            r.row_status = 1; // Empty Row MISS -> ACT
            double t_act = t_bank;
            t_cas = std::max(t_act + T_RCD, std::max(bg_last_cas_ns[bg] + T_CCD_L, last_any_cas_ns + T_CCD_S));
            bank_act_ns[bank] = t_act;
            open_row[bank] = phys_row;
        } else {
            r.row_status = 2; // Row CONFLICT -> PRE + ACT
            double t_pre = std::max(t_bank, bank_act_ns[bank] + T_RAS);
            double t_act = t_pre + T_RP;
            t_cas = std::max(t_act + T_RCD, std::max(bg_last_cas_ns[bg] + T_CCD_L, last_any_cas_ns + T_CCD_S));
            bank_act_ns[bank] = t_act;
            open_row[bank] = phys_row;
        }

        double turn = (dram_last_dir != -1 && dram_last_dir != is_write) ? (is_write ? T_RTW : T_WTR) : 0.0;
        double dram_ready_beat = t_cas + (is_write ? 0.0 : T_CL);
        double bus_avail = dram_bus_free_ns + turn;
        double t_first_beat = std::max(dram_ready_beat, bus_avail);
        double xfer_ns = static_cast<double>(n_bursts) * BURST_NS;
        double t_done = t_first_beat + xfer_ns;

        // Attribute queueing vs pure DRAM row+CL+burst service cleanly
        double ideal_row_lat = (r.row_status == 0 ? 0.0 : (r.row_status == 1 ? T_RCD : (T_RP + T_RCD)))
                             + (is_write ? 0.0 : T_CL) + xfer_ns;
        double total_lat = t_done - ready_ns;
        r.dram_service_ns = std::min(total_lat, ideal_row_lat);
        r.queue_wait_ns = std::max(0.0, total_lat - r.dram_service_ns);

        if (!is_gc && dram_bus_gc_until_ns > ready_ns && bus_avail > dram_ready_beat) {
            r.gc_block_ns = std::min(r.queue_wait_ns, std::max(0.0, dram_bus_gc_until_ns - ready_ns));
        }

        r.first_beat_ns = t_first_beat;
        r.done_ns = t_done;

        // Commit state
        dram_bus_free_ns = t_done;
        if (is_gc) dram_bus_gc_until_ns = t_done;
        dram_last_dir = is_write;
        bg_last_cas_ns[bg] = t_cas;
        last_any_cas_ns = t_cas;
        // Bank occupied for column burst cycles (bounded below done_ns)
        double bank_rel = t_cas + std::max(T_CCD_L, static_cast<double>(n_bursts) * 0.5 * BURST_NS);
        bank_free_ns[bank] = std::min(t_done, bank_rel);
        return r;
    }
};

} // namespace

// =============================================================================
// C ABI Output Struct & Entrypoint
// =============================================================================
extern "C" {

struct CycleSimOutput {
    // 1) Capacity & Slab Accounting (steady-state snapshot)
    uint64_t unique_blocks;
    uint64_t const_blocks;
    uint64_t bypass_blocks;
    uint64_t live_payload_bursts;
    uint64_t live_raw_bytes;
    uint64_t committed_slab_bursts;
    uint64_t sealed_live_slabs;
    uint64_t open_slabs;
    uint64_t total_tail_slack_bursts;
    uint64_t live_dead_bursts;

    // 2) Dynamic Traffic, MTC & GC Counters
    uint64_t host_reads;
    uint64_t host_writes;
    uint64_t host_read_const;
    uint64_t host_read_bypass;
    uint64_t host_write_const;
    uint64_t host_write_first;
    uint64_t host_write_inplace_same;
    uint64_t host_write_inplace_shrink;
    uint64_t host_write_grow_append;

    uint64_t host_read_bursts;
    uint64_t host_write_bursts;
    uint64_t mtc_hits;
    uint64_t mtc_misses;
    uint64_t mtc_dirty_evicts;
    uint64_t gc_compactions;
    uint64_t gc_blocks_relocated;
    uint64_t gc_read_bursts;
    uint64_t gc_write_bursts;
    uint64_t gc_btt_updates;

    // 3) Cycle-Accurate DRAM Bank Row-Buffer & Refresh Counters
    uint64_t dram_row_hits;
    uint64_t dram_row_empty_misses;
    uint64_t dram_row_conflicts;
    uint64_t dram_refresh_events;

    // 4) Cycle-Accurate End-to-End Read Latency (ns) — Serial & 8x512B Parallel
    double rd_lat_mean_ns;
    double rd_lat_p50_ns;
    double rd_lat_p95_ns;
    double rd_lat_p99_ns;

    double rd_lat_par_mean_ns;
    double rd_lat_par_p50_ns;
    double rd_lat_par_p95_ns;
    double rd_lat_par_p99_ns;

    // 5-component mean read latency breakdown (ns)
    double bk_queue_ns;
    double bk_mtc_btt_ns;
    double bk_dram_row_burst_ns;
    double bk_codec_serial_ns;
    double bk_codec_par_ns;
    double bk_ucie_ext_ns;
    double bk_gc_interference_ns;

    // 5) Cycle-Accurate Delivered Bandwidth & Makespan
    double sim_makespan_ns;
    double offered_logical_gbs;
    double delivered_logical_gbs;
    double dram_internal_pin_gbs;
    double ext_interposer_pin_gbs;
    double avg_subctrl_imbalance; // max/mean bursts across N sub-controllers
};

static void run_cycle_accurate_sim_impl(
    const uint64_t *blk_ids,
    const uint8_t  *is_wr,
    const uint8_t  *blk_is_const,
    const double   *arrival_ns,
    uint32_t n_events,
    int mode4k,
    int enable_zero_bypass,
    int is_uncompressed,
    int is_passthrough,
    int placement,            // 0=ON_CHIP, 1=HBM_BASE_DIE, 2=IO_CHIPLET
    double ucie_rt_ns,        // 0.0 for ON_CHIP/BASE_DIE, 4.0 (3/4/6) for IO_CHIPLET
    int n_sub,                // 1, 2, 3, 6
    double f_ctrl_ghz,        // 1.20, 0.540, 0.342, 0.179 GHz
    int n_sets_per_sub,       // MTC 4-way sets per sub-controller
    double codec_serial_ns,   // Hardened codec pipe + serial decode (ns)
    double codec_par_ns,      // 8x512B parallel decode (ns) for 4KB mode (same as serial for 512B)
    double codec_pc_gbs,      // Per-PC logical codec-bank BW ceiling (Regime 1: ~32.34 GB/s; Regime 2: S*32.34 GB/s)
    double regime_ctrl_scale, // Host-side sub-ctrl BW scale (1.0 for Regime 1; S for Regime 2)
    const uint16_t *cdf_bursts,
    const uint16_t *cdf_raw_bytes,
    uint32_t n_cdf,
    double p_same_ow,
    double ow_rank_step_std,
    double gc_thresh,
    uint64_t seed,
    CycleSimOutput *out,
    RtlCosimBridge *rtl_bridge // NULL for Pass 1/Pass 2 (bit-identical); non-NULL for Stage-1 Verilator RTL co-sim!
) {
    std::memset(out, 0, sizeof(CycleSimOutput));
    if (n_events == 0) return;

    const uint16_t raw_bursts = mode4k ? 128 : 16;
    const uint16_t max_comp   = mode4k ? 126 : 15;
    const uint32_t bsz        = mode4k ? 4096 : 512;
    const uint16_t gc_dead_lim = static_cast<uint16_t>(std::max<long long>(1LL, std::llround(gc_thresh * SLAB_BURSTS)));
    const int max_banks_per_sc = (BANKS_PER_PC + n_sub - 1) / n_sub;
    const double ctrl_cyc_ns   = 1.0 / std::max(0.05, f_ctrl_ghz);
    const bool raw_bypass_ctrl = (is_uncompressed != 0) || (is_passthrough != 0);

    const int mshr_depth = mode4k ? 64 : 256;
    std::vector<PcSim> pcs(NUM_PCS);
    for (int p = 0; p < NUM_PCS; p++) {
        pcs[p].init(n_sub, n_sets_per_sub, p, mshr_depth);
    }

    std::vector<float> rd_lats_serial;
    std::vector<float> rd_lats_par;
    rd_lats_serial.reserve(n_events);
    rd_lats_par.reserve(n_events);

    uint64_t subctrl_bursts[MAX_SUBCTRL] = {0};
    uint64_t rng_state = seed ^ 0xA5A5A5A55A5A5A5AULL;

    double sum_bk_queue = 0.0, sum_bk_mtc = 0.0, sum_bk_dram = 0.0;
    double sum_bk_codec_s = 0.0, sum_bk_codec_p = 0.0, sum_bk_ucie = 0.0, sum_bk_gc = 0.0;
    double first_arr = arrival_ns[0];
    double last_arr  = arrival_ns[n_events - 1];
    double max_done  = first_arr;
    uint64_t total_ext_bursts = 0;
    const double eff_sc_beat_ns = ctrl_cyc_ns / std::max(1.0, regime_ctrl_scale);

    auto record_row = [&](int st) {
        if (st == 0) out->dram_row_hits++;
        else if (st == 1) out->dram_row_empty_misses++;
        else out->dram_row_conflicts++;
    };

    for (uint32_t i = 0; i < n_events; i++) {
        const uint64_t bid = blk_ids[i];
        const uint8_t wr   = is_wr[i];
        const uint8_t is_c = (!raw_bypass_ctrl && enable_zero_bypass && blk_is_const[i]) ? 1 : 0;

        const uint64_t page4k  = mode4k ? bid : (bid >> 3);
        const uint32_t pc_id   = static_cast<uint32_t>(page4k & 31ULL);
        const uint64_t pc_page = page4k >> 5;
        const uint64_t pc_blk  = mode4k ? pc_page : ((pc_page << 3) | (bid & 7ULL));
        const uint64_t btt_line = pc_blk >> 3;
        const int btt_bank     = static_cast<int>(btt_line & 15ULL);
        const int sc_id        = (n_sub == 1) ? 0 : (btt_bank % n_sub);
        const uint64_t sc_key  = (n_sub == 1) ? btt_line
            : ((btt_line >> 4) * static_cast<uint64_t>(max_banks_per_sc) + static_cast<uint64_t>(btt_bank / n_sub));

        PcSim &pc = pcs[pc_id];
        // Per-PC closed-loop MSHR backpressure (max 64 in-flight requests/PC; zero cross-PC HoL blocking!)
        const double t_arr_raw = arrival_ns[i] + pc.clock_shift_ns;
        const double t_arr = pc.mshr_acquire(t_arr_raw);
        if (t_arr > t_arr_raw) {
            pc.clock_shift_ns += (t_arr - t_arr_raw);
        }

        // 1) Update logical->physical Design B Slab Allocator state
        int created = 0;
        BlkEntry *ent = pc.find_or_insert(pc_blk + 1ULL, &created);
        int32_t gc_candidate_slab = -1;

        if (created) {
            ent->is_const = is_c;
            if (raw_bypass_ctrl) {
                ent->slab_id = static_cast<int32_t>((pc_blk * raw_bursts) / SLAB_BURSTS);
                ent->offset_32b = static_cast<uint16_t>((pc_blk * raw_bursts) % SLAB_BURSTS);
                ent->len_bursts = raw_bursts;
                ent->is_bypass = 1;
                ent->rank_u = 0.5f;
            } else if (is_c) {
                ent->slab_id = -1;
                ent->offset_32b = 0;
                ent->len_bursts = 0;
                ent->is_bypass = 0;
                ent->rank_u = 0.0f;
            } else {
                double u = u64_to_unit(splitmix64(bid ^ seed));
                uint16_t lb = lookup_cdf(cdf_bursts, n_cdf, u);
                ent->rank_u = static_cast<float>(u);
                ent->len_bursts = lb;
                ent->is_bypass = (lb > max_comp) ? 1 : 0;
                ent->slab_id = pc.alloc_in_active(lb, &ent->offset_32b, &out->total_tail_slack_bursts);
            }
            if (wr) out->host_write_first++;
        } else if (wr && !raw_bypass_ctrl) {
            uint16_t old_b = ent->len_bursts;
            int32_t old_sid = ent->slab_id;
            uint16_t new_b = 0;
            uint8_t new_byp = 0;

            if (is_c) {
                new_b = 0;
                ent->is_const = 1;
            } else {
                ent->is_const = 0;
                rng_state = splitmix64(rng_state);
                double r0 = u64_to_unit(rng_state);
                double u_new = static_cast<double>(ent->rank_u);
                if (old_b == 0) {
                    u_new = r0;
                } else if (r0 >= p_same_ow && ow_rank_step_std > 0.0) {
                    rng_state = splitmix64(rng_state);
                    double u1 = u64_to_unit(rng_state);
                    rng_state = splitmix64(rng_state);
                    double u2 = u64_to_unit(rng_state);
                    double z = (u1 + u2 - 1.0) * 2.44948974;
                    u_new += z * ow_rank_step_std;
                    while (u_new < 0.0 || u_new >= 1.0) {
                        if (u_new < 0.0) u_new = -u_new;
                        if (u_new >= 1.0) u_new = 1.9999999 - u_new;
                    }
                }
                ent->rank_u = static_cast<float>(u_new);
                new_b = lookup_cdf(cdf_bursts, n_cdf, u_new);
                new_byp = (new_b > max_comp) ? 1 : 0;
            }

            ent->is_bypass = new_byp;
            if (new_b == 0) {
                if (old_sid >= 0 && old_b > 0) {
                    SlabInfo &os = pc.slabs[old_sid];
                    os.live_bursts -= old_b;
                    os.dead_bursts += old_b;
                    os.live_blocks -= 1;
                    gc_candidate_slab = old_sid;
                }
                ent->slab_id = -1;
                ent->offset_32b = 0;
                ent->len_bursts = 0;
                out->host_write_inplace_shrink++;
            } else if (old_sid >= 0 && new_b <= old_b) {
                if (new_b == old_b) {
                    out->host_write_inplace_same++;
                } else {
                    out->host_write_inplace_shrink++;
                    uint16_t diff = old_b - new_b;
                    SlabInfo &os = pc.slabs[old_sid];
                    os.live_bursts -= diff;
                    os.dead_bursts += diff;
                    gc_candidate_slab = old_sid;
                }
                ent->len_bursts = new_b;
            } else {
                out->host_write_grow_append++;
                if (old_sid >= 0 && old_b > 0) {
                    SlabInfo &os = pc.slabs[old_sid];
                    os.live_bursts -= old_b;
                    os.dead_bursts += old_b;
                    os.live_blocks -= 1;
                    gc_candidate_slab = old_sid;
                }
                ent->len_bursts = new_b;
                ent->slab_id = pc.alloc_in_active(new_b, &ent->offset_32b, &out->total_tail_slack_bursts);
            }
        }

        const uint16_t lb = ent->len_bursts;
        // Physical DRAM bank & 2 KB row for this block's slab placement
        int data_bank = (ent->slab_id >= 0) ? (ent->slab_id & 15) : btt_bank;
        // Keep slab-allocated data bank aligned to sub-controller's bank group so N-way partitioning is clean
        if (!raw_bypass_ctrl && n_sub > 1 && ent->slab_id >= 0) {
            data_bank = ((ent->slab_id & 15) / n_sub) * n_sub + sc_id;
            if (data_bank >= BANKS_PER_PC) data_bank = sc_id;
        }
        int64_t data_row = DATA_BASE_ROW + static_cast<int64_t>(std::max(0, ent->slab_id)) * 32
                         + static_cast<int64_t>(ent->offset_32b >> 6);

        if (wr) {
            out->host_writes++;
            out->host_write_bursts += lb;
            if (ent->is_const) out->host_write_const++;
        } else {
            out->host_reads++;
            out->host_read_bursts += lb;
            if (ent->is_const) out->host_read_const++;
            else if (ent->is_bypass) out->host_read_bypass++;
        }

        // 2) Cycle-Accurate Timing Path across the 3 Physical Placements
        double t_cur = t_arr;
        double q_wait = 0.0, mtc_ns = 0.0, dram_ns = 0.0, codec_s_ns = 0.0, codec_p_ns = 0.0, ucie_ext_ns = 0.0, gc_blk = 0.0;

        // (a) Placement 2 (I/O Chiplet): UCIe outbound hop
        if (placement == 2) {
            t_cur += 0.5 * ucie_rt_ns;
            ucie_ext_ns += 0.5 * ucie_rt_ns;
        }

        // (b) Placement 1 (HBM Base Die): CAUSAL external 2.5D interposer bus (carries UNCOMPRESSED raw_bursts!)
        // Every read & write consumes raw_bursts * BURST_NS on the external 1.0 TB/s interposer in arrival order,
        // accurately capping external pin BW at 1.0x while keeping internal DRAM banks compressed & uncongested!
        double ext_rd_wait = 0.0;
        double ext_rd_extra_xfer = 0.0;
        if (placement == 1 && !raw_bypass_ctrl) {
            double ew = 0.0;
            double ext_done = pc.schedule_ext_interposer(t_cur, raw_bursts, wr, &ew);
            total_ext_bursts += raw_bursts;
            if (wr) {
                t_cur = ext_done;
                q_wait += ew;
                ucie_ext_ns += static_cast<double>(raw_bursts) * BURST_NS;
            } else {
                // On reads, reserve external interposer slot causally without delaying internal DRAM lookup;
                // add external interposer queueing wait + uncompressed vs compressed burst delta to read response!
                ext_rd_wait = ew;
                double raw_x = static_cast<double>(raw_bursts) * BURST_NS;
                double cmp_x = static_cast<double>(lb) * BURST_NS;
                ext_rd_extra_xfer = std::max(0.0, raw_x - cmp_x);
            }
        }

        // (c0) Stage-1 Closed-Loop Verilator RTL Co-Sim Path (ONLY when rtl_bridge != nullptr!)
        if (rtl_bridge != nullptr && rtl_bridge->enabled()) {
            uint8_t rtl_mode = (is_passthrough != 0 || is_uncompressed != 0)
                                   ? COSIM_MODE_PASSTHROUGH
                                   : (mode4k ? COSIM_MODE_4KB : COSIM_MODE_512B);
            CosimRtlTxnReq rreq{};
            rreq.pc_id = pc_id;
            rreq.blk_addr = (mode4k ? (pc_blk << 3) : pc_blk) & ((1ULL << 21) - 1ULL);
            rreq.is_wr = wr;
            rreq.mode = rtl_mode;
            rreq.pt_bursts = static_cast<uint8_t>(std::min<uint16_t>(128, raw_bursts));
            rreq.tier_b = (rtl_mode == COSIM_MODE_PASSTHROUGH) ? 0 : 1;
            rreq.cfg_passthrough = is_passthrough ? 1 : 0;
            rreq.comp_bursts_hint = (rtl_mode == COSIM_MODE_PASSTHROUGH) ? raw_bursts : std::max<uint16_t>(1, lb);
            rreq.arr_cycle = static_cast<uint64_t>(std::llround(t_cur * rtl_bridge->ctrl_clk_ghz()));
            CosimRtlTxnResp rresp{};
            if (rtl_bridge->submit(rreq, rresp)) {
                double inv_clk = 1.0 / rtl_bridge->ctrl_clk_ghz();
                double bp_ns = static_cast<double>(rresp.backpressure_stalls + rresp.ctrl_queue_cycles) * inv_clk;
                q_wait += bp_ns;
                t_cur += bp_ns;
                if (!rresp.passthrough) {
                    if (rresp.mtc_hit) {
                        out->mtc_hits++;
                        double ml = static_cast<double>(rresp.mtc_btt_cycles) * inv_clk;
                        mtc_ns += ml;
                        t_cur += ml;
                    } else {
                        out->mtc_misses++;
                        int64_t btt_row = BTT_BASE_ROW + static_cast<int64_t>(btt_line >> 6);
                        double t_btt_in = t_cur + static_cast<double>(rresp.mtc_btt_cycles) * inv_clk;
                        DramOpResult btt_r = pc.schedule_dram_op(t_btt_in, btt_bank, btt_row, 1, 0, false);
                        record_row(btt_r.row_status);
                        mtc_ns += (btt_r.done_ns - t_cur);
                        t_cur = btt_r.done_ns;
                        if (placement != 1) total_ext_bursts += 1;
                    }
                }
                uint16_t rtl_b = static_cast<uint16_t>(std::max<uint32_t>(1, rresp.dram_cmd_bursts));
                DramOpResult dr = pc.schedule_dram_op(t_cur, data_bank, data_row, rtl_b, wr, false);
                record_row(dr.row_status);
                q_wait += dr.queue_wait_ns;
                dram_ns += dr.dram_service_ns;
                if (placement != 1 || rresp.passthrough) total_ext_bursts += rtl_b;
                double arb_ns = (!wr && !rresp.passthrough) ? (static_cast<double>(rresp.codec_arb_cycles) * inv_clk) : 0.0;
                double t_done = dr.done_ns + arb_ns;
                if (placement == 1 && !wr && !rresp.passthrough) {
                    t_done += ext_rd_wait + ext_rd_extra_xfer;
                    q_wait += ext_rd_wait;
                    ucie_ext_ns += ext_rd_extra_xfer;
                } else if (placement == 2 && !wr) {
                    t_done += 0.5 * ucie_rt_ns;
                    ucie_ext_ns += 0.5 * ucie_rt_ns;
                }
                pc.mshr_commit(t_done);
                if (!wr) {
                    rd_lats_serial.push_back(static_cast<float>(t_done - t_arr));
                    rd_lats_par.push_back(static_cast<float>(t_done - t_arr));
                    sum_bk_queue += q_wait;
                    sum_bk_mtc += mtc_ns;
                    sum_bk_dram += dram_ns;
                    sum_bk_codec_s += arb_ns;
                    sum_bk_codec_p += arb_ns;
                    sum_bk_ucie += ucie_ext_ns;
                }
                if (t_done > max_done) max_done = t_done;
                continue;
            }
        }

        // (c) Controller & MTC Lookup (or Raw Uncompressed / Pass-Through Bypass)
        if (raw_bypass_ctrl) {
            if (is_passthrough) {
                t_cur += 1.0 / 1.20; // exact +0.833 ns (1 cyc @ 1.20 GHz)
                mtc_ns += 1.0 / 1.20;
            }
            DramOpResult dr = pc.schedule_dram_op(t_cur, data_bank, data_row, raw_bursts, wr, false);
            record_row(dr.row_status);
            q_wait += dr.queue_wait_ns;
            dram_ns += dr.dram_service_ns;
            t_cur = dr.done_ns;
            total_ext_bursts += raw_bursts;
        } else {
            // Single-Rail N-way sub-controller dispatch
            double t_sc_start = std::max(t_cur, pc.subctrl_free_ns[sc_id]);
            q_wait += (t_sc_start - t_cur);
            double t_mtc_lookup = 2.0 * ctrl_cyc_ns; // 2 ctrl cycles (1.67 ns @ 1.20 GHz)
            double t_after_lookup = t_sc_start + t_mtc_lookup;
            mtc_ns += t_mtc_lookup;

            int dirty_ev = 0;
            int hit = pc.mtc[sc_id].access(btt_line, sc_key, wr, &dirty_ev);
            if (hit) {
                out->mtc_hits++;
            } else {
                out->mtc_misses++;
                int64_t btt_row = BTT_BASE_ROW + static_cast<int64_t>(btt_line >> 6);
                if (dirty_ev) {
                    out->mtc_dirty_evicts++;
                    // Async 1-burst BTT writeback into DRAM bank/bus
                    DramOpResult ev_r = pc.schedule_dram_op(t_after_lookup, btt_bank, btt_row, 1, 1, false);
                    record_row(ev_r.row_status);
                    if (placement != 1) total_ext_bursts += 1;
                }
                // Serialized 1-burst BTT miss read BEFORE data access!
                DramOpResult btt_r = pc.schedule_dram_op(t_after_lookup, btt_bank, btt_row, 1, 0, false);
                record_row(btt_r.row_status);
                mtc_ns += (btt_r.done_ns - t_after_lookup);
                t_after_lookup = btt_r.done_ns;
                if (placement != 1) total_ext_bursts += 1;
            }

            // Advance sub-controller pipeline occupancy (lb beats @ f_ctrl_ghz * regime_ctrl_scale)
            uint16_t sc_beats = std::max<uint16_t>(1, lb);
            pc.subctrl_free_ns[sc_id] = t_sc_start + static_cast<double>(sc_beats) * eff_sc_beat_ns;
            subctrl_bursts[sc_id] += sc_beats;

            // Regime 1 (1.0x nominal-BW) vs Regime 2 (R_eff x pin-saturating) codec-bank throughput model!
            if (codec_pc_gbs > 0.0 && lb > 0 && !ent->is_bypass) {
                double cb_start = std::max(t_after_lookup, pc.codec_bank_free_ns);
                q_wait += (cb_start - t_after_lookup);
                pc.codec_bank_free_ns = cb_start + (static_cast<double>(bsz) / codec_pc_gbs);
                t_after_lookup = cb_start;
            }

            // (d) Data DRAM Access & Codec Pipeline (100% causal: pipelined write encode does not stall future reads!)
            double t_ser_done = t_after_lookup;
            double t_par_done = t_after_lookup;

            if (lb > 0) {
                DramOpResult dr = pc.schedule_dram_op(t_after_lookup, data_bank, data_row, lb, wr, false);
                record_row(dr.row_status);
                q_wait += dr.queue_wait_ns;
                dram_ns += dr.dram_service_ns;
                gc_blk += dr.gc_block_ns;
                if (placement != 1) total_ext_bursts += lb;

                if (!wr && !ent->is_bypass) {
                    // Stream-through decode overlaps with burst arrival after first beat
                    t_ser_done = std::max(dr.done_ns, dr.first_beat_ns + codec_serial_ns);
                    t_par_done = std::max(dr.done_ns, dr.first_beat_ns + codec_par_ns);
                    codec_s_ns = t_ser_done - dr.done_ns;
                    codec_p_ns = t_par_done - dr.done_ns;
                } else {
                    t_ser_done = dr.done_ns;
                    t_par_done = dr.done_ns;
                }
            }

            // (e) Placement 1 (HBM Base Die): add causal external 2.5D interposer read queueing & burst delta
            if (placement == 1 && !wr) {
                t_ser_done += ext_rd_wait + ext_rd_extra_xfer;
                t_par_done += ext_rd_wait + ext_rd_extra_xfer;
                q_wait += ext_rd_wait;
                ucie_ext_ns += ext_rd_extra_xfer;
            }

            // (f) Placement 2 (I/O Chiplet): UCIe return hop on reads
            if (placement == 2 && !wr) {
                t_ser_done += 0.5 * ucie_rt_ns;
                t_par_done += 0.5 * ucie_rt_ns;
                ucie_ext_ns += 0.5 * ucie_rt_ns;
            }

            t_cur = t_par_done;
            pc.mshr_commit(t_par_done);

            if (!wr) {
                rd_lats_serial.push_back(static_cast<float>(t_ser_done - t_arr));
                rd_lats_par.push_back(static_cast<float>(t_par_done - t_arr));
                sum_bk_queue += q_wait;
                sum_bk_mtc += mtc_ns;
                sum_bk_dram += dram_ns;
                sum_bk_codec_s += codec_s_ns;
                sum_bk_codec_p += codec_p_ns;
                sum_bk_ucie += ucie_ext_ns;
                sum_bk_gc += gc_blk;
            }

            // (g) Live Background Slab Compaction (GC) injected into DRAM bank/bus queues!
            if (gc_candidate_slab >= 0 && pc.slabs[gc_candidate_slab].sealed && !pc.slabs[gc_candidate_slab].reclaimed) {
                SlabInfo &os = pc.slabs[gc_candidate_slab];
                if (os.dead_bursts >= gc_dead_lim) {
                    out->gc_compactions++;
                    double t_gc = std::max(t_cur, pc.dram_bus_free_ns);
                    int src_bank = gc_candidate_slab & 15;
                    if (os.live_blocks > 0) {
                        for (uint32_t k = 0; k < pc.cap; k++) {
                            if (pc.tab[k].key != 0 && pc.tab[k].slab_id == gc_candidate_slab) {
                                uint16_t rlb = pc.tab[k].len_bursts;
                                int64_t src_row = DATA_BASE_ROW + static_cast<int64_t>(gc_candidate_slab) * 32
                                                + static_cast<int64_t>(pc.tab[k].offset_32b >> 6);
                                DramOpResult gr = pc.schedule_dram_op(t_gc, src_bank, src_row, rlb, 0, true);
                                record_row(gr.row_status);

                                uint16_t new_off = 0;
                                int32_t dst_sid = pc.alloc_in_active(rlb, &new_off, &out->total_tail_slack_bursts);
                                pc.tab[k].slab_id = dst_sid;
                                pc.tab[k].offset_32b = new_off;
                                int dst_bank = dst_sid & 15;
                                int64_t dst_row = DATA_BASE_ROW + static_cast<int64_t>(dst_sid) * 32
                                                + static_cast<int64_t>(new_off >> 6);
                                DramOpResult gw = pc.schedule_dram_op(gr.done_ns, dst_bank, dst_row, rlb, 1, true);
                                record_row(gw.row_status);
                                t_gc = gw.done_ns;

                                out->gc_blocks_relocated++;
                                out->gc_read_bursts += rlb;
                                out->gc_write_bursts += rlb;
                                out->gc_btt_updates++;
                                if (placement != 1) total_ext_bursts += 2 * rlb;
                            }
                        }
                    }
                    os.live_bursts = 0;
                    os.dead_bursts = 0;
                    os.live_blocks = 0;
                    os.reclaimed = 1;
                    if (t_gc > max_done) max_done = t_gc;
                }
            }
            if (t_cur > max_done) max_done = t_cur;
            continue;
        }

        // Raw Uncompressed / Pass-Through read accounting
        if (placement == 2 && !wr) {
            t_cur += 0.5 * ucie_rt_ns;
            ucie_ext_ns += 0.5 * ucie_rt_ns;
        }
        pc.mshr_commit(t_cur);
        if (!wr) {
            rd_lats_serial.push_back(static_cast<float>(t_cur - t_arr));
            rd_lats_par.push_back(static_cast<float>(t_cur - t_arr));
            sum_bk_queue += q_wait;
            sum_bk_mtc += mtc_ns;
            sum_bk_dram += dram_ns;
            sum_bk_ucie += ucie_ext_ns;
        }
        if (t_cur > max_done) max_done = t_cur;
    }

    // Collect steady-state capacity & refresh counters across all 32 PCs
    for (int p = 0; p < NUM_PCS; p++) {
        PcSim &pc = pcs[p];
        out->dram_refresh_events += pc.ref_events;
        for (uint32_t k = 0; k < pc.cap; k++) {
            if (pc.tab[k].key != 0) {
                out->unique_blocks++;
                if (pc.tab[k].is_const) {
                    out->const_blocks++;
                } else {
                    if (pc.tab[k].is_bypass) out->bypass_blocks++;
                    out->live_payload_bursts += pc.tab[k].len_bursts;
                    if (raw_bypass_ctrl) {
                        out->live_raw_bytes += bsz;
                    } else {
                        out->live_raw_bytes += lookup_cdf(cdf_raw_bytes, n_cdf, static_cast<double>(pc.tab[k].rank_u));
                    }
                }
            }
        }
        if (raw_bypass_ctrl) {
            out->committed_slab_bursts = out->unique_blocks * raw_bursts;
        } else {
            for (const SlabInfo &si : pc.slabs) {
                if (si.reclaimed) continue;
                if (si.sealed) {
                    out->sealed_live_slabs++;
                    out->committed_slab_bursts += SLAB_BURSTS;
                    out->live_dead_bursts += si.dead_bursts;
                } else if (si.used_bursts > 0) {
                    out->open_slabs++;
                    out->committed_slab_bursts += si.used_bursts;
                    out->live_dead_bursts += si.dead_bursts;
                }
            }
        }
    }

    // Exact Read Latency Mean & Percentiles (p50, p95, p99 via O(N) nth_element)
    auto calc_pcts = [](std::vector<float> &v, double &mean, double &p50, double &p95, double &p99) {
        if (v.empty()) { mean = p50 = p95 = p99 = 0.0; return; }
        double s = 0.0;
        for (float x : v) s += static_cast<double>(x);
        mean = s / static_cast<double>(v.size());
        size_t n = v.size();
        auto get_q = [&](double q) -> double {
            size_t idx = std::min(n - 1, static_cast<size_t>(q * static_cast<double>(n - 1)));
            std::nth_element(v.begin(), v.begin() + idx, v.end());
            return static_cast<double>(v[idx]);
        };
        p50 = get_q(0.50);
        p95 = get_q(0.95);
        p99 = get_q(0.99);
    };

    calc_pcts(rd_lats_serial, out->rd_lat_mean_ns, out->rd_lat_p50_ns, out->rd_lat_p95_ns, out->rd_lat_p99_ns);
    calc_pcts(rd_lats_par, out->rd_lat_par_mean_ns, out->rd_lat_par_p50_ns, out->rd_lat_par_p95_ns, out->rd_lat_par_p99_ns);

    double n_rd = static_cast<double>(std::max<uint64_t>(1, out->host_reads));
    out->bk_queue_ns           = sum_bk_queue / n_rd;
    out->bk_mtc_btt_ns         = sum_bk_mtc / n_rd;
    out->bk_dram_row_burst_ns  = sum_bk_dram / n_rd;
    out->bk_codec_serial_ns    = sum_bk_codec_s / n_rd;
    out->bk_codec_par_ns       = sum_bk_codec_p / n_rd;
    out->bk_ucie_ext_ns        = sum_bk_ucie / n_rd;
    out->bk_gc_interference_ns = sum_bk_gc / n_rd;

    // Delivered Bandwidth & Sub-Controller Load Balance
    double makespan = std::max(1.0, max_done - first_arr);
    double arr_span = std::max(1.0, last_arr - first_arr);
    double tot_log_bytes = static_cast<double>(n_events) * static_cast<double>(bsz);
    double tot_dram_bytes = static_cast<double>(
        out->host_read_bursts + out->host_write_bursts + out->mtc_misses + out->mtc_dirty_evicts
        + out->gc_read_bursts + out->gc_write_bursts
    ) * 32.0;

    out->sim_makespan_ns        = makespan;
    out->offered_logical_gbs    = tot_log_bytes / arr_span;
    out->delivered_logical_gbs  = tot_log_bytes / makespan;
    out->dram_internal_pin_gbs  = tot_dram_bytes / makespan;
    out->ext_interposer_pin_gbs = (static_cast<double>(total_ext_bursts) * 32.0) / makespan;

    if (n_sub > 1) {
        uint64_t smax = 0, ssum = 0;
        for (int s = 0; s < n_sub; s++) {
            smax = std::max(smax, subctrl_bursts[s]);
            ssum += subctrl_bursts[s];
        }
        out->avg_subctrl_imbalance = (ssum > 0) ? (static_cast<double>(smax) * n_sub / static_cast<double>(ssum)) : 1.0;
    } else {
        out->avg_subctrl_imbalance = 1.0;
    }
}

// Original Pass 1 / Pass 2 entry point — 100% unchanged signature & bit-identical behavior!
void run_cycle_accurate_sim(
    const uint64_t *blk_ids,
    const uint8_t  *is_wr,
    const uint8_t  *blk_is_const,
    const double   *arrival_ns,
    uint32_t n_events,
    int mode4k,
    int enable_zero_bypass,
    int is_uncompressed,
    int is_passthrough,
    int placement,
    double ucie_rt_ns,
    int n_sub,
    double f_ctrl_ghz,
    int n_sets_per_sub,
    double codec_serial_ns,
    double codec_par_ns,
    double codec_pc_gbs,
    double regime_ctrl_scale,
    const uint16_t *cdf_bursts,
    const uint16_t *cdf_raw_bytes,
    uint32_t n_cdf,
    double p_same_ow,
    double ow_rank_step_std,
    double gc_thresh,
    uint64_t seed,
    CycleSimOutput *out
) {
    run_cycle_accurate_sim_impl(
        blk_ids, is_wr, blk_is_const, arrival_ns, n_events, mode4k, enable_zero_bypass,
        is_uncompressed, is_passthrough, placement, ucie_rt_ns, n_sub, f_ctrl_ghz,
        n_sets_per_sub, codec_serial_ns, codec_par_ns, codec_pc_gbs, regime_ctrl_scale,
        cdf_bursts, cdf_raw_bytes, n_cdf, p_same_ow, ow_rank_step_std, gc_thresh,
        seed, out, nullptr
    );
}

// Stage-1 Closed-Loop Verilator RTL Co-Sim entry point (dlopen() loads %54's compiled Verilator .so!)
int run_cycle_accurate_sim_rtl_cosim(
    const uint64_t *blk_ids,
    const uint8_t  *is_wr,
    const uint8_t  *blk_is_const,
    const double   *arrival_ns,
    uint32_t n_events,
    int mode4k,
    int enable_zero_bypass,
    int is_uncompressed,
    int is_passthrough,
    int placement,
    double ucie_rt_ns,
    int n_sub,
    double f_ctrl_ghz,
    int n_sets_per_sub,
    double codec_serial_ns,
    double codec_par_ns,
    double codec_pc_gbs,
    double regime_ctrl_scale,
    const uint16_t *cdf_bursts,
    const uint16_t *cdf_raw_bytes,
    uint32_t n_cdf,
    double p_same_ow,
    double ow_rank_step_std,
    double gc_thresh,
    uint64_t seed,
    const char *rtl_so_path,
    CycleSimOutput *out,
    CosimRtlTelemetry *rtl_out
) {
    if (rtl_out) std::memset(rtl_out, 0, sizeof(CosimRtlTelemetry));
    RtlCosimBridge bridge;
    RtlCosimBridge *bp = nullptr;
    if (rtl_so_path && rtl_so_path[0] != '\0') {
        int mode_init = is_passthrough ? COSIM_MODE_PASSTHROUGH : (mode4k ? COSIM_MODE_4KB : COSIM_MODE_512B);
        std::string err;
        if (!bridge.open(rtl_so_path, NUM_PCS, mode_init, is_passthrough ? 1 : 0, f_ctrl_ghz, seed, &err)) {
            std::fprintf(stderr, "[Stage-1 HBM RTL Co-Sim ERROR] %s\n", err.c_str());
            return -1;
        }
        bp = &bridge;
    }
    run_cycle_accurate_sim_impl(
        blk_ids, is_wr, blk_is_const, arrival_ns, n_events, mode4k, enable_zero_bypass,
        is_uncompressed, is_passthrough, placement, ucie_rt_ns, n_sub, f_ctrl_ghz,
        n_sets_per_sub, codec_serial_ns, codec_par_ns, codec_pc_gbs, regime_ctrl_scale,
        cdf_bursts, cdf_raw_bytes, n_cdf, p_same_ow, ow_rank_step_std, gc_thresh,
        seed, out, bp
    );
    if (rtl_out && bp) *rtl_out = bp->stats();
    return 0;
}

struct MtcOnlyOutput {
    uint64_t hits;
    uint64_t misses;
    uint64_t dirty_evicts;
    uint64_t total_ops;
};

void run_mtc_only(
    const uint64_t *blk_ids,
    const uint8_t  *is_wr,
    uint32_t n_events,
    int mode4k,
    int n_sub,
    int n_sets_per_sub,
    MtcOnlyOutput *out
) {
    std::memset(out, 0, sizeof(MtcOnlyOutput));
    int ns = std::max(1, std::min(MAX_SUBCTRL, n_sub));
    int max_banks_per_sc = (BANKS_PER_PC + ns - 1) / ns;
    std::vector<MtcSlice> slices(static_cast<size_t>(NUM_PCS) * ns);
    for (auto &sl : slices) sl.init(n_sets_per_sub);

    for (uint32_t i = 0; i < n_events; i++) {
        uint64_t bid = blk_ids[i];
        uint64_t page4k = mode4k ? bid : (bid >> 3);
        uint32_t pc = static_cast<uint32_t>(page4k & 31ULL);
        uint64_t pc_page = page4k >> 5;
        uint64_t pc_blk = mode4k ? pc_page : ((pc_page << 3) | (bid & 7ULL));
        uint64_t btt_line = pc_blk >> 3;
        int bank = static_cast<int>(btt_line & 15ULL);
        int sc = (ns == 1) ? 0 : (bank % ns);
        uint64_t sc_key = (ns == 1) ? btt_line
            : ((btt_line >> 4) * static_cast<uint64_t>(max_banks_per_sc) + static_cast<uint64_t>(bank / ns));

        int dev = 0;
        int hit = slices[pc * ns + sc].access(btt_line, sc_key, is_wr[i], &dev);
        out->total_ops++;
        if (hit) out->hits++;
        else {
            out->misses++;
            if (dev) out->dirty_evicts++;
        }
    }
}

} // extern "C"
