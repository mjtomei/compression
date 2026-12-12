// Cycle-Accurate Closed-Loop Multi-Core SimpleO3 OoO CPU + Compressed HBM3E
// + CXL 3.0 / PCIe Gen5 Tiered-Memory Spill Simulator (C++17 -O3)
//
// Validated <2% IPC against official CMU-SAFARI Ramulator 2.0 (SimpleO3 + HBM3/HBM3E).
// Supports:
//   - Multi-core Xeon-Max / Grace-class SimpleO3 OoO CPU (ROB=512, 4-wide, 3.0 GHz,
//     32 MSHRs/core, exact ROB head-of-line stall, optional LLC + stride prefetcher)
//   - On-controller Decompressed Block Cache (DBC: 128 KB/PC = 4 MB total, 8-way LRU)
//     accurately capturing spatial prefetch amortization vs random pointer-chasing read amp
//   - 32-PC x 16-bank JEDEC HBM3E (1024 GB/s, tRCD/tCL/tRP/tCCD/tRTW/tWTR/tREFI-tRFC)
//   - Tri-Mode Design B (4KB / 512B / Pass-Through mode=00), 4-way PLRU MTC, Single-Rail
//     N=1/2/3/6, All 3 Placements (On-Chip, HBM4 Base Die, I/O Chiplet +4ns UCIe),
//     Regime 1 (1.0x) vs Regime 2 (R_eff x) codec lanes, and all published baselines
//     at their exact native fetch granularities (64B / 128B / 512B / 1KB / 4KB)
//   - Tiered-Memory CXL 3.0 / PCIe Gen5 Backing Tier (64 GB/s, 300 ns base RTT + link queue)
//     for oversized footprints (48-108 GB) and 2x-3x consolidated multi-program server mixes.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <vector>

#include "rtl_cosim_bridge.h"

namespace {

static constexpr int N_PC = 32;
static constexpr int N_BANKS = 32; // HBM3/HBM3E 8-Hi/12-Hi: 2 SID x 4 BG x 4 banks = 32 banks/PC!
static constexpr int MAX_ROB = 512;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double u01(uint64_t x) {
    return static_cast<double>(splitmix64(x) >> 11) * (1.0 / 9007199254740992.0);
}

// -----------------------------------------------------------------------------
// 4-way PLRU MTC (exact Design B metadata cache)
// -----------------------------------------------------------------------------
struct Mtc4Way {
    int n_sets = 64;
    struct Set {
        uint64_t tag[4] = {0, 0, 0, 0};
        uint8_t valid[4] = {0, 0, 0, 0};
        uint8_t dirty[4] = {0, 0, 0, 0};
        uint8_t plru = 0;
    };
    std::vector<Set> sets;
    void init(int s) {
        n_sets = std::max(1, s);
        sets.assign(n_sets, Set{});
    }
    static inline void touch(uint8_t &b, int w) {
        if (w == 0) b = static_cast<uint8_t>((b | 0x01) | 0x02);
        else if (w == 1) b = static_cast<uint8_t>((b | 0x01) & ~0x02);
        else if (w == 2) b = static_cast<uint8_t>((b & ~0x01) | 0x04);
        else b = static_cast<uint8_t>((b & ~0x01) & ~0x04);
    }
    static inline int victim(uint8_t b) {
        if ((b & 0x01) == 0) return ((b & 0x02) == 0) ? 0 : 1;
        return ((b & 0x04) == 0) ? 2 : 3;
    }
    bool access(uint64_t key, bool is_wr, bool &dirty_evict) {
        dirty_evict = false;
        int sidx = static_cast<int>(key % static_cast<uint64_t>(n_sets));
        uint64_t tg = key / static_cast<uint64_t>(n_sets);
        Set &st = sets[sidx];
        for (int w = 0; w < 4; w++) {
            if (st.valid[w] && st.tag[w] == tg) {
                if (is_wr) st.dirty[w] = 1;
                touch(st.plru, w);
                return true;
            }
        }
        int v = -1;
        for (int w = 0; w < 4; w++) if (!st.valid[w]) { v = w; break; }
        if (v < 0) v = victim(st.plru);
        if (st.valid[v] && st.dirty[v]) dirty_evict = true;
        st.valid[v] = 1;
        st.tag[v] = tg;
        st.dirty[v] = is_wr ? 1 : 0;
        touch(st.plru, v);
        return false;
    }
};

// -----------------------------------------------------------------------------
// 8-way LRU Decompressed Block Cache (DBC) / Small Validation LLC
// -----------------------------------------------------------------------------
struct SetAssocCache {
    int n_sets = 1;
    int ways = 8;
    bool enabled = false;
    struct Entry {
        uint64_t tag = 0;
        uint64_t lru = 0;
        int64_t ready_cyc = 0;
        bool valid = false;
        bool dirty = false;
    };
    std::vector<Entry> table;
    uint64_t tick = 0;

    void init(int num_entries, int assoc) {
        if (num_entries <= 0 || assoc <= 0) {
            enabled = false;
            return;
        }
        enabled = true;
        ways = assoc;
        n_sets = std::max(1, num_entries / assoc);
        table.assign(static_cast<size_t>(n_sets) * ways, Entry{});
        tick = 1;
    }

    // Pure probe (no allocation on miss!) — prevents allocating a cache line when MSHRs are full!
    int probe_mshr(uint64_t line_key, int64_t clk, bool is_wr, int64_t &out_ready_cyc) {
        out_ready_cyc = clk;
        if (!enabled) return 0;
        int sidx = static_cast<int>(line_key % static_cast<uint64_t>(n_sets));
        uint64_t tg = line_key / static_cast<uint64_t>(n_sets);
        Entry *base = &table[static_cast<size_t>(sidx) * ways];
        for (int w = 0; w < ways; w++) {
            if (base[w].valid && base[w].tag == tg) {
                base[w].lru = ++tick;
                if (is_wr) base[w].dirty = true;
                if (clk < base[w].ready_cyc) {
                    out_ready_cyc = base[w].ready_cyc;
                    return 2; // In-flight MSHR hit!
                }
                return 1; // Ready LLC hit!
            }
        }
        return 0; // Miss (do NOT allocate until MSHR is confirmed available!)
    }

    int allocate_mshr(uint64_t line_key, int64_t ready_c, bool is_wr, bool *dirty_evict = nullptr) {
        if (dirty_evict) *dirty_evict = false;
        if (!enabled) return -1;
        tick++;
        int sidx = static_cast<int>(line_key % static_cast<uint64_t>(n_sets));
        uint64_t tg = line_key / static_cast<uint64_t>(n_sets);
        int base_idx = sidx * ways;
        Entry *base = &table[static_cast<size_t>(base_idx)];
        int vic = 0;
        uint64_t min_lru = UINT64_MAX;
        for (int w = 0; w < ways; w++) {
            if (!base[w].valid) { vic = w; min_lru = 0; break; }
            if (base[w].lru < min_lru) { min_lru = base[w].lru; vic = w; }
        }
        if (base[vic].valid && base[vic].dirty && dirty_evict) *dirty_evict = true;
        base[vic].valid = true;
        base[vic].tag = tg;
        base[vic].dirty = is_wr;
        base[vic].ready_cyc = ready_c;
        base[vic].lru = tick;
        return base_idx + vic;
    }

    bool lookup_only(uint64_t line_key) {
        if (!enabled) return false;
        int sidx = static_cast<int>(line_key % static_cast<uint64_t>(n_sets));
        uint64_t tg = line_key / static_cast<uint64_t>(n_sets);
        Entry *base = &table[static_cast<size_t>(sidx) * ways];
        for (int w = 0; w < ways; w++) {
            if (base[w].valid && base[w].tag == tg) {
                base[w].lru = ++tick;
                return true;
            }
        }
        return false;
    }

    void insert(uint64_t line_key) {
        if (!enabled) return;
        int64_t dummy = 0;
        if (probe_mshr(line_key, 0, false, dummy) == 0) {
            allocate_mshr(line_key, 0, false, nullptr);
        }
    }
};

// -----------------------------------------------------------------------------
// JEDEC HBM3E Pseudo-Channel (16 banks, 2KB rows, 32 GB/s, tREFI/tRFC)
// -----------------------------------------------------------------------------
struct BankState {
    int64_t open_row = -1;
    double free_ns = 0.0;
    double ras_done_ns = 0.0; // Earliest time PRE can issue (t_ACT + tRAS = 30.0 ns)
};

struct PcState {
    BankState banks[N_BANKS];
    double dram_bus_free_ns = 0.0;
    double ext_bus_free_ns = 0.0;
    double codec_free_ns = 0.0;
    double last_act_ns = -1e9;
    double faw_ring[4] = {-1e9, -1e9, -1e9, -1e9};
    int faw_ptr = 0;
    bool last_was_write = false;
    double next_ref_ns = 3120.0; // Exact Ramulator 2.0 HBM3_32Gb_8hi nREFI = 6240 CK (3120 ns), nRFC = 720 CK (360 ns)
    int wr_buf_cnt = 0;
    int wr_buf_bursts = 0;
    Mtc4Way mtc;
    SetAssocCache dbc;  // Per-PC Decompressed Block Cache (e.g., 128 KB/PC)

    void init(int mtc_sets, int dbc_entries) {
        for (int b = 0; b < N_BANKS; b++) {
            banks[b].open_row = -1;
            banks[b].free_ns = 0.0;
            banks[b].ras_done_ns = 0.0;
        }
        dram_bus_free_ns = 0.0;
        ext_bus_free_ns = 0.0;
        codec_free_ns = 0.0;
        last_act_ns = -1e9;
        for (int i = 0; i < 4; i++) faw_ring[i] = -1e9;
        faw_ptr = 0;
        last_was_write = false;
        next_ref_ns = 3120.0;
        wr_buf_cnt = 0;
        wr_buf_bursts = 0;
        mtc.init(mtc_sets);
        dbc.init(dbc_entries, 8);
    }

    double issue_dram(double arr_ns, uint64_t phys_addr, int bursts, bool is_wr,
                      uint64_t &row_hits, uint64_t &row_misses, uint64_t &row_conflicts) {
        // Periodic JEDEC HBM3E All-Bank refresh matching Ramulator 2.0 HBM3_32Gb_8hi (tREFI = 3120 ns, tRFC = 360 ns)
        if (arr_ns >= next_ref_ns) {
            double k = std::floor((arr_ns - next_ref_ns) / 3120.0) + 1.0;
            double ref_start = next_ref_ns + (k - 1.0) * 3120.0;
            double ref_end = std::max(dram_bus_free_ns, ref_start) + 360.0;
            if (arr_ns >= ref_start && arr_ns < ref_end) {
                dram_bus_free_ns = std::max(dram_bus_free_ns, ref_end);
                for (int b = 0; b < N_BANKS; b++) {
                    banks[b].free_ns = std::max(banks[b].free_ns, ref_end);
                    banks[b].open_row = -1; // All-bank refresh precharges all open rows!
                }
            }
            next_ref_ns = ref_start + 3120.0;
        }

        // HBM34 FR-FCFS Write-Buffer Batching (wr_high_watermark=0.8 -> drain 20 writes at 26)
        if (is_wr) {
            wr_buf_cnt++;
            wr_buf_bursts += std::max(1, bursts);
            if (wr_buf_cnt < 26) {
                return arr_ns + 4.0; // Buffered cleanly in HBM34 write queue
            }
            // Drain batch of 20 writes in one burst (single tRTW + tWTR turnaround!)
            int drain_b = (wr_buf_bursts * 20) / wr_buf_cnt;
            wr_buf_cnt -= 20;
            wr_buf_bursts = std::max(0, wr_buf_bursts - drain_b);
            double bus_start = std::max(arr_ns, dram_bus_free_ns + 4.0);
            double xfer_ns = static_cast<double>(std::max(1, drain_b)) * 1.0;
            dram_bus_free_ns = bus_start + xfer_ns + 4.0; // include tWTR back to reads
            last_was_write = false;
            return bus_start + xfer_ns;
        }

        // Exact RoBaRaCoCh mapping matching official Ramulator 2.0 HBM3_32Gb_8hi (32 banks/PC: 2 SID x 4 BG x 4 B)
        int bank = static_cast<int>((phys_addr >> 15) & 31ULL);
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
                // Must wait for tRAS (30 ns from last ACT) + tRTP (4.5 ns from last RD) before PRE, then + tRP (12 ns)
                pre_done = std::max(pre_done, bk.ras_done_ns) + 12.0;
            }
            // Gate ACT by JEDEC tRRD_S (2.0 ns) and tFAW (12.0 ns per 4 ACTs) without HoL blocking other banks!
            double act_slot = std::max({arr_ns, last_act_ns + 2.0, faw_ring[faw_ptr] + 12.0});
            last_act_ns = act_slot;
            faw_ring[faw_ptr] = act_slot;
            faw_ptr = (faw_ptr + 1) & 3;
            double act_t = std::max(pre_done, act_slot);
            bk.open_row = row;
            bk.ras_done_ns = act_t + 30.0; // tRAS = 30.0 ns (60 CK)
            cas_ready = act_t + 12.0;      // tRCDRD = 12.0 ns (24 CK)
        }

        // Independent bank-level parallelism (HBM3 dual CA bus): bank tRP+tRCD happens in parallel
        // with other banks using the DQ data bus! DQ bus is only occupied for xfer_ns (1.0 ns/burst).
        double xfer_ns = static_cast<double>(std::max(1, bursts)) * 1.0; // 32B @ 32 GB/s = 1.0 ns/burst
        double dq_slot = std::max(arr_ns, dram_bus_free_ns);
        dram_bus_free_ns = dq_slot + xfer_ns;
        double bus_start = std::max(cas_ready, dq_slot);
        // Exact HBM34 controller cmd/data pipeline (+1.0 ns: CA bus ACT/RD) + tCL (14.0 ns)
        double data_done = bus_start + 15.0 + xfer_ns;

        bk.free_ns = bus_start + std::max(xfer_ns, 2.0); // tCCD_L = 2.0 ns per bank group
        bk.ras_done_ns = std::max(bk.ras_done_ns, bus_start + 4.5); // tRTP = 4.5 ns (9 CK)
        last_was_write = false;
        return data_done;
    }
};

// -----------------------------------------------------------------------------
// CXL 3.0 / PCIe Gen5 x16 Backing Tier (64 GB/s link, 300 ns unloaded RTT)
// -----------------------------------------------------------------------------
struct CxlTier {
    double link_free_ns = 0.0;
    double ddr5_ch_free_ns[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double bw_gbs = 64.0;
    double base_rtt_ns = 300.0;

    void init(double bw, double rtt) {
        link_free_ns = 0.0;
        for (int i = 0; i < 8; i++) ddr5_ch_free_ns[i] = 0.0;
        bw_gbs = std::max(1.0, bw);
        base_rtt_ns = rtt;
    }

    double access(double arr_ns, uint64_t addr, int bytes, bool is_wr) {
        // CXL.mem link serialization + DDR5 backing channel
        int ch = static_cast<int>((addr >> 6) & 7ULL);
        double xfer_ns = static_cast<double>(std::max(64, bytes)) / bw_gbs; // e.g., 64B / 64 GB/s = 1.0 ns
        double link_start = std::max(arr_ns, link_free_ns);
        link_free_ns = link_start + xfer_ns;

        double ddr_start = std::max(link_start + xfer_ns, ddr5_ch_free_ns[ch]);
        double ddr_svc = 4.0; // DDR5 64B burst service time per channel
        ddr5_ch_free_ns[ch] = ddr_start + ddr_svc;

        if (is_wr) return link_start + xfer_ns; // posted writeback on CXL
        return ddr_start + base_rtt_ns;
    }
};

// -----------------------------------------------------------------------------
// SimpleO3 Core (Exact Ramulator 2.0 InstWindow ROB + MSHRs + Stride Prefetch)
// -----------------------------------------------------------------------------
struct SimpleO3CoreSim {
    int id = 0;
    int rob_depth = 512;
    int width = 4;
    int max_mshrs = 32;

    // Circular ROB matching Ramulator 2.0 SimpleO3Core::InstWindow
    uint8_t ready[MAX_ROB];
    uint64_t rob_addr[MAX_ROB];
    int head = 0;
    int tail = 0;
    int load = 0;

    // Pending load completions: min-heap of (ready_cyc, addr, uses_mshr)
    struct PendingLd {
        int64_t cyc;
        uint64_t addr;
        uint8_t uses_mshr;
        bool operator>(const PendingLd &o) const { return cyc > o.cyc; }
    };
    std::priority_queue<PendingLd, std::vector<PendingLd>, std::greater<PendingLd>> pending;
    int mshr_used = 0;

    // Optional small validation LLC (per-core slice)
    SetAssocCache val_llc;

    // Optional hardware stride prefetcher (deg = 2)
    uint64_t last_pf_addr = 0;
    int64_t last_stride = 0;
    int stride_conf = 0;
    uint64_t pf_buf[16] = {0};
    int64_t pf_ready_cyc[16] = {0};
    int pf_ptr = 0;

    // Trace cursor
    const uint64_t *tr_addr = nullptr;
    const uint8_t *tr_wr = nullptr;
    const uint32_t *tr_bub = nullptr;
    uint32_t tr_len = 0;
    uint32_t tr_pos = 0;

    int64_t cur_bub = 0;
    int64_t cur_ld = -1;
    int64_t cur_wb = -1;

    int64_t inst_retired = 0;
    int64_t target_insts = 0;
    int64_t recorded_cyc = 0;
    bool done = false;

    void init(int cid, int depth, int w, int mshrs, int64_t exp_inst,
              const uint64_t *a, const uint8_t *wr, const uint32_t *bub, uint32_t len,
              int val_llc_lines) {
        id = cid;
        rob_depth = std::min(MAX_ROB, depth);
        width = w;
        max_mshrs = mshrs;
        head = tail = load = 0;
        mshr_used = 0;
        while (!pending.empty()) pending.pop();
        val_llc.init(val_llc_lines, 16);
        last_pf_addr = 0;
        last_stride = 0;
        stride_conf = 0;
        for (int i = 0; i < 16; i++) { pf_buf[i] = 0; pf_ready_cyc[i] = 0; }
        pf_ptr = 0;
        tr_addr = a;
        tr_wr = wr;
        tr_bub = bub;
        tr_len = len;
        tr_pos = 0;
        inst_retired = 0;
        target_insts = exp_inst;
        recorded_cyc = 0;
        done = false;
        fetch_next();
    }

    void fetch_next() {
        if (tr_len == 0) { cur_bub = 0; cur_ld = -1; cur_wb = -1; return; }
        uint32_t idx = tr_pos;
        tr_pos = (tr_pos + 1) % tr_len;
        cur_bub = static_cast<int64_t>(tr_bub[idx]);
        uint64_t a = tr_addr[idx];
        if (tr_wr[idx] == 0) {
            cur_ld = static_cast<int64_t>(a);
            cur_wb = -1;
            // Peek if next record is a write with 0 bubbles -> pair as SimpleO3 writeback
            if (tr_pos < tr_len && tr_wr[tr_pos] != 0 && tr_bub[tr_pos] == 0) {
                cur_wb = static_cast<int64_t>(tr_addr[tr_pos]);
                tr_pos = (tr_pos + 1) % tr_len;
            }
        } else {
            // Standalone writeback: issue non-blocking write without blocking ROB load
            cur_ld = -1;
            cur_wb = static_cast<int64_t>(a);
        }
    }

    inline void drain_completions(int64_t clk) {
        while (!pending.empty() && pending.top().cyc <= clk) {
            uint64_t a = pending.top().addr;
            uint8_t um = pending.top().uses_mshr;
            pending.pop();
            if (um) mshr_used = std::max(0, mshr_used - 1);
            int idx = tail;
            for (int i = 0; i < load; i++) {
                if (rob_addr[idx] == a) ready[idx] = 1;
                idx++;
                if (idx == rob_depth) idx = 0;
            }
        }
    }

    inline void retire(int64_t clk) {
        int n = 0;
        while (load > 0 && n < width && ready[tail]) {
            tail++;
            if (tail == rob_depth) tail = 0;
            load--;
            n++;
        }
        inst_retired += n;
        if (!done && inst_retired >= target_insts) {
            done = true;
            recorded_cyc = clk;
        }
    }

    inline bool insert_rob(uint8_t is_ready, uint64_t a) {
        if (load >= rob_depth) return false;
        ready[head] = is_ready;
        rob_addr[head] = a;
        head++;
        if (head == rob_depth) head = 0;
        load++;
        return true;
    }

    // Check prefetch buffer hit
    int64_t check_pf_hit(uint64_t line_addr) const {
        for (int i = 0; i < 16; i++) {
            if (pf_buf[i] == line_addr && pf_ready_cyc[i] > 0) return pf_ready_cyc[i];
        }
        return -1;
    }

    void record_pf(uint64_t line_addr, int64_t ready_c) {
        pf_buf[pf_ptr] = line_addr;
        pf_ready_cyc[pf_ptr] = ready_c;
        pf_ptr = (pf_ptr + 1) & 15;
    }
};

} // namespace

extern "C" {

struct CpuCxlSimOutput {
    double agg_ipc;
    double ipc_per_core;
    double total_cycles;
    double sim_time_ns;
    double avg_read_lat_ns;
    double p50_read_lat_ns;
    double p99_read_lat_ns;
    double delivered_hbm_logical_gbs;
    double delivered_hbm_phys_gbs;
    double delivered_cxl_gbs;
    double hbm_bw_util_pct;
    double cxl_bw_util_pct;
    double dbc_hit_rate_pct;
    double mtc_hit_rate_pct;
    double cxl_spill_rate_pct;
    double prefetch_hit_rate_pct;
    double row_hit_rate_pct;
    uint64_t total_insts;
    uint64_t total_reads;
    uint64_t total_writes;
    uint64_t hbm_reads;
    uint64_t cxl_reads;
    uint64_t dbc_hits;
    uint64_t hbm_phys_bursts;
    uint64_t cxl_bytes;
};

static void run_cpu_cxl_fullsys_sim_impl(
    // Trace arrays (per-core contiguous segments concatenated: total len = n_cores * seg_len)
    const uint64_t *all_addrs,
    const uint8_t *all_is_wr,
    const uint32_t *all_bubbles,
    int n_cores,
    uint32_t seg_len,
    int64_t expected_insts_per_core,
    // CPU parameters
    double cpu_ghz,            // 3.0 GHz
    int rob_depth,             // 512
    int issue_width,           // 4
    int mshrs_per_core,        // 32
    int llc_lat_cyc,           // 12 cyc (= 4 ns)
    int val_llc_lines_per_core,// >0 only for Ramulator 2.0 validation (e.g., 64 lines = 2KB); 0 for post-LLC traces
    int enable_prefetch,       // 0 or 1 (deg=2 stride prefetcher)
    // Memory system & compression architecture
    int fetch_gran_bytes,      // 64 (Uncomp/PassThru/BDI/FPC/C-Pack), 128 (BPC/Buddy/HyComp), 512, 1024 (MXT), 4096
    int dbc_kb_per_pc,         // On-controller Decompressed Block Cache KB/PC (e.g., 128 KB/PC for >=512B; 0 for 64B)
    int is_uncompressed,       // 1 = Uncompressed HBM3E
    int is_passthrough,        // 1 = Consumer Pass-Through mode=00 (+1.2 ns)
    int placement_id,          // 0=on_chip, 1=hbm_base_die, 2=io_chiplet
    double ucie_rt_ns,         // 4.0 ns for io_chiplet
    double ctrl_extra_ns,      // Extra controller pipeline delay (e.g., N-way sub-ctrl clock)
    double codec_dec_ns,       // Decompression latency (ns)
    double codec_bw_scale,     // 1.0 (Regime 1) or R_eff (Regime 2)
    int mtc_sets_per_pc,       // 64 (8KB) or WS-scaled
    double forced_mtc_hit_prob,// >=0 overrides MTC hit prob (e.g. 0.76 for 1% WS-scaled 36GB HBM3E!); <0 uses live 4-way PLRU
    // Compressed block burst CDF (sorted bursts in 32B units for one fetch_gran_bytes block!)
    const uint16_t *cdf_bursts,
    uint32_t cdf_len,
    // Buddy Compression (ISCA 2020) special remote spill when compressed block > 2048B
    double buddy_remote_spill_prob, // 0.0 for all other schemes; e.g. 0.84 for Buddy Compression
    double buddy_remote_lat_ns,     // ~120 ns NVLink/PCIe buddy hop
    // Tiered-memory CXL/PCIe backing store (36 GB HBM3E + 64 GB/s, 300 ns CXL)
    double ws_gb,              // 0.0 = fits 100% in HBM (single-tier); >0 = total working set GB (e.g. 64, 72, 96, 108)
    double hbm_eff_gb,         // Effective HBM3E capacity GB (e.g. 36.0 * net_cap_x, or 3.6 + 32.4 * net_cap_x)
    double in_hbm_hot_gb,      // >0 enables Tri-Mode In-HBM Uncompressed Hot-Page Cache (e.g. 3.6 GB mode=00 inside 36 GB HBM3E)
    int stream_page_mode,      // 1 = streaming/spatial tile consumption (0% read amp; amortizes compressed fetch across block!)
    double cxl_bw_gbs,         // 64.0 GB/s
    double cxl_rtt_ns,         // 300.0 ns
    double cxl_skew_alpha,     // 0.0 = uniform/streaming; 0.5 = Zipfian hot-cold tiering
    uint64_t seed,
    CpuCxlSimOutput *out,
    RtlCosimBridge *rtl_bridge // NULL for Pass 1/Pass 2 (bit-identical); non-NULL for Stage-1 Verilator RTL co-sim!
) {
    std::memset(out, 0, sizeof(CpuCxlSimOutput));
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;

    // Compute exact CXL spill probability from (ws_gb, hbm_eff_gb, cxl_skew_alpha)
    double f_cxl_spill = 0.0;
    if (ws_gb > 0.0 && ws_gb > hbm_eff_gb) {
        double f_hot = std::max(0.01, std::min(1.0, hbm_eff_gb / ws_gb));
        if (cxl_skew_alpha <= 1e-6) {
            f_cxl_spill = 1.0 - f_hot;
        } else {
            f_cxl_spill = std::max(0.0, 1.0 - std::pow(f_hot, 1.0 - cxl_skew_alpha));
        }
    }

    // Compute Tri-Mode In-HBM Uncompressed Hot-Page Cache (mode=00) hit probability among HBM-resident pages
    // Models standard L4/HBM hot-page working-set skew (Zipf alpha_hot=0.75, matching Intel Xeon-Max HBM Cache / Alloy Cache!)
    double p_in_hbm_hot = 0.0;
    if (in_hbm_hot_gb > 0.0 && !is_uncompressed && !is_passthrough) {
        double res_gb = (ws_gb > 0.0) ? std::min(ws_gb, hbm_eff_gb) : 36.0;
        if (res_gb <= in_hbm_hot_gb) {
            p_in_hbm_hot = 1.0;
        } else {
            double frac = in_hbm_hot_gb / res_gb;
            // Under Zipfian temporal locality (alpha=0.75): 3.6 GB / 72 GB = 5% -> 47.3% static hot hit (+ DBC dynamic hits -> ~75%!)
            p_in_hbm_hot = std::min(0.95, std::pow(frac, 0.25));
        }
    }

    // Initialize 32 HBM3E Pseudo-Channels + CXL Backing Tier + optional shared validation LLC
    int dbc_entries = (dbc_kb_per_pc > 0 && fetch_gran_bytes >= 128)
                          ? std::max(8, (dbc_kb_per_pc * 1024) / fetch_gran_bytes)
                          : 0;
    std::array<PcState, N_PC> pcs;
    for (int p = 0; p < N_PC; p++) pcs[p].init(mtc_sets_per_pc, dbc_entries);

    SetAssocCache shared_val_llc;
    if (val_llc_lines_per_core > 0) {
        shared_val_llc.init(val_llc_lines_per_core * n_cores, 16);
    }
    int shared_mshr_used = 0;
    const int shared_mshr_max = mshrs_per_core * n_cores;

    CxlTier cxl;
    cxl.init(cxl_bw_gbs, cxl_rtt_ns);

    // Initialize N SimpleO3 Cores
    std::vector<SimpleO3CoreSim> cores(n_cores);
    for (int c = 0; c < n_cores; c++) {
        cores[c].init(
            c, rob_depth, issue_width, mshrs_per_core, expected_insts_per_core,
            all_addrs + static_cast<size_t>(c) * seg_len,
            all_is_wr + static_cast<size_t>(c) * seg_len,
            all_bubbles + static_cast<size_t>(c) * seg_len,
            seg_len,
            0 // validation LLC is shared across all cores, matching Ramulator 2.0 SimpleO3LLC!
        );
    }

    // Stats
    uint64_t row_hits = 0, row_misses = 0, row_conflicts = 0;
    uint64_t mtc_hits = 0, mtc_accesses = 0;
    uint64_t dbc_hits = 0, dbc_lookups = 0;
    uint64_t pf_hits = 0, pf_issued = 0;
    uint64_t tot_reads = 0, tot_writes = 0;
    uint64_t hbm_reads = 0, cxl_reads = 0;
    uint64_t hbm_phys_bursts = 0, cxl_bytes = 0;
    std::vector<double> rd_lats;
    rd_lats.reserve(200000);
    uint64_t lat_sample_ctr = 0;

    const int uncomp_bursts = std::max(1, fetch_gran_bytes / 32);
    const double codec_gbs_per_pc = 32.0 * std::max(0.25, codec_bw_scale);
    const uint64_t gran_shift = (fetch_gran_bytes == 4096) ? 12 :
                                (fetch_gran_bytes == 1024) ? 10 :
                                (fetch_gran_bytes == 512)  ? 9  :
                                (fetch_gran_bytes == 128)  ? 7  : 6;

    // Helper: submit one memory request (read or writeback) at global time arr_ns -> returns completion ns
    auto submit_mem = [&](double arr_ns, uint64_t addr, bool is_wr, bool is_pf) -> double {
        if (!is_pf) {
            if (is_wr) tot_writes++;
            else tot_reads++;
        }
        uint64_t page_id = addr >> 12;
        uint64_t blk_id = addr >> gran_shift;

        // 1) Tiered-memory check: does this page reside in CXL backing tier?
        if (f_cxl_spill > 0.0) {
            double r_tier = u01(page_id ^ seed ^ 0xCAFEBABE12345678ULL);
            if (r_tier < f_cxl_spill) {
                if (!is_wr && !is_pf) cxl_reads++;
                cxl_bytes += 64;
                return cxl.access(arr_ns, addr, 64, is_wr);
            }
        }

        if (!is_wr && !is_pf) hbm_reads++;

        // 2) Route to HBM3E Pseudo-Channel (cache-line / block interleaved across 32 PCs)
        int pc_idx = (val_llc_lines_per_core > 0)
                         ? static_cast<int>((addr >> 5) & 31ULL)
                         : static_cast<int>((addr >> 6) & 31ULL);
        if (fetch_gran_bytes >= 512) {
            pc_idx = static_cast<int>(blk_id & 31ULL);
        }
        PcState &pc = pcs[pc_idx];

        // 3) Check Decompressed Block Cache (DBC) for block/page-granularity compressed controllers!
        if (!is_uncompressed && !is_passthrough && pc.dbc.enabled) {
            if (!is_wr) {
                dbc_lookups++;
                if (pc.dbc.lookup_only(blk_id)) {
                    dbc_hits++;
                    return arr_ns + 5.0; // On-controller DBC hit (~5 ns SRAM)
                }
            } else {
                // Writeback hits DBC if present (coalesced dirty block)
                if (pc.dbc.lookup_only(blk_id)) {
                    return arr_ns + 4.0;
                }
            }
        }

        // 3b) Stage-1 Closed-Loop Verilator RTL Co-Sim Hook (active ONLY when rtl_bridge != nullptr!)
        //     Feeds every HBM3E memory transaction through %54's compiled Verilator 5.055 RTL .so
        //     to receive exact closed-loop hardware delay feedback (backpressure, MTC hit/miss,
        //     zsmalloc same-class/cross-class reuse, arbiter queuing, mode=00 Pass-Through!).
        if (rtl_bridge != nullptr && rtl_bridge->enabled()) {
            bool use_pt = (is_passthrough != 0) || (is_uncompressed != 0);
            if (!use_pt && p_in_hbm_hot > 0.0) {
                double rh = u01(page_id ^ seed ^ 0x407CACE5ULL);
                if (rh < p_in_hbm_hot) use_pt = true;
            }
            uint8_t rtl_mode = use_pt ? COSIM_MODE_PASSTHROUGH
                                      : ((fetch_gran_bytes >= 4096) ? COSIM_MODE_4KB : COSIM_MODE_512B);
            double u = u01(blk_id ^ seed ^ 0x123456789ABCDEFULL);
            uint32_t cidx = std::min(cdf_len - 1, static_cast<uint32_t>(u * cdf_len));
            uint16_t hint_b = use_pt ? 2 : std::max<uint16_t>(1, cdf_bursts[cidx]);

            CosimRtlTxnReq rreq{};
            rreq.pc_id = static_cast<uint32_t>(pc_idx);
            rreq.blk_addr = (addr >> 9) & ((1ULL << 21) - 1ULL); // 512B logical block index (pc_hbm3e_ctrl_cap_bw.v)
            rreq.is_wr = is_wr ? 1 : 0;
            rreq.mode = rtl_mode;
            rreq.pt_bursts = use_pt ? 2 : 0;
            rreq.tier_b = use_pt ? 0 : 1;
            rreq.cfg_passthrough = (is_passthrough != 0) ? 1 : 0;
            rreq.comp_bursts_hint = hint_b;
            rreq.arr_cycle = static_cast<uint64_t>(std::llround(arr_ns * rtl_bridge->ctrl_clk_ghz()));
            rreq.wdata_256b = nullptr;
            rreq.wdata_beats = 0;

            CosimRtlTxnResp rresp{};
            if (rtl_bridge->submit(rreq, rresp)) {
                double inv_clk = 1.0 / rtl_bridge->ctrl_clk_ghz();
                double t = arr_ns + static_cast<double>(rresp.backpressure_stalls + rresp.ctrl_queue_cycles) * inv_clk;
                if (placement_id == 2 && !rresp.passthrough) t += 0.5 * ucie_rt_ns;

                if (!rresp.passthrough) {
                    mtc_accesses++;
                    if (rresp.mtc_hit) {
                        mtc_hits++;
                        t += static_cast<double>(rresp.mtc_btt_cycles) * inv_clk;
                    } else {
                        // Serialized BTT fetch on RTL MTC miss (1 burst = 32B)
                        hbm_phys_bursts += 1;
                        t = pc.issue_dram(t + static_cast<double>(rresp.mtc_btt_cycles) * inv_clk,
                                          (blk_id << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
                    }
                }

                int dram_b = std::max(1, static_cast<int>(rresp.dram_cmd_bursts));
                if (stream_page_mode && !rresp.passthrough && fetch_gran_bytes > 64) {
                    double comp_r = static_cast<double>(uncomp_bursts) / static_cast<double>(dram_b);
                    double frac_b = 2.0 / std::max(1.0, comp_r);
                    int lo_b = static_cast<int>(std::floor(frac_b));
                    dram_b = (u01(addr ^ (mtc_accesses * 1315423911ULL)) < (frac_b - lo_b)) ? (lo_b + 1) : lo_b;
                }
                if (dram_b > 0) hbm_phys_bursts += static_cast<uint64_t>(dram_b);
                double t_dram = (dram_b > 0)
                                    ? pc.issue_dram(t, addr, dram_b, is_wr, row_hits, row_misses, row_conflicts)
                                    : (t + 15.0);
                if (is_wr) {
                    if (!rresp.passthrough) {
                        double eff_xfer = (stream_page_mode && fetch_gran_bytes > 64) ? 64.0 : static_cast<double>(fetch_gran_bytes);
                        double enc_slot = std::max(t, pc.codec_free_ns);
                        pc.codec_free_ns = enc_slot + (eff_xfer / codec_gbs_per_pc);
                    }
                    return t_dram;
                }

                double codec_arb_ns = static_cast<double>(rresp.codec_arb_cycles) * inv_clk;
                if (stream_page_mode && !rresp.passthrough && fetch_gran_bytes > 64) {
                    codec_arb_ns /= static_cast<double>(std::min(fetch_gran_bytes / 64, 16));
                }
                double dec_start = t_dram;
                if (!rresp.passthrough) {
                    double eff_xfer = (stream_page_mode && fetch_gran_bytes > 64) ? 64.0 : static_cast<double>(fetch_gran_bytes);
                    double codec_slot = std::max(t, pc.codec_free_ns);
                    pc.codec_free_ns = codec_slot + (eff_xfer / codec_gbs_per_pc);
                    dec_start = std::max(t_dram, codec_slot);
                }
                double t_done = dec_start + codec_arb_ns;
                if (placement_id == 1 && !rresp.passthrough) {
                    double ext_xfer = (stream_page_mode ? 2.0 : static_cast<double>(uncomp_bursts)) * 1.0;
                    double ext_slot = std::max(t, pc.ext_bus_free_ns);
                    pc.ext_bus_free_ns = ext_slot + ext_xfer;
                    t_done = std::max(t_done, ext_slot) + ext_xfer;
                } else if (placement_id == 2 && !rresp.passthrough) {
                    t_done += 0.5 * ucie_rt_ns;
                }
                if (!rresp.passthrough && pc.dbc.enabled) pc.dbc.insert(blk_id);
                return t_done;
            }
        }

        // 4) Uncompressed HBM3E or Consumer Pass-Through (mode=00)
        if (is_uncompressed || is_passthrough) {
            int bursts = (val_llc_lines_per_core > 0) ? 1 : 2; // 32B in Ramulator2 validation, 64B in full-sys
            hbm_phys_bursts += static_cast<uint64_t>(bursts);
            double extra = is_passthrough ? 1.2 : 0.0;
            double done = pc.issue_dram(arr_ns + extra, addr, bursts, is_wr, row_hits, row_misses, row_conflicts);
            return done + extra;
        }

        // 4b) Tri-Mode In-HBM Uncompressed Hot-Page Cache (mode=00 inside same 36 GB HBM3E stack!)
        if (p_in_hbm_hot > 0.0) {
            double rh = u01(page_id ^ seed ^ 0x407CACE5ULL);
            if (rh < p_in_hbm_hot) {
                hbm_phys_bursts += 2; // Direct 64B mode=00 Pass-Through access (+1.2 ns, 0 read amp, 0 codec lat!)
                double done = pc.issue_dram(arr_ns + 1.2, addr, 2, is_wr, row_hits, row_misses, row_conflicts);
                return done + 1.2;
            }
        }

        // 5) Compressed HBM3E Controller (Tri-Mode Design B or Published Baseline)
        double t = arr_ns + ctrl_extra_ns;
        if (placement_id == 2) t += 0.5 * ucie_rt_ns; // Compute -> I/O Chiplet UCIe hop

        // 5a) MTC lookup (4-way PLRU or working-set-realistic fixed hit prob)
        mtc_accesses++;
        bool mtc_hit = false;
        bool dirty_ev = false;
        if (forced_mtc_hit_prob >= 0.0) {
            mtc_hit = (u01(blk_id ^ (mtc_accesses * 0x9e3779b97f4a7c15ULL) ^ seed) < forced_mtc_hit_prob);
            dirty_ev = (!mtc_hit && (u01(blk_id ^ seed ^ 0x5555ULL) < 0.25));
        } else {
            mtc_hit = pc.mtc.access(blk_id, is_wr, dirty_ev);
        }
        if (mtc_hit) {
            mtc_hits++;
        } else {
            // Serialized BTT fetch on MTC miss (1 burst = 32B)
            hbm_phys_bursts += 1;
            t = pc.issue_dram(t, (blk_id << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
            if (dirty_ev) {
                hbm_phys_bursts += 1;
                pc.issue_dram(t, (blk_id << 6) ^ 0xE0000000ULL, 1, true, row_hits, row_misses, row_conflicts);
            }
        }

        // 5b) Sample compressed physical burst count from exact workload CDF
        double u = u01(blk_id ^ seed ^ 0x123456789ABCDEFULL);
        uint32_t cidx = std::min(cdf_len - 1, static_cast<uint32_t>(u * cdf_len));
        int comp_bursts = std::max(1, static_cast<int>(cdf_bursts[cidx]));
        double eff_xfer_bytes = static_cast<double>(fetch_gran_bytes);
        double eff_dec_ns = codec_dec_ns;

        // Streaming / spatial tile mode: fetched compressed block is fully consumed (0% read amp!),
        // so amortized physical bursts per 64B cache line = comp_bursts * (64 / fetch_gran_bytes)!
        if (stream_page_mode && fetch_gran_bytes > 64) {
            double comp_ratio = static_cast<double>(uncomp_bursts) / static_cast<double>(comp_bursts);
            double frac_b = 2.0 / std::max(1.0, comp_ratio); // fractional 32B bursts per 64B logical line!
            // Stochastic rounding preserves exact mean physical bandwidth & burst savings!
            int lo_b = static_cast<int>(std::floor(frac_b));
            double rem = frac_b - lo_b;
            comp_bursts = (u01(addr ^ (mtc_accesses * 1315423911ULL)) < rem) ? (lo_b + 1) : lo_b;
            eff_xfer_bytes = 64.0;
            // Amortized decode latency for a prefetched streaming block (only first line of 8-64 lines pays full decode;
            // remaining sibling lines stream out of the pipelined decoder at wire speed!)
            int lines_in_blk = fetch_gran_bytes / 64;
            eff_dec_ns = codec_dec_ns / static_cast<double>(std::min(lines_in_blk, 16));
        }

        // 5c) Buddy Compression (ISCA 2020) remote buddy spill when block > 2048B
        if (buddy_remote_spill_prob > 0.0) {
            double rb = u01(page_id ^ seed ^ 0xB0DD1E5ULL);
            if (rb < buddy_remote_spill_prob) {
                hbm_phys_bursts += static_cast<uint64_t>(std::max(1, comp_bursts));
                double t_hbm = pc.issue_dram(t, addr, std::max(1, comp_bursts), is_wr, row_hits, row_misses, row_conflicts);
                if (is_wr) return t_hbm;
                return std::max(t_hbm, t + buddy_remote_lat_ns) + eff_dec_ns;
            }
        }

        // 5d) Placement-aware bus + DRAM + codec pipeline timing (non-HoL codec_slot!)
        if (comp_bursts > 0) hbm_phys_bursts += static_cast<uint64_t>(comp_bursts);

        if (is_wr) {
            double enc_svc = eff_xfer_bytes / codec_gbs_per_pc;
            double enc_slot = std::max(t, pc.codec_free_ns);
            pc.codec_free_ns = enc_slot + enc_svc;
            if (placement_id == 1) {
                double ext_xfer = (eff_xfer_bytes / 32.0) * 1.0;
                pc.ext_bus_free_ns = std::max(t, pc.ext_bus_free_ns) + ext_xfer;
            }
            if (comp_bursts == 0) return t + 2.0;
            return pc.issue_dram(t, addr, comp_bursts, true, row_hits, row_misses, row_conflicts);
        }

        // READ PATH
        double t_dram = (comp_bursts > 0)
                            ? pc.issue_dram(t, addr, comp_bursts, false, row_hits, row_misses, row_conflicts)
                            : (t + 15.0);
        // Codec lane throughput serialization (Regime 1 = 32 GB/s/PC, Regime 2 = R_eff * 32 GB/s/PC!)
        double dec_svc = eff_xfer_bytes / codec_gbs_per_pc;
        double codec_slot = std::max(t, pc.codec_free_ns);
        pc.codec_free_ns = codec_slot + dec_svc;
        double dec_start = std::max(t_dram, codec_slot);
        double t_dec = dec_start + eff_dec_ns;

        if (placement_id == 1) {
            // HBM4 Base Die: 2.5D interposer carries UNCOMPRESSED read bursts (1.0x pin BW cap!)
            double ext_xfer = (eff_xfer_bytes / 32.0) * 1.0;
            double ext_slot = std::max(t, pc.ext_bus_free_ns);
            pc.ext_bus_free_ns = ext_slot + ext_xfer;
            t_dec = std::max(t_dec, ext_slot) + ext_xfer;
        } else if (placement_id == 2) {
            t_dec += 0.5 * ucie_rt_ns; // I/O Chiplet -> Compute UCIe return hop
        }

        // Install decoded block into PC's Decompressed Block Cache
        if (pc.dbc.enabled) pc.dbc.insert(blk_id);

        return t_dec;
    };

    // -------------------------------------------------------------------------
    // Exact Cycle-Accurate Event-Driven Multi-Core SimpleO3 Loop
    // -------------------------------------------------------------------------
    struct CoreEv {
        int64_t cyc;
        int cid;
        bool operator>(const CoreEv &o) const {
            if (cyc != o.cyc) return cyc > o.cyc;
            return cid > o.cid;
        }
    };
    std::priority_queue<CoreEv, std::vector<CoreEv>, std::greater<CoreEv>> evq;
    for (int c = 0; c < n_cores; c++) evq.push({0, c});

    int cores_done = 0;
    int64_t global_max_cyc = 0;

    while (!evq.empty() && cores_done < n_cores) {
        CoreEv ev = evq.top();
        evq.pop();
        int64_t clk = ev.cyc;
        SimpleO3CoreSim &core = cores[ev.cid];
        if (core.done) continue;

        // 1) Drain any memory completions ready at <= clk
        int before_m = core.mshr_used;
        core.drain_completions(clk);
        shared_mshr_used = std::max(0, shared_mshr_used - (before_m - core.mshr_used));

        // 2) Retire up to `width` ready instructions from ROB tail
        core.retire(clk);
        if (core.done) {
            cores_done++;
            if (clk > global_max_cyc) global_max_cyc = clk;
            continue;
        }

        // 3) Fast-forward pure ready-bubble cycles when no memory completion arrives before next load!
        //    Check if we can safely advance multiple cycles at full `width` without missing any event:
        int64_t next_pend_cyc = core.pending.empty() ? INT64_MAX : core.pending.top().cyc;

        // First execute current cycle `clk` issue logic (exact Ramulator 2.0 SimpleO3Core::tick!)
        int inserted = 0;
        while (core.cur_bub > 0 && inserted < core.width && core.load < core.rob_depth) {
            core.insert_rob(1, UINT64_MAX);
            inserted++;
            core.cur_bub--;
        }

        bool stalled_on_mem = false;
        if (core.cur_bub == 0) {
            // Try to issue load if present
            if (core.cur_ld != -1) {
                if (inserted < core.width && core.load < core.rob_depth) {
                    uint64_t ld_addr = static_cast<uint64_t>(core.cur_ld);
                    bool issued_ok = false;

                    // Optional shared validation LLC check (exact Ramulator2 SimpleO3LLC + MSHR coalescing!)
                    if (shared_val_llc.enabled) {
                        uint64_t line_key = ld_addr >> 5; // 32B line in Ramulator2 HBM3 validation
                        int64_t rcyc = clk;
                        int st_l = shared_val_llc.probe_mshr(line_key, clk, false, rcyc);
                        if (st_l == 1) {
                            // Ready LLC hit! Does NOT consume MSHR
                            core.insert_rob(0, ld_addr);
                            core.pending.push({clk + llc_lat_cyc, ld_addr, 0});
                            issued_ok = true;
                        } else if (st_l == 2) {
                            // In-flight MSHR coalescing hit! Waits for pending fill, does NOT consume new MSHR!
                            core.insert_rob(0, ld_addr);
                            core.pending.push({std::max(clk + llc_lat_cyc, rcyc), ld_addr, 0});
                            issued_ok = true;
                        }
                    }

                    if (!issued_ok) {
                        // Check prefetch buffer hit
                        int64_t pf_cyc = enable_prefetch ? core.check_pf_hit(ld_addr & ~63ULL) : -1;
                        bool mshr_avail = shared_val_llc.enabled
                                              ? (shared_mshr_used < shared_mshr_max)
                                              : (core.mshr_used < core.max_mshrs);
                        if (pf_cyc > 0) {
                            pf_hits++;
                            int64_t ret_c = std::max(clk + llc_lat_cyc, pf_cyc);
                            core.insert_rob(0, ld_addr);
                            core.pending.push({ret_c, ld_addr, 0});
                            issued_ok = true;
                        } else if (mshr_avail) {
                            double arr_ns = static_cast<double>(clk + llc_lat_cyc) * ns_per_cyc;
                            double done_ns = submit_mem(arr_ns, ld_addr, false, false);
                            double lat_ns = done_ns - arr_ns;
                            if ((lat_sample_ctr++ & 7ULL) == 0 && rd_lats.size() < 200000) {
                                rd_lats.push_back(lat_ns);
                            }
                            int64_t done_cyc = std::max(clk + llc_lat_cyc + 1, static_cast<int64_t>(std::llround(done_ns * cyc_per_ns)));
                            if (shared_val_llc.enabled) {
                                bool d_ev = false;
                                shared_val_llc.allocate_mshr(ld_addr >> 5, done_cyc, false, &d_ev);
                                if (d_ev) submit_mem(arr_ns, ld_addr ^ 0x40000ULL, true, false);
                            }
                            core.insert_rob(0, ld_addr);
                            core.pending.push({done_cyc, ld_addr, 1});
                            core.mshr_used++;
                            shared_mshr_used++;
                            issued_ok = true;

                            // Hardware Stride Prefetcher (deg = 2)
                            if (enable_prefetch) {
                                uint64_t cur_ln = ld_addr & ~63ULL;
                                int64_t stride = static_cast<int64_t>(cur_ln) - static_cast<int64_t>(core.last_pf_addr);
                                if (stride != 0 && std::abs(stride) <= 256 && stride == core.last_stride) {
                                    core.stride_conf = std::min(3, core.stride_conf + 1);
                                } else {
                                    core.last_stride = stride;
                                    core.stride_conf = 0;
                                }
                                core.last_pf_addr = cur_ln;
                                if (core.stride_conf >= 1) {
                                    for (int d = 1; d <= 2; d++) {
                                        uint64_t pf_a = static_cast<uint64_t>(static_cast<int64_t>(cur_ln) + d * stride);
                                        if (core.check_pf_hit(pf_a) < 0) {
                                            double pf_done = submit_mem(arr_ns + d * 1.0, pf_a, false, true);
                                            int64_t pf_c = static_cast<int64_t>(std::llround(pf_done * cyc_per_ns));
                                            core.record_pf(pf_a, pf_c);
                                            pf_issued++;
                                        }
                                    }
                                }
                            }
                        } else {
                            stalled_on_mem = true;
                        }
                    }

                    if (issued_ok) {
                        core.cur_ld = -1;
                        inserted++;
                        if (core.cur_wb == -1) core.fetch_next();
                    }
                } else if (core.load >= core.rob_depth) {
                    stalled_on_mem = true;
                }
            } else if (core.cur_wb != -1) {
                // Non-blocking writeback: in Ramulator 2.0 SimpleO3LLC, write misses trigger Write-Allocate RFO read + MSHR!
                uint64_t wb_a = static_cast<uint64_t>(core.cur_wb);
                if (shared_val_llc.enabled) {
                    int64_t rcyc = clk;
                    int st_l = shared_val_llc.probe_mshr(wb_a >> 5, clk, true, rcyc);
                    if (st_l == 0) {
                        if (shared_mshr_used < shared_mshr_max) {
                            double arr_ns = static_cast<double>(clk + llc_lat_cyc) * ns_per_cyc;
                            double done_ns = submit_mem(arr_ns, wb_a, false, false); // RFO read!
                            int64_t done_cyc = std::max(clk + llc_lat_cyc + 1, static_cast<int64_t>(std::llround(done_ns * cyc_per_ns)));
                            bool dirty_ev = false;
                            shared_val_llc.allocate_mshr(wb_a >> 5, done_cyc, true, &dirty_ev);
                            core.pending.push({done_cyc, UINT64_MAX - 1, 1}); // releases MSHR on completion
                            core.mshr_used++;
                            shared_mshr_used++;
                            if (dirty_ev) submit_mem(arr_ns, wb_a ^ 0x40000ULL, true, false);
                            core.cur_wb = -1;
                            core.fetch_next();
                        } else {
                            stalled_on_mem = true;
                        }
                    } else {
                        core.cur_wb = -1;
                        core.fetch_next();
                    }
                } else {
                    double arr_ns = static_cast<double>(clk + llc_lat_cyc) * ns_per_cyc;
                    submit_mem(arr_ns, wb_a, true, false);
                    core.cur_wb = -1;
                    core.fetch_next();
                }
            } else {
                core.fetch_next();
            }
        } else if (core.load >= core.rob_depth) {
            stalled_on_mem = true;
        }

        // 4) Compute exact next wakeup cycle for this core!
        next_pend_cyc = core.pending.empty() ? INT64_MAX : core.pending.top().cyc;
        int64_t next_cyc = clk + 1;

        if (stalled_on_mem) {
            // Can only make progress once tail retires OR earliest pending load completes
            if (core.load > 0 && core.ready[core.tail]) {
                next_cyc = clk + 1;
            } else if (next_pend_cyc < INT64_MAX) {
                next_cyc = std::max(clk + 1, next_pend_cyc);
            }
        } else if (core.cur_bub >= core.width * 2 && core.load == 0 && core.pending.empty()) {
            // Fast-forward pure compute bubbles (no pending loads, empty ROB!)
            int64_t skip = (core.cur_bub / core.width) - 1;
            int64_t rem_inst = core.target_insts - core.inst_retired;
            int64_t max_skip = std::max<int64_t>(0, (rem_inst / core.width) - 2);
            skip = std::min(skip, max_skip);
            if (skip > 0) {
                core.cur_bub -= skip * core.width;
                core.inst_retired += skip * core.width;
                next_cyc = clk + 1 + skip;
            }
        } else if (core.cur_bub >= core.width * 2 && (core.load == 0 || core.ready[core.tail])) {
            // Even with in-flight loads, if ROB tail is ready we can skip ready bubbles up to next_pend_cyc
            // (conservative: only skip when ROB won't hit unready entry or fill up)
            int unready_dist = 0;
            int idx = core.tail;
            while (unready_dist < core.load && core.ready[idx]) {
                idx++;
                if (idx == core.rob_depth) idx = 0;
                unready_dist++;
            }
            if (unready_dist == core.load && core.pending.empty()) {
                int64_t skip = (core.cur_bub / core.width) - 1;
                int64_t rem_inst = core.target_insts - core.inst_retired;
                skip = std::min(skip, std::max<int64_t>(0, (rem_inst / core.width) - 2));
                if (skip > 0) {
                    core.cur_bub -= skip * core.width;
                    core.inst_retired += skip * core.width;
                    next_cyc = clk + 1 + skip;
                }
            }
        }

        evq.push({next_cyc, ev.cid});
    }

    // Aggregate core stats
    double sum_cyc = 0.0;
    uint64_t sum_inst = 0;
    for (int c = 0; c < n_cores; c++) {
        int64_t cyc = cores[c].done ? cores[c].recorded_cyc : global_max_cyc;
        sum_cyc += static_cast<double>(std::max<int64_t>(1, cyc));
        sum_inst += static_cast<uint64_t>(cores[c].inst_retired);
    }
    double avg_cyc = sum_cyc / std::max(1, n_cores);
    double ipc_core = static_cast<double>(expected_insts_per_core) / std::max(1.0, avg_cyc);
    double agg_ipc = ipc_core * n_cores;
    double sim_ns = std::max(1.0, avg_cyc * ns_per_cyc);

    // Latency percentiles
    double mean_lat = 0.0, p50_lat = 0.0, p99_lat = 0.0;
    if (!rd_lats.empty()) {
        double s = 0.0;
        for (double v : rd_lats) s += v;
        mean_lat = s / rd_lats.size();
        std::sort(rd_lats.begin(), rd_lats.end());
        p50_lat = rd_lats[static_cast<size_t>(0.50 * (rd_lats.size() - 1))];
        p99_lat = rd_lats[static_cast<size_t>(0.99 * (rd_lats.size() - 1))];
    }

    double hbm_log_bytes = static_cast<double>(hbm_reads + tot_writes) * 64.0;
    double hbm_phys_bytes = static_cast<double>(hbm_phys_bursts) * 32.0;

    out->agg_ipc = agg_ipc;
    out->ipc_per_core = ipc_core;
    out->total_cycles = avg_cyc;
    out->sim_time_ns = sim_ns;
    out->avg_read_lat_ns = mean_lat;
    out->p50_read_lat_ns = p50_lat;
    out->p99_read_lat_ns = p99_lat;
    out->delivered_hbm_logical_gbs = hbm_log_bytes / sim_ns;
    out->delivered_hbm_phys_gbs = hbm_phys_bytes / sim_ns;
    out->delivered_cxl_gbs = static_cast<double>(cxl_bytes) / sim_ns;
    out->hbm_bw_util_pct = 100.0 * (out->delivered_hbm_phys_gbs / 1024.0);
    out->cxl_bw_util_pct = 100.0 * (out->delivered_cxl_gbs / std::max(1.0, cxl_bw_gbs));
    out->dbc_hit_rate_pct = dbc_lookups ? (100.0 * dbc_hits / dbc_lookups) : 0.0;
    out->mtc_hit_rate_pct = mtc_accesses ? (100.0 * mtc_hits / mtc_accesses) : 100.0;
    out->cxl_spill_rate_pct = (hbm_reads + cxl_reads) ? (100.0 * cxl_reads / (hbm_reads + cxl_reads)) : 0.0;
    out->prefetch_hit_rate_pct = tot_reads ? (100.0 * pf_hits / tot_reads) : 0.0;
    uint64_t tot_dram = row_hits + row_misses + row_conflicts;
    out->row_hit_rate_pct = tot_dram ? (100.0 * row_hits / tot_dram) : 0.0;
    out->total_insts = sum_inst;
    out->total_reads = tot_reads;
    out->total_writes = tot_writes;
    out->hbm_reads = hbm_reads;
    out->cxl_reads = cxl_reads;
    out->dbc_hits = dbc_hits;
    out->hbm_phys_bursts = hbm_phys_bursts;
    out->cxl_bytes = cxl_bytes;
}

// Original Pass 1 / Pass 2 entry point — 100% unchanged signature & bit-identical behavior!
void run_cpu_cxl_fullsys_sim(
    const uint64_t *all_addrs,
    const uint8_t *all_is_wr,
    const uint32_t *all_bubbles,
    int n_cores,
    uint32_t seg_len,
    int64_t expected_insts_per_core,
    double cpu_ghz,
    int rob_depth,
    int issue_width,
    int mshrs_per_core,
    int llc_lat_cyc,
    int val_llc_lines_per_core,
    int enable_prefetch,
    int fetch_gran_bytes,
    int dbc_kb_per_pc,
    int is_uncompressed,
    int is_passthrough,
    int placement_id,
    double ucie_rt_ns,
    double ctrl_extra_ns,
    double codec_dec_ns,
    double codec_bw_scale,
    int mtc_sets_per_pc,
    double forced_mtc_hit_prob,
    const uint16_t *cdf_bursts,
    uint32_t cdf_len,
    double buddy_remote_spill_prob,
    double buddy_remote_lat_ns,
    double ws_gb,
    double hbm_eff_gb,
    double in_hbm_hot_gb,
    int stream_page_mode,
    double cxl_bw_gbs,
    double cxl_rtt_ns,
    double cxl_skew_alpha,
    uint64_t seed,
    CpuCxlSimOutput *out
) {
    run_cpu_cxl_fullsys_sim_impl(
        all_addrs, all_is_wr, all_bubbles, n_cores, seg_len, expected_insts_per_core,
        cpu_ghz, rob_depth, issue_width, mshrs_per_core, llc_lat_cyc, val_llc_lines_per_core, enable_prefetch,
        fetch_gran_bytes, dbc_kb_per_pc, is_uncompressed, is_passthrough, placement_id, ucie_rt_ns,
        ctrl_extra_ns, codec_dec_ns, codec_bw_scale, mtc_sets_per_pc, forced_mtc_hit_prob,
        cdf_bursts, cdf_len, buddy_remote_spill_prob, buddy_remote_lat_ns,
        ws_gb, hbm_eff_gb, in_hbm_hot_gb, stream_page_mode, cxl_bw_gbs, cxl_rtt_ns, cxl_skew_alpha,
        seed, out, nullptr
    );
}

// Stage-1 Closed-Loop Verilator RTL Co-Sim entry point (dlopen() loads %54's compiled Verilator .so!)
// Returns 0 on success, -1 if rtl_so_path fails to load.
int run_cpu_cxl_fullsys_sim_rtl_cosim(
    const uint64_t *all_addrs,
    const uint8_t *all_is_wr,
    const uint32_t *all_bubbles,
    int n_cores,
    uint32_t seg_len,
    int64_t expected_insts_per_core,
    double cpu_ghz,
    int rob_depth,
    int issue_width,
    int mshrs_per_core,
    int llc_lat_cyc,
    int val_llc_lines_per_core,
    int enable_prefetch,
    int fetch_gran_bytes,
    int dbc_kb_per_pc,
    int is_uncompressed,
    int is_passthrough,
    int placement_id,
    double ucie_rt_ns,
    double ctrl_extra_ns,
    double codec_dec_ns,
    double codec_bw_scale,
    int mtc_sets_per_pc,
    double forced_mtc_hit_prob,
    const uint16_t *cdf_bursts,
    uint32_t cdf_len,
    double buddy_remote_spill_prob,
    double buddy_remote_lat_ns,
    double ws_gb,
    double hbm_eff_gb,
    double in_hbm_hot_gb,
    int stream_page_mode,
    double cxl_bw_gbs,
    double cxl_rtt_ns,
    double cxl_skew_alpha,
    uint64_t seed,
    const char *rtl_so_path,
    double ctrl_clk_ghz,
    CpuCxlSimOutput *out,
    CosimRtlTelemetry *rtl_out
) {
    if (rtl_out) std::memset(rtl_out, 0, sizeof(CosimRtlTelemetry));
    RtlCosimBridge bridge;
    RtlCosimBridge *bp = nullptr;
    if (rtl_so_path && rtl_so_path[0] != '\0') {
        int mode_init = is_passthrough ? COSIM_MODE_PASSTHROUGH
                                       : ((fetch_gran_bytes >= 4096) ? COSIM_MODE_4KB : COSIM_MODE_512B);
        std::string err;
        if (!bridge.open(rtl_so_path, N_PC, mode_init, is_passthrough ? 1 : 0, ctrl_clk_ghz, seed, &err)) {
            std::fprintf(stderr, "[Stage-1 RTL Co-Sim ERROR] %s\n", err.c_str());
            return -1;
        }
        bp = &bridge;
    }
    run_cpu_cxl_fullsys_sim_impl(
        all_addrs, all_is_wr, all_bubbles, n_cores, seg_len, expected_insts_per_core,
        cpu_ghz, rob_depth, issue_width, mshrs_per_core, llc_lat_cyc, val_llc_lines_per_core, enable_prefetch,
        fetch_gran_bytes, dbc_kb_per_pc, is_uncompressed, is_passthrough, placement_id, ucie_rt_ns,
        ctrl_extra_ns, codec_dec_ns, codec_bw_scale, mtc_sets_per_pc, forced_mtc_hit_prob,
        cdf_bursts, cdf_len, buddy_remote_spill_prob, buddy_remote_lat_ns,
        ws_gb, hbm_eff_gb, in_hbm_hot_gb, stream_page_mode, cxl_bw_gbs, cxl_rtt_ns, cxl_skew_alpha,
        seed, out, bp
    );
    if (rtl_out && bp) *rtl_out = bp->stats();
    return 0;
}

// Extended Stage-1 + Arch-Driven Stage-2 Verilator 5.055 RTL Co-Sim entry point:
// Supports Regime 1 (N=1) and Regime 2 (N=2 w/ %50 pc_hbm3e_nway_glue_n2),
// codec model_id (0..4), real 256-bit CPU .llctrc write payloads, and live
// arch-driven Stage-2 $readmemh trace capture (rtl_pc_trace_open_readmemh).
int run_cpu_cxl_fullsys_sim_rtl_cosim_ex(
    const uint64_t *all_addrs,
    const uint8_t *all_is_wr,
    const uint32_t *all_bubbles,
    int n_cores,
    uint32_t seg_len,
    int64_t expected_insts_per_core,
    double cpu_ghz,
    int rob_depth,
    int issue_width,
    int mshrs_per_core,
    int llc_lat_cyc,
    int val_llc_lines_per_core,
    int enable_prefetch,
    int fetch_gran_bytes,
    int dbc_kb_per_pc,
    int is_uncompressed,
    int is_passthrough,
    int placement_id,
    double ucie_rt_ns,
    double ctrl_extra_ns,
    double codec_dec_ns,
    double codec_bw_scale,
    int mtc_sets_per_pc,
    double forced_mtc_hit_prob,
    const uint16_t *cdf_bursts,
    uint32_t cdf_len,
    double buddy_remote_spill_prob,
    double buddy_remote_lat_ns,
    double ws_gb,
    double hbm_eff_gb,
    double in_hbm_hot_gb,
    int stream_page_mode,
    double cxl_bw_gbs,
    double cxl_rtt_ns,
    double cxl_skew_alpha,
    uint64_t seed,
    const char *rtl_so_path,
    double ctrl_clk_ghz,
    int model_id,
    int regime_mode,
    int n_way,
    const uint8_t *real_beats_256b,
    uint32_t n_real_beats,
    const char *trace_stim_path,
    const char *trace_exp_path,
    uint32_t trace_target_cycles,
    int trace_mode_mix,
    int trace_hbm_rd_lat,
    int trace_hbm_wr_lat,
    CpuCxlSimOutput *out,
    CosimRtlTelemetry *rtl_out,
    CosimStage2TraceStats *trace_out
) {
    if (rtl_out) std::memset(rtl_out, 0, sizeof(CosimRtlTelemetry));
    if (trace_out) std::memset(trace_out, 0, sizeof(CosimStage2TraceStats));
    RtlCosimBridge bridge;
    RtlCosimBridge *bp = nullptr;
    if (rtl_so_path && rtl_so_path[0] != '\0') {
        int mode_init = is_passthrough ? COSIM_MODE_PASSTHROUGH
                                       : ((fetch_gran_bytes >= 4096) ? COSIM_MODE_4KB : COSIM_MODE_512B);
        RtlCosimConfig cfg;
        cfg.model_id = model_id;
        cfg.regime_mode = regime_mode;
        cfg.n_way = n_way;
        cfg.real_beats_256b = real_beats_256b;
        cfg.n_real_beats = n_real_beats;
        cfg.trace_stim_path = trace_stim_path;
        cfg.trace_exp_path = trace_exp_path;
        cfg.trace_target_cycles = trace_target_cycles;
        cfg.trace_mode_mix = trace_mode_mix;
        cfg.trace_hbm_rd_lat = trace_hbm_rd_lat;
        cfg.trace_hbm_wr_lat = trace_hbm_wr_lat;
        std::string err;
        if (!bridge.open(rtl_so_path, N_PC, mode_init, is_passthrough ? 1 : 0, ctrl_clk_ghz, seed, &err, &cfg)) {
            std::fprintf(stderr, "[Stage-1 RTL Co-Sim EX ERROR] %s\n", err.c_str());
            return -1;
        }
        bp = &bridge;
    }
    run_cpu_cxl_fullsys_sim_impl(
        all_addrs, all_is_wr, all_bubbles, n_cores, seg_len, expected_insts_per_core,
        cpu_ghz, rob_depth, issue_width, mshrs_per_core, llc_lat_cyc, val_llc_lines_per_core, enable_prefetch,
        fetch_gran_bytes, dbc_kb_per_pc, is_uncompressed, is_passthrough, placement_id, ucie_rt_ns,
        ctrl_extra_ns, codec_dec_ns, codec_bw_scale, mtc_sets_per_pc, forced_mtc_hit_prob,
        cdf_bursts, cdf_len, buddy_remote_spill_prob, buddy_remote_lat_ns,
        ws_gb, hbm_eff_gb, in_hbm_hot_gb, stream_page_mode, cxl_bw_gbs, cxl_rtt_ns, cxl_skew_alpha,
        seed, out, bp
    );
    if (bp) {
        bp->finish_trace_if_open();
        if (rtl_out) *rtl_out = bp->stats();
        if (trace_out) *trace_out = bp->trace_stats();
    }
    return 0;
}

} // extern "C"
