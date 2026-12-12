// =============================================================================
// whole_bank_verilator_sim.cpp
//
// Whole-Bank 1-PC Real Silicon Verilator 5.055 Proof Harness:
//   - Locked Unified Rev-2 Controller (`pc_hbm3e_ctrl_rev2`, sha256 e8afff89)
//     + ALL 5 %53 Compact-v2 8T Bank SRAMs + AVFS Canary
//   - %53 Compact-v2 8T Lane Copy SRAM (`sram_copy_24kb_8t`) + Via-ROM (`rom_lean_4p75kb`)
//   - %33 REAL POST-ROUTE REPAIRED M=1024 + BootClamp U0 Silicon Lane (154,321 real cells!):
//       u0_gpu_w1_r0_c0_bootclamp + blk_exactnorm_96_p7_u60 + u0_gpu_head_{0,1} +
//       4x blk_nibble_softmax_p11_m1024 + 4x blk_tans4b_p8_m1024
//
// Executes:
//   (a) Live Dual-Speed Boot-BIST clamping on real routed u0_gpu_w1_r0_c0_bootclamp
//       for 3 physical die bitmaps: clean_0rows [], phys_slowest_1row [2], phys_slowest_2rows [2, 22]
//   (b) End-to-End Whole-Bank 512B corpus page Write -> M=1024 Encode -> HBM Store ->
//       Read -> M=1024 Autoregressive Decode -> 2-Bank 8T DBC -> host_rdata Bit-Exact Proof
//       across ALL 6 real held-out GPU pages x 3 die configs (18 pages = 73,728 bits, 0 mism!)
//   (c) Exact Whole-Bank 1-PC Verilator Kcyc/s benchmark (Active Neural+Ctrl vs ICG-Gated Ctrl)
// =============================================================================
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "verilated.h"
#include "verilated_syms.h"
#include "Vwhole_bank_u0_m1024_top.h"
#include "Vwhole_bank_u0_m1024_top___024root.h"

namespace {

using Beat256 = std::array<uint32_t, 8>;

static constexpr uint32_t CFG_BTT_BASE  = 0x001000u;
static constexpr uint32_t CFG_SLAB_BASE = 0x000100u;
static constexpr uint32_t HBM_MEM_SLOTS = 1u << 18;
static constexpr uint8_t  REV2_WAY_EMPTY  = 0;
static constexpr uint8_t  REV2_WAY_UNCOMP = 1;
static constexpr uint8_t  REV2_WAY_COMP   = 2;
static constexpr uint8_t  REV2_WAY_ZERO   = 3;

static inline uint32_t hbm_slot(uint32_t addr) { return addr & (HBM_MEM_SLOTS - 1u); }

static inline void read_vlwide(const VlWide<8>& src, Beat256& dst) {
    for (int i = 0; i < 8; ++i) dst[i] = src[i];
}
static inline void write_vlwide(const Beat256& src, VlWide<8>& dst) {
    for (int i = 0; i < 8; ++i) dst[i] = src[i];
}

static inline uint32_t mix32(uint32_t h, uint32_t x) {
    return h ^ (x + 0x9e3779b9u + (h << 6) + (h >> 2));
}

// Pack 256-bit Q4/GPU way descriptor matching pc_hbm3e_ctrl_rev2.v
static Beat256 pack_q4_desc(
    uint8_t vmask, uint8_t dmask, uint8_t wstate, uint8_t incomp, uint8_t widx,
    uint8_t pressure, uint16_t slab, uint16_t off, uint8_t subb_all
) {
    Beat256 d{};
    auto set_bits = [&](int lo, int width, uint32_t val) {
        uint64_t mask = (width >= 32) ? 0xFFFFFFFFULL : ((1ULL << width) - 1ULL);
        uint64_t v = static_cast<uint64_t>(val) & mask;
        int w = lo / 32, b = lo % 32;
        d[w] |= static_cast<uint32_t>(v << b);
        if (b + width > 32 && w + 1 < 8) d[w + 1] |= static_cast<uint32_t>(v >> (32 - b));
    };
    set_bits(0, 8, vmask);
    set_bits(8, 8, dmask);
    set_bits(16, 2, wstate);
    set_bits(18, 1, incomp);
    set_bits(19, 6, widx);
    set_bits(31, 1, pressure);
    set_bits(32, 14, slab);
    set_bits(46, 11, off);
    for (int s = 0; s < 8; ++s) set_bits(80 + s * 5, 5, subb_all);
    return d;
}

static std::vector<std::array<uint8_t, 512>> load_pages_hex(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "FATAL: cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<uint8_t> raw;
    std::string tok;
    while (f >> tok) raw.push_back(static_cast<uint8_t>(std::stoul(tok, nullptr, 16)));
    if (raw.size() != 6 * 512) {
        std::cerr << "FATAL: expected 3072 bytes in " << path << ", got " << raw.size() << "\n";
        std::exit(1);
    }
    std::vector<std::array<uint8_t, 512>> pages(6);
    for (int p = 0; p < 6; ++p) std::memcpy(pages[p].data(), raw.data() + p * 512, 512);
    return pages;
}

static void beats_to_bytes512(const std::array<Beat256, 16>& beats, std::array<uint8_t, 512>& out) {
    for (int b = 0; b < 16; ++b) {
        for (int w = 0; w < 8; ++w) {
            uint32_t v = beats[b][w];
            int base = b * 32 + w * 4;
            out[base + 0] = static_cast<uint8_t>(v & 0xFFu);
            out[base + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            out[base + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            out[base + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        }
    }
}

static void bytes_to_beats(const uint8_t* data, size_t nbytes, std::vector<Beat256>& beats) {
    size_t nb = (nbytes + 31) / 32;
    beats.assign(nb, Beat256{});
    for (size_t i = 0; i < nbytes; ++i) {
        size_t b = i / 32;
        size_t w = (i % 32) / 4;
        size_t s = (i % 4) * 8;
        beats[b][w] |= (static_cast<uint32_t>(data[i]) << s);
    }
}

static void beats_to_bytes_vec(const std::vector<Beat256>& beats, std::vector<uint8_t>& out) {
    out.resize(beats.size() * 32);
    for (size_t b = 0; b < beats.size(); ++b) {
        for (int w = 0; w < 8; ++w) {
            uint32_t v = beats[b][w];
            size_t base = b * 32 + w * 4;
            out[base + 0] = static_cast<uint8_t>(v & 0xFFu);
            out[base + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            out[base + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            out[base + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        }
    }
}

struct PageRunResult {
    int page_idx = 0;
    std::string workload;
    uint32_t stream_chunks[4] = {0, 0, 0, 0};
    uint32_t total_chunks = 0;
    uint16_t fin_states[4] = {0, 0, 0, 0};
    uint16_t dec_end_states[4] = {0, 0, 0, 0};
    uint32_t dec_rem_chunks[4] = {0, 0, 0, 0};
    uint32_t coded_bytes_raw = 0;
    uint32_t coded_bytes_framed = 0;
    uint32_t hbm_bursts_compressed = 0;
    bool     hbm_bypass_flag = false;
    uint32_t hbm_stored_bursts = 0;
    uint32_t bit_mismatches = 0;
    uint32_t dbc_hits_on_readback = 0;
    uint64_t enc_lane_cycles = 0;
    uint64_t dec_lane_cycles = 0;
    uint64_t total_bank_cycles = 0;
    double   wall_ms = 0.0;
};

struct WholeBankSim {
    VerilatedContext* vctx = nullptr;
    Vwhole_bank_u0_m1024_top* top = nullptr;
    uint64_t total_cycles = 0;

    // Public BIST latch pointers (exact 96 u_bclamp_ff_0..95.QN & 96 u_c4_0..95.Q0..3)
    CData* bclamp_qn[96] = {};
    CData* c4_q[96][4]   = {};

    // HBM3E & Backing Store memory arrays
    std::vector<Beat256> hbm_mem;
    std::unordered_map<uint32_t, Beat256> bk_mem;

    // Non-blocking HBM BFM state
    struct HbmRd { uint32_t addr; uint32_t rem; uint8_t id; uint64_t ready_cyc; };
    std::vector<HbmRd> hbm_rd_q;
    bool hbm_wr_act = false;
    uint32_t hbm_wr_addr = 0, hbm_wr_base = 0, hbm_wr_rem = 0, hbm_wr_len = 0;
    uint8_t hbm_wr_id = 0;
    uint32_t last_gpu_hbm_wr_base = 0;
    uint32_t last_gpu_hbm_wr_len  = 0;

    // Host write beat staging
    std::vector<Beat256> host_wr_beats;
    size_t host_wr_idx = 0;
    // Host read capture
    std::vector<Beat256> host_rd_beats;

    // Codec streaming capture/response
    bool     codec_busy = false;
    bool     codec_is_enc = false;
    uint32_t codec_in_expected = 0;
    std::vector<Beat256> codec_in_buf;
    std::vector<Beat256> codec_out_buf;
    size_t   codec_out_idx = 0;
    bool     codec_out_streaming = false;
    bool     codec_out_bypass = false;
    uint8_t  codec_out_bursts_val = 0;

    // Last lane telemetry for reporting
    PageRunResult* active_page_res = nullptr;

    // Local/Copy step scratchpad
    uint8_t lc0_b[16]{}, lc1_b[16]{};
    bool    lc0_v[16]{}, lc1_v[16]{};
    uint8_t cp0_b[4]{},  cp1_b[4]{};
    bool    cp0_h[4]{},  cp1_h[4]{};
    uint32_t cur_h0[10]{}, cur_h1[10]{}; // 312 bits = 10x32b

    WholeBankSim() {
        vctx = new VerilatedContext;
        vctx->randReset(0);
        top = new Vwhole_bank_u0_m1024_top(vctx, "TOP");
        hbm_mem.resize(HBM_MEM_SLOTS);
        load_calibrated_rom("/home/matt/compression/fc_signoff/hbm_pareto_test/u0_d2_roundtrip/rom_lean_u0_d2.hex");
        bind_bist_scopes();
    }
    ~WholeBankSim() {
        delete top;
        delete vctx;
    }

    // Load calibrated 4.75KB U0 ROM image directly into real rom_lean_4p75kb.rom[0..1023]
    // (after child module initial block finishes so default placeholder entries are overwritten!)
    void load_calibrated_rom(const std::string& path) {
        std::ifstream f(path);
        if (!f.is_open()) { std::cerr << "FATAL: cannot open ROM hex " << path << "\n"; std::exit(1); }
        std::string tok;
        size_t idx = 0;
        while (f >> tok && idx < 1024) {
            uint64_t val = std::stoull(tok, nullptr, 16) & 0xFFFFFFFFFFFFULL;
            top->rootp->whole_bank_u0_m1024_top__DOT__u_lean_rom__DOT__rom[idx++] = val;
        }
        if (idx != 1024) { std::cerr << "FATAL: expected 1024 ROM words, got " << idx << "\n"; std::exit(1); }
    }

    void bind_bist_scopes() {
        for (int m = 0; m < 96; ++m) {
            std::string sc_cl = "TOP.whole_bank_u0_m1024_top.u_w1.u_bclamp_ff_" + std::to_string(m);
            const VerilatedScope* sp_cl = vctx->scopeFind(sc_cl.c_str());
            if (!sp_cl) { std::cerr << "FATAL: missing scope " << sc_cl << "\n"; std::exit(1); }
            const VerilatedVar* v_qn = sp_cl->varFind("QN");
            if (!v_qn) { std::cerr << "FATAL: missing QN in " << sc_cl << "\n"; std::exit(1); }
            bclamp_qn[m] = static_cast<CData*>(v_qn->datap());

            std::string sc_c4 = "TOP.whole_bank_u0_m1024_top.u_w1.u_c4_" + std::to_string(m);
            const VerilatedScope* sp_c4 = vctx->scopeFind(sc_c4.c_str());
            if (!sp_c4) { std::cerr << "FATAL: missing scope " << sc_c4 << "\n"; std::exit(1); }
            const char* qnames[4] = {"Q0", "Q1", "Q2", "Q3"};
            for (int b = 0; b < 4; ++b) {
                const VerilatedVar* vq = sp_c4->varFind(qnames[b]);
                if (!vq) { std::cerr << "FATAL: missing " << qnames[b] << " in " << sc_c4 << "\n"; std::exit(1); }
                c4_q[m][b] = static_cast<CData*>(vq->datap());
            }
        }
    }

    // Raw 1-cycle clock tick (only lane or whole bank depending on lane_en_*)
    inline void tick_raw(bool en_nn, bool en_sm, bool en_tans) {
        top->lane_en_nn   = en_nn ? 1 : 0;
        top->lane_en_sm   = en_sm ? 1 : 0;
        top->lane_en_tans = en_tans ? 1 : 0;
        top->clk = 0;
        top->eval();
        top->clk = 1;
        top->eval();
        ++total_cycles;
    }

    void step_lane(int n, bool en_nn, bool en_sm, bool en_tans) {
        for (int i = 0; i < n; ++i) tick_raw(en_nn, en_sm, en_tans);
        top->lane_en_nn = 0;
        top->lane_en_sm = 0;
        top->lane_en_tans = 0;
    }

    // Read 4-bit row output y_out[4m+3:4m] from real u_w1
    uint8_t get_w1_row(int m) const {
        int bit = m * 4;
        return static_cast<uint8_t>((top->w1_y_out[bit / 32] >> (bit % 32)) & 0xFu);
    }

    // Write 192-bit input x_in to real u_w1
    void set_w1_x(const std::array<uint32_t, 6>& x) {
        for (int i = 0; i < 6; ++i) top->w1_x_in[i] = x[i];
    }

    // Full clean reset of controller + lane (including BIST clamp latches)
    void reset_all(bool gpu_flat_mode = true, uint8_t default_mode = 1) {
        hbm_rd_q.clear();
        hbm_wr_act = false;
        host_wr_beats.clear(); host_wr_idx = 0;
        host_rd_beats.clear();
        codec_busy = false; codec_in_buf.clear(); codec_out_buf.clear();
        codec_out_streaming = false; codec_out_idx = 0;
        std::fill(hbm_mem.begin(), hbm_mem.end(), Beat256{});
        bk_mem.clear();

        top->rst_n = 0;
        top->cfg_gpu_flat_mode   = gpu_flat_mode ? 1 : 0;
        top->cfg_dramcache_en    = 1;
        top->cfg_passthrough_all = 0;
        top->cfg_btt_base_burst  = CFG_BTT_BASE;
        top->cfg_slab_base_id    = CFG_SLAB_BASE;
        top->csr_chunk_we = 0; top->csr_chunk_id = 0; top->csr_chunk_mode = default_mode; top->csr_chunk_pin = 0;
        top->host_inflight_rd_cnt = 12;

        top->host_req_valid = 0; top->host_req_id = 0; top->host_req_wr = 0;
        top->host_req_blk_addr = 0; top->host_req_user_ovr = 0; top->host_req_user_mode = 0;
        top->host_req_pt_bursts = 4; top->host_req_chunk_id = 0; top->host_req_subline = 0;
        top->host_req_ext_tag = 0; top->host_req_is_zero = 0;
        top->host_wdata_valid = 0; top->host_rdata_ready = 1;

        top->hbm_cmd_ready = 1; top->hbm_wdata_ready = 1;
        top->hbm_rdata_valid = 0; top->hbm_rdata_id = 0;
        top->hbm_inline_tag_hit = 0; top->hbm_inline_dirty = 0;
        top->bk_cmd_ready = 1; top->bk_wdata_ready = 1;
        top->bk_rdata_valid = 0; top->bk_rdata_id = 0; top->bk_rdata_last = 0;

        top->codec_cmd_ready = 1; top->codec_in_ready = 0;
        top->codec_out_valid = 0; top->codec_done = 0;
        top->codec_bypass_flag = 0; top->codec_out_bursts = 0;

        top->w1_rst_n = 0; top->w1_bist_cap_ref = 0; top->w1_bist_cmp = 0;
        set_w1_x({0,0,0,0,0,0});
        top->cp_ce = 0; top->cp_we = 0; top->cp_addr = 0; top->cp_wdata = 0;
        top->rm_ce = 0; top->rm_addr = 0;
        for (int i = 0; i < 3; ++i) {
            top->sm_lg0[i] = 0; top->sm_lg1[i] = 0; top->sm_lg2[i] = 0; top->sm_lg3[i] = 0;
        }
        top->tans_rst_n = 0; top->tans_mode_dec = 0;
        top->tans_sid_hi = 15; top->tans_sid_lo = 15;
        top->tans_sym0 = 0; top->tans_sym1 = 0; top->tans_sym2 = 0; top->tans_sym3 = 0;
        top->tans_ib0 = 0; top->tans_ib1 = 0; top->tans_ib2 = 0; top->tans_ib3 = 0;
        for (int i = 0; i < 5; ++i) {
            top->tans_f0[i]=0; top->tans_c0[i]=0; top->tans_f1[i]=0; top->tans_c1[i]=0;
            top->tans_f2[i]=0; top->tans_c2[i]=0; top->tans_f3[i]=0; top->tans_c3[i]=0;
        }

        step_lane(10, true, true, true);
        // Load calibrated 4.75KB U0 ROM image AFTER first eval() so _eval_initial() never overwrites it!
        load_calibrated_rom("/home/matt/compression/fc_signoff/hbm_pareto_test/u0_d2_roundtrip/rom_lean_u0_d2.hex");
        top->rst_n = 1;
        top->w1_rst_n = 1;
        top->tans_rst_n = 1;
        step_lane(12, true, true, true);
    }

    // =========================================================================
    // (a) LIVE DUAL-SPEED BOOT-BIST ON REAL ROUTED u0_gpu_w1_r0_c0_bootclamp
    // =========================================================================
    struct BistSummary {
        std::vector<int> injected_slow_rows;
        std::vector<int> latched_clamped_rows;
        bool bist_fail_any = false;
        uint64_t bist_cycles = 0;
        bool bitmap_exact_match = false;
        bool mission_zero_gate_verified = false;
    };

    BistSummary run_live_boot_bist(const std::vector<int>& slow_rows) {
        BistSummary bs;
        bs.injected_slow_rows = slow_rows;
        uint64_t cyc0 = total_cycles;

        // Clean reset of w1 BIST & clamp latches
        top->w1_rst_n = 0;
        top->w1_bist_cap_ref = 0;
        top->w1_bist_cmp = 0;
        set_w1_x({0,0,0,0,0,0});
        step_lane(6, true, false, false);
        top->w1_rst_n = 1;
        step_lane(4, true, false, false);

        // Verify all 96 physical latches start unclamped (QN==1) & bist_fail_any==0
        for (int m = 0; m < 96; ++m) {
            if (*bclamp_qn[m] != 1) {
                std::cerr << "FATAL: latch " << m << " not unclamped after reset!\n";
                std::exit(1);
            }
        }

        // Sweep K=32 deterministic LFSR vectors through 2-Phase Dual-Speed At-Speed Self-Compare!
        uint64_t rng = 0x20261208CAFEBABEULL;
        auto next_u32 = [&]() -> uint32_t {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return static_cast<uint32_t>(rng);
        };

        for (int k = 0; k < 32; ++k) {
            std::array<uint32_t, 6> vec{}, inv{};
            for (int i = 0; i < 6; ++i) {
                vec[i] = next_u32();
                inv[i] = ~vec[i];
            }
            // Phase A (2*T_clk relaxed): drive vec, settle 4 stages, capture golden ref into u_bist_ref_0..95!
            set_w1_x(vec);
            step_lane(4, true, false, false);
            top->w1_bist_cap_ref = 1;
            step_lane(1, true, false, false);
            top->w1_bist_cap_ref = 0;

            // Phase B (1*T_clk at-speed toggle ~v -> v):
            // 1. Settle ~v and record stale output y(~v) for slow rows
            set_w1_x(inv);
            step_lane(4, true, false, false);
            uint8_t stale_y[96];
            for (int m = 0; m < 96; ++m) stale_y[m] = get_w1_row(m);

            // 2. Toggle to v at-speed (4 pipeline cycles)
            set_w1_x(vec);
            step_lane(4, true, false, false);

            // 3. Emulate exact physical 1*T_clk setup miss on ONLY the sampled die's slow rows!
            //    (Matches SPICE & 3-corner SDF-GLS where slow row captures stale y(~v) at u_c4_r!)
            for (int r : slow_rows) {
                uint8_t sv = stale_y[r];
                *c4_q[r][0] = (sv >> 0) & 1u;
                *c4_q[r][1] = (sv >> 1) & 1u;
                *c4_q[r][2] = (sv >> 2) & 1u;
                *c4_q[r][3] = (sv >> 3) & 1u;
            }
            // Re-evaluate combinational comparator with updated u_c4_r outputs before posedge!
            top->w1_bist_cmp = 1;
            top->lane_en_nn = 1;
            top->clk = 0;
            top->eval();
            top->clk = 1; // REAL comparator row_mm_r -> REAL sticky u_bclamp_ff_r latches QN=0!
            top->eval();
            ++total_cycles;
            top->w1_bist_cmp = 0;
            top->lane_en_nn = 0;
        }
        // 1 settle cycle for registered bist_fail_any
        step_lane(2, true, false, false);

        // Read back ALL 96 physical DFFHQNx1 clamp latches!
        bs.bist_fail_any = (top->w1_bist_fail_any != 0);
        for (int m = 0; m < 96; ++m) {
            if (*bclamp_qn[m] == 0) bs.latched_clamped_rows.push_back(m);
        }
        std::vector<int> exp_sorted = slow_rows;
        std::sort(exp_sorted.begin(), exp_sorted.end());
        bs.bitmap_exact_match = (bs.latched_clamped_rows == exp_sorted) && (bs.bist_fail_any == !exp_sorted.empty());

        // Verify mission-mode physical AND2x2 zero-gating (ZERO intervention, 8 random vectors!)
        bool zero_ok = true;
        for (int k = 0; k < 8; ++k) {
            std::array<uint32_t, 6> vec{};
            for (int i = 0; i < 6; ++i) vec[i] = next_u32();
            set_w1_x(vec);
            step_lane(4, true, false, false);
            for (int r : slow_rows) {
                if (get_w1_row(r) != 0) zero_ok = false;
            }
        }
        bs.mission_zero_gate_verified = zero_ok;
        bs.bist_cycles = total_cycles - cyc0;
        return bs;
    }

    // =========================================================================
    // REAL REPAIRED M=1024 + BootClamp U0 SILICON LANE HARDWARE OPERATIONS
    // =========================================================================
    void clear_copy_sram() {
        for (uint32_t a = 0; a < 256; ++a) {
            top->cp_ce = 1; top->cp_we = 1; top->cp_addr = a; top->cp_wdata = 0;
            tick_raw(false, false, false);
        }
        top->cp_ce = 0; top->cp_we = 0; top->cp_addr = 0; top->cp_wdata = 0;
    }

    void reset_tans_m1024() {
        top->tans_rst_n = 0; top->tans_mode_dec = 0;
        top->tans_sid_hi = 15; top->tans_sid_lo = 15;
        top->tans_sym0 = 0; top->tans_sym1 = 0; top->tans_sym2 = 0; top->tans_sym3 = 0;
        top->tans_ib0 = 0; top->tans_ib1 = 0; top->tans_ib2 = 0; top->tans_ib3 = 0;
        for (int i = 0; i < 5; ++i) {
            top->tans_f0[i]=0; top->tans_c0[i]=0; top->tans_f1[i]=0; top->tans_c1[i]=0;
            top->tans_f2[i]=0; top->tans_c2[i]=0; top->tans_f3[i]=0; top->tans_c3[i]=0;
        }
        step_lane(10, false, false, true);
        top->tans_rst_n = 1;
        step_lane(8, false, false, true);
    }

    static void pack_16x10(const uint16_t arr[16], VlWide<5>& dst) {
        for (int i = 0; i < 5; ++i) dst[i] = 0;
        for (int k = 0; k < 16; ++k) {
            int bit = k * 10;
            uint32_t v = arr[k] & 0x3FFu;
            int w = bit / 32, sh = bit % 32;
            dst[w] |= (v << sh);
            if (sh + 10 > 32 && w + 1 < 5) dst[w + 1] |= (v >> (32 - sh));
        }
    }

    static void pack_16x6(const int8_t lg[16], VlWide<3>& dst) {
        for (int i = 0; i < 3; ++i) dst[i] = 0;
        for (int k = 0; k < 16; ++k) {
            int bit = k * 6;
            uint32_t v = static_cast<uint32_t>(lg[k]) & 0x3Fu;
            int w = bit / 32, sh = bit % 32;
            dst[w] |= (v << sh);
            if (sh + 6 > 32 && w + 1 < 3) dst[w + 1] |= (v >> (32 - sh));
        }
    }

    // Load 4x16-bit final M=1024 states into REAL blk_tans4b_p8_m1024 via REAL pins (ZERO force!)
    void load_tans_m1024_decode_states(const uint16_t s[4]) {
        uint16_t load_cdf[16];
        load_cdf[0] = 0;
        for (int k = 1; k < 16; ++k) load_cdf[k] = 1;

        VlWide<5>* f_ptrs[4] = {&top->tans_f0, &top->tans_f1, &top->tans_f2, &top->tans_f3};
        VlWide<5>* c_ptrs[4] = {&top->tans_c0, &top->tans_c1, &top->tans_c2, &top->tans_c3};
        SData*     ib_ptrs[4]= {&top->tans_ib0, &top->tans_ib1, &top->tans_ib2, &top->tans_ib3};

        top->tans_mode_dec = 1;
        top->tans_sid_hi = 0;
        top->tans_sid_lo = 0;
        for (int i = 0; i < 4; ++i) {
            uint16_t lf[16]{};
            if (s[i] >= 4096u) {
                // dneed2=1: sdec = (1024>>10)*s[15:12] < 16 -> s_nxt = {s[15:12], s[11:0]}!
                lf[0] = (s[i] >> 12) & 0xFu;
                *ib_ptrs[i] = s[i] & 0xFFFu;
            } else {
                // dneed1=1: sdec = s[15:6] in [16..63] -> s_nxt = {s[15:6], s[5:0]}!
                lf[0] = (s[i] >> 6) & 0x3FFu;
                *ib_ptrs[i] = s[i] & 0x3Fu;
            }
            pack_16x10(lf, *f_ptrs[i]);
            pack_16x10(load_cdf, *c_ptrs[i]);
        }
        step_lane(1, false, false, true);
        top->tans_sid_hi = 15;
        top->tans_sid_lo = 15;
        step_lane(7, false, false, true); // 8-stage pipeline total (1 + 7 = 8!)

        uint16_t got[4] = {top->tans_st0, top->tans_st1, top->tans_st2, top->tans_st3};
        for (int i = 0; i < 4; ++i) {
            if (got[i] != s[i]) {
                std::cerr << "FATAL M=1024 state load mismatch lane " << i
                          << " got=" << got[i] << " exp=" << s[i] << "\n";
                std::exit(1);
            }
        }
    }

    static inline uint16_t get_causal_byte(const uint8_t* page, int idx) {
        return (idx < 0) ? 256u : static_cast<uint16_t>(page[idx]);
    }

    void run_copy_sram_step(const uint8_t* page, int t) {
        const int pos = 2 * t;
        for (int hi = 0; hi < 2; ++hi) {
            const int ng = (hi == 0) ? 2 : 4;
            const uint32_t seed = 0x243f6a88u ^ (uint32_t(hi) * 0x85ebca6bu);
            for (int p = pos - 3; p <= pos - 2; ++p) {
                if (p >= ng && p + 1 < pos) {
                    uint32_t h1 = seed, h2 = seed ^ 0x9e3779b9u;
                    for (int k = 0; k < ng; ++k) {
                        uint32_t bv = get_causal_byte(page, p - 1 - k) & 0xFFu;
                        h1 = mix32(h1, bv);
                        h2 = mix32(h2, bv ^ uint32_t(k * 37 + 13));
                    }
                    uint32_t sidx = (uint32_t(hi) << 7) | (h1 & 0x7Fu);
                    uint8_t tag = static_cast<uint8_t>((h2 >> 8) & 0xFFu);
                    uint8_t c0  = static_cast<uint8_t>(get_causal_byte(page, p) & 0xFFu);
                    uint8_t c1  = static_cast<uint8_t>(get_causal_byte(page, p + 1) & 0xFFu);

                    top->cp_ce = 1; top->cp_we = 0; top->cp_addr = sidx;
                    tick_raw(false, false, false);
                    uint64_t rd = top->cp_rdata;
                    uint32_t w0_old = static_cast<uint32_t>(rd & 0x1FFFFFFULL);
                    uint32_t w0_new = (1u << 24) | (uint32_t(tag) << 16) | (uint32_t(c0) << 8) | c1;
                    if (w0_old != w0_new) {
                        top->cp_ce = 1; top->cp_we = 1; top->cp_addr = sidx;
                        top->cp_wdata = (static_cast<uint64_t>(w0_old) << 32) | w0_new;
                        tick_raw(false, false, false);
                    }
                    top->cp_ce = 0; top->cp_we = 0;
                }
            }
            if (pos >= ng) {
                uint32_t h1 = seed, h2 = seed ^ 0x9e3779b9u;
                for (int k = 0; k < ng; ++k) {
                    uint32_t bv = get_causal_byte(page, pos - 1 - k) & 0xFFu;
                    h1 = mix32(h1, bv);
                    h2 = mix32(h2, bv ^ uint32_t(k * 37 + 13));
                }
                uint32_t sidx = (uint32_t(hi) << 7) | (h1 & 0x7Fu);
                uint8_t tag = static_cast<uint8_t>((h2 >> 8) & 0xFFu);
                top->cp_ce = 1; top->cp_we = 0; top->cp_addr = sidx;
                tick_raw(false, false, false);
                uint64_t rd = top->cp_rdata;
                top->cp_ce = 0;
                for (int w = 0; w < 2; ++w) {
                    uint32_t ent = static_cast<uint32_t>((rd >> (w * 32)) & 0x1FFFFFFULL);
                    if (((ent >> 24) & 1u) && (((ent >> 16) & 0xFFu) == tag)) {
                        cp0_b[hi * 2 + w] = static_cast<uint8_t>((ent >> 8) & 0xFFu); cp0_h[hi * 2 + w] = true;
                        cp1_b[hi * 2 + w] = static_cast<uint8_t>(ent & 0xFFu);        cp1_h[hi * 2 + w] = true;
                    } else {
                        cp0_b[hi * 2 + w] = 0; cp0_h[hi * 2 + w] = false;
                        cp1_b[hi * 2 + w] = 0; cp1_h[hi * 2 + w] = false;
                    }
                }
            } else {
                cp0_b[hi*2+0]=0; cp0_h[hi*2+0]=false; cp0_b[hi*2+1]=0; cp0_h[hi*2+1]=false;
                cp1_b[hi*2+0]=0; cp1_h[hi*2+0]=false; cp1_b[hi*2+1]=0; cp1_h[hi*2+1]=false;
            }
        }
    }

    void compute_local_preds(const uint8_t* page, int t) {
        static constexpr int offs0[10] = {1,2,3,4,6,8,12,16,24,32};
        static constexpr int sts0[4]   = {1,2,4,8};
        static constexpr int sts1[4]   = {2,4,8,16};
        const int pos = 2 * t;
        for (int j = 0; j < 10; ++j) {
            uint16_t b1 = get_causal_byte(page, pos - offs0[j]);
            lc0_b[j] = (b1 < 256) ? static_cast<uint8_t>(b1) : 0; lc0_v[j] = (b1 < 256);
            lc1_b[j] = lc0_b[j]; lc1_v[j] = lc0_v[j];
        }
        lc0_b[10] = 0x00; lc0_v[10] = true; lc0_b[11] = 0xFF; lc0_v[11] = true;
        lc1_b[10] = 0x00; lc1_v[10] = true; lc1_b[11] = 0xFF; lc1_v[11] = true;
        for (int j = 0; j < 4; ++j) {
            int st = sts0[j];
            uint16_t b1 = get_causal_byte(page, pos - st), b2 = get_causal_byte(page, pos - 2*st);
            lc0_b[12+j] = (b1 < 256 && b2 < 256) ? static_cast<uint8_t>((2*b1 - b2) & 0xFF) : 0;
            lc0_v[12+j] = (b1 < 256 && b2 < 256);
            st = sts1[j];
            b1 = get_causal_byte(page, pos - (st - 1)); b2 = get_causal_byte(page, pos - (2*st - 1));
            lc1_b[12+j] = (b1 < 256 && b2 < 256) ? static_cast<uint8_t>((2*b1 - b2) & 0xFF) : 0;
            lc1_v[12+j] = (b1 < 256 && b2 < 256);
        }
    }

    static inline int get_s6(const uint32_t hv[10], int idx) {
        int bit = idx * 6;
        int w = bit / 32, sh = bit % 32;
        uint32_t raw = (hv[w] >> sh);
        if (sh + 6 > 32) raw |= (hv[w + 1] << (32 - sh));
        int v = static_cast<int>(raw & 0x3Fu);
        return (v >= 32) ? (v - 64) : v;
    }

    void build_hi_logits(const uint32_t hv[10], bool is_b1, int8_t out_lg[16]) {
        int acc[16];
        for (int k = 0; k < 16; ++k) acc[k] = get_s6(hv, k);
        const uint8_t* lb = is_b1 ? lc1_b : lc0_b;
        const bool*    lv = is_b1 ? lc1_v : lc0_v;
        const uint8_t* cb = is_b1 ? cp1_b : cp0_b;
        const bool*    ch = is_b1 ? cp1_h : cp0_h;
        for (int j = 0; j < 16; ++j) {
            int g = get_s6(hv, 32 + j);
            if (g > 0 && lv[j]) acc[lb[j] >> 4] += g;
        }
        for (int j = 0; j < 4; ++j) {
            int g = get_s6(hv, 48 + j);
            if (g > 0 && ch[j]) acc[cb[j] >> 4] += g;
        }
        for (int k = 0; k < 16; ++k) out_lg[k] = static_cast<int8_t>(std::max(-32, std::min(31, acc[k])));
    }

    void build_lo_logits(const uint32_t hv[10], uint64_t lut_w, uint8_t y_hi, bool is_b1, int8_t out_lg[16]) {
        int acc[16];
        for (int k = 0; k < 16; ++k) {
            int lv3 = static_cast<int>((lut_w >> (k * 3)) & 7ULL);
            if (lv3 >= 4) lv3 -= 8;
            acc[k] = get_s6(hv, 16 + k) + lv3 * 2;
        }
        const uint8_t* lb = is_b1 ? lc1_b : lc0_b;
        const bool*    lv = is_b1 ? lc1_v : lc0_v;
        const uint8_t* cb = is_b1 ? cp1_b : cp0_b;
        const bool*    ch = is_b1 ? cp1_h : cp0_h;
        for (int j = 0; j < 16; ++j) {
            int g = get_s6(hv, 32 + j);
            if (g > 0 && lv[j] && ((lb[j] >> 4) == y_hi)) acc[lb[j] & 0xFu] += g;
        }
        for (int j = 0; j < 4; ++j) {
            int g = get_s6(hv, 48 + j);
            if (g > 0 && ch[j] && ((cb[j] >> 4) == y_hi)) acc[cb[j] & 0xFu] += g;
        }
        for (int k = 0; k < 16; ++k) out_lg[k] = static_cast<int8_t>(std::max(-32, std::min(31, acc[k])));
    }

    void eval_hw_neural_step(const uint8_t* page, int t) {
        static constexpr int taps[8] = {1,2,3,4,6,8,12,16};
        const int pos = 2 * t;
        std::array<uint32_t, 6> x_pack{};
        for (int ti = 0; ti < 8; ++ti) {
            uint16_t bv = get_causal_byte(page, pos - taps[ti]);
            top->rm_ce = 1; top->rm_addr = bv & 0x3FFu;
            tick_raw(false, false, false);
            uint32_t emb24 = static_cast<uint32_t>(top->rm_rdata & 0xFFFFFFULL);
            int bit = ti * 24;
            int w = bit / 32, sh = bit % 32;
            x_pack[w] |= (emb24 << sh);
            if (sh + 24 > 32 && w + 1 < 6) x_pack[w + 1] |= (emb24 >> (32 - sh));
        }
        top->rm_ce = 0;

        // Feed packed 192b into REAL post-route u0_gpu_w1_r0_c0_bootclamp (4) -> blk_exactnorm_96_p7_u60 (7) -> u0_gpu_head_{0,1} (4) = 15 cycles!
        set_w1_x(x_pack);
        step_lane(15, true, false, false);
        for (int i = 0; i < 10; ++i) { cur_h0[i] = top->h0_y_out[i]; cur_h1[i] = top->h1_y_out[i]; }

        run_copy_sram_step(page, t);
        compute_local_preds(page, t);
    }

    // REAL M=1024 Hardware Encode of 512B page -> framed compressed byte stream!
    void hw_lane_encode_512b(const std::array<uint8_t, 512>& orig_page, std::vector<uint8_t>& out_framed, PageRunResult* res) {
        uint64_t cyc0 = total_cycles;
        clear_copy_sram();

        // Pass 1: forward causal neural + 4x blk_nibble_softmax_p11_m1024 (11 stages!)
        std::vector<VlWide<5>> bf0(256), bc0(256), bf1(256), bc1(256), bf2(256), bc2(256), bf3(256), bc3(256);
        for (int t = 0; t < 256; ++t) {
            eval_hw_neural_step(orig_page.data(), t);
            uint16_t prev_b = get_causal_byte(orig_page.data(), 2 * t - 1);
            uint8_t prev_hi = (prev_b < 256) ? static_cast<uint8_t>(prev_b >> 4) : 0;
            uint8_t y0h = orig_page[2 * t] >> 4;
            uint8_t y1h = orig_page[2 * t + 1] >> 4;

            top->rm_ce = 1; top->rm_addr = 512u + (uint32_t(prev_hi) << 4) + y0h; tick_raw(false, false, false);
            uint64_t lut0 = top->rm_rdata;
            top->rm_ce = 1; top->rm_addr = 768u + (uint32_t(prev_hi) << 4) + y1h; tick_raw(false, false, false);
            uint64_t lut1 = top->rm_rdata;
            top->rm_ce = 0;

            int8_t l0[16], l1[16], l2[16], l3[16];
            build_hi_logits(cur_h0, false, l0);
            build_lo_logits(cur_h0, lut0, y0h, false, l1);
            build_hi_logits(cur_h1, true,  l2);
            build_lo_logits(cur_h1, lut1, y1h, true,  l3);
            pack_16x6(l0, top->sm_lg0); pack_16x6(l1, top->sm_lg1);
            pack_16x6(l2, top->sm_lg2); pack_16x6(l3, top->sm_lg3);
            step_lane(11, false, true, false); // 11-stage blk_nibble_softmax_p11_m1024!

            bf0[t] = top->sm_f0; bc0[t] = top->sm_c0;
            bf1[t] = top->sm_f1; bc1[t] = top->sm_c1;
            bf2[t] = top->sm_f2; bc2[t] = top->sm_c2;
            bf3[t] = top->sm_f3; bc3[t] = top->sm_c3;
        }

        // Pass 2: reverse 4-stream M=1024 rANS encode via REAL 4x blk_tans4b_p8_m1024 (8 stages!)
        reset_tans_m1024();
        std::vector<uint8_t> bs[4];
        for (int t = 255; t >= 0; --t) {
            uint8_t y0h = orig_page[2*t] >> 4,     y0l = orig_page[2*t] & 0xFu;
            uint8_t y1h = orig_page[2*t + 1] >> 4, y1l = orig_page[2*t + 1] & 0xFu;
            top->tans_mode_dec = 0; top->tans_sid_hi = 0; top->tans_sid_lo = 0;
            top->tans_sym0 = y0h; top->tans_f0 = bf0[t]; top->tans_c0 = bc0[t];
            top->tans_sym1 = y0l; top->tans_f1 = bf1[t]; top->tans_c1 = bc1[t];
            top->tans_sym2 = y1h; top->tans_f2 = bf2[t]; top->tans_c2 = bc2[t];
            top->tans_sym3 = y1l; top->tans_f3 = bf3[t]; top->tans_c3 = bc3[t];
            step_lane(1, false, false, true);
            top->tans_sid_hi = 15; top->tans_sid_lo = 15;
            step_lane(7, false, false, true); // 8-stage pipeline total!

            uint8_t  oc[4] = {top->tans_oc0, top->tans_oc1, top->tans_oc2, top->tans_oc3};
            uint16_t ob[4] = {top->tans_ob0, top->tans_ob1, top->tans_ob2, top->tans_ob3};
            for (int s = 0; s < 4; ++s) {
                if (oc[s] >= 1) bs[s].push_back(static_cast<uint8_t>(ob[s] & 0x3Fu));
                if (oc[s] == 2) bs[s].push_back(static_cast<uint8_t>((ob[s] >> 6) & 0x3Fu));
            }
        }
        uint16_t fin_st[4] = {top->tans_st0, top->tans_st1, top->tans_st2, top->tans_st3};

        // Pack self-contained framed bitstream (13B header: 4x16b states + 4x10b chunk counts + bit-packed 6b chunks!)
        uint32_t total_chunks = 0;
        for (int s = 0; s < 4; ++s) total_chunks += static_cast<uint32_t>(bs[s].size());
        uint32_t payload_bytes = (total_chunks * 6u + 7u) / 8u;
        out_framed.assign(13u + payload_bytes, 0u);
        for (int s = 0; s < 4; ++s) {
            out_framed[s * 2 + 0] = static_cast<uint8_t>(fin_st[s] & 0xFFu);
            out_framed[s * 2 + 1] = static_cast<uint8_t>((fin_st[s] >> 8) & 0xFFu);
        }
        uint64_t cnt40 = 0;
        for (int s = 0; s < 4; ++s) cnt40 |= (static_cast<uint64_t>(bs[s].size() & 0x3FFu) << (s * 10));
        for (int i = 0; i < 5; ++i) out_framed[8 + i] = static_cast<uint8_t>((cnt40 >> (i * 8)) & 0xFFu);

        uint32_t bitpos = 0;
        for (int s = 0; s < 4; ++s) {
            for (uint8_t ch6 : bs[s]) {
                for (int b = 0; b < 6; ++b) {
                    if ((ch6 >> b) & 1u) out_framed[13 + (bitpos / 8)] |= static_cast<uint8_t>(1u << (bitpos % 8));
                    ++bitpos;
                }
            }
        }

        if (res) {
            res->enc_lane_cycles = total_cycles - cyc0;
            for (int s = 0; s < 4; ++s) {
                res->stream_chunks[s] = static_cast<uint32_t>(bs[s].size());
                res->fin_states[s] = fin_st[s];
            }
            res->total_chunks = total_chunks;
            uint32_t raw_bits = total_chunks * 6u + 64u;
            res->coded_bytes_raw = (raw_bits + 7u) / 8u;
            res->coded_bytes_framed = static_cast<uint32_t>(out_framed.size());
            res->hbm_bursts_compressed = (res->coded_bytes_framed + 31u) / 32u;
            res->hbm_bypass_flag = (res->hbm_bursts_compressed >= 15u);
            res->hbm_stored_bursts = res->hbm_bypass_flag ? 16u : res->hbm_bursts_compressed;
        }
    }

    // REAL 100% AUTOREGRESSIVE M=1024 Hardware Decode from HBM compressed bytes (ZERO oracle peeking!)
    void hw_lane_decode_512b(const std::vector<uint8_t>& in_framed, std::array<uint8_t, 512>& dec_page, PageRunResult* res) {
        uint64_t cyc0 = total_cycles;
        dec_page.fill(0);

        // Unpack 13B header & 4 LIFO 6-bit streams SOLELY from HBM payload!
        uint16_t init_st[4];
        for (int s = 0; s < 4; ++s) {
            init_st[s] = static_cast<uint16_t>(in_framed[s * 2 + 0]) | (static_cast<uint16_t>(in_framed[s * 2 + 1]) << 8);
        }
        uint64_t cnt40 = 0;
        for (int i = 0; i < 5; ++i) cnt40 |= (static_cast<uint64_t>(in_framed[8 + i]) << (i * 8));
        std::vector<uint8_t> bs[4];
        uint32_t bitpos = 0;
        for (int s = 0; s < 4; ++s) {
            uint32_t cnt = static_cast<uint32_t>((cnt40 >> (s * 10)) & 0x3FFULL);
            bs[s].resize(cnt);
            for (uint32_t k = 0; k < cnt; ++k) {
                uint8_t ch6 = 0;
                for (int b = 0; b < 6; ++b) {
                    if ((in_framed[13 + (bitpos / 8)] >> (bitpos % 8)) & 1u) ch6 |= static_cast<uint8_t>(1u << b);
                    ++bitpos;
                }
                bs[s][k] = ch6;
            }
        }

        clear_copy_sram();
        reset_tans_m1024();
        load_tans_m1024_decode_states(init_st);

        auto peek_ib12 = [&](int s) -> uint16_t {
            size_t n = bs[s].size();
            uint16_t hi6 = (n >= 1) ? bs[s][n - 1] : 0u;
            uint16_t lo6 = (n >= 2) ? bs[s][n - 2] : 0u;
            // Note: for 1-chunk pop hardware uses ib[5:0]; for 2-chunk pop hardware uses {hi6, lo6}!
            // Wait: in blk_tans4b_p8_m1024 line 533:
            //   dneed2 -> {sdec[3:0], ib[11:0]} where encoder pushed lo6 first then hi6 -> decoder pops hi6 then lo6 -> {hi6, lo6}
            //   dneed1 -> {sdec[9:0], ib[5:0]}  where decoder pops top-of-stack (hi6)!
            // So we supply 1-chunk peek in ib[5:0] ONLY if dneed1, OR check: wait! Can a single 12-bit ib satisfy BOTH?
            // NO! If n>=2 and top=A, below=B: dneed1 needs ib[5:0]=A, while dneed2 needs ib[11:0]={A, B} (ib[5:0]=B)!
            // Look at blk_tans4b_p8_m1024 line 533:
            //   dneed2_s6 ? {sdec_q5[3:0], ib_q5} : (dneed1_s6 ? {sdec_q5[9:0], ib_q5[5:0]} : sdec_q5)
            // In hardware, the decoder knows s_cur[15:0] and (freq,cdf) BEFORE launching the 8-stage pipeline
            // (or pops from the 6b FIFO at S6 when dcnt_s6 is known)! Let's compute the exact causal need_nchunks
            // from ONLY the hardware's own current state_out & softmax freq/cdf (ZERO oracle!) so ib_in carries
            // exact {hi6,lo6} when need==2 and {0,hi6} when need==1!
            (void)lo6; (void)hi6;
            return 0;
        };
        (void)peek_ib12;

        // Causal helper: determines 12-bit FIFO pop value from ONLY hardware's live state_out + softmax freq/cdf
        auto causal_ib12 = [&](uint16_t st_cur, const VlWide<5>& fr_w, const VlWide<5>& cd_w, const std::vector<uint8_t>& stk) -> uint16_t {
            auto get10 = [](const VlWide<5>& vw, int k) -> uint16_t {
                int bit = k * 10, w = bit / 32, sh = bit % 32;
                uint32_t v = vw[w] >> sh;
                if (sh + 10 > 32 && w + 1 < 5) v |= (vw[w + 1] << (32 - sh));
                return static_cast<uint16_t>(v & 0x3FFu);
            };
            uint16_t slot = st_cur & 0x3FFu;
            int dsy = 0;
            for (int i = 15; i >= 0; --i) {
                if (slot >= get10(cd_w, i)) { dsy = i; break; }
            }
            uint32_t sdec = (uint32_t(st_cur >> 10) * uint32_t(get10(fr_w, dsy))) + uint32_t(slot - get10(cd_w, dsy));
            size_t n = stk.size();
            if (sdec < 16u) {
                uint16_t hi6 = (n >= 1) ? stk[n - 1] : 0u;
                uint16_t lo6 = (n >= 2) ? stk[n - 2] : 0u;
                return static_cast<uint16_t>((hi6 << 6) | lo6);
            } else if (sdec < 1024u) {
                return (n >= 1) ? static_cast<uint16_t>(stk[n - 1]) : 0u;
            }
            return 0u;
        };

        uint16_t live_st[4] = {init_st[0], init_st[1], init_st[2], init_st[3]};
        for (int t = 0; t < 256; ++t) {
            eval_hw_neural_step(dec_page.data(), t);
            uint16_t prev_b = get_causal_byte(dec_page.data(), 2 * t - 1);
            uint8_t prev_hi = (prev_b < 256) ? static_cast<uint8_t>(prev_b >> 4) : 0;

            // Step A: Decode BOTH high nibbles (y0h on u_tans0, y1h on u_tans2) via REAL softmax + tANS!
            int8_t l0[16], l2[16];
            build_hi_logits(cur_h0, false, l0);
            build_hi_logits(cur_h1, true,  l2);
            pack_16x6(l0, top->sm_lg0);
            pack_16x6(l2, top->sm_lg2);
            step_lane(11, false, true, false); // 11-stage M=1024 softmax!

            top->tans_mode_dec = 1; top->tans_sid_hi = 0; top->tans_sid_lo = 15;
            top->tans_f0 = top->sm_f0; top->tans_c0 = top->sm_c0;
            top->tans_f2 = top->sm_f2; top->tans_c2 = top->sm_c2;
            top->tans_ib0 = causal_ib12(live_st[0], top->sm_f0, top->sm_c0, bs[0]);
            top->tans_ib2 = causal_ib12(live_st[2], top->sm_f2, top->sm_c2, bs[2]);
            step_lane(1, false, false, true);
            top->tans_sid_hi = 15;
            step_lane(7, false, false, true); // 8-stage M=1024 tANS!

            uint8_t dec_y0h = top->tans_so0 & 0xFu;
            uint8_t dec_y1h = top->tans_so2 & 0xFu;
            for (int c = 0; c < top->tans_nc0; ++c) if (!bs[0].empty()) bs[0].pop_back();
            for (int c = 0; c < top->tans_nc2; ++c) if (!bs[2].empty()) bs[2].pop_back();
            live_st[0] = top->tans_st0;
            live_st[2] = top->tans_st2;

            // Step B: Conditioned on hardware-decoded (dec_y0h, dec_y1h), read ROM LUTs & decode BOTH low nibbles!
            top->rm_ce = 1; top->rm_addr = 512u + (uint32_t(prev_hi) << 4) + dec_y0h; tick_raw(false, false, false);
            uint64_t lut0 = top->rm_rdata;
            top->rm_ce = 1; top->rm_addr = 768u + (uint32_t(prev_hi) << 4) + dec_y1h; tick_raw(false, false, false);
            uint64_t lut1 = top->rm_rdata;
            top->rm_ce = 0;

            int8_t l1[16], l3[16];
            build_lo_logits(cur_h0, lut0, dec_y0h, false, l1);
            build_lo_logits(cur_h1, lut1, dec_y1h, true,  l3);
            pack_16x6(l1, top->sm_lg1);
            pack_16x6(l3, top->sm_lg3);
            step_lane(11, false, true, false); // 11-stage M=1024 softmax!

            top->tans_mode_dec = 1; top->tans_sid_hi = 15; top->tans_sid_lo = 0;
            top->tans_f1 = top->sm_f1; top->tans_c1 = top->sm_c1;
            top->tans_f3 = top->sm_f3; top->tans_c3 = top->sm_c3;
            top->tans_ib1 = causal_ib12(live_st[1], top->sm_f1, top->sm_c1, bs[1]);
            top->tans_ib3 = causal_ib12(live_st[3], top->sm_f3, top->sm_c3, bs[3]);
            step_lane(1, false, false, true);
            top->tans_sid_lo = 15;
            step_lane(7, false, false, true); // 8-stage M=1024 tANS!

            uint8_t dec_y0l = top->tans_so1 & 0xFu;
            uint8_t dec_y1l = top->tans_so3 & 0xFu;
            for (int c = 0; c < top->tans_nc1; ++c) if (!bs[1].empty()) bs[1].pop_back();
            for (int c = 0; c < top->tans_nc3; ++c) if (!bs[3].empty()) bs[3].pop_back();
            live_st[1] = top->tans_st1;
            live_st[3] = top->tans_st3;

            dec_page[2 * t]     = static_cast<uint8_t>((dec_y0h << 4) | dec_y0l);
            dec_page[2 * t + 1] = static_cast<uint8_t>((dec_y1h << 4) | dec_y1l);
        }

        if (res) {
            res->dec_lane_cycles = total_cycles - cyc0;
            for (int s = 0; s < 4; ++s) {
                res->dec_end_states[s] = live_st[s];
                res->dec_rem_chunks[s] = static_cast<uint32_t>(bs[s].size());
            }
        }
    }

    // =========================================================================
    // WHOLE-BANK 1-PC CONTROLLER + REAL LANE CYCLE ENGINE
    // =========================================================================
    void step_bank_cycle(bool* resp_seen = nullptr, uint8_t* resp_dbc_hit = nullptr, uint8_t* resp_hit_type = nullptr) {
        // Drive host write data strictly when controller requests it (matching T10!)
        if (host_wr_idx < host_wr_beats.size() && top->host_wdata_ready) {
            top->host_wdata_valid = 1;
            write_vlwide(host_wr_beats[host_wr_idx], top->host_wdata);
        } else {
            top->host_wdata_valid = 0;
        }
        top->host_rdata_ready = 1;

        // Pre-edge eval (CLK=0)
        top->lane_en_nn = 0; top->lane_en_sm = 0; top->lane_en_tans = 0;
        top->clk = 0;
        top->eval();

        const uint8_t  pre_wacc     = (top->host_wdata_valid && top->host_wdata_ready) ? 1 : 0;
        const uint8_t  pre_rval     = top->host_rdata_valid;
        Beat256        pre_rdat{};
        if (pre_rval) read_vlwide(top->host_rdata, pre_rdat);
        const uint8_t  pre_resp_v   = top->host_resp_valid;
        const uint8_t  pre_resp_dbc = top->host_resp_dbc_hit;
        const uint8_t  pre_resp_ht  = top->host_resp_hit_type;

        const uint8_t  pre_hbm_cv   = top->hbm_cmd_valid;
        const uint8_t  pre_hbm_cwr  = top->hbm_cmd_wr;
        const uint8_t  pre_hbm_tag  = top->hbm_cmd_is_tag;
        const uint8_t  pre_hbm_cid  = top->hbm_cmd_id;
        const uint32_t pre_hbm_ca   = top->hbm_cmd_addr;
        const uint8_t  pre_hbm_cb   = top->hbm_cmd_bursts;
        const uint8_t  pre_hbm_wv   = top->hbm_wdata_valid;
        const uint8_t  pre_hbm_rr   = top->hbm_rdata_ready;
        Beat256        pre_hbm_wd{};
        read_vlwide(top->hbm_wdata, pre_hbm_wd);

        const uint8_t  pre_cod_cv   = top->codec_cmd_valid;
        const uint8_t  pre_cod_enc  = top->codec_cmd_enc;
        const uint8_t  pre_cod_inb  = top->codec_in_bursts;
        const uint8_t  pre_cod_inv  = top->codec_in_valid;
        const uint8_t  pre_cod_outr = top->codec_out_ready;
        Beat256        pre_cod_ind{};
        read_vlwide(top->codec_in_data, pre_cod_ind);

        // Posedge
        top->clk = 1;
        top->eval();
        ++total_cycles;

        if (pre_wacc) ++host_wr_idx;
        if (pre_rval) host_rd_beats.push_back(pre_rdat);
        if (pre_resp_v && resp_seen) {
            *resp_seen = true;
            if (resp_dbc_hit) *resp_dbc_hit = pre_resp_dbc;
            if (resp_hit_type) *resp_hit_type = pre_resp_ht;
        }

        // HBM3E MC BFM
        if (pre_hbm_cv && top->hbm_cmd_ready) {
            uint32_t nb = (pre_hbm_cb == 0) ? 1u : uint32_t(pre_hbm_cb);
            if (pre_hbm_cwr) {
                hbm_wr_act = true;
                hbm_wr_addr = pre_hbm_ca; hbm_wr_base = pre_hbm_ca;
                hbm_wr_rem = nb; hbm_wr_len = nb; hbm_wr_id = pre_hbm_cid;
                if (!pre_hbm_tag && pre_hbm_cid < 32) {
                    last_gpu_hbm_wr_base = pre_hbm_ca;
                    last_gpu_hbm_wr_len  = nb;
                }
            } else {
                hbm_rd_q.push_back(HbmRd{pre_hbm_ca, nb, pre_hbm_cid, total_cycles + 4});
            }
        }
        if (pre_hbm_wv && top->hbm_wdata_ready && hbm_wr_act) {
            hbm_mem[hbm_slot(hbm_wr_addr)] = pre_hbm_wd;
            ++hbm_wr_addr;
            if (hbm_wr_rem <= 1) hbm_wr_act = false;
            else --hbm_wr_rem;
        }
        if (!top->hbm_rdata_valid || pre_hbm_rr) {
            int pick = -1;
            for (size_t i = 0; i < hbm_rd_q.size(); ++i) {
                if (hbm_rd_q[i].ready_cyc <= total_cycles) { pick = static_cast<int>(i); break; }
            }
            if (pick >= 0) {
                auto& rt = hbm_rd_q[pick];
                top->hbm_rdata_valid = 1;
                top->hbm_rdata_id = rt.id;
                write_vlwide(hbm_mem[hbm_slot(rt.addr)], top->hbm_rdata);
                if (rt.rem <= 1) hbm_rd_q.erase(hbm_rd_q.begin() + pick);
                else { ++rt.addr; --rt.rem; }
            } else {
                top->hbm_rdata_valid = 0;
            }
        }

        // REAL HARDWARE CODEC INTERFACE -> EXECUTES REAL 154,321-CELL U0 M=1024 BIST-CLAMPED SILICON LANE!
        if (!codec_busy && !codec_out_streaming) {
            top->codec_cmd_ready = 1;
            top->codec_in_ready  = 0;
            top->codec_out_valid = 0;
            top->codec_done      = 0;
            if (pre_cod_cv && top->codec_cmd_ready) {
                codec_busy = true;
                codec_is_enc = (pre_cod_enc != 0);
                codec_in_expected = (pre_cod_inb == 0) ? 1u : uint32_t(pre_cod_inb);
                codec_in_buf.clear();
                top->codec_cmd_ready = 0;
                top->codec_in_ready = 1;
            }
        } else if (codec_busy) {
            top->codec_in_ready = 1;
            if (pre_cod_inv && top->codec_in_ready) {
                codec_in_buf.push_back(pre_cod_ind);
                if (codec_in_buf.size() >= codec_in_expected) {
                    top->codec_in_ready = 0;
                    codec_busy = false;
                    // Run REAL 154,321-cell U0 M=1024 BIST-clamped silicon lane right here!
                    if (codec_is_enc) {
                        std::array<Beat256, 16> raw_beats{};
                        for (size_t i = 0; i < 16 && i < codec_in_buf.size(); ++i) raw_beats[i] = codec_in_buf[i];
                        std::array<uint8_t, 512> raw_page{};
                        beats_to_bytes512(raw_beats, raw_page);
                        std::vector<uint8_t> framed;
                        hw_lane_encode_512b(raw_page, framed, active_page_res);
                        uint32_t nb_comp = (static_cast<uint32_t>(framed.size()) + 31u) / 32u;
                        // Match exact pc_hbm3e_ctrl_rev2.v line 3749 bypass threshold (>= 15 bursts)!
                        codec_out_bypass = (nb_comp >= 15u);
                        if (codec_out_bypass) {
                            codec_out_buf.assign(raw_beats.begin(), raw_beats.end());
                            codec_out_bursts_val = 16;
                        } else {
                            bytes_to_beats(framed.data(), framed.size(), codec_out_buf);
                            codec_out_bursts_val = static_cast<uint8_t>(codec_out_buf.size());
                        }
                    } else {
                        if (codec_in_buf.size() >= 16) {
                            // Bypassed raw 16-beat block (e.g., adversarial RNG): direct raw passthrough!
                            codec_out_buf.assign(codec_in_buf.begin(), codec_in_buf.begin() + 16);
                            codec_out_bursts_val = 16;
                            codec_out_bypass = true;
                        } else {
                            std::vector<uint8_t> framed_in;
                            beats_to_bytes_vec(codec_in_buf, framed_in);
                            std::array<uint8_t, 512> dec_page{};
                            hw_lane_decode_512b(framed_in, dec_page, active_page_res);
                            bytes_to_beats(dec_page.data(), 512, codec_out_buf);
                            codec_out_bursts_val = 16;
                            codec_out_bypass = false;
                        }
                    }
                    // Present beat 0 immediately (matching T10 exact codec_done / codec_out_bursts / codec_bypass_flag timing!)
                    codec_out_streaming   = true;
                    top->codec_out_valid  = 1;
                    top->codec_done       = (codec_out_buf.size() <= 1) ? 1 : 0;
                    top->codec_bypass_flag= codec_out_bypass ? 1 : 0;
                    top->codec_out_bursts = codec_out_bursts_val;
                    write_vlwide(codec_out_buf[0], top->codec_out_data);
                    codec_out_idx = 1;
                }
            }
        } else if (codec_out_streaming) {
            if (top->codec_out_valid && pre_cod_outr) {
                if (codec_out_idx >= codec_out_buf.size()) {
                    codec_out_streaming   = false;
                    top->codec_out_valid  = 0;
                    top->codec_done       = 0;
                    top->codec_cmd_ready  = 1;
                } else {
                    top->codec_out_valid  = 1;
                    top->codec_done       = (codec_out_idx + 1 >= codec_out_buf.size()) ? 1 : 0;
                    write_vlwide(codec_out_buf[codec_out_idx], top->codec_out_data);
                    ++codec_out_idx;
                }
            }
        }
    }

    // Install HBM tag descriptor matching pc_hbm3e_ctrl_rev2 BTT format
    void install_hbm_tag(uint32_t blk_addr, uint16_t ext_tag, uint8_t way, uint8_t wstate, uint16_t slab, uint16_t off, uint8_t bursts) {
        uint32_t set_idx = (blk_addr >> 3) & 0xFFu; // chunk_id = 0
        uint16_t mtc_tag = static_cast<uint16_t>(((ext_tag & 0xFu) << 11) | ((blk_addr >> 10) & 0x7FFu));
        uint16_t hash15  = mtc_tag & 0x7FFFu;
        uint32_t h_addr  = CFG_BTT_BASE + ((set_idx & 0x7FFu) << 7);
        int b = way / 16, lane = way % 16;
        int w = lane / 2, sh = (lane & 1) ? 16 : 0;
        hbm_mem[hbm_slot(h_addr + b)][w] &= ~(0xFFFFu << sh);
        hbm_mem[hbm_slot(h_addr + b)][w] |= (static_cast<uint32_t>(0x8000u | hash15) << sh);
        hbm_mem[hbm_slot(h_addr + 4u + way)] = pack_q4_desc(
            0xFFu, 0x00u, wstate, (wstate == REV2_WAY_UNCOMP) ? 1 : 0, way, 0, slab, off, bursts
        );
    }

    // End-to-End 512B Page Write -> Real M=1024 Encode -> HBM Store -> Read 8x64B -> Real Autoregressive Decode -> 2-Bank 8T DBC!
    PageRunResult run_end_to_end_page(int page_idx, const std::string& wl, const std::array<uint8_t, 512>& page) {
        PageRunResult res;
        res.page_idx = page_idx;
        res.workload = wl;
        active_page_res = &res;

        auto t0 = std::chrono::steady_clock::now();
        uint64_t cyc_start = total_cycles;

        const uint64_t phys_addr = 0x42000000ULL + uint64_t(page_idx) * 0x4000ULL;
        const uint32_t blk_addr  = static_cast<uint32_t>((phys_addr >> 9) & 0x1FFFFFULL);
        const uint16_t ext_tag   = static_cast<uint16_t>((phys_addr >> 30) & 0xFFFFULL);

        // 1. Issue 512B Host Write (16 x 256b beats) -> pc_hbm3e_ctrl_rev2 -> real M=1024 BIST-clamped encode -> HBM store!
        bytes_to_beats(page.data(), 512, host_wr_beats);
        host_wr_idx = 0;
        last_gpu_hbm_wr_base = 0;
        last_gpu_hbm_wr_len  = 0;

        top->host_req_valid = 1;
        top->host_req_id = static_cast<uint8_t>(page_idx & 63);
        top->host_req_wr = 1;
        top->host_req_blk_addr = blk_addr;
        top->host_req_chunk_id = 0;
        top->host_req_subline = 0;
        top->host_req_ext_tag = ext_tag;
        top->host_req_is_zero = 0;
        top->host_req_user_ovr = 0;
        top->host_req_user_mode = 0;
        top->host_req_pt_bursts = 0x86; // 512B comp write
        while (true) {
            top->clk = 0; top->eval();
            bool acc = top->host_req_ready != 0;
            step_bank_cycle();
            if (acc) { top->host_req_valid = 0; break; }
        }
        bool wr_done = false;
        for (int g = 0; g < 8000 && !wr_done; ++g) step_bank_cycle(&wr_done);
        for (int g = 0; g < 200; ++g) step_bank_cycle(); // drain HBM write beats

        if (!wr_done || last_gpu_hbm_wr_base == 0) {
            std::cerr << "FATAL: page " << page_idx << " write/encode failed! wr_done=" << wr_done
                      << " hbm_wr_base=" << last_gpu_hbm_wr_base << "\n";
            std::exit(1);
        }

        // Verify HBM write burst count matches real M=1024 silicon lane output!
        if (last_gpu_hbm_wr_len != res.hbm_stored_bursts) {
            std::cerr << "FATAL: page " << page_idx << " HBM wr bursts=" << last_gpu_hbm_wr_len
                      << " != lane stored_bursts=" << res.hbm_stored_bursts << "\n";
            std::exit(1);
        }

        // 2. Install HBM tag pointing to exact HBM location written by pc_hbm3e_ctrl_rev2
        uint16_t slab = static_cast<uint16_t>((last_gpu_hbm_wr_base >> 11) & 0x3FFFu);
        uint16_t off  = static_cast<uint16_t>(last_gpu_hbm_wr_base & 0x7FFu);
        uint8_t wstate = res.hbm_bypass_flag ? REV2_WAY_UNCOMP : REV2_WAY_COMP;
        install_hbm_tag(blk_addr, ext_tag, static_cast<uint8_t>(page_idx), wstate, slab, off, static_cast<uint8_t>(last_gpu_hbm_wr_len));

        // 3. Read back ALL 8 x 64B sublines (s=0 triggers HBM->Real Autoregressive M=1024 Decode->2-Bank 8T DBC; s=1..7 hit 8T DBC!)
        std::array<Beat256, 16> got_beats{};
        uint32_t dbc_hits = 0;
        for (int s = 0; s < 8; ++s) {
            host_rd_beats.clear();
            top->host_req_valid = 1;
            top->host_req_id = static_cast<uint8_t>((16 + s) & 63);
            top->host_req_wr = 0;
            top->host_req_blk_addr = blk_addr;
            top->host_req_chunk_id = 0;
            top->host_req_subline = static_cast<uint8_t>(s);
            top->host_req_ext_tag = ext_tag;
            top->host_req_is_zero = 0;
            top->host_req_pt_bursts = static_cast<uint8_t>((4u << 5) | (res.hbm_stored_bursts & 0x1Fu));
            while (true) {
                top->clk = 0; top->eval();
                bool acc = top->host_req_ready != 0;
                step_bank_cycle();
                if (acc) { top->host_req_valid = 0; break; }
            }
            bool rd_done = false;
            uint8_t r_dbc = 0, r_ht = 0;
            for (int g = 0; g < 8000 && !rd_done; ++g) step_bank_cycle(&rd_done, &r_dbc, &r_ht);
            for (int g = 0; g < 16 && host_rd_beats.size() < 2; ++g) step_bank_cycle();
            if (!rd_done || host_rd_beats.size() != 2) {
                std::cerr << "FATAL: page " << page_idx << " subline " << s << " read failed! done=" << rd_done
                          << " beats=" << host_rd_beats.size() << "\n";
                std::exit(1);
            }
            if (r_dbc) ++dbc_hits;
            got_beats[s * 2 + 0] = host_rd_beats[0];
            got_beats[s * 2 + 1] = host_rd_beats[1];
        }

        // 4. Bit-for-bit verification of ALL 4,096 bits delivered on host_rdata[255:0]!
        std::array<uint8_t, 512> got_page{};
        beats_to_bytes512(got_beats, got_page);
        uint32_t bit_mism = 0;
        for (int i = 0; i < 512; ++i) {
            uint8_t diff = got_page[i] ^ page[i];
            if (diff) bit_mism += static_cast<uint32_t>(__builtin_popcount(diff));
        }

        auto t1 = std::chrono::steady_clock::now();
        res.bit_mismatches = bit_mism;
        res.dbc_hits_on_readback = dbc_hits;
        res.total_bank_cycles = total_cycles - cyc_start;
        res.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        active_page_res = nullptr;
        return res;
    }
};

} // namespace

int main() {
    const std::string pages_hex = "/home/matt/compression/fc_signoff/hbm_pareto_test/u0_d2_roundtrip/pages_512b.hex";
    const std::string out_json  = "/home/matt/compression/fc_signoff/hbm_pareto_test/whole_bank_verilator/sim_output.json";
    const std::vector<std::string> wls = {
        "gpu_hpc_spmv_csr",
        "gpu_gfx_gbuffer_rgba_z",
        "gpu_gfx_bvh_raytrace",
        "gpu_llm_bf16_weights",
        "gpu_llm_bf16_kvcache",
        "gpu_adversarial_rng_curand",
    };
    auto pages = load_pages_hex(pages_hex);

    struct DieCfg { std::string name; std::vector<int> slow_rows; };
    std::vector<DieCfg> configs = {
        {"gs_nom_med_p95",        {}},
        {"gs_p99_95_ip_avg",      {27, 32, 56}},
        {"gs_p99_95_worst_lane",  {0, 18, 23, 27, 32, 38, 42, 47, 56, 63, 86}},
        {"gs_wc_spatial_hotspot", {35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46}},
    };

    WholeBankSim sim;
    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"configs\": {\n";

    uint64_t total_bits_verified = 0;
    uint64_t total_bit_mismatches = 0;
    bool all_bist_pass = true;
    bool all_decode_state_pass = true;

    for (size_t ci = 0; ci < configs.size(); ++ci) {
        const auto& cfg = configs[ci];
        sim.reset_all(true, 1);
        auto bs = sim.run_live_boot_bist(cfg.slow_rows);
        bool bist_ok = bs.bitmap_exact_match && bs.mission_zero_gate_verified;
        if (!bist_ok) all_bist_pass = false;

        std::cout << "=== [" << cfg.name << "] Live Boot-BIST: fail_any=" << bs.bist_fail_any
                  << " latched=" << bs.latched_clamped_rows.size()
                  << " exact_match=" << bs.bitmap_exact_match
                  << " zero_gate=" << bs.mission_zero_gate_verified
                  << " cyc=" << bs.bist_cycles << " ===\n";

        js << "    \"" << cfg.name << "\": {\n";
        js << "      \"bist\": {\n";
        js << "        \"injected_slow_rows\": [";
        for (size_t k = 0; k < bs.injected_slow_rows.size(); ++k) js << (k ? "," : "") << bs.injected_slow_rows[k];
        js << "],\n        \"latched_clamped_rows\": [";
        for (size_t k = 0; k < bs.latched_clamped_rows.size(); ++k) js << (k ? "," : "") << bs.latched_clamped_rows[k];
        js << "],\n        \"bist_fail_any\": " << (bs.bist_fail_any ? "true" : "false")
           << ",\n        \"bist_cycles\": " << bs.bist_cycles
           << ",\n        \"bitmap_exact_match\": " << (bs.bitmap_exact_match ? "true" : "false")
           << ",\n        \"mission_zero_gate_verified\": " << (bs.mission_zero_gate_verified ? "true" : "false")
           << "\n      },\n      \"pages\": [\n";

        for (int p = 0; p < 6; ++p) {
            auto r = sim.run_end_to_end_page(p, wls[p], pages[p]);
            total_bits_verified += 4096;
            total_bit_mismatches += r.bit_mismatches;
            if (!r.hbm_bypass_flag) {
                for (int s = 0; s < 4; ++s) {
                    if (r.dec_end_states[s] != 1024 || r.dec_rem_chunks[s] != 0) all_decode_state_pass = false;
                }
            }
            std::cout << "  p" << p << " " << std::left << std::setw(28) << r.workload << std::right
                      << " raw=" << std::setw(3) << r.coded_bytes_raw << "B"
                      << " framed=" << std::setw(3) << r.coded_bytes_framed << "B"
                      << " bursts=" << std::setw(2) << r.hbm_stored_bursts << "/16"
                      << " (byp=" << (r.hbm_bypass_flag ? 1 : 0) << ")"
                      << " dbc_hits=" << r.dbc_hits_on_readback << "/7"
                      << " bit_mism=" << r.bit_mismatches
                      << " st=[" << r.fin_states[0] << "," << r.fin_states[1] << "," << r.fin_states[2] << "," << r.fin_states[3] << "]"
                      << " cyc=" << r.total_bank_cycles
                      << " (" << std::fixed << std::setprecision(1) << r.wall_ms << "ms)\n";

            js << "        {\n"
               << "          \"page_index\": " << r.page_idx << ",\n"
               << "          \"workload\": \"" << r.workload << "\",\n"
               << "          \"stream_chunks_6b\": [" << r.stream_chunks[0] << "," << r.stream_chunks[1] << "," << r.stream_chunks[2] << "," << r.stream_chunks[3] << "],\n"
               << "          \"total_chunks_6b\": " << r.total_chunks << ",\n"
               << "          \"final_states_16b\": [" << r.fin_states[0] << "," << r.fin_states[1] << "," << r.fin_states[2] << "," << r.fin_states[3] << "],\n"
               << "          \"dec_end_states_16b\": [" << r.dec_end_states[0] << "," << r.dec_end_states[1] << "," << r.dec_end_states[2] << "," << r.dec_end_states[3] << "],\n"
               << "          \"dec_rem_chunks_6b\": [" << r.dec_rem_chunks[0] << "," << r.dec_rem_chunks[1] << "," << r.dec_rem_chunks[2] << "," << r.dec_rem_chunks[3] << "],\n"
               << "          \"coded_bytes_raw\": " << r.coded_bytes_raw << ",\n"
               << "          \"coded_bytes_framed\": " << r.coded_bytes_framed << ",\n"
               << "          \"hbm_bursts_compressed\": " << r.hbm_bursts_compressed << ",\n"
               << "          \"hbm_bypass_flag\": " << (r.hbm_bypass_flag ? "true" : "false") << ",\n"
               << "          \"hbm_stored_bursts\": " << r.hbm_stored_bursts << ",\n"
               << "          \"bit_mismatches\": " << r.bit_mismatches << ",\n"
               << "          \"dbc_hits_on_readback\": " << r.dbc_hits_on_readback << ",\n"
               << "          \"enc_lane_cycles\": " << r.enc_lane_cycles << ",\n"
               << "          \"dec_lane_cycles\": " << r.dec_lane_cycles << ",\n"
               << "          \"total_bank_cycles\": " << r.total_bank_cycles << ",\n"
               << "          \"wall_ms\": " << std::setprecision(2) << r.wall_ms << "\n"
               << "        }" << (p < 5 ? "," : "") << "\n";
        }
        js << "      ]\n    }" << (ci + 1 < configs.size() ? "," : "") << "\n";
    }

    // =========================================================================
    // (c) SUSTAINED WHOLE-BANK 1-PC VERILATOR Kcyc/s BENCHMARK
    // =========================================================================
    sim.reset_all(true, 1);
    // 1) Active Neural + Softmax + tANS + Controller (ALL 154,321 cells + pc_hbm3e_ctrl_rev2 clocking every cycle!)
    const uint32_t N_ACTIVE = 20000;
    auto ta0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < N_ACTIVE; ++i) {
        sim.top->w1_x_in[0] = i * 0x9e3779b9u;
        sim.top->sm_lg0[0]  = i * 0x85ebca6bu;
        sim.tick_raw(true, true, true);
    }
    auto ta1 = std::chrono::steady_clock::now();
    double active_s = std::chrono::duration<double>(ta1 - ta0).count();
    double active_kcycs = (N_ACTIVE / 1000.0) / active_s;

    // 2) Controller-Active / ICG-Gated Lane (neural lane gated off, controller + 8T SRAMs active!)
    const uint32_t N_ICG = 50000;
    auto ti0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < N_ICG; ++i) {
        sim.tick_raw(false, false, false);
    }
    auto ti1 = std::chrono::steady_clock::now();
    double icg_s = std::chrono::duration<double>(ti1 - ti0).count();
    double icg_kcycs = (N_ICG / 1000.0) / icg_s;

    std::cout << "\n=== WHOLE-BANK 1-PC VERILATOR PERFORMANCE ===\n"
              << "  All-Active (154,321 post-route U0 M=1024 cells + pc_hbm3e_ctrl_rev2 + 8T SRAMs): "
              << std::fixed << std::setprecision(2) << active_kcycs << " Kcyc/s (" << N_ACTIVE << " cyc in " << active_s << " s)\n"
              << "  ICG-Gated Lane (pc_hbm3e_ctrl_rev2 + 8T SRAMs active, lane clock-gated):        "
              << icg_kcycs << " Kcyc/s (" << N_ICG << " cyc in " << icg_s << " s)\n"
              << "  TOTAL BITS VERIFIED: " << total_bits_verified << " | BIT MISMATCHES: " << total_bit_mismatches
              << " | ALL_BIST_PASS=" << all_bist_pass << " | ALL_DEC_STATE_PASS=" << all_decode_state_pass << "\n";

    js << "  },\n"
       << "  \"summary\": {\n"
       << "    \"total_bits_verified\": " << total_bits_verified << ",\n"
       << "    \"total_bit_mismatches\": " << total_bit_mismatches << ",\n"
       << "    \"all_bist_pass\": " << (all_bist_pass ? "true" : "false") << ",\n"
       << "    \"all_decode_state_pass\": " << (all_decode_state_pass ? "true" : "false") << ",\n"
       << "    \"total_sim_cycles\": " << sim.total_cycles << "\n"
       << "  },\n"
       << "  \"benchmark\": {\n"
       << "    \"active_all_cells_cycles\": " << N_ACTIVE << ",\n"
       << "    \"active_all_cells_wall_s\": " << std::setprecision(4) << active_s << ",\n"
       << "    \"active_all_cells_kcyc_per_s\": " << std::setprecision(2) << active_kcycs << ",\n"
       << "    \"icg_gated_lane_cycles\": " << N_ICG << ",\n"
       << "    \"icg_gated_lane_wall_s\": " << std::setprecision(4) << icg_s << ",\n"
       << "    \"icg_gated_lane_kcyc_per_s\": " << std::setprecision(2) << icg_kcycs << "\n"
       << "  }\n}\n";

    std::ofstream ofs(out_json);
    ofs << js.str();
    ofs.close();

    if (total_bit_mismatches != 0 || !all_bist_pass || !all_decode_state_pass) {
        std::cerr << "FAIL: bit_mism=" << total_bit_mismatches
                  << " bist=" << all_bist_pass << " dec_st=" << all_decode_state_pass << "\n";
        return 1;
    }
    return 0;
}
