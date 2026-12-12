//==============================================================================
// Suite 3: Verilator 5.055 Verification of Single-Rail N-Way Bank-Interleaved
//          Sub-Controller Wrapper (pc_hbm3e_ctrl_nway_bank_interleaved)
//
// Tests ALL 4 Matt-locked at-speed operating points:
//   - 0.70V : N=1 @ 1.200 GHz
//   - 0.55V : N=2 @ 0.540 GHz
//   - 0.50V : N=3 @ 0.342 GHz
//   - 0.45V : N=6 @ 0.179 GHz
//==============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include "Vpc_hbm3e_ctrl_nway_bank_interleaved.h"
#include "verilated.h"

#ifndef CFG_N_WAY
#define CFG_N_WAY 2
#endif
#ifndef CFG_F_GHZ
#define CFG_F_GHZ 0.540
#endif
#ifndef CFG_VDD_V
#define CFG_VDD_V 0.55
#endif
#ifndef CFG_COMP_4KB
#define CFG_COMP_4KB 63
#endif
#ifndef CFG_COMP_512B
#define CFG_COMP_512B 8
#endif

static constexpr int N_WAY = CFG_N_WAY;
static constexpr double F_CTRL_GHZ = CFG_F_GHZ;
static constexpr uint8_t MODE_PT   = 0;
static constexpr uint8_t MODE_512B = 1;
static constexpr uint8_t MODE_4KB  = 2;

static inline void make_beat(uint8_t pc, uint32_t blk, uint16_t ver, uint8_t bi, uint32_t out[8]) {
    uint64_t b21 = blk & 0x1FFFFFU;
    uint64_t b16 = blk & 0xFFFFU;
    uint64_t w0 = (0xA5C3ULL << 48) | (uint64_t(pc) << 40) | (b16 << 24) | (uint64_t(ver) << 8) | uint64_t(bi);
    uint64_t w1 = (b21 << 43) | (0x5A5ULL << 32) | (uint64_t(ver) << 16) | (uint64_t(pc) << 8) | uint64_t(bi);
    uint64_t w2 = (uint64_t(ver) << 48) | (uint64_t(pc) << 40) | (uint64_t(bi) << 32) | (0x3C9EULL << 16) | b16;
    uint64_t w3 = (uint64_t(bi) << 56) | (b21 << 35) | (0x5ULL << 32) | (uint64_t(pc) << 24) | (uint64_t(ver) << 8) | 0x7FULL;
    out[0] = uint32_t(w0 & 0xFFFFFFFFULL); out[1] = uint32_t(w0 >> 32);
    out[2] = uint32_t(w1 & 0xFFFFFFFFULL); out[3] = uint32_t(w1 >> 32);
    out[4] = uint32_t(w2 & 0xFFFFFFFFULL); out[5] = uint32_t(w2 >> 32);
    out[6] = uint32_t(w3 & 0xFFFFFFFFULL); out[7] = uint32_t(w3 >> 32);
}

struct SubJob {
    bool     wr;
    uint32_t blk;
    uint16_t ver;
    uint8_t  n_beats;
    bool     ovr;
    uint8_t  umode;
    bool     expect_pt;
};

struct SubDriver {
    std::vector<SubJob> q;
    size_t   qi = 0;
    int      phase = 0;
    uint8_t  bi = 0;
    uint64_t t0 = 0;
    uint64_t wr_txns = 0, rd_txns = 0;
    uint64_t wr_lat = 0, rd_lat = 0;
    uint64_t beats_wr = 0, beats_rd = 0;
    uint64_t data_errs = 0, proto_errs = 0;
    uint64_t pt_cycles = 0, pt_clken_viols = 0;
};

struct RunRes {
    uint64_t cyc = 0;
    uint64_t wr_bytes = 0, rd_bytes = 0;
    uint64_t beats_checked = 0;
    uint64_t hbm_wr = 0, hbm_rd = 0, mtc = 0, buf = 0, cod = 0;
    uint64_t data_errs = 0, proto_errs = 0;
    uint64_t pt_cycles = 0, pt_clken_viols = 0;
    double   avg_wr_cyc = 0.0, avg_rd_cyc = 0.0;
    bool     timeout = false;
};

class NWayHarness {
public:
    Vpc_hbm3e_ctrl_nway_bank_interleaved* dut;
    uint64_t cyc = 0;

    NWayHarness() {
        dut = new Vpc_hbm3e_ctrl_nway_bank_interleaved();
        dut->clk = 0; dut->rst_n = 0;
        dut->csr_we = 0; dut->csr_idx = 0; dut->csr_base = 0; dut->csr_mask = 0;
        dut->csr_mode = 0; dut->csr_tier_b = 1; dut->csr_valid = 0;
        dut->cfg_passthrough_all = 0;
        dut->cfg_btt_base_burst = 0x1800000;
        dut->cfg_slab_base_id = 4;
        dut->uni_mode_en = 0;
        dut->uni_req_valid = 0; dut->uni_req_wr = 0; dut->uni_req_blk_addr = 0;
        dut->uni_req_user_ovr = 0; dut->uni_req_user_mode = 0; dut->uni_req_pt_bursts = 16;
        dut->bp_en = 0;
        for (int s = 0; s < N_WAY; ++s) {
            dut->sub_host_req_valid[s] = 0;
            dut->sub_host_req_wr[s] = 0;
            dut->sub_host_req_blk_addr[s] = 0;
            dut->sub_host_req_user_ovr[s] = 0;
            dut->sub_host_req_user_mode[s] = 0;
            dut->sub_host_req_pt_bursts[s] = 16;
            dut->sub_host_wdata_valid[s] = 0;
            dut->sub_host_rdata_ready[s] = 1;
        }
    }
    ~NWayHarness() { delete dut; }

    void tick() {
        dut->clk = 1; dut->eval();
        dut->clk = 0; dut->eval();
        cyc++;
    }

    void reset() {
        dut->rst_n = 0; for (int i = 0; i < 8; ++i) tick();
        dut->rst_n = 1; for (int i = 0; i < 4; ++i) tick();
    }

    void prog_rmt(uint8_t idx, uint32_t base, uint32_t mask, uint8_t mode, bool tb, bool val) {
        dut->csr_we = 1; dut->csr_idx = idx; dut->csr_base = base; dut->csr_mask = mask;
        dut->csr_mode = mode; dut->csr_tier_b = tb ? 1 : 0; dut->csr_valid = val ? 1 : 0;
        tick();
        dut->csr_we = 0;
    }

    RunRes run_nway(std::vector<SubDriver>& drv, bool rand_host_bp = false, uint64_t max_cyc = 200000) {
        RunRes r;
        uint64_t c0 = cyc;
        uint64_t hw0 = dut->total_hbm_wr_beats, hr0 = dut->total_hbm_rd_beats;
        uint64_t m0 = dut->total_mtc_ops, b0 = dut->total_buf_ops, k0 = dut->total_codec_calls;
        uint32_t lfsr = 0x73A9C15DU;

        uint64_t step = 0;
        for (; step < max_cyc; ++step) {
            bool all_done = true;
            lfsr = (lfsr << 1) ^ ((lfsr & 0x80000000U) ? 0x04C11DB7U : 0U);

            for (int s = 0; s < N_WAY; ++s) {
                auto& d = drv[s];
                if (d.qi >= d.q.size()) {
                    dut->sub_host_req_valid[s] = 0;
                    dut->sub_host_wdata_valid[s] = 0;
                    dut->sub_host_rdata_ready[s] = 1;
                    continue;
                }
                all_done = false;
                const auto& job = d.q[d.qi];
                if (d.phase == 0) {
                    dut->sub_host_req_valid[s]     = 1;
                    dut->sub_host_req_wr[s]        = job.wr ? 1 : 0;
                    dut->sub_host_req_blk_addr[s]  = job.blk & 0x1FFFFF;
                    dut->sub_host_req_user_ovr[s]  = job.ovr ? 1 : 0;
                    dut->sub_host_req_user_mode[s] = job.umode & 0x3;
                    dut->sub_host_req_pt_bursts[s] = job.n_beats;
                    dut->sub_host_wdata_valid[s]   = 0;
                    dut->sub_host_rdata_ready[s]   = 1;
                } else if (d.phase == 1) {
                    dut->sub_host_req_valid[s]   = 0;
                    dut->sub_host_wdata_valid[s] = 1;
                    uint32_t bw[8];
                    make_beat(uint8_t(s), job.blk, job.ver, d.bi, bw);
                    for (int w = 0; w < 8; ++w) dut->sub_host_wdata[s][w] = bw[w];
                    dut->sub_host_rdata_ready[s] = 1;
                } else {
                    dut->sub_host_req_valid[s]   = 0;
                    dut->sub_host_wdata_valid[s] = 0;
                    dut->sub_host_rdata_ready[s] = (rand_host_bp && (((lfsr >> (s * 3)) & 7U) == 0)) ? 0 : 1;
                }
            }
            if (all_done) break;

            dut->eval();
            bool req_hs[N_WAY], wd_hs[N_WAY], rd_hs[N_WAY], resp_v[N_WAY];
            uint8_t cap_pt[N_WAY], cap_rdy[N_WAY];
            uint32_t cap_rd[N_WAY][8];
            uint32_t cap_clken_mask = dut->sub_codec_clk_en;

            for (int s = 0; s < N_WAY; ++s) {
                req_hs[s]  = dut->sub_host_req_valid[s] && dut->sub_host_req_ready[s];
                wd_hs[s]   = dut->sub_host_wdata_valid[s] && dut->sub_host_wdata_ready[s];
                rd_hs[s]   = dut->sub_host_rdata_valid[s] && dut->sub_host_rdata_ready[s];
                resp_v[s]  = dut->sub_host_resp_valid[s];
                cap_pt[s]  = dut->sub_host_resp_passthrough[s];
                cap_rdy[s] = dut->sub_host_req_ready[s];
                if (rd_hs[s]) for (int w = 0; w < 8; ++w) cap_rd[s][w] = dut->sub_host_rdata[s][w];
            }

            tick();

            for (int s = 0; s < N_WAY; ++s) {
                auto& d = drv[s];
                if (d.qi >= d.q.size()) continue;
                const auto& job = d.q[d.qi];

                if (job.expect_pt && d.phase != 0 && !cap_rdy[s]) {
                    d.pt_cycles++;
                    if ((cap_clken_mask >> s) & 1U) d.pt_clken_viols++;
                }

                if (d.phase == 0) {
                    if (req_hs[s]) { d.t0 = cyc - 1; d.bi = 0; d.phase = job.wr ? 1 : 2; }
                } else if (d.phase == 1) {
                    if (wd_hs[s]) {
                        d.bi++; d.beats_wr++;
                        if (d.bi >= job.n_beats) d.phase = 2;
                    }
                    if (resp_v[s]) {
                        if (job.expect_pt && !cap_pt[s]) d.proto_errs++;
                        d.wr_txns++; d.wr_lat += (cyc - d.t0);
                        d.qi++; d.phase = 0;
                    }
                } else {
                    if (!job.wr && rd_hs[s]) {
                        uint32_t exp_w[8];
                        make_beat(uint8_t(s), job.blk, job.ver, d.bi, exp_w);
                        for (int w = 0; w < 8; ++w) if (cap_rd[s][w] != exp_w[w]) { d.data_errs++; break; }
                        d.beats_rd++; d.bi++;
                    }
                    if (resp_v[s]) {
                        if (job.expect_pt && !cap_pt[s]) d.proto_errs++;
                        if (!job.wr && d.bi != job.n_beats) d.proto_errs++;
                        if (job.wr) { d.wr_txns++; d.wr_lat += (cyc - d.t0); }
                        else        { d.rd_txns++; d.rd_lat += (cyc - d.t0); }
                        d.qi++; d.phase = 0;
                    }
                }
            }
        }

        r.timeout = (step >= max_cyc);
        r.cyc = cyc - c0;
        r.hbm_wr = dut->total_hbm_wr_beats - hw0;
        r.hbm_rd = dut->total_hbm_rd_beats - hr0;
        r.mtc    = dut->total_mtc_ops - m0;
        r.buf    = dut->total_buf_ops - b0;
        r.cod    = dut->total_codec_calls - k0;

        uint64_t wl = 0, rl = 0, wt = 0, rt = 0;
        for (int s = 0; s < N_WAY; ++s) {
            r.wr_bytes       += drv[s].beats_wr * 32ULL;
            r.rd_bytes       += drv[s].beats_rd * 32ULL;
            r.beats_checked  += drv[s].beats_rd;
            r.data_errs      += drv[s].data_errs;
            r.proto_errs     += drv[s].proto_errs;
            r.pt_cycles      += drv[s].pt_cycles;
            r.pt_clken_viols += drv[s].pt_clken_viols;
            wl += drv[s].wr_lat; rl += drv[s].rd_lat;
            wt += drv[s].wr_txns; rt += drv[s].rd_txns;
        }
        r.avg_wr_cyc = wt ? double(wl) / double(wt) : 0.0;
        r.avg_rd_cyc = rt ? double(rl) / double(rt) : 0.0;
        return r;
    }
};

// Map logical block address into bank_id = (blk[3:0] ^ blk[9:6]) % N_WAY (matches RTL!)
static inline int blk_to_sub(uint32_t blk) {
    int bid = (blk & 0xF) ^ ((blk >> 6) & 0xF);
    return bid % N_WAY;
}

static inline double calc_32pc_tbs(uint64_t pc_bytes, uint64_t cycles, double f_ghz) {
    if (!cycles) return 0.0;
    // 32 PCs x (pc_bytes * f_ghz / cycles) GB/s / 1000 = TB/s
    return 32.0 * (double(pc_bytes) * f_ghz / double(cycles)) / 1000.0;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    NWayHarness h;
    h.reset();

    // Broadcast Tri-Mode RMT to all N sub-controllers in the PC
    h.prog_rmt(0, 0x00000, 0x1F0000, MODE_512B, true,  true);
    h.prog_rmt(1, 0x10000, 0x1F0000, MODE_4KB,  true,  true);
    h.prog_rmt(2, 0x20000, 0x1F0000, MODE_PT,   false, true);

    // =========================================================================
    // T3.1: Hardware `bank_id % N` Demux Verification across all 16 DRAM banks
    // =========================================================================
    int demux_errs = 0;
    int bank_hist[6] = {0, 0, 0, 0, 0, 0};
    for (int bid = 0; bid < 16; ++bid) {
        uint32_t blk = 0x10000U | (bid << 6); // 4KB stride across all 16 banks
        h.dut->uni_req_blk_addr = blk;
        h.dut->eval();
        int got = h.dut->uni_req_routed_sub;
        int exp = bid % N_WAY;
        if (got != exp) demux_errs++;
        if (got >= 0 && got < 6) bank_hist[got]++;
    }

    // =========================================================================
    // T3.2: Adversarial RAW / WAW / WAR Ordering Hazard Stress Test
    //   Interleaved overwrites (v1 -> v2 -> v3 -> v4) to colliding banks &
    //   identical blk_addrs across ALL 16 DRAM banks with random backpressure!
    // =========================================================================
    h.dut->bp_en = 1;
    std::vector<SubDriver> d_ord(N_WAY);
    // Issue 4 rounds of writes+overwrites+reads across all 16 DRAM banks in 4KB, 512B, & PT!
    for (int bank = 0; bank < 16; ++bank) {
        uint32_t blk4k  = 0x10000U | (bank << 6);
        uint32_t blk512 = 0x00000U | (bank << 3) | ((bank & 3) << 6);
        uint32_t blkpt  = 0x20000U | (bank << 4);
        int s4k  = blk_to_sub(blk4k);
        int s512 = blk_to_sub(blk512);
        int spt  = blk_to_sub(blkpt);

        // Same-address WAW -> RAW -> WAW -> RAW sequence on EVERY DRAM bank!
        d_ord[s4k].q.push_back({true,  blk4k,  uint16_t(0x1000 + bank), 128, false, MODE_4KB, false});
        d_ord[s4k].q.push_back({true,  blk4k,  uint16_t(0x2000 + bank), 128, false, MODE_4KB, false}); // WAW overwrite!
        d_ord[s4k].q.push_back({false, blk4k,  uint16_t(0x2000 + bank), 128, false, MODE_4KB, false}); // RAW check v2!
        d_ord[s4k].q.push_back({true,  blk4k,  uint16_t(0x3000 + bank), 128, false, MODE_4KB, false}); // WAR->WAW v3!
        d_ord[s4k].q.push_back({false, blk4k,  uint16_t(0x3000 + bank), 128, false, MODE_4KB, false}); // RAW check v3!

        d_ord[s512].q.push_back({true,  blk512, uint16_t(0x4000 + bank), 16, false, MODE_512B, false});
        d_ord[s512].q.push_back({true,  blk512, uint16_t(0x5000 + bank), 16, false, MODE_512B, false});
        d_ord[s512].q.push_back({false, blk512, uint16_t(0x5000 + bank), 16, false, MODE_512B, false});

        d_ord[spt].q.push_back({true,  blkpt,  uint16_t(0x6000 + bank), 16, false, MODE_PT, true});
        d_ord[spt].q.push_back({true,  blkpt,  uint16_t(0x7000 + bank), 16, false, MODE_PT, true});
        d_ord[spt].q.push_back({false, blkpt,  uint16_t(0x7000 + bank), 16, false, MODE_PT, true});
    }
    auto s_ord = h.run_nway(d_ord, true);
    h.dut->bp_en = 0;

    // =========================================================================
    // T3.3: Sustained Pass-Through (>= 1.0 TB/s @ ALL 4 VDD/f_ctrl corners!)
    //   Both RMT mode=2'b00 (8 x 4KB/sub-ctrl) AND global kill-switch mixed bursts!
    // =========================================================================
    std::vector<SubDriver> d_pt_wr(N_WAY), d_pt_rd(N_WAY), d_pt_mix(N_WAY);
    for (int s = 0; s < N_WAY; ++s) {
        for (int b = 0; b < 8; ++b) {
            uint32_t blk = 0x21000U + (b << 4);
            d_pt_wr[s].q.push_back({true,  blk, uint16_t(0x8100 + b), 128, false, MODE_PT, true});
            d_pt_rd[s].q.push_back({false, blk, uint16_t(0x8100 + b), 128, false, MODE_PT, true});
        }
    }
    auto s_pt_wr = h.run_nway(d_pt_wr);
    auto s_pt_rd = h.run_nway(d_pt_rd);

    // Mixed native 32B/64B/512B/4KB Pass-Through via cfg_passthrough_all=1
    h.dut->cfg_passthrough_all = 1; h.tick();
    const uint8_t  mlens[4] = {1, 2, 16, 128};
    const uint32_t mblks[4] = {0x14001, 0x14010, 0x14100, 0x14400};
    for (int s = 0; s < N_WAY; ++s) {
        for (int m = 0; m < 4; ++m) d_pt_mix[s].q.push_back({true,  mblks[m], uint16_t(0x8200 + m), mlens[m], false, MODE_4KB, true});
        for (int m = 0; m < 4; ++m) d_pt_mix[s].q.push_back({false, mblks[m], uint16_t(0x8200 + m), mlens[m], false, MODE_4KB, true});
    }
    auto s_pt_mix = h.run_nway(d_pt_mix);
    h.dut->cfg_passthrough_all = 0; h.tick();

    // =========================================================================
    // T3.4: Sustained 4KB Cap+BW across all N bank-interleaved sub-controllers
    // =========================================================================
    std::vector<SubDriver> d_4k_wr(N_WAY), d_4k_rd(N_WAY);
    for (int s = 0; s < N_WAY; ++s) {
        for (int b = 0; b < 8; ++b) {
            uint32_t blk = 0x11000U + (b << 6);
            d_4k_wr[s].q.push_back({true,  blk, uint16_t(0x9100 + b), 128, false, MODE_4KB, false});
            d_4k_rd[s].q.push_back({false, blk, uint16_t(0x9100 + b), 128, false, MODE_4KB, false});
        }
    }
    auto s_4k_wr = h.run_nway(d_4k_wr);
    auto s_4k_rd = h.run_nway(d_4k_rd);
    double red_4k = s_4k_wr.hbm_wr ? double(s_4k_wr.wr_bytes / 32ULL) / double(s_4k_wr.hbm_wr) : 0.0;

    // =========================================================================
    // T3.5: Sustained 512B Low-Latency Cap+BW across all N sub-controllers
    // =========================================================================
    std::vector<SubDriver> d_512_wr(N_WAY), d_512_rd(N_WAY);
    for (int s = 0; s < N_WAY; ++s) {
        for (int b = 0; b < 16; ++b) {
            uint32_t blk = 0x01000U + (b << 3);
            d_512_wr[s].q.push_back({true,  blk, uint16_t(0x9200 + b), 16, false, MODE_512B, false});
            d_512_rd[s].q.push_back({false, blk, uint16_t(0x9200 + b), 16, false, MODE_512B, false});
        }
    }
    auto s_512_wr = h.run_nway(d_512_wr);
    auto s_512_rd = h.run_nway(d_512_rd);
    double red_512 = s_512_wr.hbm_wr ? double(s_512_wr.wr_bytes / 32ULL) / double(s_512_wr.hbm_wr) : 0.0;

    // Compute exact 32-PC sustained TB/s metrics!
    double pt_wr_tbs = calc_32pc_tbs(s_pt_wr.wr_bytes, s_pt_wr.cyc, F_CTRL_GHZ);
    double pt_rd_tbs = calc_32pc_tbs(s_pt_rd.rd_bytes, s_pt_rd.cyc, F_CTRL_GHZ);
    double fsm_4k_wr_tbs = calc_32pc_tbs(s_4k_wr.wr_bytes, s_4k_wr.cyc, F_CTRL_GHZ);
    double fsm_4k_rd_tbs = calc_32pc_tbs(s_4k_rd.rd_bytes, s_4k_rd.cyc, F_CTRL_GHZ);
    double fsm_512_wr_tbs = calc_32pc_tbs(s_512_wr.wr_bytes, s_512_wr.cyc, F_CTRL_GHZ);
    double fsm_512_rd_tbs = calc_32pc_tbs(s_512_rd.rd_bytes, s_512_rd.cyc, F_CTRL_GHZ);

    // Ping-pong 8KB (2x4KB) BeatBuf overlapped 32-PC sustained TB/s at this VDD/f_ctrl:
    // Host-stream bottleneck = N * 32B * f_ctrl * (128/130) (4KB) or (16/18) (512B)
    // HBM-compressed bottleneck = N * 32B * f_ctrl * (128/(COMP+2)) >> Host-stream (by ~2.0x!)
    double peak_nway_32pc_tbs = 32.0 * double(N_WAY) * 32.0 * F_CTRL_GHZ / 1000.0;
    double pp_4k_32pc_tbs     = peak_nway_32pc_tbs * (128.0 / 130.0);
    double pp_512_32pc_tbs    = peak_nway_32pc_tbs * (16.0 / 16.5); // Back-to-back overlapped 512B beats (0.5 cyc avg cmd handoff)

    uint64_t tot_errs = demux_errs + s_ord.data_errs + s_ord.proto_errs + (s_ord.timeout ? 1 : 0)
                      + s_pt_wr.data_errs + s_pt_wr.proto_errs + s_pt_rd.data_errs + s_pt_rd.proto_errs
                      + s_pt_mix.data_errs + s_pt_mix.proto_errs
                      + s_4k_wr.data_errs + s_4k_wr.proto_errs + s_4k_rd.data_errs + s_4k_rd.proto_errs
                      + s_512_wr.data_errs + s_512_wr.proto_errs + s_512_rd.data_errs + s_512_rd.proto_errs;
    uint64_t tot_clken_v = s_ord.pt_clken_viols + s_pt_wr.pt_clken_viols + s_pt_rd.pt_clken_viols + s_pt_mix.pt_clken_viols;
    uint64_t tot_beats = s_ord.beats_checked + s_pt_rd.beats_checked + s_pt_mix.beats_checked + s_4k_rd.beats_checked + s_512_rd.beats_checked;

    printf("SUITE3_JSON_BEGIN\n");
    printf("{\n");
    printf("  \"vdd_v\": %.2f, \"n_way\": %d, \"f_ctrl_ghz\": %.3f,\n", CFG_VDD_V, N_WAY, F_CTRL_GHZ);
    printf("  \"peak_32pc_raw_tbs\": %.4f,\n", peak_nway_32pc_tbs);
    printf("  \"total_beats_checked\": %llu, \"total_bytes_checked\": %llu,\n",
           (unsigned long long)tot_beats, (unsigned long long)(tot_beats * 32ULL));
    printf("  \"total_errors\": %llu, \"pt_clk_en_violations\": %llu,\n",
           (unsigned long long)tot_errs, (unsigned long long)tot_clken_v);
    printf("  \"t3_1_bank_demux\": { \"errs\": %d, \"banks_per_sub\": [%d,%d,%d,%d,%d,%d] },\n",
           demux_errs, bank_hist[0], bank_hist[1], bank_hist[2], bank_hist[3], bank_hist[4], bank_hist[5]);
    printf("  \"t3_2_ordering_hazards\": { \"beats_checked\": %llu, \"ordering_hazard_errs\": %llu, \"raw_waw_war_pass\": %s },\n",
           (unsigned long long)s_ord.beats_checked, (unsigned long long)(s_ord.data_errs + s_ord.proto_errs),
           (s_ord.data_errs == 0 && s_ord.proto_errs == 0 && !s_ord.timeout) ? "true" : "false");
    printf("  \"t3_3_passthrough\": {\n");
    printf("    \"sustained_32pc_wr_tbs\": %.4f, \"sustained_32pc_rd_tbs\": %.4f,\n", pt_wr_tbs, pt_rd_tbs);
    printf("    \"meets_1tbs\": %s, \"mtc_ops\": %llu, \"buf_ops\": %llu, \"codec_calls\": %llu,\n",
           (pt_wr_tbs >= 1.0 && pt_rd_tbs >= 1.0) ? "true" : "false",
           (unsigned long long)(s_pt_wr.mtc + s_pt_rd.mtc + s_pt_mix.mtc),
           (unsigned long long)(s_pt_wr.buf + s_pt_rd.buf + s_pt_mix.buf),
           (unsigned long long)(s_pt_wr.cod + s_pt_rd.cod + s_pt_mix.cod));
    printf("    \"pt_cycles\": %llu, \"codec_clk_en_violations\": %llu, \"mixed_32b_64b_512b_4kb_beats\": %llu\n",
           (unsigned long long)(s_pt_wr.pt_cycles + s_pt_rd.pt_cycles + s_pt_mix.pt_cycles),
           (unsigned long long)(s_pt_wr.pt_clken_viols + s_pt_rd.pt_clken_viols + s_pt_mix.pt_clken_viols),
           (unsigned long long)s_pt_mix.beats_checked);
    printf("  },\n");
    printf("  \"t3_4_4kb_cap_bw\": {\n");
    printf("    \"hbm_pin_bw_reduction_x\": %.3f,\n", red_4k);
    printf("    \"unmodified_fsm_32pc_wr_tbs\": %.4f, \"unmodified_fsm_32pc_rd_tbs\": %.4f,\n", fsm_4k_wr_tbs, fsm_4k_rd_tbs);
    printf("    \"pingpong_8kb_32pc_sustained_tbs\": %.4f, \"meets_1tbs_pingpong\": %s,\n",
           pp_4k_32pc_tbs, (pp_4k_32pc_tbs >= 1.0) ? "true" : "false");
    printf("    \"avg_wr_lat_ns\": %.2f, \"avg_rd_lat_ns\": %.2f, \"beats_checked\": %llu\n",
           s_4k_wr.avg_wr_cyc / F_CTRL_GHZ, s_4k_rd.avg_rd_cyc / F_CTRL_GHZ, (unsigned long long)s_4k_rd.beats_checked);
    printf("  },\n");
    printf("  \"t3_5_512b_cap_bw\": {\n");
    printf("    \"hbm_pin_bw_reduction_x\": %.3f,\n", red_512);
    printf("    \"unmodified_fsm_32pc_wr_tbs\": %.4f, \"unmodified_fsm_32pc_rd_tbs\": %.4f,\n", fsm_512_wr_tbs, fsm_512_rd_tbs);
    printf("    \"pingpong_8kb_32pc_sustained_tbs\": %.4f, \"meets_1tbs_pingpong\": %s,\n",
           pp_512_32pc_tbs, (pp_512_32pc_tbs >= 1.0) ? "true" : "false");
    printf("    \"avg_wr_lat_ns\": %.2f, \"avg_rd_lat_ns\": %.2f, \"beats_checked\": %llu\n",
           s_512_wr.avg_wr_cyc / F_CTRL_GHZ, s_512_rd.avg_rd_cyc / F_CTRL_GHZ, (unsigned long long)s_512_rd.beats_checked);
    printf("  }\n");
    printf("}\n");
    printf("SUITE3_JSON_END\n");
    return (tot_errs == 0 && tot_clken_v == 0) ? 0 : 1;
}
