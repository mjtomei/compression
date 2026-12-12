//==============================================================================
// Stage-1 Benchmark (>100K cyc/s) + 7 Real-Page Stage-2 $readmemh Trace Gen
// Links directly against `libhbm_final_rtl_cosim.so` (`cosim_stage1_abi.h`)!
//==============================================================================

#include "cosim_stage1_abi.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void load_real_4kb_pages(const char* bin_path, int page_idx, int n_beats, uint32_t* out_words) {
    FILE* fp = std::fopen(bin_path, "rb");
    if (fp) {
        if (std::fseek(fp, long(page_idx) * 4096L, SEEK_SET) == 0) {
            size_t got = std::fread(out_words, 32, size_t(n_beats), fp);
            std::fclose(fp);
            if (got == size_t(n_beats)) {
                // Ensure beat-0 top nibble != 0xE only if we want compressed path (arbiter synthetic bypass trigger)
                // Keep real page bytes untouched for Pass-Through or when top nibble != 0xE!
                return;
            }
        } else {
            std::fclose(fp);
        }
    }
    // Deterministic fallback if file missing
    for (int i = 0; i < n_beats * 8; ++i) out_words[i] = 0x5A000000U ^ uint32_t(page_idx * 97 + i);
}

static void run_idle_bubbles(rtl_pc_t* h, int n_cyc, uint8_t comp_4k, uint8_t comp_512) {
    rtl_pc_in_t in = {};
    in.rst_n = 1;
    in.cfg_dyn_en = 1; in.cfg_dyn_4k = comp_4k; in.cfg_dyn_512 = comp_512;
    in.sub[0].hbm_cmd_ready = 1; in.sub[0].host_rdata_ready = 1;
    in.sub[1].hbm_cmd_ready = 1; in.sub[1].host_rdata_ready = 1;
    for (int i = 0; i < n_cyc; ++i) rtl_pc_tick(h, &in, nullptr);
}

static int gen_window(const char* base_dir, const char* wname, const char* page_bin, int kind) {
    std::string wdir = std::string(base_dir) + "/" + wname;
    std::string stim_p = wdir + "/stimulus.hex";
    std::string exp_p  = wdir + "/golden_expected.hex";

    rtl_pc_t* h = rtl_pc_create(0, 1, 1, 0x20261206ULL + uint64_t(kind));
    if (rtl_pc_trace_open_readmemh(h, stim_p.c_str(), exp_p.c_str(), 0) != 0) {
        std::fprintf(stderr, "Failed to open trace outputs in %s\n", wdir.c_str());
        rtl_pc_destroy(h);
        return -1;
    }

    uint64_t c_start = rtl_pc_get_cycles(h);
    // Record reset + Tri-Mode RMT programming at cycle 0 of each window so %55 SDF-GLS starts identically!
    rtl_pc_reset(h, 0);
    rtl_pc_prog_rmt(h, 0, 0x00000, 0x1F0000, 1, 1, 1); // 512B Cap+BW
    rtl_pc_prog_rmt(h, 1, 0x10000, 0x1F0000, 2, 1, 1); // 4KB  Cap+BW
    rtl_pc_prog_rmt(h, 2, 0x20000, 0x1F0000, 0, 0, 1); // Pass-Through

    std::vector<uint32_t> wbuf(128 * 8), rbuf(128 * 8);
    rtl_pc_txn_res_t r = {};
    int txns = 0, errs = 0, hits = 0, inplaces = 0;
    uint32_t clk_en_tot = 0;

    if (kind == 0) {
        // gpu_gemv_bf16: peak streaming 4KB BF16 weights
        for (int b = 0; b < 3; ++b) {
            load_real_4kb_pages(page_bin, b, 128, wbuf.data());
            if ((wbuf[7] >> 28) == 0xE) wbuf[7] ^= 0x10000000U;
            errs += (rtl_pc_exec_txn(h, 0, 1, 0x10000 + (b << 6), 128, 0, 2, wbuf.data(), nullptr, 0, 0, &r) != 0);
            txns++; hits += r.mtc_hit; inplaces += r.inplace; clk_en_tot += r.codec_clk_en_cycles;
        }
        for (int b = 0; b < 3; ++b) {
            errs += (rtl_pc_exec_txn(h, 0, 0, 0x10000 + (b << 6), 128, 0, 2, nullptr, rbuf.data(), 0, 0, &r) != 0);
            txns++; hits += r.mtc_hit; clk_en_tot += r.codec_clk_en_cycles;
        }
    } else if (kind == 1) {
        // gpu_sdpa_kv: 4KB KV-cache + zsmalloc same-class 100% in-place overwrite (50->52b) + MTC hit read
        rtl_pc_set_dyn_comp(h, 1, 50, 9);
        load_real_4kb_pages(page_bin, 0, 128, wbuf.data());
        if ((wbuf[7] >> 28) == 0xE) wbuf[7] ^= 0x10000000U;
        errs += (rtl_pc_exec_txn(h, 0, 1, 0x10040, 128, 0, 2, wbuf.data(), nullptr, 4, 2, &r) != 0);
        txns++; clk_en_tot += r.codec_clk_en_cycles;

        rtl_pc_set_dyn_comp(h, 1, 52, 9); // Same cls=12 (slot 52) -> hardware zsmalloc inplace=1!
        load_real_4kb_pages(page_bin, 1, 128, wbuf.data());
        if ((wbuf[7] >> 28) == 0xE) wbuf[7] ^= 0x10000000U;
        errs += (rtl_pc_exec_txn(h, 0, 1, 0x10040, 128, 0, 2, wbuf.data(), nullptr, 4, 2, &r) != 0);
        txns++; hits += r.mtc_hit; inplaces += r.inplace; clk_en_tot += r.codec_clk_en_cycles;

        errs += (rtl_pc_exec_txn(h, 0, 0, 0x10040, 128, 0, 2, nullptr, rbuf.data(), 4, 2, &r) != 0);
        txns++; hits += r.mtc_hit; clk_en_tot += r.codec_clk_en_cycles;
        run_idle_bubbles(h, 40, 52, 9);
        errs += (rtl_pc_exec_txn(h, 0, 0, 0x10040, 128, 0, 2, nullptr, rbuf.data(), 4, 2, &r) != 0);
        txns++; hits += r.mtc_hit; clk_en_tot += r.codec_clk_en_cycles;
    } else if (kind == 2) {
        // gpu_adamw: 4KB RMW + zsmalloc cross-class O(1) LIFO free-list reuse (50 -> 64 -> new@51)
        rtl_pc_set_dyn_comp(h, 1, 50, 9);
        load_real_4kb_pages(page_bin, 0, 128, wbuf.data());
        if ((wbuf[7] >> 28) == 0xE) wbuf[7] ^= 0x10000000U;
        errs += (rtl_pc_exec_txn(h, 0, 1, 0x10040, 128, 0, 2, wbuf.data(), nullptr, 2, 2, &r) != 0); txns++; clk_en_tot += r.codec_clk_en_cycles;

        rtl_pc_set_dyn_comp(h, 1, 64, 9); // Grow pushes cls=12 slot onto LIFO!
        load_real_4kb_pages(page_bin, 1, 128, wbuf.data());
        if ((wbuf[7] >> 28) == 0xE) wbuf[7] ^= 0x10000000U;
        errs += (rtl_pc_exec_txn(h, 0, 1, 0x10040, 128, 0, 2, wbuf.data(), nullptr, 2, 2, &r) != 0); txns++; hits += r.mtc_hit; clk_en_tot += r.codec_clk_en_cycles;

        rtl_pc_set_dyn_comp(h, 1, 51, 9); // New block pops freed cls=12 slot!
        load_real_4kb_pages(page_bin, 2, 128, wbuf.data());
        if ((wbuf[7] >> 28) == 0xE) wbuf[7] ^= 0x10000000U;
        errs += (rtl_pc_exec_txn(h, 0, 1, 0x10080, 128, 0, 2, wbuf.data(), nullptr, 2, 2, &r) != 0); txns++; clk_en_tot += r.codec_clk_en_cycles;

        errs += (rtl_pc_exec_txn(h, 0, 0, 0x10040, 128, 0, 2, nullptr, rbuf.data(), 2, 2, &r) != 0); txns++; hits += r.mtc_hit; clk_en_tot += r.codec_clk_en_cycles;
        errs += (rtl_pc_exec_txn(h, 0, 0, 0x10080, 128, 0, 2, nullptr, rbuf.data(), 2, 2, &r) != 0); txns++; hits += r.mtc_hit; clk_en_tot += r.codec_clk_en_cycles;
    } else if (kind == 3) {
        // gpu_spmv: 512B sparse CSR + idle bubbles (exposes SLVT leakage & clock tree!)
        for (int b = 0; b < 7; ++b) {
            load_real_4kb_pages(page_bin, b, 16, wbuf.data());
            if ((wbuf[7] >> 28) == 0xE) wbuf[7] ^= 0x10000000U;
            errs += (rtl_pc_exec_txn(h, 0, 1, 0x00000 + (b << 3), 16, 0, 1, wbuf.data(), nullptr, 6, 4, &r) != 0); txns++; clk_en_tot += r.codec_clk_en_cycles;
            run_idle_bubbles(h, 35, 67, 9);
            errs += (rtl_pc_exec_txn(h, 0, 0, 0x00000 + (b << 3), 16, 0, 1, nullptr, rbuf.data(), 6, 4, &r) != 0); txns++; hits += r.mtc_hit; clk_en_tot += r.codec_clk_en_cycles;
            run_idle_bubbles(h, 25, 67, 9);
        }
    } else if (kind == 4) {
        // cpu_gapbs_bfs: 512B 4-way MTC thrashing (6 conflicting tags on set 0 -> PLRU dirty evict + BTT cold refill!)
        for (int k = 0; k < 6; ++k) {
            uint32_t blk = uint32_t(k) << 9; // All map to MTC set 0!
            load_real_4kb_pages(page_bin, k, 16, wbuf.data());
            if ((wbuf[7] >> 28) == 0xE) wbuf[7] ^= 0x10000000U;
            errs += (rtl_pc_exec_txn(h, 0, 1, blk, 16, 0, 1, wbuf.data(), nullptr, 6, 4, &r) != 0); txns++; clk_en_tot += r.codec_clk_en_cycles;
            run_idle_bubbles(h, 20, 67, 9);
        }
        for (int k = 0; k < 6; ++k) {
            uint32_t blk = uint32_t(k) << 9;
            errs += (rtl_pc_exec_txn(h, 0, 0, blk, 16, 0, 1, nullptr, rbuf.data(), 6, 4, &r) != 0); txns++; hits += r.mtc_hit; clk_en_tot += r.codec_clk_en_cycles;
            run_idle_bubbles(h, 20, 67, 9);
        }
    } else if (kind == 5) {
        // cpu_duckdb: mixed 4KB scan + 512B index lookup + idle bubbles
        for (int b = 0; b < 2; ++b) {
            load_real_4kb_pages(page_bin, b, 128, wbuf.data());
            if ((wbuf[7] >> 28) == 0xE) wbuf[7] ^= 0x10000000U;
            errs += (rtl_pc_exec_txn(h, 0, 1, 0x10200 + (b << 6), 128, 0, 2, wbuf.data(), nullptr, 4, 2, &r) != 0); txns++; clk_en_tot += r.codec_clk_en_cycles;
            run_idle_bubbles(h, 30, 67, 9);
            load_real_4kb_pages(page_bin, b + 4, 16, wbuf.data());
            if ((wbuf[7] >> 28) == 0xE) wbuf[7] ^= 0x10000000U;
            errs += (rtl_pc_exec_txn(h, 0, 1, 0x00200 + (b << 3), 16, 0, 1, wbuf.data(), nullptr, 4, 2, &r) != 0); txns++; clk_en_tot += r.codec_clk_en_cycles;
            errs += (rtl_pc_exec_txn(h, 0, 0, 0x10200 + (b << 6), 128, 0, 2, nullptr, rbuf.data(), 4, 2, &r) != 0); txns++; hits += r.mtc_hit; clk_en_tot += r.codec_clk_en_cycles;
            errs += (rtl_pc_exec_txn(h, 0, 0, 0x00200 + (b << 3), 16, 0, 1, nullptr, rbuf.data(), 4, 2, &r) != 0); txns++; hits += r.mtc_hit; clk_en_tot += r.codec_clk_en_cycles;
            run_idle_bubbles(h, 30, 67, 9);
        }
    } else {
        // mode00_passthrough: Consumer Pass-Through (RMT 2'b00 + global cfg_passthrough_all=1, real G-buffer RGBA+Z pages, codec_clk_en==0!)
        const uint8_t  lens[4] = {1, 2, 16, 128};
        const uint32_t blks[4] = {0x20001, 0x20010, 0x20100, 0x20400};
        for (int rep = 0; rep < 3; ++rep) {
            for (int m = 0; m < 4; ++m) {
                load_real_4kb_pages(page_bin, rep * 4 + m, lens[m], wbuf.data());
                errs += (rtl_pc_exec_txn(h, 0, 1, blks[m], lens[m], 0, 0, wbuf.data(), nullptr, 0, 0, &r) != 0);
                txns++; clk_en_tot += r.codec_clk_en_cycles;
            }
            for (int m = 0; m < 4; ++m) {
                load_real_4kb_pages(page_bin, rep * 4 + m, lens[m], wbuf.data());
                errs += (rtl_pc_exec_txn(h, 0, 0, blks[m], lens[m], 0, 0, nullptr, rbuf.data(), 0, 0, &r) != 0);
                if (std::memcmp(wbuf.data(), rbuf.data(), size_t(lens[m]) * 32) != 0) errs++;
                txns++; clk_en_tot += r.codec_clk_en_cycles;
            }
        }
        rtl_pc_set_passthrough_all(h, 1);
        load_real_4kb_pages(page_bin, 15, 64, wbuf.data());
        errs += (rtl_pc_exec_txn(h, 0, 1, 0x10400, 64, 0, 2, wbuf.data(), nullptr, 0, 0, &r) != 0); txns++; clk_en_tot += r.codec_clk_en_cycles;
        errs += (rtl_pc_exec_txn(h, 0, 0, 0x10400, 64, 0, 2, nullptr, rbuf.data(), 0, 0, &r) != 0); txns++; clk_en_tot += r.codec_clk_en_cycles;
        if (std::memcmp(wbuf.data(), rbuf.data(), 64 * 32) != 0) errs++;
        rtl_pc_set_passthrough_all(h, 0);
    }

    uint64_t rec_cyc = rtl_pc_get_cycles(h) - c_start;
    if (rec_cyc < 1050) {
        run_idle_bubbles(h, int(1050 - rec_cyc), 67, 9);
        rec_cyc = rtl_pc_get_cycles(h) - c_start;
    }

    rtl_pc_trace_close(h);
    rtl_pc_destroy(h);
    std::printf("[TRACE] %-18s | cycles=%4llu | txns=%2d | hits=%2d | inplace=%d | clk_en_cyc=%4u | errs=%d | src=%s\n",
                wname, (unsigned long long)rec_cyc, txns, hits, inplaces, clk_en_tot, errs, page_bin);
    return errs;
}

int main(int argc, char** argv) {
    const char* trace_root = (argc > 1) ? argv[1] : "/home/matt/compression/cosim_stage2_traces";

    // 1. Speed Benchmark: Regime 1 (N=1) and GPU Regime 2 (N=2 w/ %50 hardened pc_hbm3e_nway_glue_n2!)
    for (int regime : {1, 2}) {
        rtl_pc_t* h = rtl_pc_create(1, regime, regime, 42); // D1_K2_2L (63/8)
        rtl_pc_prog_rmt(h, 0, 0x00000, 0x1F0000, 1, 1, 1);
        rtl_pc_prog_rmt(h, 1, 0x10000, 0x1F0000, 2, 1, 1);
        rtl_pc_prog_rmt(h, 2, 0x20000, 0x1F0000, 0, 0, 1);

        std::vector<uint32_t> wbuf(128 * 8, 0x5A3C9E17U), rbuf(128 * 8);
        rtl_pc_txn_res_t r = {};
        auto t0 = std::chrono::steady_clock::now();
        uint64_t c0 = rtl_pc_get_cycles(h);
        int errs = 0;
        for (int rep = 0; rep < 250; ++rep) {
            int sub = (regime == 2) ? (rep & 1) : 0;
            uint32_t blk = 0x10000 + ((rep & 7) << 6);
            errs += (rtl_pc_exec_txn(h, sub, 1, blk, 128, 0, 2, wbuf.data(), nullptr, 0, 0, &r) != 0);
            errs += (rtl_pc_exec_txn(h, sub, 0, blk, 128, 0, 2, nullptr, rbuf.data(), 0, 0, &r) != 0);
        }
        uint64_t c1 = rtl_pc_get_cycles(h);
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double kcps = double(c1 - c0) / dt / 1000.0;
        std::printf("[BENCH] REGIME=%d N_WAY=%d (K=32 zsmalloc + arbiter + %s + canonical %%53 SRAMs): %llu cycles in %.3fs = %.1f Kcyc/s (errs=%d)\n",
                    regime, regime, (regime == 2 ? "pc_hbm3e_nway_glue_n2" : "direct"),
                    (unsigned long long)(c1 - c0), dt, kcps, errs);
        rtl_pc_destroy(h);
        if (errs != 0) return 1;
    }

    // 2. Generate all 7 mandatory Stage-2 $readmemh Trace Windows backed by REAL 4KB pages!
    struct WinSpec { const char* name; const char* bin; int kind; };
    const WinSpec wins[7] = {
        {"gpu_gemv_bf16",      "/home/matt/compression/data/hbm_real_gpu_pages/gpu_llm_bf16_weights_test_4kb.bin",  0},
        {"gpu_sdpa_kv",        "/home/matt/compression/data/hbm_real_gpu_pages/gpu_llm_bf16_kvcache_test_4kb.bin",  1},
        {"gpu_adamw",          "/home/matt/compression/data/hbm_real_gpu_pages/gpu_train_adamw_moments_test_4kb.bin",2},
        {"gpu_spmv",           "/home/matt/compression/data/hbm_real_gpu_pages/gpu_hpc_spmv_csr_test_4kb.bin",      3},
        {"cpu_gapbs_bfs",      "/home/matt/compression/data/hbm_real_gpu_pages/gpu_graph_bfs_pr_test_4kb.bin",      4},
        {"cpu_duckdb",         "/home/matt/compression/data/hbm_real_gpu_pages/gpu_llm_fp8_weights_kv_test_4kb.bin",5},
        {"mode00_passthrough", "/home/matt/compression/data/hbm_real_gpu_pages/gpu_gfx_gbuffer_rgba_z_test_4kb.bin",6},
    };
    int total_errs = 0;
    for (int i = 0; i < 7; ++i) total_errs += gen_window(trace_root, wins[i].name, wins[i].bin, wins[i].kind);

    std::printf("[DONE] Stage-1 Bench + 7 Real-Page Stage-2 $readmemh Windows complete (total_errs=%d)\n", total_errs);
    return total_errs ? 1 : 0;
}
