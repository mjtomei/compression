#include <verilated.h>
#include "Vhashformer_v3_zybo_top.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<uint8_t> read_hex_bytes(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<uint8_t> out;
    std::string tok;
    while (f >> tok) {
        out.push_back(static_cast<uint8_t>(std::stoul(tok, nullptr, 16)));
    }
    return out;
}

static std::vector<std::vector<int16_t>> read_golden_logits(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<std::vector<int16_t>> rows;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::vector<int16_t> r;
        int v;
        while (iss >> v) r.push_back(static_cast<int16_t>(v));
        if (!r.empty()) rows.push_back(std::move(r));
    }
    return rows;
}

static inline void tick(Vhashformer_v3_zybo_top* dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    int blk_len = 64;
    bool run_decode = true;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--len") == 0 && i + 1 < argc) {
            blk_len = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--no-decode") == 0) {
            run_decode = false;
        }
    }

    auto raw_all = read_hex_bytes("zybo_v3_export/dickens_4kb_raw.hex");
    auto golden_ac_framed = read_hex_bytes("zybo_v3_export/dickens_4kb_ac_golden.hex");
    auto golden_logits = read_golden_logits("zybo_v3_export/golden_logits_64b.txt");

    if (blk_len > static_cast<int>(raw_all.size())) {
        blk_len = static_cast<int>(raw_all.size());
    }

    auto* dut = new Vhashformer_v3_zybo_top;

    // Reset
    dut->rst_n = 0;
    dut->mode_decode = 0;
    dut->blk_start = 0;
    dut->blk_len = blk_len;
    dut->raw_in_valid = 0;
    dut->raw_in_byte = 0;
    dut->bs_in_bit = 0;
    for (int i = 0; i < 6; i++) tick(dut);
    dut->rst_n = 1;
    tick(dut);

    // =========================================================================
    // 1. ENCODE COSIM + BIT-EXACT LOGIT VERIFICATION
    // =========================================================================
    std::printf("[COSIM] Starting ENCODE of %d bytes (dickens)...\n", blk_len);
    dut->mode_decode = 0;
    dut->blk_len = blk_len;
    dut->blk_start = 1;
    tick(dut);
    dut->blk_start = 0;

    int raw_idx = 0;
    uint64_t enc_cycles = 0;
    int logit_steps_checked = 0;
    int total_logit_mismatches = 0;
    int max_logit_abs_err = 0;
    int first_bad_step = -1;

    std::vector<uint8_t> enc_bits;
    uint64_t max_cycles = static_cast<uint64_t>(blk_len) * 40000ULL + 100000ULL;

    while (!dut->blk_done && enc_cycles < max_cycles) {
        bool accept_raw = (dut->raw_in_ready && raw_idx < blk_len);
        if (accept_raw) {
            dut->raw_in_valid = 1;
            dut->raw_in_byte = raw_all[raw_idx];
        } else {
            dut->raw_in_valid = 0;
        }

        tick(dut);
        enc_cycles++;

        if (accept_raw) {
            raw_idx++;
        }

        if (dut->bs_out_valid) {
            enc_bits.push_back(dut->bs_out_bit ? 1 : 0);
        }

        if (dut->dbg_logits_valid) {
            int t = static_cast<int>(dut->dbg_byte_idx);
            if (t < static_cast<int>(golden_logits.size())) {
                int step_err = 0;
                int step_max_diff = 0;
                for (int c = 0; c < 256; c++) {
                    int16_t got = static_cast<int16_t>(dut->dbg_logits[c]);
                    int16_t exp = golden_logits[t][c];
                    int diff = std::abs(static_cast<int>(got) - static_cast<int>(exp));
                    if (diff != 0) {
                        step_err++;
                        if (diff > step_max_diff) step_max_diff = diff;
                        if (diff > max_logit_abs_err) max_logit_abs_err = diff;
                    }
                }
                total_logit_mismatches += step_err;
                logit_steps_checked++;
                if (step_err > 0 && first_bad_step < 0) {
                    first_bad_step = t;
                    std::printf("[MISMATCH] First logit diff at t=%d (%d/256 diffs, max_abs=%d):\n",
                                t, step_err, step_max_diff);
                    for (int c = 0; c < 8; c++) {
                        int16_t got = static_cast<int16_t>(dut->dbg_logits[c]);
                        int16_t exp = golden_logits[t][c];
                        std::printf("  logit[%d]: rtl=%d  golden=%d\n", c, got, exp);
                    }
                }
            }
        }
    }

    if (!dut->blk_done) {
        std::printf("[FAIL] ENCODE timed out after %llu cycles (raw_idx=%d)!\n",
                    (unsigned long long)enc_cycles, raw_idx);
        delete dut;
        return 2;
    }

    // Pack bitstream MSB-first (exact match to zybo_fpga_golden.py)
    std::vector<uint8_t> enc_payload;
    uint8_t cur_b = 0;
    int bit_pos = 0;
    for (uint8_t b : enc_bits) {
        cur_b = static_cast<uint8_t>((cur_b << 1) | (b & 1));
        bit_pos++;
        if (bit_pos == 8) {
            enc_payload.push_back(cur_b);
            cur_b = 0;
            bit_pos = 0;
        }
    }
    if (bit_pos > 0) {
        enc_payload.push_back(static_cast<uint8_t>(cur_b << (8 - bit_pos)));
    }

    double cpb = static_cast<double>(enc_cycles) / blk_len;
    double kbps_150 = 150e6 / cpb / 1024.0;
    std::printf("[ENCODE DONE] len=%dB | cycles=%llu (%.1f cyc/byte -> %.1f KB/s @ 150MHz)\n",
                blk_len, (unsigned long long)enc_cycles, cpb, kbps_150);
    std::printf("[LOGITS 64B]  checked=%d steps | mismatches=%d / %d | max_abs_err=%d\n",
                logit_steps_checked, total_logit_mismatches, logit_steps_checked * 256, max_logit_abs_err);
    std::printf("[BITSTREAM]   emitted %zu bits -> %zu payload bytes (%zu framed bytes, %.4f bpb)\n",
                enc_bits.size(), enc_payload.size(), enc_payload.size() + 4,
                8.0 * (enc_payload.size() + 4) / blk_len);

    int ac_mismatches = 0;
    if (blk_len == 4096) {
        size_t exp_payload_len = golden_ac_framed.size() - 4;
        if (enc_payload.size() != exp_payload_len) {
            std::printf("[FAIL] Payload length mismatch: rtl=%zu vs golden=%zu\n",
                        enc_payload.size(), exp_payload_len);
            ac_mismatches = 1;
        } else {
            for (size_t i = 0; i < exp_payload_len; i++) {
                if (enc_payload[i] != golden_ac_framed[4 + i]) {
                    if (ac_mismatches < 10) {
                        std::printf("  [AC DIFF] byte %zu: rtl=0x%02x golden=0x%02x\n",
                                    i, enc_payload[i], golden_ac_framed[4 + i]);
                    }
                    ac_mismatches++;
                }
            }
            std::printf("[4KB AC CMP]  %s (%d byte diffs out of %zu payload bytes)\n",
                        ac_mismatches == 0 ? "100% BIT-EXACT MATCH!" : "MISMATCH!",
                        ac_mismatches, exp_payload_len);
        }
    }

    // =========================================================================
    // 2. AUTOREGRESSIVE HARDWARE DECODE COSIM (100% LOSSLESS CHECK!)
    // =========================================================================
    int dec_mismatches = 0;
    if (run_decode) {
        // Unpack enc_payload back into MSB-first bit stream (just like real on-disk bytes!)
        std::vector<uint8_t> dec_in_bits;
        dec_in_bits.reserve(enc_payload.size() * 8);
        for (uint8_t byte_v : enc_payload) {
            for (int k = 7; k >= 0; k--) {
                dec_in_bits.push_back((byte_v >> k) & 1);
            }
        }

        // Wait 2 idle cycles, then start decode!
        dut->raw_in_valid = 0;
        tick(dut);
        tick(dut);

        std::printf("[COSIM] Starting AUTOREGRESSIVE DECODE of %d bytes...\n", blk_len);
        size_t rd_bit_idx = 0;
        dut->mode_decode = 1;
        dut->blk_len = blk_len;
        dut->bs_in_bit = (!dec_in_bits.empty()) ? dec_in_bits[0] : 0;
        dut->blk_start = 1;
        tick(dut);
        dut->blk_start = 0;

        std::vector<uint8_t> dec_bytes;
        dec_bytes.reserve(blk_len);
        uint64_t dec_cycles = 0;

        while (!dut->blk_done && dec_cycles < max_cycles) {
            dut->bs_in_bit = (rd_bit_idx < dec_in_bits.size()) ? dec_in_bits[rd_bit_idx] : 0;
            tick(dut);
            dec_cycles++;

            if (dut->bs_in_req) {
                rd_bit_idx++;
            }
            if (dut->raw_out_valid) {
                dec_bytes.push_back(dut->raw_out_byte);
            }
        }

        if (!dut->blk_done) {
            std::printf("[FAIL] DECODE timed out after %llu cycles (decoded=%zu/%d)!\n",
                        (unsigned long long)dec_cycles, dec_bytes.size(), blk_len);
            delete dut;
            return 3;
        }

        if (static_cast<int>(dec_bytes.size()) != blk_len) {
            std::printf("[FAIL] Decoded length mismatch: got=%zu expected=%d\n",
                        dec_bytes.size(), blk_len);
            dec_mismatches = 1;
        } else {
            for (int i = 0; i < blk_len; i++) {
                if (dec_bytes[i] != raw_all[i]) {
                    if (dec_mismatches < 10) {
                        std::printf("  [DEC DIFF] byte %d: rtl=0x%02x raw=0x%02x\n",
                                    i, dec_bytes[i], raw_all[i]);
                    }
                    dec_mismatches++;
                }
            }
            double dec_cpb = static_cast<double>(dec_cycles) / blk_len;
            std::printf("[DECODE DONE] len=%dB | cycles=%llu (%.1f cyc/byte -> %.1f KB/s @ 150MHz)\n",
                        blk_len, (unsigned long long)dec_cycles, dec_cpb, 150e6 / dec_cpb / 1024.0);
            std::printf("[LOSSLESS]    %s (%d byte diffs out of %d bytes)\n",
                        dec_mismatches == 0 ? "100% LOSSLESS BIT-EXACT!" : "MISMATCH!",
                        dec_mismatches, blk_len);
        }
    }

    delete dut;
    return (total_logit_mismatches == 0 && ac_mismatches == 0 && dec_mismatches == 0) ? 0 : 1;
}
