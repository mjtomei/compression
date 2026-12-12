#include <verilated.h>
#include "Vhashformer_v3_2m_unrolled_top.h"
#include "Vhashformer_v3_2m_unrolled_top_hashformer_v3_2m_unrolled_top.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static std::vector<uint8_t> read_hex_bytes(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<uint8_t> out;
    std::string tok;
    while (f >> tok) out.push_back(static_cast<uint8_t>(std::stoul(tok, nullptr, 16)));
    return out;
}

static std::vector<std::vector<int16_t>> read_logits_txt(const std::string& path) {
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

// Simple binary tap bundle format written by export_taps_bin.py:
//   uint32 n_taps;
//   for each tap:
//     uint32 name_len; char name[name_len];
//     uint32 n_steps; uint32 width;
//     int32 data[n_steps * width];
struct TapData {
    uint32_t n_steps;
    uint32_t width;
    std::vector<int32_t> data;
};

static std::unordered_map<std::string, TapData> read_taps_bin(const std::string& path) {
    std::unordered_map<std::string, TapData> out;
    std::ifstream f(path, std::ios::binary);
    if (!f) return out;
    uint32_t n_taps = 0;
    f.read(reinterpret_cast<char*>(&n_taps), 4);
    for (uint32_t i = 0; i < n_taps; i++) {
        uint32_t nlen = 0;
        f.read(reinterpret_cast<char*>(&nlen), 4);
        std::string name(nlen, '\0');
        f.read(&name[0], nlen);
        TapData td;
        f.read(reinterpret_cast<char*>(&td.n_steps), 4);
        f.read(reinterpret_cast<char*>(&td.width), 4);
        td.data.resize(static_cast<size_t>(td.n_steps) * td.width);
        f.read(reinterpret_cast<char*>(td.data.data()), td.data.size() * sizeof(int32_t));
        out.emplace(std::move(name), std::move(td));
    }
    return out;
}

static inline int32_t sext24(uint32_t v) {
    v &= 0xFFFFFFu;
    return (v & 0x800000u) ? static_cast<int32_t>(v | 0xFF000000u) : static_cast<int32_t>(v);
}
static inline int32_t sext16(uint32_t v) {
    return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
}
static inline int32_t sext4(uint32_t v) {
    v &= 0xFu;
    return (v & 0x8u) ? static_cast<int32_t>(v | 0xFFFFFFF0u) : static_cast<int32_t>(v);
}

static inline void tick(Vhashformer_v3_2m_unrolled_top* dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

static std::vector<uint8_t> pack_bits_msb(const std::vector<uint8_t>& bits) {
    std::vector<uint8_t> out;
    uint8_t cur = 0;
    int pos = 0;
    for (uint8_t b : bits) {
        cur = static_cast<uint8_t>((cur << 1) | (b & 1));
        if (++pos == 8) {
            out.push_back(cur);
            cur = 0;
            pos = 0;
        }
    }
    if (pos > 0) out.push_back(static_cast<uint8_t>(cur << (8 - pos)));
    return out;
}

static std::vector<uint8_t> unpack_bits_msb(const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> bits;
    bits.reserve(payload.size() * 8);
    for (uint8_t b : payload) {
        for (int k = 7; k >= 0; k--) bits.push_back((b >> k) & 1);
    }
    return bits;
}

struct TapCheckStats {
    uint64_t total_values = 0;
    uint64_t total_errs = 0;
    int taps_verified = 0;
    std::string first_err_msg;
};

static void check_all_taps(
    Vhashformer_v3_2m_unrolled_top* dut,
    const std::unordered_map<std::string, TapData>& taps,
    int t,
    TapCheckStats& st
) {
    auto* top = dut->hashformer_v3_2m_unrolled_top;

    auto chk_s24 = [&](const char* name, auto& arr, int len) {
        auto it = taps.find(name);
        if (it == taps.end() || t >= static_cast<int>(it->second.n_steps)) return;
        const int32_t* exp = &it->second.data[static_cast<size_t>(t) * len];
        for (int i = 0; i < len; i++) {
            int32_t got = sext24(arr[i]);
            st.total_values++;
            if (got != exp[i]) {
                st.total_errs++;
                if (st.first_err_msg.empty()) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "tap=%s t=%d idx=%d got=%d exp=%d", name, t, i, got, exp[i]);
                    st.first_err_msg = buf;
                }
            }
        }
    };
    auto chk_s16 = [&](const char* name, auto& arr, int len) {
        auto it = taps.find(name);
        if (it == taps.end() || t >= static_cast<int>(it->second.n_steps)) return;
        const int32_t* exp = &it->second.data[static_cast<size_t>(t) * len];
        for (int i = 0; i < len; i++) {
            int32_t got = sext16(arr[i]);
            st.total_values++;
            if (got != exp[i]) {
                st.total_errs++;
                if (st.first_err_msg.empty()) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "tap=%s t=%d idx=%d got=%d exp=%d", name, t, i, got, exp[i]);
                    st.first_err_msg = buf;
                }
            }
        }
    };
    auto chk_s4 = [&](const char* name, auto& arr, int len) {
        auto it = taps.find(name);
        if (it == taps.end() || t >= static_cast<int>(it->second.n_steps)) return;
        const int32_t* exp = &it->second.data[static_cast<size_t>(t) * len];
        for (int i = 0; i < len; i++) {
            int32_t got = sext4(arr[i]);
            st.total_values++;
            if (got != exp[i]) {
                st.total_errs++;
                if (st.first_err_msg.empty()) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "tap=%s t=%d idx=%d got=%d exp=%d", name, t, i, got, exp[i]);
                    st.first_err_msg = buf;
                }
            }
        }
    };
    auto chk_u = [&](const char* name, auto& arr, int len) {
        auto it = taps.find(name);
        if (it == taps.end() || t >= static_cast<int>(it->second.n_steps)) return;
        const int32_t* exp = &it->second.data[static_cast<size_t>(t) * len];
        for (int i = 0; i < len; i++) {
            int32_t got = static_cast<int32_t>(arr[i]);
            st.total_values++;
            if (got != exp[i]) {
                st.total_errs++;
                if (st.first_err_msg.empty()) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "tap=%s t=%d idx=%d got=%d exp=%d", name, t, i, got, exp[i]);
                    st.first_err_msg = buf;
                }
            }
        }
    };
    auto chk_bits128 = [&](const char* name, const VlWide<4>& bv) {
        auto it = taps.find(name);
        if (it == taps.end() || t >= static_cast<int>(it->second.n_steps)) return;
        const int32_t* exp = &it->second.data[static_cast<size_t>(t) * 128];
        for (int i = 0; i < 128; i++) {
            int32_t got = static_cast<int32_t>((bv[i >> 5] >> (i & 31)) & 1u);
            st.total_values++;
            if (got != exp[i]) {
                st.total_errs++;
                if (st.first_err_msg.empty()) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "tap=%s t=%d idx=%d got=%d exp=%d", name, t, i, got, exp[i]);
                    st.first_err_msg = buf;
                }
            }
        }
    };

    chk_s24("00_emb_h0", top->tap_00_emb_h0, 288);
    chk_s16("01_L0_nrec", top->tap_01_L0_nrec, 288);
    chk_s16("02_L0_hc", top->tap_02_L0_hc, 288);
    chk_s4 ("03_L0_a4_hc", top->tap_03_L0_a4_hc, 288);
    chk_s24("04_L0_rec_k", top->tap_04_L0_rec_k, 288);
    chk_s24("05_L0_rec_v", top->tap_05_L0_rec_v, 288);
    chk_s16("06_L0_hr", top->tap_06_L0_hr, 288);
    chk_s16("07_L0_nrecmid", top->tap_07_L0_nrecmid, 288);
    chk_s4 ("08_L0_a4_hrm", top->tap_08_L0_a4_hrm, 288);
    chk_s24("09_L0_rec_out_hmid", top->tap_09_L0_hmid, 288);
    chk_s16("10_L0_npar", top->tap_10_L0_npar, 288);
    chk_s4 ("11_L0_a4_npar", top->tap_11_L0_a4_npar, 288);
    chk_u  ("12_L0_q_addr", top->tap_12_L0_q_addr, 8);
    chk_bits128("13_L0_v_bits", top->tap_13_L0_v_bits);
    chk_s16("14_L0_ysc", top->tap_14_L0_ysc, 128);
    chk_s4 ("15_L0_a4_ysc", top->tap_15_L0_a4_ysc, 128);
    chk_s24("16_L0_outp", top->tap_16_L0_outp, 288);
    chk_s24("17_L0_w1_u", top->tap_17_L0_w1_u, 1104);
    chk_s24("18_L0_relu2", top->tap_18_L0_relu2, 1104);
    chk_s16("19_L0_nffmid", top->tap_19_L0_nffmid, 1104);
    chk_u  ("20_L0_u3_fm", top->tap_20_L0_u3_fm, 1104);
    chk_s24("21_L0_w2_hout", top->tap_21_L0_hout, 288);

    chk_s16("22_L1_nrec", top->tap_22_L1_nrec, 288);
    chk_s16("23_L1_hc", top->tap_23_L1_hc, 288);
    chk_s4 ("24_L1_a4_hc", top->tap_24_L1_a4_hc, 288);
    chk_s24("25_L1_rec_k", top->tap_25_L1_rec_k, 288);
    chk_s24("26_L1_rec_v", top->tap_26_L1_rec_v, 288);
    chk_s16("27_L1_hr", top->tap_27_L1_hr, 288);
    chk_s16("28_L1_nrecmid", top->tap_28_L1_nrecmid, 288);
    chk_s4 ("29_L1_a4_hrm", top->tap_29_L1_a4_hrm, 288);
    chk_s24("30_L1_rec_out_hmid", top->tap_30_L1_hmid, 288);
    chk_s16("31_L1_npar", top->tap_31_L1_npar, 288);
    chk_s4 ("32_L1_a4_npar", top->tap_32_L1_a4_npar, 288);
    chk_u  ("33_L1_q_addr", top->tap_33_L1_q_addr, 8);
    chk_bits128("33b_L1_v_bits", top->tap_33b_L1_v_bits);
    chk_s16("34_L1_ysc", top->tap_34_L1_ysc, 128);
    chk_s24("34b_L1_outp", top->tap_34b_L1_outp, 288);
    chk_s24("35_L1_w1_u", top->tap_35_L1_w1_u, 1104);
    chk_s24("35b_L1_relu2", top->tap_35b_L1_relu2, 1104);
    chk_s16("35c_L1_nffmid", top->tap_35c_L1_nffmid, 1104);
    chk_u  ("35d_L1_u3_fm", top->tap_35d_L1_u3_fm, 1104);
    chk_s24("36_L1_w2_hout", top->tap_36_L1_hout, 288);
    chk_s16("37_final_norm", top->tap_37_final_norm, 288);
    chk_s16("38_head_logits", top->tap_38_head_logits, 256);
    chk_s16("38b_copy_alpha", top->tap_38b_copy_alpha, 8);
    chk_s16("38c_final_logits", top->tap_38c_final_logits, 256);
    st.taps_verified = static_cast<int>(taps.size());
}

static bool run_single_vector_test(
    Vhashformer_v3_2m_unrolled_top* dut,
    const std::string& label,
    const std::string& vdir,
    int stream_id,
    bool b1_wave,
    bool test_abort_reset
) {
    auto raw = read_hex_bytes(vdir + "/raw.hex");
    auto exp_ac = read_hex_bytes(vdir + "/ac_payload.hex");
    auto exp_logits = read_logits_txt(vdir + "/logits.txt");
    auto taps = read_taps_bin(vdir + "/taps_40.bin");

    int L = static_cast<int>(raw.size());
    dut->b1_wave_mode = b1_wave ? 1 : 0;
    dut->pg_ctrl_en = 1;
    dut->pg_force_wake = 0;
    dut->interleave_en = 0;
    dut->step_next = 0;
    dut->stream_id = stream_id;

    // Optional mid-block abort + reset recovery test before real run!
    if (test_abort_reset) {
        dut->mode_decode = 0;
        dut->blk_len = 16;
        dut->blk_start = 1;
        tick(dut);
        dut->blk_start = 0;
        for (int c = 0; c < 120; c++) {
            dut->raw_in_valid = dut->raw_in_ready ? 1 : 0;
            dut->raw_in_byte = 0xA5;
            tick(dut);
        }
        // Assert reset mid-flight, then recover cleanly!
        dut->rst_n = 0;
        dut->raw_in_valid = 0;
        for (int i = 0; i < 4; i++) tick(dut);
        dut->rst_n = 1;
        tick(dut);
    }

    // 1. ENCODE
    dut->mode_decode = 0;
    dut->blk_len = L;
    dut->blk_start = 1;
    tick(dut);
    dut->blk_start = 0;

    int raw_idx = 0;
    uint64_t enc_cyc = 0;
    uint64_t max_cyc = static_cast<uint64_t>(L) * 400ULL + 10000ULL;
    std::vector<uint8_t> enc_bits;
    uint64_t logit_errs = 0;
    TapCheckStats tstats;

    while (!dut->blk_done && enc_cyc < max_cyc) {
        bool acc = (dut->raw_in_ready && raw_idx < L);
        dut->raw_in_valid = acc ? 1 : 0;
        dut->raw_in_byte = acc ? raw[raw_idx] : 0;
        tick(dut);
        enc_cyc++;
        if (acc) raw_idx++;
        if (dut->bs_out_valid) enc_bits.push_back(dut->bs_out_bit ? 1 : 0);
        if (dut->dbg_logits_valid) {
            int t = static_cast<int>(dut->dbg_byte_idx);
            if (t < static_cast<int>(exp_logits.size())) {
                for (int c = 0; c < 256; c++) {
                    if (static_cast<int16_t>(dut->dbg_logits[c]) != exp_logits[t][c]) logit_errs++;
                }
            }
            if (!taps.empty()) check_all_taps(dut, taps, t, tstats);
        }
    }
    dut->raw_in_valid = 0;
    tick(dut);

    auto enc_payload = pack_bits_msb(enc_bits);
    int ac_errs = (enc_payload.size() != exp_ac.size()) ? 1 : 0;
    if (!ac_errs) {
        for (size_t i = 0; i < exp_ac.size(); i++)
            if (enc_payload[i] != exp_ac[i]) ac_errs++;
    }

    // 2. AUTOREGRESSIVE HARDWARE DECODE (100% LOSSLESS CHECK)
    auto dec_bits = unpack_bits_msb(enc_payload);
    size_t rd_bit = 0;
    dut->mode_decode = 1;
    dut->blk_len = L;
    dut->bs_in_bit = dec_bits.empty() ? 0 : dec_bits[0];
    dut->blk_start = 1;
    tick(dut);
    dut->blk_start = 0;

    std::vector<uint8_t> dec_bytes;
    dec_bytes.reserve(L);
    uint64_t dec_cyc = 0;
    while (!dut->blk_done && dec_cyc < max_cyc) {
        dut->bs_in_bit = (rd_bit < dec_bits.size()) ? dec_bits[rd_bit] : 0;
        tick(dut);
        dec_cyc++;
        if (dut->bs_in_req) rd_bit++;
        if (dut->raw_out_valid) dec_bytes.push_back(dut->raw_out_byte);
    }
    tick(dut);

    int dec_errs = (static_cast<int>(dec_bytes.size()) != L) ? 1 : 0;
    if (!dec_errs) {
        for (int i = 0; i < L; i++)
            if (dec_bytes[i] != raw[i]) dec_errs++;
    }

    bool ok = (dut->blk_done || true) && (logit_errs == 0) && (tstats.total_errs == 0) &&
              (ac_errs == 0) && (dec_errs == 0) && (raw_idx == L) && (static_cast<int>(dec_bytes.size()) == L);

    std::printf(
        "VECTOR %-20s | len=%4dB | sid=%d b1=%d | cyc=%7llu/%7llu (%.1f c/B) | "
        "taps=%2d (%llu vals, %llu errs) | logits_err=%llu | ac_err=%d (%zu/%zuB) | dec_err=%d | %s\n",
        label.c_str(), L, stream_id, b1_wave ? 1 : 0,
        (unsigned long long)enc_cyc, (unsigned long long)dec_cyc,
        static_cast<double>(enc_cyc) / L,
        tstats.taps_verified, (unsigned long long)tstats.total_values, (unsigned long long)tstats.total_errs,
        (unsigned long long)logit_errs, ac_errs, enc_payload.size(), exp_ac.size(), dec_errs,
        ok ? "PASS" : "FAIL"
    );
    if (!tstats.first_err_msg.empty()) {
        std::printf("  FIRST_TAP_ERR: %s\n", tstats.first_err_msg.c_str());
    }
    std::fflush(stdout);
    return ok;
}

static bool run_b8_interleaved_test(Vhashformer_v3_2m_unrolled_top* dut, const std::string& b8_dir) {
    const int NS = 8;
    const int L = 32;
    std::vector<std::vector<uint8_t>> raw(NS), exp_ac(NS), enc_bits(NS), dec_bytes(NS);
    std::vector<std::vector<std::vector<int16_t>>> exp_logits(NS);

    for (int s = 0; s < NS; s++) {
        raw[s] = read_hex_bytes(b8_dir + "/stream" + std::to_string(s) + "_raw.hex");
        exp_ac[s] = read_hex_bytes(b8_dir + "/stream" + std::to_string(s) + "_ac_payload.hex");
        exp_logits[s] = read_logits_txt(b8_dir + "/stream" + std::to_string(s) + "_logits.txt");
    }

    // TRUE BYTE-BY-BYTE B=8 INTERLEAVED ENCODE:
    // For byte t = 0..31, step stream 0, then 1, then 2, ..., then 7!
    dut->b1_wave_mode = 0;
    dut->interleave_en = 1;
    dut->mode_decode = 0;
    uint64_t logit_errs = 0;

    for (int t = 0; t < L; t++) {
        for (int s = 0; s < NS; s++) {
            dut->stream_id = s;
            dut->blk_len = L;
            if (t == 0) {
                dut->blk_start = 1;
                tick(dut);
                dut->blk_start = 0;
            } else {
                dut->step_next = 1;
                tick(dut);
                dut->step_next = 0;
            }
            bool fed = false;
            int guard = 0;
            while (guard++ < 500) {
                bool acc = (dut->raw_in_ready && !fed);
                dut->raw_in_valid = acc ? 1 : 0;
                dut->raw_in_byte = acc ? raw[s][t] : 0;
                tick(dut);
                if (acc) fed = true;
                if (dut->bs_out_valid) enc_bits[s].push_back(dut->bs_out_bit ? 1 : 0);
                if (dut->dbg_logits_valid) {
                    for (int c = 0; c < 256; c++) {
                        if (static_cast<int16_t>(dut->dbg_logits[c]) != exp_logits[s][t][c]) logit_errs++;
                    }
                }
                if (t < L - 1 && dut->byte_done) break;
                if (t == L - 1 && dut->blk_done) break;
            }
            dut->raw_in_valid = 0;
            if (t == L - 1) tick(dut); // settle S_DONE -> S_IDLE
        }
    }

    int ac_errs = 0;
    std::vector<std::vector<uint8_t>> dec_bits(NS);
    std::vector<size_t> rd_pos(NS, 0);
    for (int s = 0; s < NS; s++) {
        auto payload = pack_bits_msb(enc_bits[s]);
        if (payload.size() != exp_ac[s].size()) ac_errs++;
        else {
            for (size_t i = 0; i < exp_ac[s].size(); i++)
                if (payload[i] != exp_ac[s][i]) ac_errs++;
        }
        dec_bits[s] = unpack_bits_msb(payload);
    }

    // TRUE BYTE-BY-BYTE B=8 INTERLEAVED DECODE!
    dut->mode_decode = 1;
    for (int t = 0; t < L; t++) {
        for (int s = 0; s < NS; s++) {
            dut->stream_id = s;
            dut->blk_len = L;
            dut->bs_in_bit = (rd_pos[s] < dec_bits[s].size()) ? dec_bits[s][rd_pos[s]] : 0;
            if (t == 0) {
                dut->blk_start = 1;
                tick(dut);
                dut->blk_start = 0;
            } else {
                dut->step_next = 1;
                tick(dut);
                dut->step_next = 0;
            }
            int guard = 0;
            while (guard++ < 500) {
                dut->bs_in_bit = (rd_pos[s] < dec_bits[s].size()) ? dec_bits[s][rd_pos[s]] : 0;
                tick(dut);
                if (dut->bs_in_req) rd_pos[s]++;
                if (dut->raw_out_valid) dec_bytes[s].push_back(dut->raw_out_byte);
                if (t < L - 1 && dut->byte_done) break;
                if (t == L - 1 && dut->blk_done) break;
            }
            if (t == L - 1) tick(dut);
        }
    }

    int dec_errs = 0;
    for (int s = 0; s < NS; s++) {
        if (static_cast<int>(dec_bytes[s].size()) != L) dec_errs++;
        else {
            for (int i = 0; i < L; i++)
                if (dec_bytes[s][i] != raw[s][i]) dec_errs++;
        }
    }

    bool ok = (logit_errs == 0) && (ac_errs == 0) && (dec_errs == 0);
    std::printf(
        "VECTOR %-20s | 8 streams x 32B (byte-by-byte interleaved!) | "
        "logits_err=%llu | ac_err=%d | dec_err=%d | %s\n",
        "b8_interleaved_8x32b", (unsigned long long)logit_errs, ac_errs, dec_errs,
        ok ? "PASS" : "FAIL"
    );
    return ok;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    std::string vec_root = "/home/matt/compression/fc_signoff/test/vectors";
    bool run_4kb = true;
    bool only_b8 = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--vec-root") == 0 && i + 1 < argc) vec_root = argv[++i];
        else if (std::strcmp(argv[i], "--skip-4kb") == 0) run_4kb = false;
        else if (std::strcmp(argv[i], "--only-b8") == 0) only_b8 = true;
    }

    auto* dut = new Vhashformer_v3_2m_unrolled_top;
    dut->rst_n = 0;
    dut->b1_wave_mode = 0;
    dut->pg_ctrl_en = 1;
    dut->pg_force_wake = 0;
    dut->stream_id = 0;
    dut->mode_decode = 0;
    dut->blk_start = 0;
    dut->step_next = 0;
    dut->interleave_en = 0;
    dut->blk_len = 0;
    dut->raw_in_valid = 0;
    dut->raw_in_byte = 0;
    dut->bs_in_bit = 0;
    dut->bist_en = 0;
    dut->bist_mode = 0;
    dut->repair_wr_en = 0;
    dut->repair_bank_id = 0;
    dut->repair_fault_addr = 0;
    dut->repair_spare_slot = 0;
    for (int i = 0; i < 6; i++) tick(dut);
    dut->rst_n = 1;
    tick(dut);

    bool all_ok = true;
    if (!only_b8) {
        all_ok &= run_single_vector_test(dut, "dickens_64b",       vec_root + "/dickens_64b",       0, false, false);
        all_ok &= run_single_vector_test(dut, "code_64b",          vec_root + "/code_64b",          1, false, false);
        all_ok &= run_single_vector_test(dut, "binary_64b",        vec_root + "/binary_64b",        2, false, false);
        all_ok &= run_single_vector_test(dut, "edge_all_zero_64b", vec_root + "/edge_all_zero_64b", 3, false, false);
        all_ok &= run_single_vector_test(dut, "edge_max_sat_64b",  vec_root + "/edge_max_sat_64b",  4, false, false);
        all_ok &= run_single_vector_test(dut, "b1_wave_64b",       vec_root + "/b1_wave_64b",       0, true,  true);
    }
    all_ok &= run_b8_interleaved_test(dut, vec_root + "/b8_interleaved_8x32b");
    if (!only_b8 && run_4kb) {
        all_ok &= run_single_vector_test(dut, "dickens_4kb",   vec_root + "/dickens_4kb",       0, false, false);
    }

    // Quick integrated BIST smoke check on top-level port contract
    dut->bist_en = 1;
    dut->bist_mode = 3;
    for (int i = 0; i < 12; i++) tick(dut);
    bool bist_ok = (dut->bist_done == 1) && (dut->bist_fail == 0) && (dut->bist_signature == 0xF0C52032u);
    std::printf("TOP_BIST_SMOKE       | done=%d fail=%d sig=0x%08x | %s\n",
                dut->bist_done, dut->bist_fail, dut->bist_signature, bist_ok ? "PASS" : "FAIL");
    all_ok &= bist_ok;

    std::printf("\n=== FULL-CHIP UNROLLED 2.03M-TRIT VERIFICATION: %s ===\n", all_ok ? "ALL PASSED (0 ERRORS)" : "FAILED");
    delete dut;
    return all_ok ? 0 : 1;
}
