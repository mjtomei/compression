#!/usr/bin/env python3
"""BRAM .mem/.hex Exporter & Golden RTL Test-Vector Generator for `2.1M_Zybo_V3_A4` (XC7Z020).

Exports a real trained `HashFormerV3` checkpoint into:
  1. 16 x 3072-word 72-bit (`bank_00.mem .. bank_15.mem`) Xilinx RAMB36E1 weight ROM files
     (24 rows x 30 trits/cycle = 720 INT4 ternary lanes, 5 trits/byte base-3 packed),
     SELF-VERIFIED bit-for-bit against `BitLinearA.quant_weight()`!
  2. Packed `emb` (INT6_row or INT4_row, 12x6b or 18x4b per 72b word) + `bi_emb` (INT4_row) `.mem` files
     + exact row scales + BOS row, SELF-VERIFIED bit-for-bit!
  3. All scalar parameter `.mem` files (gamma, bias, RMSNorm/SubLN, dw_conv, v_scale, copy_gate)
     and all 6 hardware LUT `.mem` files (`trit5`, `silu`, `sigmoid`, `softplus`, `exp`, `rsqrt`).
  4. `zybo_v3_schedule.json` & `zybo_v3_schedule.svh` (exact ROM addresses & tile counts for RTL FSM).
  5. Stage-by-stage bit-exact RTL golden verification vectors (`golden_vectors_64b.json` + `.hex`)
     for real Silesia `dickens` bytes + full 4096 B FPGA AC compressed bitstream!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from train_v3_canonical import HashFormerV3, PRESETS_V3
from zybo_fpga_golden import (
    FPGABinaryAC,
    FixedPointConfig,
    TRIT5_LUT,
    ZyboFixedPointModel,
    pack_trits_5_per_byte,
    q_clip_int16,
    q_clip_int24,
    q_round_shift,
)


def pack_matrix_to_16x72b_banks(w_trit: np.ndarray, rows_par: int = 24, c_bytes: int = 6) -> np.ndarray:
    """Pack ternary matrix (M, K) into cycle-major words of shape (n_cyc, 16, 9) uint8.

    Each cycle reads 16 banks x 9 bytes (72 bits) = 144 bytes = 24 rows x 6 bytes (30 trits/row).
    Order within cycle: row r in 0..23 owns bytes [6*r .. 6*r + 5]; bank b in 0..15 owns bytes [9*b .. 9*b + 8].
    """
    M, K = w_trit.shape
    c_trits = 5 * c_bytes  # 30 trits/row/cycle
    r_tiles = math.ceil(M / rows_par)
    k_tiles = math.ceil(K / c_trits)
    M_pad = r_tiles * rows_par
    K_pad = k_tiles * c_trits

    wp = np.zeros((M_pad, K_pad), dtype=np.int8)
    wp[:M, :K] = w_trit

    # Reshape into (r_tiles, rows_par, k_tiles, c_bytes, 5) -> pack 5 trits/byte!
    wp5 = wp.reshape(r_tiles, rows_par, k_tiles, c_bytes, 5)
    # Swap to (r_tiles, k_tiles, rows_par, c_bytes, 5) -> cycle-major!
    wp5 = np.transpose(wp5, (0, 2, 1, 3, 4))
    g = (wp5 + 1).astype(np.uint16)
    packed_bytes = (g[..., 0] + 3 * g[..., 1] + 9 * g[..., 2] + 27 * g[..., 3] + 81 * g[..., 4]).astype(np.uint8)
    n_cyc = r_tiles * k_tiles
    return packed_bytes.reshape(n_cyc, 16, 9)


def unpack_16x72b_banks_to_matrix(words: np.ndarray, M: int, K: int, rows_par: int = 24, c_bytes: int = 6) -> np.ndarray:
    """Exact inverse of pack_matrix_to_16x72b_banks using hardware TRIT5_LUT (self-check!)."""
    c_trits = 5 * c_bytes
    r_tiles = math.ceil(M / rows_par)
    k_tiles = math.ceil(K / c_trits)
    b = words.reshape(r_tiles, k_tiles, rows_par, c_bytes)
    trits = TRIT5_LUT[b]  # (r_tiles, k_tiles, rows_par, c_bytes, 5)
    trits = np.transpose(trits, (0, 2, 1, 3, 4)).reshape(r_tiles * rows_par, k_tiles * c_trits)
    return trits[:M, :K]


def write_72b_mem(path: Path, byte_words: np.ndarray):
    """Write (depth, 9) uint8 array as Xilinx $readmemh 72-bit hex lines (byte 8 MSB .. byte 0 LSB)."""
    lines = []
    for row in byte_words:
        val = 0
        for i in range(8, -1, -1):
            val = (val << 8) | int(row[i])
        lines.append(f"{val:018x}")
    path.write_text("\n".join(lines) + "\n")


def write_int_mem(path: Path, arr: np.ndarray, bits: int):
    """Write 1D integer array as two's-complement hex lines of width `bits`."""
    mask = (1 << bits) - 1
    hex_w = (bits + 3) // 4
    flat = np.asarray(arr, dtype=np.int64).reshape(-1)
    lines = [f"{(int(v) & mask):0{hex_w}x}" for v in flat]
    path.write_text("\n".join(lines) + "\n")


def pack_signed_to_72b_words(arr_2d: np.ndarray, bits: int) -> np.ndarray:
    """Pack signed integer 2D table (N_rows, D) with `bits` in {4, 6, 8} into (N_words, 9) uint8.

    For D=288:
      - bits=6 -> 12 vals/72b word -> 24 words/row -> 256*24 = 6144 words = 12.00 RAMB36E1 EXACT!
      - bits=4 -> 18 vals/72b word -> 16 words/row -> 256*16 = 4096 words =  8.00 RAMB36E1 EXACT!
      - bits=8 ->  9 vals/72b word -> 32 words/row -> 256*32 = 8192 words = 16.00 RAMB36E1 EXACT!
    """
    assert 72 % bits == 0
    per_word = 72 // bits
    N, D = arr_2d.shape
    assert D % per_word == 0, f"D={D} not divisible by {per_word}!"
    mask = (1 << bits) - 1
    n_words_row = D // per_word
    out = np.zeros((N * n_words_row, 9), dtype=np.uint8)
    idx = 0
    for r in range(N):
        row = arr_2d[r]
        for w in range(n_words_row):
            word72 = 0
            chunk = row[w * per_word : (w + 1) * per_word]
            for j in range(per_word - 1, -1, -1):
                word72 = (word72 << bits) | (int(chunk[j]) & mask)
            for b in range(9):
                out[idx, b] = (word72 >> (8 * b)) & 0xFF
            idx += 1
    return out


def unpack_72b_words_to_signed(words: np.ndarray, N: int, D: int, bits: int) -> np.ndarray:
    """Inverse of pack_signed_to_72b_words (bit-exact self-check!)."""
    per_word = 72 // bits
    mask = (1 << bits) - 1
    sign_bit = 1 << (bits - 1)
    n_words_row = D // per_word
    out = np.zeros((N, D), dtype=np.int8)
    idx = 0
    for r in range(N):
        for w in range(n_words_row):
            word72 = 0
            for b in range(8, -1, -1):
                word72 = (word72 << 8) | int(words[idx, b])
            for j in range(per_word):
                v = (word72 >> (j * bits)) & mask
                if v >= sign_bit:
                    v -= (1 << bits)
                out[r, w * per_word + j] = v
            idx += 1
    return out


def trace_golden_step(fpm: ZyboFixedPointModel, token_id: int, state: dict) -> dict:
    """Run one streaming step and capture EVERY intermediate RTL stage signal for testbenches."""
    t = state["t"]
    rec = {"t": t, "token_id": int(token_id)}
    h = fpm.emb_q[token_id].copy()
    if fpm.bigram_slots > 0:
        p1 = state["prev_tok_bi"]
        bi_idx = (token_id * 131 + p1 * 17) & (fpm.bigram_slots - 1)
        h = q_clip_int24(h + fpm.bi_emb_q[bi_idx])
        state["prev_tok_bi"] = token_id
        rec["bi_idx"] = int(bi_idx)
    rec["h0"] = h.tolist()

    H, KB, VB = fpm.n_heads, fpm.key_bits, fpm.val_bits
    powers = (1 << np.arange(KB, dtype=np.int64))
    h_idx = np.arange(H)
    last_xn = h

    for li, ld in enumerate(fpm.layers):
        ls = state["layers"][li]
        c = ld["c_split"]
        xn = fpm.hw_rmsnorm(h, ld["n_rec"], fpm.cfg.act_frac)
        # Conv
        st_frac = 4 if fpm.cfg.conv_state_bits == 8 else fpm.cfg.norm_frac
        xn_st = np.clip(q_round_shift(xn, fpm.cfg.norm_frac - st_frac), -128, 127) if fpm.cfg.conv_state_bits == 8 else xn
        cv = np.empty(fpm.d_model, dtype=np.int64)
        for gi, (bk, (wq, bq, ksz, wf)) in enumerate(zip(["conv4_buf", "conv8_buf", "conv16_buf"], ld["convs"])):
            buf = ls[bk]
            buf[:-1] = buf[1:]
            buf[-1] = xn_st[gi * c : (gi + 1) * c]
            acc = np.sum(buf * wq.T, axis=0)
            cv[gi * c : (gi + 1) * c] = q_clip_int16(q_round_shift(acc, st_frac + wf - fpm.cfg.act_frac) + bq)
        hc = q_clip_int16(fpm.silu_lut.eval_int(cv))
        rk = fpm.hw_bitlinear(hc, ld["rec_k"], fpm.cfg.act_frac, fpm.cfg.act_frac)
        rv = fpm.hw_bitlinear(hc, ld["rec_v"], fpm.cfg.act_frac, fpm.cfg.act_frac)
        zt = fpm.sig_lut.eval_int(rk)
        vt = fpm.sp_lut.eval_int(rv)
        ls["h_mingru"] = ((65536 - zt) * ls["h_mingru"] + zt * vt + 32768) >> 16
        h_rec = q_clip_int16(q_round_shift(ls["h_mingru"], fpm.cfg.mingru_frac - fpm.cfg.act_frac))
        h_rec_in = fpm.hw_rmsnorm(h_rec, ld["n_rec_mid"], fpm.cfg.act_frac)
        rec_o = fpm.hw_bitlinear(h_rec_in, ld["rec_out"], fpm.cfg.norm_frac, fpm.cfg.act_frac)
        h_mid = q_clip_int24(h + rec_o)

        xp = fpm.hw_rmsnorm(h_mid, ld["n_par"], fpm.cfg.act_frac)
        last_xn = xp
        qr = fpm.hw_bitlinear(xp, ld["q_proj"], fpm.cfg.norm_frac, fpm.cfg.act_frac).reshape(H, KB)
        vr = fpm.hw_bitlinear(xp, ld["v_proj"], fpm.cfg.norm_frac, fpm.cfg.act_frac).reshape(H, VB)
        qa = ((qr >= 0).astype(np.int64) * powers).sum(axis=-1)
        vb = np.where(vr >= 0, 1, -1).astype(np.int8)
        if t >= 1:
            kp = ls["k_addr_prev"]
            ls["sram_val"][h_idx, kp] = vb
            ls["sram_vld"][h_idx, kp] = True
            vld = ls["sram_vld"][h_idx, qa]
            yb = np.where(vld[:, None], ls["sram_val"][h_idx, qa], 0)
        else:
            yb = np.zeros((H, VB), dtype=np.int8)
        ls["k_addr_prev"] = qa
        y_scaled = (yb.astype(np.int64) * ld["v_scale_q"][:, None]).reshape(H * VB)
        ao = fpm.hw_bitlinear(y_scaled, ld["out_proj"], 12, fpm.cfg.act_frac)

        u = fpm.hw_bitlinear(xp, ld["w1"], fpm.cfg.norm_frac, fpm.cfg.act_frac)
        r = np.maximum(u, 0)
        act = q_clip_int24(q_round_shift(r * r, 2 * fpm.cfg.act_frac - fpm.cfg.ff_act_frac))
        act_in = fpm.hw_rmsnorm(act, ld["n_ff_mid"], fpm.cfg.ff_act_frac)
        ff_o = fpm.hw_bitlinear(act_in, ld["w2"], fpm.cfg.norm_frac, fpm.cfg.act_frac)
        h = q_clip_int24(h_mid + ao + ff_o)

        rec[f"L{li}"] = {
            "n_rec": xn[:16].tolist(),
            "h_mid": h_mid[:16].tolist(),
            "q_addr": qa.tolist(),
            "v_bits0": [int(b > 0) for b in vb[0].tolist()],
            "ao": ao[:16].tolist(),
            "ff_o": ff_o[:16].tolist(),
            "h_out": h[:16].tolist(),
        }

    state["t"] = t + 1
    hn = fpm.hw_rmsnorm(h, fpm.final_norm, fpm.cfg.act_frac)
    logits_q = fpm.hw_bitlinear(hn, fpm.head, fpm.cfg.norm_frac, fpm.cfg.act_frac)
    pred_b, hit_m = fpm.direct_copy.step(token_id, state["copy_sram"])
    raw_g = q_round_shift(last_xn @ fpm.copy_gate_w.T, fpm.cfg.norm_frac + fpm.copy_gate_w_frac - fpm.cfg.act_frac) + fpm.copy_gate_b
    alpha_q16 = fpm.sp_lut.eval_int(q_clip_int16(raw_g))
    alpha_q = q_round_shift(alpha_q16, fpm.cfg.mingru_frac - fpm.cfg.act_frac) * hit_m
    logits_q = logits_q.copy()
    for hi in range(fpm.direct_copy.n_out):
        if hit_m[hi]:
            logits_q[pred_b[hi]] += alpha_q[hi]
    logits_q = q_clip_int16(logits_q)
    rec["copy_pred_b"] = pred_b.tolist()
    rec["copy_hit_m"] = hit_m.tolist()
    rec["copy_alpha_q"] = alpha_q.tolist()
    rec["logits_q"] = logits_q.tolist()
    return rec


def export_zybo_v3(
    ckpt_path: Path,
    out_dir: Path,
    emb_bits: int = 6,
    bi_emb_bits: int = 4,
    gamma_bits: int = 12,
    conv_bits: int = 8,
    n_trace_bytes: int = 64,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    mem_dir = out_dir / "mem"
    mem_dir.mkdir(exist_ok=True)

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    m = HashFormerV3(**PRESETS_V3["2.1M_Zybo_V3_A4"])
    m.load_state_dict(sd, strict=True)
    m.eval()

    fcfg = FixedPointConfig(
        emb_bits=emb_bits, emb_per_row=True,
        bi_emb_bits=bi_emb_bits, bi_emb_per_row=True,
        conv_bits=conv_bits, conv_state_bits=8,
        gamma_bits=gamma_bits, copy_gate_bits=8,
        ac_state_bits=23, ac_freq_bits=14,
    )
    fpm = ZyboFixedPointModel(m, fcfg)

    # 1. Pack ALL BitLinearA matrices into 16 parallel 72-bit banks (3072 deep = 96 RAMB36E1!)
    op_list = []
    for li, ld in enumerate(fpm.layers):
        # Fuse q_proj (72x288) + v_proj (128x288) = 200x288!
        qv_w = np.concatenate([ld["q_proj"]["w_trit"], ld["v_proj"]["w_trit"]], axis=0)
        qv_g = np.concatenate([ld["q_proj"]["gamma_q"], ld["v_proj"]["gamma_q"]], axis=0)
        qv_b = np.concatenate([ld["q_proj"]["bias_q"], np.zeros(ld["v_proj"]["shape"][0], dtype=np.int64)], axis=0)
        op_list += [
            (f"L{li}_rec_k",    ld["rec_k"]["w_trit"],    ld["rec_k"]["gamma_q"],    ld["rec_k"]["bias_q"]),
            (f"L{li}_rec_v",    ld["rec_v"]["w_trit"],    ld["rec_v"]["gamma_q"],    None),
            (f"L{li}_rec_out",  ld["rec_out"]["w_trit"],  ld["rec_out"]["gamma_q"],  None),
            (f"L{li}_qv_fused", qv_w,                     qv_g,                      qv_b),
            (f"L{li}_out_proj", ld["out_proj"]["w_trit"], ld["out_proj"]["gamma_q"], None),
            (f"L{li}_w1",       ld["w1"]["w_trit"],       ld["w1"]["gamma_q"],       None),
            (f"L{li}_w2",       ld["w2"]["w_trit"],       ld["w2"]["gamma_q"],       None),
        ]
    op_list.append(("head", fpm.head["w_trit"], fpm.head["gamma_q"], None))

    bank_chunks = []
    gamma_all = []
    bias_all = []
    schedule = []
    addr_cursor = 0
    for name, w_trit, g_q, b_q in op_list:
        M, K = w_trit.shape
        words = pack_matrix_to_16x72b_banks(w_trit, rows_par=24, c_bytes=6)
        # Self-verify bit-exact unpack!
        w_chk = unpack_16x72b_banks_to_matrix(words, M, K, rows_par=24, c_bytes=6)
        assert np.array_equal(w_trit, w_chk), f"Weight pack/unpack mismatch on {name}!"

        n_cyc = words.shape[0]
        g_off = len(gamma_all)
        gamma_all.extend(g_q.tolist())
        b_off = len(bias_all) if b_q is not None else -1
        if b_q is not None:
            bias_all.extend(b_q.tolist())

        schedule.append({
            "name": name,
            "M": M,
            "K": K,
            "r_tiles": math.ceil(M / 24),
            "k_tiles": math.ceil(K / 30),
            "start_addr": addr_cursor,
            "n_cycles": n_cyc,
            "gamma_offset": g_off,
            "has_bias": b_q is not None,
            "bias_offset": b_off,
        })
        bank_chunks.append(words)
        addr_cursor += n_cyc

    assert addr_cursor <= 3072, f"ROM depth {addr_cursor} exceeds 6x512=3072!"
    all_words = np.zeros((3072, 16, 9), dtype=np.uint8)
    all_words[:addr_cursor] = np.concatenate(bank_chunks, axis=0)
    for bi in range(16):
        write_72b_mem(mem_dir / f"weight_bank_{bi:02d}.mem", all_words[:, bi, :])

    # 2. Pack Byte Embedding (256 rows -> 12/8 RAMB36E1) + BOS row + BigramEmb (256 rows -> 8 RAMB36E1)
    emb_256 = fpm.emb_raw_i8[:256]
    emb_words = pack_signed_to_72b_words(emb_256, emb_bits)
    assert np.array_equal(emb_256, unpack_72b_words_to_signed(emb_words, 256, 288, emb_bits)), "emb pack mismatch!"
    write_72b_mem(mem_dir / f"emb_int{emb_bits}.mem", emb_words)
    write_int_mem(mem_dir / "emb_scales_uq1_15.mem", fpm.emb_scale_q, 16)
    write_int_mem(mem_dir / "bos_emb_q8_8.mem", fpm.emb_q[256], 16)

    bi_256 = fpm.bi_emb_raw_i8[:256]
    bi_words = pack_signed_to_72b_words(bi_256, bi_emb_bits)
    assert np.array_equal(bi_256, unpack_72b_words_to_signed(bi_words, 256, 288, bi_emb_bits)), "bi_emb pack mismatch!"
    write_72b_mem(mem_dir / f"bi_emb_int{bi_emb_bits}.mem", bi_words)
    write_int_mem(mem_dir / "bi_emb_scales_uq1_15.mem", fpm.bi_emb_scale_q, 16)

    # 3. Export Scalars & Hardware PWL LUTs
    write_int_mem(mem_dir / f"gamma_uq1_{gamma_bits-1}.mem", np.array(gamma_all, dtype=np.int64), gamma_bits)
    write_int_mem(mem_dir / "bias_q8_8.mem", np.array(bias_all, dtype=np.int64), 16)

    norms_all, conv_w_all, conv_b_all, vscale_all = [], [], [], []
    for ld in fpm.layers:
        norms_all += [ld["n_rec"], ld["n_rec_mid"], ld["n_par"], ld["n_ff_mid"]]
        for wq, bq, _, _ in ld["convs"]:
            conv_w_all.append(wq.reshape(-1))
            conv_b_all.append(bq.reshape(-1))
        vscale_all.append(ld["v_scale_q"])
    norms_all.append(fpm.final_norm)
    write_int_mem(mem_dir / "rmsnorm_q5_11.mem", np.concatenate(norms_all), 16)
    write_int_mem(mem_dir / f"conv_w_int{conv_bits}.mem", np.concatenate(conv_w_all), conv_bits)
    write_int_mem(mem_dir / "conv_b_q8_8.mem", np.concatenate(conv_b_all), 16)
    write_int_mem(mem_dir / "vscale_q4_12.mem", np.concatenate(vscale_all), 16)
    write_int_mem(mem_dir / "copy_gate_w_int8.mem", fpm.copy_gate_w, 8)
    write_int_mem(mem_dir / "copy_gate_b_q8_8.mem", fpm.copy_gate_b, 16)

    # Base-3 256 x 10b trit5 unpack ROM (2b per trit: 00=0, 01=+1, 11=-1)
    trit5_rom = np.zeros(256, dtype=np.int64)
    for b in range(243):
        word10 = 0
        for i in range(4, -1, -1):
            tval = int(TRIT5_LUT[b, i])
            enc = 1 if tval == 1 else (3 if tval == -1 else 0)
            word10 = (word10 << 2) | enc
        trit5_rom[b] = word10
    write_int_mem(mem_dir / "lut_trit5_256x10b.mem", trit5_rom, 10)
    write_int_mem(mem_dir / "lut_silu_257x16b.mem", fpm.silu_lut.table, 16)
    write_int_mem(mem_dir / "lut_sigmoid_257x18b.mem", fpm.sig_lut.table, 18)
    write_int_mem(mem_dir / "lut_softplus_257x24b.mem", fpm.sp_lut.table, 24)
    write_int_mem(mem_dir / "lut_exp_257x20b.mem", fpm.exp_lut.table, 20)
    write_int_mem(mem_dir / "lut_rsqrt_257x18b.mem", fpm.rsqrt_lut, 18)

    # 4. Write schedule JSON + SV header
    manifest = {
        "checkpoint": str(ckpt_path),
        "preset": "2.1M_Zybo_V3_A4",
        "cfg": m.cfg,
        "fixed_point": {
            "act_frac": fcfg.act_frac, "norm_frac": fcfg.norm_frac, "ff_act_frac": fcfg.ff_act_frac,
            "emb_bits": emb_bits, "bi_emb_bits": bi_emb_bits, "gamma_bits": gamma_bits,
            "conv_bits": conv_bits, "copy_gate_w_frac": fpm.copy_gate_w_frac,
            "ac_state_bits": fcfg.ac_state_bits, "ac_freq_bits": fcfg.ac_freq_bits,
        },
        "rom_used_depth": addr_cursor,
        "rom_total_depth": 3072,
        "rom_weight_bram36": 96,
        "schedule": schedule,
    }
    (out_dir / "zybo_v3_schedule.json").write_text(json.dumps(manifest, indent=2))

    sv_lines = [
        "// Auto-generated by export_zybo_v3_mem.py from HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt",
        "`ifndef ZYBO_V3_SCHEDULE_SVH",
        "`define ZYBO_V3_SCHEDULE_SVH",
        f"localparam int D_MODEL         = {m.cfg['d_model']};",
        f"localparam int N_LAYERS        = {m.cfg['n_layers']};",
        f"localparam int N_HEADS         = {m.cfg['n_heads']};",
        f"localparam int D_FF            = {m.cfg['d_ff']};",
        f"localparam int KEY_BITS        = {m.cfg['key_bits']};",
        f"localparam int VAL_BITS        = {m.cfg['val_bits']};",
        f"localparam int COPY_HEADS      = {len(m.cfg['copy_ngrams'])};",
        f"localparam int COPY_WAYS       = {m.cfg['copy_ways']};",
        f"localparam int BIGRAM_SLOTS    = {m.cfg['bigram_slots']};",
        f"localparam int ACT_BITS        = {m.cfg['act_bits']};",
        f"localparam int ACT_QMAX        = {(1 << (m.cfg['act_bits'] - 1)) - 1};",
        f"localparam int EMB_BITS        = {emb_bits};",
        f"localparam int BI_EMB_BITS     = {bi_emb_bits};",
        f"localparam int GAMMA_BITS      = {gamma_bits};",
        f"localparam int COPY_GATE_FRAC  = {fpm.copy_gate_w_frac};",
        f"localparam int AC_STATE_BITS   = {fcfg.ac_state_bits};",
        f"localparam int AC_FREQ_BITS    = {fcfg.ac_freq_bits};",
        f"localparam int ROM_USED_DEPTH  = {addr_cursor};",
    ]
    for s in schedule:
        u = s["name"].upper()
        sv_lines.append(
            f"localparam int ADDR_{u:12s} = {s['start_addr']:4d}; "
            f"// M={s['M']:4d} K={s['K']:4d} r_tiles={s['r_tiles']:2d} k_tiles={s['k_tiles']:2d} cyc={s['n_cycles']:3d}"
        )
    sv_lines.append("`endif")
    (out_dir / "zybo_v3_schedule.svh").write_text("\n".join(sv_lines) + "\n")

    # 5. Export Golden RTL Test Vectors on real Silesia `dickens` block!
    raw_4k = np.frombuffer(Path("/home/matt/compression/data/bench_v2/silesia/dickens").read_bytes()[:4096], dtype=np.uint8)
    x_in = np.empty(4096, dtype=np.int64); x_in[0] = 256; x_in[1:] = raw_4k[:-1]
    st = fpm.init_stream_state()
    traces = [trace_golden_step(fpm, int(x_in[t]), st) for t in range(n_trace_bytes)]

    # Full 4 KB AC bitstream for top-level end-to-end RTL verification
    logits_vec, _ = fpm.forward_block_logits(x_in)
    for t in range(n_trace_bytes):
        assert traces[t]["logits_q"] == logits_vec[t].tolist(), f"Golden trace mismatch at t={t}!"
    exp_w = fpm.logits_to_exp_weights(logits_vec)
    ac = FPGABinaryAC(fcfg.ac_state_bits, fcfg.ac_freq_bits)
    framed = ac.encode_block_framed(raw_4k, exp_w)

    (out_dir / "golden_vectors_dickens_64b.json").write_text(json.dumps({
        "file": "silesia/dickens",
        "n_trace_bytes": n_trace_bytes,
        "full_4kb_ac_bytes": len(framed),
        "full_4kb_bpb": round(len(framed) * 8.0 / 4096.0, 4),
        "traces": traces,
    }, indent=2))
    (out_dir / "dickens_4kb_raw.hex").write_text("\n".join(f"{b:02x}" for b in raw_4k) + "\n")
    (out_dir / "dickens_4kb_ac_golden.hex").write_text("\n".join(f"{b:02x}" for b in framed) + "\n")

    print(f"[EXPORT OK] {out_dir}")
    print(f"  Weight ROM: 16 banks x 3072 x 72b ({addr_cursor}/3072 words used, 96 RAMB36E1, bit-exact verified!)")
    print(f"  Emb + BiEmb: emb_int{emb_bits}.mem ({len(emb_words)} x 72b) + bi_emb_int{bi_emb_bits}.mem ({len(bi_words)} x 72b) (bit-exact verified!)")
    print(f"  Golden Vectors: {n_trace_bytes}B stage trace + 4096B -> {len(framed)}B ({len(framed)*8/4096:.4f} bpb) AC bitstream!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/matt/compression/results/HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt")
    ap.add_argument("--out_dir", default="/home/matt/compression/zybo_v3_export")
    ap.add_argument("--emb_bits", type=int, default=6)
    ap.add_argument("--bi_emb_bits", type=int, default=4)
    ap.add_argument("--gamma_bits", type=int, default=12)
    ap.add_argument("--conv_bits", type=int, default=8)
    ap.add_argument("--n_trace_bytes", type=int, default=64)
    args = ap.parse_args()
    torch.set_num_threads(4)
    export_zybo_v3(
        Path(args.ckpt), Path(args.out_dir),
        emb_bits=args.emb_bits, bi_emb_bits=args.bi_emb_bits,
        gamma_bits=args.gamma_bits, conv_bits=args.conv_bits,
        n_trace_bytes=args.n_trace_bytes,
    )


if __name__ == "__main__":
    main()
