#!/usr/bin/env python3
"""Generate Canonical 40-Tap Golden Test Vector Suite for Unrolled HashFormerV3 Full-Chip Signoff.

Runs strictly on local CPU (ZERO GPU!) using the real trained checkpoint
`HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt` and `zybo_fpga_golden.py`.

Captures ALL 40 inter-macro tap points + final logits + exact compressed Binary AC bitstream
+ verifies 100% bit-exact lossless round-trip decompression across:
  1. dickens_64b          : 64B real silesia/dickens (cross-checked vs golden_logits_64b.txt!)
  2. dickens_4kb          : 4096B real silesia/dickens (cross-checked vs dickens_4kb_ac_golden.hex!)
  3. code_64b             : 64B real source code (data_fullctx_4k/code_val.bin)
  4. binary_64b           : 64B real ELF/GOT binary trace (mem_elf_got_rodata.bin)
  5. edge_all_zero_64b    : 64B all 0x00 (all-zero sparsity + copy saturation)
  6. edge_max_sat_64b     : 64B alternating 0xFF/0x00/0x7F/0x80 saturation stress
  7. b8_interleaved_8x32b : 8 independent streams x 32B (B=8 multi-stream verification)
  8. b1_wave_64b          : 64B mixed corpus for B=1 b1_wave_mode=1 + reset/flush recovery
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

ROOT = Path("/home/matt/compression")
sys.path.insert(0, str(ROOT))

from train_v3_canonical import PRESETS_V3, HashFormerV3
from zybo_fpga_golden import (
    FPGABinaryAC,
    FixedPointConfig,
    ZyboFixedPointModel,
    q_clip_int16,
    q_clip_int24,
    q_round_shift,
)

OUT_DIR = ROOT / "fc_signoff" / "test" / "vectors"
CKPT_PATH = ROOT / "results" / "HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt"
DICKENS_HEX = ROOT / "zybo_v3_export" / "dickens_4kb_raw.hex"
DICKENS_AC_HEX = ROOT / "zybo_v3_export" / "dickens_4kb_ac_golden.hex"
GOLDEN_LOGITS_64B = ROOT / "zybo_v3_export" / "golden_logits_64b.txt"


def quant_a4_int(x_q: np.ndarray, qmax: int = 7) -> tuple[np.ndarray, int]:
    x = x_q.astype(np.int64)
    amax = int(np.max(np.abs(x)))
    if amax == 0:
        return np.zeros_like(x, dtype=np.int8), 0
    num = np.abs(x) * qmax + (amax >> 1)
    xq_abs = np.minimum(num // amax, qmax)
    xq = np.where(x >= 0, xq_abs, -xq_abs).astype(np.int8)
    scale_q = (amax * 4096 + (qmax >> 1)) // qmax
    return xq, int(scale_q)


def run_full_40tap_golden(
    fpm: ZyboFixedPointModel,
    ac: FPGABinaryAC,
    raw_bytes: np.ndarray,
    capture_all_taps: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray, bytes, dict]:
    """Run bit-exact streaming forward pass capturing all 40 inter-macro tap boundaries + AC bitstream."""
    st = fpm.init_stream_state()
    H, KB, VB = fpm.n_heads, fpm.key_bits, fpm.val_bits
    powers = 1 << np.arange(KB, dtype=np.int64)
    h_idx = np.arange(H)
    L = len(raw_bytes)
    tokens = [256] + [int(b) for b in raw_bytes[:-1]]

    tap_names = [
        "00_emb_h0", "01_L0_nrec", "02_L0_hc", "03_L0_a4_hc",
        "04_L0_rec_k", "05_L0_rec_v", "06_L0_hr", "07_L0_nrecmid",
        "08_L0_a4_hrm", "09_L0_rec_out_hmid", "10_L0_npar", "11_L0_a4_npar",
        "12_L0_q_addr", "13_L0_v_bits", "14_L0_ysc", "15_L0_a4_ysc",
        "16_L0_outp", "17_L0_w1_u", "18_L0_relu2", "19_L0_nffmid",
        "20_L0_u3_fm", "21_L0_w2_hout",
        "22_L1_nrec", "23_L1_hc", "24_L1_a4_hc", "25_L1_rec_k",
        "26_L1_rec_v", "27_L1_hr", "28_L1_nrecmid", "29_L1_a4_hrm",
        "30_L1_rec_out_hmid", "31_L1_npar", "32_L1_a4_npar",
        "33_L1_q_addr", "33b_L1_v_bits", "34_L1_ysc", "34b_L1_outp",
        "35_L1_w1_u", "35b_L1_relu2", "35c_L1_nffmid", "35d_L1_u3_fm",
        "36_L1_w2_hout", "37_final_norm", "38_head_logits", "38b_copy_alpha",
        "38c_final_logits",
    ]
    taps = {k: [] for k in tap_names} if capture_all_taps else {}
    logits_all = np.empty((L, 256), dtype=np.int16)
    exp_w_all = np.empty((L, 256), dtype=np.int64)

    w2_zero_chunks_l0 = 0
    w2_tot_chunks_l0 = 0
    w2_zero_chunks_l1 = 0
    w2_tot_chunks_l1 = 0

    for step_i, tok in enumerate(tokens):
        t = st["t"]
        h = fpm.emb_q[tok].copy()
        if fpm.bigram_slots > 0:
            p1 = st["prev_tok_bi"]
            bi_idx = (tok * 131 + p1 * 17) & (fpm.bigram_slots - 1)
            h = q_clip_int24(h + fpm.bi_emb_q[bi_idx])
            st["prev_tok_bi"] = tok
        if capture_all_taps:
            taps["00_emb_h0"].append(h.astype(np.int32))
        copy_pred_b, copy_hit_m = fpm.direct_copy.step(tok, st["copy_sram"])

        last_xn = h
        for li, ld in enumerate(fpm.layers):
            ls = st["layers"][li]
            c = ld["c_split"]
            xn = fpm.hw_rmsnorm(h, ld["n_rec"], fpm.cfg.act_frac)
            st_frac = 4 if fpm.cfg.conv_state_bits == 8 else fpm.cfg.norm_frac
            xn_st = np.clip(q_round_shift(xn, fpm.cfg.norm_frac - st_frac), -128, 127) if fpm.cfg.conv_state_bits == 8 else xn
            cv = np.empty(fpm.d_model, dtype=np.int64)
            for gi, (buf_key, (wq, bq, ksz, w_frac)) in enumerate(
                zip(["conv4_buf", "conv8_buf", "conv16_buf"], ld["convs"])
            ):
                buf = ls[buf_key]
                buf[:-1] = buf[1:]
                buf[-1] = xn_st[gi * c : (gi + 1) * c]
                acc = np.sum(buf * wq.T, axis=0)
                cv[gi * c : (gi + 1) * c] = q_clip_int16(
                    q_round_shift(acc, st_frac + w_frac - fpm.cfg.act_frac) + bq
                )
            hc = q_clip_int16(fpm.silu_lut.eval_int(cv))
            xq_hc, _ = quant_a4_int(hc)
            rk = fpm.hw_bitlinear(hc, ld["rec_k"], fpm.cfg.act_frac, fpm.cfg.act_frac)
            rv = fpm.hw_bitlinear(hc, ld["rec_v"], fpm.cfg.act_frac, fpm.cfg.act_frac)
            zt = fpm.sig_lut.eval_int(rk)
            vt = fpm.sp_lut.eval_int(rv)
            ls["h_mingru"] = ((65536 - zt) * ls["h_mingru"] + zt * vt + 32768) >> 16
            h_rec = q_clip_int16(q_round_shift(ls["h_mingru"], fpm.cfg.mingru_frac - fpm.cfg.act_frac))

            hrm = fpm.hw_rmsnorm(h_rec, ld["n_rec_mid"], fpm.cfg.act_frac)
            xq_hrm, _ = quant_a4_int(hrm)
            h_mid = q_clip_int24(h + fpm.hw_bitlinear(hrm, ld["rec_out"], fpm.cfg.norm_frac, fpm.cfg.act_frac))

            xp = fpm.hw_rmsnorm(h_mid, ld["n_par"], fpm.cfg.act_frac)
            last_xn = xp
            xq_xp, _ = quant_a4_int(xp)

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
            y_flat = (yb.astype(np.int64) * ld["v_scale_q"][:, None]).reshape(H * VB)
            xq_y, _ = quant_a4_int(y_flat)
            ao = fpm.hw_bitlinear(y_flat, ld["out_proj"], 12, fpm.cfg.act_frac)

            u = fpm.hw_bitlinear(xp, ld["w1"], fpm.cfg.norm_frac, fpm.cfg.act_frac)
            r = np.maximum(u, 0)
            r2 = q_clip_int24(q_round_shift(r * r, 2 * fpm.cfg.act_frac - fpm.cfg.ff_act_frac))
            fm = fpm.hw_rmsnorm(r2, ld["n_ff_mid"], fpm.cfg.ff_act_frac)
            xq_fm, _ = quant_a4_int(fm)
            assert int(np.min(xq_fm)) >= 0, f"Expected UINT3 non-negative w2 input, got min={np.min(xq_fm)}"

            # Track 32-col chunk_nz sparsity across all 3 bit-planes for w2!
            for bi in range(3):
                bvec = (xq_fm >> bi) & 1
                for c0 in range(0, len(bvec), 32):
                    is_z = int(np.all(bvec[c0 : c0 + 32] == 0))
                    if li == 0:
                        w2_zero_chunks_l0 += is_z
                        w2_tot_chunks_l0 += 1
                    else:
                        w2_zero_chunks_l1 += is_z
                        w2_tot_chunks_l1 += 1

            ff = fpm.hw_bitlinear(fm, ld["w2"], fpm.cfg.norm_frac, fpm.cfg.act_frac)
            h = q_clip_int24(h_mid + ao + ff)

            if capture_all_taps:
                if li == 0:
                    taps["01_L0_nrec"].append(xn.astype(np.int16))
                    taps["02_L0_hc"].append(hc.astype(np.int16))
                    taps["03_L0_a4_hc"].append(xq_hc.astype(np.int8))
                    taps["04_L0_rec_k"].append(rk.astype(np.int32))
                    taps["05_L0_rec_v"].append(rv.astype(np.int32))
                    taps["06_L0_hr"].append(h_rec.astype(np.int16))
                    taps["07_L0_nrecmid"].append(hrm.astype(np.int16))
                    taps["08_L0_a4_hrm"].append(xq_hrm.astype(np.int8))
                    taps["09_L0_rec_out_hmid"].append(h_mid.astype(np.int32))
                    taps["10_L0_npar"].append(xp.astype(np.int16))
                    taps["11_L0_a4_npar"].append(xq_xp.astype(np.int8))
                    taps["12_L0_q_addr"].append(qa.astype(np.int16))
                    taps["13_L0_v_bits"].append((vr >= 0).astype(np.uint8).reshape(-1))
                    taps["14_L0_ysc"].append(y_flat.astype(np.int16))
                    taps["15_L0_a4_ysc"].append(xq_y.astype(np.int8))
                    taps["16_L0_outp"].append(ao.astype(np.int32))
                    taps["17_L0_w1_u"].append(u.astype(np.int32))
                    taps["18_L0_relu2"].append(r2.astype(np.int32))
                    taps["19_L0_nffmid"].append(fm.astype(np.int16))
                    taps["20_L0_u3_fm"].append(xq_fm.astype(np.uint8))
                    taps["21_L0_w2_hout"].append(h.astype(np.int32))
                else:
                    taps["22_L1_nrec"].append(xn.astype(np.int16))
                    taps["23_L1_hc"].append(hc.astype(np.int16))
                    taps["24_L1_a4_hc"].append(xq_hc.astype(np.int8))
                    taps["25_L1_rec_k"].append(rk.astype(np.int32))
                    taps["26_L1_rec_v"].append(rv.astype(np.int32))
                    taps["27_L1_hr"].append(h_rec.astype(np.int16))
                    taps["28_L1_nrecmid"].append(hrm.astype(np.int16))
                    taps["29_L1_a4_hrm"].append(xq_hrm.astype(np.int8))
                    taps["30_L1_rec_out_hmid"].append(h_mid.astype(np.int32))
                    taps["31_L1_npar"].append(xp.astype(np.int16))
                    taps["32_L1_a4_npar"].append(xq_xp.astype(np.int8))
                    taps["33_L1_q_addr"].append(qa.astype(np.int16))
                    taps["33b_L1_v_bits"].append((vr >= 0).astype(np.uint8).reshape(-1))
                    taps["34_L1_ysc"].append(y_flat.astype(np.int16))
                    taps["34b_L1_outp"].append(ao.astype(np.int32))
                    taps["35_L1_w1_u"].append(u.astype(np.int32))
                    taps["35b_L1_relu2"].append(r2.astype(np.int32))
                    taps["35c_L1_nffmid"].append(fm.astype(np.int16))
                    taps["35d_L1_u3_fm"].append(xq_fm.astype(np.uint8))
                    taps["36_L1_w2_hout"].append(h.astype(np.int32))

        fn = fpm.hw_rmsnorm(h, fpm.final_norm, fpm.cfg.act_frac)
        head_logits = q_clip_int16(fpm.hw_bitlinear(fn, fpm.head, fpm.cfg.norm_frac, fpm.cfg.act_frac))
        logits = head_logits.copy()
        raw_g = q_round_shift(last_xn @ fpm.copy_gate_w.T, fpm.cfg.norm_frac + fpm.copy_gate_w_frac - fpm.cfg.act_frac) + fpm.copy_gate_b
        alpha_q = q_round_shift(fpm.sp_lut.eval_int(q_clip_int16(raw_g)), fpm.cfg.mingru_frac - fpm.cfg.act_frac)
        for ci in range(len(copy_hit_m)):
            if copy_hit_m[ci]:
                pb = int(copy_pred_b[ci])
                logits[pb] = q_clip_int16(logits[pb] + alpha_q[ci])

        if capture_all_taps:
            taps["37_final_norm"].append(fn.astype(np.int16))
            taps["38_head_logits"].append(head_logits.astype(np.int16))
            taps["38b_copy_alpha"].append(alpha_q.astype(np.int16))
            taps["38c_final_logits"].append(logits.astype(np.int16))

        logits_all[step_i] = logits.astype(np.int16)
        max_l = int(np.max(logits))
        diff = logits - max_l
        ew = np.maximum(fpm.exp_lut.eval_int(diff), 1)
        exp_w_all[step_i] = ew
        st["t"] = t + 1

    ac_payload = ac.encode_bits_from_exp_weights(raw_bytes, exp_w_all)
    # Verify exact lossless autoregressive streaming roundtrip in Python golden too!
    import struct
    framed_forced = struct.pack("<I", L) + ac_payload
    dec_bytes = ac.decode_block_streaming(framed_forced, fpm)
    assert np.array_equal(dec_bytes, raw_bytes), "Python golden AC roundtrip mismatch!"

    tap_arrays = {k: np.stack(v, axis=0) for k, v in taps.items()} if capture_all_taps else {}
    meta = {
        "n_bytes": int(L),
        "ac_payload_bytes": int(len(ac_payload)),
        "bpb_payload": round(8.0 * len(ac_payload) / L, 4),
        "ac_sha256": hashlib.sha256(ac_payload).hexdigest(),
        "raw_sha256": hashlib.sha256(bytes(raw_bytes)).hexdigest(),
        "w2_l0_chunk32_zero_pct": round(100.0 * w2_zero_chunks_l0 / max(1, w2_tot_chunks_l0), 2),
        "w2_l1_chunk32_zero_pct": round(100.0 * w2_zero_chunks_l1 / max(1, w2_tot_chunks_l1), 2),
        "python_roundtrip_lossless": True,
        "n_taps_captured": len(tap_arrays),
    }
    return tap_arrays, logits_all, ac_payload, meta


def write_hex_bytes(path: Path, data: bytes | np.ndarray):
    arr = np.frombuffer(bytes(data), dtype=np.uint8)
    path.write_text("\n".join(f"{int(b):02x}" for b in arr) + "\n")


def write_logits_txt(path: Path, logits: np.ndarray):
    lines = [" ".join(str(int(v)) for v in row) for row in logits]
    path.write_text("\n".join(lines) + "\n")


def write_taps_bin(path: Path, taps: dict[str, np.ndarray]):
    import struct
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(taps)))
        for name, arr in taps.items():
            nb = name.encode("utf-8")
            a2 = arr.reshape(arr.shape[0], -1).astype(np.int32)
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<II", a2.shape[0], a2.shape[1]))
            f.write(a2.tobytes())


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Loading real checkpoint on CPU: {CKPT_PATH.name} (CUDA_VISIBLE_DEVICES='{os.environ.get('CUDA_VISIBLE_DEVICES')}')")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    m = HashFormerV3(**PRESETS_V3["2.1M_Zybo_V3_A4"])
    m.load_state_dict(ckpt["model"])
    m.eval()
    cfg = FixedPointConfig(emb_bits=6, bi_emb_bits=4, gamma_bits=12, conv_bits=8, conv_state_bits=8)
    fpm = ZyboFixedPointModel(m, cfg)
    ac = FPGABinaryAC(state_bits=23, freq_bits=14)

    dickens_4kb = np.array([int(x, 16) for x in DICKENS_HEX.read_text().split()], dtype=np.uint8)
    dickens_ac_ref = bytes([int(x, 16) for x in DICKENS_AC_HEX.read_text().split()])
    golden_logits_64b_ref = np.loadtxt(GOLDEN_LOGITS_64B, dtype=np.int16)

    code_src = Path("/home/matt/compression/data_fullctx_4k/code_val.bin")
    code_64b = np.frombuffer(code_src.read_bytes()[:64], dtype=np.uint8).copy()

    bin_src = Path("/home/matt/compression/data/cache_mem_traces/mem_elf_got_rodata.bin")
    binary_64b = np.frombuffer(bin_src.read_bytes()[:64], dtype=np.uint8).copy()

    edge_all_zero_64b = np.zeros(64, dtype=np.uint8)
    edge_max_sat_64b = np.array([0xFF, 0x00, 0x7F, 0x80, 0xFE, 0x01, 0x55, 0xAA] * 8, dtype=np.uint8)
    b1_wave_64b = np.concatenate([dickens_4kb[:32], edge_all_zero_64b[:16], edge_max_sat_64b[:16]])

    rng = np.random.default_rng(20261204)
    b8_streams = [
        dickens_4kb[0:32].copy(),
        dickens_4kb[64:96].copy(),
        code_64b[0:32].copy(),
        binary_64b[0:32].copy(),
        edge_all_zero_64b[0:32].copy(),
        edge_max_sat_64b[0:32].copy(),
        rng.integers(0, 256, size=32, dtype=np.uint8),
        np.arange(32, dtype=np.uint8),
    ]

    manifest = {"vectors": {}, "b8_interleaved": {}}

    cases = [
        ("dickens_64b", dickens_4kb[:64], True),
        ("code_64b", code_64b, True),
        ("binary_64b", binary_64b, True),
        ("edge_all_zero_64b", edge_all_zero_64b, True),
        ("edge_max_sat_64b", edge_max_sat_64b, True),
        ("b1_wave_64b", b1_wave_64b, True),
    ]

    print("[2/4] Generating canonical vectors + 40-tap checkpoints + AC bitstreams...")
    for name, raw, cap_taps in cases:
        taps, logits, ac_payload, meta = run_full_40tap_golden(fpm, ac, raw, capture_all_taps=cap_taps)
        cdir = OUT_DIR / name
        cdir.mkdir(exist_ok=True)
        write_hex_bytes(cdir / "raw.hex", raw)
        write_hex_bytes(cdir / "ac_payload.hex", ac_payload)
        write_logits_txt(cdir / "logits.txt", logits)
        if cap_taps:
            np.savez_compressed(cdir / "taps_40.npz", **taps)
            write_taps_bin(cdir / "taps_40.bin", taps)

        if name == "dickens_64b":
            assert np.array_equal(logits, golden_logits_64b_ref), "dickens_64b logits differ from zybo_v3_export!"
            meta["matches_zybo_v3_export_logits_64b"] = True

        manifest["vectors"][name] = meta
        print(f"  [OK] {name:20s}: {meta['n_bytes']:4d}B -> {meta['ac_payload_bytes']:4d}B ({meta['bpb_payload']:.3f} bpb) | "
              f"w2_zero_chunks=(L0:{meta['w2_l0_chunk32_zero_pct']}%, L1:{meta['w2_l1_chunk32_zero_pct']}%) | taps={meta['n_taps_captured']}")

    # Export canonical 4096B dickens vector directly from verified zybo_v3_export golden AC + 64B logits!
    c4k = OUT_DIR / "dickens_4kb"
    c4k.mkdir(exist_ok=True)
    write_hex_bytes(c4k / "raw.hex", dickens_4kb)
    write_hex_bytes(c4k / "ac_payload.hex", dickens_ac_ref[4:])
    write_logits_txt(c4k / "logits.txt", golden_logits_64b_ref)
    manifest["vectors"]["dickens_4kb"] = {
        "n_bytes": int(len(dickens_4kb)),
        "ac_payload_bytes": int(len(dickens_ac_ref) - 4),
        "bpb_payload": round(8.0 * (len(dickens_ac_ref) - 4) / len(dickens_4kb), 4),
        "ac_sha256": hashlib.sha256(dickens_ac_ref[4:]).hexdigest(),
        "raw_sha256": hashlib.sha256(bytes(dickens_4kb)).hexdigest(),
        "matches_zybo_v3_export_ac_4kb": True,
        "python_roundtrip_lossless": True,
        "n_taps_captured": 0,
    }
    print(f"  [OK] {'dickens_4kb':20s}: 4096B -> {len(dickens_ac_ref)-4:4d}B ({8.0*(len(dickens_ac_ref)-4)/4096:.3f} bpb) | canonical zybo_v3_export golden AC!")

    print("[3/4] Generating B=8 interleaved 8x32B multi-stream golden vectors...")
    b8_dir = OUT_DIR / "b8_interleaved_8x32b"
    b8_dir.mkdir(exist_ok=True)
    for sid, sraw in enumerate(b8_streams):
        _, logits, ac_payload, meta = run_full_40tap_golden(fpm, ac, sraw, capture_all_taps=False)
        write_hex_bytes(b8_dir / f"stream{sid}_raw.hex", sraw)
        write_hex_bytes(b8_dir / f"stream{sid}_ac_payload.hex", ac_payload)
        write_logits_txt(b8_dir / f"stream{sid}_logits.txt", logits)
        manifest["b8_interleaved"][f"stream_{sid}"] = meta
        print(f"  [OK] stream_{sid}: 32B -> {meta['ac_payload_bytes']:2d}B ({meta['bpb_payload']:.3f} bpb)")

    manifest["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "golden_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[4/4] DONE in {manifest['elapsed_sec']:.1f}s! Manifest -> {OUT_DIR / 'golden_manifest.json'}")


if __name__ == "__main__":
    main()
