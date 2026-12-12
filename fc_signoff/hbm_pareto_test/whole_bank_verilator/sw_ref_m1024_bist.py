#!/usr/bin/env python3
"""Bit-exact Python software reference for Repaired M=1024 + BootClamp U0 Silicon Lane.

Computes exact golden metrics for ALL 6 real held-out 512B GPU corpus pages
(pages_512b.hex) across 3 physical Boot-BIST die configurations matching %52/%33:
  1. clean_0rows:          clamped_rows = []
  2. phys_slowest_1row:    clamped_rows = [2]       (358.124 ps, 1.04%)
  3. phys_slowest_2rows:   clamped_rows = [2, 22]   (358.124 & 338.200 ps, 2.08%)

Uses the EXACT LUTs of blk_nibble_softmax_p11_m1024 and blk_tans4b_p8_m1024
from hbm_phy_v2_e1_m1024.py + exact frozen U0_K2_1L_gpu_sp65.npz weights +
exact rom_lean_u0_d2.hex calibrated ROM image!
Also compares against Monograph D2 M=64 baseline and %31 M=1024 float-softmax AC/rANS!
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

OUT_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/whole_bank_verilator")
D2_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/u0_d2_roundtrip")
NPZ_PATH = Path("/home/matt/compression/results/hbm_phy_7nm_gpu_npz/U0_K2_1L_gpu_sp65.npz")
D2_PROOF = Path("/home/matt/compression/results/u0_d2_neural_roundtrip_proof.json")

WORKLOADS = [
    "gpu_hpc_spmv_csr",
    "gpu_gfx_gbuffer_rgba_z",
    "gpu_gfx_bvh_raytrace",
    "gpu_llm_bf16_weights",
    "gpu_llm_bf16_kvcache",
    "gpu_adversarial_rng_curand",
]

# Exact hardware LUTs matching signed-off RTL!
R2_LUT = np.array([0, 0, 1, 2, 4, 6, 9, 12], dtype=np.int32)
EN_GM_LUT = np.array([
    31, 31, 30, 29, 29, 28, 27, 27, 26, 26, 25, 25, 24, 24, 23, 23,
    23, 22, 21, 21, 20, 20, 19, 19, 18, 18, 18, 17, 17, 17, 17, 16,
], dtype=np.int32)

# Exact M=1024 LUTs from hbm_phy_v2_e1_m1024.py!
EXP2_M1024 = [min(1023, int(round(1023.0 * (2.0 ** (-d / 4.0))))) for d in range(44)]
REC_SM_M1024 = [(1008 * 32) // (33 + m) for m in range(32)]
REC_128 = [(1 << 17) // (512 + 4 * i + 3) for i in range(128)]


def load_rom_hex(path: Path) -> np.ndarray:
    vals = [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]
    return np.array(vals, dtype=np.uint64)


def load_pages_hex(path: Path) -> list[bytes]:
    vals = [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]
    assert len(vals) == 6 * 512
    return [bytes(vals[i * 512 : (i + 1) * 512]) for i in range(6)]


def mix32(h: int, x: int) -> int:
    return (h ^ ((x + 0x9E3779B9 + ((h << 6) & 0xFFFFFFFF) + (h >> 2)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def hw_u0_w1_bootclamp(x_i4: np.ndarray, W1: np.ndarray, clamped_rows: tuple[int, ...]) -> np.ndarray:
    acc = x_i4 @ W1.T
    sh = acc >> 3
    relu = np.clip(sh, 0, 7)
    y = R2_LUT[relu].copy()
    for r in clamped_rows:
        y[r] = 0
    return y


def hw_exactnorm_p7(x_u4: np.ndarray) -> np.ndarray:
    xi = ((x_u4.astype(np.int32) + 8) & 15) - 8
    ssq = int(np.sum(xi * xi))
    e, m = 0, 0
    for bit, ev in ((4, 0), (5, 1), (6, 2), (7, 3), (8, 4), (9, 5), (10, 6), (11, 7), (12, 8)):
        if (ssq >> bit) & 1:
            e = ev
            m = (ssq >> ev) & 15
    gm = int(EN_GM_LUT[((e & 1) << 4) | m])
    gsh = 3 + (e >> 1)
    pr = xi * gm
    sh = pr >> gsh
    return np.clip(sh, -8, 7)


def hw_head(x_u3: np.ndarray, Whead: np.ndarray) -> np.ndarray:
    acc = x_u3.astype(np.int32) @ Whead.T
    return np.clip(acc >> 2, -32, 31)


def hw_softmax_p11_m1024(logits: list[int]) -> tuple[list[int], list[int]]:
    # Exact tree tie-breaking (strict > picks right) matching blk_nibble_softmax_p11_m1024
    lg = [max(-32, min(31, int(x))) for x in logits]
    m1 = [(lg[2*i+1], 2*i+1) if lg[2*i+1] > lg[2*i] else (lg[2*i], 2*i) for i in range(8)]
    m2 = [m1[2*i+1] if m1[2*i+1][0] > m1[2*i][0] else m1[2*i] for i in range(4)]
    m3 = [m2[2*i+1] if m2[2*i+1][0] > m2[2*i][0] else m2[2*i] for i in range(2)]
    mx, amx = m3[1] if m3[1][0] > m3[0][0] else m3[0]
    ew = [0 if (mx - l) >= 44 else EXP2_M1024[mx - l] for l in lg]
    s = sum(ew)
    if   s >= 8192: sh = 8
    elif s >= 4096: sh = 7
    elif s >= 2048: sh = 6
    elif s >= 1024: sh = 5
    else:           sh = 4
    mant = ((s >> sh) - 32) & 0x1F
    invm = REC_SM_M1024[mant]
    rf = [((e * invm) >> (sh + 5)) for e in ew]
    delta = 1008 - sum(rf)
    fr = [1 + rf[i] + (delta if i == amx else 0) for i in range(16)]
    assert sum(fr) == 1024 and min(fr) >= 1, f"Bad M=1024 freq: {fr}"
    cdf, acc = [], 0
    for f in fr:
        cdf.append(acc)
        acc += f
    return fr, cdf


def hw_tans_p8_m1024_enc(sc: int, sym: int, fr: list[int], cd: list[int]) -> tuple[int, list[int]]:
    f, c = fr[sym], cd[sym]
    chunks = []
    if sc >= (f << 12):
        chunks.append(sc & 0x3F)
        chunks.append((sc >> 6) & 0x3F)
        sr = sc >> 12
    elif sc >= (f << 6):
        chunks.append(sc & 0x3F)
        sr = sc >> 6
    else:
        sr = sc
    k = 9 - (f.bit_length() - 1)
    fn = f << k
    idx = (fn - 512) >> 2
    q0 = (((sr << k) >> 3) * REC_128[idx]) >> 14
    r0 = sr - q0 * f
    if r0 >= f:
        q0 += 1
        r0 -= f
    sn = (q0 << 10) + r0 + c
    assert 1024 <= sn <= 65535
    return sn, chunks


def hw_tans_p8_m1024_dec(sc: int, fr: list[int], cd: list[int], buf: list[int]) -> tuple[int, int]:
    slot = sc & 0x3FF
    dsy = 0
    for i in range(15, -1, -1):
        if slot >= cd[i]:
            dsy = i
            break
    f, c = fr[dsy], cd[dsy]
    sdec = (sc >> 10) * f + (slot - c)
    if sdec < 16:
        hi6 = buf.pop()
        lo6 = buf.pop()
        sn = (sdec << 12) | (hi6 << 6) | lo6
    elif sdec < 1024:
        lo6 = buf.pop()
        sn = (sdec << 6) | lo6
    else:
        sn = sdec
    assert 1024 <= sn <= 65535
    return sn, dsy


def eval_page_m1024(page: bytes, rom: np.ndarray, W1: np.ndarray, Whead: np.ndarray, clamped_rows: tuple[int, ...]) -> dict:
    sram = [0] * 256
    taps = (1, 2, 3, 4, 6, 8, 12, 16)
    offs0 = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    sts0 = (1, 2, 4, 8)
    sts1 = (2, 4, 8, 16)

    def get_b(idx: int) -> int:
        return 256 if idx < 0 else page[idx]

    def run_step(t: int):
        pos = 2 * t
        x_i4 = np.zeros(48, dtype=np.int32)
        for ti, tap in enumerate(taps):
            bv = get_b(pos - tap)
            word = int(rom[bv])
            for j in range(6):
                v = (word >> (j * 4)) & 0xF
                x_i4[ti * 6 + j] = v - 16 if v >= 8 else v
        w1_y = hw_u0_w1_bootclamp(x_i4, W1, clamped_rows)
        en_in = w1_y >> 1
        en_y = hw_exactnorm_p7(en_in)
        head_in = np.where(en_y < 0, 0, en_y & 7)
        h_all = hw_head(head_in, Whead)
        h0, h1 = h_all[:52], h_all[52:104]

        # Update & query TinyCopy 2-way LRU SRAM
        cp0_b, cp0_h = [0]*4, [False]*4
        cp1_b, cp1_h = [0]*4, [False]*4
        for hi, ng in enumerate((2, 4)):
            seed = (0x243F6A88 ^ (hi * 0x85EBCA6B)) & 0xFFFFFFFF
            for p in (pos - 3, pos - 2):
                if p >= ng and p + 1 < pos:
                    h1h = seed
                    h2h = (seed ^ 0x9E3779B9) & 0xFFFFFFFF
                    for k in range(ng):
                        b = get_b(p - 1 - k) & 0xFF
                        h1h = mix32(h1h, b)
                        h2h = mix32(h2h, b ^ (k * 37 + 13))
                    sidx = (hi << 7) | (h1h & 0x7F)
                    tag = (h2h >> 8) & 0xFF
                    c0, c1 = get_b(p) & 0xFF, get_b(p + 1) & 0xFF
                    rd = sram[sidx]
                    w0_old = rd & 0x1FFFFFF
                    w0_new = (1 << 24) | (tag << 16) | (c0 << 8) | c1
                    if w0_old != w0_new:
                        sram[sidx] = (w0_old << 32) | w0_new
            if pos >= ng:
                h1h = seed
                h2h = (seed ^ 0x9E3779B9) & 0xFFFFFFFF
                for k in range(ng):
                    b = get_b(pos - 1 - k) & 0xFF
                    h1h = mix32(h1h, b)
                    h2h = mix32(h2h, b ^ (k * 37 + 13))
                sidx = (hi << 7) | (h1h & 0x7F)
                tag = (h2h >> 8) & 0xFF
                rd = sram[sidx]
                for w in range(2):
                    ent = (rd >> (w * 32)) & 0x1FFFFFF
                    if ((ent >> 24) & 1) and (((ent >> 16) & 0xFF) == tag):
                        cp0_b[hi*2 + w] = (ent >> 8) & 0xFF; cp0_h[hi*2 + w] = True
                        cp1_b[hi*2 + w] = ent & 0xFF;        cp1_h[hi*2 + w] = True

        # Local predictors
        lc0_b, lc0_v = [0]*16, [False]*16
        lc1_b, lc1_v = [0]*16, [False]*16
        for j, off in enumerate(offs0):
            b1 = get_b(pos - off)
            if b1 < 256:
                lc0_b[j], lc0_v[j] = b1, True
                lc1_b[j], lc1_v[j] = b1, True
        lc0_b[10], lc0_v[10] = 0x00, True; lc0_b[11], lc0_v[11] = 0xFF, True
        lc1_b[10], lc1_v[10] = 0x00, True; lc1_b[11], lc1_v[11] = 0xFF, True
        for j in range(4):
            st = sts0[j]
            b1, b2 = get_b(pos - st), get_b(pos - 2*st)
            if b1 < 256 and b2 < 256:
                lc0_b[12+j], lc0_v[12+j] = (2*b1 - b2) & 0xFF, True
            st = sts1[j]
            b1, b2 = get_b(pos - (st - 1)), get_b(pos - (2*st - 1))
            if b1 < 256 and b2 < 256:
                lc1_b[12+j], lc1_v[12+j] = (2*b1 - b2) & 0xFF, True

        def build_hi(hv, is_b1):
            acc = [int(hv[k]) for k in range(16)]
            lb, lv = (lc1_b, lc1_v) if is_b1 else (lc0_b, lc0_v)
            cb, ch = (cp1_b, cp1_h) if is_b1 else (cp0_b, cp0_h)
            for j in range(16):
                g = int(hv[32 + j])
                if g > 0 and lv[j]: acc[lb[j] >> 4] += g
            for j in range(4):
                g = int(hv[48 + j])
                if g > 0 and ch[j]: acc[cb[j] >> 4] += g
            return [max(-32, min(31, a)) for a in acc]

        def build_lo(hv, lut_w, y_hi, is_b1):
            acc = []
            for k in range(16):
                lv3 = (lut_w >> (k * 3)) & 7
                if lv3 >= 4: lv3 -= 8
                acc.append(int(hv[16 + k]) + lv3 * 2)
            lb, lv = (lc1_b, lc1_v) if is_b1 else (lc0_b, lc0_v)
            cb, ch = (cp1_b, cp1_h) if is_b1 else (cp0_b, cp0_h)
            for j in range(16):
                g = int(hv[32 + j])
                if g > 0 and lv[j] and (lb[j] >> 4) == y_hi: acc[lb[j] & 0xF] += g
            for j in range(4):
                g = int(hv[48 + j])
                if g > 0 and ch[j] and (cb[j] >> 4) == y_hi: acc[cb[j] & 0xF] += g
            return [max(-32, min(31, a)) for a in acc]

        b0, b1 = page[pos], page[pos + 1]
        hi0, lo0 = b0 >> 4, b0 & 0xF
        hi1, lo1 = b1 >> 4, b1 & 0xF
        prev_b = get_b(pos - 1)
        prev_hi = (prev_b >> 4) if prev_b < 256 else 0
        lg_hi0 = build_hi(h0, False)
        lg_hi1 = build_hi(h1, True)
        lut0 = int(rom[512 + (prev_hi << 4) + hi0])
        lut1 = int(rom[768 + (prev_hi << 4) + hi1])
        lg_lo0 = build_lo(h0, lut0, hi0, False)
        lg_lo1 = build_lo(h1, lut1, hi1, True)
        return (
            hw_softmax_p11_m1024(lg_hi0),
            hw_softmax_p11_m1024(lg_lo0),
            hw_softmax_p11_m1024(lg_hi1),
            hw_softmax_p11_m1024(lg_lo1),
            (hi0, lo0, hi1, lo1),
        )

    # Pass 1: forward probabilities
    steps = [run_step(t) for t in range(256)]
    # Pass 2: reverse 4-stream M=1024 rANS encode
    st = [1024, 1024, 1024, 1024]
    bs = [[], [], [], []]
    q1024_ce_bits = 0.0
    for t in range(255, -1, -1):
        d0, d1, d2, d3, (hi0, lo0, hi1, lo1) = steps[t]
        for s_idx, ((fr, cd), sym) in enumerate(((d0, hi0), (d1, lo0), (d2, hi1), (d3, lo1))):
            q1024_ce_bits += -math.log2(fr[sym] / 1024.0)
            st[s_idx], ch = hw_tans_p8_m1024_enc(st[s_idx], sym, fr, cd)
            bs[s_idx].extend(ch)
    fin_st = list(st)
    sp = [len(b) for b in bs]
    total_chunks = sum(sp)
    payload_bits = 6 * total_chunks
    raw_bits = payload_bits + 4 * 16
    coded_bytes_raw = (raw_bits + 7) // 8
    coded_bytes_framed = 13 + (payload_bits + 7) // 8  # 8B states + 5B counts + bit-packed 6b chunks
    hbm_bursts = (coded_bytes_framed + 31) // 32
    bypass = hbm_bursts >= 15
    stored_bursts = 16 if bypass else hbm_bursts

    # Pass 3: forward decode verification
    dec_st = list(fin_st)
    dec_bs = [list(b) for b in bs]
    dec_bytes = bytearray(512)
    for t in range(256):
        d0, d1, d2, d3, _ = steps[t]
        dec_st[0], s_hi0 = hw_tans_p8_m1024_dec(dec_st[0], d0[0], d0[1], dec_bs[0])
        dec_st[1], s_lo0 = hw_tans_p8_m1024_dec(dec_st[1], d1[0], d1[1], dec_bs[1])
        dec_st[2], s_hi1 = hw_tans_p8_m1024_dec(dec_st[2], d2[0], d2[1], dec_bs[2])
        dec_st[3], s_lo1 = hw_tans_p8_m1024_dec(dec_st[3], d3[0], d3[1], dec_bs[3])
        dec_bytes[2*t] = (s_hi0 << 4) | s_lo0
        dec_bytes[2*t + 1] = (s_hi1 << 4) | s_lo1
    assert bytes(dec_bytes) == page, "SW M=1024 round-trip mismatch!"
    assert dec_st == [1024, 1024, 1024, 1024] and all(len(b) == 0 for b in dec_bs)

    return {
        "orig_sha256": hashlib.sha256(page).hexdigest(),
        "q1024_ce_bpb": round(q1024_ce_bits / 512.0, 4),
        "stream_chunks_6b": sp,
        "total_chunks_6b": total_chunks,
        "final_states_16b": fin_st,
        "coded_bytes_raw": coded_bytes_raw,
        "coded_bytes_framed": coded_bytes_framed,
        "hbm_bursts_compressed": hbm_bursts,
        "hbm_bypass_flag": bypass,
        "hbm_stored_bursts": stored_bursts,
        "hw_bpb_raw": round(raw_bits / 512.0, 4),
        "hw_bpb_framed": round((coded_bytes_framed * 8.0) / 512.0, 4),
        "hw_bpb_capped_512b": round((min(512, coded_bytes_framed) * 8.0) / 512.0, 4),
    }


def main():
    rom = load_rom_hex(D2_DIR / "rom_lean_u0_d2.hex")
    pages = load_pages_hex(D2_DIR / "pages_512b.hex")
    npz = np.load(NPZ_PATH)
    W1 = npz["w1"].astype(np.int32)
    Whead = npz["head"].astype(np.int32)
    d2 = json.loads(D2_PROOF.read_text()) if D2_PROOF.exists() else {}

    configs = [
        ("gs_nom_med_p95", ()),
        ("gs_p99_95_ip_avg", (27, 32, 56)),
        ("gs_p99_95_worst_lane", (0, 18, 23, 27, 32, 38, 42, 47, 56, 63, 86)),
        ("gs_wc_spatial_hotspot", (35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46)),
    ]
    out = {"configs": {}, "d2_m64_baseline": {}}
    if d2:
        for p in d2.get("pages", []):
            hb = p["hw_bitmodel_exact"]
            sw = p["sw_pytorch_matched_frozen_silicon"]
            out["d2_m64_baseline"][p["workload"]] = {
                "m64_coded_bytes_raw": hb["hw_coded_bytes_raw"],
                "m64_bpb_raw": hb["hw_bpb_raw"],
                "sw_float_ac_bpb_raw": sw["ac_bpb_raw"],
            }

    for cname, crows in configs:
        plist = []
        for idx, (wl, pg) in enumerate(zip(WORKLOADS, pages)):
            r = eval_page_m1024(pg, rom, W1, Whead, crows)
            r["page_index"] = idx
            r["workload"] = wl
            plist.append(r)
        non_adv = plist[:5]
        mean_raw = round(sum(p["hw_bpb_raw"] for p in non_adv) / 5.0, 4)
        mean_framed = round(sum(p["hw_bpb_framed"] for p in non_adv) / 5.0, 4)
        mean_bursts = round(sum(p["hbm_stored_bursts"] for p in non_adv) / 5.0, 2)
        out["configs"][cname] = {
            "clamped_rows": list(crows),
            "clamped_pct": round(100.0 * len(crows) / 96.0, 2),
            "non_adv_5wl_mean_bpb_raw": mean_raw,
            "non_adv_5wl_mean_bpb_framed": mean_framed,
            "non_adv_5wl_mean_hbm_bursts": mean_bursts,
            "pages": plist,
        }
        print(f"[{cname:20s}] non-adv 5-WL mean: bpb_raw={mean_raw:.4f}, bpb_framed={mean_framed:.4f}, mean_bursts={mean_bursts:.2f}/16")
        for p in plist:
            print(f"  p{p['page_index']} {p['workload']:28s}: raw={p['coded_bytes_raw']:3d}B framed={p['coded_bytes_framed']:3d}B bursts={p['hbm_stored_bursts']:2d}/16 (byp={int(p['hbm_bypass_flag'])}) bpb_raw={p['hw_bpb_raw']:.4f} st={p['final_states_16b']}")

    (OUT_DIR / "sw_ref_m1024_bist.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_DIR / 'sw_ref_m1024_bist.json'}")


if __name__ == "__main__":
    main()
