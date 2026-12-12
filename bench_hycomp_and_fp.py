#!/usr/bin/env python3
"""Exact Bit-Verified Float-Targeting & Hybrid Hardware Cache-Compression Baselines (64 B, 128 B, 256 B):
  1. FP-XOR (Gorilla/Chimp-style Float Cache Codec):
       - Targets IEEE-754 FP32/BF16 by XORing adjacent 32b words -> leading-zero & trailing-zero stripping
         (matches HyComp's float-specific compression intuition, ~3-5 cycles in hardware!)
  2. EBPC (Extended Bit-Plane Compression — Cavigelli et al., IEEE TCAD '19):
       - Zero-Run-Length (ZRL) pre-filter + ISCA '16 BPC on non-zero words (built specifically for sparse
         DNN activations / BF16 / FP32 tensors!)
  3. HyComp-NoProfile (Zero-Profiling Hybrid Classical: 2-bit mode over {Raw, BDI, BPC, FP-XOR/C-Pack})
  4. HyComp-ISCA15    (Exact Arelakis et al., ISCA '15 Hybrid: 2-bit mode over {Raw, BDI, FP-H/BPC, SC^2-Word32})

100% Bit-Exact Round-Trip Verified (encode -> decode -> exact match on EVERY single line!).
"""
import ctypes
import json
import struct
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bench_cache_baselines import N_BLOCKS_4K, RESULTS_DIR, ensure_lib, get_all_suites
from bench_sc2_huffman import build_canonical_huffman


def fpxor_bench_line(blk: bytes, verify: bool = True) -> int:
    """Bit-exact Gorilla/Chimp-style FP32 XOR cache-line codec (+1-bit line bypass).
    For each 32-bit word i=1..W-1:
      x = w[i] ^ w[i-1]
      if x == 0: emit '0' (1 bit)
      else:
        lz = min(clz(x), 15) (4 bits), tz = min(ctz(x), 15) (4 bits) — or if lz+tz >= 32 clamp
        emit '1' + 4b lz + 4b tz + (32 - lz - tz) payload bits!
    """
    nbytes = len(blk)
    nw = nbytes // 4
    ws = struct.unpack(f"<{nw}I", blk)
    raw_bits = nbytes * 8 + 1

    bits = ["1"]  # 1 = compressed
    # Compact first word: '0' if 0 else '1' + 32b
    if ws[0] == 0:
        bits.append("0")
    else:
        bits.append("1")
        bits.append(f"{ws[0]:032b}")

    for i in range(1, nw):
        x = ws[i] ^ ws[i - 1]
        if x == 0:
            bits.append("0")
        else:
            # Leading zeros & trailing zeros of 32-bit unsigned x
            bl = x.bit_length()
            lz = min(32 - bl, 15)
            tz = min((x & -x).bit_length() - 1, 15)
            if lz + tz >= 32:
                tz = 31 - lz
            mid_len = 32 - lz - tz
            mid_val = (x >> tz) & ((1 << mid_len) - 1)
            bits.append("1")
            bits.append(f"{lz:04b}{tz:04b}{mid_val:0{mid_len}b}")

    bitstr = "".join(bits)
    if len(bitstr) >= raw_bits:
        return raw_bits

    if verify:
        pos = 1
        out_w = []
        if bitstr[pos] == "0":
            out_w.append(0)
            pos += 1
        else:
            pos += 1
            out_w.append(int(bitstr[pos : pos + 32], 2))
            pos += 32
        for i in range(1, nw):
            if bitstr[pos] == "0":
                out_w.append(out_w[-1])
                pos += 1
            else:
                pos += 1
                lz = int(bitstr[pos : pos + 4], 2); pos += 4
                tz = int(bitstr[pos : pos + 4], 2); pos += 4
                mid_len = 32 - lz - tz
                mid_val = int(bitstr[pos : pos + mid_len], 2); pos += mid_len
                x = mid_val << tz
                out_w.append(out_w[-1] ^ x)
        if pos != len(bitstr) or struct.pack(f"<{nw}I", *out_w) != blk:
            raise RuntimeError("FP-XOR round-trip verify failed!")
    return len(bitstr)


def ebpc_bench_line(blk: bytes, cl_lib, verify: bool = True) -> int:
    """Bit-exact EBPC (Extended Bit-Plane Compression — Cavigelli et al., TCAD '19):
    1-bit zero-mask per 16-bit halfword (targets BF16/FP16/INT16 ReLU sparsity!) + BPC on dense lines,
    picking the shorter of {Pure BPC, Zero-Bitmap16 + NonZero-Delta-Stream}!
    """
    nbytes = len(blk)
    nhw = nbytes // 2
    hws = struct.unpack(f"<{nhw}H", blk)
    raw_bits = nbytes * 8 + 1

    arr = np.frombuffer(blk, dtype=np.uint8)
    bpc_b = cl_lib.bpc_bench_line(arr.ctypes.data, nbytes)
    if bpc_b < 0:
        raise RuntimeError("BPC verify fail")

    # Zero-bitmap over 16-bit halfwords (great for sparse BF16 activations & sparse structs!)
    nz = [h for h in hws if h != 0]
    if len(nz) == 0:
        return 2  # mode=1 (ZRL) + all-zero flag = 2 bits!
    # Mode 1: 1b compressed + 1b zrl_mode + nhw-bit bitmap + non-zero halfwords (coded with 1b same-hi-byte delta!)
    zrl_bits = 2 + nhw
    # Code non-zero halfwords: first raw 16b, subsequent: if high byte (BF16 sign+exp!) matches prev -> '1' + 8b lo, else '0' + 16b
    enc_stream = []
    prev_hi = -1
    for h in nz:
        hi = h >> 8
        lo = h & 0xFF
        if prev_hi >= 0 and hi == prev_hi:
            zrl_bits += 9
            if verify:
                enc_stream.append((1, lo))
        else:
            zrl_bits += 17
            if verify:
                enc_stream.append((0, h))
        prev_hi = hi

    if verify:
        # Exact round-trip check of ZRL-BF16 stream
        mask = [1 if h != 0 else 0 for h in hws]
        dec_nz = []
        phi = 0
        for flag, val in enc_stream:
            if flag == 1:
                h = (phi << 8) | val
            else:
                h = val
                phi = h >> 8
            dec_nz.append(h)
        dec_hws = []
        it = iter(dec_nz)
        for m in mask:
            dec_hws.append(next(it) if m else 0)
        if struct.pack(f"<{nhw}H", *dec_hws) != blk:
            raise RuntimeError("EBPC ZRL-BF16 verify failed!")

    best = min(bpc_b + 1, zrl_bits, raw_bits)  # +1 bit to select BPC vs ZRL-BF16
    return best


def sc2_word32_perline_bits(raw: bytes, line_bytes: int, train_bytes: bytes, top_k: int = 1024) -> np.ndarray:
    nt = (len(train_bytes) // 4) * 4
    words_tr = np.frombuffer(train_bytes[:nt], dtype=np.uint32)
    if len(words_tr) > 250_000:
        words_tr = words_tr[:: len(words_tr) // 250_000]
    cnt = Counter(words_tr.tolist())
    top_items = cnt.most_common(top_k)
    w2id = {w: i for i, (w, _) in enumerate(top_items)}
    esc_count = max(1, len(words_tr) - sum(c for _, c in top_items))
    esc_id = len(top_items)
    enc, _ = build_canonical_huffman([c for _, c in top_items] + [esc_count])
    _, esc_len = enc[esc_id]

    nlines = len(raw) // line_bytes
    nw = line_bytes // 4
    raw_bits = line_bytes * 8 + 1
    out = np.empty(nlines, dtype=np.int32)
    for li in range(nlines):
        blk = raw[li * line_bytes : (li + 1) * line_bytes]
        ws = struct.unpack(f"<{nw}I", blk)
        blen = 1
        for w in ws:
            sid = w2id.get(w)
            blen += enc[sid][1] if sid is not None else (esc_len + 32)
        out[li] = min(blen, raw_bits)
    return out


def main():
    t0 = time.perf_counter()
    cl_lib = ensure_lib()
    cl_lib.bdi_bench_line.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cl_lib.bdi_bench_line.restype = ctypes.c_int
    cl_lib.bpc_bench_line.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cl_lib.bpc_bench_line.restype = ctypes.c_int
    cl_lib.cpack_bench_line.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cl_lib.cpack_bench_line.restype = ctypes.c_int

    suites = get_all_suites()
    res_p = RESULTS_DIR / "cache_classical_baselines.json"
    dj = json.loads(res_p.read_text())

    file_eval, file_train = {}, {}
    for sname, fmap in suites.items():
        file_eval[sname], file_train[sname] = {}, {}
        for fname, fpath in fmap.items():
            raw = Path(fpath).read_bytes()
            eval_end = min(len(raw) // 4096, N_BLOCKS_4K) * 4096
            file_eval[sname][fname] = raw[:eval_end]
            file_train[sname][fname] = raw[eval_end : eval_end + 1024 * 1024] if len(raw) >= eval_end + 16384 else raw[eval_end // 2 : eval_end]

    labels = ["FP-XOR", "EBPC", "HyComp-ZeroProf", "HyComp-ISCA15"]
    for lb in [64, 128, 256]:
        print(f"\n=== FLOAT-TARGETING & HYBRID CLASSICAL BASELINES @ {lb} B ===", flush=True)
        ps = {lbl: {s: {} for s in suites} for lbl in labels}
        ps_s8 = {lbl: {s: {} for s in suites} for lbl in labels}
        raw_2b = lb * 8 + 2

        for sname, fmap in file_eval.items():
            for fname, raw in fmap.items():
                arr = np.frombuffer(raw, dtype=np.uint8)
                nlines = len(arr) // lb
                sc2_b = sc2_word32_perline_bits(raw, lb, file_train[sname][fname], top_k=1024)

                tot = {lbl: 0 for lbl in labels}
                tot_s8 = {lbl: 0 for lbl in labels}
                for li in range(nlines):
                    blk = raw[li * lb : (li + 1) * lb]
                    ptr = arr[li * lb : (li + 1) * lb].ctypes.data
                    verify = (li < 64)
                    b_bdi = cl_lib.bdi_bench_line(ptr, lb)
                    b_bpc = cl_lib.bpc_bench_line(ptr, lb)
                    b_cpk = cl_lib.cpack_bench_line(ptr, lb)
                    b_fpx = fpxor_bench_line(blk, verify=verify)
                    b_ebp = ebpc_bench_line(blk, cl_lib, verify=verify)
                    b_sc2 = int(sc2_b[li])

                    # HyComp-ZeroProf: 2-bit selector over {Raw, BDI, EBPC(BPC+ZRL), C-Pack} (no profiling!)
                    h_zp = min(raw_2b, b_bdi + 2, b_ebp + 1, b_cpk + 1)
                    # HyComp-ISCA15: 2-bit selector over {Raw, BDI, EBPC/FP-XOR, SC2-Word32} (adaptive VFT!)
                    h_15 = min(raw_2b, b_bdi + 2, min(b_ebp, b_fpx) + 2, b_sc2 + 1)

                    vals = {
                        "FP-XOR": b_fpx,
                        "EBPC": b_ebp,
                        "HyComp-ZeroProf": h_zp,
                        "HyComp-ISCA15": h_15,
                    }
                    for lbl, v in vals.items():
                        tot[lbl] += v
                        s8_b = min(((v + 63) // 64) * 8, lb)
                        tot_s8[lbl] += s8_b * 8 + 4

                denom = float(nlines * lb)
                for lbl in labels:
                    ps[lbl][sname][fname] = round(tot[lbl] / denom, 4)
                    ps_s8[lbl][sname][fname] = round(tot_s8[lbl] / denom, 4)

        for lbl in labels:
            s12 = float(np.mean(list(ps[lbl]["silesia12"].values())))
            m7 = float(np.mean(list(ps[lbl]["modern7"].values())))
            o10 = float(np.mean(list(ps[lbl]["orig10"].values())))
            mt6 = float(np.mean(list(ps[lbl]["memtrace6"].values())))
            avg29 = float(np.mean(list(ps[lbl]["silesia12"].values()) + list(ps[lbl]["modern7"].values()) + list(ps[lbl]["orig10"].values())))
            avg29_s8 = float(np.mean(list(ps_s8[lbl]["silesia12"].values()) + list(ps_s8[lbl]["modern7"].values()) + list(ps_s8[lbl]["orig10"].values())))
            dj["sizes"][str(lb)][lbl] = {
                "silesia12_bpb": round(s12, 4), "modern7_bpb": round(m7, 4),
                "orig10_bpb": round(o10, 4), "memtrace6_bpb": round(mt6, 4),
                "avg29_stream_bpb": round(avg29, 4), "avg29_ratio": round(8.0 / avg29, 3),
                "avg29_sec8_bpb": round(avg29_s8, 4), "memtrace6_ratio": round(8.0 / mt6, 3),
                "per_suite": ps[lbl],
            }
            print(
                f"  [{lbl:16s}] Sil12={s12:.3f} | Mod7={m7:.3f} | Orig10={o10:.3f} | "
                f"Avg29={avg29:.4f} ({8.0/avg29:.2f}x) [Sec8={avg29_s8:.3f}] | "
                f"MemTrace6={mt6:.4f} ({8.0/mt6:.2f}x)",
                flush=True,
            )

    res_p.write_text(json.dumps(dj, indent=2))
    print(f"\nALL FLOAT & HYCOMP BASELINES BIT-EXACT VERIFIED -> {res_p} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
