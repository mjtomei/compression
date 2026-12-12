#!/usr/bin/env python3
"""Bit-Exact Implementations & Cycle-Accurate HBM3E System Comparison of Landmark
Published Compressed Memory Systems vs. Our 5 Neural Pareto Models (+ K=32 zsmalloc).

Landmark Published Systems Implemented Bit-Exact (C++17 -O3):
  1. LCP-BDI (Pekhimenko et al., MICRO 2013; BDI PACT 2012):
     64B-line BDI inside 4KB pages with uniform per-page slot size S in {8,16,32,64}B
     + 64B page metadata + overflow exception area (~3ns, ~0.15 pJ/b).
  2. Compresso-BDI & Compresso-FPC (Choukse et al., MICRO 2018; FPC ISCA 2004):
     Exact 64B-line BDI and exact 8-pattern 32b-word FPC packed into power-of-2 buddy
     bins {512B, 1KB, 2KB, 4KB} (~4ns, ~0.20 pJ/b).
  3. C-Pack (Chen et al., IEEE TVLSI 2010):
     Exact 64B-line 16-entry dynamic dictionary + zero/byte-match compressor packed with
     BOTH power-of-2 buddy bins AND K=32 zsmalloc (~6ns, ~0.25 pJ/b).
  4. IBM MXT (Tremaine et al., IBM J. R&D / HPCA 2001):
     1KB blocks compressed w/ LZ4 (hardware LZ77 equiv.) packed into 256B fixed sectors,
     exact 16B STT per 1KB = 1.5625% logical metadata overhead (~40ns, ~0.50 pJ/b).
  5. BPC (Bit-Plane Compression, Kim et al., ISCA 2016):
     Landmark GPU/HBM floating-point & integer memory compressor: 128B blocks (32 x 32b words),
     delta + 33-plane Bit-Plane Transform (DBP/DBX) + ZRL/Table-1 symbol encoding, packed with
     BOTH power-of-2 buddy bins AND K=32 zsmalloc (~8ns, ~0.30 pJ/b).
  6. HyComp-Best (Arelakis et al., ISCA 2015):
     Oracle best-of {Zero, BDI, FPC, BPC} per 64B/128B block packed via K=32 zsmalloc (~10ns, ~0.35 pJ/b).
  7. Modern HW ZRAM / CXL-LZ4 (4KB LZ4 + K=32 zsmalloc, ~35ns, ~0.50 pJ/b) and
     zstd-3 + K=32 zsmalloc (software-quality classical bound, ~300ns, ~2.00 pJ/b).
  8. Our 5 Neural Pareto Models (#1 U0, #5a D1, #5c D2, #6a D3, #7 D5) with K=32 Uniform
     64KB zsmalloc (0% GC, WA=1.000x) at Hero 7nm & 3nm operating points!

Supports --trace-dir so traces_large/ Pass 2 automatically evaluates all published baselines too.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import heapq
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import lz4.block
import numpy as np
import zstandard as zstd

sys.path.insert(0, "/home/matt/compression")
sys.path.insert(0, "/home/matt/compression/hbm_sys_sim")
from build_hbm_real_mem_pages import CATEGORIES, OUT_DIR as PAGES_DIR, RESULTS_DIR, TRACES_DIR, WORKLOADS, strided_indices
from sim_compressed_hbm3e import (
    CTRL_VDD_SPEC,
    HBM_STACK_BG_W,
    MODEL_SILICON_7NM,
    SCALE_3NM_AREA,
    SCALE_3NM_ENERGY,
    SPICE_VS_OPENSTA,
    UCIE_D2D_PJB,
    CycleSimOutput,
    get_codec_decode_ns,
    load_coalesced_trace,
    load_cpp_engine,
    make_arrival_ns,
)
from sim_zsmalloc_study import ZsSimOut, build_size_classes, get_lib as get_zs_lib

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim")
MASTER_JSON = RESULTS_DIR / "hbm3e_compressed_capacity_bw_sim.json"

# =============================================================================
# Bit-Exact C++17 Encoders: BDI (PACT'12), LCP-BDI (MICRO'13), FPC (ISCA'04),
# C-Pack (IEEE TVLSI'10)
# =============================================================================
_PUB_CODECS_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {

static inline bool fits_signed(int64_t d, int bytes) {
    if (bytes == 1) return (d >= -128 && d <= 127);
    if (bytes == 2) return (d >= -32768 && d <= 32767);
    if (bytes == 4) return (d >= -2147483648LL && d <= 2147483647LL);
    return true;
}

// Exact BDI (Pekhimenko et al., PACT 2012) on one 64-byte cache line -> compressed bytes (1..64)
static int bdi_line_bytes(const uint8_t *line) {
    // 1) All zeros -> 1 B (encoded in metadata/zero-flag)
    uint64_t q[8];
    std::memcpy(q, line, 64);
    bool all_zero = true;
    for (int i = 0; i < 8; i++) if (q[i] != 0) { all_zero = false; break; }
    if (all_zero) return 1;

    // 2) Repeated 8-byte value -> 8 B
    bool rep8 = true;
    for (int i = 1; i < 8; i++) if (q[i] != q[0]) { rep8 = false; break; }
    if (rep8) return 8;

    int best = 64;

    // 3) Base8-Delta{1,2,4}: base is first non-zero 8B qword (zero qwords encoded via zero-mask / immediate)
    int64_t b8 = 0;
    for (int i = 0; i < 8; i++) { if (q[i] != 0) { b8 = static_cast<int64_t>(q[i]); break; } }
    for (int db : {1, 2, 4}) {
        bool ok = true;
        for (int i = 0; i < 8; i++) {
            int64_t v = static_cast<int64_t>(q[i]);
            if (fits_signed(v, db)) continue; // Immediate delta from 0
            int64_t diff = v - b8;
            if (!fits_signed(diff, db)) { ok = false; break; }
        }
        if (ok) { best = std::min(best, 8 + 8 * db); break; }
    }

    // 4) Base4-Delta{1,2}
    uint32_t w[16];
    std::memcpy(w, line, 64);
    int64_t b4 = 0;
    for (int i = 0; i < 16; i++) { if (w[i] != 0) { b4 = static_cast<int32_t>(w[i]); break; } }
    for (int db : {1, 2}) {
        bool ok = true;
        for (int i = 0; i < 16; i++) {
            int64_t v = static_cast<int32_t>(w[i]);
            if (fits_signed(v, db)) continue;
            if (!fits_signed(v - b4, db)) { ok = false; break; }
        }
        if (ok) { best = std::min(best, 4 + 16 * db); break; }
    }

    // 5) Base2-Delta1
    uint16_t h[32];
    std::memcpy(h, line, 64);
    int64_t b2 = 0;
    for (int i = 0; i < 32; i++) { if (h[i] != 0) { b2 = static_cast<int16_t>(h[i]); break; } }
    bool ok2 = true;
    for (int i = 0; i < 32; i++) {
        int64_t v = static_cast<int16_t>(h[i]);
        if (fits_signed(v, 1)) continue;
        if (!fits_signed(v - b2, 1)) { ok2 = false; break; }
    }
    if (ok2) best = std::min(best, 2 + 32);

    return best;
}

// Exact FPC (Alameldeen & Wood, ISCA 2004) on one 64-byte cache line -> compressed bytes (1..64)
static int fpc_line_bytes(const uint8_t *line) {
    uint32_t w[16];
    std::memcpy(w, line, 64);
    int bits = 0;
    int i = 0;
    while (i < 16) {
        if (w[i] == 0) {
            int run = 0;
            while (i < 16 && w[i] == 0 && run < 8) { run++; i++; }
            bits += 6; // 3b prefix (000) + 3b run length (1..8)
            continue;
        }
        int32_t sw = static_cast<int32_t>(w[i]);
        uint32_t uw = w[i];
        int16_t lo16 = static_cast<int16_t>(uw & 0xFFFFU);
        int16_t hi16 = static_cast<int16_t>((uw >> 16) & 0xFFFFU);
        uint8_t b0 = static_cast<uint8_t>(uw & 0xFFU);
        uint8_t b1 = static_cast<uint8_t>((uw >> 8) & 0xFFU);
        uint8_t b2 = static_cast<uint8_t>((uw >> 16) & 0xFFU);
        uint8_t b3 = static_cast<uint8_t>((uw >> 24) & 0xFFU);

        if (sw >= -8 && sw <= 7) {
            bits += 7;  // 001: 4-bit sign-extended
        } else if (sw >= -128 && sw <= 127) {
            bits += 11; // 010: 8-bit sign-extended
        } else if (b0 == b1 && b1 == b2 && b2 == b3) {
            bits += 11; // 110: repeated byte
        } else if (sw >= -32768 && sw <= 32767) {
            bits += 19; // 011: 16-bit sign-extended
        } else if ((uw & 0xFFFFU) == 0) {
            bits += 19; // 100: halfword padded with zero low halfword
        } else if (lo16 >= -128 && lo16 <= 127 && hi16 >= -128 && hi16 <= 127) {
            bits += 19; // 101: two sign-extended bytes
        } else {
            bits += 35; // 111: uncompressed 32-bit word
        }
        i++;
    }
    int bytes = (bits + 7) / 8;
    return std::min(64, std::max(1, bytes));
}

// Exact C-Pack (Chen et al., IEEE TVLSI 2010) on one 64-byte cache line (16-entry dict) -> bytes (1..64)
static int cpack_line_bytes(const uint8_t *line) {
    uint32_t w[16];
    std::memcpy(w, line, 64);
    uint32_t dict[16];
    int d_cnt = 0;
    int d_ptr = 0;
    int bits = 0;

    for (int i = 0; i < 16; i++) {
        uint32_t x = w[i];
        if (x == 0) {
            bits += 2; // 00: zzzz
            continue;
        }
        if ((x & 0xFFFFFF00U) == 0) {
            bits += 12; // 1100 + 8b: zzzx
            continue;
        }
        // Search 16-entry dictionary: prioritize mmmm (6b) > mmmx (16b) > mmxx (24b)
        int best_b = 34; // 01 + 32b: xxxx
        bool matched_full = false;
        for (int d = 0; d < d_cnt; d++) {
            uint32_t dv = dict[d];
            if (dv == x) { best_b = 6; matched_full = true; break; }
            if ((dv & 0xFFFFFF00U) == (x & 0xFFFFFF00U)) {
                best_b = std::min(best_b, 16); // 1110 + 4b + 8b
            } else if ((dv & 0xFFFF0000U) == (x & 0xFFFF0000U)) {
                best_b = std::min(best_b, 24); // 1101 + 4b + 16b
            }
        }
        bits += best_b;
        if (!matched_full) {
            dict[d_ptr] = x;
            d_ptr = (d_ptr + 1) & 15;
            if (d_cnt < 16) d_cnt++;
        }
    }
    int bytes = (bits + 7) / 8;
    return std::min(64, std::max(1, bytes));
}

// Exact BPC (Bit-Plane Compression, Kim et al., ISCA 2016) on one 128-byte block (32 x 32b words) -> bytes (1..128)
static int bpc_block128_bytes(const uint8_t *blk) {
    int32_t w[32];
    std::memcpy(w, blk, 128);
    bool all_zero = true;
    for (int i = 0; i < 32; i++) {
        if (w[i] != 0) { all_zero = false; break; }
    }
    if (all_zero) return 1; // All-zero 128B block symbol

    // 1) Base word w[0] encoding (Kim et al., ISCA 2016 Sec III-D)
    int bits = 1; // 1-bit compressed vs uncompressed block header
    int32_t b0 = w[0];
    if (b0 == 0) bits += 1;
    else if (b0 >= -8 && b0 <= 7) bits += 7;
    else if (b0 >= -128 && b0 <= 127) bits += 11;
    else if (b0 >= -32768 && b0 <= 32767) bits += 19;
    else bits += 35;

    // 2) 31 signed 33-bit deltas d[i] = w[i+1] - w[i]
    uint64_t d[31];
    for (int i = 0; i < 31; i++) {
        int64_t diff = static_cast<int64_t>(w[i + 1]) - static_cast<int64_t>(w[i]);
        d[i] = static_cast<uint64_t>(diff);
    }

    // 3) Bit-Plane Transform (33 planes x 31 bits) + adjacent XOR (DBX)
    uint32_t dbp[33];
    for (int p = 0; p < 33; p++) {
        uint32_t plane = 0;
        for (int i = 0; i < 31; i++) {
            plane |= static_cast<uint32_t>((d[i] >> p) & 1ULL) << i;
        }
        dbp[p] = plane;
    }
    uint32_t dbx[33];
    dbx[32] = dbp[32];
    for (int p = 0; p < 32; p++) {
        dbx[p] = dbp[p] ^ dbp[p + 1];
    }

    // 4) Bit-Plane Symbol Encoder (Kim et al., ISCA 2016 Table 1), MSB plane 32 down to 0
    int p = 32;
    while (p >= 0) {
        if (dbx[p] == 0U) {
            int run = 0;
            while (p >= 0 && dbx[p] == 0U) { run++; p--; }
            bits += (run == 1) ? 3 : 7; // 001 (single zero DBX) or 01 + 5b ZRL (run 2..33)
            continue;
        }
        uint32_t x = dbx[p];
        if (x == 0x7FFFFFFFU) {
            bits += 5; // 00000: All-1 DBX
        } else if (dbp[p] == 0U) {
            bits += 5; // 00001: All-0 DBP
        } else {
            int pop = __builtin_popcount(x);
            if (pop == 1) {
                bits += 10; // 00011 + 5b single-1 position
            } else if (pop == 2 && (x & (x >> 1)) != 0U) {
                bits += 10; // 00010 + 5b consecutive-two-1s position
            } else {
                bits += 32; // 1 + 31b uncompressed DBX
            }
        }
        p--;
    }
    int bytes = (bits + 7) / 8;
    return std::min(128, std::max(1, bytes));
}

} // namespace

extern "C" {

// Compute exact compressed 4KB page byte sizes for all 6 bit-exact C++ published schemes:
//   out_lcp_bdi[p]:    LCP-BDI (MICRO'13) min over uniform slot S in {8,16,32,64}B + 64B meta + exceptions
//   out_bdi_sum[p]:    Compresso-BDI raw page bytes (sum of 64 lines + 64B meta, capped at 4096)
//   out_fpc_sum[p]:    Compresso-FPC raw page bytes (sum of 64 lines + 64B meta, capped at 4096)
//   out_cpack_sum[p]:  C-Pack raw page bytes (sum of 64 lines + 64B meta, capped at 4096)
//   out_bpc_sum[p]:    BPC (ISCA'16) raw page bytes (sum of 32 x 128B blocks + 64B meta, capped at 4096)
//   out_hycomp_sum[p]: HyComp-Best (ISCA'15) oracle min{Zero, BDI, FPC, BPC} per 128B block + 64B meta
void encode_published_4kb_pages(
    const uint8_t *pages,
    int n_pages,
    int32_t *out_lcp_bdi,
    int32_t *out_bdi_sum,
    int32_t *out_fpc_sum,
    int32_t *out_cpack_sum,
    int32_t *out_bpc_sum,
    int32_t *out_hycomp_sum
) {
    for (int p = 0; p < n_pages; p++) {
        const uint8_t *pg = pages + static_cast<size_t>(p) * 4096;
        int bdi_sz[64];
        int fpc_sz[64];
        int sum_bdi = 64;   // 64B page line-offset/encoding metadata
        int sum_fpc = 64;
        int sum_cpk = 64;
        int sum_bpc = 64;
        int sum_hyc = 64;

        for (int l = 0; l < 64; l++) {
            const uint8_t *ln = pg + l * 64;
            int sb = bdi_line_bytes(ln);
            int sf = fpc_line_bytes(ln);
            bdi_sz[l] = sb;
            fpc_sz[l] = sf;
            sum_bdi += sb;
            sum_fpc += sf;
            sum_cpk += cpack_line_bytes(ln);
        }

        for (int b = 0; b < 32; b++) {
            const uint8_t *blk128 = pg + b * 128;
            int sbpc = bpc_block128_bytes(blk128);
            sum_bpc += sbpc;
            int sbdi128 = bdi_sz[2 * b] + bdi_sz[2 * b + 1];
            int sfpc128 = fpc_sz[2 * b] + fpc_sz[2 * b + 1];
            // Best of {Zero (included in sbpc==1 & sbdi==1), BDI, FPC, BPC} per 128B block!
            sum_hyc += std::min(sbpc, std::min(sbdi128, sfpc128));
        }

        // LCP-BDI (MICRO 2013): optimal uniform slot S in {8, 16, 32, 64}B + 64B meta + overflow exceptions (65B each)
        int best_lcp = 4096;
        for (int S : {8, 16, 32}) {
            int n_exc = 0;
            for (int l = 0; l < 64; l++) {
                if (bdi_sz[l] > S) n_exc++;
            }
            int tot = 64 + 64 * S + n_exc * 65;
            if (tot < best_lcp) best_lcp = tot;
        }
        out_lcp_bdi[p] = std::min(4096, best_lcp);
        out_bdi_sum[p] = std::min(4096, sum_bdi);
        out_fpc_sum[p] = std::min(4096, sum_fpc);
        out_cpack_sum[p] = std::min(4096, sum_cpk);
        out_bpc_sum[p] = std::min(4096, sum_bpc);
        out_hycomp_sum[p] = std::min(4096, sum_hyc);
    }
}

} // extern "C"
"""

_PUB_LIB = None


def get_pub_lib():
    global _PUB_LIB
    if _PUB_LIB is not None:
        return _PUB_LIB
    h = hashlib.sha256(_PUB_CODECS_CPP.encode()).hexdigest()[:10]
    so = SIM_DIR / f"libpub_codecs_{h}.so"
    cpp = SIM_DIR / f"pub_codecs_{h}.cpp"
    if not so.exists():
        cpp.write_text(_PUB_CODECS_CPP)
        tmp = SIM_DIR / f"libpub_codecs_{h}.{os.getpid()}.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-shared", "-fPIC", str(cpp), "-o", str(tmp)], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    lib.encode_published_4kb_pages.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    _PUB_LIB = lib
    return lib


def encode_mxt_1kb_on_4kb_pages(pages_4k: np.ndarray) -> np.ndarray:
    """IBM MXT (HPCA 2001): 1KB blocks compressed with LZ4 (LZ77) packed into 256B sectors (1..4 sectors).
    Returns total physical sector-packed bytes per 4KB page (sum of 4 x 1KB blocks, each rounded to 256B)."""
    c_lz4 = lambda b: lz4.block.compress(b, store_size=False)
    out = np.empty(len(pages_4k), dtype=np.int32)
    for i, pg in enumerate(pages_4k):
        raw = pg.tobytes()
        tot = 0
        for s in range(4):
            c_len = len(c_lz4(raw[s * 1024 : (s + 1) * 1024]))
            # Pack into 256B sectors (1..4); bypass if >768B -> 4 sectors (1024B)
            n_sec = min(4, max(1, (c_len + 255) // 256))
            tot += n_sec * 256
        out[i] = tot
    return out


def encode_dfloat11_bf16_pages(pages_4k: np.ndarray) -> np.ndarray:
    """Exact BF16 Exponent-Entropy SOTA (DFloat11 NeurIPS 2025 / ZipNN 2024):
    Canonical Huffman coding on 8-bit BF16 exponents ((u16 >> 7) & 0xFF) + raw 1b sign + 7b mantissa
    (2048 B raw sign+mantissa + 4B framing header per 4KB page, capped at 4096B)."""
    u16 = np.ascontiguousarray(pages_4k, dtype=np.uint8).view(np.uint16).reshape(len(pages_4k), 2048)
    exp = ((u16 >> 7) & 0xFF).astype(np.uint8)
    counts = np.bincount(exp.ravel(), minlength=256)
    nz = [int(s) for s in range(256) if counts[s] > 0]
    lens = np.zeros(256, dtype=np.int32)
    if len(nz) <= 1:
        for s in nz:
            lens[s] = 1
    else:
        # Exact Huffman tree via binary min-heap -> exact optimal prefix bit-lengths
        heap = [(int(counts[s]), idx, [s]) for idx, s in enumerate(nz)]
        heapq.heapify(heap)
        nxt = len(nz)
        while len(heap) > 1:
            c1, _, s1 = heapq.heappop(heap)
            c2, _, s2 = heapq.heappop(heap)
            for s in s1:
                lens[s] += 1
            for s in s2:
                lens[s] += 1
            heapq.heappush(heap, (c1 + c2, nxt, s1 + s2))
            nxt += 1
    exp_bits = lens[exp].sum(axis=1)
    tot_bytes = 4 + 2048 + ((exp_bits + 7) // 8)
    return np.minimum(4096, tot_bytes).astype(np.int32)


# =============================================================================
# Published System Specifications & Our 5 Neural Pareto Models (+ K=32 zsmalloc)
# =============================================================================
PUBLISHED_SPECS = {
    "Uncompressed": {
        "label": "**Uncompressed HBM3E** *(1.00×)*",
        "venue": "JEDEC JESD238A",
        "codec_ns": 0.0, "e_codec_pjb": 0.0, "btt_bytes_per_4k": 0,
        "packing": "raw", "k_classes": 1, "regime2_scale": 1.0,
    },
    "LCP_BDI": {
        "label": "`LCP-BDI` *(MICRO '13)*",
        "venue": "MICRO 2013",
        "codec_ns": 3.0, "e_codec_pjb": 0.15, "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 1.6,
    },
    "Compresso_BDI": {
        "label": "`Compresso-BDI` *(MICRO '18)*",
        "venue": "MICRO 2018",
        "codec_ns": 4.0, "e_codec_pjb": 0.20, "btt_bytes_per_4k": 4,
        "packing": "buddy_pow2", "k_classes": 4, "regime2_scale": 1.5,
    },
    "Compresso_FPC": {
        "label": "`Compresso-FPC` *(MICRO '18 / ISCA '04)*",
        "venue": "MICRO 2018 / ISCA 2004",
        "codec_ns": 4.0, "e_codec_pjb": 0.20, "btt_bytes_per_4k": 4,
        "packing": "buddy_pow2", "k_classes": 4, "regime2_scale": 1.5,
    },
    "CPack_Buddy": {
        "label": "`C-Pack` *(Buddy Bins, TVLSI '10)*",
        "venue": "IEEE TVLSI 2010",
        "codec_ns": 6.0, "e_codec_pjb": 0.25, "btt_bytes_per_4k": 4,
        "packing": "buddy_pow2", "k_classes": 4, "regime2_scale": 1.5,
    },
    "CPack_Zsmalloc": {
        "label": "`C-Pack` *(`K=32` zsmalloc, TVLSI '10)*",
        "venue": "IEEE TVLSI 2010",
        "codec_ns": 6.0, "e_codec_pjb": 0.25, "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 1.7,
    },
    "BPC_Buddy": {
        "label": "`BPC` *(128B Buddy, GPU/HBM, ISCA '16)*",
        "venue": "ISCA 2016",
        "codec_ns": 8.0, "e_codec_pjb": 0.30, "btt_bytes_per_4k": 4,
        "packing": "buddy_pow2", "k_classes": 4, "regime2_scale": 1.5,
    },
    "BPC_Zsmalloc": {
        "label": "`BPC` *(128B `K=32` zs, GPU/HBM, ISCA '16)*",
        "venue": "ISCA 2016",
        "codec_ns": 8.0, "e_codec_pjb": 0.30, "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 1.7,
    },
    "Buddy_Comp_ISCA20": {
        "label": "`Buddy Compression` *(BPC 50% HBM + Spill, ISCA '20)*",
        "venue": "ISCA 2020 (NVIDIA)",
        "codec_ns": 8.0, "e_codec_pjb": 0.30, "btt_bytes_per_4k": 4,
        "packing": "buddy_50pct", "k_classes": 2, "regime2_scale": 1.5,
    },
    "HyComp_Best": {
        "label": "`HyComp-Best` *({0,BDI,FPC,BPC} `K=32` zs, ISCA '15)*",
        "venue": "ISCA 2015",
        "codec_ns": 10.0, "e_codec_pjb": 0.35, "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 1.7,
    },
    "DFloat11_ZipNN": {
        "label": "`DFloat11 / ZipNN` *(BF16-Only SM Huffman, NeurIPS '25)*",
        "venue": "NeurIPS '25 / '24 (SW SM)",
        "codec_ns": 500.0, "e_codec_pjb": 3.00, "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 1.4,
    },
    "IBM_MXT": {
        "label": "`IBM MXT` *(1KB LZ77 / 256B sec, HPCA '01)*",
        "venue": "HPCA 2001",
        "codec_ns": 40.0, "e_codec_pjb": 0.50, "btt_bytes_per_4k": 64,  # 16B STT per 1KB = 64B/4KB = 1.5625%!
        "packing": "mxt_256b_sector", "k_classes": 4, "regime2_scale": 1.6,
    },
    "ZRAM_CXL_LZ4": {
        "label": "`HW ZRAM / CXL-LZ4` *(`K=32` zsmalloc)*",
        "venue": "Modern HW ZRAM/CXL",
        "codec_ns": 35.0, "e_codec_pjb": 0.50, "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 1.6,
    },
    "ZSTD3_Zsmalloc": {
        "label": "`zstd -3` *(`K=32` zsmalloc, SW upper bound)*",
        "venue": "Classical SW Upper",
        "codec_ns": 300.0, "e_codec_pjb": 2.00, "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 2.0,
    },
    # Our 5 Neural Pareto Models (+ K=32 Uniform 64KB zsmalloc, ZERO GC!)
    "Ours_U0_070V_7nm": {
        "label": "**Ours `#1 U0` @ `0.70V`** *(`7nm`, `K=32` zs)*",
        "venue": "This Work (7nm Hero)",
        "neural": "U0_K2_1L", "vdd": "0.70V", "node": "7nm", "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 2.0,
    },
    "Ours_U0_055V_3nm": {
        "label": "**Ours `#1 U0` @ `0.55V`** *(`3nm`, `K=32` zs)*",
        "venue": "This Work (3nm Low-E)",
        "neural": "U0_K2_1L", "vdd": "0.55V", "node": "3nm", "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 2.0,
    },
    "Ours_D1_055V_3nm": {
        "label": "**Ours `#5a D1` @ `0.55V`** *(`3nm`, `K=32` zs)*",
        "venue": "This Work (3nm On-Chip)",
        "neural": "D1_K2_2L_6KB", "vdd": "0.55V", "node": "3nm", "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 2.2,
    },
    "Ours_D2_050V_3nm": {
        "label": "**Ours `#5c D2` @ `0.50V`** *(`3nm`, `K=32` zs)*",
        "venue": "This Work (3nm Chiplet)",
        "neural": "D2_Dense_1L_HFV3", "vdd": "0.50V", "node": "3nm", "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 2.5,
    },
    "Ours_D3_050V_3nm": {
        "label": "**Ours `#6a D3` @ `0.50V`** *(`3nm`, `K=32` zs)*",
        "venue": "This Work (3nm Max-Cap)",
        "neural": "D3_Dense_1L_d162", "vdd": "0.50V", "node": "3nm", "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 2.8,
    },
    "Ours_D5_050V_3nm": {
        "label": "**Ours `#7 D5` @ `0.50V`** *(`3nm`, `K=32` zs)*",
        "venue": "This Work (3nm Peak)",
        "neural": "D5_Dense_1L_d384", "vdd": "0.50V", "node": "3nm", "btt_bytes_per_4k": 4,
        "packing": "zsmalloc_K32", "k_classes": 32, "regime2_scale": 3.0,
    },
}
SYS_ORDER = list(PUBLISHED_SPECS.keys())


def extract_published_distributions() -> dict[str, np.ndarray]:
    """Run exact C++17 LCP-BDI, BDI, FPC, C-Pack & MXT-1KB on exact same strided 4KB test pages
    as our neural Pareto models + Llama-3 VRAM! Takes < 0.3 seconds."""
    plib = get_pub_lib()
    dists = {}

    def _run_pages(tag: str, pages_4k: np.ndarray):
        n = len(pages_4k)
        p_u8 = np.ascontiguousarray(pages_4k, dtype=np.uint8)
        o_lcp = np.empty(n, dtype=np.int32)
        o_bdi = np.empty(n, dtype=np.int32)
        o_fpc = np.empty(n, dtype=np.int32)
        o_cpk = np.empty(n, dtype=np.int32)
        o_bpc = np.empty(n, dtype=np.int32)
        o_hyc = np.empty(n, dtype=np.int32)
        plib.encode_published_4kb_pages(
            p_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_int(n),
            o_lcp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            o_bdi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            o_fpc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            o_cpk.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            o_bpc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            o_hyc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        o_mxt = encode_mxt_1kb_on_4kb_pages(p_u8)
        dists[f"LCP_BDI__{tag}"] = o_lcp
        dists[f"Compresso_BDI__{tag}"] = o_bdi
        dists[f"Compresso_FPC__{tag}"] = o_fpc
        dists[f"CPack_Buddy__{tag}"] = o_cpk
        dists[f"CPack_Zsmalloc__{tag}"] = o_cpk
        dists[f"BPC_Buddy__{tag}"] = o_bpc
        dists[f"BPC_Zsmalloc__{tag}"] = o_bpc
        dists[f"Buddy_Comp_ISCA20__{tag}"] = o_bpc
        dists[f"HyComp_Best__{tag}"] = o_hyc
        dists[f"IBM_MXT__{tag}"] = o_mxt
        if tag in ("llama3_weights_bf16", "llama3_kv_bf16", "llm_bf16_infer"):
            dists[f"DFloat11_ZipNN__{tag}"] = encode_dfloat11_bf16_pages(p_u8)
        else:
            # BF16-specialized software codec cannot compress non-BF16 general workloads -> 1.00x bypass
            dists[f"DFloat11_ZipNN__{tag}"] = np.full(n, 4096, dtype=np.int32)

    for w in WORKLOADS:
        te = np.fromfile(PAGES_DIR / f"{w}_test_4kb.bin", dtype=np.uint8).reshape(-1, 4096)
        _run_pages(w, te[strided_indices(len(te), 64)])

    vdir = PAGES_DIR / "gpu_vram"
    for vn, fn in [("llama3_weights_bf16", "llama3_weights_bf16_4kb.bin"), ("llama3_kv_bf16", "llama3_kv_bf16_4kb.bin")]:
        arr = np.fromfile(vdir / fn, dtype=np.uint8).reshape(-1, 4096)
        _run_pages(vn, arr)

    return dists


def make_cdf_for_sys(sys_name: str, wl: str, pub_dists: dict, neural_npz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cdf_bursts, cdf_eff_bytes, class_sizes) for a published or neural system."""
    sp = PUBLISHED_SPECS[sys_name]
    packing = sp["packing"]
    if packing == "raw":
        return np.full(64, 128, dtype=np.uint16), np.full(64, 4096, dtype=np.uint16), np.array([128], dtype=np.uint16)

    if "neural" in sp:
        raw = neural_npz[f"{sp['neural']}__{wl}__4kb"]
        eff = (np.minimum(raw, 4096) + 4).astype(np.int32)
        bursts = (eff + 31) // 32
        bursts = np.where(bursts > 126, 128, bursts).astype(np.uint16)
    elif sys_name == "ZRAM_CXL_LZ4":
        raw = neural_npz[f"LZ4__{wl}__4kb"]
        eff = (np.minimum(raw, 4096) + 4).astype(np.int32)
        bursts = (eff + 31) // 32
        bursts = np.where(bursts > 126, 128, bursts).astype(np.uint16)
    elif sys_name == "ZSTD3_Zsmalloc":
        raw = neural_npz[f"zstd_-3__{wl}__4kb"]
        eff = np.minimum(raw, 4100).astype(np.int32)
        bursts = (eff + 31) // 32
        bursts = np.where(bursts > 126, 128, bursts).astype(np.uint16)
    else:
        eff = pub_dists[f"{sys_name}__{wl}"].astype(np.int32)
        bursts = np.minimum(128, np.maximum(1, (eff + 31) // 32)).astype(np.uint16)
        if packing == "buddy_pow2":
            # Power-of-2 buddy bins: 512B (16), 1KB (32), 2KB (64), 4KB (128)
            bursts = np.where(bursts <= 16, 16, np.where(bursts <= 32, 32, np.where(bursts <= 64, 64, 128))).astype(np.uint16)
        elif packing == "buddy_50pct":
            # Choukse et al. ISCA 2020: fixed 50% (2KB = 64 bursts) HBM slot if <=2KB, else 4KB (2KB HBM + 2KB remote buddy spill)
            bursts = np.where(bursts <= 64, 64, 128).astype(np.uint16)

    o = np.argsort(eff, kind="mergesort")
    cb = np.ascontiguousarray(bursts[o], dtype=np.uint16)
    ce = np.ascontiguousarray(np.minimum(eff[o], 4096), dtype=np.uint16)

    if packing == "buddy_pow2":
        cls = np.array([16, 32, 64, 128], dtype=np.uint16)
    elif packing == "buddy_50pct":
        cls = np.array([64, 128], dtype=np.uint16)
    elif packing == "mxt_256b_sector":
        # MXT packs each 1KB block into 256B sectors -> exact 8-burst sector granularity (0% extra slot slack!)
        cls = np.arange(8, 129, 8, dtype=np.uint16)  # 256B multiples 256..4096B
    else:
        cls = build_size_classes(1, 32, "uniform")
    return cb, ce, cls


def sim_one_workload(args_tuple) -> tuple[str, dict]:
    wl, trace_dir_str, npz_path, pub_dists, prof = args_tuple
    t0 = time.perf_counter()
    clib = load_cpp_engine()
    zlib = get_zs_lib()
    npz = np.load(npz_path)

    streams = load_coalesced_trace(wl, Path(trace_dir_str))
    b_arr, w_arr, c_arr, c_ic = streams["4kb"]
    n_ev = len(b_arr)

    arr_25 = make_arrival_ns(c_ic, n_ev, 4096, 250.0)
    arr_100 = make_arrival_ns(c_ic, n_ev, 4096, 1000.0)
    arr_250 = make_arrival_ns(c_ic, n_ev, 4096, 2500.0)

    ow_z3 = prof["overwrite_4kb_zstd3"]
    if CATEGORIES.get(wl, "") == "adversarial_crypto":
        p_same, ow_rstd = 1.0, 0.0
    else:
        p_same = float(ow_z3["p_same"])
        z3_r = npz[f"zstd_-3__{wl}__4kb"]
        z3_b = np.where((np.minimum(z3_r, 4100) + 31) // 32 > 126, 128, (np.minimum(z3_r, 4100) + 31) // 32)
        ow_rstd = min(0.06, max(0.0, (float(ow_z3["std_delta_bursts"]) / max(32.0, float(np.std(z3_b)))) * 0.2887))
        if ow_z3["n_ow"] > 0 and ow_z3["p_grow"] > 0 and ow_rstd < 0.008:
            ow_rstd = 0.008

    out_wl = {}
    for sname in SYS_ORDER:
        sp = PUBLISHED_SPECS[sname]
        cb, ce, cls_arr = make_cdf_for_sys(sname, wl, pub_dists, npz)
        seed = int(hashlib.sha256(f"{wl}:{sname}:pub".encode()).hexdigest()[:12], 16)
        btt_b_per_4k = sp["btt_bytes_per_4k"]

        # 1) Exact Steady-State 36GB Capacity (Hardware zsmalloc / Buddy / MXT 256B-Sector) — Clean & Full!
        cap_views = {}
        for vname, ez in [("clean", 0), ("full", 1)]:
            if sname == "Uncompressed":
                cap_views[vname] = {"raw_ratio_x": 1.0, "net_cap_x": 1.0, "slot_quant_pct": 0.0, "btt_pct": 0.0}
                continue
            zst = ZsSimOut()
            zlib.run_zsmalloc_sim(
                b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint32(n_ev), ctypes.c_int(1), ctypes.c_int(ez),
                ctypes.c_int(1), ctypes.c_int(2048),  # Single-PC-Folded 64KB slab = 36GB HBM steady-state
                cls_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_int(len(cls_arr)),
                cb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ce.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_uint32(len(cb)),
                ctypes.c_double(p_same), ctypes.c_double(ow_rstd), ctypes.c_uint64(seed),
                ctypes.byref(zst),
            )
            n_blks = max(1, int(zst.unique_blocks))
            log_b = n_blks * 4096
            meta_b = n_blks * btt_b_per_4k
            steady_b = int(zst.committed_bursts_steady) * 32
            pay_b = int(zst.live_payload_bursts) * 32
            slot_b = int(zst.live_slot_bursts) * 32
            cap_views[vname] = {
                "raw_ratio_x": round(log_b / max(1, int(zst.live_raw_bytes)), 4),
                "net_cap_x": round(log_b / max(1, steady_b + meta_b), 4),
                "slot_quant_pct": round(100.0 * (slot_b - pay_b) / max(1, pay_b), 2),
                "btt_pct": round(100.0 * meta_b / log_b, 3),
            }

        # 2) Cycle-Accurate Latency, Delivered BW & System Energy via hbm3e_cycle_sim.cpp!
        #    Simulate: (a) On-Chip R1 @ 25% & 100%, (b) On-Chip R2 @ 25% & 100% & 250% sat, (c) Base Die R1 @ 250% sat
        is_uncomp = 1 if sname == "Uncompressed" else 0
        if "neural" in sp:
            vdd = sp["vdd"]
            cs = CTRL_VDD_SPEC[vdd]
            dec_s, dec_p = get_codec_decode_ns(sp["neural"], vdd, 1)
            n_sub, f_ctrl, sets_sc = cs["n_sub"], cs["f_ctrl_ghz"], (64 if vdd == "0.70V" else 32)
            ms = MODEL_SILICON_7NM[sp["neural"]][vdd]
            e_logic_spc = ms["e_spice_pjb"] * (SCALE_3NM_ENERGY if sp["node"] == "3nm" else 1.0)
        else:
            dec_s = dec_p = sp["codec_ns"]
            n_sub, f_ctrl, sets_sc = 1, 1.20, 64
            e_logic_spc = sp["e_codec_pjb"] + (0.0 if is_uncomp else 0.0825)  # + Design B ctrl SPICE energy

        def _run_cyc(arr_ns, placement_id: int, rscale: float) -> CycleSimOutput:
            o = CycleSimOutput()
            clib.run_cycle_accurate_sim(
                b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                arr_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_uint32(n_ev), ctypes.c_int(1), ctypes.c_int(0),
                ctypes.c_int(is_uncomp), ctypes.c_int(0),
                ctypes.c_int(placement_id), ctypes.c_double(0.0),
                ctypes.c_int(n_sub), ctypes.c_double(f_ctrl), ctypes.c_int(sets_sc),
                ctypes.c_double(dec_s), ctypes.c_double(dec_p),
                ctypes.c_double(0.0 if is_uncomp else 32.34 * rscale),
                ctypes.c_double(rscale),
                cb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ce.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_uint32(len(cb)),
                ctypes.c_double(1.0), ctypes.c_double(0.0), ctypes.c_double(0.50),  # zsmalloc has 0 GC!
                ctypes.c_uint64(seed), ctypes.byref(o),
            )
            return o

        o_r1_25  = _run_cyc(arr_25,  0, 1.0)
        o_r1_100 = _run_cyc(arr_100, 0, 1.0)
        o_r1_250 = _run_cyc(arr_250, 0, 1.0)
        o_r2_25  = _run_cyc(arr_25,  0, sp["regime2_scale"])
        o_r2_100 = _run_cyc(arr_100, 0, sp["regime2_scale"])
        o_r2_250 = _run_cyc(arr_250, 0, sp["regime2_scale"])
        o_bd_250 = _run_cyc(arr_250, 1, 1.0)

        # Holistic System Energy @ 4.0 pJ/phys-bit HBM3E + 6.5W/stack refresh (On-Chip SPICE)
        tot_ops = max(1, int(o_r1_25.host_reads + o_r1_25.host_writes))
        log_bytes = tot_ops * 4096
        phys_bytes = int(o_r1_25.host_read_bursts + o_r1_25.host_write_bursts + o_r1_25.mtc_misses + o_r1_25.mtc_dirty_evicts) * 32
        phys_ratio = phys_bytes / max(1, log_bytes)
        tot_d = max(1, int(o_r1_25.dram_row_hits + o_r1_25.dram_row_empty_misses + o_r1_25.dram_row_conflicts))
        rm_frac = float(o_r1_25.dram_row_empty_misses + o_r1_25.dram_row_conflicts) / tot_d
        e_hbm_dyn = (1.00 + 2.20 + 0.80 * (rm_frac / 0.50)) * phys_ratio
        e_bg_fix = HBM_STACK_BG_W / 8.0  # 0.8125 pJ/b
        e_sys_fix = e_hbm_dyn + e_bg_fix + e_logic_spc
        e_unc_fix = 4.0 + e_bg_fix
        e_unc_capnorm = 4.0 + (HBM_STACK_BG_W * cap_views["clean"]["net_cap_x"]) / 8.0

        out_wl[sname] = {
            "clean_raw_ratio_x": cap_views["clean"]["raw_ratio_x"],
            "clean_net_cap_x": cap_views["clean"]["net_cap_x"],
            "full_net_cap_x": cap_views["full"]["net_cap_x"],
            "slot_quant_pct": cap_views["clean"]["slot_quant_pct"],
            "btt_meta_pct": cap_views["clean"]["btt_pct"],
            "pin_bw_amp_x": round(1.0 / max(1e-6, phys_ratio), 4),
            "r1_lat_25_mean_ns": round(float(o_r1_25.rd_lat_par_mean_ns), 1),
            "r1_lat_25_p99_ns": round(float(o_r1_25.rd_lat_par_p99_ns), 1),
            "r1_lat_100_mean_ns": round(float(o_r1_100.rd_lat_par_mean_ns), 1),
            "r1_lat_100_p99_ns": round(float(o_r1_100.rd_lat_par_p99_ns), 1),
            "r2_lat_25_mean_ns": round(float(o_r2_25.rd_lat_par_mean_ns), 1),
            "r2_lat_25_p99_ns": round(float(o_r2_25.rd_lat_par_p99_ns), 1),
            "r2_lat_100_mean_ns": round(float(o_r2_100.rd_lat_par_mean_ns), 1),
            "r2_lat_100_p99_ns": round(float(o_r2_100.rd_lat_par_p99_ns), 1),
            "deliv_bw_r1_sat_gbs": round(float(o_r1_250.delivered_logical_gbs), 1),
            "deliv_bw_r2_sat_gbs": round(float(o_r2_250.delivered_logical_gbs), 1),
            "deliv_bw_basedie_sat_gbs": round(float(o_bd_250.delivered_logical_gbs), 1),
            "sys_e_fixed_pjb": round(e_sys_fix, 3),
            "delta_e_fixed_pjb": round(e_sys_fix - e_unc_fix, 3),
            "delta_e_capnorm_pjb": round(e_sys_fix - e_unc_capnorm, 3),
        }

    print(
        f"  [PUB {wl:22s}] LCP-BDI={out_wl['LCP_BDI']['clean_net_cap_x']:.2f}x "
        f"Comp-BDI={out_wl['Compresso_BDI']['clean_net_cap_x']:.2f}x Comp-FPC={out_wl['Compresso_FPC']['clean_net_cap_x']:.2f}x "
        f"CPack={out_wl['CPack_Zsmalloc']['clean_net_cap_x']:.2f}x MXT={out_wl['IBM_MXT']['clean_net_cap_x']:.2f}x "
        f"LZ4={out_wl['ZRAM_CXL_LZ4']['clean_net_cap_x']:.2f}x | Ours U0={out_wl['Ours_U0_070V_7nm']['clean_net_cap_x']:.2f}x "
        f"D2={out_wl['Ours_D2_050V_3nm']['clean_net_cap_x']:.2f}x D5={out_wl['Ours_D5_050V_3nm']['clean_net_cap_x']:.2f}x ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return wl, out_wl


def run_llama3_published(pub_dists: dict, npz_path: Path) -> dict:
    zlib = get_zs_lib()
    npz = np.load(npz_path)
    out = {}
    for vn, n_p4 in [("llama3_weights_bf16", 75776), ("llama3_kv_bf16", 2048)]:
        out[vn] = {}
        b_arr = np.arange(n_p4, dtype=np.uint64)
        w_arr = np.ones(n_p4, dtype=np.uint8)
        c_arr = np.zeros(n_p4, dtype=np.uint8)
        for sname in SYS_ORDER:
            sp = PUBLISHED_SPECS[sname]
            if sname == "Uncompressed":
                out[vn][sname] = {"raw_ratio_x": 1.0, "net_cap_x": 1.0}
                continue
            cb, ce, cls_arr = make_cdf_for_sys(sname, vn, pub_dists, npz)
            zst = ZsSimOut()
            zlib.run_zsmalloc_sim(
                b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint32(n_p4), ctypes.c_int(1), ctypes.c_int(0),
                ctypes.c_int(1), ctypes.c_int(2048),
                cls_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_int(len(cls_arr)),
                cb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ce.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_uint32(len(cb)),
                ctypes.c_double(1.0), ctypes.c_double(0.0), ctypes.c_uint64(42),
                ctypes.byref(zst),
            )
            log_b = n_p4 * 4096
            meta_b = n_p4 * sp["btt_bytes_per_4k"]
            steady_b = int(zst.committed_bursts_steady) * 32
            out[vn][sname] = {
                "raw_ratio_x": round(log_b / max(1, int(zst.live_raw_bytes)), 4),
                "net_cap_x": round(log_b / max(1, steady_b + meta_b), 4),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=str, default=str(TRACES_DIR))
    ap.add_argument("--json", type=str, default=str(MASTER_JSON))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    trace_dir = Path(args.trace_dir)
    sel_wls = [w for w in WORKLOADS if (trace_dir / f"{w}.llctrc").exists()]
    assert sel_wls, f"No matching traces in {trace_dir}"

    print("=== 1. Bit-Exact Encoding of Published Systems (LCP-BDI, Compresso-BDI/FPC, C-Pack, IBM MXT) ===", flush=True)
    pub_dists = extract_published_distributions()
    load_cpp_engine()
    get_zs_lib()

    npz_path = SIM_DIR / "page_byte_dists.npz"
    prof = json.loads((SIM_DIR / "trace_profile_21wl.json").read_text())["workloads"]

    print(f"=== 2. Cycle-Accurate HBM3E + Steady-State Capacity Simulation ({len(sel_wls)} workloads, {args.workers} workers) ===", flush=True)
    per_wl = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(sim_one_workload, (w, str(trace_dir), str(npz_path), pub_dists, prof[w])) for w in sel_wls]
        for fut in as_completed(futs):
            w, r = fut.result()
            per_wl[w] = r
    per_wl = {w: per_wl[w] for w in sel_wls}

    nc = [w for w in sel_wls if CATEGORIES.get(w, "") != "adversarial_crypto"] or sel_wls
    harm_keys = {"clean_raw_ratio_x", "clean_net_cap_x", "full_net_cap_x", "pin_bw_amp_x"}

    def _agg(wls):
        out = {}
        for sname in SYS_ORDER:
            ds = [per_wl[w][sname] for w in wls]
            row = {}
            for k in ds[0]:
                vals = [float(x[k]) for x in ds]
                if k in harm_keys:
                    row[k] = round(len(vals) / sum(1.0 / max(1e-9, v) for v in vals), 4)
                else:
                    row[k] = round(float(np.mean(vals)), 3)
            out[sname] = row
        return out

    agg20 = _agg(nc)
    agg21 = _agg(sel_wls)
    vram = run_llama3_published(pub_dists, npz_path)

    # Also compute exact Buddy Compression (ISCA '20) remote overflow spill rate (% of pages > 2048 B)
    buddy_spill = {
        "avg20_clean_spill_pct": round(float(np.mean([100.0 * float(np.mean(pub_dists[f"Buddy_Comp_ISCA20__{w}"] > 2048)) for w in nc])), 2),
        "llama3_weights_spill_pct": round(100.0 * float(np.mean(pub_dists["Buddy_Comp_ISCA20__llama3_weights_bf16"] > 2048)), 2),
        "llama3_kv_spill_pct": round(100.0 * float(np.mean(pub_dists["Buddy_Comp_ISCA20__llama3_kv_bf16"] > 2048)), 2),
    }

    result = {
        "schema": "published_compressed_memory_baselines_v1.1",
        "trace_dir": str(trace_dir),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "system_specs": PUBLISHED_SPECS,
        "buddy_isca20_spill_stats": buddy_spill,
        "aggregate_avg20": agg20,
        "aggregate_avg21": agg21,
        "llama3_gpu_vram": vram,
        "per_workload": per_wl,
    }

    # Save standalone lightweight JSON (~400 KB) AND merge into master JSON
    (SIM_DIR / "published_baselines_study.json").write_text(json.dumps(result, indent=2))
    jp = Path(args.json)
    if jp.exists():
        m = json.loads(jp.read_text())
        m["published_baselines_comparison"] = result
        jp.write_text(json.dumps(m, indent=2))
    print(f"\n=== PUBLISHED BASELINES STUDY COMPLETE in {result['elapsed_s']}s ===", flush=True)

    print("\n--- HEADLINE COMPARISON (4KB avg20 Clean / Full, R2 Sat BW, Sys E @ 4.0pJ/b, Llama-3 W/KV) ---")
    for s in SYS_ORDER:
        x = agg20[s]
        vw = vram["llama3_weights_bf16"][s]["net_cap_x"]
        vk = vram["llama3_kv_bf16"][s]["net_cap_x"]
        print(
            f"  {s:18s} | Clean={x['clean_net_cap_x']:.2f}x (Raw={x['clean_raw_ratio_x']:.2f}x) Full={x['full_net_cap_x']:.2f}x "
            f"| R2_Lat25/100={x['r2_lat_25_mean_ns']:.0f}/{x['r2_lat_100_mean_ns']:.0f}ns "
            f"| BW R1/R2/BD={x['deliv_bw_r1_sat_gbs']:.0f}/{x['deliv_bw_r2_sat_gbs']:.0f}/{x['deliv_bw_basedie_sat_gbs']:.0f}GBs "
            f"| SysE={x['sys_e_fixed_pjb']:.2f}pJ (dCap={x['delta_e_capnorm_pjb']:+.2f}) | VRAM W={vw:.2f}x KV={vk:.2f}x"
        )


if __name__ == "__main__":
    main()
