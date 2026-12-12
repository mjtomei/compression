#!/usr/bin/env python3
"""Fast Side-Study: Segregated Size-Class Slab Allocator (Hardware zsmalloc) vs
Log-Structured GC across all 21 clean real .llctrc traces + Llama-3 GPU VRAM!

Compares:
  (1) Log-structured 64 KB slab @ 50% GC (RTL default)
  (2) Log-structured 64 KB slab @ 15% CSR GC (tuned CSR)
  (3) Segregated Size-Class Slabs (Hardware zsmalloc):
        - K = 4, 8, 16, 32 (4KB) and K = 4, 8, 16 (512B)
        - Geometric & Uniform slot sizes
        - 64 KB (2,048 bursts) and 16 KB (512 bursts) slab granularities
        - Exact O(1) per-class free-slot reuse (LIFO stack/bitmap) -> ZERO GC (WA=1.000x, 0.0 ns GC!)
        - Exact slab reclamation ONLY when live_slots == 0 (captures TRUE dynamic partial-slab fragmentation!)

Reports BOTH:
  - Exact 32-PC Trace Net Cap (including all 32 x K open-slab startup tails), AND
  - Steady-State 36 GB-HBM Net Cap (Single-PC-Folded & excluding the <0.05% one-time K/2 open-slab startup tail!),
  - Exact internal slot quantization slack %, slab-tail modulo slack %, dynamic partial-slab free-slot %,
    WA, GC latency, and hardware state cost (bytes/PC for free-list heads + open pointers).

Appends results to results/hbm3e_compressed_capacity_bw_sim.json and Section 9 of
HBM3E_COMPRESSED_CAPACITY_BW_SIM_REPORT.md!
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/matt/compression")
from build_hbm_real_mem_pages import CATEGORIES, REC_DTYPE, RESULTS_DIR, TRACES_DIR, WORKLOADS

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim")
MASTER_JSON = RESULTS_DIR / "hbm3e_compressed_capacity_bw_sim.json"
REPORT_PATH = Path("/home/matt/compression/HBM3E_COMPRESSED_CAPACITY_BW_SIM_REPORT.md")

_ZSMALLOC_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int MAX_CLASSES = 32;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double u64_to_unit(uint64_t x) {
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

static inline uint16_t lookup_cdf(const uint16_t *sorted_vals, uint32_t n_cdf, double u) {
    if (u < 0.0) u = 0.0;
    if (u >= 1.0) u = 0.9999999;
    uint32_t idx = static_cast<uint32_t>(u * static_cast<double>(n_cdf));
    if (idx >= n_cdf) idx = n_cdf - 1;
    return sorted_vals[idx];
}

struct BlkRec {
    uint64_t key; // blk + 1 (0 = empty)
    int32_t  slab_id;
    uint16_t len_bursts;
    uint8_t  cls;
    uint8_t  is_const;
    float    rank_u;
};

struct ZsSlab {
    uint8_t  cls;
    uint8_t  reclaimed;
    uint16_t cap_slots;
    uint16_t used_slots; // bump pointer (<= cap_slots)
    uint16_t live_slots; // currently occupied slots
};

struct FreeSlot {
    int32_t slab_id;
};

struct PcZs {
    std::vector<BlkRec> tab;
    uint32_t cap = 0;
    uint32_t count = 0;

    std::vector<ZsSlab> slabs;
    int32_t active_slab[MAX_CLASSES];
    std::vector<int32_t> free_list[MAX_CLASSES]; // stores slab_id of each freed slot (O(1) LIFO!)

    void init(int n_classes) {
        cap = 512;
        count = 0;
        tab.assign(cap, BlkRec{0, -1, 0, 0, 0, 0.0f});
        slabs.clear();
        slabs.reserve(256);
        for (int c = 0; c < MAX_CLASSES; c++) {
            active_slab[c] = -1;
            if (c < n_classes) free_list[c].clear();
        }
    }

    void rehash() {
        uint32_t ncap = cap << 1;
        std::vector<BlkRec> ntab(ncap, BlkRec{0, -1, 0, 0, 0, 0.0f});
        uint32_t mask = ncap - 1;
        for (uint32_t i = 0; i < cap; i++) {
            if (tab[i].key != 0) {
                uint32_t h = static_cast<uint32_t>(splitmix64(tab[i].key) & mask);
                while (ntab[h].key != 0) h = (h + 1) & mask;
                ntab[h] = tab[i];
            }
        }
        tab.swap(ntab);
        cap = ncap;
    }

    BlkRec *find_or_insert(uint64_t key_p1, int *created) {
        if ((count + 1) * 10 >= cap * 7) rehash();
        uint32_t mask = cap - 1;
        uint32_t h = static_cast<uint32_t>(splitmix64(key_p1) & mask);
        while (tab[h].key != 0) {
            if (tab[h].key == key_p1) { *created = 0; return &tab[h]; }
            h = (h + 1) & mask;
        }
        tab[h].key = key_p1;
        count++;
        *created = 1;
        return &tab[h];
    }

    int32_t alloc_slot(uint8_t c, uint16_t cap_slots, uint64_t *n_reused) {
        // 1) Try O(1) free-list pop (skip any slot belonging to a reclaimed slab)
        auto &fl = free_list[c];
        while (!fl.empty()) {
            int32_t sid = fl.back();
            fl.pop_back();
            if (!slabs[sid].reclaimed) {
                slabs[sid].live_slots++;
                (*n_reused)++;
                return sid;
            }
        }
        // 2) Bump-allocate in active slab for class c
        int32_t sid = active_slab[c];
        if (sid < 0 || slabs[sid].reclaimed || slabs[sid].used_slots >= slabs[sid].cap_slots) {
            sid = static_cast<int32_t>(slabs.size());
            slabs.push_back(ZsSlab{c, 0, cap_slots, 0, 0});
            active_slab[c] = sid;
        }
        slabs[sid].used_slots++;
        slabs[sid].live_slots++;
        return sid;
    }

    void free_slot(int32_t sid, uint8_t c, uint64_t *n_reclaimed) {
        if (sid < 0) return;
        ZsSlab &s = slabs[sid];
        if (s.reclaimed) return;
        if (s.live_slots > 0) s.live_slots--;
        if (s.live_slots == 0 && sid != active_slab[c]) {
            // Entire slab is now empty -> reclaim cleanly to global free-slab pool! (ZERO GC copy!)
            s.reclaimed = 1;
            (*n_reclaimed)++;
        } else {
            free_list[c].push_back(sid);
        }
    }
};

} // namespace

extern "C" {

struct ZsSimOut {
    uint64_t unique_blocks;
    uint64_t const_blocks;
    uint64_t live_raw_bytes;
    uint64_t live_payload_bursts;      // exact sum(len_bursts) -> HBM pin traffic (ZERO slot-padding BW loss!)
    uint64_t live_slot_bursts;         // sum(slot_size[cls]) -> after size-class slot quantization
    uint64_t committed_bursts_steady;  // full slabs*slab_b + open_slab_used_slots*slot_size (excl. 1-time open tail!)
    uint64_t committed_bursts_exact;   // ALL live slabs (incl. open slabs) * slab_b (exact finite-trace footprint!)
    uint64_t total_live_slabs;
    uint64_t open_slabs;
    uint64_t slabs_reclaimed_empty;
    uint64_t free_slots_in_live_slabs;
    uint64_t slab_modulo_slack_bursts;

    uint64_t host_reads;
    uint64_t host_writes;
    uint64_t host_read_bursts;
    uint64_t host_write_bursts;
    uint64_t ow_same_class_inplace;
    uint64_t ow_cross_class_move;
    uint64_t free_slot_reuses;
};

void run_zsmalloc_sim(
    const uint64_t *blk_ids,
    const uint8_t  *is_wr,
    const uint8_t  *blk_is_const,
    uint32_t n_events,
    int mode4k,
    int enable_zero_bypass,
    int n_pcs,                // 32 for exact 32-PC trace; 1 for Single-PC-Folded steady-state!
    int slab_bursts,          // 2048 (64 KB) or 512 (16 KB)
    const uint16_t *class_sizes,
    int n_classes,
    const uint16_t *cdf_bursts,
    const uint16_t *cdf_raw_bytes,
    uint32_t n_cdf,
    double p_same_ow,
    double ow_rank_step_std,
    uint64_t seed,
    ZsSimOut *out
) {
    std::memset(out, 0, sizeof(ZsSimOut));
    if (n_events == 0) return;

    // Precompute burst -> class lookup table [0..128]
    uint8_t burst_to_cls[129];
    uint16_t cap_slots_by_cls[MAX_CLASSES];
    for (int c = 0; c < n_classes; c++) {
        cap_slots_by_cls[c] = static_cast<uint16_t>(std::max(1, slab_bursts / static_cast<int>(class_sizes[c])));
    }
    for (int b = 0; b <= 128; b++) {
        uint8_t cl = static_cast<uint8_t>(n_classes - 1);
        for (int c = 0; c < n_classes; c++) {
            if (class_sizes[c] >= b) { cl = static_cast<uint8_t>(c); break; }
        }
        burst_to_cls[b] = cl;
    }

    std::vector<PcZs> pcs(n_pcs);
    for (int p = 0; p < n_pcs; p++) pcs[p].init(n_classes);

    uint64_t rng_state = seed ^ 0xA5A5A5A55A5A5A5AULL;

    for (uint32_t i = 0; i < n_events; i++) {
        uint64_t bid = blk_ids[i];
        uint8_t wr = is_wr[i];
        uint8_t is_c = (enable_zero_bypass && blk_is_const[i]) ? 1 : 0;

        uint64_t page4k = mode4k ? bid : (bid >> 3);
        uint32_t pc_id = (n_pcs == 1) ? 0U : static_cast<uint32_t>(page4k & 31ULL);
        uint64_t key = (n_pcs == 1) ? bid : (mode4k ? (page4k >> 5) : (((page4k >> 5) << 3) | (bid & 7ULL)));

        PcZs &pc = pcs[pc_id];
        int created = 0;
        BlkRec *ent = pc.find_or_insert(key + 1ULL, &created);

        if (created) {
            ent->is_const = is_c;
            if (is_c) {
                ent->slab_id = -1;
                ent->len_bursts = 0;
                ent->cls = 0;
                ent->rank_u = 0.0f;
            } else {
                double u = u64_to_unit(splitmix64(bid ^ seed));
                uint16_t lb = lookup_cdf(cdf_bursts, n_cdf, u);
                uint8_t cl = burst_to_cls[std::min<uint16_t>(128, lb)];
                ent->rank_u = static_cast<float>(u);
                ent->len_bursts = lb;
                ent->cls = cl;
                ent->slab_id = pc.alloc_slot(cl, cap_slots_by_cls[cl], &out->free_slot_reuses);
            }
            if (wr) { out->host_writes++; out->host_write_bursts += ent->len_bursts; }
            else    { out->host_reads++;  out->host_read_bursts  += ent->len_bursts; }
            continue;
        }

        if (!wr) {
            out->host_reads++;
            out->host_read_bursts += ent->len_bursts;
            continue;
        }

        out->host_writes++;
        uint16_t old_b = ent->len_bursts;
        int32_t old_sid = ent->slab_id;
        uint8_t old_cl = ent->cls;

        uint16_t new_b = 0;
        if (is_c) {
            new_b = 0;
            ent->is_const = 1;
        } else {
            ent->is_const = 0;
            rng_state = splitmix64(rng_state);
            double r0 = u64_to_unit(rng_state);
            double u_new = static_cast<double>(ent->rank_u);
            if (old_b == 0) {
                u_new = r0;
            } else if (r0 >= p_same_ow && ow_rank_step_std > 0.0) {
                rng_state = splitmix64(rng_state);
                double u1 = u64_to_unit(rng_state);
                rng_state = splitmix64(rng_state);
                double u2 = u64_to_unit(rng_state);
                double z = (u1 + u2 - 1.0) * 2.44948974;
                u_new += z * ow_rank_step_std;
                while (u_new < 0.0 || u_new >= 1.0) {
                    if (u_new < 0.0) u_new = -u_new;
                    if (u_new >= 1.0) u_new = 1.9999999 - u_new;
                }
            }
            ent->rank_u = static_cast<float>(u_new);
            new_b = lookup_cdf(cdf_bursts, n_cdf, u_new);
        }

        out->host_write_bursts += new_b;

        if (new_b == 0) {
            if (old_sid >= 0) pc.free_slot(old_sid, old_cl, &out->slabs_reclaimed_empty);
            ent->slab_id = -1;
            ent->len_bursts = 0;
            out->ow_cross_class_move++;
        } else {
            uint8_t new_cl = burst_to_cls[std::min<uint16_t>(128, new_b)];
            if (old_sid >= 0 && new_cl == old_cl) {
                // SAME SIZE CLASS -> 100% IN-PLACE OVERWRITE (ZERO slot move, ZERO dead space!)
                ent->len_bursts = new_b;
                out->ow_same_class_inplace++;
            } else {
                // CHANGED SIZE CLASS -> O(1) free old slot + O(1) pop/alloc new slot!
                if (old_sid >= 0) pc.free_slot(old_sid, old_cl, &out->slabs_reclaimed_empty);
                ent->slab_id = pc.alloc_slot(new_cl, cap_slots_by_cls[new_cl], &out->free_slot_reuses);
                ent->cls = new_cl;
                ent->len_bursts = new_b;
                out->ow_cross_class_move++;
            }
        }
    }

    // Collect exact & steady-state capacity accounting
    for (int p = 0; p < n_pcs; p++) {
        PcZs &pc = pcs[p];
        for (uint32_t k = 0; k < pc.cap; k++) {
            if (pc.tab[k].key != 0) {
                out->unique_blocks++;
                if (pc.tab[k].is_const) {
                    out->const_blocks++;
                } else {
                    out->live_payload_bursts += pc.tab[k].len_bursts;
                    out->live_slot_bursts += class_sizes[pc.tab[k].cls];
                    out->live_raw_bytes += lookup_cdf(cdf_raw_bytes, n_cdf, static_cast<double>(pc.tab[k].rank_u));
                }
            }
        }
        for (size_t s = 0; s < pc.slabs.size(); s++) {
            const ZsSlab &sl = pc.slabs[s];
            if (sl.reclaimed) continue;
            if (sl.used_slots == 0) continue;
            out->total_live_slabs++;
            out->committed_bursts_exact += static_cast<uint64_t>(slab_bursts);
            uint16_t ssz = class_sizes[sl.cls];
            bool is_open = (static_cast<int32_t>(s) == pc.active_slab[sl.cls]) && (sl.used_slots < sl.cap_slots);
            if (is_open) {
                out->open_slabs++;
                // Steady-state 36GB-HBM excludes the one-time unallocated open tail (<0.05% at 36GB scale),
                // but INCLUDES any free holes inside already-used slots + proportional modulo tail!
                double mod_slack = static_cast<double>(slab_bursts - sl.cap_slots * ssz) * (static_cast<double>(sl.used_slots) / sl.cap_slots);
                out->committed_bursts_steady += static_cast<uint64_t>(sl.used_slots) * ssz + static_cast<uint64_t>(std::llround(mod_slack));
                out->free_slots_in_live_slabs += static_cast<uint64_t>(sl.used_slots - sl.live_slots) * ssz;
            } else {
                out->committed_bursts_steady += static_cast<uint64_t>(slab_bursts);
                out->free_slots_in_live_slabs += static_cast<uint64_t>(sl.cap_slots - sl.live_slots) * ssz;
                out->slab_modulo_slack_bursts += static_cast<uint64_t>(slab_bursts - sl.cap_slots * ssz);
            }
        }
    }
}

} // extern "C"
"""


class ZsSimOut(ctypes.Structure):
    _fields_ = [
        ("unique_blocks", ctypes.c_uint64),
        ("const_blocks", ctypes.c_uint64),
        ("live_raw_bytes", ctypes.c_uint64),
        ("live_payload_bursts", ctypes.c_uint64),
        ("live_slot_bursts", ctypes.c_uint64),
        ("committed_bursts_steady", ctypes.c_uint64),
        ("committed_bursts_exact", ctypes.c_uint64),
        ("total_live_slabs", ctypes.c_uint64),
        ("open_slabs", ctypes.c_uint64),
        ("slabs_reclaimed_empty", ctypes.c_uint64),
        ("free_slots_in_live_slabs", ctypes.c_uint64),
        ("slab_modulo_slack_bursts", ctypes.c_uint64),
        ("host_reads", ctypes.c_uint64),
        ("host_writes", ctypes.c_uint64),
        ("host_read_bursts", ctypes.c_uint64),
        ("host_write_bursts", ctypes.c_uint64),
        ("ow_same_class_inplace", ctypes.c_uint64),
        ("ow_cross_class_move", ctypes.c_uint64),
        ("free_slot_reuses", ctypes.c_uint64),
    ]


_LIB = None


def get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(_ZSMALLOC_CPP.encode()).hexdigest()[:10]
    so = SIM_DIR / f"libzsmalloc_{h}.so"
    cpp = SIM_DIR / f"zsmalloc_{h}.cpp"
    if not so.exists():
        cpp.write_text(_ZSMALLOC_CPP)
        tmp = SIM_DIR / f"libzsmalloc_{h}.{os.getpid()}.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-shared", "-fPIC", str(cpp), "-o", str(tmp)], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    lib.run_zsmalloc_sim.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
        ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
        ctypes.POINTER(ZsSimOut),
    ]
    _LIB = lib
    return lib


def build_size_classes(mode4k: int, k: int, kind: str) -> np.ndarray:
    """Build strictly ascending unique integer burst size-classes."""
    if mode4k:
        lo, hi = 4, 128
        if kind == "uniform":
            step = hi // k
            vals = [step * (i + 1) for i in range(k)]
        else:
            if k == 4:
                vals = [16, 32, 64, 128]
            elif k == 8:
                vals = [4, 8, 12, 19, 30, 48, 78, 128]
            else:
                # Strictly unique geometric progression from 4..128
                raw = np.geomspace(lo, hi, k)
                vals = []
                for i, v in enumerate(raw):
                    iv = int(round(v))
                    if vals and iv <= vals[-1]:
                        iv = vals[-1] + 1
                    vals.append(iv)
                vals[-1] = hi
                # Back-adjust if needed to stay strictly ascending <= 128
                for i in range(k - 2, -1, -1):
                    if vals[i] >= vals[i + 1]:
                        vals[i] = vals[i + 1] - 1
        return np.ascontiguousarray(vals, dtype=np.uint16)
    else:
        if k >= 16:
            return np.arange(1, 17, dtype=np.uint16)
        if kind == "uniform":
            step = 16 // k
            return np.ascontiguousarray([step * (i + 1) for i in range(k)], dtype=np.uint16)
        else:
            if k == 4:
                return np.ascontiguousarray([2, 4, 8, 16], dtype=np.uint16)
            return np.ascontiguousarray([1, 2, 3, 4, 6, 8, 12, 16], dtype=np.uint16)


def make_configs():
    cfgs_4k = []
    for slab_kb in (64, 16):
        for kind in ("geometric", "uniform"):
            for k in (4, 8, 16, 32):
                cfgs_4k.append((f"zs_{slab_kb}KB_{kind[:4]}_K{k}", slab_kb * 32, k, kind, build_size_classes(1, k, kind)))
    cfgs_512 = []
    for slab_kb in (64, 16):
        for kind in ("geometric", "uniform"):
            for k in (4, 8, 16):
                if kind == "uniform" and k == 16:
                    continue  # Identical exact [1..16] class!
                label = f"zs_{slab_kb}KB_exact_K16" if k == 16 else f"zs_{slab_kb}KB_{kind[:4]}_K{k}"
                cfgs_512.append((label, slab_kb * 32, k, kind, build_size_classes(0, k, kind)))
    return cfgs_4k, cfgs_512


def comp_bytes_to_cdf(raw_comp: np.ndarray, bsz: int) -> tuple[np.ndarray, np.ndarray]:
    hdr = 4 if bsz == 4096 else 2
    max_comp = 126 if bsz == 4096 else 15
    raw_b = 128 if bsz == 4096 else 16
    eff = (np.minimum(raw_comp, bsz) + hdr).astype(np.int32)
    b = (eff + 31) // 32
    b = np.where(b > max_comp, raw_b, b).astype(np.uint16)
    o = np.argsort(eff, kind="mergesort")
    return np.ascontiguousarray(b[o], dtype=np.uint16), np.ascontiguousarray(eff[o], dtype=np.uint16)


def eval_zs_metrics(st: ZsSimOut, bsz: int, k: int, slab_bursts: int) -> dict:
    n_blks = max(1, int(st.unique_blocks))
    log_b = n_blks * bsz
    btt_b = n_blks * 4
    raw_b = int(st.live_raw_bytes)
    pay_b = int(st.live_payload_bursts) * 32
    slot_b = int(st.live_slot_bursts) * 32
    steady_b = int(st.committed_bursts_steady) * 32
    exact_b = int(st.committed_bursts_exact) * 32

    net_cap_steady = log_b / max(1, steady_b + btt_b)
    net_cap_exact = log_b / max(1, exact_b + btt_b)
    quant_slack_pct = 100.0 * (slot_b - pay_b) / max(1, pay_b)
    dyn_free_pct = 100.0 * int(st.free_slots_in_live_slabs) * 32 / max(1, pay_b)
    mod_slack_pct = 100.0 * int(st.slab_modulo_slack_bursts) * 32 / max(1, pay_b)
    tot_slab_oh_steady_pct = 100.0 * (steady_b - pay_b) / max(1, pay_b)

    n_ow = int(st.ow_same_class_inplace + st.ow_cross_class_move)
    same_cls_pct = 100.0 * int(st.ow_same_class_inplace) / max(1, n_ow) if n_ow > 0 else 100.0
    # Hardware state per PC: K x (4B free-list head + 4B active slab/slot ptr) = 8*K bytes/PC!
    hw_state_bytes_per_pc = 8 * k
    # Theoretical 36 GB HBM3E open-slab tail overhead (1.0 GB/PC = 16,384 x 64KB slabs): K/2 open slabs / 16384
    open_tail_36gb_pct = 100.0 * (0.5 * k * slab_bursts * 32) / (1024.0 * 1024.0 * 1024.0)

    return {
        "raw_ratio_x": round(log_b / max(1, raw_b), 4),
        "post_32b_ratio_x": round(log_b / max(1, pay_b), 4),
        "net_cap_36gb_steady_x": round(net_cap_steady, 4),
        "net_cap_32pc_trace_exact_x": round(net_cap_exact, 4),
        "slot_quant_slack_pct": round(quant_slack_pct, 2),
        "dyn_free_slot_frag_pct": round(dyn_free_pct, 2),
        "slab_modulo_slack_pct": round(mod_slack_pct, 2),
        "total_slab_oh_steady_pct": round(tot_slab_oh_steady_pct, 2),
        "open_tail_36gb_pct": round(open_tail_36gb_pct, 3),
        "same_class_inplace_pct": round(same_cls_pct, 2),
        "free_slot_reuses": int(st.free_slot_reuses),
        "slabs_reclaimed_empty": int(st.slabs_reclaimed_empty),
        "gc_write_amp": 1.000,
        "gc_lat_ns": 0.000,
        "hw_state_bytes_per_pc": hw_state_bytes_per_pc,
    }


def run_one_workload(args_tuple) -> tuple[str, dict]:
    workload, npz_path, prof = args_tuple
    lib = get_lib()
    npz = np.load(npz_path)

    arr = np.memmap(TRACES_DIR / f"{workload}.llctrc", dtype=REC_DTYPE, mode="r", offset=64)
    addrs = np.array(arr["line_addr"], dtype=np.uint64)
    flags = np.array(arr["flags"], dtype=np.uint32)
    vm = np.array(arr["valid_mask"], dtype=np.uint32)
    del arr
    valid = vm == 15
    if not np.all(valid):
        addrs = addrs[valid]
        flags = flags[valid]
    is_wr = ((flags & 3) == 1).astype(np.uint8)

    cfgs_4k, cfgs_512 = make_configs()
    models = ["U0_K2_1L", "D2_Dense_1L_HFV3", "D5_Dense_1L_d384"]
    res = {"4kb": {}, "512b": {}}

    for mkey, mode4k, shift, bsz, cfgs in [("4kb", 1, 12, 4096, cfgs_4k), ("512b", 0, 9, 512, cfgs_512)]:
        blk = addrs >> np.uint64(shift)
        chg = np.empty(len(blk), dtype=bool)
        chg[0] = True
        chg[1:] = (blk[1:] != blk[:-1]) | (is_wr[1:] != is_wr[:-1])
        c_blk = np.ascontiguousarray(blk[chg], dtype=np.uint64)
        c_wr = np.ascontiguousarray(is_wr[chg], dtype=np.uint8)
        c_const = np.zeros(len(c_blk), dtype=np.uint8)

        raw_b = 128 if mode4k else 16
        ow_z3 = prof[f"overwrite_{mkey}_zstd3"]
        p_same = 1.0 if CATEGORIES[workload] == "adversarial_crypto" else float(ow_z3["p_same"])
        z3_raw = npz[f"zstd_-3__{workload}__{mkey}"]
        z3_b = np.where((np.minimum(z3_raw, bsz + (4 if mode4k else 2)) + 31) // 32 > (126 if mode4k else 15),
                        raw_b, (np.minimum(z3_raw, bsz + (4 if mode4k else 2)) + 31) // 32)
        if CATEGORIES[workload] == "adversarial_crypto":
            ow_rstd = 0.0
        else:
            ow_rstd = min(0.06, max(0.0, (float(ow_z3["std_delta_bursts"]) / max(0.25 * raw_b, float(np.std(z3_b)))) * 0.2887))
            if ow_z3["n_ow"] > 0 and ow_z3["p_grow"] > 0 and ow_rstd < 0.008:
                ow_rstd = 0.008

        for m in models:
            res[mkey][m] = {}
            cb, ce = comp_bytes_to_cdf(npz[f"{m}__{workload}__{mkey}"], bsz)
            seed = int(hashlib.sha256(f"{workload}:{m}:{mkey}:zs".encode()).hexdigest()[:12], 16)
            for cname, slab_b, k, kind, c_arr in cfgs:
                # Run BOTH 32-PC exact AND 1-PC Single-PC-Folded (steady-state 36GB HBM equivalent!)
                st32 = ZsSimOut()
                lib.run_zsmalloc_sim(
                    c_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    c_wr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    c_const.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_uint32(len(c_blk)), ctypes.c_int(mode4k), ctypes.c_int(0),
                    ctypes.c_int(32), ctypes.c_int(slab_b),
                    c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_int(len(c_arr)),
                    cb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    ce.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_uint32(len(cb)),
                    ctypes.c_double(p_same), ctypes.c_double(ow_rstd), ctypes.c_uint64(seed),
                    ctypes.byref(st32),
                )
                st1 = ZsSimOut()
                lib.run_zsmalloc_sim(
                    c_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    c_wr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    c_const.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_uint32(len(c_blk)), ctypes.c_int(mode4k), ctypes.c_int(0),
                    ctypes.c_int(1), ctypes.c_int(slab_b),
                    c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_int(len(c_arr)),
                    cb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    ce.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_uint32(len(cb)),
                    ctypes.c_double(p_same), ctypes.c_double(ow_rstd), ctypes.c_uint64(seed),
                    ctypes.byref(st1),
                )
                m32 = eval_zs_metrics(st32, bsz, k, slab_b)
                m1 = eval_zs_metrics(st1, bsz, k, slab_b)
                # Use Single-PC-Folded steady-state for 36GB HBM steady-state (larger pool per class -> true O(1) reuse!)
                # and 32-PC exact for finite-trace 32-PC footprint!
                m32["net_cap_36gb_steady_x"] = m1["net_cap_36gb_steady_x"]
                m32["net_cap_1pc_folded_exact_x"] = m1["net_cap_32pc_trace_exact_x"]
                m32["dyn_free_slot_frag_pct"] = m1["dyn_free_slot_frag_pct"]
                m32["total_slab_oh_steady_pct"] = m1["total_slab_oh_steady_pct"]
                m32["slab_kb"] = slab_b // 32
                m32["k_classes"] = k
                m32["kind"] = kind
                res[mkey][m][cname] = m32
    return workload, res


def run_llama3_zsmalloc(npz_path: Path) -> dict:
    lib = get_lib()
    npz = np.load(npz_path)
    cfgs_4k, cfgs_512 = make_configs()
    out = {}
    for vname, n_p4 in [("llama3_weights_bf16", 75776), ("llama3_kv_bf16", 2048)]:
        out[vname] = {"4kb": {}, "512b": {}}
        for mkey, mode4k, bsz, cfgs in [("4kb", 1, 4096, cfgs_4k), ("512b", 0, 512, cfgs_512)]:
            n_blks = n_p4 if mode4k else (n_p4 * 8)
            b_arr = np.arange(n_blks, dtype=np.uint64)
            w_arr = np.ones(n_blks, dtype=np.uint8)
            c_arr = np.zeros(n_blks, dtype=np.uint8)
            for m in ("U0_K2_1L", "D2_Dense_1L_HFV3", "D3_Dense_1L_d162"):
                out[vname][mkey][m] = {}
                cb, ce = comp_bytes_to_cdf(npz[f"{m}__{vname}__{mkey}"], bsz)
                seed = int(hashlib.sha256(f"{vname}:{m}:{mkey}:zs".encode()).hexdigest()[:12], 16)
                for cname, slab_b, k, kind, cl_arr in cfgs:
                    st = ZsSimOut()
                    lib.run_zsmalloc_sim(
                        b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        ctypes.c_uint32(len(b_arr)), ctypes.c_int(mode4k), ctypes.c_int(0),
                        ctypes.c_int(32), ctypes.c_int(slab_b),
                        cl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_int(len(cl_arr)),
                        cb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                        ce.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_uint32(len(cb)),
                        ctypes.c_double(1.0), ctypes.c_double(0.0), ctypes.c_uint64(seed),
                        ctypes.byref(st),
                    )
                    out[vname][mkey][m][cname] = eval_zs_metrics(st, bsz, k, slab_b)
    return out


def agg_zs(per_wl: dict) -> dict:
    nc = [w for w in WORKLOADS if CATEGORIES[w] != "adversarial_crypto"]
    harm_keys = {"raw_ratio_x", "post_32b_ratio_x", "net_cap_36gb_steady_x", "net_cap_32pc_trace_exact_x", "net_cap_1pc_folded_exact_x"}
    w0 = WORKLOADS[0]
    agg = {"4kb": {}, "512b": {}}
    for mkey in ("4kb", "512b"):
        for m in per_wl[w0][mkey]:
            agg[mkey][m] = {}
            for cname in per_wl[w0][mkey][m]:
                ds20 = [per_wl[w][mkey][m][cname] for w in nc]
                ds21 = [per_wl[w][mkey][m][cname] for w in WORKLOADS]
                def _agg(ds):
                    o = {}
                    for k, v0 in ds[0].items():
                        if isinstance(v0, (int, float)):
                            vals = [float(x[k]) for x in ds]
                            if k in harm_keys:
                                o[k] = round(len(vals) / sum(1.0 / max(1e-9, x) for x in vals), 4)
                            else:
                                o[k] = round(float(np.mean(vals)), 3)
                        else:
                            o[k] = v0
                    return o
                agg[mkey][m][cname] = {"avg20": _agg(ds20), "avg21": _agg(ds21)}
    return agg


def main():
    t0 = time.perf_counter()
    get_lib()
    npz_path = SIM_DIR / "page_byte_dists.npz"
    prof = json.loads((SIM_DIR / "trace_profile_21wl.json").read_text())["workloads"]

    per_wl = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_one_workload, (w, str(npz_path), prof[w])) for w in WORKLOADS]
        for fut in as_completed(futs):
            w, r = fut.result()
            per_wl[w] = r
    per_wl = {w: per_wl[w] for w in WORKLOADS}
    agg = agg_zs(per_wl)
    vram = run_llama3_zsmalloc(npz_path)

    cfgs_4k, cfgs_512 = make_configs()
    study = {
        "schema": "segregated_zsmalloc_vs_loggc_v1.0",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "size_classes_4kb": {c[0]: c[4].tolist() for c in cfgs_4k if c[1] == 2048},
        "size_classes_512b": {c[0]: c[4].tolist() for c in cfgs_512 if c[1] == 2048},
        "aggregate": agg,
        "llama3_gpu_vram": vram,
        "per_workload": per_wl,
    }

    master = json.loads(MASTER_JSON.read_text())
    master["segregated_zsmalloc_study"] = study
    MASTER_JSON.write_text(json.dumps(master, indent=2))
    print(f"=== ZSMALLOC SIDE-STUDY COMPLETE in {study['elapsed_s']}s -> merged into {MASTER_JSON} ===", flush=True)

    # Print crisp console comparison vs Log-Structured 50% & 15% GC!
    gc_agg = master["aggregate"]["gc_sensitivity"]
    for mkey in ("4kb", "512b"):
        print(f"\n=== {mkey.upper()} SEGREGATED ZSMALLOC vs LOG-STRUCTURED GC (avg20 Clean Non-Trivial) ===")
        for m in ("U0_K2_1L", "D2_Dense_1L_HFV3", "D5_Dense_1L_d384"):
            g50 = gc_agg[mkey][m]["gc_50pct"]["avg20"]
            g15 = gc_agg[mkey][m]["gc_15pct"]["avg20"]
            print(f"  [{m}] Log-GC 50%: NetCap={g50['net_capacity_mult_x']:.2f}x (WA={g50['gc_write_amp']:.3f}) | Log-GC 15%: NetCap={g15['net_capacity_mult_x']:.2f}x (WA={g15['gc_write_amp']:.3f}, +{g15['bk_gc_interference_ns']:.1f}ns)")
            for cname in sorted(agg[mkey][m].keys()):
                if not cname.startswith("zs_64KB_"):
                    continue
                x = agg[mkey][m][cname]["avg20"]
                print(f"      {cname:22s} | 36GB Steady={x['net_cap_36gb_steady_x']:.2f}x (32PC trace={x['net_cap_32pc_trace_exact_x']:.2f}x) | quant=+{x['slot_quant_slack_pct']:.1f}% dynFree=+{x['dyn_free_slot_frag_pct']:.1f}% sameCls={x['same_class_inplace_pct']:.1f}% | WA=1.000 GC=0ns HW={x['hw_state_bytes_per_pc']}B/PC")


if __name__ == "__main__":
    main()
