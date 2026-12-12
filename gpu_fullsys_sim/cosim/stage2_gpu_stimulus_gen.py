#!/usr/bin/env python3
"""stage2_gpu_stimulus_gen.py — Real 256-bit GPU Data-Beat Loader &
Stage-2 Pin-Level Event Stimulus Window Generator (POST_SIGNOFF_COSIM_SPEC.md).

Generates 1,000-2,000-cycle consecutive pin-level stimulus windows driving
pc_hbm3e_ctrl_cap_bw / pc_hbm3e_nway_glue_n2 with 100% REAL 256-bit GPU
page beats loaded from /home/matt/compression/data/hbm_real_gpu_pages/*_test_4kb.bin:
  1. gpu_gemv_bf16      — Peak streaming BF16 weight reads + periodic MTC misses
  2. gpu_sdpa_kv        — Mixed BF16 KV-cache reads + append/overwrite writes
  3. gpu_adamw          — Read-modify-write FP32 AdamW moments (zsmalloc reuse)
  4. gpu_spmv           — Sparse CSR gathers with long idle/stall gaps (leakage/ICG)
  5. mode00_passthrough — Dynamic mode transitions (4KB -> 512B -> PT & global kill-switch)

Optionally ingests real Accel-Sim Stage-1 event logs (--accelsim-trace-dir)
captured via HBM_COSIM_TRACE_OUT so cycle-by-cycle inter-arrival timestamps
and idle gaps match real SM90 GPU warp execution.

Memory-safe: streams < 10 MB RAM, single-threaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path("/home/matt/compression")
GPU_PAGES_DIR = ROOT / "data" / "hbm_real_gpu_pages"
DEFAULT_OUT_DIR = ROOT / "gpu_fullsys_sim" / "cosim" / "stage2_windows"


@dataclass
class PhaseSpec:
    name: str
    bin_file: str
    alt_bin_file: str | None
    window_cycles: int
    description: str
    default_mode: int       # 0=PT, 1=512B, 2=4KB
    target_wr_frac: float
    burst_len_beats: int    # write beats supplied per write txn (1..16)
    avg_idle_gap: int
    max_idle_gap: int
    working_set_pages: int  # >256 triggers real 4-way 64-set MTC conflict misses!


PHASE_SPECS: list[PhaseSpec] = [
    PhaseSpec(
        name="gpu_gemv_bf16",
        bin_file="gpu_llm_bf16_weights_test_4kb.bin",
        alt_bin_file=None,
        window_cycles=1500,
        description="GPU peak streaming LLM decode GEMV BF16 weights (reads + MTC cold/conflict misses + short warp-stall bubbles)",
        default_mode=2,
        target_wr_frac=0.05,
        burst_len_beats=4,
        avg_idle_gap=3,
        max_idle_gap=14,
        working_set_pages=384,  # exceeds 256-entry 4-way MTC -> real MTC misses!
    ),
    PhaseSpec(
        name="gpu_sdpa_kv",
        bin_file="gpu_llm_bf16_kvcache_test_4kb.bin",
        alt_bin_file=None,
        window_cycles=1500,
        description="GPU SDPA decode BF16 KV-cache (streaming reads + new-token KV writes + same/cross-class zsmalloc updates)",
        default_mode=2,
        target_wr_frac=0.25,
        burst_len_beats=4,
        avg_idle_gap=4,
        max_idle_gap=18,
        working_set_pages=320,
    ),
    PhaseSpec(
        name="gpu_adamw",
        bin_file="gpu_train_adamw_moments_test_4kb.bin",
        alt_bin_file="gpu_train_fp32_master_wt_test_4kb.bin",
        window_cycles=1600,
        description="GPU AdamW optimizer step FP32 read-modify-write (heavy 50/50 R/W stressing K=32 zsmalloc in-place & cross-class reuse)",
        default_mode=2,
        target_wr_frac=0.50,
        burst_len_beats=4,
        avg_idle_gap=4,
        max_idle_gap=20,
        working_set_pages=192,  # repeated overwrites of same pages -> in-place & cross-class!
    ),
    PhaseSpec(
        name="gpu_spmv",
        bin_file="gpu_hpc_spmv_csr_test_4kb.bin",
        alt_bin_file=None,
        window_cycles=1800,
        description="GPU sparse CSR SpMV gathers (irregular addresses, high MTC miss rate, long 16-64c idle bubbles exposing clock-tree & SLVT leakage)",
        default_mode=1,  # 512B low-latency mode for sparse gathers + occasional 4KB
        target_wr_frac=0.10,
        burst_len_beats=2,
        avg_idle_gap=22,
        max_idle_gap=64,
        working_set_pages=512,
    ),
    PhaseSpec(
        name="mode00_passthrough",
        bin_file="gpu_llm_bf16_weights_test_4kb.bin",
        alt_bin_file="gpu_adversarial_rng_curand_test_4kb.bin",
        window_cycles=1500,
        description="Consumer Pass-Through (mode=2'b00) + dynamic AXI USER transitions (4KB->512B->PT->4KB) + global cfg_passthrough_all kill-switch (codec_clk_en=0 audit)",
        default_mode=0,
        target_wr_frac=0.35,
        burst_len_beats=4,
        avg_idle_gap=6,
        max_idle_gap=32,
        working_set_pages=128,
    ),
]


class RealGpuBeatLoader:
    """Memory-safe 256-bit (32B) real GPU page beat loader from *_test_4kb.bin."""

    def __init__(self, primary_path: Path, alt_path: Path | None = None) -> None:
        if not primary_path.exists():
            raise FileNotFoundError(f"Missing real GPU page binary: {primary_path}")
        self.primary_path = primary_path
        self.alt_path = alt_path if (alt_path and alt_path.exists()) else None
        self.primary = primary_path.read_bytes()
        self.alt = self.alt_path.read_bytes() if self.alt_path else b""
        self.n_pages_primary = len(self.primary) // 4096
        self.n_pages_alt = len(self.alt) // 4096
        if self.n_pages_primary == 0:
            raise ValueError(f"Empty 4KB page binary: {primary_path}")

    def get_beat_256b(self, page_idx: int, beat_in_page: int, use_alt: bool = False) -> tuple[bytes, str]:
        """Return exact 32-byte (256-bit) real GPU beat and 8-char SHA256 prefix of its 4KB page."""
        buf = self.alt if (use_alt and self.n_pages_alt > 0) else self.primary
        n_pages = self.n_pages_alt if (use_alt and self.n_pages_alt > 0) else self.n_pages_primary
        p = page_idx % n_pages
        b = beat_in_page % 128  # 128 x 32B = 4096B
        page_off = p * 4096
        beat_off = page_off + b * 32
        beat = buf[beat_off : beat_off + 32]
        page_sha = hashlib.sha256(buf[page_off : page_off + 4096]).hexdigest()[:12]
        return beat, page_sha


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def pack_320b_hex(
    cyc_delta: int,
    cfg_pt_all: int,
    req_v: int,
    req_wr: int,
    blk_addr: int,
    user_ovr: int,
    user_mode: int,
    pt_bursts: int,
    wdata_v: int,
    rdata_rdy: int,
    wdata_32b: bytes,
) -> str:
    """Pack pin stimulus row into exact 320-bit (80 hex char) Verilog $readmemh word.

    Bit layout (MSB -> LSB):
      [319:304] cyc_delta            (16b)
      [303]     cfg_passthrough_all  (1b)
      [302]     host_req_valid       (1b)
      [301]     host_req_wr          (1b)
      [300:280] host_req_blk_addr    (21b)
      [279]     host_req_user_ovr    (1b)
      [278:277] host_req_user_mode   (2b)
      [276:269] host_req_pt_bursts   (8b)
      [268]     host_wdata_valid     (1b)
      [267]     host_rdata_ready     (1b)
      [266:256] reserved             (11b = 0)
      [255:0]   host_wdata           (256b, big-endian byte[31]..byte[0] -> hex)
    """
    ctrl_64 = (
        ((cyc_delta & 0xFFFF) << 48)
        | ((cfg_pt_all & 1) << 47)
        | ((req_v & 1) << 46)
        | ((req_wr & 1) << 45)
        | ((blk_addr & 0x1FFFFF) << 24)
        | ((user_ovr & 1) << 23)
        | ((user_mode & 0x3) << 21)
        | ((pt_bursts & 0xFF) << 13)
        | ((wdata_v & 1) << 12)
        | ((rdata_rdy & 1) << 11)
    )
    return f"{ctrl_64:016x}{wdata_32b.hex()}"


def load_accelsim_events(trace_path: Path) -> list[dict[str, Any]]:
    if not trace_path.exists():
        return []
    events: list[dict[str, Any]] = []
    with trace_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def generate_phase_window(
    spec: PhaseSpec,
    out_dir: Path,
    accelsim_events: list[dict[str, Any]] | None = None,
    seed_base: int = 20261206,
) -> dict[str, Any]:
    loader = RealGpuBeatLoader(
        GPU_PAGES_DIR / spec.bin_file,
        (GPU_PAGES_DIR / spec.alt_bin_file) if spec.alt_bin_file else None,
    )
    phase_dir = out_dir / spec.name
    phase_dir.mkdir(parents=True, exist_ok=True)

    # Track 4-way 64-set MTC model to tag expected cold/conflict MTC misses in metadata
    mtc_sets: list[list[int]] = [[] for _ in range(64)]

    def touch_mtc(page_id: int) -> bool:
        s = page_id & 63
        tag = page_id >> 6
        ways = mtc_sets[s]
        if tag in ways:
            ways.remove(tag)
            ways.append(tag)
            return True
        if len(ways) >= 4:
            ways.pop(0)
        ways.append(tag)
        return False

    # Build event schedule: either directly from Accel-Sim JSONL events or calibrated phase generator
    scheduled_txns: dict[int, dict[str, Any]] = {}
    used_accelsim = False
    rng_state = splitmix64(seed_base ^ int.from_bytes(spec.name.encode()[:8], "little", signed=False))

    if accelsim_events and len(accelsim_events) >= 16:
        used_accelsim = True
        base_sm_cyc = accelsim_events[0]["sm_cyc"]
        # Scale SM cycles (1.98 GHz) -> controller cycles (1.20 GHz)
        scale = 1.20 / 1.98
        last_cyc = 4
        for ev in accelsim_events:
            c = 4 + int(round((ev["sm_cyc"] - base_sm_cyc) * scale))
            if c <= last_cyc:
                c = last_cyc + 1
            if c >= spec.window_cycles - 24:
                break
            scheduled_txns[c] = {
                "wr": int(ev["wr"]),
                "blk_addr": int(ev["blk_512b"]) & 0x1FFFFF,
                "pt_bursts": max(1, min(128, (int(ev["nbytes"]) + 31) // 32)),
                "user_ovr": 0,
                "user_mode": spec.default_mode,
                "cfg_pt_all": 1 if spec.name == "mode00_passthrough" else 0,
                "use_alt": False,
                "tag": "accelsim_real",
            }
            last_cyc = c
    else:
        cyc = 8  # allow 8 post-reset idle cycles
        seq = 0
        while cyc < spec.window_cycles - 24:
            rng_state = splitmix64(rng_state + seq + 1)
            u_wr = ((rng_state >> 16) & 0xFFFF) / 65536.0
            u_gap = ((rng_state >> 32) & 0xFFFF) / 65536.0
            u_pg = (rng_state >> 48) & 0xFFFF

            cfg_pt_all = 0
            user_ovr = 0
            user_mode = spec.default_mode
            use_alt = False
            tag = "steady"

            if spec.name == "gpu_gemv_bf16":
                # Sequential streaming weight pages + periodic distant weight tile causing MTC miss
                if (seq % 11) == 0:
                    page_id = 512 + (seq * 7) % spec.working_set_pages
                    tag = "mtc_miss_tile_jump"
                else:
                    page_id = (seq // 2) % spec.working_set_pages
                blk_addr = (page_id << 3) | (seq & 7)
                wr = 1 if u_wr < spec.target_wr_frac else 0
                pt_bursts = 4
            elif spec.name == "gpu_sdpa_kv":
                # Streaming KV reads + periodic KV write appends & overwrites
                wr = 1 if u_wr < spec.target_wr_frac else 0
                if wr:
                    page_id = (seq // 3) % 64  # hot KV tail pages (reuse/overwrite!)
                    tag = "kv_append_wr"
                else:
                    page_id = (seq * 3) % spec.working_set_pages
                    tag = "kv_stream_rd"
                blk_addr = (page_id << 3) | (seq & 7)
                pt_bursts = 4
            elif spec.name == "gpu_adamw":
                # Read-modify-write pairs on same page -> exercises zsmalloc same-class & cross-class
                pair_id = seq // 2
                page_id = pair_id % spec.working_set_pages
                wr = 1 if (seq & 1) == 1 else 0
                use_alt = (pair_id % 5) == 0  # cross-class data shift every 5th page!
                tag = "adamw_rmw_wr" if wr else "adamw_rmw_rd"
                blk_addr = (page_id << 3) | ((pair_id * 3) & 7)
                pt_bursts = 4
            elif spec.name == "gpu_spmv":
                # Sparse indirect page indices -> high MTC miss rate + occasional 4KB fallback
                page_id = (u_pg * 13 + seq * 29) % spec.working_set_pages
                blk_addr = (page_id << 3) | (u_pg & 7)
                wr = 1 if u_wr < spec.target_wr_frac else 0
                if (seq % 16) == 0:
                    user_ovr = 1
                    user_mode = 2  # brief 4KB region burst
                    tag = "spmv_4kb_ovr"
                else:
                    user_ovr = 1
                    user_mode = 1  # 512B low-latency sparse gather
                    tag = "spmv_sparse_512b"
                pt_bursts = 2
            else:
                # mode00_passthrough: 5 explicit sub-windows proving mode transitions & codec_clk_en=0
                page_id = seq % spec.working_set_pages
                blk_addr = (page_id << 3) | (seq & 7)
                wr = 1 if u_wr < spec.target_wr_frac else 0
                pt_bursts = 4
                if cyc < 300:
                    # Sub-phase A: pure mode=2'b00 Pass-Through (codec_clk_en MUST be 0!)
                    user_ovr = 1
                    user_mode = 0
                    tag = "pt_pure_mode00"
                elif cyc < 600:
                    # Sub-phase B: transition to 4KB compressed (codec_clk_en wakes up!)
                    user_ovr = 1
                    user_mode = 2
                    tag = "trans_to_4kb"
                elif cyc < 850:
                    # Sub-phase C: transition to 512B compressed
                    user_ovr = 1
                    user_mode = 1
                    tag = "trans_to_512b"
                elif cyc < 1200:
                    # Sub-phase D: global cfg_passthrough_all=1 kill-switch overrides mode=2'b10!
                    cfg_pt_all = 1
                    user_ovr = 1
                    user_mode = 2
                    use_alt = True  # incompressible RNG payload safely bypassed!
                    tag = "global_pt_killswitch"
                else:
                    # Sub-phase E: return to pure mode=2'b00 Pass-Through
                    user_ovr = 1
                    user_mode = 0
                    tag = "pt_return_mode00"

            scheduled_txns[cyc] = {
                "wr": wr,
                "blk_addr": blk_addr & 0x1FFFFF,
                "pt_bursts": pt_bursts,
                "user_ovr": user_ovr,
                "user_mode": user_mode,
                "cfg_pt_all": cfg_pt_all,
                "use_alt": use_alt,
                "tag": tag,
            }

            # Realistic idle/stall gap (longer bubbles for SpMV and periodic warp sync stalls)
            if spec.name == "gpu_spmv":
                gap = 6 + int(u_gap * (spec.max_idle_gap - 6))
                if (seq % 7) == 0:
                    gap = spec.max_idle_gap  # explicit long idle bubble for leakage/ICG audit
            elif (seq % 19) == 0:
                gap = spec.max_idle_gap  # periodic barrier / warp-sync idle gap
            else:
                gap = 1 + int(u_gap * (2 * spec.avg_idle_gap))
            if wr:
                gap = max(gap, spec.burst_len_beats + 1)
            cyc += gap
            seq += 1

    # Materialize consecutive cycle-by-cycle pin stimulus (0 .. window_cycles-1)
    jsonl_path = phase_dir / "pin_stimulus.jsonl"
    hex_path = phase_dir / "pin_stimulus.hex"
    csv_path = phase_dir / "pin_stimulus.csv"

    stats = {
        "phase": spec.name,
        "description": spec.description,
        "source_bin": str(GPU_PAGES_DIR / spec.bin_file),
        "alt_bin": str(GPU_PAGES_DIR / spec.alt_bin_file) if spec.alt_bin_file else None,
        "timing_source": "accelsim_real_trace" if used_accelsim else "calibrated_gpu_phase_model",
        "window_cycles": spec.window_cycles,
        "total_reqs": 0,
        "read_reqs": 0,
        "write_reqs": 0,
        "wdata_beats": 0,
        "idle_cycles": 0,
        "expected_mtc_hits": 0,
        "expected_mtc_misses": 0,
        "mode_transitions": 0,
        "passthrough_cycles": 0,
        "unique_4kb_pages": 0,
    }
    seen_pages: set[int] = set()
    page_sha_samples: dict[str, str] = {}
    prev_eff_mode: int | None = None
    wbeats_rem = 0
    wbeat_page = 0
    wbeat_idx = 0
    wbeat_alt = False
    active_cfg_pt_all = 1 if (spec.name == "mode00_passthrough" and False) else 0
    zero_beat = bytes(32)

    with jsonl_path.open("w") as fj, hex_path.open("w") as fh, csv_path.open("w") as fc:
        fc.write("cyc,cfg_pt_all,req_v,req_wr,blk_addr,user_ovr,user_mode,pt_bursts,wdata_v,rdata_rdy,wdata_256b_hex\n")
        for cyc in range(spec.window_cycles):
            txn = scheduled_txns.get(cyc)
            req_v = 1 if txn is not None else 0
            req_wr = txn["wr"] if txn else 0
            blk_addr = txn["blk_addr"] if txn else 0
            user_ovr = txn["user_ovr"] if txn else 0
            user_mode = txn["user_mode"] if txn else spec.default_mode
            pt_bursts = txn["pt_bursts"] if txn else 0
            if txn:
                active_cfg_pt_all = txn["cfg_pt_all"]
            elif spec.name == "mode00_passthrough":
                active_cfg_pt_all = 1 if (850 <= cyc < 1200) else 0

            # Periodic host_rdata_ready backpressure (1 cycle every 64 cycles in non-PT)
            rdata_rdy = 0 if (cyc > 20 and (cyc % 64) == 63) else 1

            wdata_v = 0
            wdata_bytes = zero_beat
            page_sha = ""
            mtc_evt = "idle"
            tag = txn["tag"] if txn else "idle_bubble"

            if txn:
                page_id = blk_addr >> 3
                seen_pages.add(page_id)
                eff_mode = 0 if active_cfg_pt_all else (user_mode if user_ovr else spec.default_mode)
                if prev_eff_mode is not None and eff_mode != prev_eff_mode:
                    stats["mode_transitions"] += 1
                prev_eff_mode = eff_mode

                stats["total_reqs"] += 1
                if req_wr:
                    stats["write_reqs"] += 1
                    wbeats_rem = spec.burst_len_beats
                    wbeat_page = page_id
                    wbeat_idx = (blk_addr & 7) * 16
                    wbeat_alt = bool(txn["use_alt"])
                else:
                    stats["read_reqs"] += 1
                    # Also record real beat sha for read reference verification
                    _, page_sha = loader.get_beat_256b(page_id, (blk_addr & 7) * 16, bool(txn["use_alt"]))

                if eff_mode == 0:
                    mtc_evt = "bypass_pt"
                else:
                    hit = touch_mtc(page_id)
                    if hit:
                        stats["expected_mtc_hits"] += 1
                        mtc_evt = "hit"
                    else:
                        stats["expected_mtc_misses"] += 1
                        mtc_evt = "miss"

            if wbeats_rem > 0:
                wdata_v = 1
                wdata_bytes, page_sha = loader.get_beat_256b(wbeat_page, wbeat_idx, wbeat_alt)
                if len(page_sha_samples) < 16:
                    page_sha_samples[f"page_{wbeat_page}"] = page_sha
                wbeat_idx += 1
                wbeats_rem -= 1
                stats["wdata_beats"] += 1

            if req_v == 0 and wdata_v == 0:
                stats["idle_cycles"] += 1

            eff_now = 0 if active_cfg_pt_all else (user_mode if (req_v and user_ovr) else (prev_eff_mode if prev_eff_mode is not None else spec.default_mode))
            if eff_now == 0:
                stats["passthrough_cycles"] += 1

            whex = wdata_bytes.hex()
            rec = {
                "cyc": cyc,
                "cfg_passthrough_all": active_cfg_pt_all,
                "host_req_valid": req_v,
                "host_req_wr": req_wr,
                "host_req_blk_addr": blk_addr,
                "host_req_user_ovr": user_ovr,
                "host_req_user_mode": user_mode,
                "host_req_pt_bursts": pt_bursts,
                "host_wdata_valid": wdata_v,
                "host_rdata_ready": rdata_rdy,
                "host_wdata_hex": whex,
                "expected_mtc": mtc_evt,
                "tag": tag,
                "page_sha256_12": page_sha,
            }
            fj.write(json.dumps(rec) + "\n")
            fh.write(
                pack_320b_hex(
                    1, active_cfg_pt_all, req_v, req_wr, blk_addr, user_ovr,
                    user_mode, pt_bursts, wdata_v, rdata_rdy, wdata_bytes
                )
                + "\n"
            )
            fc.write(
                f"{cyc},{active_cfg_pt_all},{req_v},{req_wr},0x{blk_addr:06x},"
                f"{user_ovr},{user_mode},{pt_bursts},{wdata_v},{rdata_rdy},{whex}\n"
            )

    stats["unique_4kb_pages"] = len(seen_pages)
    stats["idle_cycle_pct"] = round(100.0 * stats["idle_cycles"] / max(1, spec.window_cycles), 2)
    mtc_tot = stats["expected_mtc_hits"] + stats["expected_mtc_misses"]
    stats["expected_mtc_hit_pct"] = round(100.0 * stats["expected_mtc_hits"] / mtc_tot, 2) if mtc_tot else 0.0
    stats["sample_page_sha256_12"] = page_sha_samples
    stats["files"] = {
        "jsonl": str(jsonl_path),
        "hex_320b_readmemh": str(hex_path),
        "csv": str(csv_path),
    }
    (phase_dir / "meta.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 Real 256-bit GPU Pin-Level Stimulus Generator")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--accelsim-trace-dir",
        type=Path,
        default=None,
        help="Optional dir containing <phase>_events.jsonl from HBM_COSIM_TRACE_OUT",
    )
    ap.add_argument("--phases", nargs="*", default=[p.name for p in PHASE_SPECS])
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema_version": "stage2_pin_stimulus_v1",
        "hex_word_bits": 320,
        "hex_bit_layout": {
            "319:304": "cyc_delta (16b)",
            "303": "cfg_passthrough_all (1b)",
            "302": "host_req_valid (1b)",
            "301": "host_req_wr (1b)",
            "300:280": "host_req_blk_addr (21b)",
            "279": "host_req_user_ovr (1b)",
            "278:277": "host_req_user_mode (2b: 00=PT,01=512B,10=4KB)",
            "276:269": "host_req_pt_bursts (8b)",
            "268": "host_wdata_valid (1b)",
            "267": "host_rdata_ready (1b)",
            "266:256": "reserved (11b)",
            "255:0": "host_wdata (256b real GPU page beat)",
        },
        "phases": {},
    }

    for spec in PHASE_SPECS:
        if spec.name not in args.phases:
            continue
        ev = None
        if args.accelsim_trace_dir:
            ev = load_accelsim_events(args.accelsim_trace_dir / f"{spec.name}_events.jsonl")
        st = generate_phase_window(spec, args.out_dir, accelsim_events=ev)
        summary["phases"][spec.name] = st
        print(
            f"[Stage-2] {spec.name:18s} cyc={st['window_cycles']:4d} "
            f"reqs={st['total_reqs']:3d} (R={st['read_reqs']:3d}/W={st['write_reqs']:3d}) "
            f"wbeats={st['wdata_beats']:3d} idle={st['idle_cycle_pct']:5.1f}% "
            f"mtc_hit={st['expected_mtc_hit_pct']:5.1f}% trans={st['mode_transitions']} "
            f"src={st['timing_source']}"
        )

    manifest_path = args.out_dir / "stage2_windows_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[Stage-2] Wrote manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
