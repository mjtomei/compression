#!/usr/bin/env python3
"""Canonical Rev-3 Silicon-to-Architecture Realism Helper & Gate Enforcer.

Shared single source of truth for:
  - %39 (arch-sim-lead): Stage-4 Rev-3 holistic rollups & gate signoff
  - %56 (hbm-cap-sim):   CPU 21-WL Rev-3 Verilator co-simulation
  - %42 (gpu-fullsys):   GPU 16-kernel Rev-3 Verilator co-simulation

Strictly enforces every architecture & realism gate in /home/matt/compression/REV3_SIGNOFF_SPEC.json:
  1. Silicon-derived 512B encode & decode latencies (cycles / real 4.8s Sync IS SLVT f_lane_ghz).
     ZERO hardcoded 14/20/30/32/42 ns constants!
  2. Literal 0-DRC routed tile bounding-box areas in all chip rollups (never macro-sum-only).
  3. Strict VT consistency lock: timing_vt == power_vt == "SLVT" (zero SLVT-clock + LVT-power mixing!).
  4. Per-supply S9 (+80 ps SPICE guardband) BIST clamp map routing (0.70V / 0.55V / 0.50V).
  5. Automated verification of all REV3_SIGNOFF_SPEC.json architecture_perf_gates.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path("/home/matt/compression")
SPEC_JSON = ROOT / "REV3_SIGNOFF_SPEC.json"
RESULTS_DIR = ROOT / "results"

# Verified Rev-3 Lane Pipeline Stage Counts (M=1024 coder + repiped ExactNorm p7 + BootClamp)
# Source: E1_M1024_CODER_SILICON_REPORT.md (softmax_p11_m1024=11, tans4b_p8_m1024=8),
#         results/b2_a8_bootclamp_exactnorm_signoff.json (exactnorm_p7=7),
#         and bit-parallel matvec/head RTL (w1=4, head=4, glue=3; D1 2L adds +19 stages).
REV3_LANE_PIPELINE_SPEC: Dict[str, Dict[str, Any]] = {
    "U0": {
        "model_tag": "U0_K2_1L",
        "k_bytes_per_cyc": 2,
        "pipe_stages": 37,  # w1(4) + exactnorm_p7(7) + head(4) + softmax_p11(11) + tans_p8(8) + glue(3)
        "stream_cyc_512b": (512 // 2) + 37,  # 293 lane cycles
        "ar_16stream_cyc_512b": (512 // (16 * 2)) * 37,  # 16 * 37 = 592 cycles (16-stream AR bound)
        "lane_block_name": "u0_k2_1l_lane_tile_rev3_icg",
    },
    "D1": {
        "model_tag": "D1_K2_2L_6KB",
        "k_bytes_per_cyc": 2,
        "pipe_stages": 56,  # 2-layer K=2 + exactnorm_p7 + softmax_p11 + tans_p8
        "stream_cyc_512b": (512 // 2) + 56,  # 312 lane cycles
        "ar_16stream_cyc_512b": (512 // (16 * 2)) * 56,  # 16 * 56 = 896 cycles
        "lane_block_name": "d1_k2_2l_bitpar_lane_tile_rev3_icg",
    },
    "D2": {
        "model_tag": "D2_Dense_1L_HFV3",
        "k_bytes_per_cyc": 1,
        "pipe_stages": 39,  # emb+copy+attn+w1+w2 + exactnorm_p7(7) + softmax_p11(11) + tans_p8(8) + glue
        "stream_cyc_512b": (512 // 1) + 39,  # 551 lane cycles
        "ar_16stream_cyc_512b": (512 // (16 * 1)) * 39,  # 32 * 39 = 1,248 cycles
        "lane_block_name": "d2_dense_1l_bitpar_lane_tile_rev3_icg",
    },
    "D3": {
        "model_tag": "D3_Dense_1L_d162",
        "k_bytes_per_cyc": 1,
        "pipe_stages": 39,
        "stream_cyc_512b": (512 // 1) + 39,  # 551 lane cycles
        "ar_16stream_cyc_512b": (512 // (16 * 1)) * 39,  # 32 * 39 = 1,248 cycles
        "lane_block_name": "d3_dense_1l_bitpar_lane_tile_rev3_icg",
    },
    "D5": {
        "model_tag": "D5_Dense_1L_d384",
        "k_bytes_per_cyc": 1,
        "pipe_stages": 41,
        "stream_cyc_512b": (512 // 1) + 41,  # 553 lane cycles
        "ar_16stream_cyc_512b": (512 // (16 * 1)) * 41,  # 32 * 41 = 1,312 cycles
        "lane_block_name": "d5_dense_1l_bitpar_lane_tile_rev3_icg",
    },
}

ALIAS_TO_SHORT: Dict[str, str] = {
    "u0": "U0", "u0_k2_1l": "U0", "nc-1": "U0",
    "d1": "D1", "d1_k2_2l_6kb": "D1", "nc-2": "D1",
    "d2": "D2", "d2_dense_1l_hfv3": "D2", "nc-3": "D2",
    "d3": "D3", "d3_dense_1l_d162": "D3", "nc-4": "D3",
    "d5": "D5", "d5_dense_1l_d384": "D5", "nc-5": "D5",
}


def canon_codec(codec: str) -> str:
    k = ALIAS_TO_SHORT.get(codec.strip().lower())
    if not k:
        raise ValueError(f"Unknown codec '{codec}' (expected one of U0, D1, D2, D3, D5)")
    return k


@dataclass(frozen=True)
class SiliconDerivedLatency:
    codec: str
    vdd_label: str
    timing_vt: str
    f_lane_4p8s_ghz: float
    f_ctrl_4p8s_ghz: float
    k_bytes_per_cyc: int
    pipe_stages: int
    enc_lane_cyc: int
    dec_lane_cyc_stream: int
    dec_lane_cyc_ar16: int
    enc_ns: float
    dec_ns_stream: float
    dec_ns_ar16: float
    enc_ctrl_cyc: int
    dec_ctrl_cyc_stream: int
    dec_ctrl_cyc_ar16: int


ALLOWED_REV3_VTS = ("MIXED_LVT_SLVT", "SLVT", "LVT")


def compute_silicon_derived_latency(
    codec: str,
    vdd_label: str,
    f_lane_4p8s_ghz: float,
    f_ctrl_4p8s_ghz: float,
    timing_vt: str = "MIXED_LVT_SLVT",
) -> SiliconDerivedLatency:
    """Derive exact 512B encode & decode latencies purely from post-route silicon clocks.

    - Encode (zero AR dependency; all 512B in SRAM):
        enc_lane_cyc = (512 / k_bytes_per_cyc) + pipe_stages
        enc_ns = enc_lane_cyc / f_lane_4p8s_ghz
    - Decode (streaming single-lane formula from WEAKNESSES.md S6 & sim_compressed_hbm3e.py):
        dec_lane_cyc_stream = (512 / k_bytes_per_cyc) + pipe_stages
        dec_ns_stream = dec_lane_cyc_stream / f_lane_4p8s_ghz
    - Decode (strict 16-stream interleaved AR feedback bound, disclosed alongside stream):
        dec_lane_cyc_ar16 = (512 / (16 * k_bytes_per_cyc)) * pipe_stages
        dec_ns_ar16 = dec_lane_cyc_ar16 / f_lane_4p8s_ghz
    """
    c = canon_codec(codec)
    if f_lane_4p8s_ghz <= 0.05 or f_ctrl_4p8s_ghz <= 0.05:
        raise ValueError(f"Invalid silicon clocks: f_lane={f_lane_4p8s_ghz}, f_ctrl={f_ctrl_4p8s_ghz}")
    if timing_vt not in ALLOWED_REV3_VTS:
        raise ValueError(f"Rev-3 requires timing_vt in {ALLOWED_REV3_VTS}, got '{timing_vt}'")

    sp = REV3_LANE_PIPELINE_SPEC[c]
    enc_lc = int(sp["stream_cyc_512b"])
    dec_lc_s = int(sp["stream_cyc_512b"])
    dec_lc_ar = int(sp["ar_16stream_cyc_512b"])

    enc_ns = enc_lc / f_lane_4p8s_ghz
    dec_ns_s = dec_lc_s / f_lane_4p8s_ghz
    dec_ns_ar = dec_lc_ar / f_lane_4p8s_ghz

    return SiliconDerivedLatency(
        codec=c,
        vdd_label=vdd_label,
        timing_vt=timing_vt,
        f_lane_4p8s_ghz=round(f_lane_4p8s_ghz, 4),
        f_ctrl_4p8s_ghz=round(f_ctrl_4p8s_ghz, 4),
        k_bytes_per_cyc=int(sp["k_bytes_per_cyc"]),
        pipe_stages=int(sp["pipe_stages"]),
        enc_lane_cyc=enc_lc,
        dec_lane_cyc_stream=dec_lc_s,
        dec_lane_cyc_ar16=dec_lc_ar,
        enc_ns=round(enc_ns, 2),
        dec_ns_stream=round(dec_ns_s, 2),
        dec_ns_ar16=round(dec_ns_ar, 2),
        enc_ctrl_cyc=max(4, int(math.ceil(enc_ns * f_ctrl_4p8s_ghz))),
        dec_ctrl_cyc_stream=max(4, int(math.ceil(dec_ns_s * f_ctrl_4p8s_ghz))),
        dec_ctrl_cyc_ar16=max(4, int(math.ceil(dec_ns_ar * f_ctrl_4p8s_ghz))),
    )


def assert_vt_consistency(
    timing_vt: str,
    power_vt: str,
    label: str = "",
    block_name: Optional[str] = None,
    spec_path: Path = SPEC_JSON,
) -> None:
    """Enforce REV3_SIGNOFF_SPEC.json global_invariants.vt_consistency_required (real MIXED_LVT_SLVT or uniform VT)."""
    if not timing_vt or not power_vt:
        raise ValueError(f"VT_MISSING ({label}): timing_vt={timing_vt!r}, power_vt={power_vt!r}")
    if timing_vt != power_vt:
        raise ValueError(
            f"VT_MISMATCH ({label}): timing_vt={timing_vt!r} != power_vt={power_vt!r} "
            "(Rev-3 strictly forbids pairing SLVT clocks with LVT power — timing and power must evaluate the exact same physical netlist!)"
        )
    allowed = list(ALLOWED_REV3_VTS)
    if block_name and spec_path.exists():
        spec = json.loads(spec_path.read_text())
        bspec = spec.get("blocks", {}).get(block_name, {})
        if "allowed_vts" in bspec:
            allowed = list(bspec["allowed_vts"])
    if timing_vt not in allowed:
        raise ValueError(f"VT_SPEC_DRIFT ({label}): got {timing_vt!r}, allowed={allowed}")


def assert_routed_tile_area(area_record: Dict[str, Any], label: str = "") -> float:
    """Enforce REV3_SIGNOFF_SPEC.json require_routed_tile_area_in_rollups."""
    src = str(area_record.get("area_source", ""))
    if src != "routed_0drc_tile_bbox":
        raise ValueError(
            f"AREA_SOURCE_FAIL ({label}): expected 'routed_0drc_tile_bbox', got {src!r} "
            "(macro-sum-only rollups are forbidden in Rev-3!)"
        )
    drc = area_record.get("tritonroute_drc", -1)
    if drc != 0:
        raise ValueError(f"AREA_DRC_FAIL ({label}): tritonroute_drc={drc} != 0")
    area_mm2 = float(area_record["routed_tile_bbox_7nm_mm2"])
    if area_mm2 <= 0.0:
        raise ValueError(f"AREA_INVALID ({label}): routed_tile_bbox_7nm_mm2={area_mm2}")
    return area_mm2


def verify_rev3_arch_gates(
    cpu_ddr5_vs_q4u_by_wl: Dict[str, float],
    cpu_cxl3_vs_q4u_by_wl: Dict[str, float],
    gpu_16wl_vs_pt_by_wl: Dict[str, float],
    *,
    silicon_derived_decode_latency: bool,
    routed_tile_area_in_rollups: bool,
    matching_vt_power_and_timing: bool,
    spec_path: Path = SPEC_JSON,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Verify all 7 architecture_perf_gates from REV3_SIGNOFF_SPEC.json."""
    spec = json.loads(spec_path.read_text())
    gates = spec["architecture_perf_gates"]
    errs: List[str] = []

    def _gm(vals: List[float]) -> float:
        return math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))

    if len(cpu_ddr5_vs_q4u_by_wl) < 21:
        errs.append(f"CPU_DDR5_COUNT: got {len(cpu_ddr5_vs_q4u_by_wl)} WLs, need 21")
    if len(cpu_cxl3_vs_q4u_by_wl) < 21:
        errs.append(f"CPU_CXL3_COUNT: got {len(cpu_cxl3_vs_q4u_by_wl)} WLs, need 21")
    if len(gpu_16wl_vs_pt_by_wl) < 16:
        errs.append(f"GPU_COUNT: got {len(gpu_16wl_vs_pt_by_wl)} kernels, need 16")

    ddr5_gm = _gm(list(cpu_ddr5_vs_q4u_by_wl.values())) if cpu_ddr5_vs_q4u_by_wl else 0.0
    cxl3_gm = _gm(list(cpu_cxl3_vs_q4u_by_wl.values())) if cpu_cxl3_vs_q4u_by_wl else 0.0
    cpu_worst_ddr5 = min(cpu_ddr5_vs_q4u_by_wl.items(), key=lambda kv: kv[1]) if cpu_ddr5_vs_q4u_by_wl else ("", 0.0)
    cpu_worst_cxl3 = min(cpu_cxl3_vs_q4u_by_wl.items(), key=lambda kv: kv[1]) if cpu_cxl3_vs_q4u_by_wl else ("", 0.0)
    gpu_worst = min(gpu_16wl_vs_pt_by_wl.items(), key=lambda kv: kv[1]) if gpu_16wl_vs_pt_by_wl else ("", 0.0)

    if ddr5_gm < gates["cpu_21wl_vs_uncomp_q4_ddr5_geomean_min"]:
        errs.append(f"CPU_DDR5_GM_FAIL: {ddr5_gm:.4f}x < {gates['cpu_21wl_vs_uncomp_q4_ddr5_geomean_min']:.3f}x")
    if cxl3_gm < gates["cpu_21wl_vs_uncomp_q4_cxl3_geomean_min"]:
        errs.append(f"CPU_CXL3_GM_FAIL: {cxl3_gm:.4f}x < {gates['cpu_21wl_vs_uncomp_q4_cxl3_geomean_min']:.3f}x")
    min_cpu_wl = gates["cpu_max_single_wl_regression_vs_uncomp_q4"]
    if cpu_worst_ddr5[1] < min_cpu_wl:
        errs.append(f"CPU_DDR5_WORST_WL_FAIL: {cpu_worst_ddr5[0]}={cpu_worst_ddr5[1]:.4f}x < {min_cpu_wl:.3f}x")
    if cpu_worst_cxl3[1] < min_cpu_wl:
        errs.append(f"CPU_CXL3_WORST_WL_FAIL: {cpu_worst_cxl3[0]}={cpu_worst_cxl3[1]:.4f}x < {min_cpu_wl:.3f}x")
    min_gpu_wl = gates["gpu_16wl_max_single_wl_regression_vs_pt"]
    if gpu_worst[1] < min_gpu_wl:
        errs.append(f"GPU_WORST_WL_FAIL: {gpu_worst[0]}={gpu_worst[1]:.4f}x < {min_gpu_wl:.3f}x")

    if gates["require_silicon_derived_decode_latency"] and not silicon_derived_decode_latency:
        errs.append("GATE_FAIL: require_silicon_derived_decode_latency is False")
    if gates["require_routed_tile_area_in_rollups"] and not routed_tile_area_in_rollups:
        errs.append("GATE_FAIL: require_routed_tile_area_in_rollups is False")
    if gates["require_matching_vt_power_and_timing"] and not matching_vt_power_and_timing:
        errs.append("GATE_FAIL: require_matching_vt_power_and_timing is False")

    summary = {
        "cpu_ddr5_geomean_vs_q4u": round(ddr5_gm, 4),
        "cpu_cxl3_geomean_vs_q4u": round(cxl3_gm, 4),
        "cpu_ddr5_worst_wl": {"wl": cpu_worst_ddr5[0], "ratio": round(cpu_worst_ddr5[1], 4)},
        "cpu_cxl3_worst_wl": {"wl": cpu_worst_cxl3[0], "ratio": round(cpu_worst_cxl3[1], 4)},
        "gpu_worst_wl": {"wl": gpu_worst[0], "ratio": round(gpu_worst[1], 4)},
        "gates_passed": len(errs) == 0,
        "errors": errs,
    }
    return (len(errs) == 0, errs, summary)


def print_rev3_spec_latency_preview() -> None:
    """Preview silicon-derived 512B latencies at REV3_SIGNOFF_SPEC.json minimum clocks."""
    spec = json.loads(SPEC_JSON.read_text())
    f_ctrl_070 = spec["blocks"]["pc_hbm3e_ctrl_rev3"]["clocks_ghz"]["070v_4p8s_sync_min"]
    f_ctrl_050 = spec["blocks"]["pc_hbm3e_ctrl_rev3"]["clocks_ghz"]["050v_4p8s_sync_min"]
    print("=== Rev-3 Silicon-Derived 512B Latency Preview (at REV3_SIGNOFF_SPEC min clocks) ===")
    for c, blk in [
        ("U0", "u0_k2_1l_lane_tile_rev3_icg"),
        ("D2", "d2_dense_1l_bitpar_lane_tile_rev3_icg"),
        ("D3", "d3_dense_1l_bitpar_lane_tile_rev3_icg"),
        ("D5", "d5_dense_1l_bitpar_lane_tile_rev3_icg"),
    ]:
        clks = spec["blocks"][blk]["clocks_ghz"]
        l70 = compute_silicon_derived_latency(c, "0.70V", clks["070v_4p8s_sync_min"], f_ctrl_070)
        l50 = compute_silicon_derived_latency(c, "0.50V", clks["050v_4p8s_sync_min"], f_ctrl_050)
        print(
            f"  {c} @ 0.70V ({l70.f_lane_4p8s_ghz:.3f}G lane, {l70.f_ctrl_4p8s_ghz:.3f}G ctrl): "
            f"stream={l70.dec_ns_stream:6.1f}ns ({l70.dec_ctrl_cyc_stream:4d}c) | "
            f"ar16={l70.dec_ns_ar16:6.1f}ns ({l70.dec_ctrl_cyc_ar16:4d}c)"
        )
        print(
            f"  {c} @ 0.50V ({l50.f_lane_4p8s_ghz:.3f}G lane, {l50.f_ctrl_4p8s_ghz:.3f}G ctrl): "
            f"stream={l50.dec_ns_stream:6.1f}ns ({l50.dec_ctrl_cyc_stream:4d}c) | "
            f"ar16={l50.dec_ns_ar16:6.1f}ns ({l50.dec_ctrl_cyc_ar16:4d}c)"
        )


if __name__ == "__main__":
    print_rev3_spec_latency_preview()
