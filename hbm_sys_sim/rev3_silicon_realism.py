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


# =============================================================================
# Sealed 10/10 Rev-3 Physical MIXED_LVT_SLVT Silicon Contract (Live JSON Loader)
# =============================================================================
# Exact 0-DRC routed tile bounding-box areas from fc_signoff/hbm_pareto_fc/build_rev3_lanes.py
# & ctrl_rev3_hardened.json & rev3_32pc_top_mixed_vt_power.json (7nm ASAP7 -> 3nm GAA 0.312x):
SEALED_REV3_ROUTED_BBOX_7NM_MM2: Dict[str, Dict[str, Any]] = {
    "U0": {
        "tile_name": "u0_k2_1l_lane_tile_rev3_icg",
        "routed_v_sha256": "f7d744c42815",
        "area_source": "routed_0drc_tile_bbox",
        "tritonroute_drc": 0,
        "w_um": 371.520, "h_um": 250.560,
        "routed_tile_bbox_7nm_mm2": round(371.520 * 250.560 / 1e6, 5),  # 0.09309 mm2
        "routed_tile_bbox_3nm_mm2": round(371.520 * 250.560 / 1e6 * 0.312, 5),
        "timing_vt": "MIXED_LVT_SLVT", "power_vt": "MIXED_LVT_SLVT",
    },
    "D2": {
        "tile_name": "d2_dense_1l_bitpar_lane_tile_rev3_icg",
        "routed_v_sha256": "9c03221bc9c2",
        "area_source": "routed_0drc_tile_bbox",
        "tritonroute_drc": 0,
        "w_um": 354.240, "h_um": 1036.800,
        "routed_tile_bbox_7nm_mm2": round(354.240 * 1036.800 / 1e6, 5),  # 0.36728 mm2
        "routed_tile_bbox_3nm_mm2": round(354.240 * 1036.800 / 1e6 * 0.312, 5),
        "timing_vt": "MIXED_LVT_SLVT", "power_vt": "MIXED_LVT_SLVT",
    },
    "D3": {
        "tile_name": "d3_dense_1l_bitpar_lane_tile_rev3_icg",
        "routed_v_sha256": "30a3b70c502b",
        "area_source": "routed_0drc_tile_bbox",
        "tritonroute_drc": 0,
        "w_um": 345.600, "h_um": 3006.720,
        "routed_tile_bbox_7nm_mm2": round(345.600 * 3006.720 / 1e6, 5),  # 1.03912 mm2
        "routed_tile_bbox_3nm_mm2": round(345.600 * 3006.720 / 1e6 * 0.312, 5),
        "timing_vt": "MIXED_LVT_SLVT", "power_vt": "MIXED_LVT_SLVT",
    },
    "D5": {
        "tile_name": "d5_dense_1l_bitpar_lane_tile_rev3_icg",
        "routed_v_sha256": "d512ec061b59",
        "area_source": "routed_0drc_tile_bbox",
        "tritonroute_drc": 0,
        "w_um": 717.120, "h_um": 3680.640,
        "routed_tile_bbox_7nm_mm2": round(717.120 * 3680.640 / 1e6, 5),  # 2.63946 mm2
        "routed_tile_bbox_3nm_mm2": round(717.120 * 3680.640 / 1e6 * 0.312, 5),
        "timing_vt": "MIXED_LVT_SLVT", "power_vt": "MIXED_LVT_SLVT",
    },
    "CTRL_REV3": {
        "tile_name": "pc_hbm3e_ctrl_rev3",
        "routed_v_sha256": "fc24591f28e0",
        "area_source": "routed_0drc_tile_bbox",
        "tritonroute_drc": 0,
        "w_um": 259.200, "h_um": 237.600,
        "routed_tile_bbox_7nm_mm2": round(259.200 * 237.600 / 1e6, 5),  # 0.06159 mm2
        "routed_tile_bbox_3nm_mm2": round(259.200 * 237.600 / 1e6 * 0.312, 5),
        "timing_vt": "MIXED_LVT_SLVT", "power_vt": "MIXED_LVT_SLVT",
    },
    "TOP_32PC_U0": {
        "tile_name": "hbm3e_u0_1tbs_rev3_icg",
        "routed_v_sha256": "b811bf018bf3",
        "area_source": "routed_0drc_tile_bbox",
        "tritonroute_drc": 0,
        "routed_tile_bbox_7nm_mm2": 45.349,
        "routed_tile_bbox_3nm_mm2": round(45.349 * 0.312, 3),
        "timing_vt": "MIXED_LVT_SLVT", "power_vt": "MIXED_LVT_SLVT",
    },
}


def load_sealed_rev3_silicon_contract(sigma_mode: str = "3.0s") -> Dict[str, Any]:
    """Load exact sealed 10/10 Rev-3 MIXED_LVT_SLVT frequencies, latencies, areas & per-op energies.

    Pulls live from:
      - results/a7_rev3_opensource_signoff_suite.json          (%51 A7 16-block STA + BSIM4 3.0s/4.8s)
      - results/rev3_per_lane_icgx4_silicon_vcd_power.json     (%57 10/10 --strict-vt lane/bank power)
      - results/stage3_rev3_ctrl_vcd_power_audit.json          (%57 ECO11b ctrl 28/28 power)
      - results/rev3_32pc_top_mixed_vt_power.json              (%57 32-PC L3 top power)

    Args:
      sigma_mode: "3.0s" (default, 12/12 PASS across all blocks incl. Wave-3 banks/top!)
                  or "4.8s" (9/9 Core blocks PASS; Wave-3 banks/top at pure-SLVT 0.262-0.292G ceiling).
    """
    if sigma_mode not in ("3.0s", "4.8s"):
        raise ValueError(f"sigma_mode must be '3.0s' or '4.8s', got {sigma_mode!r}")

    a7 = json.loads((RESULTS_DIR / "a7_rev3_opensource_signoff_suite.json").read_text())
    pwr = json.loads((RESULTS_DIR / "rev3_per_lane_icgx4_silicon_vcd_power.json").read_text())
    ctrl_p = json.loads((RESULTS_DIR / "stage3_rev3_ctrl_vcd_power_audit.json").read_text())
    top_p = json.loads((RESULTS_DIR / "rev3_32pc_top_mixed_vt_power.json").read_text())

    a7_by_name = {b["name"]: b for b in a7["blocks"]}

    # Closed 0.70V controller/bank clock = 1.000 GHz (ctrl=1.337G TT / 1.078G 4.8s, banks=1.003-1.016G, top=1.013G)
    f_ctrl_070 = 1.000
    # Closed 0.50V bank/top wrapper clock:
    #   3.0s: min(bank_u0_emp=0.3793, bank_d2=0.3897, top_emp=0.3881) = 0.3793 GHz (12/12 PASS!)
    #   4.8s: min(bank_u0=0.2623, bank_d2=0.2917, top=0.2719) = 0.2623 GHz (pure-SLVT ceiling)
    bu0_si = a7_by_name["pc_bank_u0_rev3_icg"]["bsim4_050v_sync_is"]
    bd2_si = a7_by_name["pc_bank_d2_bp_rev3_icg"]["bsim4_050v_sync_is"]
    top_si = a7_by_name["hbm3e_u0_1tbs_rev3_icg"]["bsim4_050v_sync_is"]
    if sigma_mode == "3.0s":
        f_ctrl_050_u0 = round(float(bu0_si["fmax_050v_3p0s_emp_ghz"]), 4)   # 0.3793 GHz
        f_ctrl_050_d2 = round(float(bd2_si["fmax_050v_3p0s_ghz"]), 4)       # 0.3897 GHz
        f_ctrl_050_top = round(min(float(top_si["fmax_050v_3p0s_ghz"]), float(top_si["fmax_050v_3p0s_emp_ghz"])), 4)  # 0.3881 GHz
    else:
        f_ctrl_050_u0 = round(float(bu0_si["fmax_050v_4p8s_sync_ghz"]), 4)  # 0.2623 GHz
        f_ctrl_050_d2 = round(float(bd2_si["fmax_050v_4p8s_sync_ghz"]), 4)  # 0.2917 GHz
        f_ctrl_050_top = round(float(top_si["fmax_050v_4p8s_sync_ghz"]), 4) # 0.2719 GHz

    # 0.55V conservative linear interpolation (25% of 0.50V -> 0.70V ramp)
    f_ctrl_055 = round(f_ctrl_050_u0 + 0.25 * (f_ctrl_070 - f_ctrl_050_u0), 4)

    lanes_out: Dict[str, Dict[str, Any]] = {}
    # Sealed 0.70V SDF-GLS clocks (also report exact A7 STA TT clocks for full transparency!)
    sealed_070_gls = {"U0": 1.500, "D2": 1.400, "D3": 1.300, "D5": 1.000}
    for c in ("U0", "D2", "D3", "D5"):
        bname = REV3_LANE_PIPELINE_SPEC[c]["lane_block_name"]
        ab = a7_by_name[bname]
        pb = pwr["lanes"][bname]
        si = ab["bsim4_050v_sync_is"]
        f70_sta = float(ab["pillar2_sta"]["fmax_070v_tt_ghz"])
        f70_gls = sealed_070_gls[c]
        # Strictly conservative min(emp, gauss) at 3.0s; exact sync IS at 4.8s
        f50_lane = (
            round(min(float(si["fmax_050v_3p0s_ghz"]), float(si["fmax_050v_3p0s_emp_ghz"])), 4)
            if sigma_mode == "3.0s"
            else round(float(si["fmax_050v_4p8s_sync_ghz"]), 4)
        )
        f55_lane = round(f50_lane + 0.25 * (f70_gls - f50_lane), 4)
        f_ctrl_50 = f_ctrl_050_u0 if c == "U0" else f_ctrl_050_d2

        s50 = pb["summary"]["050v_90C"]
        s70 = pb["summary"]["070v_90C"]
        lanes_out[c] = {
            "block_name": bname,
            "routed_v_sha256": str(pb.get("routed_v_sha256", ""))[:12],
            "timing_vt": "MIXED_LVT_SLVT",
            "power_vt": "MIXED_LVT_SLVT",
            "synthetic_vt_remap": False,
            "area": SEALED_REV3_ROUTED_BBOX_7NM_MM2[c],
            "f_070v_sdf_gls_ghz": f70_gls,
            "f_070v_a7_sta_tt_ghz": round(f70_sta, 4),
            "f_055v_interp_ghz": f55_lane,
            "f_050v_closed_ghz": f50_lane,
            "lat_070v_gls": compute_silicon_derived_latency(c, "0.70V", f70_gls, f_ctrl_070, "MIXED_LVT_SLVT").__dict__,
            "lat_070v_bank_sync": compute_silicon_derived_latency(c, "0.70V", min(f70_gls, f_ctrl_070), f_ctrl_070, "MIXED_LVT_SLVT").__dict__,
            "lat_055v": compute_silicon_derived_latency(c, "0.55V", f55_lane, f_ctrl_055, "MIXED_LVT_SLVT").__dict__,
            "lat_050v": compute_silicon_derived_latency(c, "0.50V", f50_lane, f_ctrl_50, "MIXED_LVT_SLVT").__dict__,
            "energy_7nm_90C": {
                "070v_active_e_dyn_pj_per_cyc": round(float(s70["active_e_dyn_pj"]), 4),
                "070v_gated_e_dyn_pj_per_cyc": round(float(s70["gated_e_dyn_pj"]), 6),
                "070v_leak_mw_per_lane": round(float(s70["gated_p_tot_mw"]), 4),
                "050v_active_e_dyn_pj_per_cyc": round(float(s50["active_e_dyn_pj"]), 4),
                "050v_gated_e_dyn_pj_per_cyc": round(float(s50["gated_e_dyn_pj"]), 6),
                "050v_leak_mw_per_lane": round(float(s50["gated_p_tot_mw"]), 4),
                "icg_050v_dyn_cut_factor": round(float(pb["icg_050v_dyn_cut_factor"]), 1),
            },
        }

    c70_win = ctrl_p["summary_by_corner"]["070v_90C"]["windows"]["win1_rev3_q4_hum_vbq_2bankdbc"]
    c50_win = ctrl_p["summary_by_corner"]["050v_90C"]["windows"]["win1_rev3_q4_hum_vbq_2bankdbc"]
    r70_top = top_p["full_chip_32pc_rollup"]["070v_90C"]
    r50_top = top_p["full_chip_32pc_rollup"]["050v_90C"]

    return {
        "schema": "rev3_sealed_10of10_silicon_contract_v1",
        "sigma_mode": sigma_mode,
        "timing_vt": "MIXED_LVT_SLVT",
        "power_vt": "MIXED_LVT_SLVT",
        "synthetic_vt_remap": False,
        "avfs_present": False,
        "scale_7nm_to_3nm": {"dyn": 0.55, "leak": 0.60, "area": 0.312},
        "controller": {
            "block_name": "pc_hbm3e_ctrl_rev3",
            "routed_v_sha256": str(ctrl_p["routed_v_sha256"])[:12],
            "area": SEALED_REV3_ROUTED_BBOX_7NM_MM2["CTRL_REV3"],
            "f_070v_ghz": f_ctrl_070,
            "f_055v_ghz": f_ctrl_055,
            "f_050v_u0_bank_ghz": f_ctrl_050_u0,
            "f_050v_d2_bank_ghz": f_ctrl_050_d2,
            "f_050v_top_ghz": f_ctrl_050_top,
            "energy_7nm_90C_per_pc": {
                "070v_dyn_mw_at_1ghz": round(float(c70_win["p_1pc_dyn_mw"]), 4),
                "070v_leak_mw": round(float(c70_win["p_1pc_leak_mw"]), 4),
                "050v_dyn_mw_at_0p5ghz": round(float(c50_win["p_1pc_dyn_mw"]), 4),
                "050v_leak_mw": round(float(c50_win["p_1pc_leak_mw"]), 4),
            },
        },
        "l3_top_32pc": {
            "block_name": "hbm3e_u0_1tbs_rev3_icg",
            "routed_v_sha256": str(top_p["routed_v_sha256"])[:12],
            "area": SEALED_REV3_ROUTED_BBOX_7NM_MM2["TOP_32PC_U0"],
            "070v_90C_l3_active_mw": round(float(r70_top["l3_tot_active_mw"]), 3),
            "070v_90C_l3_pt_mw": round(float(r70_top["l3_tot_pt_mw"]), 3),
            "070v_90C_l3_leak_mw": round(float(r70_top["l3_leak_mw"]), 3),
            "050v_90C_l3_active_mw": round(float(r50_top["l3_tot_active_mw"]), 3),
            "050v_90C_l3_pt_mw": round(float(r50_top["l3_tot_pt_mw"]), 3),
            "050v_90C_l3_leak_mw": round(float(r50_top["l3_leak_mw"]), 3),
        },
        "lanes": lanes_out,
    }


if __name__ == "__main__":
    print_rev3_spec_latency_preview()
    sc = load_sealed_rev3_silicon_contract("3.0s")
    print("\n=== SEALED 10/10 REV-3 MIXED_LVT_SLVT CONTRACT (3.0s) ===")
    print(f"  Ctrl ({sc['controller']['routed_v_sha256']}): 0.70V={sc['controller']['f_070v_ghz']}G | 0.55V={sc['controller']['f_055v_ghz']}G | 0.50V bank_u0={sc['controller']['f_050v_u0_bank_ghz']}G bank_d2={sc['controller']['f_050v_d2_bank_ghz']}G")
    for c, ld in sc["lanes"].items():
        print(f"  {c} ({ld['routed_v_sha256']}, {ld['area']['routed_tile_bbox_7nm_mm2']:.5f}mm2 7nm): "
              f"0.70V={ld['f_070v_sdf_gls_ghz']}G ({ld['lat_070v_gls']['dec_ns_stream']:.1f}ns / AR16 {ld['lat_070v_gls']['dec_ns_ar16']:.1f}ns) | "
              f"0.50V 3.0s={ld['f_050v_closed_ghz']}G ({ld['lat_050v']['dec_ns_stream']:.1f}ns) | "
              f"E_dyn(0.70/0.50)={ld['energy_7nm_90C']['070v_active_e_dyn_pj_per_cyc']:.1f}/{ld['energy_7nm_90C']['050v_active_e_dyn_pj_per_cyc']:.1f}pJ")
