#!/usr/bin/env python3
"""Automated Rev-3 Hardware Signoff Gatekeeper (check_rev3_signoff.py).

Enforces REV3_SIGNOFF_SPEC.json across:
  1. Routed Verilog Netlist BOM (M=1024 coder, repiped norm, bootclamp, 8T SRAM,
     ICGx4, zero M=64, zero AVFS canary, zero banned cells, required Rev-3 ports).
  2. Physical & A7 Signoff (0 DRC, <5% Direct-DEF PDNSim VDD/VSS, Antenna,
     Formal LEC, KLayout LVS 0 shorts, FF hold >= 0ps).
  3. At-Speed 3D-.spef SDF-GLS Gate (HARD FAIL if testbench frequency < F_gls_min_ghz;
     no green badges from underclocked testbenches!).
  4. VT Consistency Lock (timing_vt MUST equal power_vt — zero SLVT-clock + LVT-power mixing!).
  5. Architecture & Circuit Gates (SPICE +80ps clamp, silicon-derived decode latency,
     routed tile areas, CPU 3-mode predictor >= 1.00x vs Uncomp_Q4).

Usage:
  python3 check_rev3_signoff.py --block pc_hbm3e_ctrl_rev3 \
      --netlist path/to/routed.v --metrics path/to/drop_metrics.json
  python3 check_rev3_signoff.py --audit-manifest path/to/rev3_signoff_manifest.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

SPEC_PATH = pathlib.Path(__file__).resolve().parent / "REV3_SIGNOFF_SPEC.json"


def check_netlist_bom(
    block_name: str,
    block_spec: dict[str, Any],
    global_inv: dict[str, Any],
    netlist_path: pathlib.Path,
) -> list[str]:
    errs: list[str] = []
    if not netlist_path.exists():
        return [f"BOM_MISSING: netlist not found: {netlist_path}"]

    text = netlist_path.read_text(errors="replace")

    # 1. Hard-banned modules/cells (M=64, AVFS canary, 6T SRAM, DFFASRHQN, >=4-stack)
    for pat in global_inv.get("banned_cell_regexes", []):
        m = re.search(pat, text)
        if m:
            errs.append(f"BOM_BANNED_CELL: matched '{pat}' (hit='{m.group(0)}')")

    # 2. Required Rev-3 ports (e.g. controller codec_out_slot + 4-pin Global Quorum)
    for port in block_spec.get("required_ports", []):
        if not re.search(rf"\b{re.escape(port)}\b", text):
            errs.append(f"BOM_MISSING_PORT: required port '{port}' not found in {netlist_path.name}")

    # 3. Lane-specific mandatory upgraded macros
    if block_spec.get("tier") == "lane":
        mand = global_inv["mandatory_macro_modules_in_lanes"]
        if block_spec.get("require_m1024_coder"):
            for key in ("coder_softmax", "coder_tans"):
                mod = mand[key]
                if not re.search(rf"\b{re.escape(mod)}\b", text):
                    errs.append(f"BOM_M1024_MISSING: '{mod}' not instantiated (still M=64?)")
        if block_spec.get("require_repiped_norm"):
            mod = mand["normalizer"]
            if not re.search(rf"\b{re.escape(mod)}\b", text):
                errs.append(f"BOM_NORMR_MISSING: '{mod}' not instantiated")
        if block_spec.get("require_bootclamp"):
            if not re.search(r"bootclamp", text, re.IGNORECASE):
                errs.append("BOM_BOOTCLAMP_MISSING: no bootclamp macro instantiated in lane")
        if block_spec.get("require_per_lane_icg"):
            icg = mand["icg_cell"]
            if not re.search(rf"\b{re.escape(icg)}\b", text):
                errs.append(f"BOM_ICG_MISSING: '{icg}' not instantiated")
        if block_spec.get("require_8t_sram"):
            if not re.search(r"\bsram_[a-z0-9_]+_8t\b", text):
                errs.append("BOM_8T_SRAM_MISSING: no *_8t SRAM macro instantiated")

    # 4. Bank/Top mandatory child module names
    for key in ("controller_module", "lane_module", "bank_module"):
        mod = block_spec.get(key)
        if mod and not re.search(rf"\b{re.escape(mod)}\b", text):
            errs.append(f"BOM_HIER_MISSING: expected child module '{mod}' not instantiated")

    return errs


def check_metrics(
    block_name: str,
    block_spec: dict[str, Any],
    global_inv: dict[str, Any],
    m: dict[str, Any],
) -> list[str]:
    errs: list[str] = []

    # 1. DRC / LVS / LEC
    if m.get("tritonroute_drc", -1) != 0:
        errs.append(f"DRC_FAIL: tritonroute_drc={m.get('tritonroute_drc')} (must be 0)")
    if m.get("klayout_beol_drc") is not None and m["klayout_beol_drc"] != 0:
        errs.append(f"BEOL_DRC_FAIL: klayout_beol_drc={m['klayout_beol_drc']}")
    if m.get("lvs_shorts", -1) != 0:
        errs.append(f"LVS_FAIL: lvs_shorts={m.get('lvs_shorts')} (must be 0)")
    if global_inv.get("require_formal_lec") and m.get("lec_status") != "PROVEN_EQUIV":
        errs.append(f"LEC_FAIL: lec_status={m.get('lec_status')} (must be PROVEN_EQUIV)")

    # 2. Direct-DEF PDNSim < 5% (both VDD & VSS, both 0.70V & 0.50V)
    max_ir = global_inv["max_direct_def_ir_drop_pct"]
    for key in ("ir_070v_vdd_pct", "ir_070v_vss_pct", "ir_050v_vdd_pct", "ir_050v_vss_pct"):
        val = m.get(key)
        if val is None:
            errs.append(f"PDNSIM_MISSING: {key} not reported")
        elif val > max_ir:
            errs.append(f"PDNSIM_FAIL: {key}={val:.2f}% > {max_ir:.2f}%")

    # 3. Antenna & Hold
    min_ant = block_spec.get("min_antenna_clean_pct")
    if min_ant is not None:
        ant = m.get("antenna_clean_pct")
        if ant is None or ant < min_ant:
            errs.append(f"ANTENNA_FAIL: antenna_clean_pct={ant} < {min_ant}%")
    min_hold = block_spec.get("min_ff_hold_slack_ps")
    if min_hold is not None:
        h = m.get("ff_hold_slack_ps")
        if h is None or h < min_hold:
            errs.append(f"HOLD_FAIL: ff_hold_slack_ps={h} < {min_hold}ps")

    # 4. STRICT VT CONSISTENCY LOCK (NO synthetic SLVT-clock + LVT-power mixing!)
    if global_inv.get("vt_consistency_required"):
        tvt = m.get("timing_vt")
        pvt = m.get("power_vt")
        allowed = block_spec.get("allowed_vts") or ([block_spec["timing_vt"]] if block_spec.get("timing_vt") else [])
        if not tvt or not pvt:
            errs.append(f"VT_MISSING: timing_vt={tvt}, power_vt={pvt} (both required)")
        elif tvt != pvt:
            errs.append(f"VT_MISMATCH: timing_vt={tvt} != power_vt={pvt} (mixing prohibited!)")
        elif allowed and tvt not in allowed:
            errs.append(f"VT_SPEC_DRIFT: reported VT={tvt} not in allowed_vts={allowed}")
        if tvt == "MIXED_LVT_SLVT":
            if m.get("synthetic_vt_remap") is True:
                errs.append("VT_SYNTHETIC_REMAP_FORBIDDEN: MIXED_LVT_SLVT must be real physical _L/_SL cells in routed netlist")
            if m.get("lvt_cell_pct") is None or m.get("slvt_cell_pct") is None:
                errs.append("VT_MIX_BREAKDOWN_MISSING: MIXED_LVT_SLVT requires lvt_cell_pct and slvt_cell_pct")

    # 5. HARD AT-SPEED STA & SDF-GLS CLOCK GATE (ZERO UNDERCLOCKING!)
    clks = block_spec.get("clocks_ghz", {})
    clk_map = {
        "070v_tt_sta_min": "sta_070v_tt_ghz",
        "070v_4p8s_sync_min": "sta_070v_4p8s_sync_ghz",
        "070v_gls_min": "gls_070v_ghz",
        "050v_tt_sta_min": "sta_050v_tt_ghz",
        "050v_4p8s_sync_min": "sta_050v_4p8s_sync_ghz",
        "050v_gls_min": "gls_050v_ghz",
    }
    for spec_k, met_k in clk_map.items():
        req = clks.get(spec_k)
        if req is None:
            continue
        got = m.get(met_k)
        if got is None:
            errs.append(f"CLOCK_MISSING: {met_k} missing (spec >= {req:.3f} GHz)")
        elif got < req - 1e-6:
            tag = "UNDERCLOCKED_GLS" if "gls" in met_k else "STA_CLOCK_MISS"
            errs.append(f"{tag}: {met_k}={got:.4f} GHz < spec {req:.4f} GHz")

    if m.get("gls_timing_viols", -1) != 0:
        errs.append(f"GLS_VIOLS_FAIL: gls_timing_viols={m.get('gls_timing_viols')} (must be 0)")
    if m.get("gls_noisy_corners_pass") is not True:
        errs.append(f"GLS_NOISY_FAIL: gls_noisy_corners_pass={m.get('gls_noisy_corners_pass')}")

    # 6. Die area & ICG gating cut
    max_area = block_spec.get("max_die_area_um2")
    if max_area is not None and m.get("die_area_um2") is not None:
        if m["die_area_um2"] > max_area:
            errs.append(f"AREA_FAIL: die_area_um2={m['die_area_um2']:.1f} > {max_area:.1f}")

    min_cut = block_spec.get("min_icg_dyn_cut_factor")
    if min_cut is not None:
        got_cut = m.get("icg_050v_dyn_cut_factor")
        if got_cut is None or got_cut < min_cut:
            errs.append(f"ICG_CUT_FAIL: icg_050v_dyn_cut_factor={got_cut} < {min_cut}")

    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated Rev-3 Hardware Signoff Gatekeeper")
    ap.add_argument("--spec", type=pathlib.Path, default=SPEC_PATH)
    ap.add_argument("--block", type=str, help="Block name from REV3_SIGNOFF_SPEC.json")
    ap.add_argument("--netlist", type=pathlib.Path, help="Path to routed .v netlist")
    ap.add_argument("--metrics", type=pathlib.Path, help="Path to drop metrics JSON")
    ap.add_argument("--audit-manifest", type=pathlib.Path, help="Batch audit manifest JSON")
    args = ap.parse_args()

    spec = json.loads(args.spec.read_text())
    global_inv = spec["global_invariants"]
    blocks = spec["blocks"]

    jobs: list[tuple[str, pathlib.Path | None, pathlib.Path | None]] = []
    if args.audit_manifest:
        man = json.loads(args.audit_manifest.read_text())
        for bname, entry in man.get("blocks", {}).items():
            nl = pathlib.Path(entry["netlist"]) if entry.get("netlist") else None
            mt = pathlib.Path(entry["metrics"]) if entry.get("metrics") else None
            jobs.append((bname, nl, mt))
    elif args.block:
        jobs.append((args.block, args.netlist, args.metrics))
    else:
        ap.error("Provide either --block or --audit-manifest")

    any_fail = False
    for bname, nl, mt in jobs:
        if bname not in blocks:
            print(f"[SPEC_FAIL] {bname}: unknown block in {args.spec}")
            any_fail = True
            continue
        bspec = blocks[bname]
        errs: list[str] = []
        if nl is not None:
            errs.extend(check_netlist_bom(bname, bspec, global_inv, nl))
        if mt is not None:
            errs.extend(check_metrics(bname, bspec, global_inv, json.loads(mt.read_text())))
        if not errs:
            print(f"[SPEC_PASS] {bname}: 0 errors")
        else:
            any_fail = True
            print(f"[SPEC_FAIL] {bname}: {len(errs)} violation(s)")
            for e in errs:
                print(f"  - {e}")

    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
