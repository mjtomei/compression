#!/usr/bin/env python3
"""Reusable Rev-3 Physical MIXED_LVT_SLVT OpenSTA 3.2.0 Slew Extractor & Strict-VT C++17 VCD Power Auditor.

Enforces REV3_SIGNOFF_SPEC.json invariants:
  - Loads BOTH LVT (_ASAP7_75t_L) and SLVT (_ASAP7_75t_SL) Liberty libraries simultaneously
    at BOTH 0.70V and 0.50V (using collision-free stage3_final_cache/stdcell_mixed_050v/).
  - ZERO netlist rewriting, ZERO --vt-override synthetic remapping, --strict-vt ALWAYS ON.
  - Exact per-VT BSIM4 thermal leakage scaling (--stdcell-leak-scale-lvt & --stdcell-leak-scale-slvt).
  - Automatic Rev-3 BOM ban check (0 AVFS, 0 M=64, 0 6T SRAM, 0 DFFASRHQN, 0 HB*, 0 >=4-stack).
  - Emits check_rev3_signoff.py-compatible telemetry (timing_vt == power_vt == MIXED_LVT_SLVT,
    synthetic_vt_remap=false, lvt_cell_pct, slvt_cell_pct, p_lvt_leak_uw, p_slvt_leak_uw,
    missing_lib_cells=0, vcd_net_coverage_pct, peak_cyc_mw, peak_didt_ma_per_ns).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

STA_BIN = "/home/matt/.local/opensta/bin/sta"
BASE_DIR = "/home/matt/compression/fc_signoff/hbm_pareto_power"
POWER_BIN = f"{BASE_DIR}/vcd_timebased_power"
CACHE_DIR = f"{BASE_DIR}/cache"
S3_DIR = f"{BASE_DIR}/stage3_final_cache"
SPEC_PATH = "/home/matt/compression/REV3_SIGNOFF_SPEC.json"

# Collision-free simultaneous Dual-VT (LVT + SLVT) Liberty sets
DUAL_VT_LIBS: dict[str, list[str]] = {
    "070v": [
        f"{CACHE_DIR}/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        f"{CACHE_DIR}/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        f"{CACHE_DIR}/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        f"{CACHE_DIR}/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
        f"{CACHE_DIR}/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
        f"{S3_DIR}/stdcell_lvt/asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib",
        f"{S3_DIR}/stdcell_lvt/asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib",
        f"{S3_DIR}/stdcell_lvt/asap7sc7p5t_AO_LVT_TT_nldm_211120.lib",
        f"{S3_DIR}/stdcell_lvt/asap7sc7p5t_OA_LVT_TT_nldm_211120.lib",
        f"{S3_DIR}/stdcell_lvt/asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib",
        f"{S3_DIR}/antenna_kit/pdn_phys_cells_070v.lib",
    ],
    "050v": [
        f"{S3_DIR}/stdcell_mixed_050v/asap7_used71_SLVT_TT_0500_55C_SL.lib",
        f"{S3_DIR}/stdcell_mixed_050v/asap7_supp_comb_0500_SLVT_SL.lib",
        f"{S3_DIR}/stdcell_mixed_050v/asap7_supp_seq_0500_SLVT_SL.lib",
        f"{S3_DIR}/stdcell_mixed_050v/asap7_used71_LVT_TT_0500_55C_L.lib",
        f"{S3_DIR}/stdcell_mixed_050v/asap7_supp_comb_0500_LVT_L.lib",
        f"{S3_DIR}/stdcell_mixed_050v/asap7_supp_seq_0500_LVT_L.lib",
        f"{S3_DIR}/antenna_kit/pdn_phys_cells_050v.lib",
    ],
}

# Verified BSIM4 thermal leakage scale factors (relative to library nominal temp: 070v=25C, 050v=55C)
BSIM4_LEAK_SCALES: dict[tuple[str, int], dict[str, float]] = {
    ("070v", 55): {"LVT": 3.1506, "SLVT": 2.5845, "RVT": 3.1506},
    ("070v", 90): {"LVT": 9.3986, "SLVT": 6.3421, "RVT": 9.3986},
    ("050v", 55): {"LVT": 1.0000, "SLVT": 1.0000, "RVT": 1.0000},
    ("050v", 90): {"LVT": 3.0641, "SLVT": 2.5230, "RVT": 3.0641},
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_rev3_bom_bans(verilog_path: str) -> list[str]:
    spec = json.loads(pathlib.Path(SPEC_PATH).read_text())
    pats = spec["global_invariants"]["banned_cell_regexes"]
    txt = pathlib.Path(verilog_path).read_text(errors="replace")
    hits = []
    for pat in pats:
        m = re.search(pat, txt)
        if m:
            hits.append(f"BANNED '{pat}' matched '{m.group(0)}'")
    return hits


def extract_mixed_vt_slews(
    top_module: str,
    verilog_path: str,
    spef_path: str,
    rail: str,
    period_ps: float,
    out_slew_tsv: str,
    extra_libs: list[str] | None = None,
    clk_port: str = "clk",
) -> dict[str, Any]:
    """Run local ARM64 OpenSTA 3.2.0 loading BOTH LVT and SLVT .libs simultaneously on exact routed.v."""
    t0 = time.time()
    libs = list(DUAL_VT_LIBS[rail]) + list(extra_libs or [])
    lib_cmds = "\n".join(f'read_liberty "{lp}"' for lp in libs)
    in_delay = round(0.05 * period_ps, 2)
    out_delay = round(0.05 * period_ps, 2)
    in_slew = 20.0 if rail == "070v" else 40.0

    tcl = f"""{lib_cmds}
read_verilog "{verilog_path}"
link_design {top_module}
read_spef "{spef_path}"
create_clock -name clk -period {period_ps:.3f} [get_ports {clk_port}]
set_propagated_clock [all_clocks]
set_input_transition {in_slew:.1f} [all_inputs]
set_load 2.0 [all_outputs]
foreach inp [all_inputs] {{
  if {{[get_full_name $inp] ne "{clk_port}"}} {{
    set_input_delay {in_delay:.2f} -clock clk $inp
  }}
}}
set_output_delay {out_delay:.2f} -clock clk [all_outputs]
puts "WNS_MAX_RAW [sta::worst_slack -max]"
puts "WNS_MIN_RAW [sta::worst_slack -min]"
report_power
set fh [open "{out_slew_tsv}" w]
set n_tot 0
set n_fin 0
set n_inf 0
set n_dff_clk 0
set n_dff_bad 0
set sum_sr 0.0
set max_sr 0.0
foreach inst [get_cells *] {{
  set ref [get_property $inst ref_name]
  set is_dff [string match "DFF*" $ref]
  foreach pin [get_pins -of_objects $inst] {{
    set pname [get_full_name $pin]
    set sr [get_property $pin slew_max_rise]
    set sf [get_property $pin slew_max_fall]
    incr n_tot
    if {{$sr eq "" || $sf eq "" || [string match "*INF*" $sr] || [string match "*inf*" $sr] || [string match "*nan*" $sr] || $sr > 1e20 || $sf > 1e20}} {{
      incr n_inf
      if {{$is_dff && [string match "*/CLK" $pname]}} {{ incr n_dff_bad }}
    }} else {{
      incr n_fin
      puts $fh "$pname\\t$sr\\t$sf"
      set sum_sr [expr {{$sum_sr + $sr}}]
      if {{$sr > $max_sr}} {{ set max_sr $sr }}
      if {{$is_dff && [string match "*/CLK" $pname]}} {{ incr n_dff_clk }}
    }}
  }}
}}
close $fh
puts "SLEW_STATS $n_tot $n_fin $n_inf $n_dff_clk $n_dff_bad $sum_sr $max_sr"
exit
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_slew_tsv)), exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".tcl", delete=False) as tf:
        tf.write(tcl)
        tcl_path = tf.name
    try:
        res = subprocess.run([STA_BIN, "-no_splash", tcl_path], capture_output=True, text=True, check=True)
    finally:
        os.unlink(tcl_path)

    out = res.stdout + "\n" + res.stderr
    # Detect OpenSTA time unit (seconds vs ps) from max_sr magnitude
    m_st = re.search(r"SLEW_STATS\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", out)
    if not m_st:
        raise RuntimeError(f"OpenSTA failed to emit SLEW_STATS:\n{out[-1200:]}")
    n_tot, n_fin, n_inf, n_dff_clk, n_dff_bad = (int(m_st.group(i)) for i in range(1, 6))
    sum_sr, max_sr = float(m_st.group(6)), float(m_st.group(7))
    # OpenSTA 3.2.0 prints slew_max_* in seconds (e.g. 2.5e-11) -> convert TSV to ps if < 1e-6!
    scale_to_ps = 1e12 if (max_sr > 0.0 and max_sr < 1e-6) else 1.0
    if scale_to_ps != 1.0:
        tmp_ps = out_slew_tsv + ".ps.tmp"
        with open(out_slew_tsv) as fin, open(tmp_ps, "w") as fout:
            for ln in fin:
                p = ln.rstrip("\n").split("\t")
                if len(p) == 3:
                    fout.write(f"{p[0]}\t{float(p[1])*scale_to_ps:.4f}\t{float(p[2])*scale_to_ps:.4f}\n")
        os.replace(tmp_ps, out_slew_tsv)

    m_wns = re.search(r"WNS_MAX_RAW\s+([0-9.eE+-]+)", out)
    m_hld = re.search(r"WNS_MIN_RAW\s+([0-9.eE+-]+)", out)
    wns_ps = float(m_wns.group(1)) * scale_to_ps if m_wns else float("nan")
    hold_ps = float(m_hld.group(1)) * scale_to_ps if m_hld else float("nan")
    bb_warns = len(re.findall(r"linked to unknown|blackbox|not found in library", out, re.I))

    return {
        "rail": rail,
        "period_ps": period_ps,
        "slew_tsv": out_slew_tsv,
        "slew_scale_to_ps": scale_to_ps,
        "slew_total_pins": n_tot,
        "slew_finite_pins": n_fin,
        "slew_inf_pins": n_inf,
        "dff_clk_pins": n_dff_clk,
        "dff_clk_bad": n_dff_bad,
        "slew_avg_ps": round((sum_sr / max(1, n_fin)) * scale_to_ps, 3),
        "slew_max_ps": round(max_sr * scale_to_ps, 3),
        "wns_ps": round(wns_ps, 3),
        "hold_wns_ps": round(hold_ps, 3),
        "bb_warns": bb_warns,
        "wall_s": round(time.time() - t0, 2),
    }


def run_strict_vt_power(
    rail: str,
    temp_c: int,
    tclk_ps: float,
    scopes: list[str],
    vcd_path: str | None = None,
    tstart_ps: float = 0.0,
    tend_ps: float = 1e18,
    bin_ps: float = 50.0,
    extra_libs: list[str] | None = None,
    validate_only: bool = False,
) -> dict[str, Any]:
    """Run C++17 vcd_timebased_power with --strict-vt, BOTH LVT+SLVT libs, and exact per-VT BSIM4 scales."""
    vdd = 0.70 if rail == "070v" else 0.50
    scales = BSIM4_LEAK_SCALES[(rail, temp_c)]
    libs = list(DUAL_VT_LIBS[rail]) + list(extra_libs or [])

    cmd = [
        POWER_BIN,
        "--strict-vt",
        "--vdd", f"{vdd:.2f}",
        "--tclk-ps", f"{tclk_ps:.4f}",
        "--bin-ps", f"{bin_ps:.2f}",
        "--stdcell-leak-scale", f"{scales['LVT']:.4f}",
        "--stdcell-leak-scale-lvt", f"{scales['LVT']:.4f}",
        "--stdcell-leak-scale-slvt", f"{scales['SLVT']:.4f}",
        "--stdcell-leak-scale-rvt", f"{scales['RVT']:.4f}",
    ]
    for lp in libs:
        cmd += ["--lib", lp]
    for sc in scopes:
        cmd += ["--scope", sc]
    if validate_only:
        cmd.append("--validate-design")
    else:
        assert vcd_path, "vcd_path required unless validate_only=True"
        cmd += ["--vcd", vcd_path, "--tstart-ps", f"{tstart_ps:.2f}", "--tend-ps", f"{tend_ps:.2f}"]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"vcd_timebased_power failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    data = json.loads(res.stdout)
    # Hard Rev-3 invariants
    if data.get("missing_lib_cells", -1) != 0:
        raise RuntimeError(f"STRICT-VT FAIL: missing_lib_cells={data.get('missing_lib_cells')}")
    if data.get("synthetic_vt_remap") is not False:
        raise RuntimeError("STRICT-VT FAIL: synthetic_vt_remap must be False!")
    data["rail"] = rail
    data["temp_c"] = temp_c
    return data


def self_test() -> int:
    print("[SELF-TEST] Checking Dual-VT 0.70V and 0.50V library paths & --validate-libs...")
    for rail, libs in DUAL_VT_LIBS.items():
        for lp in libs:
            if not os.path.isfile(lp):
                print(f"[FAIL] Missing lib: {lp}")
                return 1
        cmd = [POWER_BIN, "--validate-libs"]
        for lp in libs:
            cmd += ["--lib", lp]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            out_j = tf.name
        try:
            cmd += ["--out-json", out_j]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            d = json.loads(pathlib.Path(out_j).read_text())
            print(f"  [{rail}] libs={d['libs_loaded']}, cells={d['cells_loaded']}, warnings={d['n_warnings']}")
            if d["n_warnings"] != 0:
                print(f"[FAIL] Warnings on {rail}: {d['warnings']}")
                return 1
        finally:
            os.unlink(out_j)
    print("[SELF-TEST] PASS — Rev-3 MIXED_LVT_SLVT toolchain 100% ready!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Rev-3 MIXED_LVT_SLVT OpenSTA slew + strict-VT VCD power runner")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--top", type=str)
    ap.add_argument("--verilog", type=str)
    ap.add_argument("--spef", type=str)
    ap.add_argument("--rail", choices=["070v", "050v"], default="050v")
    ap.add_argument("--temp-c", type=int, choices=[55, 90], default=90)
    ap.add_argument("--period-ps", type=float, default=2000.0)
    ap.add_argument("--clk-port", type=str, default="clk")
    ap.add_argument("--scope-prefix", type=str, default="dut")
    ap.add_argument("--slew-tsv", type=str)
    ap.add_argument("--extract-slews", action="store_true")
    ap.add_argument("--vcd", type=str)
    ap.add_argument("--tstart-ps", type=float, default=0.0)
    ap.add_argument("--tend-ps", type=float, default=1e18)
    ap.add_argument("--extra-lib", action="append", default=[])
    ap.add_argument("--out-json", type=str)
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    if not args.top or not args.verilog or not args.spef:
        ap.error("--top, --verilog, and --spef are required")

    bom_errs = check_rev3_bom_bans(args.verilog)
    if bom_errs:
        print(f"[REV3_BOM_FAIL] {args.top}: {bom_errs}", file=sys.stderr)
        return 2

    out: dict[str, Any] = {
        "top_module": args.top,
        "routed_v_sha256": sha256_file(args.verilog),
        "bom_ban_errors": bom_errs,
    }
    slew_path = args.slew_tsv or ""
    if args.extract_slews:
        assert slew_path, "--slew-tsv required with --extract-slews"
        out["opensta_slew_extract"] = extract_mixed_vt_slews(
            args.top, args.verilog, args.spef, args.rail, args.period_ps, slew_path,
            extra_libs=args.extra_lib, clk_port=args.clk_port,
        )

    scope_str = f"{args.scope_prefix}:{args.verilog}:{args.spef}" + (f":{slew_path}" if slew_path else "")
    if args.vcd:
        out["power"] = run_strict_vt_power(
            args.rail, args.temp_c, args.period_ps, [scope_str],
            vcd_path=args.vcd, tstart_ps=args.tstart_ps, tend_ps=args.tend_ps,
            extra_libs=args.extra_lib, validate_only=False,
        )
    else:
        out["design_check"] = run_strict_vt_power(
            args.rail, args.temp_c, args.period_ps, [scope_str],
            extra_libs=args.extra_lib, validate_only=True,
        )

    txt = json.dumps(out, indent=2)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        pathlib.Path(args.out_json).write_text(txt + "\n")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
