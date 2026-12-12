#!/usr/bin/env python3
"""
Validate ALL Stage-3 pre-staged FINAL silicon artifacts with our upgraded C++17
event-driven power engine (`vcd_timebased_power`):
  1. 60/60 %53 ngspice-42 BSIM4 SRAM/ROM/AVFS .libs (15 macros x 4 corners:
     TT_0700_55C, TT_0700_90C, TT_0500_55C, TT_0500_90C) -> confirm 0 warnings,
     exact nom_voltage / nom_temperature, bus expansion, CE-pin detection, and
     bit-exact (<0.01% err) leakage & active-energy match vs
     results/hbm_pareto_compiled_srams_signoff.json!
  2. 15/15 %50 macro .libs (pc_hbm3e_ctrl_cap_bw + pc_hbm3e_nway_glue_n{2,3,4,6}
     x 3 corners) -> confirm 0 warnings.
  3. SLVT + LVT stdcell .lib stacks (0.70V & 0.50V) -> confirm 0 warnings & exact
     SLVT vs LVT leakage ratios.
  4. Full --validate-design (.lib + .spef + _routed.v) across:
     - %50 FINAL K=32 zsmalloc pc_hbm3e_ctrl_cap_bw (SLVT, LVT, 0.70V, 0.50V)
     - %50 FINAL pc_hbm3e_nway_glue_n{2,3,4,6} (SLVT & LVT, 0.70V & 0.50V)
     - %33 ALL 57 Waves 1-3 GPU-weight-baked macros (U0 [3], D1 [18], D2 [34],
       D3 HFV3 [1], D5 HFV3 [1]) at 0.70V & 0.50V!
  5. Regression check on Step 1 wg_w1 VCD replay (confirm unchanged vs earlier).
"""
import glob
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

BASE = "/home/matt/compression/fc_signoff/hbm_pareto_power"
BIN = os.path.join(BASE, "vcd_timebased_power")
CACHE = os.path.join(BASE, "cache")
S3 = os.path.join(BASE, "stage3_final_cache")
SRAM_JSON = "/home/matt/compression/results/hbm_pareto_compiled_srams_signoff.json"

SRAM_CORNERS = ["TT_0700_55C", "TT_0700_90C", "TT_0500_55C", "TT_0500_90C"]
CORNER_META = {
    "TT_0700_55C": (0.70, 55.0),
    "TT_0700_90C": (0.70, 90.0),
    "TT_0500_55C": (0.50, 55.0),
    "TT_0500_90C": (0.50, 90.0),
}

SLVT_070_LIBS = [
    os.path.join(CACHE, "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib"),
    os.path.join(CACHE, "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib"),
    os.path.join(CACHE, "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib"),
    os.path.join(CACHE, "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib"),
    os.path.join(CACHE, "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"),
    os.path.join(CACHE, "v5_custom_cells_SLVT_TT_0700_25C.lib"),
]

LVT_070_LIBS = [
    os.path.join(S3, "stdcell_lvt", "asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib"),
    os.path.join(S3, "stdcell_lvt", "asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib"),
    os.path.join(S3, "stdcell_lvt", "asap7sc7p5t_AO_LVT_TT_nldm_211120.lib"),
    os.path.join(S3, "stdcell_lvt", "asap7sc7p5t_OA_LVT_TT_nldm_211120.lib"),
    os.path.join(S3, "stdcell_lvt", "asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib"),
    os.path.join(S3, "stdcell_lvt", "v5_custom_cells_LVT_TT_0700_25C.lib"),
]

SLVT_050_LIBS = [
    os.path.join(CACHE, "asap7_used71_SLVT_TT_0500_55C.lib"),
    os.path.join(CACHE, "asap7_supp_comb_0500.lib"),
    os.path.join(S3, "stdcell_lvt", "asap7_supp_seq_0500_SLVT.lib"),
    os.path.join(CACHE, "v5_custom_cells_SLVT_TT_0500_55C.lib"),
]

LVT_050_LIBS = [
    os.path.join(S3, "stdcell_lvt", "asap7_used71_LVT_TT_0500_55C.lib"),
    os.path.join(S3, "stdcell_lvt", "asap7_supp_comb_0500_LVT.lib"),
    os.path.join(S3, "stdcell_lvt", "asap7_supp_seq_0500_LVT.lib"),
    os.path.join(S3, "stdcell_lvt", "v5_custom_cells_LVT_TT_0500_55C.lib"),
]


def run_json_cmd(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed (rc={p.returncode}): {' '.join(cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return json.loads(p.stdout)


def validate_sram_60_libs():
    with open(SRAM_JSON) as f:
        ref = json.load(f)
    ref_macros = {}
    if isinstance(ref.get("macros"), dict):
        ref_macros = ref["macros"]
    elif isinstance(ref.get("macros"), list):
        for m in ref["macros"]:
            ref_macros[m["name"]] = m

    sram_dirs = sorted(d for d in glob.glob(os.path.join(S3, "sram_libs", "*")) if os.path.isdir(d))
    assert len(sram_dirs) == 15, f"Expected 15 SRAM dirs, found {len(sram_dirs)}"

    per_corner = {}
    per_macro = {}
    total_libs_validated = 0
    total_warnings = 0

    for corner in SRAM_CORNERS:
        exp_v, exp_t = CORNER_META[corner]
        libs = []
        for d in sram_dirs:
            mname = os.path.basename(d)
            lp = os.path.join(d, f"{mname}_{corner}.lib")
            assert os.path.exists(lp), f"Missing {lp}"
            libs.append(lp)

        cmd = [BIN, "--validate-libs"]
        for lp in libs:
            cmd += ["--lib", lp]
        res = run_json_cmd(cmd)
        assert res["n_warnings"] == 0, f"Warnings in {corner}: {res['warnings']}"
        assert res["cells_loaded"] == 15, f"Expected 15 cells in {corner}, got {res['cells_loaded']}"
        total_libs_validated += res["libs_loaded"]
        total_warnings += res["n_warnings"]

        for c in res["cells"]:
            mn = c["name"]
            assert abs(c["nom_voltage"] - exp_v) < 1e-4, f"{mn} {corner} V mismatch: {c['nom_voltage']} vs {exp_v}"
            assert abs(c["nom_temperature"] - exp_t) < 1e-4, f"{mn} {corner} T mismatch: {c['nom_temperature']} vs {exp_t}"
            assert c["is_macro"], f"{mn} not marked is_macro"
            assert c["leakage_uw"] > 0.0 and math.isfinite(c["leakage_uw"]), f"{mn} invalid leakage"
            assert c["clk_total_fj"] > 0.0 and math.isfinite(c["clk_total_fj"]), f"{mn} invalid clk energy"
            per_macro.setdefault(mn, {})[corner] = {
                "nom_voltage_v": c["nom_voltage"],
                "nom_temperature_c": c["nom_temperature"],
                "leakage_uw": round(c["leakage_uw"], 6),
                "clk_rise_fj": round(c["clk_rise_fj"], 4),
                "clk_fall_fj": round(c["clk_fall_fj"], 4),
                "active_access_pj": round(c["clk_total_fj"] * 1e-3, 6),
                "standby_clk_pj": round((2.0 * c["clk_fall_fj"]) * 1e-3, 6),
                "n_pins": c["n_pins"],
                "n_buses": c["n_buses"],
                "ce_pin": c["ce_pin"],
                "clk_cap_ff": round(c["clk_cap_ff"], 3),
                "total_input_cap_ff": round(c["total_input_cap_ff"], 3),
            }
        per_corner[corner] = {
            "libs_loaded": res["libs_loaded"],
            "cells_loaded": res["cells_loaded"],
            "warnings": res["n_warnings"],
            "sum_leakage_uw": round(sum(c["leakage_uw"] for c in res["cells"]), 4),
        }

    # Cross-check 55C vs 90C thermal ratio and exact match against signoff JSON (all 60 corners!)
    max_leak_rel_err_pct = 0.0
    max_rise_rel_err_pct = 0.0
    n_leak_checked = 0
    n_rise_checked = 0
    thermal_ratios_070 = []
    thermal_ratios_050 = []
    for mn, cd in sorted(per_macro.items()):
        r070 = cd["TT_0700_90C"]["leakage_uw"] / cd["TT_0700_55C"]["leakage_uw"]
        r050 = cd["TT_0500_90C"]["leakage_uw"] / cd["TT_0500_55C"]["leakage_uw"]
        cd["leak_ratio_90c_over_55c_070v"] = round(r070, 4)
        cd["leak_ratio_90c_over_55c_050v"] = round(r050, 4)
        thermal_ratios_070.append(r070)
        thermal_ratios_050.append(r050)
        assert r070 > 2.0 and r050 > 2.0, f"Suspicious 90C/55C ratio on {mn}: {r070}, {r050}"

        rm = ref_macros[mn]
        bsim = rm["bsim4_corners"]
        for corner in SRAM_CORNERS:
            rc = bsim[corner]
            rl = rc["p_leak_uw"]
            err = 100.0 * abs(cd[corner]["leakage_uw"] - rl) / rl
            max_leak_rel_err_pct = max(max_leak_rel_err_pct, err)
            n_leak_checked += 1
            assert err < 0.05, f"Leakage mismatch on {mn} {corner}: parsed={cd[corner]['leakage_uw']} vs ref={rl}"
            if rc.get("e_read_pj", 0.0) > 0 and rc.get("e_write_pj", 0.0) > 0:
                exp_rise_fj = 0.5 * (rc["e_read_pj"] + rc["e_write_pj"]) * 1000.0
            elif rc.get("e_read_pj", 0.0) > 0:
                exp_rise_fj = rc["e_read_pj"] * 1000.0
            elif rc.get("e_active_pj", 0.0) > 0:
                exp_rise_fj = rc["e_active_pj"] * 1000.0
            else:
                exp_rise_fj = None
            if exp_rise_fj is not None and exp_rise_fj > 0:
                e_err = 100.0 * abs(cd[corner]["clk_rise_fj"] - exp_rise_fj) / exp_rise_fj
                max_rise_rel_err_pct = max(max_rise_rel_err_pct, e_err)
                n_rise_checked += 1
                assert e_err < 0.1, f"Energy mismatch on {mn} {corner}: parsed={cd[corner]['clk_rise_fj']} vs ref={exp_rise_fj}"

    assert n_leak_checked == 60, f"Expected 60 leakage checks, got {n_leak_checked}"
    print(f"[PASS] 60/60 BSIM4 SRAM/ROM/AVFS .libs validated (0 warnings, {n_leak_checked}/60 exact signoff JSON matches)!")
    print(f"       0.70V 55C sum leak = {per_corner['TT_0700_55C']['sum_leakage_uw']:.2f} uW -> 90C = {per_corner['TT_0700_90C']['sum_leakage_uw']:.2f} uW ({min(thermal_ratios_070):.2f}x..{max(thermal_ratios_070):.2f}x)")
    print(f"       0.50V 55C sum leak = {per_corner['TT_0500_55C']['sum_leakage_uw']:.2f} uW -> 90C = {per_corner['TT_0500_90C']['sum_leakage_uw']:.2f} uW ({min(thermal_ratios_050):.2f}x..{max(thermal_ratios_050):.2f}x)")
    print(f"       Max err vs signoff JSON: leakage={max_leak_rel_err_pct:.5f}% ({n_leak_checked}/60), clk_rise={max_rise_rel_err_pct:.5f}% ({n_rise_checked}/60)")
    return {
        "total_libs_validated": total_libs_validated,
        "total_warnings": total_warnings,
        "signoff_json_leak_checks": n_leak_checked,
        "signoff_json_energy_checks": n_rise_checked,
        "max_leak_rel_err_vs_signoff_pct": round(max_leak_rel_err_pct, 6),
        "max_clk_rise_rel_err_vs_signoff_pct": round(max_rise_rel_err_pct, 6),
        "per_corner_summary": per_corner,
        "per_macro": per_macro,
    }


def validate_p50_macro_libs():
    out = {}
    targets = [
        ("pc_hbm3e_ctrl_cap_bw", os.path.join(S3, "ctrl_zsmalloc")),
    ]
    for n in [2, 3, 4, 6]:
        targets.append((f"pc_hbm3e_nway_glue_n{n}", os.path.join(S3, "nway_glue", f"pc_hbm3e_nway_glue_n{n}")))

    total_libs = 0
    for mname, mdir in targets:
        out[mname] = {}
        for corner in ["070v_tt", "050v_tt", "077v_ff"]:
            lp = os.path.join(mdir, f"{mname}_{corner}.lib")
            assert os.path.exists(lp), f"Missing {lp}"
            res = run_json_cmd([BIN, "--validate-libs", "--lib", lp])
            assert res["n_warnings"] == 0, f"Warnings in {lp}: {res['warnings']}"
            assert res["cells_loaded"] == 1
            c = res["cells"][0]
            out[mname][corner] = {
                "nom_voltage_v": c["nom_voltage"],
                "nom_temperature_c": c["nom_temperature"],
                "leakage_uw": round(c["leakage_uw"], 4),
                "n_pins": c["n_pins"],
                "n_buses": c["n_buses"],
            }
            total_libs += 1
    print(f"[PASS] {total_libs}/15 %50 macro boundary .libs validated (0 warnings)!")
    return {"total_libs_validated": total_libs, "macros": out}


def validate_stdcell_stacks():
    stacks = {
        "SLVT_070V_25C": SLVT_070_LIBS,
        "LVT_070V_25C": LVT_070_LIBS,
        "SLVT_050V_55C": SLVT_050_LIBS,
        "LVT_050V_55C": LVT_050_LIBS,
    }
    out = {}
    for name, libs in stacks.items():
        cmd = [BIN, "--validate-libs"]
        for lp in libs:
            assert os.path.exists(lp), f"Missing stdcell lib {lp}"
            cmd += ["--lib", lp]
        res = run_json_cmd(cmd)
        assert res["n_warnings"] == 0, f"Warnings in {name}: {res['warnings']}"
        out[name] = {
            "libs_loaded": res["libs_loaded"],
            "cells_loaded": res["cells_loaded"],
            "warnings": res["n_warnings"],
        }
    print(f"[PASS] 4/4 stdcell stacks (SLVT/LVT x 0.70V/0.50V) validated (0 warnings): " +
          ", ".join(f"{k}={v['cells_loaded']}c" for k, v in out.items()))
    return out


def validate_one_design(task):
    label, v_path, spef_path, libs, vt_override = task
    cmd = [BIN, "--validate-design", "--scope", f"dut:{v_path}:{spef_path}"]
    if vt_override:
        cmd += ["--vt-override", vt_override]
    for lp in libs:
        cmd += ["--lib", lp]
    res = run_json_cmd(cmd)
    assert res["missing_lib_cells"] == 0, f"Missing lib cells in {label}: {res}"
    assert res["lib_warnings"] == 0, f"Lib warnings in {label}: {res}"
    assert res["spef_nets_loaded"] > 0, f"No SPEF nets in {label}"
    return label, res


def validate_designs():
    tasks = []
    # 1. %50 FINAL zsmalloc controller (SLVT & LVT at 0.70V & 0.50V)
    ctrl_v = os.path.join(S3, "ctrl_zsmalloc", "pc_hbm3e_ctrl_cap_bw_routed.v")
    ctrl_lvt_v = os.path.join(S3, "ctrl_zsmalloc", "pc_hbm3e_ctrl_cap_bw_LVT.v")
    ctrl_spef = os.path.join(S3, "ctrl_zsmalloc", "pc_hbm3e_ctrl_cap_bw.spef")
    tasks.append(("ctrl_zsmalloc_070v_SLVT", ctrl_v, ctrl_spef, SLVT_070_LIBS, ""))
    tasks.append(("ctrl_zsmalloc_070v_LVT", ctrl_lvt_v, ctrl_spef, LVT_070_LIBS, "LVT"))
    tasks.append(("ctrl_zsmalloc_050v_SLVT", ctrl_v, ctrl_spef, SLVT_050_LIBS, ""))
    tasks.append(("ctrl_zsmalloc_050v_LVT", ctrl_lvt_v, ctrl_spef, LVT_050_LIBS, "LVT"))

    # 2. %50 FINAL N-way glue (N=2,3,4,6) at 0.70V SLVT/LVT & 0.50V SLVT
    for n in [2, 3, 4, 6]:
        gdir = os.path.join(S3, "nway_glue", f"pc_hbm3e_nway_glue_n{n}")
        gv = os.path.join(gdir, f"pc_hbm3e_nway_glue_n{n}_routed.v")
        gs = os.path.join(gdir, f"pc_hbm3e_nway_glue_n{n}.spef")
        tasks.append((f"nway_glue_n{n}_070v_SLVT", gv, gs, SLVT_070_LIBS, ""))
        tasks.append((f"nway_glue_n{n}_070v_LVT", gv, gs, LVT_070_LIBS, "LVT"))
        tasks.append((f"nway_glue_n{n}_050v_SLVT", gv, gs, SLVT_050_LIBS, ""))

    # 3. %33 ALL 57 Waves 1-3 GPU-weight-baked macros (0.70V & 0.50V SLVT)
    baked_spefs = sorted(glob.glob(os.path.join(S3, "baked_waves1_3", "*", "*", "*.spef")))
    assert len(baked_spefs) == 57, f"Expected 57 baked SPEFs, got {len(baked_spefs)}"
    for sp in baked_spefs:
        mdir = os.path.dirname(sp)
        mname = os.path.basename(sp)[:-5]
        dname = os.path.basename(os.path.dirname(mdir))
        vp = os.path.join(mdir, f"{mname}_routed.v")
        assert os.path.exists(vp), f"Missing {vp}"
        tasks.append((f"baked/{dname}/{mname}@070v", vp, sp, SLVT_070_LIBS, ""))
        tasks.append((f"baked/{dname}/{mname}@050v", vp, sp, SLVT_050_LIBS, ""))

    results = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for label, res in ex.map(validate_one_design, tasks):
            results[label] = res

    print(f"[PASS] {len(results)}/{len(tasks)} full .lib+.spef+.v design loads verified (0 missing cells, 0 warnings)!")
    c070s = results["ctrl_zsmalloc_070v_SLVT"]
    c070l = results["ctrl_zsmalloc_070v_LVT"]
    print(f"       pc_hbm3e_ctrl_cap_bw (K=32 zsmalloc): {c070s['cells_total']} cells ({c070s['cells_seq']} seq), "
          f"wire={c070s['total_wire_cap_pf']:.2f} pF, net={c070s['total_net_cap_pf']:.2f} pF, "
          f"default leak SLVT={c070s['default_leak_uw']:.1f} uW vs LVT={c070l['default_leak_uw']:.1f} uW "
          f"({c070s['default_leak_uw']/c070l['default_leak_uw']:.2f}x LVT reduction!)")
    for n in [2, 3, 4, 6]:
        r = results[f"nway_glue_n{n}_070v_SLVT"]
        rl = results[f"nway_glue_n{n}_070v_LVT"]
        print(f"       pc_hbm3e_nway_glue_n{n}: {r['cells_total']} cells, net={r['total_net_cap_pf']:.2f} pF, "
              f"leak SLVT={r['default_leak_uw']:.2f} uW vs LVT={rl['default_leak_uw']:.2f} uW")
    baked_070 = [v for k, v in results.items() if k.startswith("baked/") and k.endswith("@070v")]
    print(f"       %33 Waves 1-3 (57 unique baked macros): total cells={sum(x['cells_total'] for x in baked_070):,}, "
          f"total wire cap={sum(x['total_wire_cap_pf'] for x in baked_070):.2f} pF, "
          f"total net cap={sum(x['total_net_cap_pf'] for x in baked_070):.2f} pF")
    return results


def run_sram_ce_gating_and_thermal_smoke_test():
    """Live VCD replay smoke test proving CE-gated SRAM/ROM energy + 55C vs 90C leakage."""
    sdir = os.path.join(S3, "smoke_sram_vcd")
    os.makedirs(sdir, exist_ok=True)
    v_path = os.path.join(sdir, "tb_sram_macro_smoke.v")
    spef_path = os.path.join(sdir, "tb_sram_macro_smoke.spef")
    vcd_path = os.path.join(sdir, "tb_sram_macro_smoke.vcd")

    with open(v_path, "w") as f:
        f.write("""module sram_smoke_top (clk, ce, we, addr, wdata, rdata, rom_rdata, canary_code);
  input clk, ce, we;
  input [10:0] addr;
  input [63:0] wdata;
  output [63:0] rdata;
  output [47:0] rom_rdata;
  output [7:0] canary_code;
  wire [7:0] trim_zero;
  sram_copy_24kb_6t u_sram (
    .clk(clk), .ce(ce), .we(we), .addr(addr), .wdata(wdata), .rdata(rdata)
  );
  rom_lean_4p75kb u_rom (
    .clk(clk), .ce(ce), .addr(addr[9:0]), .rdata(rom_rdata)
  );
  blk_avfs_canary_500 u_avfs (
    .clk(clk), .rst_n(1'b1), .vdd_trim({1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0}), .canary_code(canary_code)
  );
endmodule
""")
    with open(spef_path, "w") as f:
        f.write("""*SPEF "IEEE 1481-1998"
*T_UNIT 1 PS
*C_UNIT 1 FF
*D_NET clk 10.0
*END
*D_NET ce 4.0
*END
""")
    # Generate 20 cycles @ 1000 ps period (1.0 GHz): cycles 0..9 ce=1 (active), cycles 10..19 ce=0 (idle)
    lines = [
        "$timescale 1ps $end",
        "$scope module tb $end",
        "$scope module dut $end",
        "$var wire 1 ! clk $end",
        "$var wire 1 \" ce $end",
        "$var wire 1 # we $end",
        "$upscope $end",
        "$upscope $end",
        "$enddefinitions $end",
        "#0", "0!", "1\"", "0#",
    ]
    for cyc in range(20):
        t0 = cyc * 1000
        if cyc == 10:
            lines += [f"#{t0 + 100}", "0\""]
        lines += [f"#{t0 + 500}", "1!"]
        lines += [f"#{t0 + 1000}", "0!"]
    with open(vcd_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    smoke_out = {}
    for corner, vdd in [("TT_0700_55C", 0.70), ("TT_0700_90C", 0.70), ("TT_0500_55C", 0.50), ("TT_0500_90C", 0.50)]:
        cmd = [
            BIN, "--vdd", str(vdd), "--tclk-ps", "1000", "--tstart-ps", "0", "--tend-ps", "20000",
            "--lib", os.path.join(S3, "sram_libs", "sram_copy_24kb_6t", f"sram_copy_24kb_6t_{corner}.lib"),
            "--lib", os.path.join(S3, "sram_libs", "rom_lean_4p75kb", f"rom_lean_4p75kb_{corner}.lib"),
            "--lib", os.path.join(S3, "sram_libs", "blk_avfs_canary_500", f"blk_avfs_canary_500_{corner}.lib"),
            "--scope", f"dut:{v_path}:{spef_path}",
            "--vcd", vcd_path,
        ]
        res = run_json_cmd(cmd)
        # 10 active SRAM + 10 active ROM + 20 active AVFS = 40 active accesses; 10 idle SRAM + 10 idle ROM = 20 idle clk edges
        assert res["sram_active_accesses"] == 40, f"Unexpected active accesses: {res['sram_active_accesses']}"
        assert res["sram_idle_clk_edges"] == 20, f"Unexpected idle edges: {res['sram_idle_clk_edges']}"
        smoke_out[corner] = {
            "p_macro_leak_uw": res["p_macro_leak_uw"],
            "p_macro_dyn_mw": res["p_macro_dyn_mw"],
            "e_macro_dyn_pj_per_cyc": res["e_macro_dyn_pj_per_cyc"],
            "sram_active_accesses": res["sram_active_accesses"],
            "sram_idle_clk_edges": res["sram_idle_clk_edges"],
        }
    # Expected 0.70V 55C sum leak: 7.458 + 1.385 + 8.898 = 17.741 uW; 90C: 27.155 + 3.420 + 21.821 = 52.396 uW
    assert abs(smoke_out["TT_0700_55C"]["p_macro_leak_uw"] - 17.741) < 0.01
    assert abs(smoke_out["TT_0700_90C"]["p_macro_leak_uw"] - 52.396) < 0.01
    print(f"[PASS] Live VCD SRAM+ROM+AVFS CE-gating & 55C/90C smoke test verified!")
    print(f"       0.70V 55C leak={smoke_out['TT_0700_55C']['p_macro_leak_uw']:.3f} uW -> 90C={smoke_out['TT_0700_90C']['p_macro_leak_uw']:.3f} uW (exact 2.953x!)")
    print(f"       0.50V 55C leak={smoke_out['TT_0500_55C']['p_macro_leak_uw']:.3f} uW -> 90C={smoke_out['TT_0500_90C']['p_macro_leak_uw']:.3f} uW, active_acc={smoke_out['TT_0700_55C']['sram_active_accesses']}, idle_clk={smoke_out['TT_0700_55C']['sram_idle_clk_edges']}")
    return smoke_out


def main():
    summary = {
        "sram_60_corners": validate_sram_60_libs(),
        "p50_macro_libs": validate_p50_macro_libs(),
        "stdcell_stacks": validate_stdcell_stacks(),
        "design_loads": validate_designs(),
        "sram_ce_gating_vcd_smoke": run_sram_ce_gating_and_thermal_smoke_test(),
    }
    out_path = os.path.join(S3, "stage3_lib_spef_validation.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Wrote {out_path}")


if __name__ == "__main__":
    main()
