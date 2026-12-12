#!/usr/bin/env python3
"""Extract 2.5D PEX & Characterize the 32 Additional ASAP7 Standard Cells across all 8 Sub-Vt Corners
and merge them cleanly into /home/matt/eda/fc_signoff/cells/lib/asap7_used71_<VT>_<CORNER>.lib
(preserving exact filenames -> 103 ASAP7 std cells total in each sub-Vt .lib!).
"""
import concurrent.futures
import json
import re
import subprocess
import sys
import time
from pathlib import Path
import klayout.db as db

sys.path.insert(0, "/home/matt/eda/fc_signoff/cells/scripts")
import calibrate_pex_pdk as calmod
import char_17_cells as ch
import extract_and_char_asap7_71 as e71

ROOT_DIR = Path("/home/matt/eda/fc_signoff/cells")
MISS_PATH = ROOT_DIR / "v6_eco_missing32_cells.json"
OR_BIN = "/home/matt/eda/openroad_env/bin/openroad"


def char_32_for_one_corner(args):
    full_tag, cal, meta32, raw_subs32, sinfo = args
    t0 = time.perf_counter()
    vt, proc, vdd, tc = sinfo["vt"], sinfo["proc"], sinfo["vdd"], sinfo["temp_c"]
    slews, fo4_ps = sinfo["slew_axis_ps"], sinfo["fo4_invx1_ps"]
    mp = cal["corners"][vt][proc]
    cin_3d = cal["unified_params"].get("cin_3d_factor", 1.45)

    lp = Path(sinfo["lib_path_wsl"])
    txt = lp.read_text()

    # Strip any prior copies of these 32 cells if re-running (idempotent!)
    for cname in meta32:
        m = re.search(rf"\n  cell \({re.escape(cname)}\) \{{", txt)
        if m:
            d = 0
            for j in range(m.end() - 1, len(txt)):
                if txt[j] == "{": d += 1
                elif txt[j] == "}":
                    d -= 1
                    if d == 0:
                        txt = txt[:m.start()] + txt[j+1:]
                        break

    # Parse existing delay_5x5_t* templates so we reuse existing ones & only add new load grids!
    load_key_map = {}
    max_tid = -1
    for m in re.finditer(r'lu_table_template\s*\(delay_5x5_t(\d+)\)\s*\{([^}]*)\}', txt, re.S):
        tid = int(m.group(1))
        max_tid = max(max_tid, tid)
        m2 = re.search(r'index_2\s*\(\s*"([^"]+)"\s*\)', m.group(2))
        if m2:
            lk = tuple(round(float(x.strip()), 4) for x in m2.group(1).split(","))
            load_key_map[lk] = tid

    slew_str = ", ".join(f"{s:.4g}" for s in slews)
    new_tpl_blocks = []
    for cname, info in sorted(meta32.items()):
        lk = tuple(round(x, 4) for x in info["load_5"])
        if lk not in load_key_map:
            max_tid += 1
            load_key_map[lk] = max_tid
            ld_str = ", ".join(f"{c:.4g}" for c in lk)
            new_tpl_blocks.append(
                f'  lu_table_template (delay_5x5_t{max_tid}) {{\n'
                f'    variable_1 : input_net_transition;\n'
                f'    variable_2 : total_output_net_capacitance;\n'
                f'    index_1 ("{slew_str}");\n'
                f'    index_2 ("{ld_str}");\n'
                f'  }}\n'
                f'  power_lut_template (power_5x5_t{max_tid}) {{\n'
                f'    variable_1 : input_transition_time;\n'
                f'    variable_2 : total_output_net_capacitance;\n'
                f'    index_1 ("{slew_str}");\n'
                f'    index_2 ("{ld_str}");\n'
                f'  }}'
            )

    new_cell_chunks = []
    for cname, info in sorted(meta32.items()):
        sub = ch.prep_subckt(raw_subs32[cname], mp["c_pex_scale"], mp["c_gate_fin_ff"])
        sname = f"{cname.lower()}_pex"
        in_pins = info["in_pins"]
        out_pin = info["out_pin"]
        loads = info["load_5"]
        tid = load_key_map[tuple(round(x, 4) for x in loads)]
        dtpl, ptpl = f"delay_5x5_t{tid}", f"power_5x5_t{tid}"

        if len(in_pins) == 1:
            sts = [{in_pins[0]: 0}, {in_pins[0]: 1}]
        else:
            sts = [
                {p: 0 for p in in_pins},
                {p: 1 for p in in_pins},
                {p: (i % 2) for i, p in enumerate(in_pins)},
                {p: ((i + 1) % 2) for i, p in enumerate(in_pins)},
            ]
        lk = ch.measure_comb_dc_leakage(sub, sname, mp, vdd, tc, in_pins, [out_pin], sts)
        caps = ch.measure_input_caps(sub, sname, mp, vdd, tc, in_pins, [out_pin], cin_3d, sts[0], slews[1])

        arcs = {}
        for p in in_pins:
            sv = info["sens_vecs"][p]
            arcs[p] = ch.char_comb_arc_5x5(
                sub, sname, mp, vdd, tc, in_pins, [out_pin],
                toggle_pin=p, fixed_in=sv["fixed"], meas_out=out_pin,
                out_is_inverting=sv["inverting"], slews=slews, loads=loads,
                fo4_ps=fo4_ps, leak_pw=lk["avg_pw"], batch_loads=True
            )

        lines = [
            f"  cell ({cname}) {{",
            f"    area : {info['area']:.5f};",
            '    pg_pin (VDD) { direction : input; pg_type : primary_power; voltage_name : "VDD"; }',
            '    pg_pin (VSS) { direction : input; pg_type : primary_ground; voltage_name : "VSS"; }',
            f"    leakage_power () {{ value : {lk['avg_pw']:.3f}; related_pg_pin : VDD; }}",
        ]
        for pn in in_pins:
            cavg, cr, cf = caps[pn]
            lines += [
                f"    pin ({pn}) {{",
                "      direction : input;",
                "      related_power_pin : VDD;",
                "      related_ground_pin : VSS;",
                f"      capacitance : {cavg:.4f};",
                f"      rise_capacitance : {cr:.4f};",
                f"      fall_capacitance : {cf:.4f};",
                "    }",
            ]
        lines += [
            f"    pin ({out_pin}) {{",
            "      direction : output;",
            f'      function : "{info["function"]}";',
            '      power_down_function : "(!VDD) + (VSS)";',
            "      related_power_pin : VDD;",
            "      related_ground_pin : VSS;",
            f"      max_capacitance : {info['max_capacitance']:.2f};",
        ]
        for pn in in_pins:
            sense = info["timing_sense"].get(pn, "non_unate")
            arc = arcs[pn]
            lines += [
                "      timing () {",
                f'        related_pin : "{pn}";',
                f"        timing_sense : {sense};",
                "        timing_type : combinational;",
                f"        cell_rise ({dtpl}) {{ {ch.fmt_tbl_5x5(arc['cell_rise'])} }}",
                f"        cell_fall ({dtpl}) {{ {ch.fmt_tbl_5x5(arc['cell_fall'])} }}",
                f"        rise_transition ({dtpl}) {{ {ch.fmt_tbl_5x5(arc['rise_transition'])} }}",
                f"        fall_transition ({dtpl}) {{ {ch.fmt_tbl_5x5(arc['fall_transition'])} }}",
                "      }",
                "      internal_power () {",
                f'        related_pin : "{pn}";',
                "        related_pg_pin : VDD;",
                f"        rise_power ({ptpl}) {{ {ch.fmt_tbl_5x5(arc['rise_power'])} }}",
                f"        fall_power ({ptpl}) {{ {ch.fmt_tbl_5x5(arc['fall_power'])} }}",
                "      }",
            ]
        lines += ["    }", "  }\n"]
        new_cell_chunks.append("\n".join(lines))

    # Insert any new templates right before waveform_template_5x17
    if new_tpl_blocks:
        anchor = "  lu_table_template (waveform_template_5x17)"
        idx = txt.find(anchor)
        assert idx > 0
        txt = txt[:idx] + "\n".join(new_tpl_blocks) + "\n" + txt[idx:]

    # Insert all 32 new cell blocks right before final "}"
    last_brace = txt.rfind("}")
    txt = txt[:last_brace].rstrip() + "\n\n" + "\n".join(new_cell_chunks) + "}\n"
    lp.write_text(txt)

    # Verify exact 103 cells & OpenROAD read_liberty zero warnings!
    found = re.findall(r"cell \((\w+)\)", txt)
    assert len(found) == 103, f"{lp.name} has {len(found)} cells, expected 103!"
    cp = ROOT_DIR / "lib" / f"v5_custom_cells_{full_tag}.lib"
    tcl = f"""
read_lef /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef
read_lef /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef
read_lef /home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef
read_liberty {lp}
read_liberty {cp}
puts "STD103_OK_{full_tag}"
"""
    p = subprocess.run([OR_BIN, "-exit"], input=tcl, capture_output=True, text=True, timeout=60)
    out = p.stdout + "\n" + p.stderr
    warns = [ln.strip() for ln in out.splitlines() if "[ERROR" in ln or ("STA-" in ln and "[WARNING" in ln)]
    ok = (p.returncode == 0 and f"STD103_OK_{full_tag}" in out and len(warns) == 0)
    assert ok, f"OpenROAD smoke FAILED on {lp.name}: {warns[:5]}"
    print(f"  [103-CELL PASS] {lp.name:36s} | +32 cells (+{len(new_tpl_blocks)} tpls) | warns=0 | {time.perf_counter()-t0:.1f}s", flush=True)
    return full_tag, len(found)


def main():
    t0 = time.perf_counter()
    miss32 = json.loads(MISS_PATH.read_text())["missing_32_cells"]
    print(f"Extracting & verifying 32 additional ASAP7 std cells...", flush=True)
    meta32 = e71.parse_official_cell_meta(miss32)

    ly = db.Layout()
    ly.read(e71.ASAP7_GDS)
    raw_subs32 = {}
    for cname in miss32:
        cell = ly.cell(cname)
        assert cell is not None, f"Missing {cname} in GDS!"
        info = meta32[cname]
        ports = info["in_pins"] + [info["out_pin"], "VDD", "VSS"]
        pex = calmod.extract_pex_fixed(ly, cell, cname, pin_order=ports, c_pex_scale=1.0)
        assert "net_nc" not in pex["pex_subckt"], f"Unconnected net_nc in {cname}!"
        (e71.PEX71_DIR / f"{cname}_pex.sp").write_text(pex["pex_subckt"])
        raw_subs32[cname] = pex["pex_subckt"]
        info["n_nfet"] = pex["n_nfet"]
        info["n_pfet"] = pex["n_pfet"]
        info["tot_sig_cap_ff"] = pex["tot_sig_cap_ff"]
        info["sens_vecs"] = e71.find_sensitizing_vectors(info["in_pins"], info["function"])

    # Verify all 32 cells at 0.70V RVT TT
    cal = json.loads(ch.CAL_PATH.read_text())
    mp_rvt = cal["corners"]["RVT"]["TT"]
    fails = []
    errs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for cn, r in ex.map(e71.verify_one_cell_070, [(cn, meta32[cn], raw_subs32[cn], mp_rvt) for cn in miss32]):
            meta32[cn]["verify_070"] = r
            if not r["ok"]:
                fails.append((cn, r))
            elif r["td_sim"] is not None and r["td_ref"] is not None:
                errs.append(abs(r["td_sim"] - r["td_ref"]) / r["td_ref"] * 100.0)
    print(f"  0.70V Verification: {len(miss32)-len(fails)}/{len(miss32)} PASS | 32-cell delay MAE={sum(errs)/len(errs):.2f}% | fails={fails}", flush=True)
    assert not fails, f"32-cell verify failed: {fails}"

    # Merge into metadata JSON
    meta_all = json.loads(e71.META_PATH.read_text())
    meta_all.update(meta32)
    e71.META_PATH.write_text(json.dumps(meta_all, indent=2))

    # Characterize 32 cells across all 8 sub-Vt corners in parallel (8 workers!)
    std_sum = json.loads((ROOT_DIR / "asap7_used71_summary.json").read_text())
    jobs = [(ft, cal, meta32, raw_subs32, sinfo) for ft, sinfo in sorted(std_sum.items())]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for ft, ncells in ex.map(char_32_for_one_corner, jobs):
            std_sum[ft]["n_cells"] = ncells

    (ROOT_DIR / "asap7_used71_summary.json").write_text(json.dumps(std_sum, indent=2))

    # Update manifest JSON on WSL
    man_p = ROOT_DIR / "cell_lib_manifest.json"
    man = json.loads(man_p.read_text())
    man["n_asap7_std_cells_subvt"] = len(meta_all)
    for ft in std_sum:
        man["asap7_used71_subvt_libraries"][ft]["n_cells"] = 103
    man["pex_calibration_vs_official_asap7_pdk"]["asap7_used71_070v_verification"]["functional_pass"] = f"{len(meta_all)}/{len(meta_all)}"
    man["pex_calibration_vs_official_asap7_pdk"]["asap7_used71_070v_verification"]["addendum_32_cells_delay_mae_pct"] = round(sum(errs)/len(errs), 2)
    man_p.write_text(json.dumps(man, indent=2))
    print(f"\nALL 32 ADDITIONAL CELLS MERGED INTO ALL 8 SUB-VT .LIBS (103/103 CELLS, 0 WARNINGS) in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
