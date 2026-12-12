#!/usr/bin/env python3
"""Characterize full 0.50 V signoff suite across {RVT, LVT, SLVT} x {TT_0500_55C, SS_0500_85C} (6 corners):
  1. All 21 custom GDS cells -> /home/matt/eda/fc_signoff/cells/lib/v5_custom_cells_<VT>_<CORNER>.lib
  2. All 103 instantiated ASAP7 std cells -> /home/matt/eda/fc_signoff/cells/lib/asap7_used71_<VT>_<CORNER>.lib
  3. OpenROAD/OpenSTA smoke tests (21-cell custom + 103-cell std + live w1_v6_eco_32x288.spef native 0.50V STA!)
  4. Merges all 6 new 0.50V corners cleanly into /home/matt/eda/fc_signoff/cells/cell_lib_manifest.json!
"""
import concurrent.futures
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/cells/scripts")
import char_17_cells as ch
import add_v6_cells_to_21_libs as v6
import extract_and_char_asap7_71 as e71
import validate_and_manifest as val

ROOT_DIR = Path("/home/matt/eda/fc_signoff/cells")
CORNERS_0500 = [
    ("RVT",  "TT_0500_55C"), ("RVT",  "SS_0500_85C"),
    ("LVT",  "TT_0500_55C"), ("LVT",  "SS_0500_85C"),
    ("SLVT", "TT_0500_55C"), ("SLVT", "SS_0500_85C"),
]


def char_custom_21_one(args):
    """Run full 17+4 = 21 custom cell characterization for one 0.50V corner."""
    vt, corner_tag, cal, aud, raw_subs = args
    # 1. Run base 17 cells (with on-track SRAM8T already in PEX_DIR!)
    base_res = ch.characterize_one_corner((vt, corner_tag, cal, aud, raw_subs))
    key = f"{vt}_{corner_tag}"
    # 2. Append 4 v6 cells (LAT_H/L_QUAD, TCFF_QUAD, PG_HDR_16F_LVT) + ontrack SRAM8T refresh
    sub5 = {cn: raw_subs[cn] for cn in ("SRAM8T_1F_BIT_CUST", "LAT_H_1F_QUAD_CUST", "LAT_L_1F_QUAD_CUST", "TCFF_1F_QUAD_CUST", "PG_HDR_16F_LVT_CUST")}
    _, v6_met = v6.update_one_corner((key, base_res, cal, aud, sub5))
    base_res["cells"].update(v6_met)
    return key, base_res


def main():
    t0 = time.perf_counter()
    cal = json.loads(ch.CAL_PATH.read_text())
    aud = json.loads(ch.AUD_PATH.read_text())
    raw_custom = {cn: (ch.PEX_DIR / f"{cn}_pex.sp").read_text() for cn in aud}

    # --- WAVE 1: 21 Custom Cells x 6 corners at 0.50V (6 workers <= 8 cap!) ---
    print("=== WAVE 1: Characterizing 21 Custom Cells x 6 Corners at 0.50V (6 workers) ===", flush=True)
    csum = json.loads((ROOT_DIR / "char_summary.json").read_text())
    jobs1 = [(vt, ct, cal, aud, raw_custom) for vt, ct in CORNERS_0500]
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for key, res in ex.map(char_custom_21_one, jobs1):
            csum[key] = res
    (ROOT_DIR / "char_summary.json").write_text(json.dumps(csum, indent=2))
    print(f"Wave 1 done in {time.perf_counter()-t0:.1f}s!\n", flush=True)

    # --- WAVE 2: All 103 ASAP7 Standard Cells x 6 corners at 0.50V (6 workers <= 8 cap!) ---
    t1 = time.perf_counter()
    print("=== WAVE 2: Characterizing 103 ASAP7 Std Cells x 6 Corners at 0.50V (6 workers) ===", flush=True)
    meta103 = json.loads(e71.META_PATH.read_text())
    assert len(meta103) == 103, f"Expected 103 ASAP7 std cells, got {len(meta103)}"
    raw_std103 = {cn: (e71.PEX71_DIR / f"{cn}_pex.sp").read_text() for cn in meta103}
    std_sum = json.loads((ROOT_DIR / "asap7_used71_summary.json").read_text())

    jobs2 = [(f"{vt}_{ct}", cal, meta103, raw_std103) for vt, ct in CORNERS_0500]
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for key, res in ex.map(e71.char_one_subvt_corner, jobs2):
            std_sum[key] = res
    (ROOT_DIR / "asap7_used71_summary.json").write_text(json.dumps(std_sum, indent=2))
    print(f"Wave 2 done in {time.perf_counter()-t1:.1f}s!\n", flush=True)

    # --- WAVE 3: OpenROAD/OpenSTA Validation (21-cell custom + 103-cell std + w1_v6_eco_32x288.spef!) ---
    print("=== WAVE 3: OpenROAD/OpenSTA Validation at 0.50V ===", flush=True)
    man_p = ROOT_DIR / "cell_lib_manifest.json"
    man = json.loads(man_p.read_text())

    all_ok = True
    for vt, ct in CORNERS_0500:
        key = f"{vt}_{ct}"
        cinfo = csum[key]
        sinfo = std_sum[key]
        cp = Path(cinfo["lib_path"])
        sp = Path(sinfo["lib_path_wsl"])

        # 3a. 21-cell custom smoke test
        sr = val.run_sta_21_smoke(cp, vt, ct, cinfo["fo4_inv2f_ps"])
        # 3b. 103-cell std + 21-cell custom combined load check
        tcl = f"""
read_lef /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef
read_lef /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef
read_lef /home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef
read_liberty {sp}
read_liberty {cp}
puts "STD103_0500_OK_{key}"
"""
        p = subprocess.run([val.OR_BIN, "-exit"], input=tcl, capture_output=True, text=True, timeout=60)
        out = p.stdout + "\n" + p.stderr
        warns = [ln.strip() for ln in out.splitlines() if "[ERROR" in ln or ("STA-" in ln and "[WARNING" in ln)]
        std_ok = (p.returncode == 0 and f"STD103_0500_OK_{key}" in out and len(warns) == 0)

        # 3c. Live full-block native 0.50V OpenSTA on hardened w1_v6_eco_32x288.spef!
        vclk = 6000.0 if vt == "RVT" else 4000.0
        wr = val.run_w1_native_spef_sta(key, [sp], cp, vclk)

        ok_i = sr["ok"] and std_ok and wr["ok"]
        all_ok = all_ok and ok_i
        print(f"  [{'PASS' if ok_i else 'FAIL'}] {key:16s} | cust21_ok={sr['ok']} std103_ok={std_ok} | "
              f"w1_SPEF_crit={wr['w1_spef_crit_arrival_ps']:8.2f}ps | w1_P_lk={wr['w1_leakage_uW']}uW | errs={wr['n_errors']}", flush=True)

        # Update manifest dicts
        man["libraries"][vt][ct] = {
            "lib_path_wsl": str(cp), "vdd_V": cinfo["vdd"], "temp_C": cinfo["temp_c"], "process": cinfo["proc"],
            "fo4_inv2f_ps": cinfo["fo4_inv2f_ps"], "slew_axis_ps": cinfo["slew_axis_ps"],
            "opensta_smoke_ok": sr["ok"], "opensta_warnings": sr["n_lib_warnings"], "cells": cinfo["cells"],
        }
        man["asap7_used71_subvt_libraries"][key] = {
            "vt": vt, "corner": ct, "vdd_V": sinfo["vdd"], "temp_C": sinfo["temp_c"],
            "lib_path_wsl": str(sp), "n_cells": 103,
            "cell_naming": "Exact _ASAP7_75t_R names preserved for zero-edit OpenSTA corner swapping",
            "fo4_invx1_ps": sinfo["fo4_invx1_ps"], "slew_axis_ps": sinfo["slew_axis_ps"],
            "opensta_load_ok": std_ok, "sample_cells": sinfo["sample_cells"],
        }
        man["w1_v6_eco_native_spef_opensta"][key] = wr
        man["opensta_smoke_results"][key] = sr

    man["n_custom_corners_ready"] = sum(len(v) for v in man["libraries"].values())
    man["n_asap7_std_subvt_corners_ready"] = len(man["asap7_used71_subvt_libraries"])
    man["all_opensta_smoke_pass"] = man["all_opensta_smoke_pass"] and all_ok
    man_p.write_text(json.dumps(man, indent=2))
    print(f"\n0.50V SUITE COMPLETE in {time.perf_counter()-t0:.1f}s! "
          f"(Custom: {man['n_custom_corners_ready']} corners x 21 cells; Std: {man['n_asap7_std_subvt_corners_ready']} sub-Vt corners x 103 cells; ALL_PASS={all_ok})", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
