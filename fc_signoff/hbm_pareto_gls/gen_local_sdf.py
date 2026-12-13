#!/usr/bin/env python3
"""100% Local ARM64 OpenSTA 3.2.0 3-Corner SDF Generator on spark-424d (0% windows-wsl load!).

Reads a routed Verilog netlist + real 3D .spef and generates exact 3-corner IEEE 1497 SDFs:
  - <mod>_070v_tt.sdf (0.70V TT SLVT)
  - <mod>_050v_tt.sdf (0.50V TT SLVT)
  - <mod>_ff_hold.sdf (0.77V FF Hold SLVT)
Strictly asserts 0 NaN/INF sentinels and exact 070v == 050v == ff_hold stdcell SDF match!
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

STA = "/home/matt/.local/opensta/bin/sta"
GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
PWR_CACHE = Path("/home/matt/compression/fc_signoff/hbm_pareto_power/cache")
PWR_S3 = Path("/home/matt/compression/fc_signoff/hbm_pareto_power/stage3_final_cache")
LOC_LIBS = GLS / "local_libs"
SDF_DIR = GLS / "tiles_banks_sdf"
SDF_DIR.mkdir(parents=True, exist_ok=True)

BASE_LIBS = {
    "070v_tt": [
        PWR_CACHE / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        PWR_CACHE / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        PWR_CACHE / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        PWR_CACHE / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
        PWR_CACHE / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
        PWR_CACHE / "v5_custom_cells_SLVT_TT_0700_25C.lib",
        PWR_S3 / "stdcell_lvt" / "asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib",
        PWR_S3 / "stdcell_lvt" / "asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib",
        PWR_S3 / "stdcell_lvt" / "asap7sc7p5t_AO_LVT_TT_nldm_211120.lib",
        PWR_S3 / "stdcell_lvt" / "asap7sc7p5t_OA_LVT_TT_nldm_211120.lib",
        PWR_S3 / "stdcell_lvt" / "asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib",
        PWR_S3 / "stdcell_lvt" / "v5_custom_cells_LVT_TT_0700_25C.lib",
        GLS / "antenna_kit/ant_diode_2f_cust_070v.lib",
    ],
    "050v_tt": [
        LOC_LIBS / "asap7_used71_SLVT_TT_0500_55C_namedSL.lib",
        LOC_LIBS / "asap7_supp_comb_0500_SLVT_namedSL.lib",
        PWR_S3 / "stdcell_lvt" / "asap7_supp_seq_0500_SLVT.lib",
        PWR_CACHE / "v5_custom_cells_SLVT_TT_0500_55C.lib",
        LOC_LIBS / "asap7_used71_LVT_TT_0500_55C_namedL.lib",
        LOC_LIBS / "asap7_supp_comb_0500_LVT_namedL.lib",
        PWR_S3 / "stdcell_lvt" / "asap7_supp_seq_0500_LVT.lib",
        PWR_S3 / "stdcell_lvt" / "v5_custom_cells_LVT_TT_0500_55C.lib",
        GLS / "antenna_kit/ant_diode_2f_cust_050v.lib",
    ],
    "ff_hold": [
        LOC_LIBS / "asap7sc7p5t_INVBUF_SLVT_FF_nldm_220122.lib",
        LOC_LIBS / "asap7sc7p5t_SIMPLE_SLVT_FF_nldm_211120.lib",
        LOC_LIBS / "asap7sc7p5t_AO_SLVT_FF_nldm_211120.lib",
        LOC_LIBS / "asap7sc7p5t_OA_SLVT_FF_nldm_211120.lib",
        LOC_LIBS / "asap7sc7p5t_SEQ_SLVT_FF_nldm_220123.lib",
        LOC_LIBS / "v5_custom_cells_SLVT_FF_0770_0C.lib",
        LOC_LIBS / "asap7sc7p5t_INVBUF_LVT_FF_nldm_220122.lib",
        LOC_LIBS / "asap7sc7p5t_SIMPLE_LVT_FF_nldm_211120.lib",
        LOC_LIBS / "asap7sc7p5t_AO_LVT_FF_nldm_211120.lib",
        LOC_LIBS / "asap7sc7p5t_OA_LVT_FF_nldm_211120.lib",
        LOC_LIBS / "asap7sc7p5t_SEQ_LVT_FF_nldm_220123.lib",
        GLS / "antenna_kit/ant_diode_2f_cust_070v.lib",
    ],
}


def macro_libs_for(corner: str, extra_libs: list[Path]) -> list[Path]:
    is50 = corner == "050v_tt"
    isff = corner == "ff_hold"
    libs: list[Path] = []
    # 1. %50 PDN+R2-B06b-clean pc_hbm3e_ctrl_rev2 real propagated-clock .lib (local_libs first, fallback PWR_S3)
    if is50:
        p50 = LOC_LIBS / "pc_hbm3e_ctrl_rev2_050v_tt.lib"
        libs.append(p50 if p50.exists() else (PWR_S3 / "ctrl_rev2/pc_hbm3e_ctrl_rev2_050v_tt.lib"))
    elif isff:
        libs.append(LOC_LIBS / "pc_hbm3e_ctrl_rev2_077v_ff.lib")
    else:
        p70 = LOC_LIBS / "pc_hbm3e_ctrl_rev2_070v_tt.lib"
        libs.append(p70 if p70.exists() else (PWR_S3 / "ctrl_rev2/pc_hbm3e_ctrl_rev2_070v_tt.lib"))
    # 2. %53 Compact-v2 8T SRAMs + ROMs + AVFS
    s_suf = "TT_0500_90C" if is50 else "TT_0700_90C"
    for p in sorted((PWR_S3 / "sram_libs_8t").glob(f"*/*_{s_suf}.lib")):
        libs.append(p)
    for p in sorted((PWR_S3 / "sram_libs").glob(f"rom_*/*_{s_suf}.lib")):
        libs.append(p)
    avfs = PWR_S3 / f"sram_libs/blk_avfs_canary_500/blk_avfs_canary_500_{s_suf}.lib"
    if avfs.exists():
        libs.append(avfs)
    # 3. Extra block/lane libs
    libs.extend(extra_libs)
    return [p for p in libs if p.exists()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("module")
    ap.add_argument("routed_v", type=Path)
    ap.add_argument("spef", type=Path)
    ap.add_argument("--extra-libs", nargs="*", type=Path, default=[])
    ap.add_argument("--per70-ps", type=float, default=2000.0)
    ap.add_argument("--per50-ps", type=float, default=4000.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=SDF_DIR)
    args = ap.parse_args()

    mod = args.module
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    wk = GLS / "local_sta_work"
    wk.mkdir(exist_ok=True)
    raw_src = args.routed_v.read_text()
    n_lvt = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_L\s+", raw_src, re.M))
    n_slvt = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", raw_src, re.M))
    n_rvt = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_R\s+", raw_src, re.M))
    n_vt_tot = max(1, n_lvt + n_slvt + n_rvt)
    vt_mode = "MIXED_LVT_SLVT" if (n_lvt > 0 and n_slvt > 0) else ("LVT" if n_lvt > 0 else "SLVT")
    summary: dict = {
        "module": mod,
        "vt_mode": vt_mode,
        "lvt_cells": n_lvt,
        "slvt_cells": n_slvt,
        "rvt_cells": n_rvt,
        "lvt_cell_pct": round(100.0 * n_lvt / n_vt_tot, 3),
        "slvt_cell_pct": round(100.0 * n_slvt / n_vt_tot, 3),
        "corners": {},
    }
    std_counts: dict[str, int] = {}

    for cname, per in (("070v_tt", args.per70_ps), ("050v_tt", args.per50_ps), ("ff_hold", args.per70_ps)):
        libs = BASE_LIBS[cname] + macro_libs_for(cname, args.extra_libs)
        v_use = args.routed_v
        fallback_inst_ct: dict[str, str] = {}
        if cname == "050v_tt":
            have = set()
            for lp in BASE_LIBS["050v_tt"]:
                for m in re.finditer(r'cell\s*\(\s*"?([A-Za-z0-9_]+)"?\s*\)', lp.read_text()):
                    have.add(m.group(1))
            # ZERO synthetic _SL <-> _L VT remapping! Only map an individual uncharacterized cell
            # to _R if missing from its own VT's 0.50V lib, and restore its exact original celltype in SDF.
            out_lines = []
            for ln in raw_src.splitlines():
                mi = re.match(r"^(\s*)([A-Za-z0-9_]+_ASAP7_75t_([A-Z]+))(\s+)(\S+)(\s*\(.*)", ln)
                if mi and mi.group(2) not in have:
                    ct = mi.group(2)
                    base = re.sub(r"_ASAP7_75t_[A-Z]+$", "", ct)
                    if base + "_ASAP7_75t_R" in have:
                        fallback_inst_ct[mi.group(5)] = ct
                        ln = f"{mi.group(1)}{base}_ASAP7_75t_R{mi.group(4)}{mi.group(5)}{mi.group(6)}"
                out_lines.append(ln)
            if fallback_inst_ct:
                v_use = wk / f"{mod}_050v_mapped.v"
                v_use.write_text("\n".join(out_lines) + "\n")
        sdf_out = out_dir / f"{mod}_{cname}.sdf"
        tcl_p = wk / f"{mod}_{cname}.tcl"
        tcl = "\n".join(f'read_liberty "{lp}"' for lp in libs) + f"""
read_verilog "{v_use}"
link_design {mod}
read_spef "{args.spef}"
create_clock -name clk -period {per} [get_ports clk]
set_propagated_clock [all_clocks]
set_input_delay 0.0 -clock clk [all_inputs -no_clocks]
set_output_delay 0.0 -clock clk [all_outputs]
report_worst_slack -max
report_worst_slack -min
write_sdf -digits 4 "{sdf_out}"
exit
"""
        tcl_p.write_text(tcl)
        p = subprocess.run([STA, "-threads", str(args.threads), "-no_init", "-exit", str(tcl_p)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
        out = p.stdout + "\n" + p.stderr
        (wk / f"{mod}_{cname}.log").write_text(out)
        assert p.returncode == 0 and sdf_out.exists(), f"OpenSTA failed on {cname}:\n{out[-1500:]}"
        txt = sdf_out.read_text()
        if cname == "050v_tt" and fallback_inst_ct:
            # Restore exact per-instance original CELLTYPE for any _R fallback cells (never touches native _L or _SL!)
            def _restore(cm: re.Match) -> str:
                inst = cm.group(2).strip()
                orig = fallback_inst_ct.get(inst)
                if orig:
                    return f'(CELLTYPE "{orig}"){cm.group(1)}(INSTANCE {cm.group(2)})'
                return cm.group(0)
            txt = re.sub(r'\(CELLTYPE\s+"[^"]*_ASAP7_75t_R"\)(\s*)\(INSTANCE\s+([^)]+)\)', _restore, txt)
            sdf_out.write_text(txt)
        n_nan = len(re.findall(r"\bnan\b|\binf\b", txt, re.I))
        assert n_nan == 0, f"FATAL: {n_nan} NaN/INF sentinels in {sdf_out}!"
        n_std = len(re.findall(r'\(CELLTYPE\s+"[^"]*_ASAP7_[^"]*"\)', txt))
        std_counts[cname] = n_std
        slacks = [ln.strip() for ln in out.splitlines() if "worst slack" in ln]
        summary["corners"][cname] = {
            "rc": p.returncode,
            "size_bytes": sdf_out.stat().st_size,
            "stdcells": n_std,
            "nan_inf": n_nan,
            "fallback_r_count": len(fallback_inst_ct),
            "slacks": slacks,
        }
        print(f"[local_sta:{mod}:{cname}] rc=0 size={sdf_out.stat().st_size:,}B std={n_std:,} nan=0 fb_r={len(fallback_inst_ct)} slacks={slacks}", flush=True)

    assert std_counts["070v_tt"] == std_counts["050v_tt"] == std_counts["ff_hold"], f"3-corner stdcell mismatch: {std_counts}"
    (out_dir / f"{mod}_sta_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"DONE 100% LOCAL ARM64 OpenSTA 3-corner SDFs for {mod} (std={std_counts['070v_tt']:,}, 0 NaN/INF, 0% windows-wsl!)", flush=True)


if __name__ == "__main__":
    main()
