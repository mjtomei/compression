#!/usr/bin/env python3
"""Generate exact 3-corner OpenSTA SDFs (0.70V TT, 0.50V TT, 0.77V FF) on windows-wsl
using -threads 2 (so %437 OpenROAD P&R is never slowed) and pull netlist + SDFs to spark-424d.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

GLS_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET_DIR = GLS_DIR / "netlists"
SDF_DIR = GLS_DIR / "tiles_banks_sdf"
NET_DIR.mkdir(parents=True, exist_ok=True)
SDF_DIR.mkdir(parents=True, exist_ok=True)

REMOTE_SCRIPT = r"""
import json, subprocess, sys
from pathlib import Path

mod = sys.argv[1]
v_in = Path(sys.argv[2])
spef = Path(sys.argv[3])
per_70_ps = float(sys.argv[4])
per_50_ps = float(sys.argv[5])

STA = "/home/matt/eda/openroad_env/bin/sta"
BASE_70 = [
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_TT/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_TT/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_TT/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_TT/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
    "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
    "/home/matt/eda/fc_signoff/cells/lib/v5_custom_cells_SLVT_TT_0700_25C.lib",
]
BASE_FF = [
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_INVBUF_SLVT_FF_nldm_220122.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_SIMPLE_SLVT_FF_nldm_211120.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_AO_SLVT_FF_nldm_211120.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_OA_SLVT_FF_nldm_211120.lib",
    "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_FF_nldm_220123.lib",
    "/home/matt/eda/fc_signoff/cells/lib/v5_custom_cells_SLVT_FF_0770_0C.lib",
]
BASE_50 = [
    "/home/matt/eda/fc_signoff/cells/lib/asap7_used71_SLVT_TT_0500_55C.lib",
    "/tmp/sdf_gls_work/asap7_supp_comb_0500.lib",
    "/tmp/sdf_gls_work/asap7_supp_seq_0500.lib",
    "/home/matt/eda/fc_signoff/cells/lib/v5_custom_cells_SLVT_TT_0500_55C.lib",
]

# Pick REAL %50 ctrl/nway_glue 3-corner .libs + %53 BSIM4 SRAM/ROM/AVFS .libs first, then block/macro libs
block_dir = v_in.parent
def collect_macro_libs(cname: str):
    is50 = (cname == "050v_tt")
    isff = (cname == "ff_hold")
    libs = []
    seen = set()
    # 1. %50 real OpenSTA 3D-SPEF .libs (pc_hbm3e_ctrl_cap_bw + pc_hbm3e_nway_glue_n{2,3,4,6})
    c_suf = "050v_tt" if is50 else ("077v_ff" if isff else "070v_tt")
    real_50 = [
        Path(f"/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/pc_hbm3e_ctrl_cap_bw/pc_hbm3e_ctrl_cap_bw_{c_suf}.lib"),
    ] + [
        Path(f"/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/nway_glue/pc_hbm3e_nway_glue_n{n}/pc_hbm3e_nway_glue_n{n}_{c_suf}.lib")
        for n in (2, 3, 4, 6)
    ]
    for p in real_50:
        if p.exists():
            libs.append(str(p))
            seen.add(p.stem.replace(f"_{c_suf}", ""))
    # 2. %53 real BSIM4 ngspice-42 SRAM/ROM/AVFS .libs (6T baseline + B11 Dual-Vt 8T!)
    sram_suf = "TT_0500_90C" if is50 else "TT_0700_90C"
    for sram_root in (
        Path("/home/matt/eda/fc_signoff/sram/hbm_pareto_srams"),
        Path("/home/matt/eda/fc_signoff/sram/hbm_pareto_srams_8t"),
    ):
        if sram_root.exists():
            for p in sorted(sram_root.glob(f"*/*_{sram_suf}.lib")):
                libs.append(str(p))
                seen.add(p.parent.name)
    # 3. Block-dir and shared lane/bank macro libs
    all_paths = sorted(block_dir.glob("*.lib")) + sorted(Path("/home/matt/eda/fc_signoff/hbm_pareto_fc").glob("**/*.lib"))
    preferred = []
    fallback = []
    for p in all_paths:
        n = p.name
        if "_040v" in n: continue
        if not any(k in n for k in ["pc_bank_", "pc_hbm3e_ctrl", "sram_", "rom_", "blk_avfs", "lane_tile", "quad_4lane", "matvec", "wg_w1", "wg_head", "blk_exactnorm", "blk_nibble_softmax", "blk_tans4b"]):
            continue
        if is50 and "_050v" in n: preferred.append(p)
        elif (not is50) and ("_050v" not in n): preferred.append(p)
        else: fallback.append(p)
    for p in preferred + fallback:
        n = p.name
        key = n.replace("_070v", "").replace("_050v", "")
        if key not in seen:
            seen.add(key); libs.append(str(p))
    return libs

out_dir = Path("/tmp/sdf_gls_work/tiles_banks_sdf")
out_dir.mkdir(parents=True, exist_ok=True)
summary = {"module": mod, "corners": {}}

for cname, base_libs, is50, per in [
    ("070v_tt", BASE_70, False, per_70_ps),
    ("050v_tt", BASE_50, True,  per_50_ps),
    ("ff_hold", BASE_FF, False, per_70_ps),
]:
    v_use = v_in
    if is50:
        v_use = Path(f"/tmp/sdf_gls_work/{mod}_50.v")
        v_use.write_text(v_in.read_text().replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
    raw_sdf = out_dir / f"{mod}_{cname}_raw.sdf"
    fin_sdf = out_dir / f"{mod}_{cname}.sdf"
    tcl = Path(f"/tmp/sdf_gls_work/gen_{mod}_{cname}.tcl")
    mlibs = collect_macro_libs(cname)
    rlines = "\n".join(f"read_liberty {l}" for l in base_libs + mlibs)
    tcl.write_text(
        f"{rlines}\n"
        f"read_verilog {v_use}\n"
        f"link_design {mod}\n"
        f"read_spef {spef}\n"
        f"create_clock -name clk -period {per:.1f} [get_ports clk]\n"
        f"set_propagated_clock [all_clocks]\n"
        "foreach p [all_inputs] {\n"
        "  if {[get_name $p] != \"clk\"} { set_input_delay 100.0 -clock clk $p }\n"
        "}\n"
        "set_output_delay 100.0 -clock clk [all_outputs]\n"
        f"write_sdf -digits 4 {raw_sdf if is50 else fin_sdf}\n"
        "report_worst_slack -max\n"
        "report_worst_slack -min\n"
        "exit\n"
    )
    p = subprocess.run([STA, "-threads", "2", "-no_init", "-exit", str(tcl)], capture_output=True, text=True)
    if is50 and raw_sdf.exists():
        fin_sdf.write_text(raw_sdf.read_text().replace("_ASAP7_75t_R", "_ASAP7_75t_SL"))
    slacks = [ln.strip() for ln in p.stdout.splitlines() if "worst slack" in ln]
    sz = fin_sdf.stat().st_size if fin_sdf.exists() else 0
    summary["corners"][cname] = {"rc": p.returncode, "size_bytes": sz, "slacks": slacks}
    print(f"[{mod}:{cname}] rc={p.returncode} size={sz} slacks={slacks}", flush=True)
    if p.returncode != 0:
        print(p.stderr[-800:], flush=True)

(out_dir / f"{mod}_sta_summary.json").write_text(json.dumps(summary, indent=2))
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("module")
    ap.add_argument("remote_v")
    ap.add_argument("remote_spef")
    ap.add_argument("--per70-ps", type=float, default=833.3)
    ap.add_argument("--per50-ps", type=float, default=2924.0)
    args = ap.parse_args()

    # 1. Run OpenSTA on windows-wsl (-threads 2)
    cmd = f"""cat << 'PY' > /tmp/sdf_gls_work/run_generic_sdf.py
{REMOTE_SCRIPT}
PY
python3 /tmp/sdf_gls_work/run_generic_sdf.py {args.module} {args.remote_v} {args.remote_spef} {args.per70_ps} {args.per50_ps}
"""
    p = subprocess.run(
        ["ssh", "-T", "-o", "ConnectTimeout=5", "windows-home", r'"C:\Program Files\WSL\wsl.exe" -d Ubuntu-24.04 -- bash -s'],
        input=cmd, text=True, check=True,
    )

    # 2. Pull SDFs + netlist + summary to spark-424d
    v_dir = str(Path(args.remote_v).parent)
    v_name = Path(args.remote_v).name
    tar_cmd = (
        f'ssh -T -o ConnectTimeout=5 windows-home \'"C:\\Program Files\\WSL\\wsl.exe" -d Ubuntu-24.04 -- '
        f'tar czf - -C /tmp/sdf_gls_work/tiles_banks_sdf '
        f'{args.module}_070v_tt.sdf {args.module}_050v_tt.sdf {args.module}_ff_hold.sdf {args.module}_sta_summary.json '
        f'-C {v_dir} {v_name}\' | tar xzf - -C {SDF_DIR}'
    )
    subprocess.run(tar_cmd, shell=True, check=True)
    (SDF_DIR / v_name).rename(NET_DIR / v_name)
    print(f"Pulled {v_name} -> {NET_DIR} and 3 SDFs -> {SDF_DIR}")


if __name__ == "__main__":
    main()
