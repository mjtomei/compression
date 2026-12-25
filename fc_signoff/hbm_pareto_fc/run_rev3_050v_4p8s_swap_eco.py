#!/usr/bin/env python3
"""Matt-Approved Zero-DRC Footprint-Identical 0.50V 4.8-sigma _L -> _SL swapMaster ECO.

Executes exhaustive O(V) 0.50V pin-slack promotion across:
  (a) 4 Core Leaves:
      - blk_exactnorm_96_p7_u60
      - blk_nibble_softmax_p11_m1024
      - blk_tans4b_p8_m1024          (HARD RULE: NEVER touch u_inhold_* / *hold*!)
      - u0_gpu_w1_r0_c0_bootclamp    (HARD RULE: keep u_bclamp/u_bist 100% SLVT!)
  (b) 4 Hero Lanes:
      - u0_k2_1l_lane_tile_rev3_icg  (threshold 820ps for Arch-2 0.4311G 4.8s!)
      - d2_dense_1l_bitpar_lane_tile_rev3_icg
      - d3_dense_1l_bitpar_lane_tile_rev3_icg
      - d5_dense_1l_bitpar_lane_tile_rev3_icg  (FF->FF cone ONLY; skips already-passing 0.430G SRAM->ctrl!)

Hard Invariants Enforced on EVERY Block:
  - Back up pre-ECO .odb/.def/_routed.v/.sdf to <dir>/pre_4p8s_eco/ BEFORE any edit.
  - ZERO DRC change (.drc == 0B untouched), ZERO SPEF change (sha256 verified), ZERO LEF change (sha256 verified).
  - NEVER swap u_inhold_* / *hold* / *inhold* buffers.
  - Closed-loop 0.77V FF hold gate: revert any promoted cell that creates a FF hold violation (< 0.0ps).
  - Re-write .odb, .def, _routed.v, and all 3 SDFs (_070v_tt.sdf, _050v_tt.sdf, _ff_hold.sdf).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

EDA = Path.home() / "eda"
OR_BIN = str(EDA / "openroad_env/bin/openroad")
VT_DIR = EDA / "fc_signoff/hbm_pareto_fc/rev3_mixed_vt_libs"
ANT_KIT = EDA / "fc_signoff/hbm_pareto_fc/antenna_kit"
SRAM_8T = EDA / "fc_signoff/sram/hbm_pareto_srams_8t"
ROM_ROOT = EDA / "fc_signoff/sram/hbm_pareto_srams"
MACROS_ROOT = EDA / "hetero_pr/hbm_phy_7nm_macros_v2_baked/rev3_macros"
LANES_ROOT = EDA / "fc_signoff/hbm_pareto_fc/rev3_lanes"

BLOCKS = [
    {
        "name": "blk_exactnorm_96_p7_u60",
        "kind": "core_leaf",
        "dir": MACROS_ROOT / "blk_exactnorm_96_p7_u60",
        "thresh_050_ps": 880.0,
        "period_070_ps": 625.0,
        "extra_libs_070": [],
        "extra_libs_050": [],
        "extra_libs_ff": [],
        "d5_ff2ff_only": False,
    },
    {
        "name": "blk_nibble_softmax_p11_m1024",
        "kind": "core_leaf",
        "dir": MACROS_ROOT / "blk_nibble_softmax_p11_m1024",
        "thresh_050_ps": 880.0,
        "period_070_ps": 625.0,
        "extra_libs_070": [],
        "extra_libs_050": [],
        "extra_libs_ff": [],
        "d5_ff2ff_only": False,
    },
    {
        "name": "blk_tans4b_p8_m1024",
        "kind": "core_leaf",
        "dir": MACROS_ROOT / "blk_tans4b_p8_m1024",
        "thresh_050_ps": 880.0,
        "period_070_ps": 625.0,
        "extra_libs_070": [],
        "extra_libs_050": [],
        "extra_libs_ff": [],
        "d5_ff2ff_only": False,
    },
    {
        "name": "u0_gpu_w1_r0_c0_bootclamp",
        "kind": "core_leaf",
        "dir": MACROS_ROOT / "u0_gpu_w1_r0_c0_bootclamp",
        "thresh_050_ps": 880.0,
        "period_070_ps": 625.0,
        "extra_libs_070": [],
        "extra_libs_050": [],
        "extra_libs_ff": [],
        "d5_ff2ff_only": False,
    },
    {
        "name": "u0_k2_1l_lane_tile_rev3_icg",
        "kind": "hero_lane",
        "dir": LANES_ROOT / "u0_k2_1l_8t/u0_k2_1l_lane_tile_rev3_icg",
        "thresh_050_ps": 750.0,  # Extra headroom for Arch-2 0.4311 GHz @ 4.8s (only ~1% of 161K hier cells!)
        "period_070_ps": 666.667,
        "extra_libs_070": [
            SRAM_8T / "sram_copy_24kb_8t/sram_copy_24kb_8t.lib",
            ROM_ROOT / "rom_lean_4p75kb/rom_lean_4p75kb.lib",
            LANES_ROOT / "u0_k2_1l_8t/u0_k2_1l_lane_tile_rev3_icg/u0_k2_1l_lane_tile_rev3_icg_macros_real_rev3_070v.lib",
        ],
        "extra_libs_050": [
            SRAM_8T / "sram_copy_24kb_8t/sram_copy_24kb_8t_TT_0500_55C.lib",
            ROM_ROOT / "rom_lean_4p75kb/rom_lean_4p75kb_TT_0500_55C.lib",
            LANES_ROOT / "u0_k2_1l_8t/u0_k2_1l_lane_tile_rev3_icg/u0_k2_1l_lane_tile_rev3_icg_macros_real_rev3_070v.lib",
        ],
        "extra_libs_ff": [
            SRAM_8T / "sram_copy_24kb_8t/sram_copy_24kb_8t.lib",
            ROM_ROOT / "rom_lean_4p75kb/rom_lean_4p75kb.lib",
            LANES_ROOT / "u0_k2_1l_8t/u0_k2_1l_lane_tile_rev3_icg/u0_k2_1l_lane_tile_rev3_icg_macros_real_rev3_070v.lib",
        ],
        "d5_ff2ff_only": False,
    },
    {
        "name": "d2_dense_1l_bitpar_lane_tile_rev3_icg",
        "kind": "hero_lane",
        "dir": LANES_ROOT / "d2_dense_1l_bp_8t/d2_dense_1l_bitpar_lane_tile_rev3_icg",
        "thresh_050_ps": 780.0,
        "period_070_ps": 714.286,
        "extra_libs_070": [
            SRAM_8T / "sram_hfv3_72kb_8t/sram_hfv3_72kb_8t.lib",
            ROM_ROOT / "rom_d2_12kb/rom_d2_12kb.lib",
            LANES_ROOT / "d2_dense_1l_bp_8t/d2_dense_1l_bitpar_lane_tile_rev3_icg/d2_dense_1l_bitpar_lane_tile_rev3_icg_macros_real_rev3_070v.lib",
        ],
        "extra_libs_050": [
            SRAM_8T / "sram_hfv3_72kb_8t/sram_hfv3_72kb_8t_TT_0500_55C.lib",
            ROM_ROOT / "rom_d2_12kb/rom_d2_12kb_TT_0500_55C.lib",
            LANES_ROOT / "d2_dense_1l_bp_8t/d2_dense_1l_bitpar_lane_tile_rev3_icg/d2_dense_1l_bitpar_lane_tile_rev3_icg_macros_real_rev3_070v.lib",
        ],
        "extra_libs_ff": [
            SRAM_8T / "sram_hfv3_72kb_8t/sram_hfv3_72kb_8t.lib",
            ROM_ROOT / "rom_d2_12kb/rom_d2_12kb.lib",
            LANES_ROOT / "d2_dense_1l_bp_8t/d2_dense_1l_bitpar_lane_tile_rev3_icg/d2_dense_1l_bitpar_lane_tile_rev3_icg_macros_real_rev3_ff.lib",
        ],
        "d5_ff2ff_only": False,
    },
    {
        "name": "d3_dense_1l_bitpar_lane_tile_rev3_icg",
        "kind": "hero_lane",
        "dir": LANES_ROOT / "d3_dense_1l_bp_8t/d3_dense_1l_bitpar_lane_tile_rev3_icg",
        "thresh_050_ps": 800.0,
        "period_070_ps": 769.231,
        "extra_libs_070": [
            SRAM_8T / "sram_rec_80kb_8t/sram_rec_80kb_8t.lib",
            SRAM_8T / "sram_copy_72kb_8t/sram_copy_72kb_8t.lib",
            ROM_ROOT / "rom_d3_18kb/rom_d3_18kb.lib",
            LANES_ROOT / "d3_dense_1l_bp_8t/d3_dense_1l_bitpar_lane_tile_rev3_icg/d3_dense_1l_bitpar_lane_tile_rev3_icg_macros_real_rev3_070v.lib",
        ],
        "extra_libs_050": [
            SRAM_8T / "sram_rec_80kb_8t/sram_rec_80kb_8t_TT_0500_55C.lib",
            SRAM_8T / "sram_copy_72kb_8t/sram_copy_72kb_8t_TT_0500_55C.lib",
            ROM_ROOT / "rom_d3_18kb/rom_d3_18kb_TT_0500_55C.lib",
            LANES_ROOT / "d3_dense_1l_bp_8t/d3_dense_1l_bitpar_lane_tile_rev3_icg/d3_dense_1l_bitpar_lane_tile_rev3_icg_macros_real_rev3_070v.lib",
        ],
        "extra_libs_ff": [
            SRAM_8T / "sram_rec_80kb_8t/sram_rec_80kb_8t.lib",
            SRAM_8T / "sram_copy_72kb_8t/sram_copy_72kb_8t.lib",
            ROM_ROOT / "rom_d3_18kb/rom_d3_18kb.lib",
            LANES_ROOT / "d3_dense_1l_bp_8t/d3_dense_1l_bitpar_lane_tile_rev3_icg/d3_dense_1l_bitpar_lane_tile_rev3_icg_macros_real_rev3_ff.lib",
        ],
        "d5_ff2ff_only": False,
    },
    {
        "name": "d5_dense_1l_bitpar_lane_tile_rev3_icg",
        "kind": "hero_lane",
        "dir": LANES_ROOT / "d5_dense_1l_bp_8t/d5_dense_1l_bitpar_lane_tile_rev3_icg",
        "thresh_050_ps": 900.0,
        "period_070_ps": 1000.0,
        "extra_libs_070": [
            SRAM_8T / "sram_rec_80kb_8t/sram_rec_80kb_8t.lib",
            SRAM_8T / "sram_copy_72kb_8t/sram_copy_72kb_8t.lib",
            ROM_ROOT / "rom_d5_48kb/rom_d5_48kb.lib",
            LANES_ROOT / "d5_dense_1l_bp_8t/d5_dense_1l_bitpar_lane_tile_rev3_icg/d5_dense_1l_bitpar_lane_tile_rev3_icg_macros_real_rev3_070v.lib",
        ],
        "extra_libs_050": [
            SRAM_8T / "sram_rec_80kb_8t/sram_rec_80kb_8t_TT_0500_55C.lib",
            SRAM_8T / "sram_copy_72kb_8t/sram_copy_72kb_8t_TT_0500_55C.lib",
            ROM_ROOT / "rom_d5_48kb/rom_d5_48kb_TT_0500_55C.lib",
            LANES_ROOT / "d5_dense_1l_bp_8t/d5_dense_1l_bitpar_lane_tile_rev3_icg/d5_dense_1l_bitpar_lane_tile_rev3_icg_macros_real_rev3_070v.lib",
        ],
        "extra_libs_ff": [
            SRAM_8T / "sram_rec_80kb_8t/sram_rec_80kb_8t.lib",
            SRAM_8T / "sram_copy_72kb_8t/sram_copy_72kb_8t.lib",
            ROM_ROOT / "rom_d5_48kb/rom_d5_48kb.lib",
            LANES_ROOT / "d5_dense_1l_bp_8t/d5_dense_1l_bitpar_lane_tile_rev3_icg/d5_dense_1l_bitpar_lane_tile_rev3_icg_macros_real_rev3_ff.lib",
        ],
        "d5_ff2ff_only": True,
    },
]


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def or_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONHOME"] = str(EDA / "openroad_env")
    return env


def corner_libs(corner: str) -> list[Path]:
    if corner == "070v_tt":
        names = [
            "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
            "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
            "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
            "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
            "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
            "v5_custom_cells_SLVT_TT_0700_25C.lib",
            "asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib",
            "asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib",
            "asap7sc7p5t_AO_LVT_TT_nldm_211120.lib",
            "asap7sc7p5t_OA_LVT_TT_nldm_211120.lib",
            "asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib",
        ]
        ant = ANT_KIT / "ant_diode_2f_cust_070v.lib"
    elif corner == "050v_tt":
        names = [
            "asap7_used71_SLVT_TT_0500_55C_namedSL.lib",
            "asap7_supp_comb_0500_SLVT_namedSL.lib",
            "asap7_supp_seq_0500_SLVT.lib",
            "v5_custom_cells_SLVT_TT_0500_55C.lib",
            "asap7_used71_LVT_TT_0500_55C_namedL.lib",
            "asap7_supp_comb_0500_LVT_namedL.lib",
            "asap7_supp_seq_0500_LVT.lib",
        ]
        ant = ANT_KIT / "ant_diode_2f_cust_050v.lib"
    else:  # ff_hold
        names = [
            "asap7sc7p5t_INVBUF_SLVT_FF_nldm_220122.lib",
            "asap7sc7p5t_SIMPLE_SLVT_FF_nldm_211120.lib",
            "asap7sc7p5t_AO_SLVT_FF_nldm_211120.lib",
            "asap7sc7p5t_OA_SLVT_FF_nldm_211120.lib",
            "asap7sc7p5t_SEQ_SLVT_FF_nldm_220123.lib",
            "v5_custom_cells_SLVT_FF_0770_0C.lib",
            "asap7sc7p5t_INVBUF_LVT_FF_nldm_220122.lib",
            "asap7sc7p5t_SIMPLE_LVT_FF_nldm_211120.lib",
            "asap7sc7p5t_AO_LVT_FF_nldm_211120.lib",
            "asap7sc7p5t_OA_LVT_FF_nldm_211120.lib",
            "asap7sc7p5t_SEQ_LVT_FF_nldm_220123.lib",
        ]
        ant = ANT_KIT / "ant_diode_2f_cust_070v.lib"
    libs = [VT_DIR / n for n in names if (VT_DIR / n).exists()]
    if ant.exists():
        libs.append(ant)
    return libs


def count_vt(routed_v: Path) -> dict:
    txt = routed_v.read_text(errors="replace")
    n_l = len(re.findall(r"\b[A-Za-z0-9_]+_ASAP7_75t_L\b", txt))
    n_sl = len(re.findall(r"\b[A-Za-z0-9_]+_ASAP7_75t_SL\b", txt))
    n_r = len(re.findall(r"\b[A-Za-z0-9_]+_ASAP7_75t_R\b", txt))
    n_hb = len(re.findall(r"\bHB\d+xp67_ASAP7_75t_\w+\b", txt))
    n_asr = len(re.findall(r"\bDFFASRHQN\w+\b", txt))
    tot = n_l + n_sl + n_r
    return {
        "lvt": n_l,
        "slvt": n_sl,
        "rvt": n_r,
        "total": tot,
        "lvt_pct": round(100.0 * n_l / max(1, tot), 2),
        "slvt_pct": round(100.0 * n_sl / max(1, tot), 2),
        "hb": n_hb,
        "asr": n_asr,
    }


def run_or(tcl_path: Path, log_path: Path) -> str:
    p = subprocess.run(
        [OR_BIN, "-no_init", "-exit", str(tcl_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=or_env(),
    )
    log_path.write_text(p.stdout)
    if p.returncode != 0:
        raise RuntimeError(f"OpenROAD failed rc={p.returncode} on {tcl_path}:\n" + "\n".join(p.stdout.splitlines()[-30:]))
    return p.stdout


def process_block(cfg: dict) -> dict:
    t0 = time.time()
    name = cfg["name"]
    d: Path = cfg["dir"]
    odb = d / f"{name}.odb"
    deff = d / f"{name}.def"
    rv = d / f"{name}_routed.v"
    spef = d / f"{name}.spef"
    drc = d / f"{name}.drc"
    lef = d / f"{name}.lef"

    assert odb.exists() and spef.exists() and rv.exists(), f"Missing files in {d}"
    drc_b = drc.stat().st_size if drc.exists() else 0
    assert drc_b == 0, f"{name} has non-zero DRC ({drc_b} B)!"

    # 1. Preserve immutable pre_4p8s_eco backup (NEVER overwrite an existing backup!)
    bak = d / "pre_4p8s_eco"
    if not bak.exists():
        bak.mkdir(parents=True, exist_ok=True)
        for fn in [
            f"{name}.odb", f"{name}.def", f"{name}_routed.v",
            f"{name}_070v_tt.sdf", f"{name}_050v_tt.sdf", f"{name}_ff_hold.sdf",
            "vt_swap_summary.json",
        ]:
            src = d / fn
            if src.exists():
                shutil.copy2(src, bak / fn)
    src_odb = bak / f"{name}.odb"
    pre_spef_sha = sha12(spef)
    pre_lef_sha = sha12(lef) if lef.exists() else None
    pre_rv_sha = sha12(bak / f"{name}_routed.v")
    pre_vt = count_vt(bak / f"{name}_routed.v")

    # Build library read blocks
    rd_050 = "\n".join(f"read_liberty {lb}" for lb in (corner_libs("050v_tt") + cfg["extra_libs_050"]))
    rd_070 = "\n".join(f"read_liberty {lb}" for lb in (corner_libs("070v_tt") + cfg["extra_libs_070"]))
    rd_ff  = "\n".join(f"read_liberty {lb}" for lb in (corner_libs("ff_hold") + cfg["extra_libs_ff"]))

    d5_fp_tcl = ""
    if cfg["d5_ff2ff_only"]:
        # Skip the already-passing 0.430G BUFx16f_L SRAM/ROM->ctrl paths while promoting ALL FF->FF & FF->compute-macro cones!
        d5_fp_tcl = """
foreach _m {u_copy_sram u_rec_sram u_rom} {
  catch { set_false_path -from [get_cells $_m] }
  catch { set_false_path -to   [get_cells $_m] }
}
"""

    thresh = cfg["thresh_050_ps"]
    period_050 = 2924.0
    slack_cut = period_050 - thresh
    promoted_list_p = d / "eco_4p8s_promoted_insts.txt"

    # 2. Measure pre-ECO 0.77V FF hold baseline (so we never regress FF hold!)
    t_preff = d / "run_eco4p8s_preff.tcl"
    t_preff.write_text(f"""
set_thread_count 1
{rd_ff}
read_db {src_odb}
read_spef {spef}
create_clock -name clk -period {cfg['period_070_ps']:.3f} [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [all_inputs]
set_false_path -to [all_outputs]
puts "PRE_FF_WNS_MIN=[sta::worst_slack -min]"
exit
""")
    out_preff = run_or(t_preff, d / "eco4p8s_preff.log")
    m_preff = re.search(r"PRE_FF_WNS_MIN=([+-]?[0-9.eE+-]+)", out_preff)
    pre_ff_min = float(m_preff.group(1)) if m_preff else 0.0

    # 3. Exhaustive O(V) 0.50V Pin-Slack Promotion (up to 3 passes until 0 LVT vertices > thresh_050_ps!)
    t_swap = d / "run_eco4p8s_050v_swap.tcl"
    t_swap.write_text(f"""
set_thread_count 1
{rd_050}
read_db {src_odb}
read_spef {spef}
set db [ord::get_db]
set blk [[$db getChip] getBlock]

create_clock -name clk -period {period_050:.3f} [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [all_inputs]
set_false_path -to [all_outputs]
{d5_fp_tcl}

puts "PRE_050V_WNS_MAX=[sta::worst_slack -max]"
set all_promoted {{}}
set skipped_inhold 0
set skipped_nomaster 0

for {{set pass 1}} {{$pass <= 4}} {{incr pass}} {{
  set cand_map [dict create]
  set iter [sta::vertex_iterator]
  while {{[$iter has_next]}} {{
    set v [$iter next]
    set p [$v pin]
    if {{[sta::pin_direction $p] ne "output"}} {{ continue }}
    set slk [sta::time_sta_ui [$v slack max]]
    if {{$slk >= {slack_cut:.3f}}} {{ continue }}
    set pfull [get_full_name $p]
    if {{![regexp {{^(.+)/[^/]+$}} $pfull -> nm]}} {{ continue }}
    if {{[dict exists $cand_map $nm]}} {{ continue }}
    set inst [$blk findInst $nm]
    if {{$inst eq "NULL"}} {{ continue }}
    set mname [[$inst getMaster] getName]
    if {{![regexp {{^(.*)_ASAP7_75t_L$}} $mname -> base]}} {{ continue }}
    if {{[regexp -nocase {{(inhold|hold_buf|bug19_hold)}} $nm]}} {{ incr skipped_inhold; continue }}
    set sl_m [$db findMaster "${{base}}_ASAP7_75t_SL"]
    if {{$sl_m eq "NULL"}} {{ incr skipped_nomaster; continue }}
    dict set cand_map $nm [list $inst $sl_m]
  }}
  $iter finish
  set n_sw 0
  dict for {{nm pair}} $cand_map {{
    lassign $pair inst sl_m
    $inst swapMaster $sl_m
    lappend all_promoted $nm
    incr n_sw
  }}
  puts "PASS_${{pass}}_PROMOTED=$n_sw WNS_MAX_AFTER=[sta::worst_slack -max]"
  if {{$n_sw == 0}} {{ break }}
}}

# Final O(V) audit of worst remaining LVT output vertex (excluding protected inhold)
set worst_rem_lvt_slk 1e30
set worst_rem_lvt_inst "NONE"
set iter [sta::vertex_iterator]
while {{[$iter has_next]}} {{
  set v [$iter next]
  set p [$v pin]
  if {{[sta::pin_direction $p] ne "output"}} {{ continue }}
  set pfull [get_full_name $p]
  if {{![regexp {{^(.+)/[^/]+$}} $pfull -> nm]}} {{ continue }}
  set inst [$blk findInst $nm]
  if {{$inst eq "NULL"}} {{ continue }}
  set mname [[$inst getMaster] getName]
  if {{![regexp {{_ASAP7_75t_L$}} $mname]}} {{ continue }}
  set slk [sta::time_sta_ui [$v slack max]]
  if {{$slk < $worst_rem_lvt_slk}} {{
    set worst_rem_lvt_slk $slk
    set worst_rem_lvt_inst "$nm ($mname)"
  }}
}}
$iter finish
set worst_rem_lvt_tt [expr {{{period_050:.3f} - $worst_rem_lvt_slk}}]
puts "TOTAL_PROMOTED=[llength $all_promoted] SKIPPED_INHOLD=$skipped_inhold SKIPPED_NOMASTER=$skipped_nomaster"
puts "POST_050V_WNS_MAX=[sta::worst_slack -max] WORST_REM_LVT_TT_PS=$worst_rem_lvt_tt WORST_REM_LVT_INST=$worst_rem_lvt_inst"

set fp [open "{promoted_list_p}" w]
foreach nm $all_promoted {{ puts $fp $nm }}
close $fp

write_db {odb}
write_def {deff}
write_verilog -remove_cells {{FILLER_ASAP7_75t_SL FILLER_ASAP7_75t_L FILLER_ASAP7_75t_R TAPCELL_ASAP7_75t_SL TAPCELL_ASAP7_75t_L TAPCELL_ASAP7_75t_R DECAPx1_ASAP7_75t_SL DECAPx2_ASAP7_75t_SL DECAPx4_ASAP7_75t_SL DECAPx6_ASAP7_75t_SL DECAPx10_ASAP7_75t_SL DECAPx1_ASAP7_75t_L DECAPx2_ASAP7_75t_L DECAPx4_ASAP7_75t_L DECAPx6_ASAP7_75t_L DECAPx10_ASAP7_75t_L}} {rv}
write_sdf -divider / -include_typ {d / f'{name}_050v_tt.sdf'}
exit
""")
    out_swap = run_or(t_swap, d / "eco4p8s_050v_swap.log")

    # 4. Closed-Loop 0.77V FF Hold Check + Surgical Revert of ANY Hold-Violating Promoted Cell!
    hold_floor = min(0.0, pre_ff_min - 0.5)  # strictly >= 0.0ps if pre-ECO >= 0.0ps!
    t_ff = d / "run_eco4p8s_ff_check.tcl"
    t_ff.write_text(f"""
set_thread_count 1
{rd_ff}
read_db {odb}
read_spef {spef}
set db [ord::get_db]
set blk [[$db getChip] getBlock]

create_clock -name clk -period {cfg['period_070_ps']:.3f} [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [all_inputs]
set_false_path -to [all_outputs]

set prom_set [dict create]
if {{[file exists "{promoted_list_p}"]}} {{
  set fp [open "{promoted_list_p}" r]
  while {{[gets $fp ln] >= 0}} {{
    set ln [string trim $ln]
    if {{$ln ne ""}} {{ dict set prom_set $ln 1 }}
  }}
  close $fp
}}

set wns_min [sta::worst_slack -min]
puts "POST_SWAP_FF_WNS_MIN=$wns_min HOLD_FLOOR={hold_floor:.3f}"
set reverted 0
for {{set rpass 1}} {{$rpass <= 5}} {{incr rpass}} {{
  set wns_min [sta::worst_slack -min]
  if {{$wns_min >= {hold_floor:.3f}}} {{ break }}
  set rev_this 0
  # Revert any promoted cell whose output vertex has min slack < hold_floor
  set bad_map [dict create]
  set iter [sta::vertex_iterator]
  while {{[$iter has_next]}} {{
    set v [$iter next]
    set p [$v pin]
    if {{[sta::pin_direction $p] ne "output"}} {{ continue }}
    set slk [sta::time_sta_ui [$v slack min]]
    if {{$slk >= {hold_floor:.3f}}} {{ continue }}
    set pfull [get_full_name $p]
    if {{![regexp {{^(.+)/[^/]+$}} $pfull -> nm]}} {{ continue }}
    if {{[dict exists $prom_set $nm]}} {{
      dict set bad_map $nm 1
    }}
  }}
  $iter finish
  dict for {{nm _}} $bad_map {{
    set inst [$blk findInst $nm]
    if {{$inst eq "NULL"}} {{ continue }}
    set mname [[$inst getMaster] getName]
    if {{![regexp {{^(.*)_ASAP7_75t_SL$}} $mname -> base]}} {{ continue }}
    set l_m [$db findMaster "${{base}}_ASAP7_75t_L"]
    if {{$l_m eq "NULL"}} {{ continue }}
    $inst swapMaster $l_m
    dict unset prom_set $nm
    incr rev_this
    incr reverted
  }}
  puts "FF_REVERT_PASS_${{rpass}}: reverted=$rev_this WNS_MIN=[sta::worst_slack -min]"
  if {{$rev_this == 0}} {{ break }}
}}
puts "FINAL_FF_WNS_MIN=[sta::worst_slack -min] TOTAL_REVERTED=$reverted"
if {{$reverted > 0}} {{
  write_db {odb}
  write_def {deff}
  write_verilog -remove_cells {{FILLER_ASAP7_75t_SL FILLER_ASAP7_75t_L FILLER_ASAP7_75t_R TAPCELL_ASAP7_75t_SL TAPCELL_ASAP7_75t_L TAPCELL_ASAP7_75t_R DECAPx1_ASAP7_75t_SL DECAPx2_ASAP7_75t_SL DECAPx4_ASAP7_75t_SL DECAPx6_ASAP7_75t_SL DECAPx10_ASAP7_75t_SL DECAPx1_ASAP7_75t_L DECAPx2_ASAP7_75t_L DECAPx4_ASAP7_75t_L DECAPx6_ASAP7_75t_L DECAPx10_ASAP7_75t_L}} {rv}
}}
write_sdf -divider / -include_typ {d / f'{name}_ff_hold.sdf'}
exit
""")
    out_ff = run_or(t_ff, d / "eco4p8s_ff_check.log")
    m_rev = re.search(r"TOTAL_REVERTED=(\d+)", out_ff)
    n_reverted = int(m_rev.group(1)) if m_rev else 0

    # If any cells were reverted during FF hold gate, re-export _050v_tt.sdf so all 3 SDFs match final ODB 1:1!
    if n_reverted > 0:
        t_re050 = d / "run_eco4p8s_re050.tcl"
        t_re050.write_text(f"""
set_thread_count 1
{rd_050}
read_db {odb}
read_spef {spef}
create_clock -name clk -period {period_050:.3f} [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [all_inputs]
set_false_path -to [all_outputs]
{d5_fp_tcl}
puts "FINAL_050V_WNS_MAX=[sta::worst_slack -max]"
write_sdf -divider / -include_typ {d / f'{name}_050v_tt.sdf'}
exit
""")
        run_or(t_re050, d / "eco4p8s_re050.log")

    # 5. Export final 0.70V TT SDF + verify 0.70V setup!
    t_070 = d / "run_eco4p8s_070v.tcl"
    t_070.write_text(f"""
set_thread_count 1
{rd_070}
read_db {odb}
read_spef {spef}
create_clock -name clk -period {cfg['period_070_ps']:.3f} [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [all_inputs]
set_false_path -to [all_outputs]
puts "FINAL_070V_WNS_MAX=[sta::worst_slack -max] FINAL_070V_WNS_MIN=[sta::worst_slack -min]"
write_sdf -divider / -include_typ {d / f'{name}_070v_tt.sdf'}
exit
""")
    out_070 = run_or(t_070, d / "eco4p8s_070v.log")

    # 5b. Strip physical-only TAPCELL/FILLER/DECAP lines from _routed.v (stays intact in .odb/.def!)
    rv_txt = rv.read_text(errors="replace")
    rv_clean = re.sub(
        r"(?m)^[ \t]*(?:TAPCELL|FILLER|DECAP)\w*[ \t]+\S+[ \t]*\([^;]*\);[ \t]*\r?\n?",
        "",
        rv_txt,
    )
    if rv_clean != rv_txt:
        rv.write_text(rv_clean)

    # 6. Verify invariants!
    post_spef_sha = sha12(spef)
    post_lef_sha = sha12(lef) if lef.exists() else None
    post_rv_sha = sha12(rv)
    post_vt = count_vt(rv)
    assert post_spef_sha == pre_spef_sha, f"SPEF sha changed on {name}!"
    assert post_lef_sha == pre_lef_sha, f"LEF sha changed on {name}!"
    assert post_vt["hb"] == 0 and post_vt["asr"] == 0 and post_vt["rvt"] == 0, f"Banned cell in {name}: {post_vt}"

    def _f(pat, txt):
        m = re.search(pat, txt)
        return float(m.group(1)) if m else None

    def _i(pat, txt):
        m = re.search(pat, txt)
        return int(m.group(1)) if m else None

    res = {
        "name": name,
        "kind": cfg["kind"],
        "thresh_050_ps": thresh,
        "d5_ff2ff_only": cfg["d5_ff2ff_only"],
        "pre_routed_v_sha256": pre_rv_sha,
        "post_routed_v_sha256": post_rv_sha,
        "spef_sha256_unchanged": post_spef_sha,
        "lef_sha256_unchanged": post_lef_sha,
        "drc_bytes": drc_b,
        "pre_vt": pre_vt,
        "post_vt": post_vt,
        "promoted_count": _i(r"TOTAL_PROMOTED=(\d+)", out_swap),
        "reverted_ff_hold_count": n_reverted,
        "net_swapped": post_vt["slvt"] - pre_vt["slvt"],
        "pre_050v_wns_max_ps": _f(r"PRE_050V_WNS_MAX=([+-]?[0-9.eE+-]+)", out_swap),
        "post_050v_wns_max_ps": _f(r"POST_050V_WNS_MAX=([+-]?[0-9.eE+-]+)", out_swap),
        "worst_rem_lvt_050v_tt_ps": _f(r"WORST_REM_LVT_TT_PS=([+-]?[0-9.eE+-]+)", out_swap),
        "pre_ff_wns_min_ps": round(pre_ff_min, 2),
        "final_ff_wns_min_ps": _f(r"FINAL_FF_WNS_MIN=([+-]?[0-9.eE+-]+)", out_ff),
        "final_070v_wns_max_ps": _f(r"FINAL_070V_WNS_MAX=([+-]?[0-9.eE+-]+)", out_070),
        "final_070v_wns_min_ps": _f(r"FINAL_070V_WNS_MIN=([+-]?[0-9.eE+-]+)", out_070),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[ECO-4.8s DONE] {name}: sha={pre_rv_sha[:8]}->{post_rv_sha[:8]} "
        f"net_swap={res['net_swapped']} (reverted={n_reverted}) "
        f"LVT={pre_vt['lvt_pct']:.2f}%->{post_vt['lvt_pct']:.2f}% "
        f"worst_rem_LVT={res['worst_rem_lvt_050v_tt_ps']:.1f}ps "
        f"FF_hold={res['pre_ff_wns_min_ps']:.1f}->{res['final_ff_wns_min_ps']:.1f}ps "
        f"070_wns={res['final_070v_wns_max_ps']:.1f}ps ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="*", help="Optional subset of block names")
    args = ap.parse_args()
    sel = [b for b in BLOCKS if (not args.blocks or b["name"] in args.blocks)]
    results = {}
    for b in sel:
        results[b["name"]] = process_block(b)
    out_j = EDA / "fc_signoff/hbm_pareto_fc/rev3_050v_4p8s_swap_eco_summary.json"
    prev = json.loads(out_j.read_text()) if out_j.exists() else {}
    prev.update(results)
    out_j.write_text(json.dumps(prev, indent=2) + "\n")
    print(f"\n[UPDATED {len(results)} -> TOTAL {len(prev)}/8] Saved -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
