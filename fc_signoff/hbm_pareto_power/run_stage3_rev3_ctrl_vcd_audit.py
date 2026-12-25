#!/usr/bin/env python3
"""Stage-3 Rev-3 Controller (pc_hbm3e_ctrl_rev3 ECO11b fc24591f28e0) Strict-VT MIXED_LVT_SLVT
SDF-VCD Power, ICGx2 Clock-Gating, 5x Compact-v2 8T SRAM, di/dt, Glitch & 55C/90C Thermal Audit.

Consumes all 14/14 atomic dual-VT SDF-VCDs (win1..win7 x 0.70V@1.000G & 0.50V@0.500G) in
results/rev3_stage2_vcds/ across 55C and 90C (= 28 live --strict-vt C++17 replays):
  - ZERO synthetic --vt-override, --strict-vt ALWAYS ON
  - Simultaneous LVT + SLVT Liberty loading at both 0.70V & 0.50V
  - Exact per-VT BSIM4 thermal leakage scaling (LVT & SLVT independently)
  - 5x Compact-v2 8T SRAMs (u_mtc, u_dbc0, u_dbc1, u_mbpf, u_buf) w/ native 55C/90C BSIM4 .libs
  - ZERO blk_avfs_canary_500 (Rev-3 mandatory_zero_avfs_everywhere invariant!)
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Any

sys.path.insert(0, "/home/matt/compression/fc_signoff/hbm_pareto_power")
import run_rev3_mixed_vt_audit as r3

MANIFEST_PATH = "/home/matt/compression/results/rev3_stage2_vcds/rev3_stage2_vcd_manifest.json"
OUT_JSON_PATH = "/home/matt/compression/results/stage3_rev3_ctrl_vcd_power_audit.json"
CTRL_DIR = f"{r3.S3_DIR}/ctrl_rev3"
CTRL_V = f"{CTRL_DIR}/pc_hbm3e_ctrl_rev3_routed.v"
CTRL_SP = f"{CTRL_DIR}/pc_hbm3e_ctrl_rev3.spef"
WRAP_DIR = f"{r3.S3_DIR}/stage3_wrappers"

WINDOW_META = {
    "win1_rev3_q4_hum_vbq_2bankdbc":        ("CPU", "Q4+HUM+VBQ+2-bank 8T DBC active"),
    "win2_rev3_mbpf_mshr32_sparse":         ("CPU", "Sparse MBPF+MSHR32 random"),
    "win3_rev3_1w64b_mode00_icg_zerocodec": ("CPU", "Mode=00 1w64B zero-codec ICG"),
    "win4_rev3_q4_uncomp_quorum_drainfree": ("CPU", "Rev-3 Q4-Uncomp + Global Quorum drain-free"),
    "win5_rev3_cslot8_parallel_codec":      ("CPU", "Rev-3 N_CSLOT=8 parallel codec"),
    "win6_rev3_gpu_gemv_512b_active":       ("GPU", "GPU 512B flat GEMV active"),
    "win7_rev3_gpu_sparse_idletag_pt":      ("GPU", "GPU Idle-Tag Auto-PT (0% codec)"),
}

TELEM_NAMES = (
    "clk", "rst_n", "codec_clk_en",
    "stat_icg_mshr_en", "stat_icg_vbq_en", "stat_icg_q4_en",
    "obs_mtc_ce", "obs_dbc0_ce", "obs_dbc1_ce", "obs_mbpf_ce", "obs_buf_ce",
)


def ensure_rev3_5macros_wrapper() -> tuple[str, str]:
    """Zero-AVFS 5x Compact-v2 8T SRAM wrapper matching tb_rev3_stage2_replay.dut."""
    os.makedirs(WRAP_DIR, exist_ok=True)
    vp = os.path.join(WRAP_DIR, "rev3_5macros_8t_only.v")
    sp = os.path.join(WRAP_DIR, "rev3_5macros_8t_only.spef")
    pathlib.Path(vp).write_text("""module rev3_5macros_8t_only (
  clk_sram,
  mtc_sram_ce, mtc_sram_we, mtc_sram_addr, mtc_data_wdata, mtc_data_rdata,
  mtc_tag_wdata, mtc_tag_way_we, mtc_tag_rdata,
  dbc0_sram_ce, dbc0_sram_we, dbc0_sram_addr, dbc0_data_wdata, dbc0_data_rdata,
  dbc0_tag_wdata, dbc0_tag_way_we, dbc0_tag_rdata,
  dbc1_sram_ce, dbc1_sram_we, dbc1_sram_addr, dbc1_data_wdata, dbc1_data_rdata,
  dbc1_tag_wdata, dbc1_tag_way_we, dbc1_tag_rdata,
  mbpf_sram_ce, mbpf_sram_we, mbpf_sram_addr, mbpf_sram_wdata, mbpf_sram_rdata,
  buf_sram_ce, buf_sram_we, buf_sram_addr, buf_sram_wdata, buf_sram_rdata
);
  input clk_sram;
  input mtc_sram_ce, mtc_sram_we;
  input dbc0_sram_ce, dbc0_sram_we, dbc1_sram_ce, dbc1_sram_we;
  input mbpf_sram_ce, mbpf_sram_we, buf_sram_ce, buf_sram_we;
  input [8:0] mtc_sram_addr, dbc0_sram_addr, dbc1_sram_addr;
  input [10:0] mbpf_sram_addr;
  input [7:0] buf_sram_addr;
  input [3:0] mtc_tag_way_we, dbc0_tag_way_we, dbc1_tag_way_we;
  input [71:0] mtc_tag_wdata;
  output [71:0] mtc_tag_rdata;
  input [95:0] dbc0_tag_wdata, dbc1_tag_wdata;
  output [95:0] dbc0_tag_rdata, dbc1_tag_rdata;
  input [1:0] mbpf_sram_wdata;
  output [1:0] mbpf_sram_rdata;
  input [255:0] mtc_data_wdata, dbc0_data_wdata, dbc1_data_wdata, buf_sram_wdata;
  output [255:0] mtc_data_rdata, dbc0_data_rdata, dbc1_data_rdata, buf_sram_rdata;

  sram_mtc_16kb_8t u_mtc (.clk(clk_sram), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr),
    .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata),
    .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata));
  sram_dbc_16kb_8t u_dbc0 (.clk(clk_sram), .ce(dbc0_sram_ce), .we(dbc0_sram_we), .addr(dbc0_sram_addr),
    .data_wdata(dbc0_data_wdata), .data_rdata(dbc0_data_rdata),
    .tag_wdata(dbc0_tag_wdata), .tag_way_we(dbc0_tag_way_we), .tag_rdata(dbc0_tag_rdata));
  sram_dbc_16kb_8t u_dbc1 (.clk(clk_sram), .ce(dbc1_sram_ce), .we(dbc1_sram_we), .addr(dbc1_sram_addr),
    .data_wdata(dbc1_data_wdata), .data_rdata(dbc1_data_rdata),
    .tag_wdata(dbc1_tag_wdata), .tag_way_we(dbc1_tag_way_we), .tag_rdata(dbc1_tag_rdata));
  sram_mbpf_512b_8t u_mbpf (.clk(clk_sram), .ce(mbpf_sram_ce), .we(mbpf_sram_we), .addr(mbpf_sram_addr),
    .wdata(mbpf_sram_wdata), .rdata(mbpf_sram_rdata));
  sram_beatbuf_8kb_8t u_buf (.clk(clk_sram), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr),
    .wdata(buf_sram_wdata), .rdata(buf_sram_rdata));
endmodule
""")
    pathlib.Path(sp).write_text('*SPEF "IEEE 1481-1998"\n*T_UNIT 1 PS\n*C_UNIT 1 FF\n*D_NET clk_sram 22.0\n*END\n')
    return vp, sp


def sram_8t_libs_zero_avfs(rail: str, temp_c: int) -> list[str]:
    vtag = "0700" if rail == "070v" else "0500"
    ctag = f"TT_{vtag}_{temp_c}C"
    sdir = f"{r3.S3_DIR}/sram_libs_8t"
    return [
        f"{sdir}/{m}/{m}_{ctag}.lib"
        for m in ("sram_mtc_16kb_8t", "sram_dbc_16kb_8t", "sram_mbpf_512b_8t", "sram_beatbuf_8kb_8t")
    ]


def parse_vcd_telemetry(vcd_path: str) -> dict[str, Any]:
    """Fast single-pass scan of dut telemetry & post-reset active window [tstart_ps, tend_ps]."""
    id_to_name: dict[str, str] = {}
    target_set = set(TELEM_NAMES)
    depth = 0
    in_dut = False
    with open(vcd_path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("$enddefinitions"):
                break
            if line.startswith("$scope "):
                parts = line.split()
                depth += 1
                in_dut = (depth == 2 and len(parts) >= 3 and parts[2] == "dut")
            elif line.startswith("$upscope"):
                depth -= 1
                in_dut = (depth == 2)
            elif in_dut and line.startswith("$var "):
                parts = line.split()
                if len(parts) >= 5 and parts[4] in target_set:
                    id_to_name[parts[3]] = parts[4]

        state = {nm: "0" for nm in TELEM_NAMES}
        cur_t = 0.0
        t_rst_release = None
        t_max = 0.0
        n_clk_post_rst = 0
        high_cycles = {nm: 0 for nm in TELEM_NAMES if nm not in ("clk", "rst_n")}

        for line in f:
            if not line:
                continue
            c0 = line[0]
            if c0 == "#":
                cur_t = float(line[1:].strip())
                if cur_t > t_max:
                    t_max = cur_t
            elif c0 in ("0", "1", "x", "X", "z", "Z"):
                vid = line[1:].strip()
                nm = id_to_name.get(vid)
                if nm is not None:
                    prev = state[nm]
                    state[nm] = c0
                    if nm == "rst_n" and prev != "1" and c0 == "1" and t_rst_release is None:
                        t_rst_release = cur_t
                    elif nm == "clk" and prev == "0" and c0 == "1":
                        if t_rst_release is not None and cur_t > t_rst_release:
                            n_clk_post_rst += 1
                            for k in high_cycles:
                                if state[k] == "1":
                                    high_cycles[k] += 1

    tstart_ps = (t_rst_release + 1.0) if t_rst_release is not None else 0.0
    duty = {f"{k}_pct": round(100.0 * v / max(1, n_clk_post_rst), 3) for k, v in high_cycles.items()}
    return {
        "vcd_path": vcd_path,
        "t_rst_release_ps": t_rst_release,
        "tstart_ps": tstart_ps,
        "tend_ps": t_max,
        "n_clk_post_rst": n_clk_post_rst,
        "duty": duty,
    }


def run_one_replay(job: tuple[dict[str, Any], dict[str, Any], int, str, str]) -> tuple[str, str, int, dict[str, Any]]:
    entry, telem, temp_c, wrap_v, wrap_sp = job
    win = entry["window"]
    rail = "070v" if entry["corner"].startswith("0p70v") else "050v"
    tclk_ps = 1000.0 / float(entry["freq_ghz"])
    slew_tsv = f"{CTRL_DIR}/pc_hbm3e_ctrl_rev3@{rail}_MIXED.slew.tsv"
    scopes = [
        f"dut:{wrap_v}:{wrap_sp}",
        f"dut.u_ctrl:{CTRL_V}:{CTRL_SP}:{slew_tsv}",
    ]
    extra_libs = sram_8t_libs_zero_avfs(rail, temp_c)
    t0 = time.time()
    res = r3.run_strict_vt_power(
        rail=rail,
        temp_c=temp_c,
        tclk_ps=tclk_ps,
        scopes=scopes,
        vcd_path=entry["vcd_path"],
        tstart_ps=telem["tstart_ps"],
        tend_ps=telem["tend_ps"],
        extra_libs=extra_libs,
        validate_only=False,
    )
    res["wall_s"] = round(time.time() - t0, 2)
    res["window"] = win
    res["domain"] = WINDOW_META[win][0]
    res["telemetry"] = telem["duty"]
    res["n_clk_post_rst"] = telem["n_clk_post_rst"]
    res["p_32pc_7nm_w"] = round(res["p_tot_mw"] * 32.0 / 1000.0, 4)
    # 3nm scaling: dyn * 0.55 + leak * 0.60
    p_3nm_mw = res["p_dyn_mw"] * 0.55 + res["p_leak_mw"] * 0.60
    res["p_1pc_3nm_mw"] = round(p_3nm_mw, 4)
    res["p_32pc_3nm_w"] = round(p_3nm_mw * 32.0 / 1000.0, 4)
    return (win, rail, temp_c, res)


def main() -> int:
    t_all = time.time()
    man = json.loads(pathlib.Path(MANIFEST_PATH).read_text())
    wrap_v, wrap_sp = ensure_rev3_5macros_wrapper()

    # Step 1: Parse telemetry & post-reset windows in parallel across processes
    print(f"[STEP 1] Parsing post-reset telemetry on {len(man['vcds'])} atomic Rev-3 Stage-2 SDF-VCDs...", flush=True)
    telem_by_path: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=7) as ex:
        futs = {ex.submit(parse_vcd_telemetry, e["vcd_path"]): e for e in man["vcds"]}
        for fut in as_completed(futs):
            e = futs[fut]
            tm = fut.result()
            telem_by_path[e["vcd_path"]] = tm
            d = tm["duty"]
            print(
                f"  {e['window']:38s} {e['corner']:16s} | cyc={tm['n_clk_post_rst']:4d} "
                f"| codec_en={d['codec_clk_en_pct']:6.2f}% "
                f"| icg[mshr={d['stat_icg_mshr_en_pct']:5.1f} vbq={d['stat_icg_vbq_en_pct']:5.1f} q4={d['stat_icg_q4_en_pct']:5.1f}%] "
                f"| sram_ce[mtc={d['obs_mtc_ce_pct']:4.1f} dbc0={d['obs_dbc0_ce_pct']:4.1f} dbc1={d['obs_dbc1_ce_pct']:4.1f}%]",
                flush=True,
            )

    # Step 2: Run all 28 live --strict-vt MIXED_LVT_SLVT C++17 replays (7 win x 2 rails x 2 temps)
    jobs = [(e, telem_by_path[e["vcd_path"]], tc, wrap_v, wrap_sp) for e in man["vcds"] for tc in (55, 90)]
    print(f"\n[STEP 2] Running {len(jobs)} live --strict-vt MIXED_LVT_SLVT C++17 replays (4 workers)...", flush=True)
    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_one_replay, j): j for j in jobs}
        for fut in as_completed(futs):
            win, rail, tc, res = fut.result()
            key = f"{win}__{rail}_{tc}C"
            results[key] = res
            print(
                f"  [{win:38s} {rail}_{tc}C] cov={res['vcd_net_coverage_pct']:6.2f}% miss={res['missing_lib_cells']} "
                f"| {res['power_vt']}({res['lvt_cell_pct']:.2f}%L/{res['slvt_cell_pct']:.2f}%SL) "
                f"| 1PC={res['p_tot_mw']:6.2f}mW (dyn={res['p_dyn_mw']:6.2f} lk={res['p_leak_mw']:5.2f} sram_dyn={res['p_macro_dyn_mw']:4.2f} sram_lk={res['p_macro_leak_uw']/1000:.3f}) "
                f"| 32PC: 7nm={res['p_32pc_7nm_w']:.3f}W 3nm={res['p_32pc_3nm_w']:.3f}W | peak={res['p_peak_cyc_mw']:.1f}mW di/dt={res['peak_didt_ma_per_ns']:.0f}mA/ns [{res['wall_s']}s]",
                flush=True,
            )

    # Build crisp per-corner summary table
    summary_by_corner: dict[str, Any] = {}
    for rail in ("070v", "050v"):
        for tc in (55, 90):
            ck = f"{rail}_{tc}C"
            rows = {}
            for win in WINDOW_META:
                r = results[f"{win}__{ck}"]
                rows[win] = {
                    "domain": r["domain"],
                    "freq_ghz": r["freq_ghz"],
                    "n_cycles": round(r["n_cycles"], 1),
                    "vcd_net_coverage_pct": r["vcd_net_coverage_pct"],
                    "p_1pc_tot_mw": round(r["p_tot_mw"], 4),
                    "p_1pc_dyn_mw": round(r["p_dyn_mw"], 4),
                    "p_1pc_clk_mw": round(r["p_clk_mw"], 4),
                    "p_1pc_sram_dyn_mw": round(r["p_macro_dyn_mw"], 4),
                    "p_1pc_leak_mw": round(r["p_leak_mw"], 4),
                    "p_1pc_sram_leak_mw": round(r["p_macro_leak_uw"] / 1000.0, 4),
                    "p_1pc_ctrl_leak_mw": round((r["p_lvt_leak_uw"] + r["p_slvt_leak_uw"]) / 1000.0, 4),
                    "p_1pc_peak_cyc_mw": round(r["p_peak_cyc_mw"], 3),
                    "peak_didt_ma_per_ns": round(r["peak_didt_ma_per_ns"], 2),
                    "glitch_pct_of_dyn": round(r["glitch_intra_pct_of_dyn"], 2),
                    "p_32pc_7nm_w": r["p_32pc_7nm_w"],
                    "p_32pc_3nm_w": r["p_32pc_3nm_w"],
                    "telemetry": r["telemetry"],
                }
            cpu_w = [rows[w]["p_32pc_7nm_w"] for w in WINDOW_META if WINDOW_META[w][0] == "CPU"]
            gpu_w = [rows[w]["p_32pc_7nm_w"] for w in WINDOW_META if WINDOW_META[w][0] == "GPU"]
            cpu_3nm = [rows[w]["p_32pc_3nm_w"] for w in WINDOW_META if WINDOW_META[w][0] == "CPU"]
            gpu_3nm = [rows[w]["p_32pc_3nm_w"] for w in WINDOW_META if WINDOW_META[w][0] == "GPU"]
            summary_by_corner[ck] = {
                "windows": rows,
                "cpu_32pc_7nm_w_range": [round(min(cpu_w), 4), round(max(cpu_w), 4)],
                "gpu_32pc_7nm_w_range": [round(min(gpu_w), 4), round(max(gpu_w), 4)],
                "cpu_32pc_3nm_w_range": [round(min(cpu_3nm), 4), round(max(cpu_3nm), 4)],
                "gpu_32pc_3nm_w_range": [round(min(gpu_3nm), 4), round(max(gpu_3nm), 4)],
            }

    sample = next(iter(results.values()))
    out = {
        "schema_version": "stage3_rev3_ctrl_vcd_power_audit_v1.0",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "wall_s": round(time.time() - t_all, 2),
        "module": "pc_hbm3e_ctrl_rev3",
        "eco_tag": "ECO11b_EXHAUSTIVE_050V_4P8S_SYNC_IS",
        "routed_v_sha256": man["routed_v_sha256"],
        "timing_vt": "MIXED_LVT_SLVT",
        "power_vt": sample["power_vt"],
        "synthetic_vt_remap": sample["synthetic_vt_remap"],
        "strict_vt": sample["strict_vt"],
        "lvt_cell_count": sample["lvt_cell_count"],
        "slvt_cell_count": sample["slvt_cell_count"],
        "lvt_cell_pct": round(sample["lvt_cell_pct"], 2),
        "slvt_cell_pct": round(sample["slvt_cell_pct"], 2),
        "sram_macros_per_pc": ["sram_mtc_16kb_8t", "sram_dbc_16kb_8t (x2)", "sram_mbpf_512b_8t", "sram_beatbuf_8kb_8t"],
        "avfs_present": False,
        "n_vcds_audited": len(man["vcds"]),
        "n_replays": len(results),
        "all_missing_zero": all(r["missing_lib_cells"] == 0 for r in results.values()),
        "min_vcd_cov_pct": round(min(r["vcd_net_coverage_pct"] for r in results.values()), 3),
        "summary_by_corner": summary_by_corner,
        "raw_runs": results,
    }
    pathlib.Path(OUT_JSON_PATH).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nALL {len(results)}/28 REPLAYS COMPLETE in {out['wall_s']}s -> {OUT_JSON_PATH}")
    print(f"  all_missing_zero={out['all_missing_zero']} min_vcd_cov_pct={out['min_vcd_cov_pct']}% "
          f"VT={out['power_vt']} ({out['lvt_cell_pct']}%L/{out['slvt_cell_pct']}%SL, synthetic={out['synthetic_vt_remap']})")
    for ck in ("070v_90C", "050v_90C", "050v_55C"):
        sc = summary_by_corner[ck]
        print(f"  {ck}: CPU 32-PC 7nm={sc['cpu_32pc_7nm_w_range']}W (3nm={sc['cpu_32pc_3nm_w_range']}W) | "
              f"GPU 32-PC 7nm={sc['gpu_32pc_7nm_w_range']}W (3nm={sc['gpu_32pc_3nm_w_range']}W)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
