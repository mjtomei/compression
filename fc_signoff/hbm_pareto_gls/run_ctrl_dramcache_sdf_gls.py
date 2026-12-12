#!/usr/bin/env python3
"""Priority #1A: 100.00% Real 3D .spef SDF-GLS + Mandatory noisy_clk_io + Cliff
Signoff for %50's NEW CPU DRAM-Cache Controller (pc_hbm3e_ctrl_dramcache) +
%53's 4 Real BSIM4 6T HD SRAMs (sram_mtc_16kb_6t, sram_dbc_16kb_6t,
sram_mbpf_512b_6t, sram_beatbuf_8kb_6t) — ZERO BLACK BOXES!

Runs ALL tests from %50/%54's canonical zero-blackbox suite:
  T0 (Reset/X-prop audit + explicit t=0 1'bx boot proof),
  Z1/Z2/Z3 (K=32 4KB & K=16 512B zsmalloc O(1) LIFO),
  T9-T11 & M10-M11 (Pass-Through, 4-Mode GPU 4KB & Raw PT, 0% codec_clk_en),
  C1..C8 (1w_64B+SD inline-ECC + K=4 MBPF bypass, Q4_64T_512B subsector + WAY_ZERO,
          Lazy-Victim compress + CR<1.15x bypass + stale/incomp-LRU evict,
          16KB/PC WB DBC coalescing + eviction invalidate, serial 4B+1B HBM tag probe,
          K=16 4B back-pointer 2-to-1 compaction + atomic interlock,
          3-Wall Roofline PSEL_MODE convergence BOTH directions,
          Staggered 64MB-chunk dirty-drain FSM)!
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET_DIR = GLS / "netlists"
SDF_DIR = GLS / "tiles_banks_sdf"
WK = GLS / "ctrl_dramcache_work"
WK.mkdir(parents=True, exist_ok=True)
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
MEM = GLS / "lib/sram_rom_sdf_models.v"
DCA_TB_SRC = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/gls_work/tb_dc_zero_blackbox_dca.v")
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

MOD = "pc_hbm3e_ctrl_dramcache"
REMOTE_DIR = "/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache/pc_hbm3e_ctrl_dramcache"


def pull_and_prepare() -> dict:
    """Pull routed netlist + 3-corner real 3D .spef SDFs via gen_remote_sdf.py, fold & partition256."""
    routed_v = NET_DIR / f"{MOD}_routed.v"
    part_v = WK / f"{MOD}_part256.v"
    sdf_map = {
        "070v_tt": WK / f"ctrl_dc_070v_tt_part256.sdf",
        "050v_tt": WK / f"ctrl_dc_050v_tt_part256.sdf",
        "ff_hold": WK / f"ctrl_dc_ff_hold_part256.sdf",
        "ff_hold_skew30": WK / f"ctrl_dc_ff_hold_skew30_part256.sdf",
    }
    if not (routed_v.exists() and (SDF_DIR / f"{MOD}_070v_tt.sdf").exists()) or "--force-pull" in sys.argv:
        subprocess.run(
            [
                "python3", str(GLS / "gen_remote_sdf.py"),
                MOD,
                f"{REMOTE_DIR}/{MOD}_routed.v",
                f"{REMOTE_DIR}/{MOD}.spef",
                "--per70-ps", "740.0",
                "--per50-ps", "2924.0",
            ],
            check=True,
        )

    if not (part_v.exists() and all(p.exists() for p in sdf_map.values())) or "--force-pull" in sys.argv:
        inst_map = partition_flat_netlist(routed_v, part_v, bucket_size=256)
        for tag, skew in [("070v_tt", 0.0), ("050v_tt", 0.0), ("ff_hold", 0.0), ("ff_hold_skew30", 30.0)]:
            raw_t = "ff_hold" if tag.startswith("ff_hold") else tag
            fold_p = WK / f"ctrl_dc_{tag}_folded.sdf"
            normalize_sdf(SDF_DIR / f"{MOD}_{raw_t}.sdf", fold_p, hold_skew_ps=skew, fold_interconnect=True)
            remap_sdf_instances(fold_p, sdf_map[tag], inst_map)

    raw_txt = routed_v.read_text()
    std_tot = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", raw_txt, re.M))
    ties = len(re.findall(r"^\s*TIE(?:HI|LO)x1_ASAP7_75t_SL\s+", raw_txt, re.M))
    n_dff_asr = len(re.findall(r"^\s*DFFASRHQN\w+\s+", raw_txt, re.M))
    n_dff_hq = len(re.findall(r"^\s*DFFHQN\w+\s+", raw_txt, re.M))
    active = std_tot - ties
    ann = len(re.findall(r"\(CELL\b", sdf_map["070v_tt"].read_text()))
    sta_sum = json.loads((SDF_DIR / f"{MOD}_sta_summary.json").read_text()) if (SDF_DIR / f"{MOD}_sta_summary.json").exists() else {}
    return {
        "part_v": part_v,
        "sdfs": sdf_map,
        "timing_active_cells": active,
        "sdf_annotated_cells": ann,
        "sdf_coverage_pct": round(100.0 * ann / max(1, active), 3),
        "dff_sync": n_dff_hq,
        "dff_async": n_dff_asr,
        "sta_summary": sta_sum,
    }


def build_sdf_tb(src_tb: Path, out_tb: Path, sdf_p: Path, cfg: dict) -> None:
    """Transform %54's zero-blackbox DCA TB into a full 3D-SDF + BUG-06 clk_sram + optional noisy_clk_io TB."""
    s = src_tb.read_text()
    t_per = 1.0 / cfg["fq"]
    drv_ns = cfg["drv"]
    cts_ns = cfg["cts"]
    noisy = cfg.get("noisy")

    # 1. Replace clock generator (+ BUG-06 matched clk_sram leaf clock for %53's 4 real BSIM4 SRAMs)
    if noisy:
        seed = noisy["seed"]
        jp = noisy["j_per_ps"] / 1000.0
        jd = noisy["j_dcd_ps"] / 1000.0
        dlo, dhi = noisy["din_ps"][0] / 1000.0, noisy["din_ps"][1] / 1000.0
        rj = noisy["rst_jit_ps"] / 1000.0
        clk_block = f"""    localparam real T_CLK = {t_per:.6f};
    reg clk = 1'b0;
    wire #({cts_ns:.4f}) clk_sram = clk;
    reg [31:0] prng = 32'h{seed:08X};
    function [31:0] next_u32(input [31:0] x);
        begin x = x ^ (x << 13); x = x ^ (x >> 17); x = x ^ (x << 5); next_u32 = x; end
    endfunction
    function real urand(input [31:0] x);
        begin urand = (x[23:0] / 16777216.0); end
    endfunction
    real cur_per = {t_per:.6f}, cur_hi = {t_per/2.0:.6f};
    real min_per_ps = 1e9, max_per_ps = 0.0, min_hi_ps = 1e9, max_hi_ps = 0.0;
    real d_g0 = {(dlo+dhi)/2:.4f}, d_g1 = {(dlo+dhi)/2:.4f}, d_g2 = {(dlo+dhi)/2:.4f};
    real d_g3 = {(dlo+dhi)/2:.4f}, d_g4 = {(dlo+dhi)/2:.4f}, d_g5 = {(dlo+dhi)/2:.4f};
    real min_din_ps = 1e9, max_din_ps = 0.0;
    real last_clk_edge = 0.0;
    integer cyc_num = 0;
    initial begin
        clk = 1'b0;
        forever begin
            prng = next_u32(prng); cur_per = {t_per:.6f} + (2.0 * urand(prng) - 1.0) * {jp:.6f};
            prng = next_u32(prng); cur_hi  = (cur_per * 0.5) + (2.0 * urand(prng) - 1.0) * {jd:.6f};
            if (cur_hi < 0.08) cur_hi = 0.08;
            if (cur_hi > cur_per - 0.08) cur_hi = cur_per - 0.08;
            if (cur_per * 1000.0 < min_per_ps) min_per_ps = cur_per * 1000.0;
            if (cur_per * 1000.0 > max_per_ps) max_per_ps = cur_per * 1000.0;
            if (cur_hi  * 1000.0 < min_hi_ps)  min_hi_ps  = cur_hi  * 1000.0;
            if (cur_hi  * 1000.0 > max_hi_ps)  max_hi_ps  = cur_hi  * 1000.0;
            prng = next_u32(prng); d_g0 = {dlo:.6f} + urand(prng) * {dhi-dlo:.6f};
            prng = next_u32(prng); d_g1 = {dlo:.6f} + urand(prng) * {dhi-dlo:.6f};
            prng = next_u32(prng); d_g2 = {dlo:.6f} + urand(prng) * {dhi-dlo:.6f};
            prng = next_u32(prng); d_g3 = {dlo:.6f} + urand(prng) * {dhi-dlo:.6f};
            prng = next_u32(prng); d_g4 = {dlo:.6f} + urand(prng) * {dhi-dlo:.6f};
            prng = next_u32(prng); d_g5 = {dlo:.6f} + urand(prng) * {dhi-dlo:.6f};
            if (d_g0*1000.0 < min_din_ps) min_din_ps = d_g0*1000.0;
            if (d_g0*1000.0 > max_din_ps) max_din_ps = d_g0*1000.0;
            if (d_g3*1000.0 < min_din_ps) min_din_ps = d_g3*1000.0;
            if (d_g3*1000.0 > max_din_ps) max_din_ps = d_g3*1000.0;
            #(cur_per - cur_hi);
            clk = 1'b1;
            last_clk_edge = $realtime;
            cyc_num = cyc_num + 1;
            #(cur_hi);
            clk = 1'b0;
        end
    end
    reg out_mon_arm = 1'b0;
    real min_out_su_ps = 1e9, min_out_hd_ps = 1e9;
    integer v_out_su = 0, v_out_hd = 0, v_out_x = 0;"""
        rst_deassert = f"rst_n <= #({dlo:.4f} + {rj:.4f}) 1'b1;"
    else:
        clk_block = f"""    localparam real T_CLK = {t_per:.6f};
    reg clk = 1'b0;
    wire #({cts_ns:.4f}) clk_sram = clk;
    always #(T_CLK/2.0) clk = ~clk;"""
        rst_deassert = f"rst_n <= #({drv_ns:.4f}) 1'b1;"

    s = re.sub(
        r"    localparam real T_CLK = 1\.0;[^\n]*\n    reg clk = 1'b0;\n    always #\(T_CLK/2\.0\) clk = ~clk;",
        clk_block,
        s,
        count=1,
    )

    # 2. Clock all 4 real %53 BSIM4 SRAMs on BUG-06 matched clk_sram
    for inst in ("u_real_mtc_16kb", "u_real_beatbuf_8kb", "u_real_dbc_16kb", "u_real_mbpf_512b"):
        s = re.sub(
            rf"({inst}\s*\(\s*\n\s*)\.clk\(clk\)",
            r"\1.clk(clk_sram)",
            s,
            count=1,
        )

    # 3. Replace #0.02 BFM drive delays
    if noisy:
        grp_map = [
            (r"(host_req_\w+|host_wdata\w*|host_rdata_ready)\s*<=\s*#0\.02", r"\1 <= #(d_g0)"),
            (r"(hbm_cmd_ready|hbm_wdata_ready|hbm_rdata\w*|hbm_inline_\w+)\s*<=\s*#0\.02", r"\1 <= #(d_g1)"),
            (r"(bk_cmd_ready|bk_wdata_ready|bk_rdata\w*)\s*<=\s*#0\.02", r"\1 <= #(d_g2)"),
            (r"(codec_cmd_ready|codec_in_ready|codec_out_\w+|codec_done|codec_bypass_flag)\s*<=\s*#0\.02", r"\1 <= #(d_g3)"),
            (r"(csr_\w+|cfg_\w+|avfs_canary_code|compact_\w+)\s*<=\s*#0\.02", r"\1 <= #(d_g4)"),
        ]
        for pat, rep in grp_map:
            s = re.sub(pat, rep, s)
        s = s.replace("<= #0.02", "<= #(d_g5)")
    else:
        s = s.replace("<= #0.02", f"<= #({drv_ns:.4f})")

    # 4. Continuous primary output stability monitor (noisy_clk_io) & t0_x_ok decl
    mon_block = ""
    if noisy:
        out_su, out_hd = noisy["out_win_ps"][0] / 1000.0, noisy["out_win_ps"][1] / 1000.0
        mon_block = f"""
    wire [13:0] mon_outs = {{
        host_req_ready, host_wdata_ready, host_rdata_valid, host_resp_valid,
        hbm_cmd_valid, hbm_wdata_valid, bk_cmd_valid, bk_wdata_valid,
        mtc_sram_ce, dbc_sram_ce, mbpf_sram_ce, buf_sram_ce,
        codec_clk_en, codec_cmd_valid
    }};
    always @(mon_outs) begin
        if (out_mon_arm && rst_n === 1'b1) begin
            real dt_after, dt_before;
            if (^mon_outs === 1'bx || ^mon_outs === 1'bz) v_out_x = v_out_x + 1;
            dt_after = $realtime - last_clk_edge;
            dt_before = cur_per - dt_after;
            if (dt_after >= 0.001 && dt_after < cur_per * 0.5) begin
                if (dt_after * 1000.0 < min_out_hd_ps) min_out_hd_ps = dt_after * 1000.0;
                if (dt_after < {out_hd:.6f}) v_out_hd = v_out_hd + 1;
            end
            if (dt_before >= 0.001 && dt_before < cur_per) begin
                if (dt_before * 1000.0 < min_out_su_ps) min_out_su_ps = dt_before * 1000.0;
                if (dt_before < {out_su:.6f}) v_out_su = v_out_su + 1;
            end
        end
    end
"""
    s = s.replace("    integer mi;", f"    integer mi, t0_x_ok;\n{mon_block}", 1)

    # 5. Inject $sdf_annotate + explicit t=0 1'bx boot check at start of initial begin
    init_inject = f"""    initial begin
        t0_x_ok = 0;
        $sdf_annotate("{sdf_p}", dut);
        #0.05;
        if (host_req_ready === 1'bx && hbm_cmd_valid === 1'bx && bk_cmd_valid === 1'bx) begin
            t0_x_ok = 1;
            $display("[PASS] T0_XBOOT: pc_hbm3e_ctrl_dramcache boots at explicit 1'bx!");
        end
        // Zero memories cleanly"""
    s = s.replace("    initial begin\n        // Zero memories cleanly", init_inject, 1)

    # 6. Wait settle delta after reset clocks before T0 state check, arm out_mon_arm after rst_n=1
    s = s.replace(
        "        repeat (6) @(posedge clk);\n        if (hbm_cmd_valid !== 1'b0",
        f"        repeat (8) @(posedge clk);\n        #({min(0.55, t_per*0.4):.4f});\n        if (hbm_cmd_valid !== 1'b0",
        1,
    )
    if noisy:
        s = re.sub(
            r"rst_n\s*<=\s*#[^;]+1'b1;",
            f"{rst_deassert}\n        repeat (2) @(posedge clk); out_mon_arm = 1'b1;",
            s,
            count=1,
        )

    # 7. Print SDF + noisy summary before $finish
    noisy_print = (
        '        $display("DC_NOISY_METRICS per=[%.1f,%.1f] hi=[%.1f,%.1f] din=[%.1f,%.1f] out_su=%.1f out_hd=%.1f v_out=%0d/%0d/%0d",\n'
        '                 min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps,\n'
        '                 min_out_su_ps, min_out_hd_ps, v_out_su, v_out_hd, v_out_x);\n'
        if noisy else ""
    )
    s = s.replace(
        "        $finish;",
        f'        $display("DC_SDF_SUMMARY t0_x=%0d errs=%0d x_viols=%0d clk_gate_viols=%0d mtc_h=%0d mtc_m=%0d dbc_h=%0d dbc_m=%0d probes=%0d lazy=%0d comp=%0d drains=%0d psel=%0d",\n'
        f'                 t0_x_ok, errs, x_viols, clk_gate_viols, stat_mtc_hits, stat_mtc_misses, stat_dbc_hits, stat_dbc_misses,\n'
        f'                 stat_tag_probes, stat_lazy_comps, stat_compactions_done, stat_chunk_drains, stat_psel_mode);\n'
        f'{noisy_print}        $finish;',
        1,
    )
    out_tb.write_text(s)


def run_corner(part_v: Path, sdf_p: Path, cfg: dict) -> tuple[str, dict]:
    cn = cfg["cn"]
    tb = WK / f"tb_dc_sdf_{cn}.v"
    bp = WK / f"sim_dc_sdf_{cn}"
    build_sdf_tb(DCA_TB_SRC, tb, sdf_p, cfg)
    ts = time.perf_counter()
    subprocess.run(
        [IV, "-g2012", "-gspecify", f"-T{cfg['tmode']}", "-o", str(bp),
         str(LIB), str(MEM), str(part_v), str(tb)],
        check=True, capture_output=True,
    )
    plusargs = [
        f"+SRAM_MTC16_DELAY_NS={cfg['sram_mtc']:.4f}",
        f"+SRAM_DBC16_DELAY_NS={cfg['sram_dbc']:.4f}",
        f"+SRAM_MBPF_DELAY_NS={cfg['sram_mbpf']:.4f}",
        f"+SRAM_DELAY_NS={cfg['sram_buf']:.4f}",
    ]
    sim_to = 90 if cfg.get("is_cliff") else 360
    timed_out = False
    try:
        p = subprocess.run([VV, str(bp), *plusargs], capture_output=True, text=True, timeout=sim_to)
        out = p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        out = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")) + "\n" + (e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or ""))
        out += "\n[CLIFF_TIMEOUT_FSM_COLLAPSE]\n"
    dt = time.perf_counter() - ts
    (WK / f"dc_sdf_{cn}.log").write_text(out)

    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_rst = 10.0 * (1.0 / cfg["fq"])
    sv = hv = rv = 0
    samps: list[str] = []
    for ln in out.splitlines():
        m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if m and float(m.group(2)) >= t_rst:
            k = m.group(1)
            if k == "setup":
                sv += 1
            elif k == "hold":
                hv += 1
            else:
                rv += 1
            if len(samps) < 6:
                samps.append(ln.strip())

    all_passed = "ALL_TESTS_PASSED_BIT_EXACT" in out
    ms = re.search(
        r"DC_SDF_SUMMARY t0_x=(\d+) errs=(\d+) x_viols=(\d+) clk_gate_viols=(\d+) mtc_h=(\d+) mtc_m=(\d+) dbc_h=(\d+) dbc_m=(\d+) probes=(\d+) lazy=(\d+) comp=(\d+) drains=(\d+) psel=(\d+)",
        out,
    )
    mn = re.search(
        r"DC_NOISY_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)",
        out,
    )
    r: dict = {
        "corner": cn,
        "freq_ghz": cfg["fq"],
        "sdf_errors": sdf_errs,
        "wall_s": round(dt, 1),
        "setup_viols": sv,
        "hold_viols": hv,
        "rec_viols": rv,
        "sample_viols": samps,
        "t0_xboot": bool(int(ms.group(1))) if ms else False,
        "all_tests_passed_bit_exact": all_passed,
        "errs": int(ms.group(2)) if ms else -1,
        "x_viols": int(ms.group(3)) if ms else -1,
        "clk_gate_viols": int(ms.group(4)) if ms else -1,
        "counters": {
            "mtc_hits": int(ms.group(5)), "mtc_misses": int(ms.group(6)),
            "dbc_hits": int(ms.group(7)), "dbc_misses": int(ms.group(8)),
            "tag_probes": int(ms.group(9)), "lazy_comps": int(ms.group(10)),
            "compactions": int(ms.group(11)), "chunk_drains": int(ms.group(12)),
            "psel_mode": int(ms.group(13)),
        } if ms else {},
    }
    if mn:
        r["noisy_metrics"] = {
            "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
            "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
            "input_arrival_ps": [float(mn.group(5)), float(mn.group(6))],
            "min_out_setup_ps": float(mn.group(7)),
            "min_out_hold_ps": float(mn.group(8)),
            "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
        }
    if cfg.get("is_cliff"):
        r["timed_out_fsm_collapse"] = timed_out
        r["status"] = "CLIFF_CONFIRMED" if (sdf_errs == 0 and (sv > 0 or not all_passed or timed_out)) else "NO_CLIFF"
    else:
        out_ok = (not cfg.get("noisy")) or (bool(mn) and int(mn.group(9)) == 0 and int(mn.group(10)) == 0 and int(mn.group(11)) == 0)
        r["status"] = "PASS" if (
            sdf_errs == 0 and sv + hv + rv == 0 and r["t0_xboot"] and all_passed
            and r["errs"] == 0 and r["x_viols"] == 0 and r["clk_gate_viols"] == 0 and out_ok
        ) else "FAIL"
    ns = f" out={r['noisy_metrics']['min_out_setup_ps']:.0f}/{r['noisy_metrics']['min_out_hold_ps']:.0f}ps v={r['noisy_metrics']['out_viols_su_hd_x']}" if "noisy_metrics" in r else ""
    print(f"  [CTRL-DC:{cn:32s}] {r['status']:15s} t0x={int(r['t0_xboot'])} pass={int(all_passed)} errs={r['errs']} V={sv}/{hv}/{rv}{ns} ({dt:.1f}s)", flush=True)
    return cn, r


def main() -> None:
    t0 = time.perf_counter()
    prep = pull_and_prepare()
    part_v = prep["part_v"]
    sdfs = prep["sdfs"]

    # Exact OpenSTA-measured CTS leaf delays: 0.70V=246..309ps (clk_sram=250ps), 0.50V=395..453ps (clk_sram=350ps -> +100ps dut->SRAM hold, +324ps SRAM->dut hold!), FF=195..245ps (clk_sram=215ps)
    cts_070, cts_050, cts_ff = 0.250, 0.350, 0.215
    print(
        f"=== Priority #1A: {MOD} ({prep['sdf_annotated_cells']:,}/{prep['timing_active_cells']:,} = "
        f"{prep['sdf_coverage_pct']:.2f}% real 3D-.spef SDF, {prep['dff_sync']} sync + {prep['dff_async']} async DFFs) + %53 4 BSIM4 SRAMs ===",
        flush=True,
    )

    corners = [
        {"cn": "0p70v_tt_1p00ghz_1tbs", "tag": "070v_tt", "tmode": "typ", "fq": 1.000, "cts": cts_070, "drv": 0.320,
         "sram_mtc": 0.1526, "sram_dbc": 0.1516, "sram_mbpf": 0.1166, "sram_buf": 0.1470},
        {"cn": "0p70v_tt_1p10ghz_fmax", "tag": "070v_tt", "tmode": "typ", "fq": 1.100, "cts": cts_070, "drv": 0.300,
         "sram_mtc": 0.1526, "sram_dbc": 0.1516, "sram_mbpf": 0.1166, "sram_buf": 0.1470},
        {"cn": "0p50v_tt_0p342ghz", "tag": "050v_tt", "tmode": "typ", "fq": 0.342, "cts": cts_050, "drv": 0.490,
         "sram_mtc": 0.5574, "sram_dbc": 0.5529, "sram_mbpf": 0.4172, "sram_buf": 0.5460},
        {"cn": "ff_hold_1p20ghz_min", "tag": "ff_hold", "tmode": "min", "fq": 1.200, "cts": cts_ff, "drv": 0.265,
         "sram_mtc": 0.1180, "sram_dbc": 0.1170, "sram_mbpf": 0.0900, "sram_buf": 0.1150},
        {"cn": "0p70v_tt_1p00ghz_noisy_clk_io", "tag": "070v_tt", "tmode": "typ", "fq": 1.000, "cts": cts_070, "drv": 0.320,
         "sram_mtc": 0.1526, "sram_dbc": 0.1516, "sram_mbpf": 0.1166, "sram_buf": 0.1470,
         "noisy": {"seed": 0xDC701000, "j_per_ps": 15.0, "j_dcd_ps": 20.0,
                   "din_ps": (300.0, 410.0), "rst_jit_ps": 30.0, "out_win_ps": (80.0, 40.0)}},
        {"cn": "0p50v_tt_0p342ghz_noisy_clk_io", "tag": "050v_tt", "tmode": "typ", "fq": 0.342, "cts": cts_050, "drv": 0.490,
         "sram_mtc": 0.5574, "sram_dbc": 0.5529, "sram_mbpf": 0.4172, "sram_buf": 0.5460,
         "noisy": {"seed": 0xDC500342, "j_per_ps": 25.0, "j_dcd_ps": 35.0,
                   "din_ps": (490.0, 880.0), "rst_jit_ps": 50.0, "out_win_ps": (150.0, 80.0)}},
        {"cn": "ff_hold_1p20ghz_noisy_clk_io", "tag": "ff_hold", "tmode": "min", "fq": 1.200, "cts": cts_ff, "drv": 0.265,
         "sram_mtc": 0.1180, "sram_dbc": 0.1170, "sram_mbpf": 0.0900, "sram_buf": 0.1150,
         "noisy": {"seed": 0xDCFF1200, "j_per_ps": 15.0, "j_dcd_ps": 20.0,
                   "din_ps": (255.0, 380.0), "rst_jit_ps": 30.0, "out_win_ps": (80.0, 40.0)}},
        {"cn": "0p70v_tt_cliff_2p50ghz", "tag": "070v_tt", "tmode": "typ", "fq": 2.500, "cts": cts_070, "drv": 0.280,
         "sram_mtc": 0.1526, "sram_dbc": 0.1516, "sram_mbpf": 0.1166, "sram_buf": 0.1470, "is_cliff": True},
        {"cn": "0p50v_tt_cliff_1p20ghz", "tag": "050v_tt", "tmode": "typ", "fq": 1.200, "cts": cts_050, "drv": 0.450,
         "sram_mtc": 0.5574, "sram_dbc": 0.5529, "sram_mbpf": 0.4172, "sram_buf": 0.5460, "is_cliff": True},
    ]

    res: dict = {
        "module": MOD,
        "mode": "ZERO_BLACKBOX_REAL_3D_SPEF_SDF_PLUS_4_BSIM4_SRAMS",
        "srams_linked": ["sram_mtc_16kb_6t", "sram_dbc_16kb_6t", "sram_mbpf_512b_6t", "sram_beatbuf_8kb_6t"],
        "timing_active_cells": prep["timing_active_cells"],
        "sdf_annotated_cells": prep["sdf_annotated_cells"],
        "sdf_coverage_pct": prep["sdf_coverage_pct"],
        "dff_sync": prep["dff_sync"],
        "dff_async": prep["dff_async"],
        "sta_summary": prep["sta_summary"],
        "corners": {},
    }
    with ThreadPoolExecutor(max_workers=4) as ex:
        for cn, cr in [f.result() for f in [ex.submit(run_corner, part_v, sdfs[c["tag"]], c) for c in corners]]:
            res["corners"][cn] = cr

    ok = sum(1 for c in res["corners"].values() if c["status"] in ("PASS", "CLIFF_CONFIRMED"))
    res["total_passed"] = ok
    res["total_corners"] = len(corners)
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    out_p = GLS / "ctrl_dramcache_sdf_gls.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nDONE {MOD} SDF-GLS: {ok}/{len(corners)} GREEN in {res['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
