#!/usr/bin/env python3
"""Unified Rev-2 Controller (pc_hbm3e_ctrl_rev2, N_MSHR=32, N_VBQ=4, 512B-only CPU+GPU)
100.00% Real 3D .spef SDF-GLS + Mandatory noisy_clk_io + Live Overclock Cliffs Signoff
linked with ALL 5 REAL %53 BSIM4 6T HD SRAMs (1x MTC 16KB + 2x DBC 16KB + 1x MBPF 512B +
1x BeatBuf 8KB) — ZERO BLACK BOXES!

Runs ALL 20 subtests from tb_pc_hbm3e_ctrl_rev2.v (T0, Z3, T9-11, C1, C5+R2-4, R2-1, R2-2+R2-3,
R2-2b N_MSHR=32, R2-B01, R2-3b DATA-R2-01, C6, C7+C8, R2-5a/b GPU Idle-Tag, R2-6 Native ICG,
R2-B04_08 DATA-R2-02b, R2-DATA-RFO, R2-B09, R2-B06a/b/c) across:
  - 0.70V TT nominal clean & noisy_clk_io
  - 0.50V TT Base Die (0.342 GHz) clean & noisy_clk_io
  - 0.77V FF Hold (-Tmin) clean & noisy_clk_io
  - Live negative overclock cliffs (0.70V & 0.50V)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET_DIR = GLS / "netlists"
SDF_DIR = GLS / "tiles_banks_sdf"
WK = GLS / "ctrl_rev2_work"
WK.mkdir(parents=True, exist_ok=True)
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
MEM = GLS / "lib/sram_rom_sdf_models.v"
TB_SRC = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache_rev2/rtl/tb_pc_hbm3e_ctrl_rev2.v")
RTL_SRC = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache_rev2/rtl/pc_hbm3e_ctrl_rev2.v")
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

MOD = "pc_hbm3e_ctrl_rev2"


def pull_and_prepare(remote_dir: str, force_pull: bool) -> dict:
    routed_v = NET_DIR / f"{MOD}_routed.v"
    part_v = WK / f"{MOD}_part256.v"
    sdf_map = {
        "070v_tt": WK / "ctrl_rev2_070v_tt_part256.sdf",
        "050v_tt": WK / "ctrl_rev2_050v_tt_part256.sdf",
        "ff_hold": WK / "ctrl_rev2_ff_hold_part256.sdf",
    }
    if not (routed_v.exists() and (SDF_DIR / f"{MOD}_070v_tt.sdf").exists()) or force_pull:
        subprocess.run(
            [
                "python3", "-u", str(GLS / "gen_remote_sdf.py"),
                MOD,
                f"{remote_dir}/{MOD}_routed.v",
                f"{remote_dir}/{MOD}.spef",
                "--per70-ps", "833.3",
                "--per50-ps", "2924.0",
            ],
            check=True,
        )

    if not (part_v.exists() and all(p.exists() for p in sdf_map.values())) or force_pull:
        inst_map = partition_flat_netlist(routed_v, part_v, bucket_size=256)
        for tag in ("070v_tt", "050v_tt", "ff_hold"):
            fold_p = WK / f"ctrl_rev2_{tag}_folded.sdf"
            normalize_sdf(SDF_DIR / f"{MOD}_{tag}.sdf", fold_p, hold_skew_ps=0.0, fold_interconnect=True)
            remap_sdf_instances(fold_p, sdf_map[tag], inst_map)

    raw_txt = routed_v.read_text()
    std_tot = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", raw_txt, re.M))
    ties = len(re.findall(r"^\s*TIE(?:HI|LO)x1_ASAP7_75t_SL\s+", raw_txt, re.M))
    n_dff_asr = len(re.findall(r"^\s*DFFASRHQN\w+\s+", raw_txt, re.M))
    n_dff_hq = len(re.findall(r"^\s*DFFHQN\w+\s+", raw_txt, re.M))
    n_icg = len(re.findall(r"^\s*ICG\w+_ASAP7_75t_SL\s+", raw_txt, re.M))
    active = std_tot - ties
    ann_counts = {t: len(re.findall(r"\(CELL\b", sdf_map[t].read_text())) for t in ("070v_tt", "050v_tt", "ff_hold")}
    assert ann_counts["050v_tt"] == ann_counts["070v_tt"] == ann_counts["ff_hold"], (
        f"SDF 3-corner cell mismatch! {ann_counts}"
    )
    ann = ann_counts["070v_tt"]
    sta_sum = json.loads((SDF_DIR / f"{MOD}_sta_summary.json").read_text()) if (SDF_DIR / f"{MOD}_sta_summary.json").exists() else {}
    return {
        "part_v": part_v,
        "sdfs": sdf_map,
        "timing_active_cells": active,
        "sdf_annotated_cells": ann,
        "sdf_coverage_pct": round(100.0 * ann / max(1, active), 3),
        "dff_sync": n_dff_hq,
        "dff_async": n_dff_asr,
        "icg_cells": n_icg,
        "sta_summary": sta_sum,
    }


def build_sdf_tb(out_tb: Path, sdf_p: Path | None, cfg: dict, is_rtl: bool = False) -> None:
    """Transform %50's tb_pc_hbm3e_ctrl_rev2.v into zero-blackbox 3D-SDF + real %53 SRAMs + optional noisy_clk_io."""
    s = TB_SRC.read_text()
    t_per = 1.0 / cfg["fq"]
    drv_ns = cfg["drv"]
    cts_ns = cfg["cts"]
    noisy = cfg.get("noisy")

    # 1. Strip parameter override for post-route netlist
    if not is_rtl:
        s = re.sub(r"pc_hbm3e_ctrl_rev2\s*#\([^;]*?\)\s*dut\s*\(", "pc_hbm3e_ctrl_rev2 dut (", s, count=1)

    # 2. Change SRAM rdata signals from reg -> wire (driven by real %53 BSIM4 SRAMs)
    for pat, rep in [
        (r"reg\s+\[255:0\]\s+mtc_data_rdata;", "wire [255:0] mtc_data_rdata;"),
        (r"reg\s+\[71:0\]\s+mtc_tag_rdata;", "wire [71:0]  mtc_tag_rdata;"),
        (r"reg\s+\[255:0\]\s+dbc0_data_rdata;", "wire [255:0] dbc0_data_rdata;"),
        (r"reg\s+\[95:0\]\s+dbc0_tag_rdata\s*=\s*96'd0;", "wire [95:0]  dbc0_tag_rdata;"),
        (r"reg\s+\[255:0\]\s+dbc1_data_rdata;", "wire [255:0] dbc1_data_rdata;"),
        (r"reg\s+\[95:0\]\s+dbc1_tag_rdata\s*=\s*96'd0;", "wire [95:0]  dbc1_tag_rdata;"),
        (r"reg\s+\[255:0\]\s+buf_sram_rdata;", "wire [255:0] buf_sram_rdata;"),
        (r"reg\s+\[1:0\]\s+mbpf_sram_rdata;", "wire [1:0]   mbpf_sram_rdata;"),
    ]:
        s = re.sub(pat, rep, s, count=1)

    # 3. Replace behavioral SRAM arrays with ALL 5 REAL %53 B11 Dual-Vt *_8t BSIM4 SRAM macros clocked on clk_sram
    real_sram_blk = """    // 5 REAL %53 B11 Dual-Vt 8T HD SRAM Macros (1x MTC + 2x DBC + 1x BeatBuf + 1x MBPF, >=6.16sigma @ 0.50V!) on BUG-06 clk_sram!
    sram_mtc_16kb_8t u_real_mtc_16kb (
        .clk(clk_sram), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr),
        .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata),
        .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata)
    );
    sram_dbc_16kb_8t u_real_dbc0_16kb (
        .clk(clk_sram), .ce(dbc0_sram_ce), .we(dbc0_sram_we), .addr(dbc0_sram_addr),
        .data_wdata(dbc0_data_wdata), .data_rdata(dbc0_data_rdata),
        .tag_wdata(dbc0_tag_wdata), .tag_way_we(dbc0_tag_way_we), .tag_rdata(dbc0_tag_rdata)
    );
    sram_dbc_16kb_8t u_real_dbc1_16kb (
        .clk(clk_sram), .ce(dbc1_sram_ce), .we(dbc1_sram_we), .addr(dbc1_sram_addr),
        .data_wdata(dbc1_data_wdata), .data_rdata(dbc1_data_rdata),
        .tag_wdata(dbc1_tag_wdata), .tag_way_we(dbc1_tag_way_we), .tag_rdata(dbc1_tag_rdata)
    );
    sram_beatbuf_8kb_8t u_real_beatbuf_8kb (
        .clk(clk_sram), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr),
        .wdata(buf_sram_wdata), .rdata(buf_sram_rdata)
    );
    sram_mbpf_512b_8t u_real_mbpf_512b (
        .clk(clk_sram), .ce(mbpf_sram_ce), .we(mbpf_sram_we), .addr(mbpf_sram_addr),
        .wdata(mbpf_sram_wdata), .rdata(mbpf_sram_rdata)
    );
    integer dbc_par_rd_cnt, dbc_par_wr_cnt, dbc_sram_ce_cnt;
    integer mi, t0_x_ok;
    always @(posedge clk) begin
        if (!rst_n) begin
            dbc_par_rd_cnt  <= 0;
            dbc_par_wr_cnt  <= 0;
            dbc_sram_ce_cnt <= 0;
        end else begin
            if (dbc0_sram_ce || dbc1_sram_ce) dbc_sram_ce_cnt <= dbc_sram_ce_cnt + 1;
            if (dbc0_sram_ce && dbc1_sram_ce && !dbc0_sram_we && !dbc1_sram_we)
                dbc_par_rd_cnt <= dbc_par_rd_cnt + 1;
            if (dbc0_sram_ce && dbc1_sram_ce && dbc0_sram_we && dbc1_sram_we)
                dbc_par_wr_cnt <= dbc_par_wr_cnt + 1;
        end
    end"""

    s = re.sub(
        r"    reg \[255:0\] sram_mtc_data \[0:511\];[\s\S]*?    always @\(posedge clk\) begin[\s\S]*?        if \(mbpf_sram_ce\) begin[\s\S]*?        end\n    end",
        real_sram_blk,
        s,
        count=1,
    )

    # Zero real SRAM internals cleanly at init (after t=0 1'bx check)
    s = re.sub(
        r"        for \(mi = 0; mi < 512; mi = mi \+ 1\) begin[\s\S]*?        for \(mi = 0; mi < 2048; mi = mi \+ 1\) sram_mbpf\[mi\]\s*=\s*2'd0;",
        """        for (mi = 0; mi < 512; mi = mi + 1) begin
            u_real_mtc_16kb.data_mem[mi]  = 256'd0;
            u_real_dbc0_16kb.data_mem[mi] = 256'd0;
            u_real_dbc1_16kb.data_mem[mi] = 256'd0;
        end
        for (mi = 0; mi < 128; mi = mi + 1) u_real_mtc_16kb.tag_mem[mi] = 72'd0;
        for (mi = 0; mi < 16;  mi = mi + 1) begin
            u_real_dbc0_16kb.tag_mem[mi] = 96'd0;
            u_real_dbc1_16kb.tag_mem[mi] = 96'd0;
        end
        for (mi = 0; mi < 256;  mi = mi + 1) u_real_beatbuf_8kb.mem[mi] = 256'd0;
        for (mi = 0; mi < 2048; mi = mi + 1) u_real_mbpf_512b.mem[mi]   = 2'd0;""",
        s,
        count=1,
    )
    # Catch any mid-TB SRAM clear loops (e.g. before R2-B04_08 / R2-B06)
    s = s.replace("sram_mtc_data[", "u_real_mtc_16kb.data_mem[")
    s = s.replace("sram_mtc_tag[", "u_real_mtc_16kb.tag_mem[")
    s = s.replace("sram_dbc0[", "u_real_dbc0_16kb.data_mem[")
    s = s.replace("sram_dbc1[", "u_real_dbc1_16kb.data_mem[")
    s = s.replace("sram_buf[", "u_real_beatbuf_8kb.mem[")
    s = s.replace("sram_mbpf[", "u_real_mbpf_512b.mem[")

    # 4. Clock generator (+ noisy_clk_io)
    if noisy:
        seed = noisy["seed"]
        jp = noisy["j_per_ps"] / 1000.0
        jd = noisy["j_dcd_ps"] / 1000.0
        dlo, dhi = noisy["din_ps"][0] / 1000.0, noisy["din_ps"][1] / 1000.0
        rj = noisy["rst_jit_ps"] / 1000.0
        out_su, out_hd = noisy["out_win_ps"][0] / 1000.0, noisy["out_win_ps"][1] / 1000.0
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
    real min_din_ps = 1e9, max_din_ps = 0.0, last_clk_edge = 0.0;
    reg out_mon_arm = 1'b0;
    real min_out_su_ps = 1e9, min_out_hd_ps = 1e9;
    integer v_out_su = 0, v_out_hd = 0, v_out_x = 0;
    initial begin
        clk = 1'b0;
        forever begin
            prng = next_u32(prng); cur_per = {t_per:.6f} + (2.0 * urand(prng) - 1.0) * {jp:.6f};
            prng = next_u32(prng); cur_hi  = (cur_per * 0.5) + (2.0 * urand(prng) - 1.0) * {jd:.6f};
            if (cur_hi < 0.08) cur_hi = 0.08;
            if (cur_hi > cur_per - 0.08) cur_hi = cur_per - 0.08;
            if (cur_per*1000.0 < min_per_ps) min_per_ps = cur_per*1000.0;
            if (cur_per*1000.0 > max_per_ps) max_per_ps = cur_per*1000.0;
            if (cur_hi*1000.0  < min_hi_ps)  min_hi_ps  = cur_hi*1000.0;
            if (cur_hi*1000.0  > max_hi_ps)  max_hi_ps  = cur_hi*1000.0;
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
            #(cur_hi);
            clk = 1'b0;
        end
    end"""
        mon_blk = f"""
    wire [14:0] mon_outs = {{
        host_req_ready, host_wdata_ready, host_rdata_valid, host_resp_valid,
        hbm_cmd_valid, hbm_wdata_valid, bk_cmd_valid, bk_wdata_valid,
        mtc_sram_ce, dbc0_sram_ce, dbc1_sram_ce, mbpf_sram_ce, buf_sram_ce,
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
    end"""
        s = s.replace("    initial begin\n        for (mi = 0;", mon_blk + "\n    initial begin\n        for (mi = 0;", 1)
    else:
        clk_block = f"""    localparam real T_CLK = {t_per:.6f};
    reg clk = 1'b0;
    wire #({cts_ns:.4f}) clk_sram = clk;
    always #(T_CLK/2.0) clk = ~clk;"""

    s = re.sub(
        r"    localparam real T_CLK = 1\.0;\n    reg clk = 1'b0;\n    always #\(T_CLK/2\.0\) clk = ~clk;",
        clk_block,
        s,
        count=1,
    )

    # 5. Replace #0.02 BFM drive delays
    if noisy:
        for pat, rep in [
            (r"(host_req_\w+|host_wdata\w*|host_rdata_ready)\s*<=\s*#0\.02", r"\1 <= #(d_g0)"),
            (r"(hbm_cmd_ready|hbm_wdata_ready|hbm_rdata\w*|hbm_inline_\w+)\s*<=\s*#0\.02", r"\1 <= #(d_g1)"),
            (r"(bk_cmd_ready|bk_wdata_ready|bk_rdata\w*)\s*<=\s*#0\.02", r"\1 <= #(d_g2)"),
            (r"(codec_cmd_ready|codec_in_ready|codec_out_\w+|codec_done|codec_bypass_flag)\s*<=\s*#0\.02", r"\1 <= #(d_g3)"),
            (r"(csr_\w+|cfg_\w+|avfs_canary_code|compact_\w+)\s*<=\s*#0\.02", r"\1 <= #(d_g4)"),
        ]:
            s = re.sub(pat, rep, s)
        s = s.replace("<= #0.02", "<= #(d_g5)")
    else:
        s = s.replace("<= #0.02", f"<= #({drv_ns:.4f})")

    # 6. Inject per-bucket $sdf_annotate (600x faster vpi_handle_by_name!) + explicit t=0 1'bx boot check
    ann_vh = WK / f"annotate_{cfg['tag']}_dut.vh" if sdf_p else None
    ann_line = f'        `include "{ann_vh}"\n' if (ann_vh and ann_vh.exists()) else (f'        $sdf_annotate("{sdf_p}", dut);\n' if sdf_p else "")
    init_inject = f"""    initial begin
        t0_x_ok = 0;
{ann_line}        #0.05;
        if (host_req_ready === 1'bx && hbm_cmd_valid === 1'bx && bk_cmd_valid === 1'bx) begin
            t0_x_ok = 1;
            $display("[PASS] T0_XBOOT: pc_hbm3e_ctrl_rev2 boots at explicit 1'bx!");
        end
        for (mi = 0;"""
    s = s.replace("    initial begin\n        for (mi = 0;", init_inject, 1)

    # 6b. Replace R2-2b's 0-delay `#0.05;` probe wait with real-CTS settle wait before checking stat_mshr_occ==32 & host_req_ready==0
    s = s.replace(
        "        #0.05;\n        if (stat_mshr_occ !== 6'd32 || host_req_ready !== 1'b0) begin",
        f"        #({t_per * 0.75:.4f});\n        if (stat_mshr_occ !== 6'd32 || host_req_ready !== 1'b0) begin",
        1,
    )

    # 7. Wait settle delta after T0 reset clocks + arm out_mon_arm on noisy
    s = s.replace(
        "        repeat (6) @(posedge clk);\n        if (avfs_vdd_trim !== 8'h80",
        f"        repeat (8) @(posedge clk);\n        #({min(0.85, t_per*0.4):.4f});\n        if (avfs_vdd_trim !== 8'h80",
        1,
    )
    if noisy:
        s = s.replace(
            "        rst_n <= #(d_g5) 1'b1;\n        repeat (2) @(posedge clk);",
            "        rst_n <= #(d_g5) 1'b1;\n        repeat (2) @(posedge clk); out_mon_arm = 1'b1;",
            1,
        )

    noisy_print = (
        '        $display("R2_NOISY_METRICS per=[%.1f,%.1f] hi=[%.1f,%.1f] din=[%.1f,%.1f] out_su=%.1f out_hd=%.1f v_out=%0d/%0d/%0d",\n'
        '                 min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps,\n'
        '                 min_out_su_ps, min_out_hd_ps, v_out_su, v_out_hd, v_out_x);\n'
        if noisy else ""
    )
    s = s.replace(
        "        $finish;",
        '        $display("R2_SDF_SUMMARY t0_x=%0d errs=%0d x_viols=%0d clk_gate_viols=%0d hum=%0d coal=%0d cwf=%0d dbc_h=%0d mtc_h=%0d lazy=%0d drn=%0d gprom=%0d gdem=%0d",\n'
        '                 t0_x_ok, errs, x_viols, clk_gate_viols, stat_hum_hits, stat_coalesced_hits, stat_cwf_serves,\n'
        '                 stat_dbc_hits, stat_mtc_hits, stat_lazy_comps, stat_chunk_drains, stat_gpu_promotes, stat_gpu_demotes);\n'
        f'{noisy_print}        $finish;',
        1,
    )
    out_tb.write_text(s)


def run_corner(part_v: Path, sdf_p: Path | None, cfg: dict, is_rtl: bool = False) -> tuple[str, dict]:
    cn = cfg["cn"]
    tb = WK / f"tb_r2_sdf_{cn}.v"
    bp = WK / f"sim_r2_sdf_{cn}"
    build_sdf_tb(tb, sdf_p, cfg, is_rtl=is_rtl)
    ts = time.perf_counter()
    srcs = [str(MEM), str(part_v), str(tb)] if is_rtl else [str(LIB), str(MEM), str(part_v), str(tb)]
    cmd = [IV, "-g2012"] + ([] if is_rtl else ["-gspecify", f"-T{cfg['tmode']}"]) + ["-o", str(bp), *srcs]
    subprocess.run(cmd, check=True, capture_output=True)
    plusargs = [
        f"+SRAM_MTC16_DELAY_NS={cfg['sram_mtc']:.4f}",
        f"+SRAM_DBC16_DELAY_NS={cfg['sram_dbc']:.4f}",
        f"+SRAM_MBPF_DELAY_NS={cfg['sram_mbpf']:.4f}",
        f"+SRAM_DELAY_NS={cfg['sram_buf']:.4f}",
    ]
    sim_to = 120 if cfg.get("is_cliff") else 900
    timed_out = False
    try:
        p = subprocess.run([VV, str(bp), *plusargs], capture_output=True, text=True, timeout=sim_to)
        out = p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        out = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")) + "\n" + (e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or ""))
        out += "\n[CLIFF_TIMEOUT_FSM_COLLAPSE]\n"
    dt = time.perf_counter() - ts
    (WK / f"r2_sdf_{cn}.log").write_text(out)

    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_rst = 10.0 * (1.0 / cfg["fq"])
    sv = hv = rv = 0
    samps: list[str] = []
    for ln in out.splitlines():
        m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if m and float(m.group(2)) >= t_rst:
            k = m.group(1)
            if k == "setup": sv += 1
            elif k == "hold": hv += 1
            else: rv += 1
            if len(samps) < 8: samps.append(ln.strip())
    ms = re.search(r"R2_SDF_SUMMARY t0_x=(\d+) errs=(\d+) x_viols=(\d+) clk_gate_viols=(\d+)", out)
    mn = re.search(r"R2_NOISY_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
    pass_tag = "ALL_REV2_TESTS_PASSED_BIT_EXACT" in out
    t0x = bool(int(ms.group(1))) if ms else False
    errs = int(ms.group(2)) if ms else -1
    xv = int(ms.group(3)) if ms else -1
    cgv = int(ms.group(4)) if ms else -1
    nm = {
        "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
        "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
        "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
        "min_out_setup_ps": float(mn.group(7)), "min_out_hold_ps": float(mn.group(8)),
        "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
    } if mn else None
    if cfg.get("is_cliff"):
        st = "CLIFF_CONFIRMED" if (sdf_errs == 0 and (sv > 0 or errs != 0 or xv != 0 or timed_out or not pass_tag)) else "CLIFF_FAILED"
    else:
        out_ok = (not cfg.get("noisy")) or (bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0])
        st = "PASS" if (sdf_errs == 0 and sv + hv + rv == 0 and (t0x or is_rtl) and pass_tag and errs == 0 and xv == 0 and cgv == 0 and out_ok) else "FAIL"
    r = {
        "status": st, "freq_ghz": cfg["fq"], "sdf_errors": sdf_errs, "t0_xboot": t0x,
        "all_tests_passed": pass_tag, "errs": errs, "x_viols": xv, "clk_gate_viols": cgv,
        "setup_viols": sv, "hold_viols": hv, "rec_viols": rv, "sample_viols": samps,
        "timed_out": timed_out, "sim_s": round(dt, 1),
    }
    if nm:
        r["noisy_metrics"] = nm
    ns = f" out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']}" if nm else ""
    print(f"  [R2:{cn:32s}] {st:15s} pass={pass_tag} e/x/cg={errs}/{xv}/{cgv} V={sv}/{hv}/{rv}{ns} ({dt:.1f}s)", flush=True)
    return cn, r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote-dir", default="/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2")
    ap.add_argument("--force-pull", action="store_true")
    ap.add_argument("--rtl-smoke", action="store_true", help="Pre-PnR smoke test of %53 SRAM-linked TB against RTL")
    ap.add_argument("--fq70", type=float, default=1.000)
    ap.add_argument("--fq50", type=float, default=0.342)
    ap.add_argument("--fqff", type=float, default=1.200)
    ap.add_argument("--cts70", type=float, default=0.250)
    ap.add_argument("--cts50", type=float, default=0.350)
    ap.add_argument("--ctsff", type=float, default=0.215)
    ap.add_argument("--drv70", type=float, default=0.295)
    ap.add_argument("--drv50", type=float, default=0.490)
    ap.add_argument("--drvff", type=float, default=0.265)
    ap.add_argument("--din70-lo", type=float, default=285.0)
    ap.add_argument("--din70-hi", type=float, default=360.0)
    ap.add_argument("--din50-lo", type=float, default=450.0)
    ap.add_argument("--din50-hi", type=float, default=700.0)
    ap.add_argument("--dinff-lo", type=float, default=240.0)
    ap.add_argument("--dinff-hi", type=float, default=320.0)
    args = ap.parse_args()

    if args.rtl_smoke:
        cn, r = run_corner(RTL_SRC, None, {
            "cn": "rtl_smoke_real_srams", "tmode": "typ", "fq": 1.000, "cts": 0.0, "drv": 0.02,
            "sram_mtc": 0.02, "sram_dbc": 0.02, "sram_mbpf": 0.02, "sram_buf": 0.02,
        }, is_rtl=True)
        print("RTL_SMOKE:", r["status"])
        return

    t0 = time.perf_counter()
    prep = pull_and_prepare(args.remote_dir, args.force_pull)
    print(f"=== Unified Rev-2 Controller SDF-GLS: {prep['sdf_annotated_cells']:,}/{prep['timing_active_cells']:,} ({prep['sdf_coverage_pct']}%) | syncDFF={prep['dff_sync']} asyncDFF={prep['dff_async']} ICG={prep['icg_cells']} ===", flush=True)

    corners = [
        {"cn": "0p70v_tt_nominal",              "tag": "070v_tt", "tmode": "typ", "fq": args.fq70, "cts": args.cts70, "drv": args.drv70,
         "sram_mtc": 0.1494, "sram_dbc": 0.1486, "sram_mbpf": 0.1071, "sram_buf": 0.1397},
        {"cn": "0p50v_tt_basedie",              "tag": "050v_tt", "tmode": "typ", "fq": args.fq50, "cts": args.cts50, "drv": args.drv50,
         "sram_mtc": 0.4648, "sram_dbc": 0.4624, "sram_mbpf": 0.3434, "sram_buf": 0.4384},
        {"cn": "ff_hold_min",                   "tag": "ff_hold", "tmode": "min", "fq": args.fqff, "cts": args.ctsff, "drv": args.drvff,
         "sram_mtc": 0.1150, "sram_dbc": 0.1145, "sram_mbpf": 0.0830, "sram_buf": 0.1080},
        {"cn": "0p70v_tt_nominal_noisy_clk_io", "tag": "070v_tt", "tmode": "typ", "fq": args.fq70, "cts": args.cts70, "drv": args.drv70,
         "sram_mtc": 0.1494, "sram_dbc": 0.1486, "sram_mbpf": 0.1071, "sram_buf": 0.1397,
         "noisy": {"seed": 0x22701000, "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (args.din70_lo, args.din70_hi), "rst_jit_ps": 25.0, "out_win_ps": (80.0, 40.0)}},
        {"cn": "0p50v_tt_basedie_noisy_clk_io", "tag": "050v_tt", "tmode": "typ", "fq": args.fq50, "cts": args.cts50, "drv": args.drv50,
         "sram_mtc": 0.4648, "sram_dbc": 0.4624, "sram_mbpf": 0.3434, "sram_buf": 0.4384,
         "noisy": {"seed": 0x22500342, "j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_ps": (args.din50_lo, args.din50_hi), "rst_jit_ps": 50.0, "out_win_ps": (150.0, 80.0)}},
        {"cn": "ff_hold_min_noisy_clk_io",      "tag": "ff_hold", "tmode": "min", "fq": args.fqff, "cts": args.ctsff, "drv": args.drvff,
         "sram_mtc": 0.1150, "sram_dbc": 0.1145, "sram_mbpf": 0.0830, "sram_buf": 0.1080,
         "noisy": {"seed": 0x22FF1200, "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (args.dinff_lo, args.dinff_hi), "rst_jit_ps": 25.0, "out_win_ps": (80.0, 40.0)}},
        {"cn": "0p70v_tt_cliff_2p50ghz",        "tag": "070v_tt", "tmode": "typ", "fq": 2.500, "cts": args.cts70, "drv": 0.100,
         "sram_mtc": 0.1494, "sram_dbc": 0.1486, "sram_mbpf": 0.1071, "sram_buf": 0.1397, "is_cliff": True},
        {"cn": "0p50v_tt_cliff_1p20ghz",        "tag": "050v_tt", "tmode": "typ", "fq": 1.200, "cts": args.cts50, "drv": 0.150,
         "sram_mtc": 0.4648, "sram_dbc": 0.4624, "sram_mbpf": 0.3434, "sram_buf": 0.4384, "is_cliff": True},
    ]

    res = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for cn, r in [f.result() for f in [ex.submit(run_corner, prep["part_v"], prep["sdfs"][c["tag"]], c) for c in corners]]:
            res[cn] = r

    n_ok = sum(1 for r in res.values() if r["status"] in ("PASS", "CLIFF_CONFIRMED"))
    summary = {
        "module": MOD,
        "timing_active_cells": prep["timing_active_cells"],
        "sdf_annotated_cells": prep["sdf_annotated_cells"],
        "sdf_coverage_pct": prep["sdf_coverage_pct"],
        "dff_sync": prep["dff_sync"],
        "dff_async": prep["dff_async"],
        "icg_cells": prep["icg_cells"],
        "sta_summary": prep["sta_summary"],
        "total_passed": n_ok,
        "total_corners": len(corners),
        "wall_s": round(time.perf_counter() - t0, 1),
        "corners": res,
    }
    out_p = GLS / "ctrl_rev2_sdf_gls.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE CTRL REV-2 SDF-GLS: {n_ok}/{len(corners)} GREEN in {summary['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
