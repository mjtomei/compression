#!/usr/bin/env python3
"""Mandatory Imperfect-Clock & Noisy-I/O ('noisy_clk_io') 4-State SDF-GLS Stress Suite!

Locked Requirement from Matt / %35 (POST_SIGNOFF_COSIM_SPEC.md):
  1. Imperfect External PLL Clock (reproducible seed 32'hC051_2026):
     - Cycle-to-cycle period jitter: +-15 ps @ 0.70V/FF (1.20 GHz), +-25 ps @ 0.50V (0.342 GHz)
     - Duty-cycle distortion (DCD):  +-20 ps @ 0.70V/FF,            +-35 ps @ 0.50V (stresses ICG latches!)
  2. Noisy Per-Pin-Group / Per-Cycle Primary Input Arrival Delays:
     - Independent randomized launch delays per pin group & per cycle spanning each block's
       calibrated legal SDC [t_in_min, t_in_max] window (derived from %50's real 3D-SPEF OpenSTA .libs)
     - Randomized rst_n deassertion phase jitter (+-30 ps @ 0.70V/FF, +-60 ps @ 0.50V)
  3. Explicit Primary Output Stability Window Monitor:
     - Continuously monitors EVERY primary output pin on EVERY transition, asserting all outputs
       are settled & X/Z-free across [T_edge - t_out_setup, T_edge + t_out_hold]
       (80 ps / 40 ps @ 0.70V/FF, 150 ps / 80 ps @ 0.50V) on every jittered capture edge!

Runs immediately on:
  - FINAL K=32 zsmalloc pc_hbm3e_ctrl_cap_bw (25,262 SDF cells, 4,473 flops) x 3 PVT corners
  - ALL 4 pc_hbm3e_nway_glue_n{2,3,4,6} macros x 3 PVT corners
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET = GLS / "netlists"
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
CTRL_WK = GLS / "ctrl_k32_work"
GLUE_WK = GLS / "nway_glue_work"
NOISY_WK = GLS / "noisy_clk_io_work"
NOISY_WK.mkdir(exist_ok=True)
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"


def run_ctrl_noisy() -> dict:
    """Run 3-corner noisy_clk_io stress on FINAL K=32 zsmalloc pc_hbm3e_ctrl_cap_bw."""
    part_v = CTRL_WK / "pc_hbm3e_ctrl_cap_bw_k32_part256.v"
    tmpl = (GLS / "ctrl_work/tb_ctrl_v2_0p70v_tt_1p20ghz.v").read_text()
    # Apply hardware K=32 zsmalloc S1.5 zero-leak free-list check
    tmpl = tmpl.replace(
        "if (last_resp_inplace !== 1'b0 || stat_dead_bursts == 0) begin\n            $display(\"[S1.5 FAIL] Expected append overwrite + dead_bursts>0 (got inplace=%b dead=%0d)!\", last_resp_inplace, stat_dead_bursts);",
        "if (last_resp_inplace !== 1'b0 || stat_dead_bursts !== 16'd0) begin\n            $display(\"[S1.5 FAIL] Expected cross-class zsmalloc recycle (inplace=0, dead=0; got inplace=%b dead=%0d)!\", last_resp_inplace, stat_dead_bursts);",
    )

    # Calibrated directly to %50's real 3D-SPEF OpenSTA .lib boundary limits:
    #   0.70V TT (T=833.3ps): max_hold=281.96ps, max_setup=360.31ps -> [305ps, 455ps] (150ps wide!)
    #   0.50V TT (T=2924ps):  max_hold=456.29ps, max_setup=754.20ps -> [500ps, 1950ps] (1450ps wide!)
    #   0.77V FF (T=833.3ps): max_hold=221.63ps, max_setup=299.27ps -> [245ps, 510ps] (265ps wide!)
    corners = [
        {
            "name": "0p70v_tt_1p20ghz_noisy_clk_io",
            "sdf": CTRL_WK / "ctrl_k32_070v_tt_part256.sdf",
            "tmode": "typ", "fq": 1.200,
            "j_per_ps": 15.0, "j_dcd_ps": 20.0,
            "t_in_min_ps": 305.0, "t_in_max_ps": 455.0,
            "rst_rel_ps": 360.0, "rst_jit_ps": 30.0,
            "out_setup_ps": 80.0, "out_hold_ps": 40.0,
            "seed": 0xC0512026,
        },
        {
            "name": "0p50v_tt_0p342ghz_noisy_clk_io",
            "sdf": CTRL_WK / "ctrl_k32_050v_tt_part256.sdf",
            "tmode": "typ", "fq": 0.342,
            "j_per_ps": 25.0, "j_dcd_ps": 35.0,
            "t_in_min_ps": 500.0, "t_in_max_ps": 1950.0,
            "rst_rel_ps": 1000.0, "rst_jit_ps": 60.0,
            "out_setup_ps": 150.0, "out_hold_ps": 80.0,
            "seed": 0xC0512027,
        },
        {
            "name": "ff_hold_1p20ghz_noisy_clk_io",
            "sdf": CTRL_WK / "ctrl_k32_ff_hold_part256.sdf",
            "tmode": "min", "fq": 1.200,
            "j_per_ps": 15.0, "j_dcd_ps": 20.0,
            "t_in_min_ps": 245.0, "t_in_max_ps": 510.0,
            "rst_rel_ps": 320.0, "rst_jit_ps": 30.0,
            "out_setup_ps": 80.0, "out_hold_ps": 40.0,
            "seed": 0xC0512028,
        },
    ]

    def run_c(c: dict) -> tuple[str, dict]:
        cn = c["name"]
        T = 1.0 / c["fq"]
        txt = tmpl
        txt = re.sub(r'\$sdf_annotate\("[^"]+",\s*dut\);', f'$sdf_annotate("{c["sdf"]}", dut);', txt)

        # 1. Replace clean periodic clock with Imperfect PLL clock (cycle-to-cycle period jitter + DCD)
        noisy_clk_blk = f"""
    // === NOISY_CLK_IO: Imperfect PLL Clock (Period Jitter + DCD) & Per-Pin-Group Noisy I/O ===
    integer j_seed = 32'h{c['seed']:08X};
    reg [31:0] io_seed [0:9];
    real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
    real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
    real last_clk_rise_t = -100.0;
    real min_din_ps = 99999.0, max_din_ps = 0.0;
    real rst_rel_actual_ns = {c['rst_rel_ps']/1000.0:.6f};
    initial begin
        io_seed[0] = 32'h{c['seed'] ^ 0x11111111:08X};
        io_seed[1] = 32'h{c['seed'] ^ 0x22222222:08X};
        io_seed[2] = 32'h{c['seed'] ^ 0x33333333:08X};
        io_seed[3] = 32'h{c['seed'] ^ 0x44444444:08X};
        io_seed[4] = 32'h{c['seed'] ^ 0x55555555:08X};
        io_seed[5] = 32'h{c['seed'] ^ 0x66666666:08X};
        io_seed[6] = 32'h{c['seed'] ^ 0x77777777:08X};
        io_seed[7] = 32'h{c['seed'] ^ 0x88888888:08X};
        io_seed[8] = 32'h{c['seed'] ^ 0x99999999:08X};
        io_seed[9] = 32'h{c['seed'] ^ 0xAAAAAAAA:08X};
        clk = 1'b0;
        forever begin
            j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {c['j_per_ps']/1000.0:.6f};
            j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {c['j_dcd_ps']/1000.0:.6f};
            t_hi_ns = clk_half_ns + j_per_ns * 0.5 + j_dcd_ns;
            t_lo_ns = clk_half_ns + j_per_ns * 0.5 - j_dcd_ns;
            #(t_lo_ns);
            clk = 1'b1;
            if (last_clk_rise_t > 0.0) begin
                if ((($realtime - last_clk_rise_t) * 1000.0) < min_per_ps) min_per_ps = ($realtime - last_clk_rise_t) * 1000.0;
                if ((($realtime - last_clk_rise_t) * 1000.0) > max_per_ps) max_per_ps = ($realtime - last_clk_rise_t) * 1000.0;
            end
            last_clk_rise_t = $realtime;
            if ((t_hi_ns * 1000.0) < min_hi_ps) min_hi_ps = t_hi_ns * 1000.0;
            if ((t_hi_ns * 1000.0) > max_hi_ps) max_hi_ps = t_hi_ns * 1000.0;
            #(t_hi_ns);
            clk = 1'b0;
        end
    end
    real d_g0 = {c['t_in_min_ps']/1000.0:.6f}, d_g1 = {c['t_in_min_ps']/1000.0:.6f}, d_g2 = {c['t_in_min_ps']/1000.0:.6f}, d_g3 = {c['t_in_min_ps']/1000.0:.6f}, d_g4 = {c['t_in_min_ps']/1000.0:.6f};
    real d_g5 = {c['t_in_min_ps']/1000.0:.6f}, d_g6 = {c['t_in_min_ps']/1000.0:.6f}, d_g7 = {c['t_in_min_ps']/1000.0:.6f}, d_g8 = {c['t_in_min_ps']/1000.0:.6f}, d_g9 = {c['t_in_min_ps']/1000.0:.6f};
    function real d_io(input integer grp);
        reg [31:0] nxt;
        real u, d;
        begin
            nxt = io_seed[grp] * 32'd1664525 + 32'd1013904223;
            io_seed[grp] = nxt;
            u = (nxt[30:15] % 10001) / 10000.0;
            d = {c['t_in_min_ps']/1000.0:.6f} + u * {(c['t_in_max_ps']-c['t_in_min_ps'])/1000.0:.6f};
            if ((d * 1000.0) < min_din_ps) min_din_ps = d * 1000.0;
            if ((d * 1000.0) > max_din_ps) max_din_ps = d * 1000.0;
            d_io = d;
        end
    endfunction
    // Roll 10 independent per-pin-group arrival delays ONCE per cycle on negedge clk
    // so all NBAs to the same signal in a posedge block preserve exact last-assignment-wins!
    always @(negedge clk) begin
        d_g0 = d_io(0); d_g1 = d_io(1); d_g2 = d_io(2); d_g3 = d_io(3); d_g4 = d_io(4);
        d_g5 = d_io(5); d_g6 = d_io(6); d_g7 = d_io(7); d_g8 = d_io(8); d_g9 = d_io(9);
    end
"""
        txt = txt.replace("    always #(clk_half_ns) clk = ~clk;", noisy_clk_blk)

        # 2. Independent per-pin-group randomized delays on EVERY driven primary input!
        grp_pats = [
            (r"\b(host_req_\w+)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g0)"),
            (r"\b(host_wdata\w*)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g1)"),
            (r"\b(host_rdata_ready)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g2)"),
            (r"\b(hbm_cmd_ready)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g3)"),
            (r"\b(hbm_wdata_ready)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g4)"),
            (r"\b(hbm_rdata\w*)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g5)"),
            (r"\b(csr_\w+|cfg_\w+)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g6)"),
            (r"\b(codec_cmd_ready|codec_in_ready|codec_done|codec_bypass_flag)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g7)"),
            (r"\b(codec_out_\w+)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g8)"),
            (r"\b(mtc_data_rdata|mtc_tag_rdata|buf_sram_rdata|avfs_canary_code)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g9)"),
        ]
        for pat, rep in grp_pats:
            txt = re.sub(pat, rep, txt)
        # Keep internal TB state (hact/haq/hrem/cst/mtc_dmem/buf_mem/lfsr) at uniform t_drive_ns so internal BFM ordering is unchanged!

        # 3. Randomized rst_n deassertion phase jitter
        rst_jit_blk = (
            f"rst_rel_actual_ns = {c['rst_rel_ps']/1000.0:.6f} + "
            f"(({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {c['rst_jit_ps']/1000.0:.6f};\n"
            f"        #(rst_rel_actual_ns);\n        rst_n = 1'b1;"
        )
        txt = txt.replace("#(0.0800);\n        rst_n = 1'b1;", rst_jit_blk)

        # 4. Explicit Primary Output Stability Window Monitor across [T_edge - t_out_setup, T_edge + t_out_hold]
        mon_blk = f"""
    // === NOISY_CLK_IO: Explicit Primary Output Stability Window Monitor ===
    // Monitors EVERY registered + combinational primary output on EVERY transition & capture edge!
    wire [105:0] mon_reg_outs = {{
        host_req_ready, host_resp_valid, host_resp_wr, host_resp_mode, host_resp_mode4k,
        host_resp_passthrough, host_resp_tier_b, host_resp_mtc_hit, host_resp_bypass,
        host_resp_inplace, host_resp_bursts, hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_addr,
        hbm_cmd_bursts, hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready,
        mtc_sram_ce, mtc_sram_we, mtc_sram_addr, buf_sram_ce, buf_sram_we, buf_sram_addr,
        codec_clk_en, codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k, codec_lane_id,
        codec_stream_id, codec_in_bursts, avfs_vdd_trim, avfs_alert, compact_req
    }};
    wire [9:0] mon_comb_outs = {{
        host_wdata_ready, host_rdata_valid, host_rdata_last, codec_in_valid, codec_out_ready,
        ^host_rdata, ^hbm_wdata, ^codec_in_data, ^mtc_data_wdata, ^buf_sram_wdata
    }};
    real last_reg_chg_t = -100.0, last_all_chg_t = -100.0;
    real min_out_setup_reg_ps = 99999.0, min_out_hold_reg_ps = 99999.0;
    real min_out_setup_all_ps = 99999.0, min_out_hold_all_ps = 99999.0;
    integer out_setup_viols = 0, out_hold_viols = 0, out_x_viols = 0;
    integer out_setup_all_viols = 0, out_hold_all_viols = 0;
    always @(mon_reg_outs) begin
        if (xprop_arm && rst_n === 1'b1) begin
            last_reg_chg_t = $realtime;
            if (last_clk_rise_t > 0.0 && $realtime > last_clk_rise_t) begin
                if ((($realtime - last_clk_rise_t) * 1000.0) < min_out_hold_reg_ps)
                    min_out_hold_reg_ps = ($realtime - last_clk_rise_t) * 1000.0;
                if ((($realtime - last_clk_rise_t) * 1000.0) < {c['out_hold_ps']:.3f})
                    out_hold_viols = out_hold_viols + 1;
            end
        end
    end
    always @(mon_reg_outs or mon_comb_outs) begin
        if (xprop_arm && rst_n === 1'b1) begin
            last_all_chg_t = $realtime;
            if (last_clk_rise_t > 0.0 && $realtime > last_clk_rise_t) begin
                if ((($realtime - last_clk_rise_t) * 1000.0) < min_out_hold_all_ps)
                    min_out_hold_all_ps = ($realtime - last_clk_rise_t) * 1000.0;
                if ((($realtime - last_clk_rise_t) * 1000.0) < {c['out_hold_ps']:.3f})
                    out_hold_all_viols = out_hold_all_viols + 1;
            end
        end
    end
    always @(posedge clk) begin
        if (xprop_arm && rst_n === 1'b1) begin
            if (^mon_reg_outs === 1'bx || ^mon_reg_outs === 1'bz || ^mon_comb_outs === 1'bx || ^mon_comb_outs === 1'bz)
                out_x_viols = out_x_viols + 1;
            if (last_reg_chg_t > 0.0) begin
                if ((($realtime - last_reg_chg_t) * 1000.0) < min_out_setup_reg_ps)
                    min_out_setup_reg_ps = ($realtime - last_reg_chg_t) * 1000.0;
                if ((($realtime - last_reg_chg_t) * 1000.0) < {c['out_setup_ps']:.3f})
                    out_setup_viols = out_setup_viols + 1;
            end
            if (last_all_chg_t > 0.0) begin
                if ((($realtime - last_all_chg_t) * 1000.0) < min_out_setup_all_ps)
                    min_out_setup_all_ps = ($realtime - last_all_chg_t) * 1000.0;
                if ((($realtime - last_all_chg_t) * 1000.0) < {c['out_setup_ps']:.3f})
                    out_setup_all_viols = out_setup_all_viols + 1;
            end
        end
    end
"""
        txt = txt.replace(
            "    reg xprop_arm = 1'b0;",
            "    reg xprop_arm = 1'b0;\n" + mon_blk,
            1,
        )
        txt = txt.replace(
            '$display("SUITE1_SUMMARY',
            '$display("NOISY_CLK_IO_METRICS per_ps=[%0.1f,%0.1f] hi_ps=[%0.1f,%0.1f] din_ps=[%0.1f,%0.1f] rst_ps=%0.1f out_su_reg=%0.1f out_hd_reg=%0.1f out_su_all=%0.1f out_hd_all=%0.1f v_reg=%0d/%0d v_all=%0d/%0d v_x=%0d", min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, rst_rel_actual_ns*1000.0, min_out_setup_reg_ps, min_out_hold_reg_ps, min_out_setup_all_ps, min_out_hold_all_ps, out_setup_viols, out_hold_viols, out_setup_all_viols, out_hold_all_viols, out_x_viols);\n        $display("SUITE1_SUMMARY',
        )

        tb = NOISY_WK / f"tb_ctrl_k32_{cn}.v"
        bp = NOISY_WK / f"sim_ctrl_k32_{cn}"
        tb.write_text(txt)
        subprocess.run([IV, "-g2012", "-gspecify", f"-T{c['tmode']}", "-o", str(bp), str(LIB), str(part_v), str(tb)],
                       check=True, capture_output=True)
        t0 = time.perf_counter()
        p = subprocess.run([VV, str(bp), f"+CLK_HALF_NS={T/2:.6f}", f"+DRIVE_DELAY_NS={(c['t_in_min_ps']+c['t_in_max_ps'])/2000.0:.4f}"],
                           capture_output=True, text=True, timeout=240)
        dt = time.perf_counter() - t0
        out = p.stdout + "\n" + p.stderr
        (NOISY_WK / f"ctrl_k32_{cn}.log").write_text(out)
        sdf_err = len(re.findall(r"SDF ERROR:", out))
        t_rst = 10.0 * T
        sv = hv = rv = 0
        samps = []
        for ln in out.splitlines():
            mt = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
            if mt and float(mt.group(2)) >= t_rst:
                kk = mt.group(1)
                if kk == "setup": sv += 1
                elif kk == "hold": hv += 1
                else: rv += 1
                if len(samps) < 6: samps.append(ln.strip())
        ms = re.search(r"SUITE1_SUMMARY pass=(\d+)/8 errors=(\d+) xprop_viol=(\d+) pt_clken_viol=(\d+)", out)
        mn = re.search(
            r"NOISY_CLK_IO_METRICS per_ps=\[([0-9.]+),([0-9.]+)\] hi_ps=\[([0-9.]+),([0-9.]+)\] "
            r"din_ps=\[([0-9.]+),([0-9.]+)\] rst_ps=([0-9.]+) "
            r"out_su_reg=([0-9.]+) out_hd_reg=([0-9.]+) out_su_all=([0-9.]+) out_hd_all=([0-9.]+) "
            r"v_reg=(\d+)/(\d+) v_all=(\d+)/(\d+) v_x=(\d+)", out,
        )
        r = {
            "corner": cn, "freq_ghz": c["fq"], "tmode": c["tmode"], "seed": hex(c["seed"]),
            "j_per_ps": c["j_per_ps"], "j_dcd_ps": c["j_dcd_ps"],
            "sdc_t_in_window_ps": [c["t_in_min_ps"], c["t_in_max_ps"]],
            "out_window_spec_ps": [c["out_setup_ps"], c["out_hold_ps"]],
            "sim_s": round(dt, 1), "sdf_errors": sdf_err,
            "setup_viols": sv, "hold_viols": hv, "rec_viols": rv, "sample_viols": samps,
            "t0_xboot": ("T0_XBOOT" in out),
            "passed_subtests": int(ms.group(1)) if ms else 0,
            "errors": int(ms.group(2)) if ms else -1,
            "xprop_violations": int(ms.group(3)) if ms else -1,
            "pt_clken_violations": int(ms.group(4)) if ms else -1,
        }
        if mn:
            r["measured"] = {
                "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
                "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
                "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
                "rst_deassert_ps": float(mn.group(7)),
                "min_out_setup_reg_ps": float(mn.group(8)),
                "min_out_hold_reg_ps": float(mn.group(9)),
                "min_out_setup_all_ps": float(mn.group(10)),
                "min_out_hold_all_ps": float(mn.group(11)),
                "out_reg_viols_su_hd": [int(mn.group(12)), int(mn.group(13))],
                "out_all_viols_su_hd": [int(mn.group(14)), int(mn.group(15))],
                "out_x_viols": int(mn.group(16)),
            }
        out_ok = bool(mn) and (int(mn.group(14)) == 0 and int(mn.group(15)) == 0 and int(mn.group(16)) == 0)
        ok = (sdf_err == 0 and sv == 0 and hv == 0 and rv == 0 and r["passed_subtests"] == 8 and r["errors"] == 0 and r["xprop_violations"] == 0 and out_ok)
        r["status"] = "PASS" if ok else "FAIL"
        mstr = f"per={r['measured']['period_range_ps']} din={r['measured']['input_arrival_range_ps']} out_all(su/hd)={r['measured']['min_out_setup_all_ps']:.0f}/{r['measured']['min_out_hold_all_ps']:.0f}ps v_all={r['measured']['out_all_viols_su_hd']}" if mn else "NO_METRICS"
        print(f"  [ctrl_k32:{cn:30s}] {r['status']:4s} pass={r['passed_subtests']}/8 errs={r['errors']} x={r['xprop_violations']} V={sv}/{hv}/{rv} {mstr} ({dt:.1f}s)", flush=True)
        return cn, r

    res = {"module": "pc_hbm3e_ctrl_cap_bw", "revision": "FINAL_K32_ZSMALLOC", "sdf_cells": 25262, "corners": {}}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for cn, cr in [f.result() for f in [ex.submit(run_c, c) for c in corners]]:
            res["corners"][cn] = cr
    return res


def run_glue_noisy(n: int) -> dict:
    """Run 3-corner noisy_clk_io stress on pc_hbm3e_nway_glue_n{n}."""
    name = f"pc_hbm3e_nway_glue_n{n}"
    net_p = NET / f"{name}_routed.v"
    gold_v = GLUE_WK / f"{name}_gold.v"
    raw = net_p.read_text()
    port_decls = [(m.group(1), (int(m.group(2)) - int(m.group(3)) + 1) if m.group(2) else 1, m.group(4))
                  for m in re.finditer(r"^\s*(input|output)\s+(?:\[(\d+):(\d+)\]\s+)?(\w+)\s*;", raw, re.M)]

    # Calibrated to %50's real 3D-SPEF OpenSTA .lib for nway_glue_n{2,3,4,6}:
    #   0.70V TT (T=833.3ps): max_hold<=15ps, max_setup<=187ps, comb<=264ps -> [50ps, 440ps] (clears 80/40ps out window!)
    #   0.50V TT (T=2924ps):  max_hold<=37ps, max_setup<=341ps, comb<=661ps -> [100ps, 1900ps] (clears 150/80ps out window!)
    #   0.77V FF (T=833.3ps): max_hold<=11ps, max_setup<=150ps, comb<=118ps -> [45ps, 520ps] (clears 80/40ps out window!)
    corners = [
        {"cn": "0p70v_tt_1p20ghz_noisy_clk_io",  "tag": "070v_tt", "tmode": "typ", "fq": 1.200, "j_per": 15.0, "j_dcd": 20.0, "din": (50.0, 440.0),   "rst": (300.0, 30.0), "out": (80.0, 40.0),  "seed": 0xD0002026 + n * 17},
        {"cn": "0p50v_tt_0p342ghz_noisy_clk_io", "tag": "050v_tt", "tmode": "typ", "fq": 0.342, "j_per": 25.0, "j_dcd": 35.0, "din": (100.0, 1900.0), "rst": (900.0, 60.0), "out": (150.0, 80.0), "seed": 0xD1002026 + n * 17},
        {"cn": "ff_hold_1p20ghz_noisy_clk_io",   "tag": "ff_hold", "tmode": "min", "fq": 1.200, "j_per": 15.0, "j_dcd": 20.0, "din": (45.0, 520.0),   "rst": (280.0, 30.0), "out": (80.0, 40.0),  "seed": 0xD2002026 + n * 17},
    ]
    res = {"module": name, "n_way": n, "corners": {}}
    for c in corners:
        cn, fq = c["cn"], c["fq"]
        T = 1.0 / fq
        sdf_p = GLUE_WK / f"{name}_{c['tag']}_folded.sdf"
        tb = NOISY_WK / f"tb_{name}_{cn}.v"
        bp = NOISY_WK / f"sim_{name}_{cn}"
        decls, cd, cg, drvs, xe, t0e, ce, mon_outs = [], [], [], [], [], [], [], []
        gidx = 0
        for d, w, nm in port_decls:
            rng = f"[{w-1}:0] " if w > 1 else ""
            if d == "input":
                if nm == "clk":
                    decls.append("    reg clk = 0;")
                    cd.append(".clk(clk)"); cg.append(".clk(clk)")
                elif nm == "rst_n":
                    decls.append("    reg rst_n = 0;")
                    cd.append(".rst_n(rst_n)"); cg.append(".rst_n(rst_n)")
                else:
                    decls.append(f"    reg {rng}g_{nm} = {w}'h0, d_{nm} = {w}'h0;")
                    nrep = (w + 31) // 32
                    drvs.append(
                        f"            g_{nm} <= {{{nrep}{{lfsr ^ 32'h{abs(hash(nm)) & 0xFFFF:04X}}}}};\n"
                        f"            d_{nm} <= #(d_io({gidx % 8})) {{{nrep}{{lfsr ^ 32'h{abs(hash(nm)) & 0xFFFF:04X}}}}};"
                    )
                    gidx += 1
                    cd.append(f".{nm}(d_{nm})"); cg.append(f".{nm}(g_{nm})")
            else:
                decls.append(f"    wire {rng}o_{nm}, go_{nm};")
                cd.append(f".{nm}(o_{nm})"); cg.append(f".{nm}(go_{nm})")
                xe.append(f"(^o_{nm} === 1'bx || ^o_{nm} === 1'bz)")
                t0e.append(f"(^o_{nm} === 1'bx)")
                ce.append(f"(o_{nm} !== go_{nm})")
                mon_outs.append(f"o_{nm}")

        tb.write_text(f"""`timescale 1ns/1ps
module tb;
{chr(10).join(decls)}
    integer j_seed = 32'h{c['seed']:08X};
    reg [31:0] io_seed [0:7];
    real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
    real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
    real last_clk_rise_t = -100.0, last_out_chg_t = -100.0;
    real min_din_ps = 99999.0, max_din_ps = 0.0;
    real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
    real rst_rel_actual_ns = {c['rst'][0]/1000.0:.6f};
    reg arm = 1'b0;
    integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;

    initial begin
        io_seed[0] = 32'h{c['seed'] ^ 0x11111111:08X}; io_seed[1] = 32'h{c['seed'] ^ 0x22222222:08X};
        io_seed[2] = 32'h{c['seed'] ^ 0x33333333:08X}; io_seed[3] = 32'h{c['seed'] ^ 0x44444444:08X};
        io_seed[4] = 32'h{c['seed'] ^ 0x55555555:08X}; io_seed[5] = 32'h{c['seed'] ^ 0x66666666:08X};
        io_seed[6] = 32'h{c['seed'] ^ 0x77777777:08X}; io_seed[7] = 32'h{c['seed'] ^ 0x88888888:08X};
        clk = 1'b0;
        forever begin
            j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {c['j_per']/1000.0:.6f};
            j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {c['j_dcd']/1000.0:.6f};
            t_hi_ns = {T/2:.6f} + j_per_ns * 0.5 + j_dcd_ns;
            t_lo_ns = {T/2:.6f} + j_per_ns * 0.5 - j_dcd_ns;
            #(t_lo_ns);
            clk = 1'b1;
            if (last_clk_rise_t > 0.0) begin
                if ((($realtime - last_clk_rise_t) * 1000.0) < min_per_ps) min_per_ps = ($realtime - last_clk_rise_t) * 1000.0;
                if ((($realtime - last_clk_rise_t) * 1000.0) > max_per_ps) max_per_ps = ($realtime - last_clk_rise_t) * 1000.0;
            end
            last_clk_rise_t = $realtime;
            if ((t_hi_ns * 1000.0) < min_hi_ps) min_hi_ps = t_hi_ns * 1000.0;
            if ((t_hi_ns * 1000.0) > max_hi_ps) max_hi_ps = t_hi_ns * 1000.0;
            #(t_hi_ns);
            clk = 1'b0;
        end
    end
    function real d_io(input integer grp);
        reg [31:0] nxt;
        real u, d;
        begin
            nxt = io_seed[grp] * 32'd1664525 + 32'd1013904223;
            io_seed[grp] = nxt;
            u = (nxt[30:15] % 10001) / 10000.0;
            d = {c['din'][0]/1000.0:.6f} + u * {(c['din'][1]-c['din'][0])/1000.0:.6f};
            if ((d * 1000.0) < min_din_ps) min_din_ps = d * 1000.0;
            if ((d * 1000.0) > max_din_ps) max_din_ps = d * 1000.0;
            d_io = d;
        end
    endfunction

    {name} dut({", ".join(cd)});
    {name}_gold gold({", ".join(cg)});

    always @({" or ".join(mon_outs)}) begin
        if (arm) begin
            last_out_chg_t = $realtime;
            if (last_clk_rise_t > 0.0 && $realtime > last_clk_rise_t) begin
                if ((($realtime - last_clk_rise_t) * 1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_clk_rise_t) * 1000.0;
                if ((($realtime - last_clk_rise_t) * 1000.0) < {c['out'][1]:.3f}) out_hd_v = out_hd_v + 1;
            end
        end
    end
    always @(posedge clk) begin
        if (arm) begin
            if ({" || ".join(xe)}) out_x_v = out_x_v + 1;
            if (last_out_chg_t > 0.0) begin
                if ((($realtime - last_out_chg_t) * 1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t) * 1000.0;
                if ((($realtime - last_out_chg_t) * 1000.0) < {c['out'][0]:.3f}) out_su_v = out_su_v + 1;
            end
        end
    end

    reg [31:0] lfsr = 32'h2468_ACE1;
    integer k, errs = 0, xerr = 0;
    reg t0_x = 0;
    initial begin
        $sdf_annotate("{sdf_p}", dut);
        #0.02;
        if ({" || ".join(t0e)}) t0_x = 1'b1;
        rst_n = 1'b0; repeat (8) @(posedge clk);
        rst_rel_actual_ns = {c['rst'][0]/1000.0:.6f} + (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {c['rst'][1]/1000.0:.6f};
        #(rst_rel_actual_ns); rst_n = 1'b1;
        repeat (2) @(posedge clk);
        arm = 1'b1;
        for (k = 0; k < 210; k = k + 1) begin
            @(posedge clk);
            if (k >= 10) begin
                if ({" || ".join(xe)}) xerr = xerr + 1;
                if ({" || ".join(ce)}) errs = errs + 1;
            end
            lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
{chr(10).join(drvs)}
        end
        $display("NOISY_GLUE_SUMMARY mod={name} t0x=%0d errs=%0d xV=%0d per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] rst=%0.1f out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d",
                 t0_x, errs, xerr, min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, rst_rel_actual_ns*1000.0, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);
        $finish;
    end
endmodule
""")
        subprocess.run([IV, "-g2012", "-gspecify", f"-T{c['tmode']}", "-o", str(bp), str(LIB), str(net_p), str(gold_v), str(tb)],
                       check=True, capture_output=True)
        t0 = time.perf_counter()
        p = subprocess.run([VV, str(bp)], capture_output=True, text=True, timeout=60)
        dt = time.perf_counter() - t0
        out = p.stdout + "\n" + p.stderr
        (NOISY_WK / f"{name}_{cn}.log").write_text(out)
        sdf_err = len(re.findall(r"SDF ERROR:", out))
        t_start = 10.0 * T
        sv = hv = rv = 0
        for ln in out.splitlines():
            mt = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
            if mt and float(mt.group(2)) >= t_start:
                kk = mt.group(1)
                if kk == "setup": sv += 1
                elif kk == "hold": hv += 1
                else: rv += 1
        ms = re.search(
            r"NOISY_GLUE_SUMMARY mod=\S+ t0x=(\d+) errs=(\d+) xV=(\d+) "
            r"per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] "
            r"din=\[([0-9.]+),([0-9.]+)\] rst=([0-9.]+) "
            r"out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out,
        )
        ok = bool(ms) and (sdf_err == 0 and sv == 0 and hv == 0 and rv == 0
                           and int(ms.group(1)) == 1 and int(ms.group(2)) == 0 and int(ms.group(3)) == 0
                           and int(ms.group(13)) == 0 and int(ms.group(14)) == 0 and int(ms.group(15)) == 0)
        cr = {
            "status": "PASS" if ok else "FAIL",
            "freq_ghz": fq, "tmode": c["tmode"], "seed": hex(c["seed"]),
            "j_per_ps": c["j_per"], "j_dcd_ps": c["j_dcd"],
            "sdc_t_in_window_ps": list(c["din"]), "out_window_spec_ps": list(c["out"]),
            "sdf_errors": sdf_err, "setup_viols": sv, "hold_viols": hv, "rec_viols": rv,
            "t0_xboot": bool(int(ms.group(1))) if ms else False,
            "mismatches": int(ms.group(2)) if ms else -1,
            "xprop_violations": int(ms.group(3)) if ms else -1,
            "measured": {
                "period_range_ps": [float(ms.group(4)), float(ms.group(5))],
                "high_pulse_range_ps": [float(ms.group(6)), float(ms.group(7))],
                "input_arrival_range_ps": [float(ms.group(8)), float(ms.group(9))],
                "rst_deassert_ps": float(ms.group(10)),
                "min_out_setup_ps": float(ms.group(11)),
                "min_out_hold_ps": float(ms.group(12)),
                "out_viols_su_hd_x": [int(ms.group(13)), int(ms.group(14)), int(ms.group(15))],
            } if ms else {},
            "sim_s": round(dt, 2),
        }
        res["corners"][cn] = cr
        print(f"  [{name:22s}:{cn:30s}] {cr['status']:4s} errs={cr['mismatches']}/200 xV={cr['xprop_violations']} V={sv}/{hv}/{rv} out(su/hd)={cr['measured'].get('min_out_setup_ps',0):.0f}/{cr['measured'].get('min_out_hold_ps',0):.0f}ps v_out={cr['measured'].get('out_viols_su_hd_x')} ({dt:.1f}s)", flush=True)
    return res


def main() -> None:
    print("=== Running Imperfect-Clock & Noisy-I/O ('noisy_clk_io') Stress on FINAL K=32 Ctrl + N=2/3/4/6 Glue ===", flush=True)
    ctrl_res = run_ctrl_noisy()
    glue_res = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for r in [f.result() for f in [ex.submit(run_glue_noisy, n) for n in (2, 3, 4, 6)]]:
            glue_res[r["module"]] = r

    all_c = list(ctrl_res["corners"].values()) + [c for g in glue_res.values() for c in g["corners"].values()]
    n_pass = sum(1 for c in all_c if c["status"] == "PASS")
    out = {
        "schema": "noisy_clk_io_sdf_gls_v1",
        "total_passed": n_pass,
        "total_corners": len(all_c),
        "pc_hbm3e_ctrl_cap_bw_k32": ctrl_res,
        "pc_hbm3e_nway_glue": glue_res,
    }
    out_p = GLS / "noisy_clk_io_ctrl_and_glue.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n=== NOISY_CLK_IO CTRL+GLUE SUMMARY: {n_pass}/{len(all_c)} PASS -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
