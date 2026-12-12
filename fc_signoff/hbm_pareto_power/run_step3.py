#!/usr/bin/env python3
"""Step 3: Tri-Mode Design B Controller (pc_hbm3e_ctrl_cap_bw_routed.v, 31,721 cells, BUG-01 clean)
Exact real-stimulus P(t) waveforms, glitch %, PAPR, and mode-by-mode pJ/bit at:
  - 0.70V TT @ 1.20 GHz (T=833.33 ps) — SDF-Annotated VCD & Zero-Delay VCD
  - 0.50V TT @ 0.342 GHz (T=2923.98 ps) — SDF-Annotated VCD & Zero-Delay VCD
Separately characterizes:
  1. Consumer Pass-Through (mode=2'b00, codec_clk_en=0) — direct gate-level proof of ~0.011-0.015 pJ/b!
  2. 4KB Cap+BW (mode=2'b10) — MTC hit vs miss, in-place vs append!
  3. 512B Cap+BW (mode=2'b01) — MTC hit vs miss, in-place vs append!
  4. Idle standby (clock-tree + leakage floor)!
"""
from __future__ import annotations
import json, re, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT  = Path("/home/matt/compression/fc_signoff/hbm_pareto_power")
CACHE = ROOT / "cache"
GLS   = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
S3    = ROOT / "work_step3"
S3.mkdir(parents=True, exist_ok=True)

ENG = str(ROOT / "vcd_timebased_power")
IV  = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV  = "/home/matt/.local/oss-cad-suite/bin/vvp"
LIB_V = str(GLS / "lib/asap7_slvt_sdf_gls.v")
CTRL_PART = str(GLS / "ctrl_work/pc_hbm3e_ctrl_cap_bw_part256.v")
CTRL_ORIG = "/home/matt/compression/fc_signoff/hbm_pareto_test/netlists/pc_hbm3e_ctrl_cap_bw_routed.v"
CTRL_SPEF = str(CACHE / "pc_hbm3e_ctrl_cap_bw.spef")

LIBS_070 = [
    str(CACHE / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib"),
    str(CACHE / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib"),
    str(CACHE / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib"),
    str(CACHE / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib"),
    str(CACHE / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"),
    str(CACHE / "v5_custom_cells_SLVT_TT_0700_25C.lib"),
]
LIBS_050 = [
    str(CACHE / "asap7_used71_SLVT_TT_0500_55C.lib"),
    str(CACHE / "asap7_supp_comb_0500.lib"),
    str(CACHE / "asap7_supp_seq_0500.lib"),
    str(CACHE / "v5_custom_cells_SLVT_TT_0500_55C.lib"),
]

TRIMODE_BODY = r"""
        // Program Tri-Mode RMT Regions:
        // R0: [0x00000..0x0FFFF] -> 512B Cap+BW (2'b01, Tier-B)
        // R1: [0x10000..0x1FFFF] -> 4KB  Cap+BW (2'b10, Tier-B)
        // R2: [0x20000..0x2FFFF] -> Pass-Through Raw (2'b00)
        prog_rmt(3'd0, 21'h00000, 21'h1F0000, MODE_512B, 1'b1, 1'b1);
        prog_rmt(3'd1, 21'h10000, 21'h1F0000, MODE_4KB,  1'b1, 1'b1);
        prog_rmt(3'd2, 21'h20000, 21'h1F0000, MODE_PT,   1'b0, 1'b1);
        repeat (4) @(posedge clk);

        $display("WIN_MARK FULL_START %0t", $time);

        // =====================================================================
        // PHASE 1: Consumer Pass-Through (mode=2'b00, codec_clk_en=0 100%)
        // Sustained 4x16-beat WR + 4x16-beat RD + 1/4-beat mixed = 4,416 B = 35,328 bits!
        // =====================================================================
        s_mtc0 = mtc_ops; s_buf0 = buf_ops; s_cod0 = codec_calls;
        $display("WIN_MARK PT_START %0t", $time);
        do_write(21'h20010, 16'hA101, 8'd16, 1'b0, MODE_PT, 1'b1, 1'b0);
        do_write(21'h20020, 16'hA102, 8'd16, 1'b0, MODE_PT, 1'b1, 1'b0);
        do_write(21'h20030, 16'hA103, 8'd16, 1'b0, MODE_PT, 1'b1, 1'b0);
        do_write(21'h20040, 16'hA104, 8'd16, 1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h20010, 16'hA101, 8'd16, 1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h20020, 16'hA102, 8'd16, 1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h20030, 16'hA103, 8'd16, 1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h20040, 16'hA104, 8'd16, 1'b0, MODE_PT, 1'b1, 1'b0);
        do_write(21'h20050, 16'hA105, 8'd1,  1'b0, MODE_PT, 1'b1, 1'b0);
        do_write(21'h20060, 16'hA106, 8'd4,  1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h20050, 16'hA105, 8'd1, 1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h20060, 16'hA106, 8'd4, 1'b0, MODE_PT, 1'b1, 1'b0);
        $display("WIN_MARK PT_END %0t", $time);
        if ((mtc_ops != s_mtc0) || (buf_ops != s_buf0) || (codec_calls != s_cod0)) begin
            $display("[FAIL] PT touched internal resources!"); errors = errors + 1;
        end
        repeat (6) @(posedge clk);

        // =====================================================================
        // PHASE 2: 4KB Cap+BW (mode=2'b10) — Cold WR, MTC Hit RD, In-Place WR, Append WR, MTC Miss RD!
        // =====================================================================
        sim_force_bypass = 1'b0;
        $display("WIN_MARK M4KB_START %0t", $time);
        // 2a. Cold 4KB WR (MTC miss + slab allocate, 56 compressed bursts ~= 2.29x)
        sim_target_bursts = 8'd56;
        $display("WIN_MARK M4KB_WR_COLD_START %0t", $time);
        do_write(21'h10040, 16'hB201, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        $display("WIN_MARK M4KB_WR_COLD_END %0t", $time);
        // 2b. Warm 4KB RD (MTC HIT!)
        $display("WIN_MARK M4KB_RD_HIT_START %0t", $time);
        do_read_check(21'h10040, 16'hB201, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        $display("WIN_MARK M4KB_RD_HIT_END %0t", $time);
        // 2c. 4KB In-Place Overwrite (same compressed bursts = 56 -> inplace=1!)
        sim_target_bursts = 8'd56;
        $display("WIN_MARK M4KB_WR_INPLACE_START %0t", $time);
        do_write(21'h10040, 16'hB202, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        $display("WIN_MARK M4KB_WR_INPLACE_END %0t", $time);
        if (last_resp_inplace !== 1'b1) begin $display("[WARN] 4KB inplace=%b", last_resp_inplace); end
        // 2d. 4KB Append Overwrite (larger compressed bursts = 72 -> inplace=0, dead_bursts+!)
        sim_target_bursts = 8'd72;
        $display("WIN_MARK M4KB_WR_APPEND_START %0t", $time);
        do_write(21'h10040, 16'hB203, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        $display("WIN_MARK M4KB_WR_APPEND_END %0t", $time);
        $display("WIN_MARK M4KB_END %0t", $time);

        // Evict 21'h10040 from its 4-way MTC set via 4 quick 512B writes to same set index (bits [10:3])
        sim_target_bursts = 8'd7;
        for (k = 1; k <= 4; k = k + 1) begin
            do_write({5'd0, k[4:0], 11'h040}, 16'hE100 + k[15:0], 8'd16, 1'b0, MODE_512B, 1'b0, 1'b0);
        end
        // 2e. Cold 4KB RD (MTC MISS -> BTT cold refill!)
        $display("WIN_MARK M4KB_RD_MISS_START %0t", $time);
        do_read_check(21'h10040, 16'hB203, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        $display("WIN_MARK M4KB_RD_MISS_END %0t", $time);
        repeat (6) @(posedge clk);

        // =====================================================================
        // PHASE 3: 512B Cap+BW (mode=2'b01) — Cold WR, MTC Hit RD, In-Place WR, Append WR, MTC Miss RD!
        // =====================================================================
        $display("WIN_MARK M512B_START %0t", $time);
        sim_target_bursts = 8'd7;
        $display("WIN_MARK M512B_WR_COLD_START %0t", $time);
        do_write(21'h00020, 16'hC301, 8'd16, 1'b0, MODE_512B, 1'b0, 1'b0);
        $display("WIN_MARK M512B_WR_COLD_END %0t", $time);
        $display("WIN_MARK M512B_RD_HIT_START %0t", $time);
        do_read_check(21'h00020, 16'hC301, 8'd16, 1'b0, MODE_512B, 1'b0, 1'b0);
        $display("WIN_MARK M512B_RD_HIT_END %0t", $time);
        sim_target_bursts = 8'd7;
        $display("WIN_MARK M512B_WR_INPLACE_START %0t", $time);
        do_write(21'h00020, 16'hC302, 8'd16, 1'b0, MODE_512B, 1'b0, 1'b0);
        $display("WIN_MARK M512B_WR_INPLACE_END %0t", $time);
        sim_target_bursts = 8'd10;
        $display("WIN_MARK M512B_WR_APPEND_START %0t", $time);
        do_write(21'h00020, 16'hC303, 8'd16, 1'b0, MODE_512B, 1'b0, 1'b0);
        $display("WIN_MARK M512B_WR_APPEND_END %0t", $time);
        // 4 more tags to same set -> evict 0x00020, then cold MTC miss read!
        sim_target_bursts = 8'd7;
        for (k = 1; k <= 4; k = k + 1) begin
            do_write({5'd0, k[4:0], 11'h020}, 16'hC400 + k[15:0], 8'd16, 1'b0, MODE_512B, 1'b0, 1'b0);
        end
        $display("WIN_MARK M512B_RD_MISS_START %0t", $time);
        do_read_check(21'h00020, 16'hC303, 8'd16, 1'b0, MODE_512B, 1'b0, 1'b0);
        $display("WIN_MARK M512B_RD_MISS_END %0t", $time);
        $display("WIN_MARK M512B_END %0t", $time);

        // =====================================================================
        // PHASE 4: Idle Standby (24 cycles, codec_clk_en=0)
        // =====================================================================
        repeat (4) @(posedge clk);
        $display("WIN_MARK IDLE_START %0t", $time);
        repeat (24) @(posedge clk);
        $display("WIN_MARK IDLE_END %0t", $time);
        $display("WIN_MARK FULL_END %0t", $time);

        $display("CTRL_PWR_SUMMARY errors=%0d xprop=%0d pt_clken_viol=%0d pt_cycles=%0d mtc_hits=%0d mtc_misses=%0d dead_bursts=%0d",
                 errors, xprop_violations, pt_clk_en_violations, pt_active_cycles, stat_mtc_hits, stat_mtc_misses, stat_dead_bursts);
        $finish;
    end
endmodule
"""

WINDOWS = [
    # (win_name, start_mark, end_mark, host_bytes)
    ("full_trimode",      "FULL_START",            "FULL_END",            4416 + 4*4096 + 4096 + 4*512 + 4*512 + 512 + 4*512),
    ("mode_00_pt",        "PT_START",              "PT_END",              4416),
    ("mode_10_4kb_all",   "M4KB_START",            "M4KB_END",            4 * 4096),
    ("m4kb_wr_cold",      "M4KB_WR_COLD_START",    "M4KB_WR_COLD_END",    4096),
    ("m4kb_rd_mtc_hit",   "M4KB_RD_HIT_START",     "M4KB_RD_HIT_END",     4096),
    ("m4kb_wr_inplace",   "M4KB_WR_INPLACE_START", "M4KB_WR_INPLACE_END", 4096),
    ("m4kb_wr_append",    "M4KB_WR_APPEND_START",  "M4KB_WR_APPEND_END",  4096),
    ("m4kb_rd_mtc_miss",  "M4KB_RD_MISS_START",    "M4KB_RD_MISS_END",    4096),
    ("mode_01_512b_all",  "M512B_START",           "M512B_END",           9 * 512),
    ("m512b_wr_cold",     "M512B_WR_COLD_START",   "M512B_WR_COLD_END",   512),
    ("m512b_rd_mtc_hit",  "M512B_RD_HIT_START",    "M512B_RD_HIT_END",    512),
    ("m512b_wr_inplace",  "M512B_WR_INPLACE_START","M512B_WR_INPLACE_END",512),
    ("m512b_wr_append",   "M512B_WR_APPEND_START", "M512B_WR_APPEND_END", 512),
    ("m512b_rd_mtc_miss", "M512B_RD_MISS_START",   "M512B_RD_MISS_END",   512),
    ("idle_standby",      "IDLE_START",            "IDLE_END",            0),
]

def run_corner(cfg: dict) -> tuple[str, dict]:
    corner = cfg["corner"]
    use_sdf = cfg["use_sdf"]
    vdd = 0.70 if corner == "070v" else 0.50
    freq_ghz = 1.200 if corner == "070v" else 0.342
    tclk_ps = 1000.0 / freq_ghz
    mode_tag = "sdf" if use_sdf else "zd"
    tag = f"ctrl_{corner}_{mode_tag}"

    base_tb = GLS / ("ctrl_work/tb_ctrl_v2_0p70v_tt_1p20ghz.v" if corner == "070v" else "ctrl_work/tb_ctrl_v2_0p50v_tt_0p342ghz.v")
    txt = base_tb.read_text()
    vcd_p = S3 / f"{tag}.vcd"
    tb_p  = S3 / f"tb_{tag}.v"
    bin_p = S3 / f"sim_{tag}"

    # Inject $dumpfile/$dumpvars right before/after $sdf_annotate
    if use_sdf:
        txt = txt.replace(
            '$sdf_annotate(',
            f'$dumpfile("{vcd_p}");\n        $dumpvars(1, dut);\n        $sdf_annotate('
        )
    else:
        txt = re.sub(r'\$sdf_annotate\([^;]+;', f'$dumpfile("{vcd_p}");\n        $dumpvars(1, dut);', txt)

    # Replace scenario body from "// Program Tri-Mode RMT Regions:" to end
    split_key = "        // Program Tri-Mode RMT Regions:"
    assert split_key in txt, "Cannot find split_key in base ctrl TB"
    head = txt.split(split_key, 1)[0]
    tb_p.write_text(head + TRIMODE_BODY)

    cmd_c = [IV, "-g2012"] + (["-gspecify", "-Ttyp"] if use_sdf else []) + ["-o", str(bin_p), LIB_V, CTRL_PART, str(tb_p)]
    subprocess.run(cmd_c, check=True, capture_output=True)
    half_ns = 0.5 / freq_ghz
    drive_ns = 0.160 if corner == "070v" else 0.420
    t0 = time.perf_counter()
    p = subprocess.run([VV, str(bin_p), f"+CLK_HALF_NS={half_ns:.6f}", f"+DRIVE_DELAY_NS={drive_ns:.4f}"],
                       check=True, capture_output=True, text=True, timeout=600)
    dt_sim = time.perf_counter() - t0
    out_log = p.stdout + "\n" + p.stderr
    (S3 / f"{tag}.log").write_text(out_log)

    marks = {}
    for ln in out_log.splitlines():
        m = re.match(r"WIN_MARK\s+(\S+)\s+(\d+)", ln.strip())
        if m:
            # TB timescale is 1ns/1ps -> $time is in ns? Wait: %0t prints in precision (1ps) in Icarus!
            # Let's check exact scale from FULL_END vs cycle count!
            marks[m.group(1)] = float(m.group(2))
    ms = re.search(r"CTRL_PWR_SUMMARY errors=(\d+) xprop=(\d+) pt_clken_viol=(\d+) pt_cycles=(\d+) mtc_hits=(\d+) mtc_misses=(\d+) dead_bursts=(\d+)", out_log)
    sim_summary = {
        "errors": int(ms.group(1)) if ms else -1,
        "xprop": int(ms.group(2)) if ms else -1,
        "pt_clken_viol": int(ms.group(3)) if ms else -1,
        "pt_cycles": int(ms.group(4)) if ms else -1,
        "mtc_hits": int(ms.group(5)) if ms else -1,
        "mtc_misses": int(ms.group(6)) if ms else -1,
        "dead_bursts": int(ms.group(7)) if ms else -1,
        "sim_s": round(dt_sim, 1),
        "vcd_mb": round(vcd_p.stat().st_size / 1e6, 1),
    }
    # Verify whether $time in 1ns/1ps is ps (in Icarus Verilog, %0t prints integer in time_precision = 1ps!)
    # Check IDLE_END - IDLE_START vs 24 * tclk_ps:
    idle_dt = marks["IDLE_END"] - marks["IDLE_START"]
    mark_to_ps = 1.0 if abs(idle_dt - 24.0 * tclk_ps) < 2.0 * tclk_ps else 1000.0
    print(f"[{tag}] sim={dt_sim:.1f}s VCD={sim_summary['vcd_mb']:.1f}MB errs={sim_summary['errors']} xprop={sim_summary['xprop']} "
          f"pt_clken_v={sim_summary['pt_clken_viol']} hits={sim_summary['mtc_hits']} misses={sim_summary['mtc_misses']} mark_scale={mark_to_ps}", flush=True)

    libs = LIBS_070 if corner == "070v" else LIBS_050
    slew = str(CACHE / f"slews/pc_hbm3e_ctrl_cap_bw_{corner}.slew")

    win_results = {}
    for wname, smk, emk, hbytes in WINDOWS:
        ts_ps = marks[smk] * mark_to_ps
        te_ps = marks[emk] * mark_to_ps
        out_j = S3 / f"{tag}_{wname}.json"
        cmd_p = [
            ENG, "--vdd", f"{vdd:.4f}", "--tclk-ps", f"{tclk_ps:.4f}",
            "--tstart-ps", f"{ts_ps:.4f}", "--tend-ps", f"{te_ps:.4f}",
            "--bin-ps", f"{tclk_ps:.4f}", "--output-load-ff", "12.0",
            "--default-slew-ps", "20.0" if corner == "070v" else "60.0",
            "--scope", f"dut:{CTRL_ORIG}:{CTRL_SPEF}:{slew}",
            "--vcd", str(vcd_p), "--out-json", str(out_j),
        ]
        if wname == "full_trimode":
            cmd_p += ["--out-cycles", str(S3 / f"{tag}_full_cycles.csv")]
        for lb in libs:
            cmd_p += ["--lib", lb]
        subprocess.run(cmd_p, check=True)
        r = json.loads(out_j.read_text())
        r["host_bytes"] = hbytes
        r["tstart_ns"] = round(ts_ps * 1e-3, 3)
        r["tend_ns"] = round(te_ps * 1e-3, 3)
        if hbytes > 0:
            total_e_pj = r["e_tot_pj_per_cyc"] * r["n_cycles"]
            r["total_window_energy_pj"] = round(total_e_pj, 3)
            r["ctrl_pj_per_host_bit"] = round(total_e_pj / (hbytes * 8.0), 6)
            r["ctrl_pj_per_host_byte"] = round(total_e_pj / hbytes, 4)
        else:
            r["ctrl_pj_per_host_bit"] = None
        win_results[wname] = r
        if wname in ("mode_00_pt", "mode_10_4kb_all", "mode_01_512b_all", "m4kb_rd_mtc_hit", "m4kb_rd_mtc_miss", "m4kb_wr_inplace", "m4kb_wr_append", "idle_standby"):
            pjb_s = f"{r['ctrl_pj_per_host_bit']:.5f} pJ/b" if r["ctrl_pj_per_host_bit"] is not None else "standby"
            print(f"   [{tag}|{wname:18s}] cyc={r['n_cycles']:6.1f} P={r['p_tot_mw']:6.3f}mW (pk={r['p_peak_cyc_mw']:6.3f} PAPR={r['papr']:.2f}) "
                  f"E={r['e_tot_pj_per_cyc']:6.3f}pJ/cyc g_i={r['glitch_intra_pct_of_dyn']:4.1f}% -> {pjb_s}", flush=True)

    vcd_p.unlink()
    bin_p.unlink()
    return tag, {"sim": sim_summary, "marks_ps": {k: v * mark_to_ps for k, v in marks.items()}, "windows": win_results}

def load_cached_corner(corner: str, use_sdf: bool) -> dict | None:
    tag = f"ctrl_{corner}_{'sdf' if use_sdf else 'zd'}"
    log_p = S3 / f"{tag}.log"
    if not log_p.exists():
        return None
    for wname, *_ in WINDOWS:
        if not (S3 / f"{tag}_{wname}.json").exists():
            return None
    out_log = log_p.read_text()
    ms = re.search(r"CTRL_PWR_SUMMARY errors=(\d+) xprop=(\d+) pt_clken_viol=(\d+) pt_cycles=(\d+) mtc_hits=(\d+) mtc_misses=(\d+) dead_bursts=(\d+)", out_log)
    if not ms or int(ms.group(1)) != 0:
        return None
    marks = {}
    for ln in out_log.splitlines():
        m = re.match(r"WIN_MARK\s+(\S+)\s+(\d+)", ln.strip())
        if m:
            marks[m.group(1)] = float(m.group(2))
    win_results = {}
    for wname, smk, emk, hbytes in WINDOWS:
        r = json.loads((S3 / f"{tag}_{wname}.json").read_text())
        if r.get("n_cycles", 0) <= 0:
            return None
        r["host_bytes"] = hbytes
        r["tstart_ns"] = round(marks[smk] * 1e-3, 3)
        r["tend_ns"] = round(marks[emk] * 1e-3, 3)
        if hbytes > 0:
            total_e_pj = r["e_tot_pj_per_cyc"] * r["n_cycles"]
            r["total_window_energy_pj"] = round(total_e_pj, 3)
            r["ctrl_pj_per_host_bit"] = round(total_e_pj / (hbytes * 8.0), 6)
            r["ctrl_pj_per_host_byte"] = round(total_e_pj / hbytes, 4)
        else:
            r["ctrl_pj_per_host_bit"] = None
        win_results[wname] = r
    sim_summary = {
        "errors": int(ms.group(1)), "xprop": int(ms.group(2)),
        "pt_clken_viol": int(ms.group(3)), "pt_cycles": int(ms.group(4)),
        "mtc_hits": int(ms.group(5)), "mtc_misses": int(ms.group(6)),
        "dead_bursts": int(ms.group(7)),
    }
    print(f"[{tag}] REUSED CLEAN CACHED RESULT (errs=0 xprop=0 hits={sim_summary['mtc_hits']} misses={sim_summary['mtc_misses']})", flush=True)
    return {"sim": sim_summary, "marks_ps": marks, "windows": win_results}

def main():
    cfgs = [
        {"corner": "070v", "use_sdf": True},
        {"corner": "070v", "use_sdf": False},
        {"corner": "050v", "use_sdf": True},
        {"corner": "050v", "use_sdf": False},
    ]
    out = {}
    to_run = []
    for cfg in cfgs:
        tag = f"ctrl_{cfg['corner']}_{'sdf' if cfg['use_sdf'] else 'zd'}"
        if cfg["corner"] == "070v":
            cached = load_cached_corner(cfg["corner"], cfg["use_sdf"])
            if cached is not None:
                out[tag] = cached
                continue
        to_run.append(cfg)
    with ThreadPoolExecutor(max_workers=2) as ex:
        for tag, res in ex.map(run_corner, to_run):
            out[tag] = res

    # Compute differential glitch % (SDF vs ZD) for every window at 0.70V & 0.50V
    summary = {"runs": out, "diff_glitch_pct": {}}
    for c in ("070v", "050v"):
        summary["diff_glitch_pct"][c] = {}
        for wname, *_ in WINDOWS:
            es = out[f"ctrl_{c}_sdf"]["windows"][wname]["e_tot_pj_per_cyc"]
            ez = out[f"ctrl_{c}_zd"]["windows"][wname]["e_tot_pj_per_cyc"]
            summary["diff_glitch_pct"][c][wname] = round(100.0 * (es - ez) / es, 2) if es > 0 else 0.0

    (S3 / "step3_results.json").write_text(json.dumps(summary, indent=2))
    print("\n=== STEP 3 DIFF GLITCH % ===")
    print(json.dumps(summary["diff_glitch_pct"], indent=2))

if __name__ == "__main__":
    main()
