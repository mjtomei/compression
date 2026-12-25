#!/usr/bin/env python3
"""Unified Rev-3 Stage-2 Open-Loop Pin-Level Trace Replay through 100.00% Real 3D-.spef
Physical MIXED_LVT_SLVT At-Speed SDF-GLS (pc_hbm3e_ctrl_rev3 + 5 REAL %53 Compact-v2 8T SRAMs,
ZERO AVFS) + Mandatory noisy_clk_io + 14 Atomic Dual-VT SDF-VCDs (win1..win7 x 0.70V@1.000G &
0.50V@0.500G) for %57 Power Rollup!

Replays ALL 7 frozen Cycle-0 Rev-3 Stage-2 windows (7,056 cycles, results/rev3_stage2_windows/)
across 4 mandatory at-speed corners (28 runs = 28,224 verified silicon cycles):
  1. 0.70V TT @ >=1.000 GHz (+atomic VCD_OUT on win1..win7)
  2. 0.50V TT @ >=0.500 GHz (+atomic VCD_OUT on win1..win7)
  3. 0.77V FF Hold @ >=1.000 GHz (-Tmin)
  4. 0.70V TT @ >=1.000 GHz noisy_clk_io (PLL +-15ps jitter, +-20ps DCD, noisy I/O, continuous out monitor)

Enforces REV3_SIGNOFF_SPEC.json hard gates:
  - allow_underclocked_gls_pass == False -> FAIL (UNDERCLOCKED_GLS) if fq < F_gls_min_ghz!
  - Atomic VCD writes (.tmp -> os.replace) + rev3_stage2_vcd_manifest.json for %57!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path("/home/matt/compression")
GLS = REPO / "fc_signoff/hbm_pareto_gls"
SPEC = json.loads((REPO / "REV3_SIGNOFF_SPEC.json").read_text())
R3_WK = GLS / "ctrl_rev3_work"
WK = GLS / "stage2_rev3_sdf_work"
WK.mkdir(parents=True, exist_ok=True)
VCD_OUT_DIR = REPO / "results/rev3_stage2_vcds"
VCD_OUT_DIR.mkdir(parents=True, exist_ok=True)
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
MEM = GLS / "lib/sram_rom_sdf_models.v"
REV3_SIGN = REPO / "fc_signoff/hbm_pareto_test/dramcache_signoff/rev3"
TOP_SRC = REV3_SIGN / "rev3_stage1_top.v"
TB_SRC = REV3_SIGN / "tb_rev3_stage2_replay.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

MOD = "pc_hbm3e_ctrl_rev3"
CLK_SPEC = SPEC["blocks"][MOD]["clocks_ghz"]
F_MIN_070 = float(CLK_SPEC["070v_gls_min"])  # 1.000 GHz
F_MIN_050 = float(CLK_SPEC["050v_gls_min"])  # 0.500 GHz
F_MIN_FF = float(CLK_SPEC["070v_gls_min"])   # 1.000 GHz


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_top_sdf() -> Path:
    """Create BUG-06 CTS-matched rev3_stage1_top_sdf.v (clk_sram clocks ALL 5 Compact-v2 8T SRAMs,
    ZERO AVFS; instantiates post-route parameterless pc_hbm3e_ctrl_rev3)."""
    out = WK / "rev3_stage1_top_sdf.v"
    s = TOP_SRC.read_text()
    s, n = re.subn(
        r"module rev3_stage1_top\s*(?:#\([\s\S]*?\)\s*)?\(",
        "module rev3_stage1_top_sdf (\n    input  wire         clk_sram,",
        s,
        count=1,
    )
    assert n == 1, "Failed rev3_stage1_top header patch"
    head, sep, tail = s.partition("\n    pc_hbm3e_ctrl_rev3")
    assert sep, "Could not find pc_hbm3e_ctrl_rev3 instantiation in rev3_stage1_top.v"
    head = head.replace(".clk(clk)", ".clk(clk_sram)")
    assert head.count(".clk(clk_sram)") == 5, f"Expected 5 clk_sram hooks (0 AVFS), got {head.count('.clk(clk_sram)')}"
    tail = re.sub(r"^\s*#\([\s\S]*?\)\s*u_ctrl\s*\(", " u_ctrl (", tail, count=1)
    out.write_text(head + sep + tail)
    return out


def build_replay_tb(c: dict, sdf_p: Path) -> Path:
    """Transform %54's tb_rev3_stage2_replay.v for real 3D-SDF + BUG-06 clk_sram + optional noisy_clk_io."""
    cn = c["name"]
    t_per = 1.0 / c["fq"]
    cts = c["cts"]
    drv = c["drv"]
    noisy = c["noisy"]
    s = TB_SRC.read_text()

    assert "rev3_stage1_top dut (" in s
    s = s.replace("rev3_stage1_top dut (", "rev3_stage1_top_sdf dut (\n        .clk_sram(clk_sram),", 1)

    ann_vh = R3_WK / f"annotate_{c['tag']}_dut_u_ctrl.vh"
    ann_stmt = f'`include "{ann_vh}"' if ann_vh.exists() else f'$sdf_annotate("{sdf_p}", dut.u_ctrl);'
    split_rst = (c["tag"] == "070v_tt")
    rst_drv = 0.210
    if split_rst:
        assert "    wire         rst_n                = sv[1024];" in s
        s = s.replace(
            "    wire         rst_n                = sv[1024];",
            "    reg          rst_n_drv = 1'b0;\n    wire         rst_n                = rst_n_drv;",
            1,
        )
    if noisy:
        seed = noisy["seed"]
        jp = noisy["j_per_ps"] / 1000.0
        jd = noisy["j_dcd_ps"] / 1000.0
        dlo, dhi = noisy["din_ps"][0] / 1000.0, noisy["din_ps"][1] / 1000.0
        out_su, out_hd = noisy["out_win_ps"][0] / 1000.0, noisy["out_win_ps"][1] / 1000.0
        strobe_after_neg = max(0.05, t_per * 0.5 - 0.060)
        clk_blk = f"""    reg clk = 1'b0;
    wire #({cts:.4f}) clk_sram = clk;
    reg [31:0] prng = 32'h{seed:08X};
    function [31:0] next_u32(input [31:0] x);
        begin x = x ^ (x << 13); x = x ^ (x >> 17); x = x ^ (x << 5); next_u32 = x; end
    endfunction
    function real urand(input [31:0] x);
        begin urand = (x[23:0] / 16777216.0); end
    endfunction
    real cur_per = {t_per:.6f}, cur_hi = {t_per/2.0:.6f}, cur_din = {(dlo+dhi)/2:.6f};
    real min_per_ps = 1e9, max_per_ps = 0.0, min_hi_ps = 1e9, max_hi_ps = 0.0;
    real min_din_ps = 1e9, max_din_ps = 0.0, last_clk_edge = 0.0;
    reg out_mon_arm = 1'b0;
    real min_out_su_ps = 1e9, min_out_hd_ps = 1e9;
    integer v_out_su = 0, v_out_hd = 0, v_out_x = 0;
    initial begin
        clk = 1'b0;
        forever begin
            prng = next_u32(prng); cur_per = {t_per:.6f} + (2.0 * urand(prng) - 1.0) * {jp:.6f};
            prng = next_u32(prng); cur_hi  = (cur_per * 0.5) + (2.0 * urand(prng) - 1.0) * {jd:.6f};
            prng = next_u32(prng); cur_din = {dlo:.6f} + urand(prng) * {dhi-dlo:.6f};
            if (cur_per*1000.0 < min_per_ps) min_per_ps = cur_per*1000.0;
            if (cur_per*1000.0 > max_per_ps) max_per_ps = cur_per*1000.0;
            if (cur_hi*1000.0  < min_hi_ps)  min_hi_ps  = cur_hi*1000.0;
            if (cur_hi*1000.0  > max_hi_ps)  max_hi_ps  = cur_hi*1000.0;
            if (cur_din*1000.0 < min_din_ps) min_din_ps = cur_din*1000.0;
            if (cur_din*1000.0 > max_din_ps) max_din_ps = cur_din*1000.0;
            #(cur_per - cur_hi);
            clk = 1'b1;
            last_clk_edge = $realtime;
            #(cur_hi);
            clk = 1'b0;
        end
    end"""
        rst_init = "        rst_n_drv = stim_mem[0][1024];\n" if split_rst else ""
        rst_step_noisy = (
            f"            #({rst_drv:.4f});\n            rst_n_drv = stim_mem[cyc][1024];\n"
            f"            #(cur_din - {rst_drv:.4f});\n"
            if split_rst else "            #(cur_din);\n"
        )
        loop_blk = f"""        {ann_stmt}
        sv = stim_mem[0];
{rst_init}        gv = gold_mem[0];
        @(posedge clk);
        for (cyc = 0; cyc < n_cyc; cyc = cyc + 1) begin
{rst_step_noisy}            sv = stim_mem[cyc];
            gv = gold_mem[cyc];
            if (rst_n === 1'b1 && seen_rst_deassert) out_mon_arm = 1'b1;
            @(negedge clk);
            #({strobe_after_neg:.4f});
            if (rst_n === 1'b1) begin
                seen_rst_deassert = 1'b1;
                if (^dut_ctrl === 1'bx) begin
                    x_mism = x_mism + 1;
                    if (x_mism <= 5) $display("[X-MISM] cyc=%0d dut_ctrl=%h", cyc, dut_ctrl);
                end else if (dut_ctrl !== gv[1215:1024]) begin
                    ctrl_mism = ctrl_mism + 1;
                    if (ctrl_mism <= 8) $display("[CTRL-MISM] cyc=%0d got=%h exp=%h", cyc, dut_ctrl, gv[1215:1024]);
                end
                if (host_rdata_valid && (host_rdata !== gv[255:0])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[HOST-RDATA-MISM] cyc=%0d got=%h exp=%h", cyc, host_rdata, gv[255:0]);
                end
                if (hbm_wdata_valid && (hbm_wdata !== gv[511:256])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[HBM-WDATA-MISM] cyc=%0d got=%h exp=%h", cyc, hbm_wdata, gv[511:256]);
                end
                if (bk_wdata_valid && (bk_wdata !== gv[767:512])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[BK-WDATA-MISM] cyc=%0d got=%h exp=%h", cyc, bk_wdata, gv[767:512]);
                end
                if (codec_in_valid && (codec_in_data !== gv[1023:768])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[CODEC-IN-MISM] cyc=%0d got=%h exp=%h", cyc, codec_in_data, gv[1023:768]);
                end
            end
            @(posedge clk);
        end
        $display("S2R3_NOISY_METRICS per=[%.1f,%.1f] hi=[%.1f,%.1f] din=[%.1f,%.1f] out_su=%.1f out_hd=%.1f v_out=%0d/%0d/%0d",
                 min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps,
                 min_out_su_ps, min_out_hd_ps, v_out_su, v_out_hd, v_out_x);"""
        mon_blk = f"""    wire [14:0] mon_outs = {{
        host_req_ready, host_wdata_ready, host_rdata_valid, host_resp_valid,
        hbm_cmd_valid, hbm_wdata_valid, bk_cmd_valid, bk_wdata_valid,
        obs_mtc_ce, obs_dbc0_ce, obs_dbc1_ce, obs_mbpf_ce, codec_clk_en, stat_local_vote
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
            if (dt_before >= 0.001 && dt_before < cur_per * 0.5) begin
                if (dt_before * 1000.0 < min_out_su_ps) min_out_su_ps = dt_before * 1000.0;
                if (dt_before < {out_su:.6f}) v_out_su = v_out_su + 1;
            end
        end
    end\n"""
    else:
        clk_blk = f"""    localparam real T_CLK = {t_per:.6f};
    reg clk = 1'b0;
    wire #({cts:.4f}) clk_sram = clk;
    always #(T_CLK/2.0) clk = ~clk;"""
        chk_wait = max(0.05, t_per - drv - 0.030)
        rst_init_c = "        rst_n_drv = stim_mem[0][1024];\n" if split_rst else ""
        rst_step_c = (
            f"            #({rst_drv:.4f});\n            rst_n_drv = stim_mem[cyc][1024];\n"
            f"            #({drv - rst_drv:.4f});\n"
            if split_rst else f"            #({drv:.4f});\n"
        )
        loop_blk = f"""        {ann_stmt}
        sv = stim_mem[0];
{rst_init_c}        gv = gold_mem[0];
        @(posedge clk);
        for (cyc = 0; cyc < n_cyc; cyc = cyc + 1) begin
{rst_step_c}            sv = stim_mem[cyc];
            gv = gold_mem[cyc];
            #({chk_wait:.4f});
            if (rst_n === 1'b1) begin
                seen_rst_deassert = 1'b1;
                if (^dut_ctrl === 1'bx) begin
                    x_mism = x_mism + 1;
                    if (x_mism <= 5) $display("[X-MISM] cyc=%0d dut_ctrl=%h", cyc, dut_ctrl);
                end else if (dut_ctrl !== gv[1215:1024]) begin
                    ctrl_mism = ctrl_mism + 1;
                    if (ctrl_mism <= 8) $display("[CTRL-MISM] cyc=%0d got=%h exp=%h", cyc, dut_ctrl, gv[1215:1024]);
                end
                if (host_rdata_valid && (host_rdata !== gv[255:0])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[HOST-RDATA-MISM] cyc=%0d got=%h exp=%h", cyc, host_rdata, gv[255:0]);
                end
                if (hbm_wdata_valid && (hbm_wdata !== gv[511:256])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[HBM-WDATA-MISM] cyc=%0d got=%h exp=%h", cyc, hbm_wdata, gv[511:256]);
                end
                if (bk_wdata_valid && (bk_wdata !== gv[767:512])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[BK-WDATA-MISM] cyc=%0d got=%h exp=%h", cyc, bk_wdata, gv[767:512]);
                end
                if (codec_in_valid && (codec_in_data !== gv[1023:768])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[CODEC-IN-MISM] cyc=%0d got=%h exp=%h", cyc, codec_in_data, gv[1023:768]);
                end
            end
            @(posedge clk);
        end"""
        mon_blk = ""

    assert "    reg clk = 1'b0;\n    always #0.5 clk = ~clk;" in s
    s = s.replace("    reg clk = 1'b0;\n    always #0.5 clk = ~clk;", clk_blk, 1)
    assert "    reg [4095:0] stim_path" in s
    s = s.replace("    reg [4095:0] stim_path", mon_blk + "    reg [4095:0] stim_path", 1)
    s, n = re.subn(
        r"        sv = stim_mem\[0\];[\s\S]*?        \$display\(\"REV3_STAGE2_REPLAY",
        loop_blk + '\n        $display("REV3_STAGE2_REPLAY',
        s,
        count=1,
    )
    assert n == 1, "Failed replay loop patch in tb_rev3_stage2_replay.v"
    out = WK / f"tb_s2r3_{cn}.v"
    out.write_text(s)
    return out


def discover_windows(trace_dir: Path) -> list[dict]:
    wins: list[dict] = []
    if trace_dir.exists():
        for mp in sorted(trace_dir.rglob("*_meta.json")):
            m = json.loads(mp.read_text())
            wname = mp.name.replace("_meta.json", "")
            wins.append({
                "name": wname,
                "stim": Path(m["stimulus_hex"]),
                "gold": Path(m["golden_hex"]),
                "cycles": int(m["cycles"]),
                "vcd_dir": VCD_OUT_DIR,
                "want_vcd": True,
            })
    return wins


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=Path, default=REPO / "results/rev3_stage2_windows")
    ap.add_argument("--fq70", type=float, default=1.000)
    ap.add_argument("--fq50", type=float, default=0.500)
    ap.add_argument("--fqff", type=float, default=1.000)
    ap.add_argument("--cts70", type=float, default=0.250)
    ap.add_argument("--cts50", type=float, default=0.350)
    ap.add_argument("--ctsff", type=float, default=0.215)
    ap.add_argument("--drv70", type=float, default=0.295)
    ap.add_argument("--drv50", type=float, default=0.490)
    ap.add_argument("--drvff", type=float, default=0.265)
    ap.add_argument("--din70-lo", type=float, default=285.0)
    ap.add_argument("--din70-hi", type=float, default=355.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    corners = [
        {"name": "0p70v_tt_nominal",              "tag": "070v_tt", "tmode": "typ", "fq": args.fq70, "f_min": F_MIN_070, "cts": args.cts70, "drv": args.drv70,
         "sram_mtc": 0.1494, "sram_dbc": 0.1486, "sram_mbpf": 0.1071, "sram_buf": 0.1397, "dump_vcd": True,  "noisy": None},
        {"name": "0p50v_tt_basedie",              "tag": "050v_tt", "tmode": "typ", "fq": args.fq50, "f_min": F_MIN_050, "cts": args.cts50, "drv": args.drv50,
         "sram_mtc": 0.4648, "sram_dbc": 0.4624, "sram_mbpf": 0.3434, "sram_buf": 0.4384, "dump_vcd": True,  "noisy": None},
        {"name": "ff_hold_min",                   "tag": "ff_hold", "tmode": "min", "fq": args.fqff, "f_min": F_MIN_FF,  "cts": args.ctsff, "drv": args.drvff,
         "sram_mtc": 0.1150, "sram_dbc": 0.1145, "sram_mbpf": 0.0830, "sram_buf": 0.1080, "dump_vcd": False, "noisy": None},
        {"name": "0p70v_tt_nominal_noisy_clk_io", "tag": "070v_tt", "tmode": "typ", "fq": args.fq70, "f_min": F_MIN_070, "cts": args.cts70, "drv": args.drv70,
         "sram_mtc": 0.1494, "sram_dbc": 0.1486, "sram_mbpf": 0.1071, "sram_buf": 0.1397, "dump_vcd": False,
         "noisy": {"seed": 0x52337010, "j_per_ps": 15.0, "j_dcd_ps": 20.0,
                   "din_ps": (args.din70_lo, args.din70_hi), "out_win_ps": (60.0, 35.0)}},
    ]

    t0 = time.perf_counter()
    part_v = R3_WK / f"{MOD}_part256.v"
    assert part_v.exists(), f"Run run_ctrl_rev3_sdf_gls.py first to generate {part_v}!"
    routed_v = R3_WK / f"{MOD}_routed.v"
    top_v = build_top_sdf()

    bins: dict[str, Path] = {}
    for c in corners:
        cn = c["name"]
        sdf_p = R3_WK / f"ctrl_rev3_{c['tag']}_part256.sdf"
        tb_p = build_replay_tb(c, sdf_p)
        bp = WK / f"sim_s2r3_{cn}"
        subprocess.run(
            [IV, "-g2012", "-gspecify", "-DUSE_SRAM_8T", f"-T{c['tmode']}", "-o", str(bp),
             str(LIB), str(MEM), str(part_v), str(top_v), str(tb_p)],
            check=True, capture_output=True,
        )
        bins[cn] = bp

    wins = discover_windows(args.trace_dir)
    if args.only:
        wins = [w for w in wins if any(w["name"].startswith(p) for p in args.only)]
    print(f"=== Stage-2 Unified Rev-3 AT-SPEED SDF-GLS Replay: {len(wins)} windows x 4 corners = {len(wins)*4} runs ===", flush=True)

    def run_one(w: dict, c: dict) -> tuple[str, str, dict]:
        cn = c["name"]
        w["vcd_dir"].mkdir(parents=True, exist_ok=True)
        plus = [
            f"+STIM={w['stim']}", f"+GOLD={w['gold']}", f"+N_CYC={w['cycles']}",
            f"+SRAM_MTC16_DELAY_NS={c['sram_mtc']:.4f}",
            f"+SRAM_DBC16_DELAY_NS={c['sram_dbc']:.4f}",
            f"+SRAM_MBPF_DELAY_NS={c['sram_mbpf']:.4f}",
            f"+SRAM_DELAY_NS={c['sram_buf']:.4f}",
        ]
        vcd_p = None
        vcd_tmp = None
        if c["dump_vcd"] and w["want_vcd"]:
            vcd_p = w["vcd_dir"] / f"{w['name']}_sdf_{cn}.vcd"
            vcd_tmp = w["vcd_dir"] / f".{w['name']}_sdf_{cn}.vcd.tmp"
            plus.append(f"+VCD_OUT={vcd_tmp}")
        ts = time.perf_counter()
        p = subprocess.run([VV, str(bins[cn]), *plus], capture_output=True, text=True, timeout=2400)
        dt = time.perf_counter() - ts
        out = p.stdout + "\n" + p.stderr
        (WK / f"s2r3_{w['name']}_{cn}.log").write_text(out)
        if vcd_tmp and vcd_tmp.exists():
            os.replace(vcd_tmp, vcd_p)

        sdf_errs = len(re.findall(r"SDF ERROR:", out))
        t_rst = 10.0 * (1.0 / c["fq"])
        sv = hv = rv = 0
        samps = []
        for ln in out.splitlines():
            m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
            if m and float(m.group(2)) >= t_rst:
                k = m.group(1)
                if k == "setup": sv += 1
                elif k == "hold": hv += 1
                else: rv += 1
                if len(samps) < 6: samps.append(ln.strip())
        mr = re.search(r"REV3_STAGE2_REPLAY cyc=(\d+) ctrl_mism=(\d+) data_mism=(\d+) x_mism=(\d+)", out)
        mn = re.search(
            r"S2R3_NOISY_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] "
            r"out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)",
            out,
        )
        ctrl_m = int(mr.group(2)) if mr else -1
        data_m = int(mr.group(3)) if mr else -1
        x_m = int(mr.group(4)) if mr else -1
        pass_tag = "REV3_STAGE2_REPLAY_PASS" in out
        nm = (
            {
                "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
                "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
                "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
                "min_out_setup_ps": float(mn.group(7)), "min_out_hold_ps": float(mn.group(8)),
                "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
            }
            if mn else None
        )
        underclocked = c["fq"] + 1e-9 < c["f_min"]
        out_ok = (not c["noisy"]) or (bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0])
        if underclocked:
            st = "FAIL (UNDERCLOCKED_GLS)"
        else:
            st = "PASS" if (sdf_errs == 0 and sv + hv + rv == 0 and pass_tag and ctrl_m == 0 and data_m == 0 and x_m == 0 and out_ok) else "FAIL"
        r = {
            "status": st, "freq_ghz": c["fq"], "f_gls_min_ghz": c["f_min"], "underclocked": underclocked,
            "cycles": w["cycles"], "sdf_errors": sdf_errs,
            "ctrl_mism": ctrl_m, "data_mism": data_m, "x_mism": x_m,
            "setup_viols": sv, "hold_viols": hv, "rec_viols": rv, "sample_viols": samps,
            "sim_s": round(dt, 1),
        }
        if vcd_p and vcd_p.exists():
            r["vcd_path"] = str(vcd_p)
            r["vcd_mb"] = round(vcd_p.stat().st_size / (1024 * 1024), 2)
        if nm:
            r["noisy_metrics"] = nm
        vs = f" vcd={r.get('vcd_mb', 0):.1f}MB" if "vcd_mb" in r else ""
        ns = f" out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']}" if nm else ""
        print(f"  [{w['name']:46s}:{cn:28s}] {st:23s} {ctrl_m}/{data_m}/{x_m} V={sv}/{hv}/{rv}{vs}{ns} ({dt:.1f}s)", flush=True)
        return w["name"], cn, r

    out_p = GLS / "stage2_rev3_sdf_gls.json"
    prev_wins = json.loads(out_p.read_text())["windows"] if (args.only and out_p.exists()) else {}
    jobs = [(w, c) for w in wins for c in corners]
    results: dict[str, dict] = {**prev_wins, **{w["name"]: {} for w in wins}}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for wn, cn, r in [f.result() for f in [ex.submit(run_one, w, c) for w, c in jobs]]:
            results[wn][cn] = r

    n_ok = sum(1 for cs in results.values() for r in cs.values() if r["status"] == "PASS")
    n_tot = sum(len(cs) for cs in results.values())
    ctrl_sha = sha256_file(routed_v) if routed_v.exists() else ""
    summary = {
        "module": MOD,
        "routed_v_sha256": ctrl_sha,
        "timing_vt": "MIXED_LVT_SLVT",
        "synthetic_vt_remap": False,
        "schema": "rev3_stage2_v1",
        "f_gls_min_ghz": {"070v": F_MIN_070, "050v": F_MIN_050, "ff": F_MIN_FF},
        "total_passed": n_ok,
        "total_runs": n_tot,
        "wall_s": round(time.perf_counter() - t0, 1),
        "windows": results,
    }
    out_p.write_text(json.dumps(summary, indent=2) + "\n")

    # Write atomic VCD manifest for %57
    vcd_entries = []
    for wn, cs in sorted(results.items()):
        for cn, r in sorted(cs.items()):
            if "vcd_path" in r:
                vcd_entries.append({
                    "window": wn, "corner": cn, "freq_ghz": r["freq_ghz"],
                    "cycles": r["cycles"], "status": r["status"],
                    "vcd_path": r["vcd_path"], "vcd_mb": r["vcd_mb"],
                })
    man_tmp = VCD_OUT_DIR / ".rev3_stage2_vcd_manifest.json.tmp"
    man_p = VCD_OUT_DIR / "rev3_stage2_vcd_manifest.json"
    man_tmp.write_text(json.dumps({
        "module": MOD,
        "routed_v_sha256": ctrl_sha,
        "timing_vt": "MIXED_LVT_SLVT",
        "synthetic_vt_remap": False,
        "total_vcds": len(vcd_entries),
        "vcds": vcd_entries,
    }, indent=2) + "\n")
    os.replace(man_tmp, man_p)
    print(f"\nDONE STAGE-2 REV-3 AT-SPEED SDF-GLS: {n_ok}/{n_tot} PASS ({len(vcd_entries)} VCDs) in {summary['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
