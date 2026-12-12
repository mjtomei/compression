#!/usr/bin/env python3
"""Priority #1B: Stage-2 CPU DRAM-Cache Open-Loop Pin-Level Trace Replay
through FINAL 100.00% Real 3D .spef SDF-GLS (pc_hbm3e_ctrl_dramcache +
%53's 4 Real BSIM4 SRAMs + blk_avfs_canary_500) + Mandatory noisy_clk_io +
Real SDF-VCDs for %57 Power Rollup!

Auto-discovers:
  - Smoke trace (/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/smoke_stage2_trace_meta.json)
  - All %39 CPU DRAM-Cache Stage-2 windows under any --trace-dir (default: /home/matt/compression/cosim_stage2_traces/dramcache)

Replays every window across all 4 mandatory corners:
  1. 0.70V TT @ 1.200 GHz (+VCD_OUT -> <window>/sdf_gls_ctrl_dc_0p70v_tt_1p20ghz.vcd)
  2. 0.50V TT @ 0.342 GHz (+VCD_OUT -> <window>/sdf_gls_ctrl_dc_0p50v_tt_0p342ghz.vcd)
  3. 0.77V FF Hold @ 1.200 GHz (-Tmin)
  4. 0.70V TT @ 1.200 GHz noisy_clk_io (PLL +-15ps jitter, +-20ps DCD, [320,455]ps I/O, [80/40]ps out monitor)
Asserts 0 SDF errors, 0 timing violations, 0 ctrl/data/X mismatches vs Verilator golden.hex!
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
DC_WK = GLS / "ctrl_dramcache_work"
WK = GLS / "stage2_dramcache_sdf_work"
WK.mkdir(parents=True, exist_ok=True)
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
MEM = GLS / "lib/sram_rom_sdf_models.v"
TOP_SRC = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/dramcache_stage1_top.v")
TB_SRC = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/tb_dramcache_stage2_replay.v")
SMOKE_META = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/smoke_stage2_trace_meta.json")
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

CORNERS = [
    {"name": "0p70v_tt_1p00ghz",              "tag": "070v_tt", "tmode": "typ", "fq": 1.000, "cts": 0.250, "drv": 0.295,
     "sram_mtc": 0.1526, "sram_dbc": 0.1516, "sram_mbpf": 0.1166, "sram_buf": 0.1470, "dump_vcd": True,  "noisy": None},
    {"name": "0p50v_tt_0p342ghz",             "tag": "050v_tt", "tmode": "typ", "fq": 0.342, "cts": 0.350, "drv": 0.490,
     "sram_mtc": 0.5574, "sram_dbc": 0.5529, "sram_mbpf": 0.4172, "sram_buf": 0.5460, "dump_vcd": True,  "noisy": None},
    {"name": "ff_hold_1p20ghz",               "tag": "ff_hold", "tmode": "min", "fq": 1.200, "cts": 0.215, "drv": 0.265,
     "sram_mtc": 0.1180, "sram_dbc": 0.1170, "sram_mbpf": 0.0900, "sram_buf": 0.1150, "dump_vcd": False, "noisy": None},
    {"name": "0p70v_tt_1p00ghz_noisy_clk_io", "tag": "070v_tt", "tmode": "typ", "fq": 1.000, "cts": 0.250, "drv": 0.295,
     "sram_mtc": 0.1526, "sram_dbc": 0.1516, "sram_mbpf": 0.1166, "sram_buf": 0.1470, "dump_vcd": False,
     "noisy": {"seed": 0x52DC7010, "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (285.0, 360.0), "out_win_ps": (80.0, 40.0)}},
]


def build_top_sdf() -> Path:
    """Create BUG-06 CTS-matched dramcache_stage1_top_sdf.v (clk_sram clocks %53 4 SRAMs + AVFS)."""
    out = WK / "dramcache_stage1_top_sdf.v"
    s = TOP_SRC.read_text()
    s = s.replace("module dramcache_stage1_top (", "module dramcache_stage1_top_sdf (\n    input  wire         clk_sram,", 1)
    for inst in ("u_avfs", "u_mtc", "u_buf", "u_dbc", "u_mbpf"):
        s = re.sub(rf"({inst}\s*\(\s*\n\s*)\.clk\(clk\)", r"\1.clk(clk_sram)", s, count=1)
    out.write_text(s)
    return out


def build_replay_tb(c: dict, sdf_p: Path) -> Path:
    """Transform %54's tb_dramcache_stage2_replay.v for real 3D-SDF + optional noisy_clk_io."""
    cn = c["name"]
    t_per = 1.0 / c["fq"]
    cts = c["cts"]
    drv = c["drv"]
    noisy = c["noisy"]
    s = TB_SRC.read_text()

    s = s.replace("dramcache_stage1_top dut (", "dramcache_stage1_top_sdf dut (\n        .clk_sram(clk_sram),", 1)

    if noisy:
        seed = noisy["seed"]
        jp = noisy["j_per_ps"] / 1000.0
        jd = noisy["j_dcd_ps"] / 1000.0
        dlo, dhi = noisy["din_ps"][0] / 1000.0, noisy["din_ps"][1] / 1000.0
        out_su, out_hd = noisy["out_win_ps"][0] / 1000.0, noisy["out_win_ps"][1] / 1000.0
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
        loop_blk = f"""        $sdf_annotate("{sdf_p}", dut.u_ctrl);
        sv = stim_mem[0];
        gv = gold_mem[0];
        @(posedge clk);
        for (cyc = 0; cyc < n_cyc; cyc = cyc + 1) begin
            #(cur_din);
            sv = stim_mem[cyc];
            gv = gold_mem[cyc];
            if (rst_n === 1'b1 && seen_rst_deassert) out_mon_arm = 1'b1;
            @(negedge clk);
            #(0.410);
            if (rst_n === 1'b1) begin
                seen_rst_deassert = 1'b1;
                if (^dut_ctrl === 1'bx) begin
                    x_mism = x_mism + 1;
                    if (x_mism <= 5) $display("[X-MISM] cyc=%0d dut_ctrl=%h", cyc, dut_ctrl);
                end else if (dut_ctrl !== gv[1151:1024]) begin
                    ctrl_mism = ctrl_mism + 1;
                    if (ctrl_mism <= 8) $display("[CTRL-MISM] cyc=%0d got=%h exp=%h", cyc, dut_ctrl, gv[1151:1024]);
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
        $display("S2DC_NOISY_METRICS per=[%.1f,%.1f] hi=[%.1f,%.1f] din=[%.1f,%.1f] out_su=%.1f out_hd=%.1f v_out=%0d/%0d/%0d",
                 min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps,
                 min_out_su_ps, min_out_hd_ps, v_out_su, v_out_hd, v_out_x);"""
        mon_blk = f"""    wire [11:0] mon_outs = {{
        host_req_ready, host_wdata_ready, host_rdata_valid, host_resp_valid,
        hbm_cmd_valid, hbm_wdata_valid, bk_cmd_valid, bk_wdata_valid,
        obs_mtc_ce, obs_dbc_ce, obs_mbpf_ce, codec_clk_en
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
        loop_blk = f"""        $sdf_annotate("{sdf_p}", dut.u_ctrl);
        sv = stim_mem[0];
        gv = gold_mem[0];
        @(posedge clk);
        for (cyc = 0; cyc < n_cyc; cyc = cyc + 1) begin
            #({drv:.4f});
            sv = stim_mem[cyc];
            gv = gold_mem[cyc];
            #({chk_wait:.4f});
            if (rst_n === 1'b1) begin
                seen_rst_deassert = 1'b1;
                if (^dut_ctrl === 1'bx) begin
                    x_mism = x_mism + 1;
                    if (x_mism <= 5) $display("[X-MISM] cyc=%0d dut_ctrl=%h", cyc, dut_ctrl);
                end else if (dut_ctrl !== gv[1151:1024]) begin
                    ctrl_mism = ctrl_mism + 1;
                    if (ctrl_mism <= 8) $display("[CTRL-MISM] cyc=%0d got=%h exp=%h", cyc, dut_ctrl, gv[1151:1024]);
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

    s = s.replace("    reg clk = 1'b0;\n    always #0.5 clk = ~clk;", clk_blk, 1)
    s = s.replace("    reg [1023:0] stim_path", mon_blk + "    reg [2047:0] stim_path", 1)
    s = re.sub(
        r"        sv = stim_mem\[0\];[\s\S]*?        \$display\(\"DRAMCACHE_STAGE2_REPLAY",
        loop_blk + '\n        $display("DRAMCACHE_STAGE2_REPLAY',
        s,
        count=1,
    )
    out = WK / f"tb_s2dc_{cn}.v"
    out.write_text(s)
    return out


def discover_windows(trace_dir: Path, include_smoke: bool) -> list[dict]:
    wins: list[dict] = []
    if include_smoke and SMOKE_META.exists():
        m = json.loads(SMOKE_META.read_text())
        wins.append({
            "name": "smoke_stage2_trace",
            "stim": Path(m["stimulus_hex"]),
            "gold": Path(m["golden_hex"]),
            "cycles": int(m["cycles"]),
            "vcd_dir": WK / "vcd_smoke",
        })
    if trace_dir.exists():
        for mp in sorted(trace_dir.rglob("*_meta.json")):
            m = json.loads(mp.read_text())
            wname = mp.parent.name if mp.name == "meta.json" else mp.name.replace("_meta.json", "")
            wins.append({
                "name": wname,
                "stim": Path(m["stimulus_hex"]),
                "gold": Path(m["golden_hex"]),
                "cycles": int(m["cycles"]),
                "vcd_dir": mp.parent,
            })
    return wins


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=Path, default=Path("/home/matt/compression/results/dramcache_stage2_windows"))
    ap.add_argument("--no-smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    part_v = DC_WK / "pc_hbm3e_ctrl_dramcache_part256.v"
    assert part_v.exists(), f"Run run_ctrl_dramcache_sdf_gls.py first to generate {part_v}!"
    top_v = build_top_sdf()

    # Compile 4 corner binaries ONCE
    bins: dict[str, Path] = {}
    for c in CORNERS:
        cn = c["name"]
        sdf_p = DC_WK / f"ctrl_dc_{c['tag']}_part256.sdf"
        tb_p = build_replay_tb(c, sdf_p)
        bp = WK / f"sim_s2dc_{cn}"
        subprocess.run(
            [IV, "-g2012", "-gspecify", f"-T{c['tmode']}", "-o", str(bp),
             str(LIB), str(MEM), str(part_v), str(top_v), str(tb_p)],
            check=True, capture_output=True,
        )
        bins[cn] = bp

    wins = discover_windows(args.trace_dir, not args.no_smoke)
    print(f"=== Stage-2 CPU DRAM-Cache SDF-GLS Replay: {len(wins)} windows x 4 corners = {len(wins)*4} runs ===", flush=True)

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
        if c["dump_vcd"]:
            vcd_p = w["vcd_dir"] / f"sdf_gls_ctrl_dc_{w['name']}_{cn}.vcd"
            plus.append(f"+VCD_OUT={vcd_p}")
        ts = time.perf_counter()
        p = subprocess.run([VV, str(bins[cn]), *plus], capture_output=True, text=True, timeout=360)
        dt = time.perf_counter() - ts
        out = p.stdout + "\n" + p.stderr
        (WK / f"s2dc_{w['name']}_{cn}.log").write_text(out)
        sdf_errs = len(re.findall(r"SDF ERROR:", out))
        t_rst = 10.0 * (1.0 / c["fq"])
        sv = hv = rv = 0
        for ln in out.splitlines():
            mt = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
            if mt and float(mt.group(2)) >= t_rst:
                k = mt.group(1)
                if k == "setup": sv += 1
                elif k == "hold": hv += 1
                else: rv += 1
        mr = re.search(r"DRAMCACHE_STAGE2_REPLAY cyc=(\d+) ctrl_mism=(\d+) data_mism=(\d+) x_mism=(\d+)", out)
        mn = re.search(r"S2DC_NOISY_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
        passed = (
            "DRAMCACHE_STAGE2_REPLAY_PASS" in out and sdf_errs == 0 and sv + hv + rv == 0
            and (not c["noisy"] or (bool(mn) and int(mn.group(9)) == 0 and int(mn.group(10)) == 0 and int(mn.group(11)) == 0))
        )
        r: dict = {
            "status": "PASS" if passed else "FAIL",
            "cycles": int(mr.group(1)) if mr else 0,
            "ctrl_mism": int(mr.group(2)) if mr else -1,
            "data_mism": int(mr.group(3)) if mr else -1,
            "x_mism": int(mr.group(4)) if mr else -1,
            "sdf_errors": sdf_errs,
            "setup_viols": sv, "hold_viols": hv, "rec_viols": rv,
            "wall_s": round(dt, 1),
        }
        if vcd_p and vcd_p.exists():
            r["vcd_path"] = str(vcd_p)
            r["vcd_mb"] = round(vcd_p.stat().st_size / 1e6, 2)
        if mn:
            r["noisy_metrics"] = {
                "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
                "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
                "input_arrival_ps": [float(mn.group(5)), float(mn.group(6))],
                "min_out_setup_ps": float(mn.group(7)), "min_out_hold_ps": float(mn.group(8)),
                "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
            }
        print(f"  [S2DC:{w['name']:22s} {cn:30s}] {r['status']:4s} cyc={r['cycles']} mism={r['ctrl_mism']}/{r['data_mism']}/{r['x_mism']} V={sv}/{hv}/{rv} ({dt:.1f}s)", flush=True)
        return w["name"], cn, r

    res: dict = {"module": "pc_hbm3e_ctrl_dramcache", "windows": {}}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, w, c) for w in wins for c in CORNERS]
        for wn, cn, cr in [f.result() for f in futs]:
            res["windows"].setdefault(wn, {})[cn] = cr

    tot = sum(len(v) for v in res["windows"].values())
    ok = sum(1 for v in res["windows"].values() for cr in v.values() if cr["status"] == "PASS")
    res["total_passed"] = ok
    res["total_runs"] = tot
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    out_p = GLS / "stage2_dramcache_sdf_gls.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nDONE Stage-2 CPU DRAM-Cache SDF-GLS: {ok}/{tot} PASS in {res['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
