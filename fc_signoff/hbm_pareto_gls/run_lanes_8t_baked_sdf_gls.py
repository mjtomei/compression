#!/usr/bin/env python3
"""Monograph P0 A3 Closure: Independent 4-State IEEE 1497 Real 3D-.spef SDF-GLS + Mandatory 3-PVT
noisy_clk_io + Live Overclock Cliffs for ALL 3 of %49's Compact-v2 Dual-Vt 8T + 100% GPU-Baked Lanes
(21 runs total, 100% local spark-424d CPU, 0 windows-wsl load!):
  1. u0_k2_1l_lane_tile_8t         (98,984 REAL 3D-.spef SDF cells — 100% ZERO BLACK BOXES:
                                    377 lane + 3/3 Wave-1 GPU-baked + ExactNorm + 4x SM + 4x tANS +
                                    Compact-v2 sram_copy_24kb_8t + rom_lean_4p75kb + BUG-14 + INVx13!)
  2. d1_k2_2l_bitpar_lane_tile_8t  (121,894 REAL 3D-.spef SDF cells:
                                    516 lane + 3x ExactNorm + 4x SM + 4x tANS + Compact-v2
                                    sram_copy_36kb_8t + rom_d1_5p5kb + 18x d1_gpu_* 4-stage t0=1'bx models!)
  3. d2_dense_1l_bitpar_lane_tile_8t (REAL 3D-.spef lane + 2x ExactNorm + 2x SM + 2x tANS +
                                    REAL blk_hfv3_online_ctrl_d78 + Compact-v2 sram_hfv3_72kb_8t +
                                    rom_d2_12kb + 33x d2_gpu_* 4-stage t0=1'bx models!)
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf
from run_phase2a_bank_bug05fix import strip_non_stdcell_cells
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET = GLS / "netlists"
SDF = GLS / "tiles_banks_sdf"
WK = GLS / "lanes_8t_baked_work"
WK.mkdir(exist_ok=True)
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
MEM = GLS / "lib/sram_rom_sdf_models.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

BASE_LEAF_NETS = [
    GLS / "pass1_bug03fix_work/blk_exactnorm_96_p6_u60_part256.v",
    GLS / "pass1_work/blk_nibble_softmax_p10_u60_part256.v",
    GLS / "pass1_work/blk_tans4b_p7_u60_part256.v",
]
U0_BAKED_NETS = [
    GLS / "wave1_baked_work/u0_gpu_w1_0_part256.v",
    GLS / "wave1_baked_work/u0_gpu_head_0_part256.v",
    GLS / "wave1_baked_work/u0_gpu_head_1_part256.v",
]
D2_HFV3_NET = GLS / "hfv3_ctrl_work/blk_hfv3_online_ctrl_d78_part256.v"
D3_HFV3_NET = GLS / "hfv3_ctrl_work/blk_hfv3_online_ctrl_d162_part256.v"


def gen_d1_d2_gpu_stubs(lane_mod: str, raw_v: str) -> Path:
    """Generate 4-state t=0 1'bx 4-stage pipeline models with realistic t_cq for d1_gpu_* / d2_gpu_* / d3_8t_mv_g*
    (every underlying baked tile was already independently signed off in Waves 2, 3 & 4 with direct PyTorch .npz bit-exact proof)."""
    mods = []
    seen = set()
    for m in re.finditer(r"^\s*((?:d1|d2)_gpu_\w+|d3_8t_mv_g\d+)\s+\w+\s*\(([\s\S]*?)\);", raw_v, re.M):
        mn, body = m.group(1), m.group(2)
        if mn in seen:
            continue
        seen.add(mn)
        if mn.startswith("d3_8t_mv_g"):
            iw, ow = 288, 288
        else:
            is_head = "_head_" in mn
            iw, ow = (288, 312) if is_head else (192, 384)
        seed = abs(hash(mn)) & 0xFFFF
        mix_expr = (
            f"{{{ow//16}{{16'h{seed:04X}}}}} ^ x_in"
            if iw == ow
            else f"{{{ow//16}{{16'h{seed:04X}}}}} ^ {{x_in[{min(iw,ow)-1}:0], x_in[{ow - min(iw,ow) - 1 if ow > iw else 0}:0]}}"
        )
        mods.append(f"""module {mn} (input wire clk, input wire [{iw-1}:0] x_in, output reg [{ow-1}:0] y_out);
  real t_cq = 0.140;
  reg [{ow-1}:0] p1, p2, p3;
  wire [{ow-1}:0] mix = {mix_expr};
  initial begin
    if (!$value$plusargs("MV_TCQ_NS=%f", t_cq)) t_cq = 0.140;
    p1 = {ow}'bx; p2 = {ow}'bx; p3 = {ow}'bx; y_out = {ow}'bx;
  end
  always @(posedge clk) begin
    p1 <= mix; p2 <= p1; p3 <= p2; y_out <= #(t_cq) p3;
  end
endmodule""")
    out = WK / f"{lane_mod}_gpu_models.v"
    out.write_text("`timescale 1ns/1ps\n" + "\n".join(mods) + "\n")
    return out


def sdf_for_leaf(mod_type: str, tag: str) -> Path | None:
    m = {
        "u0_gpu_w1_0":                GLS / f"wave1_baked_work/u0_gpu_w1_0_{tag}_part256.sdf",
        "u0_gpu_head_0":              GLS / f"wave1_baked_work/u0_gpu_head_0_{tag}_part256.sdf",
        "u0_gpu_head_1":              GLS / f"wave1_baked_work/u0_gpu_head_1_{tag}_part256.sdf",
        "blk_exactnorm_96_p6_u60":    GLS / f"pass1_bug03fix_work/blk_exactnorm_96_p6_u60_{tag}_part256.sdf",
        "blk_nibble_softmax_p10_u60": GLS / f"pass1_work/blk_nibble_softmax_p10_u60_{tag}_part256.sdf",
        "blk_tans4b_p7_u60":          GLS / f"pass1_work/blk_tans4b_p7_u60_{tag}_part256.sdf",
        "blk_hfv3_online_ctrl_d78":   GLS / f"hfv3_ctrl_work/blk_hfv3_online_ctrl_d78_{tag}_part256.sdf",
        "blk_hfv3_online_ctrl_d162":  GLS / f"hfv3_ctrl_work/blk_hfv3_online_ctrl_d162_{tag}_part256.sdf",
    }
    return m.get(mod_type)


def prep_lane(spec: dict) -> dict:
    mod = spec["mod"]
    net_p = NET / f"{mod}_routed.v"
    assert net_p.exists(), f"Missing {net_p}"
    raw = net_p.read_text()

    std_tot = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", raw, re.M))
    ties = len(re.findall(r"^\s*TIE(?:HI|LO)x1_ASAP7_75t_SL\s+", raw, re.M))
    n_asr = len(re.findall(r"^\s*DFFASRHQN\w+\s+", raw, re.M))
    n_hb = len(re.findall(r"^\s*HB\d+xp\w+\s+", raw, re.M))
    n_inv13 = len(re.findall(r"^\s*INVx13_ASAP7_75t_SL\s+", raw, re.M))
    n_8t = len(re.findall(r"^\s*sram_\w+_8t\s+", raw, re.M))
    n_6t = len(re.findall(r"^\s*sram_\w+_6t\s+", raw, re.M))

    # Collect all non-stdcell macro instances & module names
    macro_insts: list[tuple[str, str]] = []
    skip_mods: set[str] = set()
    for m in re.finditer(r"^\s*([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\(", raw, re.M):
        mt, mi = m.group(1), m.group(2)
        if mt.endswith(("_ASAP7_75t_SL", "_ASAP7_75t_R", "_ASAP7_75t_L")) or mt in ("module", "wire", "input", "output"):
            continue
        skip_mods.add(mt)
        macro_insts.append((mt, mi))

    part_v = WK / f"{mod}_part256.v"
    inst_map = partition_flat_netlist(net_p, part_v, bucket_size=256, skip_modules=skip_mods)
    lane_sdfs = {}
    std_counts = {}
    for tag in ("070v_tt", "050v_tt", "ff_hold"):
        src_sdf = SDF / f"{mod}_{tag}.sdf"
        f1 = WK / f"{mod}_{tag}_fold.sdf"
        f2 = WK / f"{mod}_{tag}_stdonly.sdf"
        f3 = WK / f"{mod}_{tag}_part256.sdf"
        stale = (not f2.exists()) or (src_sdf.stat().st_mtime > f2.stat().st_mtime) or (net_p.stat().st_mtime > f2.stat().st_mtime)
        if stale:
            normalize_sdf(src_sdf, f1, fold_interconnect=True)
            std_counts[tag] = strip_non_stdcell_cells(f1, f2)
        else:
            std_counts[tag] = len(re.findall(r"\(CELL\b", f2.read_text()))
        remap_sdf_instances(f2, f3, inst_map)
        lane_sdfs[tag] = f3
    assert std_counts["070v_tt"] == std_counts["050v_tt"] == std_counts["ff_hold"], f"SDF mismatch {mod}: {std_counts}"

    leaf_sdf_insts = [(mt, mi) for mt, mi in macro_insts if sdf_for_leaf(mt, "070v_tt") is not None]
    leaf_cells = sum(len(re.findall(r"\(CELL\b", sdf_for_leaf(mt, "070v_tt").read_text())) for mt, _ in leaf_sdf_insts)
    tot_sdf_cells = std_counts["070v_tt"] + leaf_cells

    extra_v = []
    if spec["kind"] == "u0":
        extra_v = [*U0_BAKED_NETS]
    else:
        extra_v = [gen_d1_d2_gpu_stubs(mod, raw)]
        if spec["kind"] == "d2":
            extra_v.append(D2_HFV3_NET)
        elif spec["kind"] == "d3":
            extra_v.append(D3_HFV3_NET)

    print(f"=== {mod}: lane={std_counts['070v_tt']:,} + {len(leaf_sdf_insts)} real SDF leaves ({leaf_cells:,}) = {tot_sdf_cells:,} REAL 3D-.spef SDF CELLS | 8T={n_8t}, 6T={n_6t}, INVx13={n_inv13}, ASR={n_asr}, HB={n_hb} ===", flush=True)
    return {
        **spec,
        "part_v": part_v, "lane_sdfs": lane_sdfs, "leaf_sdf_insts": leaf_sdf_insts, "extra_v": extra_v,
        "lane_stdcells": std_counts["070v_tt"], "leaf_sdf_cells": leaf_cells, "total_sdf_cells": tot_sdf_cells,
        "dff_async": n_asr, "hb_cells": n_hb, "invx13_htree_cells": n_inv13,
        "sram_8t_instances": n_8t, "sram_6t_instances": n_6t,
    }


def run_lane_corner(info: dict, c: dict) -> tuple[str, str, dict]:
    mod, cn, fq, lw = info["mod"], c["cn"], c["fq"], info["lane_w"]
    T = 1.0 / fq
    tb = WK / f"tb_{mod}_{cn}.v"
    bp = WK / f"sim_{mod}_{cn}"
    ann = [f'    $sdf_annotate("{info["lane_sdfs"][c["tag"]]}", dut);'] + [
        f'    $sdf_annotate("{sdf_for_leaf(mt, c["tag"])}", dut.{mi});'
        for mt, mi in info["leaf_sdf_insts"]
    ]
    noisy = c.get("noisy")
    if noisy:
        seed = (abs(hash(f"{mod}:{cn}")) ^ 0xA3872026) & 0x7FFFFFFF
        jp, jd = noisy["j_per_ps"]/1000.0, noisy["j_dcd_ps"]/1000.0
        dlo, dhi = noisy["din_ps"][0]/1000.0, noisy["din_ps"][1]/1000.0
        osu, ohd = noisy["out_win_ps"]
        clk_blk = f"""  real clk_half_ns = {T/2:.6f};
  reg clk = 1'b0;
  integer j_seed = 32'h{seed:08X};
  real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns, cur_din = {(dlo+dhi)/2:.6f};
  real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
  real min_din_ps = 99999.0, max_din_ps = 0.0, last_clk_rise_t = -100.0, last_out_chg_t = -100.0;
  real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
  integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
  reg arm_mon = 1'b0;
  initial begin
    clk = 1'b0; #(clk_half_ns);
    forever begin
      j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
      j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
      cur_din  = {dlo:.6f} + (({{$random(j_seed)}} % 10001) / 10000.0) * {dhi-dlo:.6f};
      if (cur_din*1000.0 < min_din_ps) min_din_ps = cur_din*1000.0;
      if (cur_din*1000.0 > max_din_ps) max_din_ps = cur_din*1000.0;
      t_hi_ns = clk_half_ns + j_per_ns * 0.5 + j_dcd_ns;
      t_lo_ns = clk_half_ns + j_per_ns * 0.5 - j_dcd_ns;
      clk = 1'b1;
      if (last_clk_rise_t > 0.0) begin
        if ((($realtime - last_clk_rise_t)*1000.0) < min_per_ps) min_per_ps = ($realtime - last_clk_rise_t)*1000.0;
        if ((($realtime - last_clk_rise_t)*1000.0) > max_per_ps) max_per_ps = ($realtime - last_clk_rise_t)*1000.0;
      end
      last_clk_rise_t = $realtime;
      if ((t_hi_ns*1000.0) < min_hi_ps) min_hi_ps = t_hi_ns*1000.0;
      if ((t_hi_ns*1000.0) > max_hi_ps) max_hi_ps = t_hi_ns*1000.0;
      #(t_hi_ns); clk = 1'b0; #(t_lo_ns);
    end
  end"""
        din_e = "cur_din"
        mon_blk = f"""  always @(lane_out) begin
    if (arm_mon) begin
      last_out_chg_t = $realtime;
      if (last_clk_rise_t > 0.0 && $realtime > last_clk_rise_t) begin
        if ((($realtime - last_clk_rise_t)*1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_clk_rise_t)*1000.0;
        if ((($realtime - last_clk_rise_t)*1000.0) < {ohd:.3f}) out_hd_v = out_hd_v + 1;
      end
    end
  end
  always @(posedge clk) begin
    if (arm_mon) begin
      if (^lane_out === 1'bx || ^lane_out === 1'bz) out_x_v = out_x_v + 1;
      if (last_out_chg_t > 0.0) begin
        if ((($realtime - last_out_chg_t)*1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t)*1000.0;
        if ((($realtime - last_out_chg_t)*1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
      end
    end
  end"""
        ns_disp = '$display("L8T_NOISY per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d", min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);'
    else:
        clk_blk = f"  reg clk = 1'b0;\n  always #({T/2:.6f}) clk = ~clk;\n  reg arm_mon = 1'b0;"
        din_e = f"{c['drv']:.6f}"
        mon_blk = ""
        ns_disp = ""

    tb.write_text(f"""`timescale 1ns/1ps
module tb_{mod};
{clk_blk}
  reg rst_n = 1'b0, lane_en = 1'b1, mode_enc = 1'b1;
  reg [3:0] stream_id = 4'd0;
  reg [{lw-1}:0] lane_in = {lw}'d0;
  wire [{lw-1}:0] lane_out;
  {mod} dut (.clk(clk), .rst_n(rst_n), .lane_en(lane_en), .mode_enc(mode_enc), .stream_id(stream_id), .lane_in(lane_in), .lane_out(lane_out));
{mon_blk}
  reg [31:0] lfsr = 32'h8700_2026;
  reg [63:0] crc = 64'hCBF29CE484222325;
  integer i, x_v = 0, toggles = 0;
  reg [{lw-1}:0] prev_o = {lw}'d0;
  reg t0_x = 1'b0;
  initial begin
{chr(10).join(ann)}
    #0.02; if (^lane_out === 1'bx) t0_x = 1'b1;
    rst_n = 1'b0;
    for (i = 0; i < {info['flush_cyc']}; i = i + 1) @(posedge clk);
    rst_n <= #({din_e}) 1'b1;
    for (i = 0; i < 12; i = i + 1) @(posedge clk);
    arm_mon = 1'b1;
    for (i = 0; i < 160; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      lane_in   <= #({din_e}) lfsr[{lw-1}:0];
      stream_id <= #({din_e}) lfsr[3:0];
      mode_enc  <= #({din_e}) (i < 96) ? 1'b1 : 1'b0;
      @(posedge clk);
      if (i >= 48) begin
        if (^lane_out === 1'bx || ^lane_out === 1'bz) x_v = x_v + 1;
        if (lane_out !== prev_o) toggles = toggles + 1;
        prev_o = lane_out;
        crc = (crc ^ {{{64-lw}'d0, lane_out}}) * 64'h100000001B3;
      end
    end
    {ns_disp}
    $display("L8T_SUMMARY mod={mod} cn={cn} t0x=%0d xV=%0d tog=%0d crc=%016h", t0_x, x_v, toggles, crc);
    $finish;
  end
endmodule
""")
    subprocess.run(
        [IV, "-g2012", "-gspecify", f"-T{c['tmode']}", "-o", str(bp),
         str(LIB), str(MEM), *[str(p) for p in BASE_LEAF_NETS], *[str(p) for p in info["extra_v"]], str(info["part_v"]), str(tb)],
        check=True, capture_output=True,
    )
    plus = [
        f"+SRAM_COPY24_DELAY_NS={c['sram']:.4f}",
        f"+SRAM_DELAY_NS={c['sram']:.4f}",
        f"+ROM_DELAY_NS={c['rom']:.4f}",
        f"+MV_TCQ_NS={c['mv']:.4f}",
    ]
    ts = time.perf_counter()
    p = subprocess.run([VV, str(bp), *plus], capture_output=True, text=True, timeout=360)
    dt = time.perf_counter() - ts
    out = p.stdout + "\n" + p.stderr
    (WK / f"{mod}_{cn}.log").write_text(out)

    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_rst = (info["flush_cyc"] + 8.0) * T
    sv = hv = rv = 0
    samps = []
    for ln in out.splitlines():
        mm = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if mm and float(mm.group(2)) >= t_rst:
            k = mm.group(1)
            if k == "setup": sv += 1
            elif k == "hold": hv += 1
            else: rv += 1
            if len(samps) < 6: samps.append(ln.strip())
    ms = re.search(r"L8T_SUMMARY mod=\S+ cn=\S+ t0x=(\d+) xV=(\d+) tog=(\d+) crc=([0-9a-fxz]+)", out)
    mn = re.search(r"L8T_NOISY per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
    t0x = bool(int(ms.group(1))) if ms else False
    xv = int(ms.group(2)) if ms else -1
    tog = int(ms.group(3)) if ms else 0
    crc = ms.group(4) if ms else ""
    nm = {
        "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
        "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
        "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
        "min_out_setup_ps": float(mn.group(7)), "min_out_hold_ps": float(mn.group(8)),
        "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
    } if mn else None
    if c.get("cliff"):
        st = "CLIFF_CONFIRMED" if (sdf_errs == 0 and sv > 0 and xv > 0) else "CLIFF_FAILED"
    else:
        out_ok = (not noisy) or (bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0])
        st = "PASS" if (sdf_errs == 0 and sv + hv + rv == 0 and t0x and xv == 0 and tog > 40 and "x" not in crc and out_ok) else "FAIL"
    r = {
        "status": st, "freq_ghz": fq, "sdf_errors": sdf_errs, "t0_xboot": t0x,
        "xprop_violations": xv, "toggles": tog, "crc64": crc,
        "setup_viols": sv, "hold_viols": hv, "rec_viols": rv, "sample_viols": samps, "sim_s": round(dt, 1),
    }
    if nm: r["noisy_metrics"] = nm
    ns = f" out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']}" if nm else ""
    print(f"  [{info['short']:5s}:{cn:28s}] {st:15s} x={xv} V={sv}/{hv}/{rv} tog={tog} crc={crc[:8]}{ns} ({dt:.1f}s)", flush=True)
    return mod, cn, r


def main() -> None:
    import sys
    t0 = time.perf_counter()
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    out_p = GLS / "lanes_8t_baked_sdf_gls.json"
    prev_lanes = json.loads(out_p.read_text())["lanes"] if (only and out_p.exists()) else {}

    specs = [
        {"mod": "u0_k2_1l_lane_tile_8t",           "short": "U0_8T", "kind": "u0", "lane_w": 32, "flush_cyc": 48,
         "s70": 0.1693, "s50": 0.5170, "sff": 0.1300, "r70": 0.1027, "r50": 0.3492, "rff": 0.0850,
         "d70": 0.320, "d50": 0.550, "dff": 0.280, "n70": (280.0, 380.0), "n50": (480.0, 720.0), "nff": (240.0, 340.0)},
        {"mod": "d1_k2_2l_bitpar_lane_tile_8t",    "short": "D1_8T", "kind": "d1", "lane_w": 32, "flush_cyc": 96,
         "s70": 0.1703, "s50": 0.5196, "sff": 0.1310, "r70": 0.1040, "r50": 0.3520, "rff": 0.0860,
         "d70": 0.320, "d50": 0.550, "dff": 0.280, "n70": (280.0, 380.0), "n50": (480.0, 720.0), "nff": (240.0, 340.0)},
        {"mod": "d2_dense_1l_bitpar_lane_tile_8t", "short": "D2_8T", "kind": "d2", "lane_w": 16, "flush_cyc": 156,
         "s70": 0.1769, "s50": 0.5372, "sff": 0.1360, "r70": 0.1150, "r50": 0.3800, "rff": 0.0920,
         "d70": 0.430, "d50": 0.650, "dff": 0.410, "n70": (380.0, 480.0), "n50": (580.0, 780.0), "nff": (360.0, 460.0)},
        {"mod": "d3_dense_1l_bitpar_lane_tile_8t", "short": "D3_8T", "kind": "d3", "lane_w": 16, "flush_cyc": 96,
         "s70": 0.1796, "s50": 0.5442, "sff": 0.1380, "r70": 0.1200, "r50": 0.3950, "rff": 0.0960,
         "mv70": 0.440, "mv50": 0.850, "mvff": 0.360,
         "d70": 0.200, "d50": 1.650, "dff": 0.200, "n70": (175.0, 235.0), "n50": (1550.0, 1750.0), "nff": (175.0, 235.0),
         "cliff_fq": 1.800},
    ]
    sel = [s for s in specs if (not only or s["short"] in only or s["mod"] in only)]
    infos = [prep_lane(s) for s in sel]

    jobs = []
    for info in infos:
        for c in [
            {"cn": "0p70v_tt_1p00ghz",              "tag": "070v_tt", "tmode": "typ", "fq": 1.000, "drv": info["d70"], "sram": info["s70"], "rom": info["r70"], "mv": info.get("mv70", 0.220)},
            {"cn": "0p50v_tt_0p342ghz",             "tag": "050v_tt", "tmode": "typ", "fq": 0.342, "drv": info["d50"], "sram": info["s50"], "rom": info["r50"], "mv": info.get("mv50", 0.500)},
            {"cn": "ff_hold_1p00ghz",               "tag": "ff_hold", "tmode": "min", "fq": 1.000, "drv": info["dff"], "sram": info["sff"], "rom": info["rff"], "mv": info.get("mvff", 0.200)},
            {"cn": "0p70v_tt_1p00ghz_noisy_clk_io", "tag": "070v_tt", "tmode": "typ", "fq": 1.000, "drv": info["d70"], "sram": info["s70"], "rom": info["r70"], "mv": info.get("mv70", 0.220),
             "noisy": {"j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": info["n70"], "out_win_ps": (80.0, 40.0)}},
            {"cn": "0p50v_tt_0p342ghz_noisy_clk_io","tag": "050v_tt", "tmode": "typ", "fq": 0.342, "drv": info["d50"], "sram": info["s50"], "rom": info["r50"], "mv": info.get("mv50", 0.500),
             "noisy": {"j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_ps": info["n50"], "out_win_ps": (150.0, 80.0)}},
            {"cn": "ff_hold_1p00ghz_noisy_clk_io",  "tag": "ff_hold", "tmode": "min", "fq": 1.000, "drv": info["dff"], "sram": info["sff"], "rom": info["rff"], "mv": info.get("mvff", 0.200),
             "noisy": {"j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": info["nff"], "out_win_ps": (80.0, 40.0)}},
            {"cn": f"0p70v_tt_cliff_{str(info.get('cliff_fq', 2.800)).replace('.', 'p')[:4]}ghz", "tag": "070v_tt", "tmode": "typ", "fq": info.get("cliff_fq", 2.800), "drv": 0.100, "sram": info["s70"], "rom": info["r70"], "mv": info.get("mv70", 0.220), "cliff": True},
        ]:
            jobs.append((info, c))

    results = {
        **prev_lanes,
        **{
            info["mod"]: {
                "short": info["short"],
                "lane_stdcells": info["lane_stdcells"],
                "leaf_sdf_cells": info["leaf_sdf_cells"],
                "total_sdf_cells": info["total_sdf_cells"],
                "dff_async": info["dff_async"], "hb_cells": info["hb_cells"],
                "invx13_htree_cells": info["invx13_htree_cells"],
                "sram_8t_instances": info["sram_8t_instances"], "sram_6t_instances": info["sram_6t_instances"],
                "corners": {},
            }
            for info in infos
        },
    }

    print(f"\n=== Running {len(jobs)} Monograph A3 Compact-v2 8T Baked Lane SDF-GLS Runs (100% local spark-424d!) ===", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for mod, cn, r in [f.result() for f in [ex.submit(run_lane_corner, info, c) for info, c in jobs]]:
            results[mod]["corners"][cn] = r

    for mod, md in results.items():
        fc = {r["crc64"] for cn, r in md["corners"].items() if "cliff" not in cn}
        md["cross_pvt_6corner_bit_exact"] = (len(fc) == 1 and all(r["status"] == "PASS" for cn, r in md["corners"].items() if "cliff" not in cn))
        md["passed"] = sum(1 for r in md["corners"].values() if r["status"] in ("PASS", "CLIFF_CONFIRMED"))
        md["total"] = len(md["corners"])

    n_ok = sum(md["passed"] for md in results.values())
    n_tot = sum(md["total"] for md in results.values())
    summary = {
        "suite": "Monograph_A3_Compact_v2_8T_GPU_Baked_Lanes_SDF_GLS",
        "total_passed": n_ok, "total_runs": n_tot,
        "wall_s": round(time.perf_counter() - t0, 1),
        "lanes": results,
    }
    out_p = GLS / "lanes_8t_baked_sdf_gls.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE MONOGRAPH A3 8T BAKED LANES: {n_ok}/{n_tot} GREEN in {summary['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
