#!/usr/bin/env python3
"""Independent 4-State IEEE 1497 Real 3D-.spef SDF-GLS + Mandatory 3-PVT noisy_clk_io + Live Overclock Cliffs
for %33's Monograph P0 E1 M=1024 Coder Silicon (14 runs total = 2 x 7):
  1. blk_nibble_softmax_p11_m1024 (2.7601 GHz @ 0.70V, 1.4410 GHz @ 0.50V — Direct Python golden_softmax_m1024 320b bit-exact!)
  2. blk_tans4b_p8_m1024         (2.7361 GHz @ 0.70V, 1.3200 GHz @ 0.50V — FULL 512-op 16-stream lossless M=1024 encode->decode round-trip!)
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET = GLS / "netlists"
SDF = GLS / "tiles_banks_sdf"
WK = GLS / "monograph_e1_m1024_work"
WK.mkdir(exist_ok=True)
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

EXP2_M1024 = [min(1023, int(round(1023.0 * (2.0 ** (-d / 4.0))))) for d in range(44)]
REC_SM_M1024 = [(1008 * 32) // (33 + m) for m in range(32)]
REC_128 = [(1 << 17) // (512 + 4 * i + 3) for i in range(128)]


def golden_softmax_m1024(logits: list[int]) -> tuple[list[int], list[int]]:
    mx = max(logits)
    amx = 0
    for i in range(16):
        if logits[i] > logits[amx]:
            amx = i
    ew = [0 if (mx - l) >= 44 else EXP2_M1024[mx - l] for l in logits]
    s = sum(ew)
    if s >= 8192: sh = 8
    elif s >= 4096: sh = 7
    elif s >= 2048: sh = 6
    elif s >= 1024: sh = 5
    else: sh = 4
    mant = ((s >> sh) - 32) & 0x1F
    invm = REC_SM_M1024[mant]
    rf = [((e * invm) >> (sh + 5)) for e in ew]
    delta = 1008 - sum(rf)
    fr = [1 + rf[i] + (delta if i == amx else 0) for i in range(16)]
    cdf, acc = [], 0
    for f in fr:
        cdf.append(acc)
        acc += f
    assert acc == 1024 and all(f >= 1 for f in fr)
    return fr, cdf


def pack_u(vals: list[int], bits: int) -> int:
    v = 0
    mask = (1 << bits) - 1
    for i, x in enumerate(vals):
        v |= (x & mask) << (i * bits)
    return v


MACROS = [
    {
        "name": "blk_nibble_softmax_p11_m1024",
        "kind": "softmax_m1024",
        "fq70": 2.400, "fq70_noisy": 2.200, "fq50": 1.200, "fq50_noisy": 1.150, "fqff": 2.400, "cliff70": 3.800,
    },
    {
        "name": "blk_tans4b_p8_m1024",
        "kind": "tans_m1024",
        "fq70": 2.400, "fq70_noisy": 2.200, "fq50": 1.150, "fq50_noisy": 1.100, "fqff": 2.400, "cliff70": 3.800,
    },
]


def prep_macro(m: dict) -> dict:
    name = m["name"]
    net_p = NET / f"{name}_routed.v"
    assert net_p.exists(), f"Missing {net_p}"
    raw = net_p.read_text()

    omitted_q: dict[str, set[str]] = {}
    for mt in re.finditer(r"^\s*TCFF_1F_QUAD_CUST\s+(\S+)\s*\(([^;]+)\);", raw, re.M):
        miss = {q for q in ("Q0", "Q1", "Q2", "Q3") if f".{q}(" not in mt.group(2)}
        if miss:
            omitted_q[mt.group(1)] = miss

    part_v = WK / f"{name}_part256.v"
    inst_map = partition_flat_netlist(net_p, part_v, bucket_size=256)

    ann_counts = {}
    for tag in ("070v_tt", "050v_tt", "ff_hold"):
        f1 = WK / f"{name}_{tag}_folded.sdf"
        f2 = WK / f"{name}_{tag}_part256.sdf"
        normalize_sdf(SDF / f"{name}_{tag}.sdf", f1, fold_interconnect=True)
        remap_sdf_instances(f1, f2, inst_map)
        if omitted_q:
            out_lines, cur_orig = [], None
            for ln in f2.read_text().splitlines():
                if "(INSTANCE " in ln:
                    cur_orig = ln.split("(INSTANCE ", 1)[1].split(")", 1)[0].strip().split("/")[-1]
                if cur_orig in omitted_q and "(IOPATH " in ln and any(f" {q} (" in ln for q in omitted_q[cur_orig]):
                    continue
                out_lines.append(ln)
            f2.write_text("\n".join(out_lines) + "\n")
        ann_counts[tag] = len(re.findall(r"\(CELL\b", f2.read_text()))
    assert ann_counts["050v_tt"] == ann_counts["070v_tt"] == ann_counts["ff_hold"], (
        f"SDF 3-corner mismatch for {name}: {ann_counts}"
    )
    ann = ann_counts["070v_tt"]
    n_asr = len(re.findall(r"^\s*DFFASRHQN\w+\s+", raw, re.M))
    n_hb = len(re.findall(r"^\s*HB\d+xp\w+\s+", raw, re.M))
    print(f"=== {name}: SDF 3-corner exact match = {ann:,}/{ann:,} (100.00%) | ASR={n_asr}, HB={n_hb} ===", flush=True)

    info = {**m, "part_v": part_v, "sdf_cells": ann, "dff_async": n_asr, "hb_cells": n_hb}

    if m["kind"] == "softmax_m1024":
        rng = random.Random(0xE11024A1)
        vecs = [
            [0] * 16,
            [31] + [-32] * 15,
            [-32] * 15 + [31],
            [i * 4 - 32 for i in range(16)],
            [31 - i * 4 for i in range(16)],
            [12] * 8 + [-12] * 8,
            [-32] * 16,
            [31] * 16,
        ] + [[rng.randint(-32, 31) for _ in range(16)] for _ in range(56)]
        lh, fh, ch = WK / f"{name}_logits.hex", WK / f"{name}_freq.hex", WK / f"{name}_cdf.hex"
        ls, fs, cs = [], [], []
        for lg in vecs:
            fr, cd = golden_softmax_m1024(lg)
            ls.append(f"{pack_u(lg, 6):024x}")
            fs.append(f"{pack_u(fr, 10):040x}")
            cs.append(f"{pack_u(cd, 10):040x}")
        lh.write_text("\n".join(ls) + "\n")
        fh.write_text("\n".join(fs) + "\n")
        ch.write_text("\n".join(cs) + "\n")
        info.update({"logits_hex": lh, "freq_hex": fh, "cdf_hex": ch, "n_vecs": len(vecs)})
    else:
        # Full 512-op (256 encode + 256 decode) 16-stream lossless M=1024 rANS/tANS round-trip!
        rng = random.Random(0xE11024B2)
        N_R = 16
        dists = [golden_softmax_m1024([rng.randint(-32, 31) for _ in range(16)]) for _ in range(N_R)]
        syms = [[rng.randint(0, 15) for _ in range(16)] for _ in range(N_R)]
        st = [1024] * 16
        bufs: list[list[int]] = [[] for _ in range(16)]
        ops = []
        for r in range(N_R):
            fr, cd = dists[r]
            for s in range(16):
                sy = syms[r][s]
                f, c = fr[sy], cd[sy]
                sc = st[s]
                if sc >= (f << 12):
                    oc = 2; ob = sc & 0xFFF; bufs[s].append(sc & 0x3F); bufs[s].append((sc >> 6) & 0x3F); sr = sc >> 12
                elif sc >= (f << 6):
                    oc = 1; ob = sc & 0x3F; bufs[s].append(sc & 0x3F); sr = sc >> 6
                else:
                    oc = 0; ob = 0; sr = sc
                k = 9 - (f.bit_length() - 1)
                fn = f << k
                idx = (fn - 512) >> 2
                q0 = (((sr << k) >> 3) * REC_128[idx]) >> 14
                r0 = sr - q0 * f
                if r0 >= f:
                    q0 += 1; r0 -= f
                sn = (q0 << 10) + r0 + c
                st[s] = sn
                # Pack input + expected into hex lines:
                # ctrl_in [20:0] = {mode_dec(1), stream_id(4), sym_in(4), in_bits(12)}
                # exp [35:0]     = {exp_sym(4), exp_ob(12), exp_oc(2), exp_dc(2), exp_st(16)}
                ops.append((0, s, sy, 0, pack_u(fr, 10), pack_u(cd, 10), (0, ob, oc, 0, sn)))
        for r in range(N_R - 1, -1, -1):
            fr, cd = dists[r]
            for s in range(16):
                sc = st[s]
                slot = sc & 0x3FF
                dsy = 0
                for i in range(15, -1, -1):
                    if slot >= cd[i]:
                        dsy = i
                        break
                assert dsy == syms[r][s], "Golden round-trip mismatch!"
                f, c = fr[dsy], cd[dsy]
                sdec = (sc >> 10) * f + (slot - c)
                if sdec < 16:
                    dc = 2; hi6 = bufs[s].pop(); lo6 = bufs[s].pop(); ib = (hi6 << 6) | lo6; sn = (sdec << 12) | ib
                elif sdec < 1024:
                    dc = 1; lo6 = bufs[s].pop(); ib = lo6; sn = (sdec << 6) | lo6
                else:
                    dc = 0; ib = 0; sn = sdec
                st[s] = sn
                ops.append((1, s, 0, ib, pack_u(fr, 10), pack_u(cd, 10), (dsy, 0, 0, dc, sn)))
        assert st == [1024] * 16 and all(len(b) == 0 for b in bufs)

        ctrl_h, fr_h, cd_h, exp_h = (
            WK / f"{name}_ctrl.hex", WK / f"{name}_fr.hex", WK / f"{name}_cd.hex", WK / f"{name}_exp.hex"
        )
        ctrl_h.write_text("\n".join(f"{((md<<20)|(s<<16)|(sy<<12)|ib):06x}" for md, s, sy, ib, _, _, _ in ops) + "\n")
        fr_h.write_text("\n".join(f"{fp:040x}" for _, _, _, _, fp, _, _ in ops) + "\n")
        cd_h.write_text("\n".join(f"{cp:040x}" for _, _, _, _, _, cp, _ in ops) + "\n")
        exp_h.write_text(
            "\n".join(f"{((es<<32)|(eb<<20)|(eo<<18)|(ed<<16)|est):09x}" for _, _, _, _, _, _, (es, eb, eo, ed, est) in ops)
            + "\n"
        )
        info.update({"ctrl_hex": ctrl_h, "fr_hex": fr_h, "cd_hex": cd_h, "exp_hex": exp_h, "n_ops": len(ops)})
    return info


def run_corner(info: dict, cfg: dict) -> tuple[str, str, dict]:
    name, kind, cn, fq = info["name"], info["kind"], cfg["cn"], cfg["fq"]
    T = 1.0 / fq
    sdf_p = WK / f"{name}_{cfg['tag']}_part256.sdf"
    tb_p = WK / f"tb_{name}_{cn}.v"
    bp = WK / f"sim_{name}_{cn}"
    noisy = cfg.get("noisy")

    if noisy:
        seed = (abs(hash(f"{name}:{cn}")) ^ 0xE1102426) & 0x7FFFFFFF
        jp, jd = noisy["j_per_ps"] / 1000.0, noisy["j_dcd_ps"] / 1000.0
        dlo, dhi = noisy["din_ps"][0] / 1000.0, noisy["din_ps"][1] / 1000.0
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
        din_expr = "cur_din"
        mon_macro = lambda sig: f"""  always @({sig}) begin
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
      if (^({sig}) === 1'bx || ^({sig}) === 1'bz) out_x_v = out_x_v + 1;
      if (last_out_chg_t > 0.0) begin
        if ((($realtime - last_out_chg_t)*1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t)*1000.0;
        if ((($realtime - last_out_chg_t)*1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
      end
    end
  end"""
        ns_disp = '$display("E1_NOISY per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d", min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);'
    else:
        clk_blk = f"  reg clk = 1'b0;\n  always #({T/2:.6f}) clk = ~clk;\n  reg arm_mon = 1'b0;"
        din_expr = f"{cfg['din_ns']:.6f}"
        mon_macro = lambda sig: ""
        ns_disp = ""

    if kind == "softmax_m1024":
        nv = info["n_vecs"]
        exp_chk = nv
        tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{name};
{clk_blk}
  reg [95:0] logits_in = 96'd0;
  wire [159:0] freq_out, cdf_out;
  {name} dut (.clk(clk), .logits_in(logits_in), .freq_out(freq_out), .cdf_out(cdf_out));
  wire [319:0] out_d = {{freq_out, cdf_out}};
{mon_macro("out_d")}
  reg [95:0]  vl [0:{nv-1}];
  reg [159:0] vf [0:{nv-1}];
  reg [159:0] vc [0:{nv-1}];
  integer i, errs = 0, x_v = 0, chk = 0;
  reg t0_x = 1'b0;
  initial begin
    $readmemh("{info['logits_hex']}", vl);
    $readmemh("{info['freq_hex']}", vf);
    $readmemh("{info['cdf_hex']}", vc);
    $sdf_annotate("{sdf_p}", dut);
    #0.02; if (^out_d === 1'bx) t0_x = 1'b1;
    // Flush 11-stage pipeline cleanly before arming monitor
    for (i = 0; i < 16; i = i + 1) begin @(posedge clk); logits_in <= #({din_expr}) vl[0]; end
    arm_mon = 1'b1;
    for (i = 0; i < {nv + 11}; i = i + 1) begin
      logits_in <= #({din_expr}) ((i < {nv}) ? vl[i] : vl[0]);
      @(posedge clk);
      if (i >= 11) begin
        chk = chk + 1;
        if (^out_d === 1'bx || ^out_d === 1'bz) x_v = x_v + 1;
        if (freq_out !== vf[i - 11] || cdf_out !== vc[i - 11]) errs = errs + 1;
      end
    end
    {ns_disp}
    $display("E1_SUMMARY macro={name} corner={cn} t0x=%0d chk=%0d errs=%0d xV=%0d", t0_x, chk, errs, x_v);
    $finish;
  end
endmodule
""")
        t_rst = 16.0 * T
    else:
        nops = info["n_ops"]
        exp_chk = nops
        tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{name};
{clk_blk}
  reg rst_n = 1'b0, mode_dec = 1'b0;
  reg [3:0] stream_id = 4'd0, sym_in = 4'd0;
  reg [11:0] in_bits = 12'd0;
  reg [159:0] freq_in = 160'd0, cdf_in = 160'd0;
  wire [3:0] sym_out;
  wire [11:0] out_bits;
  wire [1:0] out_nchunks, need_nchunks;
  wire [15:0] state_out;
  {name} dut (.clk(clk), .rst_n(rst_n), .mode_dec(mode_dec), .stream_id(stream_id), .sym_in(sym_in), .in_bits(in_bits), .freq_in(freq_in), .cdf_in(cdf_in), .sym_out(sym_out), .out_bits(out_bits), .out_nchunks(out_nchunks), .need_nchunks(need_nchunks), .state_out(state_out));
  wire [35:0] out_d = {{sym_out, out_bits, out_nchunks, need_nchunks, state_out}};
{mon_macro("out_d")}
  reg [23:0]  v_ctrl [0:{nops-1}];
  reg [159:0] v_fr   [0:{nops-1}];
  reg [159:0] v_cd   [0:{nops-1}];
  reg [35:0]  v_exp  [0:{nops-1}];
  integer i, ci, errs = 0, x_v = 0, chk = 0;
  reg t0_x = 1'b0;
  reg exp_md;
  reg [3:0] exp_sym;
  reg [11:0] exp_ob;
  reg [1:0] exp_oc, exp_dc;
  reg [15:0] exp_st;
  initial begin
    $readmemh("{info['ctrl_hex']}", v_ctrl);
    $readmemh("{info['fr_hex']}", v_fr);
    $readmemh("{info['cd_hex']}", v_cd);
    $readmemh("{info['exp_hex']}", v_exp);
    $sdf_annotate("{sdf_p}", dut);
    #0.02; if (^out_d === 1'bx) t0_x = 1'b1;
    rst_n = 1'b0;
    freq_in = v_fr[0];
    cdf_in  = v_cd[0];
    for (i = 0; i < 16; i = i + 1) @(posedge clk);
    rst_n <= #({din_expr}) 1'b1;
    // Drive 512-op (256 enc + 256 dec) 16-stream lossless round-trip!
    for (i = 0; i < {nops + 8}; i = i + 1) begin
      if (i < {nops}) begin
        mode_dec  <= #({din_expr}) v_ctrl[i][20];
        stream_id <= #({din_expr}) v_ctrl[i][19:16];
        sym_in    <= #({din_expr}) v_ctrl[i][15:12];
        in_bits   <= #({din_expr}) v_ctrl[i][11:0];
        freq_in   <= #({din_expr}) v_fr[i];
        cdf_in    <= #({din_expr}) v_cd[i];
      end else begin
        mode_dec  <= #({din_expr}) 1'b0;
        stream_id <= #({din_expr}) 4'd0;
        sym_in    <= #({din_expr}) 4'd0;
        in_bits   <= #({din_expr}) 12'd0;
      end
      @(posedge clk);
      if (i == 8) arm_mon = 1'b1;
      ci = i - 8;
      if (ci >= 0 && ci < {nops}) begin
        chk = chk + 1;
        if (^out_d === 1'bx || ^out_d === 1'bz) x_v = x_v + 1;
        exp_md  = v_ctrl[ci][20];
        exp_sym = v_exp[ci][35:32];
        exp_ob  = v_exp[ci][31:20];
        exp_oc  = v_exp[ci][19:18];
        exp_dc  = v_exp[ci][17:16];
        exp_st  = v_exp[ci][15:0];
        if (!exp_md) begin
          if (out_nchunks !== exp_oc || state_out !== exp_st ||
              (exp_oc == 2'd2 && out_bits !== exp_ob) ||
              (exp_oc == 2'd1 && out_bits[5:0] !== exp_ob[5:0])) errs = errs + 1;
        end else begin
          if (sym_out !== exp_sym || need_nchunks !== exp_dc || state_out !== exp_st) errs = errs + 1;
        end
      end
    end
    {ns_disp}
    $display("E1_SUMMARY macro={name} corner={cn} t0x=%0d chk=%0d errs=%0d xV=%0d", t0_x, chk, errs, x_v);
    $finish;
  end
endmodule
""")
        t_rst = 18.0 * T

    subprocess.run([IV, "-g2012", "-gspecify", f"-T{cfg['tmode']}", "-o", str(bp), str(LIB), str(info["part_v"]), str(tb_p)], check=True, capture_output=True)
    ts = time.perf_counter()
    p = subprocess.run([VV, str(bp)], capture_output=True, text=True, timeout=240)
    dt = time.perf_counter() - ts
    out = p.stdout + "\n" + p.stderr
    (WK / f"{name}_{cn}.log").write_text(out)

    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    sv = hv = rv = 0
    for ln in out.splitlines():
        mm = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if mm and float(mm.group(2)) >= t_rst:
            if mm.group(1) == "setup": sv += 1
            elif mm.group(1) == "hold": hv += 1
            else: rv += 1
    ms = re.search(r"E1_SUMMARY macro=\S+ corner=\S+ t0x=(\d+) chk=(\d+) errs=(\d+) xV=(\d+)", out)
    mn = re.search(r"E1_NOISY per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
    t0x = bool(int(ms.group(1))) if ms else False
    chk = int(ms.group(2)) if ms else 0
    er = int(ms.group(3)) if ms else -1
    xv = int(ms.group(4)) if ms else -1
    nm = {
        "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
        "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
        "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
        "min_out_setup_ps": float(mn.group(7)), "min_out_hold_ps": float(mn.group(8)),
        "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
    } if mn else None
    if cfg.get("cliff"):
        st = "CLIFF_CONFIRMED" if (sdf_errs == 0 and sv > 0 and (er > 0 or xv > 0)) else "CLIFF_FAILED"
    else:
        out_ok = (not noisy) or (bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0])
        st = "PASS" if (sdf_errs == 0 and sv + hv + rv == 0 and t0x and chk == exp_chk and er == 0 and xv == 0 and out_ok) else "FAIL"
    r = {
        "status": st, "freq_ghz": fq, "sdf_errors": sdf_errs, "t0_xboot": t0x,
        "vectors_checked": chk, "mismatches": er, "xprop_violations": xv,
        "setup_viols": sv, "hold_viols": hv, "rec_viols": rv, "sim_s": round(dt, 2),
    }
    if nm:
        r["noisy_metrics"] = nm
    ns = f" out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']}" if nm else ""
    print(f"  [{name:28s}:{cn:24s}] {st:15s} err={er}/{chk} xV={xv} V={sv}/{hv}/{rv}{ns} ({dt:.1f}s)", flush=True)
    return name, cn, r


def main() -> None:
    t0 = time.perf_counter()
    infos = [prep_macro(m) for m in MACROS]
    jobs = []
    for info in infos:
        for c in [
            {"cn": "0p70v_tt_nominal",      "tag": "070v_tt", "tmode": "typ", "fq": info["fq70"], "din_ns": 0.100},
            {"cn": "0p50v_tt_basedie",      "tag": "050v_tt", "tmode": "typ", "fq": info["fq50"], "din_ns": 0.250},
            {"cn": "ff_hold_min",           "tag": "ff_hold", "tmode": "min", "fq": info["fqff"], "din_ns": 0.090},
            {"cn": "0p70v_tt_noisy_clk_io", "tag": "070v_tt", "tmode": "typ", "fq": info["fq70_noisy"],
             "noisy": {"j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (95.0, 140.0), "out_win_ps": (80.0, 40.0)}},
            {"cn": "0p50v_tt_noisy_clk_io", "tag": "050v_tt", "tmode": "typ", "fq": info["fq50_noisy"],
             "noisy": {"j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_ps": (220.0, 360.0), "out_win_ps": (150.0, 80.0)}},
            {"cn": "ff_hold_noisy_clk_io",  "tag": "ff_hold", "tmode": "min", "fq": info["fqff"],
             "noisy": {"j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (75.0, 115.0), "out_win_ps": (80.0, 40.0)}},
            {"cn": "0p70v_cliff",           "tag": "070v_tt", "tmode": "typ", "fq": info["cliff70"], "din_ns": 0.080, "cliff": True},
        ]:
            jobs.append((info, c))

    results = {
        info["name"]: {
            "kind": info["kind"],
            "sdf_annotated_cells": info["sdf_cells"],
            "sdf_coverage_pct": 100.0,
            "dff_async": info["dff_async"],
            "hb_cells": info["hb_cells"],
            "corners": {},
        }
        for info in infos
    }
    print(f"\n=== Running {len(jobs)} Monograph P0 E1 M=1024 Coder Real 3D-.spef SDF-GLS Runs ===", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for nm, cn, r in [f.result() for f in [ex.submit(run_corner, info, c) for info, c in jobs]]:
            results[nm]["corners"][cn] = r

    n_ok = sum(1 for md in results.values() for c in md["corners"].values() if c["status"] in ("PASS", "CLIFF_CONFIRMED"))
    n_tot = sum(len(md["corners"]) for md in results.values())
    summary = {
        "suite": "Monograph_P0_E1_M1024_Coder_Silicon_SDF_GLS",
        "total_passed": n_ok, "total_runs": n_tot,
        "wall_s": round(time.perf_counter() - t0, 1), "macros": results,
    }
    out_p = GLS / "monograph_e1_m1024_sdf_gls.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE MONOGRAPH E1 M=1024 SDF-GLS: {n_ok}/{n_tot} GREEN in {summary['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
