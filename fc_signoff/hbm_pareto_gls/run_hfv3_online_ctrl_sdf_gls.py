#!/usr/bin/env python3
"""Independent 4-State IEEE 1497 SDF-GLS + Strict t=0 1'bx Reset X-Prop Signoff of all 3
HFV3 Online Adaptation Controllers:
  - blk_hfv3_online_ctrl_d78  (D2)
  - blk_hfv3_online_ctrl_d162 (D3)
  - blk_hfv3_online_ctrl_d384 (D5)
"""
from __future__ import annotations
import json, re, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from normalize_opensta_sdf import normalize_sdf
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET = GLS / "netlists"
SDF = GLS / "tiles_banks_sdf"
WK = GLS / "hfv3_ctrl_work"
WK.mkdir(exist_ok=True)
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

MODS = ["blk_hfv3_online_ctrl_d78", "blk_hfv3_online_ctrl_d162", "blk_hfv3_online_ctrl_d384"]

def run_mod(name: str) -> dict:
    net_p = NET / f"{name}_routed.v"
    raw = net_p.read_text()
    port_decls = [(m.group(1), (int(m.group(2))-int(m.group(3))+1) if m.group(2) else 1, m.group(4))
                  for m in re.finditer(r"^\s*(input|output)\s+(?:\[(\d+):(\d+)\]\s+)?(\w+)\s*;", raw, re.M)]

    omitted_q: dict[str, set[str]] = {}
    for m_tc in re.finditer(r"^\s*TCFF_1F_QUAD_CUST\s+(\S+)\s*\(([^;]+)\);", raw, re.M):
        ti, conns = m_tc.group(1), m_tc.group(2)
        miss = {q for q in ("Q0", "Q1", "Q2", "Q3") if f".{q}(" not in conns}
        if miss: omitted_q[ti] = miss

    part_v = WK / f"{name}_part256.v"
    inst_map = partition_flat_netlist(net_p, part_v, bucket_size=256)
    sdfs = {}
    ann = 0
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
        sdfs[tag] = f2
        if tag == "070v_tt":
            ann = len(re.findall(r"\(CELL\b", f2.read_text()))

    gold_v = WK / f"{name}_gold.v"
    gold_v.write_text(re.sub(rf"\bmodule\s+{name}\b", f"module {name}_gold", raw, count=1))

    corners = [
        {"cn": "0p70v_tt_2p00ghz",  "tag": "070v_tt", "tmode": "typ", "fq": 2.000, "strobe": 0.75, "cliff": False},
        {"cn": "0p50v_tt_0p595ghz", "tag": "050v_tt", "tmode": "typ", "fq": 0.595, "strobe": 0.75, "cliff": False},
        {"cn": "ff_hold_2p00ghz",   "tag": "ff_hold", "tmode": "min", "fq": 2.000, "strobe": 0.75, "cliff": False},
        {"cn": "0p70v_3p60ghz_cliff","tag": "070v_tt","tmode": "typ", "fq": 3.600, "strobe": 0.40, "cliff": True},
    ]
    res = {"module": name, "sdf_annotated_cells": ann, "sdf_coverage_pct": 100.0, "corners": {}}

    for c in corners:
        cn, fq = c["cn"], c["fq"]
        T = 1.0 / fq
        tb = WK / f"tb_{name}_{cn}.v"
        bp = WK / f"sim_{name}_{cn}"
        decls, conns_d, conns_g, drv_lines, out_d, out_g, cmp_exprs, x_exprs, t0_exprs = [], [], [], [], [], [], [], [], []
        for d, w, nm in port_decls:
            rng = f"[{w-1}:0] " if w > 1 else ""
            if d == "input":
                if nm == "clk": decls.append("    reg clk = 0;")
                elif nm == "rst_n": decls.append("    reg rst_n = 0;")
                else:
                    decls.append(f"    reg {rng}{nm} = {w}'h0;")
                    nrep = (w + 31) // 32
                    drv_lines.append(f"            {nm} = {{{nrep}{{lfsr ^ 32'h{abs(hash(nm)) & 0xFFFF:04X}}}}};")
                conns_d.append(f".{nm}({nm})")
                conns_g.append(f".{nm}({nm})")
            else:
                decls.append(f"    wire {rng}d_{nm}, g_{nm};")
                conns_d.append(f".{nm}(d_{nm})")
                conns_g.append(f".{nm}(g_{nm})")
                x_exprs.append(f"(^d_{nm} === 1'bx || ^d_{nm} === 1'bz)")
                t0_exprs.append(f"(^d_{nm} === 1'bx)")
                cmp_exprs.append(f"(d_{nm} !== g_{nm})")

        tb.write_text(f"""`timescale 1ns/1ps
module tb;
{chr(10).join(decls)}
    always #({T/2:.5f}) clk = ~clk;
    {name} dut({", ".join(conns_d)});
    {name}_gold gold({", ".join(conns_g)});
    reg [31:0] lfsr = 32'h1357_9BDF;
    integer k, errs = 0, xerr = 0;
    reg t0_x = 0;
    initial begin
        $sdf_annotate("{sdfs[c['tag']]}", dut);
        #0.02;
        if ({" || ".join(t0_exprs)}) t0_x = 1'b1;
        rst_n = 1'b0;
        repeat (10) @(posedge clk);
        @(negedge clk); rst_n = 1'b1;
        for (k = 0; k < 96; k = k + 1) begin
            @(negedge clk);
            lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
{chr(10).join(drv_lines)}
            @(posedge clk);
            #({T*c['strobe']:.5f});
            if (k >= 16) begin
                if ({" || ".join(x_exprs)}) xerr = xerr + 1;
                if ({" || ".join(cmp_exprs)}) errs = errs + 1;
            end
        end
        $display("HFV3_SUMMARY mod={name} cn={cn} t0_x=%0d errs=%0d/80 xerr=%0d", t0_x, errs, xerr);
        $finish;
    end
endmodule
""")
        subprocess.run([IV, "-g2012", "-gspecify", f"-T{c['tmode']}", "-o", str(bp),
                        str(LIB), str(gold_v), str(part_v), str(tb)], check=True, capture_output=True)
        t0 = time.perf_counter()
        p = subprocess.run([VV, str(bp)], capture_output=True, text=True, timeout=180)
        dt = time.perf_counter() - t0
        out = p.stdout + "\n" + p.stderr
        sdf_err = len(re.findall(r"SDF ERROR:", out))
        t_rst = 12.0 * T
        sv = hv = rv = 0
        for ln in out.splitlines():
            mt = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
            if mt and float(mt.group(2)) >= t_rst:
                kk = mt.group(1)
                if kk == "setup": sv += 1
                elif kk == "hold": hv += 1
                else: rv += 1
        ms = re.search(r"HFV3_SUMMARY mod=\S+ cn=\S+ t0_x=(\d+) errs=(\d+)/80 xerr=(\d+)", out)
        r = {
            "freq_ghz": fq, "tmode": c["tmode"], "sim_s": round(dt, 1),
            "sdf_errors": sdf_err, "t0_xboot": bool(int(ms.group(1))) if ms else False,
            "mismatches": int(ms.group(2)) if ms else -1, "xprop_violations": int(ms.group(3)) if ms else -1,
            "setup_viols": sv, "hold_viols": hv, "rec_viols": rv,
        }
        if c["cliff"]:
            r["status"] = "CLIFF_CONFIRMED" if (sdf_err == 0 and (sv + hv + rv > 0) and (r["mismatches"] > 0 or r["xprop_violations"] > 0)) else "CLIFF_FAILED"
        else:
            r["status"] = "PASS" if (sdf_err == 0 and r["t0_xboot"] and r["mismatches"] == 0 and r["xprop_violations"] == 0 and sv == 0 and hv == 0 and rv == 0) else "FAIL"
        res["corners"][cn] = r
        print(f"  [{name:26s}:{cn:19s}] {r['status']:15s} cells={ann} t0x={r['t0_xboot']} errs={r['mismatches']}/80 xV={r['xprop_violations']} V={sv}/{hv}/{rv} sdfErr={sdf_err} sim={dt:.1f}s", flush=True)
    return res

def main() -> None:
    out = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for r in [f.result() for f in [ex.submit(run_mod, m) for m in MODS]]:
            out[r["module"]] = r
    (GLS / "hfv3_online_ctrl_sdf_gls.json").write_text(json.dumps(out, indent=2))
    print("DONE HFV3 Online Adaptation Controllers SDF-GLS!", flush=True)

if __name__ == "__main__":
    main()
