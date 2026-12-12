#!/usr/bin/env python3
"""Independent 4-State IEEE 1497 SDF-GLS + Strict t=0 1'bx X-Prop Signoff of %50's
Standalone Single-Rail N=2/3/4/6 Interleave Glue Macros (pc_hbm3e_nway_glue_n{2,3,4,6}).
"""
from __future__ import annotations
import json, re, subprocess, time
from pathlib import Path
from normalize_opensta_sdf import normalize_sdf

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET = GLS / "netlists"
SDF = GLS / "tiles_banks_sdf"
WK = GLS / "nway_glue_work"
WK.mkdir(exist_ok=True)
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

def run_one(n: int) -> dict:
    name = f"pc_hbm3e_nway_glue_n{n}"
    net_p = NET / f"{name}_routed.v"
    raw = net_p.read_text()
    port_decls = [(m.group(1), (int(m.group(2))-int(m.group(3))+1) if m.group(2) else 1, m.group(4))
                  for m in re.finditer(r"^\s*(input|output)\s+(?:\[(\d+):(\d+)\]\s+)?(\w+)\s*;", raw, re.M)]
    std_tot = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", raw, re.M))
    ties = len(re.findall(r"^\s*TIE(?:HI|LO)x1_ASAP7_75t_SL\s+", raw, re.M))
    active = std_tot - ties

    sdfs = {}
    ann = 0
    for tag, skew in [("070v_tt", 0.0), ("050v_tt", 0.0), ("ff_hold", 0.0), ("ff_hold_skew30", 30.0)]:
        raw_t = "ff_hold" if tag.startswith("ff_hold") else tag
        f_out = WK / f"{name}_{tag}_folded.sdf"
        normalize_sdf(SDF / f"{name}_{raw_t}.sdf", f_out, hold_skew_ps=skew, fold_interconnect=True)
        sdfs[tag] = f_out
        if tag == "070v_tt":
            ann = len(re.findall(r"\(CELL\b", f_out.read_text()))

    gold_v = WK / f"{name}_gold.v"
    gold_v.write_text(re.sub(rf"\bmodule\s+{name}\b", f"module {name}_gold", raw, count=1))

    corners = [
        {"cn": "0p70v_tt_1p20ghz",     "tag": "070v_tt",        "tmode": "typ", "fq": 1.200, "strobe": 0.75, "cliff": False},
        {"cn": "0p50v_tt_0p342ghz",    "tag": "050v_tt",        "tmode": "typ", "fq": 0.342, "strobe": 0.75, "cliff": False},
        {"cn": "ff_hold_min_skew30ps", "tag": "ff_hold_skew30", "tmode": "min", "fq": 1.200, "strobe": 0.75, "cliff": False},
        {"cn": "0p70v_cliff",          "tag": ("050v_tt" if n==2 else "070v_tt"), "tmode": "typ", "fq": {2: 2.500, 3: 4.800, 4: 4.800, 6: 3.600}[n], "strobe": 0.40, "cliff": True},
    ]
    res = {"module": name, "n_way": n, "timing_active_cells": active, "sdf_annotated_cells": ann,
           "sdf_coverage_pct": round(100.0 * ann / max(1, active), 3), "corners": {}}

    for c in corners:
        cn, fq = c["cn"], c["fq"]
        T = 1.0 / fq
        tb = WK / f"tb_{name}_{cn}.v"
        bp = WK / f"sim_{name}_{cn}"
        decls, cd, cg, drvs, xe, t0e, ce = [], [], [], [], [], [], []
        for d, w, nm in port_decls:
            rng = f"[{w-1}:0] " if w > 1 else ""
            if d == "input":
                if nm == "clk": decls.append("    reg clk = 0;")
                elif nm == "rst_n": decls.append("    reg rst_n = 0;")
                else:
                    decls.append(f"    reg {rng}{nm} = {w}'h0;")
                    nrep = (w + 31) // 32
                    drvs.append(f"            {nm} = {{{nrep}{{lfsr ^ 32'h{abs(hash(nm)) & 0xFFFF:04X}}}}};")
                cd.append(f".{nm}({nm})"); cg.append(f".{nm}({nm})")
            else:
                decls.append(f"    wire {rng}d_{nm}, g_{nm};")
                cd.append(f".{nm}(d_{nm})"); cg.append(f".{nm}(g_{nm})")
                xe.append(f"(^d_{nm} === 1'bx || ^d_{nm} === 1'bz)")
                t0e.append(f"(^d_{nm} === 1'bx)")
                ce.append(f"(d_{nm} !== g_{nm})")

        tb.write_text(f"""`timescale 1ns/1ps
module tb;
{chr(10).join(decls)}
    always #({T/2:.5f}) clk = ~clk;
    {name} dut({", ".join(cd)});
    {name}_gold gold({", ".join(cg)});
    reg [31:0] lfsr = 32'h2468_ACE1;
    integer k, errs = 0, xerr = 0;
    reg t0_x = 0;
    initial begin
        $sdf_annotate("{sdfs[c['tag']]}", dut);
        #0.02;
        if ({" || ".join(t0e)}) t0_x = 1'b1;
        rst_n = 1'b0; repeat (8) @(posedge clk);
        @(negedge clk); rst_n = 1'b1;
        for (k = 0; k < 210; k = k + 1) begin
            @(negedge clk);
            lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
{chr(10).join(drvs)}
            @(posedge clk);
            #({T*c['strobe']:.5f});
            if (k >= 10) begin
                if ({" || ".join(xe)}) xerr = xerr + 1;
                if ({" || ".join(ce)}) errs = errs + 1;
            end
        end
        $display("GLUE_SUMMARY mod={name} cn={cn} t0_x=%0d errs=%0d/200 xerr=%0d", t0_x, errs, xerr);
        $finish;
    end
endmodule
""")
        subprocess.run([IV, "-g2012", "-gspecify", f"-T{c['tmode']}", "-o", str(bp),
                        str(LIB), str(gold_v), str(net_p), str(tb)], check=True, capture_output=True)
        t0 = time.perf_counter()
        p = subprocess.run([VV, str(bp)], capture_output=True, text=True, timeout=60)
        dt = time.perf_counter() - t0
        out = p.stdout + "\n" + p.stderr
        sdf_err = len(re.findall(r"SDF ERROR:", out))
        t_rst = 10.0 * T
        sv = hv = rv = 0
        for ln in out.splitlines():
            mt = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
            if mt and float(mt.group(2)) >= t_rst:
                kk = mt.group(1)
                if kk == "setup": sv += 1
                elif kk == "hold": hv += 1
                else: rv += 1
        ms = re.search(r"GLUE_SUMMARY mod=\S+ cn=\S+ t0_x=(\d+) errs=(\d+)/200 xerr=(\d+)", out)
        r = {
            "freq_ghz": fq, "tmode": c["tmode"], "sim_s": round(dt, 2),
            "sdf_errors": sdf_err, "t0_xboot": bool(int(ms.group(1))) if ms else False,
            "mismatches": int(ms.group(2)) if ms else -1, "xprop_violations": int(ms.group(3)) if ms else -1,
            "setup_viols": sv, "hold_viols": hv, "rec_viols": rv,
        }
        if c["cliff"]:
            r["status"] = "CLIFF_CONFIRMED" if (sdf_err == 0 and (sv + hv + rv > 0) and (r["mismatches"] > 0 or r["xprop_violations"] > 0)) else "CLIFF_FAILED"
        else:
            r["status"] = "PASS" if (sdf_err == 0 and r["t0_xboot"] and r["mismatches"] == 0 and r["xprop_violations"] == 0 and sv == 0 and hv == 0 and rv == 0) else "FAIL"
        res["corners"][cn] = r
        print(f"  [{name:22s}:{cn:21s}] {r['status']:15s} cells={ann}/{active} t0x={r['t0_xboot']} errs={r['mismatches']}/200 xV={r['xprop_violations']} V={sv}/{hv}/{rv} sdfErr={sdf_err}", flush=True)
    return res

def main() -> None:
    out = {f"n{n}": run_one(n) for n in (2, 3, 4, 6)}
    (GLS / "nway_glue_sdf_gls.json").write_text(json.dumps(out, indent=2))
    print("DONE all 4 N=2/3/4/6 glue macros SDF-GLS!", flush=True)

if __name__ == "__main__":
    main()
