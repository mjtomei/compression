#!/usr/bin/env python3
"""Bit-exact Verilator verification of all 10 hardened unrolled CSE tiles (8 bit-parallel + 2 bit-serial A4)."""
import json
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path("/home/matt/compression/asic_unrolled_v3_2m")
VERILATOR = "/home/matt/.local/oss-cad-suite/bin/verilator"
summary = json.loads((ROOT / "unrolled_compile_summary.json").read_text())

work = ROOT / "verilator_check"
work.mkdir(exist_ok=True)

total_checks = 0
total_errs = 0

for spec in summary["hardened_macros"]:
    mname = spec["macro"]
    tkey = spec["trace_key"]
    M, K = spec["M"], spec["K"]
    abits = spec["act_bits"]
    uin = spec["unsigned_in"]
    out_bits = spec["out_bits"]
    bitser = spec["bit_serial"]

    W = np.load(ROOT / "tiles" / f"{mname}_W.npy")
    X_full = np.load(ROOT / "traces" / f"{tkey}.npy")[:, :K]  # (64, K)
    T = X_full.shape[0]
    Y_exp = (X_full.astype(np.int64) @ W.T.astype(np.int64))  # (64, M)

    # Generate concise self-checking SystemVerilog testbench (runs natively in Verilator --binary!)
    tb_sv = work / f"tb_{mname}.sv"
    lines = ["`timescale 1ns/1ps", f"module tb_{mname};"]
    if not bitser:
        lines.append(f"  logic [{K*abits-1}:0] x_flat;")
        lines.append(f"  logic [{M*out_bits-1}:0] y_flat;")
        lines.append(f"  {mname} dut(.x_flat(x_flat), .y_flat(y_flat));")
    else:
        lines.append("  logic clk = 0, rst_n = 0, bit_start = 0, bit_is_sign = 0;")
        lines.append(f"  logic [{K-1}:0] x_bit_vec;")
        lines.append(f"  logic [{M*out_bits-1}:0] y_flat;")
        lines.append(f"  {mname} dut(.clk(clk), .rst_n(rst_n), .bit_start(bit_start), .bit_is_sign(bit_is_sign), .x_bit_vec(x_bit_vec), .y_flat(y_flat));")

    lines.append("  int errs = 0;")
    lines.append("  logic signed [31:0] got_v;")
    lines.append("  initial begin")
    if bitser:
        lines.append("    rst_n = 0; #5; clk = 1; #5; clk = 0; rst_n = 1;")

    mask_a = (1 << abits) - 1
    mask_o = (1 << out_bits) - 1
    for t in range(T):
        xv = X_full[t]
        if not bitser:
            # Pack K * abits into big hex literal
            val = 0
            for k in range(K - 1, -1, -1):
                val = (val << abits) | (int(xv[k]) & mask_a)
            hex_w = (K * abits + 3) // 4
            lines.append(f"    x_flat = {K*abits}'h{val:0{hex_w}x}; #1;")
        else:
            # Feed MSB-first bit-planes: b = abits-1 down to 0
            for bi in range(abits - 1, -1, -1):
                bvec = 0
                for k in range(K - 1, -1, -1):
                    bvec = (bvec << 1) | (((int(xv[k]) & mask_a) >> bi) & 1)
                hex_k = (K + 3) // 4
                is_start = 1 if bi == abits - 1 else 0
                is_sign = 1 if (bi == abits - 1 and not uin) else 0
                lines.append(f"    bit_start = 1'b{is_start}; bit_is_sign = 1'b{is_sign}; x_bit_vec = {K}'h{bvec:0{hex_k}x}; #2; clk = 1; #2; clk = 0;")
        for r in range(M):
            exp = int(Y_exp[t, r])
            lo = r * out_bits
            hi = lo + out_bits - 1
            exp_u = exp & mask_o
            lines.append(f"    if (y_flat[{hi}:{lo}] !== {out_bits}'h{exp_u:x}) errs++;")

    lines.append(f'    $display("VERIFY {mname}: checked=%0d errs=%0d", {T*M}, errs);')
    lines.append("    $finish;")
    lines.append("  end")
    lines.append("endmodule")
    tb_sv.write_text("\n".join(lines) + "\n")

    mdir = work / f"obj_{mname}"
    cmd = [
        VERILATOR, "--binary", "-j", "4", "-O2", "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND",
        "--top-module", f"tb_{mname}", "--Mdir", str(mdir),
        str(ROOT / "tiles" / f"{mname}.v"), str(tb_sv),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = subprocess.check_output([str(mdir / f"Vtb_{mname}")], text=True).strip()
    print(f"  {out}")
    total_checks += T * M
    if "errs=0" not in out:
        total_errs += 1

print(f"\nALL 10 HARDENED UNROLLED TILES VERIFIED: {total_checks:,} dot-products checked, {total_errs} tile failures!")
assert total_errs == 0
