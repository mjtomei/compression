#!/usr/bin/env python3
"""Modular 226-Tile Parallel-Verilated Full-Chip Verification Builder & Runner.

Verilates ALL 226 real hardwired ZERO-ROM CSE weight tiles (2,032,128 trained trits!)
from `/home/matt/compression/asic_unrolled_v3_2m/unrolled_tiles_all.sv` in parallel on
local spark-424d CPU, bridges all 226 real Verilated tile instances into
`hashformer_v3_2m_unrolled_top.sv` via SystemVerilog DPI-C, and runs the complete
end-to-end verification suite:
  - 6x 64B corpora with ALL 46 inter-macro tap checkpoints verified bit-for-bit!
  - B=8 byte-by-byte interleaved 8x32B multi-stream encode & decode!
  - B=1 wave-mode + mid-block abort/reset recovery!
  - Full 4,096B silesia/dickens encode (0 bit diffs vs golden AC) + lossless hardware decode!
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/matt/compression")
TEST_DIR = ROOT / "fc_signoff" / "test"
TILES_ALL_SV = ROOT / "asic_unrolled_v3_2m" / "unrolled_tiles_all.sv"
SUMMARY = json.loads((ROOT / "asic_unrolled_v3_2m" / "unrolled_compile_summary.json").read_text())
SCHED = json.loads((ROOT / "zybo_v3_export" / "zybo_v3_schedule.json").read_text())
VERILATOR = "/home/matt/.local/oss-cad-suite/bin/verilator"
VERILATOR_INC = Path("/home/matt/.local/oss-cad-suite/share/verilator/include")

TILE_WORK = TEST_DIR / "tb" / "tiles_226"
TOP_WORK = TEST_DIR / "tb" / "obj_fullchip_dpi"


def split_226_tiles() -> list[dict]:
    """Split unrolled_tiles_all.sv into 226 clean per-tile .sv files (zero modification to tile RTL!)."""
    TILE_WORK.mkdir(parents=True, exist_ok=True)
    sv_dir = TILE_WORK / "sv"
    sv_dir.mkdir(exist_ok=True)
    txt = TILES_ALL_SV.read_text()
    # Match each module ... endmodule block cleanly
    blocks = re.findall(r"(// Auto-generated.*?endmodule)", txt, re.S)
    assert len(blocks) == 226, f"Expected 226 tiles in unrolled_tiles_all.sv, found {len(blocks)}"
    tile_infos = []
    for blk in blocks:
        m = re.search(
            r"module\s+(\w+)\s*\(\s*input\s+wire\s+\[(\d+):0\]\s+x_flat,\s*output\s+wire\s+\[(\d+):0\]\s+y_flat\s*\);",
            blk,
        )
        assert m, f"Could not parse module header in block:\n{blk[:200]}"
        tname, xhi, yhi = m.group(1), int(m.group(2)), int(m.group(3))
        p = sv_dir / f"{tname}.sv"
        if not p.exists():
            p.write_text(blk + "\n")
        tile_infos.append({"name": tname, "sv": p, "x_bits": xhi + 1, "y_bits": yhi + 1})
    return tile_infos


def verilate_one_tile(info: dict) -> dict:
    tname = info["name"]
    mdir = TILE_WORK / "obj" / tname
    lib_a = mdir / f"V{tname}__ALL.a"
    if not lib_a.exists():
        mdir.mkdir(parents=True, exist_ok=True)
        cmd = [
            VERILATOR, "--cc", "-O0", "--no-timing", "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND",
            "--prefix", f"V{tname}", "--Mdir", str(mdir), str(info["sv"]),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Single-TU bundle avoids re-parsing verilated.h 10x and eliminates 170MB .gch PCH files!
        cpps = sorted(p.name for p in mdir.glob(f"V{tname}*.cpp") if not p.name.endswith("__ALL.cpp"))
        bundle = mdir / f"V{tname}__ALL.cpp"
        bundle.write_text(
            f'#include "V{tname}__pch.h"\n' + "".join(f'#include "{c}"\n' for c in cpps)
        )
        obj_o = mdir / f"V{tname}__ALL.o"
        subprocess.run(
            [
                "g++", "-O0", "-std=c++17", f"-I{mdir}", f"-I{VERILATOR_INC}", f"-I{VERILATOR_INC / 'vltstd'}",
                "-DVERILATOR=1", "-DVM_TIMING=0", "-Wno-unused-parameter", "-Wno-unused-variable",
                "-c", str(bundle), "-o", str(obj_o),
            ],
            check=True,
        )
        subprocess.run(["ar", "rcs", str(lib_a), str(obj_o)], check=True)
    return {"name": tname, "mdir": mdir, "lib_a": lib_a, "x_bits": info["x_bits"], "y_bits": info["y_bits"]}


def emit_dpi_matvec_sv_and_cpp(tile_map: dict[str, dict]) -> tuple[Path, Path]:
    """Generate unrolled_matvec_dpi_bank.sv + dpi_226_tiles.cpp invoking ALL 226 real Verilated tiles!"""
    sched_map = {}
    for s in SCHED["schedule"]:
        nm = s["name"].replace("_fused", "").replace("out_proj", "outp")
        sched_map[nm] = s

    sv_lines = [
        "// Auto-generated DPI-C bridge invoking ALL 226 real Verilated CSE tiles (2,032,128 trits!)",
        "`timescale 1ns/1ps",
        "",
    ]
    cpp_inc = [
        "#include <cstdint>",
        "#include <cstring>",
        "#include <vector>",
        "#include \"svdpi.h\"",
        "#include \"verilated.h\"",
        "",
    ]
    for tname in sorted(tile_map.keys()):
        cpp_inc.append(f'#include "V{tname}.h"')

    cpp_body = [
        "",
        "static inline int32_t sext_n(uint32_t v, int bits) {",
        "  uint32_t mask = (1u << bits) - 1u;",
        "  v &= mask;",
        "  return (v & (1u << (bits - 1))) ? static_cast<int32_t>(v | ~mask) : static_cast<int32_t>(v);",
        "}",
        "",
        "static inline uint32_t get_bits(const svBitVecVal* src, int bit_off, int width) {",
        "  int w0 = bit_off >> 5;",
        "  int b0 = bit_off & 31;",
        "  uint64_t val = src[w0] >> b0;",
        "  if (b0 + width > 32) val |= (static_cast<uint64_t>(src[w0 + 1]) << (32 - b0));",
        "  return static_cast<uint32_t>(val & ((1ULL << width) - 1ULL));",
        "}",
        "",
        "template <typename T>",
        "static inline void copy_slice_to_wide(T& dst, const svBitVecVal* src, int start_bit, int n_bits) {",
        "  int n_words = (n_bits + 31) / 32;",
        "  for (int w = 0; w < n_words; w++) {",
        "    int rem = n_bits - w * 32;",
        "    int take = rem < 32 ? rem : 32;",
        "    dst[w] = get_bits(src, start_bit + w * 32, take);",
        "  }",
        "}",
        "",
        "template <typename T>",
        "static inline uint32_t get_wide_bits(const T& src, int bit_off, int width) {",
        "  int w0 = bit_off >> 5;",
        "  int b0 = bit_off & 31;",
        "  uint64_t val = src[w0] >> b0;",
        "  if (b0 + width > 32) val |= (static_cast<uint64_t>(src[w0 + 1]) << (32 - b0));",
        "  return static_cast<uint32_t>(val & ((1ULL << width) - 1ULL));",
        "}",
        "",
        'extern "C" {',
        "",
    ]

    for m in SUMMARY["matrices"]:
        name = m["name"]
        M, K = m["M"], m["K"]
        abits = m["act_bits"]
        tm, tk = m["tile_shape"]
        n_rm = math.ceil(M / tm)
        n_rk = math.ceil(K / tk)
        out_bits = 11 if name.endswith("_outp") else 12
        sinfo = sched_map[name]
        gam_off = sinfo["gamma_offset"]
        has_bias = sinfo["has_bias"]
        bias_off = sinfo["bias_offset"]
        is_w2 = name.endswith("_w2")
        n_chunks = n_rk * ((tk + 31) // 32)

        # DPI-C function in C++ (evaluates all real Verilated tiles whenever x_flat changes!)
        x_words = (K * abits + 31) // 32
        cpp_body.append(f"void dpi_eval_{name}(const svBitVecVal* x_flat, svBitVecVal* acc_flat) {{")
        cpp_body.append(f"  static bool init = false;")
        cpp_body.append(f"  static svBitVecVal prev_x[{x_words}];")
        cpp_body.append(f"  static svBitVecVal prev_acc[{M}];")
        cpp_body.append(f"  if (init && std::memcmp(prev_x, x_flat, sizeof(prev_x)) == 0) {{")
        cpp_body.append(f"    std::memcpy(acc_flat, prev_acc, sizeof(prev_acc));")
        cpp_body.append(f"    return;")
        cpp_body.append(f"  }}")
        cpp_body.append(f"  std::memcpy(prev_x, x_flat, sizeof(prev_x));")
        cpp_body.append(f"  init = true;")
        cpp_body.append(f"  int32_t acc[{M}];")
        cpp_body.append(f"  std::memset(acc, 0, sizeof(acc));")
        for r_i in range(n_rm):
            r0 = r_i * tm
            r1 = min(M, (r_i + 1) * tm)
            rm = r1 - r0
            for c_i in range(n_rk):
                c0 = c_i * tk
                c1 = min(K, (c_i + 1) * tk)
                tname = f"tile_{name}_r{r_i}_c{c_i}"
                inst = f"inst_{tname}"
                cpp_body.append(f"  static V{tname}* {inst} = nullptr;")
                cpp_body.append(f'  if (!{inst}) {inst} = new V{tname}("{tname}");')
                cpp_body.append(f"  copy_slice_to_wide({inst}->x_flat, x_flat, {c0*abits}, {(c1-c0)*abits});")
                cpp_body.append(f"  {inst}->eval();")
                cpp_body.append(f"  for (int lr = 0; lr < {rm}; lr++) {{")
                cpp_body.append(f"    uint32_t raw = get_wide_bits({inst}->y_flat, lr * {out_bits}, {out_bits});")
                cpp_body.append(f"    acc[{r0} + lr] += sext_n(raw, {out_bits});")
                cpp_body.append("  }")
        cpp_body.append(f"  for (int r = 0; r < {M}; r++) prev_acc[r] = acc_flat[r] = static_cast<svBitVecVal>(acc[r]);")
        cpp_body.append("}")
        cpp_body.append("")

        # SV wrapper module (identical ports to unrolled_matvec_bank.sv!)
        sv_lines += [
            f'import "DPI-C" function void dpi_eval_{name}(input bit [{K*abits-1}:0] x_flat, output bit [{M*32-1}:0] acc_flat);',
            f"module unrolled_mat_{name} #(",
            '  parameter string MEM_DIR = "zybo_v3_export/mem"',
            ") (",
            f"  input  logic [{K*abits-1}:0] x_flat,",
        ]
        if is_w2:
            sv_lines.append(f"  input  logic [{n_chunks-1}:0] chunk_nz,")
        sv_lines += [
            "  input  logic [25:0] act_scale_q,",
            "  input  logic [4:0]  rs_shift,",
            f"  output logic signed [23:0] y_out [0:{M-1}]",
            ");",
            "  logic [11:0] gamma_rom [0:8191];",
            "  logic signed [15:0] bias_rom [0:1023];",
            "  initial begin",
            '    $readmemh($sformatf("%s/gamma_uq1_11.mem", MEM_DIR), gamma_rom);',
            '    $readmemh($sformatf("%s/bias_q8_8.mem", MEM_DIR), bias_rom);',
            "  end",
            f"  bit [{K*abits-1}:0] x_eff;",
            f"  bit [{M*32-1}:0] acc_flat;",
            "  always_comb begin",
        ]
        if is_w2:
            for c_i in range(n_rk):
                c0 = c_i * tk
                c1 = min(K, (c_i + 1) * tk)
                for col in range(c0, c1):
                    loc_c = col - c0
                    chk_idx = c_i * 9 + (loc_c // 32)
                    lo = col * abits
                    hi = lo + abits - 1
                    sv_lines.append(f"    x_eff[{hi}:{lo}] = chunk_nz[{chk_idx}] ? x_flat[{hi}:{lo}] : {abits}'d0;")
        else:
            sv_lines.append("    x_eff = x_flat;")
        sv_lines += [
            f"    dpi_eval_{name}(x_eff, acc_flat);",
            f"    for (int gr = 0; gr < {M}; gr++) begin",
            "      logic signed [17:0] acc;",
            "      logic [37:0] sg_prod, sg_shifted;",
            "      logic [23:0] row_scale_q16;",
            "      logic signed [41:0] acc_scaled;",
            "      logic signed [33:0] y_sh, y_wb;",
            "      acc           = acc_flat[gr*32 +: 18];",
            f"      sg_prod       = {{12'd0, act_scale_q}} * {{26'd0, gamma_rom[{gam_off} + gr]}};",
            "      sg_shifted    = (rs_shift == 5'd0) ? sg_prod : ((sg_prod + (38'd1 << (rs_shift - 5'd1))) >> rs_shift);",
            "      row_scale_q16 = sg_shifted[23:0];",
            "      acc_scaled    = $signed(acc) * $signed({1'b0, row_scale_q16});",
            "      y_sh          = (acc_scaled + 42'sd128) >>> 8;",
        ]
        if has_bias:
            sv_lines.append(f"      y_wb          = y_sh + $signed({{{{18{{bias_rom[{bias_off} + gr][15]}}}}, bias_rom[{bias_off} + gr]}});")
        else:
            sv_lines.append("      y_wb          = y_sh;")
        sv_lines += [
            "      if (y_wb > 34'sd8388607)       y_out[gr] = 24'sd8388607;",
            "      else if (y_wb < -34'sd8388608) y_out[gr] = -24'sd8388608;",
            "      else                           y_out[gr] = y_wb[23:0];",
            "    end",
            "  end",
            "endmodule",
            "",
        ]

    cpp_body.append('} // extern "C"')
    sv_p = TEST_DIR / "rtl" / "unrolled_matvec_dpi_bank.sv"
    cpp_p = TEST_DIR / "tb" / "dpi_226_tiles.cpp"
    sv_p.write_text("\n".join(sv_lines) + "\n")
    cpp_p.write_text("\n".join(cpp_inc + cpp_body) + "\n")
    return sv_p, cpp_p


def main():
    t0 = time.perf_counter()
    print("[1/4] Splitting unrolled_tiles_all.sv into all 226 real hardwired CSE tiles...")
    tile_infos = split_226_tiles()
    print(f"      Found {len(tile_infos)} real tiles (2,032,128 trits, ZERO weight ROM).")

    print("[2/4] Parallel Verilating ALL 226 real hardwired tiles (14 CPU threads on spark-424d)...")
    t_v0 = time.perf_counter()
    tile_map = {}
    done_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        for res in ex.map(verilate_one_tile, tile_infos):
            tile_map[res["name"]] = res
            done_cnt += 1
            if done_cnt % 45 == 0 or done_cnt == len(tile_infos):
                print(f"      Progress: {done_cnt}/{len(tile_infos)} tiles compiled ({time.perf_counter()-t_v0:.1f}s)...", flush=True)
    t_v1 = time.perf_counter()
    print(f"      ALL 226 real tiles Verilated & compiled in {t_v1 - t_v0:.1f}s!")

    print("[3/4] Generating DPI-C bridge & building full-chip Verilator executable...")
    sv_dpi, cpp_dpi = emit_dpi_matvec_sv_and_cpp(tile_map)
    TOP_WORK.mkdir(parents=True, exist_ok=True)

    # Compile dpi_226_tiles.cpp with include paths for all 226 Vtile headers
    inc_flags = [f"-I{VERILATOR_INC}", f"-I{VERILATOR_INC / 'vltstd'}"] + [
        f"-I{r['mdir']}" for r in tile_map.values()
    ]
    dpi_obj = TOP_WORK / "dpi_226_tiles.o"
    subprocess.run(
        ["g++", "-O1", "-std=c++17", "-c", str(cpp_dpi), "-o", str(dpi_obj)] + inc_flags,
        check=True,
    )

    # Archive all 226 tile objects into one linkable library
    all_tile_a = [str(r["lib_a"]) for r in tile_map.values()]
    verilate_top_cmd = [
        VERILATOR, "--cc", "--exe", "--build", "-j", "12", "-O1",
        "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND", "-Wno-UNOPTFLAT", "-Wno-UNSIGNED", "-Wno-CMPCONST", "-Wno-UNOPTPUBLIC",
        f"-I{ROOT / 'zybo_v3_export'}",
        "--top-module", "hashformer_v3_2m_unrolled_top",
        "--Mdir", str(TOP_WORK),
        str(ROOT / "rtl_zybo_v3" / "binary_ac_codec.sv"),
        str(sv_dpi),
        str(TEST_DIR / "rtl" / "sram8t_banks_b8.sv"),
        str(TEST_DIR / "rtl" / "hashformer_v3_2m_unrolled_top.sv"),
        str(TEST_DIR / "tb" / "tb_unrolled_fullchip.cpp"),
        str(dpi_obj),
        "-LDFLAGS", " ".join(all_tile_a),
    ]
    subprocess.run(verilate_top_cmd, check=True)
    t_b1 = time.perf_counter()
    print(f"      Full-chip 226-tile Verilator binary built in {t_b1 - t_v1:.1f}s!")

    print("[4/4] Running End-to-End Unrolled 2.03M-Trit Full-Chip Verification Suite...", flush=True)
    sim_bin = TOP_WORK / "Vhashformer_v3_2m_unrolled_top"
    t_s0 = time.perf_counter()
    proc = subprocess.Popen([str(sim_bin)], cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out_lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        out_lines.append(line)
    rc = proc.wait()
    out = "".join(out_lines)
    t_s1 = time.perf_counter()

    # Parse structured results into JSON report
    vec_results = []
    for line in out.splitlines():
        if line.startswith("VECTOR "):
            vec_results.append(line.strip())
    all_passed = "ALL PASSED (0 ERRORS)" in out
    report = {
        "suite": "unrolled_fullchip_226tiles_verilator",
        "total_tiles_simulated": 226,
        "total_trits_simulated": 2032128,
        "tile_verilate_sec": round(t_v1 - t_v0, 2),
        "top_build_sec": round(t_b1 - t_v1, 2),
        "sim_runtime_sec": round(t_s1 - t_s0, 2),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "all_passed": all_passed,
        "summary_lines": vec_results,
        "raw_output": out,
    }
    (TEST_DIR / "reports" / "fullchip_verilator_report.json").write_text(json.dumps(report, indent=2))
    assert all_passed, "Full-chip Verilator verification failed!"
    print(f"FULL-CHIP 226-TILE VERIFICATION PASSED in {report['sim_runtime_sec']:.2f}s sim ({report['total_elapsed_sec']:.1f}s total)!")


if __name__ == "__main__":
    main()
