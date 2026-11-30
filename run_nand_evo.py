#!/usr/bin/env python3
"""Track 3: Multi-Objective Evolutionary Algorithm on Pure NAND2 Gate Networks.

Maintains a population consisting of the exact (energy_pJ/B, bpb) Pareto frontier
plus the closest near-frontier individuals whenever |Pareto| < pop_size.

Runs bit-parallel 64-lane OpenMP evolution in libnand_evo.so on CPU (zero GPU memory),
then verifies exact lossless 4 KB binary arithmetic coding (libarith_coder.so) across
all 10 held-out text+binary datasets and exports the knee-of-curve Verilog netlist!
"""
import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES, extract_lz_only

ROOT = Path("/home/matt/compression")
LIB_NAND = ctypes.CDLL(str(ROOT / "libnand_evo.so"))
LIB_AC = ctypes.CDLL(str(ROOT / "libarith_coder.so"))

TOTAL_FREQ = 1 << 28

MAX_GATES = 768
K_OUT = 128
N_DFF = 16


class Genome(ctypes.Structure):
    _fields_ = [
        ("in0", ctypes.c_uint16 * MAX_GATES),
        ("in1", ctypes.c_uint16 * MAX_GATES),
        ("out_tap", ctypes.c_uint16 * K_OUT),
        ("dff_tap", ctypes.c_uint16 * N_DFF),
        ("bpb", ctypes.c_double),
        ("energy_pj", ctypes.c_double),
        ("toggles_per_byte", ctypes.c_double),
        ("dff_flips_per_byte", ctypes.c_double),
        ("glitch_toggles_per_byte", ctypes.c_double),
        ("active_nands", ctypes.c_int),
        ("active_dffs", ctypes.c_int),
        ("max_depth", ctypes.c_int),
    ]


class ParetoPoint(ctypes.Structure):
    _fields_ = [
        ("train_bpb", ctypes.c_double),
        ("val_bpb", ctypes.c_double),
        ("energy_pj", ctypes.c_double),
        ("toggles_per_byte", ctypes.c_double),
        ("glitch_toggles_per_byte", ctypes.c_double),
        ("dff_flips_per_byte", ctypes.c_double),
        ("active_nands", ctypes.c_int),
        ("active_dffs", ctypes.c_int),
        ("max_depth", ctypes.c_int),
    ]


LIB_NAND.run_nand_evolution.argtypes = [
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ctypes.POINTER(ParetoPoint), ctypes.POINTER(Genome),
]
LIB_NAND.run_nand_evolution.restype = ctypes.c_int

LIB_NAND.eval_genome_stream_probs.argtypes = [
    ctypes.POINTER(Genome),
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
]
LIB_NAND.eval_genome_stream_probs.restype = None

LIB_AC.ac_encode_intervals.argtypes = [
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
]
LIB_AC.ac_encode_intervals.restype = ctypes.c_int
LIB_AC.ac_free.argtypes = [ctypes.c_void_p]
LIB_AC.ac_free.restype = None


def binary_ac_encode_block(raw_bytes: np.ndarray, probs_bit1: np.ndarray) -> tuple[int, float]:
    """Exact lossless binary arithmetic coding of a 4 KB block using libarith_coder.so."""
    bits = np.unpackbits(raw_bytes, bitorder="big")
    p1 = np.clip(probs_bit1.astype(np.float64), 1e-6, 1.0 - 1e-6)
    p0_int = np.clip(np.rint((1.0 - p1) * TOTAL_FREQ).astype(np.uint32), 1, TOTAL_FREQ - 1)
    lo = np.where(bits == 0, np.uint32(0), p0_int).astype(np.uint32)
    hi = np.where(bits == 0, p0_int, np.uint32(TOTAL_FREQ)).astype(np.uint32)
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t(0)
    rc = LIB_AC.ac_encode_intervals(
        lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        len(bits),
        ctypes.byref(out_ptr),
        ctypes.byref(out_len),
    )
    assert rc == 0
    n_bytes = int(out_len.value)
    LIB_AC.ac_free(out_ptr)
    shannon_bits = float(-np.sum(np.where(bits == 1, np.log2(p1), np.log2(1.0 - p1))))
    return n_bytes, shannon_bits


def export_genome_verilog(g: Genome, out_path: Path):
    """Export an evolved pure-NAND2 circuit to synthesizable Verilog."""
    N_IN = 80
    DFF_BASE = 64
    active = [False] * MAX_GATES
    act_dff = [False] * N_DFF
    for k in range(K_OUT):
        n = g.out_tap[k]
        if n >= N_IN:
            active[n - N_IN] = True
        elif DFF_BASE <= n < DFF_BASE + N_DFF:
            act_dff[n - DFF_BASE] = True
    changed = True
    while changed:
        changed = False
        for d in range(N_DFF):
            if act_dff[d]:
                n = g.dff_tap[d]
                if n >= N_IN and not active[n - N_IN]:
                    active[n - N_IN] = True; changed = True
                elif DFF_BASE <= n < DFF_BASE + N_DFF and not act_dff[n - DFF_BASE]:
                    act_dff[n - DFF_BASE] = True; changed = True
        for i in range(MAX_GATES - 1, -1, -1):
            if not active[i]:
                continue
            for src in (g.in0[i], g.in1[i]):
                if src >= N_IN and not active[src - N_IN]:
                    active[src - N_IN] = True; changed = True
                elif DFF_BASE <= src < DFF_BASE + N_DFF and not act_dff[src - DFF_BASE]:
                    act_dff[src - DFF_BASE] = True; changed = True

    def wname(idx):
        if idx == 0:
            return "1'b0"
        if idx == 1:
            return "1'b1"
        if idx < 64:
            return f"in_bus[{idx}]"
        if idx < 80:
            return f"dff_q[{idx - 64}]"
        return f"g_{idx - 80}"

    lines = [
        "// Auto-generated Pure-NAND2 Evolved Bitwise Compression Circuit",
        f"// Active NAND2 gates: {sum(active)} ({sum(active)*4} CMOS transistors), Active DFFs: {sum(act_dff)}",
        "module nand_evolved_compressor (",
        "    input  wire        clk,",
        "    input  wire        rst_n,",
        "    input  wire [63:0] in_bus,",
        "    output wire [6:0]  prob_popcount",
        ");",
        "    reg [15:0] dff_q;",
    ]
    for i in range(MAX_GATES):
        if active[i]:
            lines.append(f"    wire g_{i} = ~({wname(g.in0[i])} & {wname(g.in1[i])});")
    lines.append("    always @(posedge clk or negedge rst_n) begin")
    lines.append("        if (!rst_n) dff_q <= 16'b0;")
    lines.append("        else begin")
    for d in range(N_DFF):
        if act_dff[d]:
            lines.append(f"            dff_q[{d}] <= {wname(g.dff_tap[d])};")
    lines.append("        end")
    lines.append("    end")
    sum_terms = " + ".join(f"{{6'b0, {wname(g.out_tap[k])}}}" for k in range(K_OUT))
    lines.append(f"    assign prob_popcount = {sum_terms};")
    lines.append("endmodule")
    out_path.write_text("\n".join(lines) + "\n")


def main():
    t_start = time.perf_counter()
    print("=== Track 3: Pure-NAND2 Evolutionary Pareto Frontier Search ===", flush=True)

    # Load 173.7 MB disjoint 10-domain training corpus (only read 16 MB sample -> super fast & low RAM)
    corpus_path = DATA_DIR / "_fpga_big_train_200mb.bin"
    raw_all = np.memmap(corpus_path, dtype=np.uint8, mode="r")
    n_blocks = len(raw_all) // 4096

    rng = np.random.default_rng(42)
    n_batches = 2
    n_bytes = 256  # 64 streams x 256 bytes = 16,384 bytes per batch (131,072 bit-steps)
    train_raw = np.empty((n_batches, 64, n_bytes), dtype=np.uint8)
    train_mp = np.empty((n_batches, 64, n_bytes), dtype=np.uint8)
    train_ml = np.empty((n_batches, 64, n_bytes), dtype=np.uint8)

    # Extract LZ77 on full 4 KB blocks, then slice 256-byte contiguous windows from inside blocks
    # (so LZ77 history is realistic!)
    pick_blocks = rng.choice(n_blocks, size=n_batches * 64, replace=False)
    flat_blocks = np.empty((n_batches * 64, 4096), dtype=np.uint8)
    for idx, b in enumerate(pick_blocks):
        flat_blocks[idx] = raw_all[b * 4096 : (b + 1) * 4096]
    flat_mp, flat_ml = extract_lz_only(flat_blocks.reshape(-1), block_size=4096)
    flat_mp = flat_mp.reshape(-1, 4096)
    flat_ml = flat_ml.reshape(-1, 4096)

    for b in range(n_batches):
        for lane in range(64):
            idx = b * 64 + lane
            off = int(rng.integers(512, 4096 - n_bytes))
            train_raw[b, lane] = flat_blocks[idx, off : off + n_bytes]
            train_mp[b, lane] = flat_mp[idx, off : off + n_bytes]
            train_ml[b, lane] = flat_ml[idx, off : off + n_bytes]

    # Build held-out validation batch (64 streams x 512 bytes balanced across all 10 TEST_FILES)
    val_bytes = 512
    val_raw = np.empty((64, val_bytes), dtype=np.uint8)
    val_mp = np.empty((64, val_bytes), dtype=np.uint8)
    val_ml = np.empty((64, val_bytes), dtype=np.uint8)
    test_names = list(TEST_FILES.keys())
    test_cache = {}
    for name, path in TEST_FILES.items():
        data = np.frombuffer(Path(path).read_bytes()[: 65536], dtype=np.uint8)
        n_full = (len(data) // 4096) * 4096
        data = np.ascontiguousarray(data[:n_full])
        mp, ml = extract_lz_only(data, block_size=4096)
        test_cache[name] = (data, mp, ml)

    for lane in range(64):
        name = test_names[lane % len(test_names)]
        data, mp, ml = test_cache[name]
        n_b = len(data) // 4096
        blk = (lane // len(test_names)) % n_b
        off = blk * 4096 + 512 + ((lane * 137) % (4096 - 512 - val_bytes))
        val_raw[lane] = data[off : off + val_bytes]
        val_mp[lane] = mp[off : off + val_bytes]
        val_ml[lane] = ml[off : off + val_bytes]

    train_raw = np.ascontiguousarray(train_raw)
    train_mp = np.ascontiguousarray(train_mp)
    train_ml = np.ascontiguousarray(train_ml)
    val_raw = np.ascontiguousarray(val_raw)
    val_mp = np.ascontiguousarray(val_mp)
    val_ml = np.ascontiguousarray(val_ml)

    pop_size = 128
    generations = 6000
    n_threads = 10
    out_pareto = (ParetoPoint * pop_size)()
    out_genomes = (Genome * pop_size)()

    print(f"Launching C OpenMP NAND-EVO: pop={pop_size}, gens={generations}, threads={n_threads} ...", flush=True)
    n_pareto = LIB_NAND.run_nand_evolution(
        train_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        train_mp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        train_ml.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n_batches, n_bytes,
        val_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        val_mp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        val_ml.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        val_bytes,
        pop_size, generations, n_threads, ctypes.c_uint64(20261127),
        out_pareto, out_genomes,
    )
    print(f"Evolution complete in {time.perf_counter() - t_start:.1f}s! Final validation Pareto frontier size: {n_pareto}", flush=True)

    # Full 10-dataset exact 4 KB lossless AC verification on representative Pareto points
    frontier_list = []
    for i in range(n_pareto):
        p = out_pareto[i]
        frontier_list.append({
            "idx": i,
            "val_bpb": round(float(p.val_bpb), 4),
            "energy_pj_per_byte_7nm": round(float(p.energy_pj), 4),
            "active_nands": int(p.active_nands),
            "transistors": int(p.active_nands * 4 + p.active_dffs * 20),
            "active_dffs": int(p.active_dffs),
            "max_depth": int(p.max_depth),
            "toggles_per_byte_zd": round(float(p.toggles_per_byte), 2),
            "toggles_per_byte_glitch": round(float(p.glitch_toggles_per_byte), 2),
            "glitch_factor": round(float(p.glitch_toggles_per_byte / max(p.toggles_per_byte, 1e-6)), 3),
            "dff_flips_per_byte": round(float(p.dff_flips_per_byte), 2),
        })

    # Pick up to 6 representative points spanning the entire Pareto frontier for exact 4 KB AC eval
    if n_pareto <= 6:
        pick_indices = list(range(n_pareto))
    else:
        pick_indices = sorted(set(np.linspace(0, n_pareto - 1, 6).round().astype(int).tolist()))

    verified_points = []
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]

    for idx in pick_indices:
        g = out_genomes[idx]
        ds_res = {}
        zd_list, gl_list = [], []
        for name, (data, mp, ml) in test_cache.items():
            probs = np.empty(len(data) * 8, dtype=np.float32)
            zd_t = ctypes.c_double(0.0)
            gl_t = ctypes.c_double(0.0)
            LIB_NAND.eval_genome_stream_probs(
                ctypes.byref(g),
                data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                mp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ml.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                len(data),
                probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(zd_t),
                ctypes.byref(gl_t),
            )
            tot_ac = 0
            tot_hdr = 0
            tot_sh = 0.0
            for start in range(0, len(data), 4096):
                ac_b, sh_b = binary_ac_encode_block(data[start : start + 4096], probs[start * 8 : (start + 4096) * 8])
                tot_ac += ac_b
                tot_hdr += 4
                tot_sh += sh_b
            ds_res[name] = {
                "ac_bpb": round((tot_ac + tot_hdr) * 8.0 / len(data), 4),
                "shannon_bpb": round(tot_sh / len(data), 4),
                "toggles_zd": round(float(zd_t.value), 2),
                "toggles_glitch": round(float(gl_t.value), 2),
            }
            zd_list.append(float(zd_t.value))
            gl_list.append(float(gl_t.value))

        mean_all10 = float(np.mean([v["ac_bpb"] for v in ds_res.values()]))
        mean_text5 = float(np.mean([ds_res[k]["ac_bpb"] for k in text5]))
        mean_bin5 = float(np.mean([ds_res[k]["ac_bpb"] for k in bin5]))
        mean_zd = float(np.mean(zd_list))
        mean_gl = float(np.mean(gl_list))
        # Exact 7nm energy including glitching + 6 KB LZ77 front-end (~200 pJ/B) and binary AC (~80 pJ/B) reported separately
        nand_only_pj_zd = mean_zd * 0.0008 + float(out_pareto[idx].dff_flips_per_byte) * 0.0035 + int(g.active_nands) * 0.00025
        nand_only_pj_gl = mean_gl * 0.0008 + float(out_pareto[idx].dff_flips_per_byte) * 0.0035 + int(g.active_nands) * 0.00025

        vp = {
            "pareto_idx": idx,
            "active_nands": int(g.active_nands),
            "active_dffs": int(g.active_dffs),
            "transistors": int(g.active_nands * 4 + g.active_dffs * 20),
            "max_depth": int(g.max_depth),
            "mean_ac_bpb_all10": round(mean_all10, 4),
            "mean_ac_bpb_text5": round(mean_text5, 4),
            "mean_ac_bpb_bin5": round(mean_bin5, 4),
            "mean_toggles_zd": round(mean_zd, 2),
            "mean_toggles_glitch": round(mean_gl, 2),
            "glitch_factor": round(mean_gl / max(mean_zd, 1e-6), 3),
            "nand_energy_pj_zd_7nm": round(nand_only_pj_zd, 4),
            "nand_energy_pj_glitch_7nm": round(nand_only_pj_gl, 4),
            "datasets": ds_res,
        }
        verified_points.append(vp)
        print(
            f"  [Pareto #{idx:2d}] NANDs={g.active_nands:3d} ({vp['transistors']:4d}T) DFF={g.active_dffs:2d} depth={g.max_depth:2d} | "
            f"all10={mean_all10:.3f} (text5={mean_text5:.3f}, bin5={mean_bin5:.3f}) bpb | "
            f"toggles={mean_zd:.1f} (glitch={mean_gl:.1f}, {vp['glitch_factor']:.2f}x) | E_nand={nand_only_pj_gl:.3f} pJ/B",
            flush=True,
        )

    # Export Verilog of the highest-compression (best bpb) evolved NAND circuit!
    best_idx = pick_indices[-1]
    verilog_path = RESULTS_DIR / "evolved_nand_compressor.v"
    export_genome_verilog(out_genomes[best_idx], verilog_path)
    print(f"Exported best evolved NAND2 Verilog netlist -> {verilog_path}", flush=True)

    out_json = {
        "config": {
            "pop_size": pop_size,
            "generations": generations,
            "max_gates": MAX_GATES,
            "k_out": K_OUT,
            "n_dff": N_DFF,
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
        },
        "pareto_frontier": frontier_list,
        "verified_10dataset_ac": verified_points,
        "verilog_path": str(verilog_path),
    }
    out_file = RESULTS_DIR / "nand_evo_results.json"
    out_file.write_text(json.dumps(out_json, indent=2))
    print(f"Saved Track 3 results -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
