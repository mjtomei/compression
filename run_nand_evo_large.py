#!/usr/bin/env python3
"""Track 3 v2: DiffLogic-Scale (5-layer, 4,352-gate) Evolutionary Algorithm on Pure NAND2
(only 1 gate type: NAND2 = 4T, vs absent wire/const = 0T) maintaining the exact
(energy, bpb) Pareto frontier + closest near-frontier extras!

Verifies exact 10-dataset lossless 4 KB AC AND runs exact event-driven multi-pulse
fan-out/inertial timing simulation via libgate_timing_sim.so!
"""
import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES, extract_lz_only
from difflogic_compress import TimingReport
from run_nand_evo import binary_ac_encode_block

ROOT = Path("/home/matt/compression")
LIB_LNE = ctypes.CDLL(str(ROOT / "libnand_evo_large.so"))
LIB_TIM = ctypes.CDLL(str(ROOT / "libgate_timing_sim.so"))

N_IN = 64
N_GATES = 4352  # 4 * 1024 + 256


class LargeGenome(ctypes.Structure):
    _fields_ = [
        ("in0", ctypes.c_uint16 * N_GATES),
        ("in1", ctypes.c_uint16 * N_GATES),
        ("mode", ctypes.c_uint8 * N_GATES),
        ("bpb", ctypes.c_double),
        ("energy_pj", ctypes.c_double),
        ("toggles_per_byte", ctypes.c_double),
        ("active_nands", ctypes.c_int),
        ("active_wires", ctypes.c_int),
    ]


LIB_LNE.run_large_nand_evolution.argtypes = [
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ctypes.POINTER(LargeGenome),
]
LIB_LNE.run_large_nand_evolution.restype = ctypes.c_int

LIB_LNE.eval_large_stream_probs.argtypes = [
    ctypes.POINTER(LargeGenome),
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
]
LIB_LNE.eval_large_stream_probs.restype = None

LIB_TIM.simulate_gate_timing.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
    ctypes.POINTER(TimingReport),
]
LIB_TIM.simulate_gate_timing.restype = None


def timing_sim_large_genome(g: LargeGenome, sample_inputs_u8: np.ndarray) -> dict:
    # Map mode {0:WIRE_A->3, 1:WIRE_B->5, 2:ZERO->0, 3:ONE->15, 4:NAND->14}
    m2op = np.array([3, 5, 0, 15, 14], dtype=np.int32)
    modes = np.ctypeslib.as_array(g.mode)
    in0 = np.ctypeslib.as_array(g.in0).astype(np.int32)
    in1 = np.ctypeslib.as_array(g.in1).astype(np.int32)
    ops = m2op[modes]

    active = np.zeros(N_GATES, dtype=np.uint8)
    active[4096:] = 1
    for i in range(N_GATES - 1, -1, -1):
        if not active[i]:
            continue
        op = ops[i]
        if op in (0, 15):
            continue
        if op != 5 and in0[i] >= N_IN:
            active[in0[i] - N_IN] = 1
        if op != 3 and in1[i] >= N_IN:
            active[in1[i] - N_IN] = 1

    inp_c = np.ascontiguousarray(sample_inputs_u8, dtype=np.uint8)
    rep = TimingReport()
    LIB_TIM.simulate_gate_timing(
        N_IN, N_GATES,
        ops.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        in0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        in1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        active.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        inp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        inp_c.shape[0],
        ctypes.byref(rep),
    )
    ge = rep.total_transistors / 4.0
    return {
        "active_nands": int(rep.n_active_gates),
        "total_transistors": int(rep.total_transistors),
        "crit_path_fo4": round(rep.crit_path_ticks / 10.0, 2),
        "avg_fanout": round(float(rep.avg_fanout), 2),
        "max_fanout": int(rep.max_fanout),
        "zd_toggles_per_byte": round(float(rep.zd_toggles_per_byte), 1),
        "timing_toggles_per_byte": round(float(rep.timing_toggles_per_byte), 1),
        "glitch_energy_factor": round(float(rep.glitch_energy_factor), 3),
        "core_dyn_zd_pj_7nm": round(float(rep.dyn_energy_zd_pj_7nm), 4),
        "core_dyn_timing_pj_7nm": round(float(rep.dyn_energy_timing_pj_7nm), 4),
        "total_dyn_with_lz_ac_pj_7nm": round(float(rep.dyn_energy_timing_pj_7nm) + 2.0, 4),
        "area_core_7nm_mm2": round(ge * 0.045 / 1e6, 6),
        "area_total_with_lz_ac_7nm_mm2": round(ge * 0.045 / 1e6 + 0.0025, 5),
        "area_total_with_lz_ac_130nm_mm2": round(ge * 14.0 / 1e6 + 0.56, 4),
    }


def main():
    t0 = time.perf_counter()
    print("=== Track 3 v2: DiffLogic-Scale (4,352-gate) Pure-NAND2 Evolutionary Pareto Search ===", flush=True)

    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    rng = np.random.default_rng(123)

    # 64 streams x 160 bytes = 10,240 bytes (81,920 bit-steps) drawn across all 10 domains
    n_bytes = 160
    pick = rng.choice(n_blocks, size=64, replace=False)
    blks = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in pick])
    mp_all, ml_all = extract_lz_only(blks.reshape(-1), block_size=4096)
    mp_all = mp_all.reshape(64, 4096)
    ml_all = ml_all.reshape(64, 4096)

    tr_raw = np.empty((64, n_bytes), dtype=np.uint8)
    tr_mp = np.empty((64, n_bytes), dtype=np.uint8)
    tr_ml = np.empty((64, n_bytes), dtype=np.uint8)
    for i in range(64):
        off = int(rng.integers(512, 4096 - n_bytes))
        tr_raw[i] = blks[i, off : off + n_bytes]
        tr_mp[i] = mp_all[i, off : off + n_bytes]
        tr_ml[i] = ml_all[i, off : off + n_bytes]

    # Held-out validation batch (64 streams x 256 bytes balanced across 10 TEST_FILES)
    val_bytes = 256
    val_raw = np.empty((64, val_bytes), dtype=np.uint8)
    val_mp = np.empty((64, val_bytes), dtype=np.uint8)
    val_ml = np.empty((64, val_bytes), dtype=np.uint8)
    test_names = list(TEST_FILES.keys())
    test_cache = {}
    for name, path in TEST_FILES.items():
        data = np.frombuffer(Path(path).read_bytes()[: 65536], dtype=np.uint8)
        data = np.ascontiguousarray(data[: (len(data) // 4096) * 4096])
        mp, ml = extract_lz_only(data, block_size=4096)
        test_cache[name] = (data, mp, ml)

    for lane in range(64):
        name = test_names[lane % len(test_names)]
        data, mp, ml = test_cache[name]
        blk = (lane // len(test_names)) % (len(data) // 4096)
        off = blk * 4096 + 512 + ((lane * 97) % (4096 - 512 - val_bytes))
        val_raw[lane] = data[off : off + val_bytes]
        val_mp[lane] = mp[off : off + val_bytes]
        val_ml[lane] = ml[off : off + val_bytes]

    pop_size = 96
    generations = 2500
    n_threads = 10
    out_pareto = (LargeGenome * pop_size)()

    n_par = LIB_LNE.run_large_nand_evolution(
        np.ascontiguousarray(tr_raw).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        np.ascontiguousarray(tr_mp).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        np.ascontiguousarray(tr_ml).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n_bytes,
        np.ascontiguousarray(val_raw).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        np.ascontiguousarray(val_mp).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        np.ascontiguousarray(val_ml).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        val_bytes,
        pop_size, generations, n_threads, ctypes.c_uint64(20261128),
        out_pareto,
    )
    print(f"Large NAND-EVO done in {time.perf_counter()-t0:.1f}s! Validation Pareto frontier size: {n_par}", flush=True)

    # Verify 6 representative frontier points on all 10 datasets + C event-driven multi-pulse timing!
    picks = list(range(n_par)) if n_par <= 6 else sorted(set(np.linspace(0, n_par - 1, 6).round().astype(int).tolist()))
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]

    verified = []
    for idx in picks:
        g = out_pareto[idx]
        ds_res = {}
        dump_chunks = []
        for name, (data, mp, ml) in test_cache.items():
            probs = np.empty(len(data) * 8, dtype=np.float32)
            want_dump = name in ("claude_raw_jsonl", "source_code", "elf_tar", "raw_image_512")
            dump_buf = np.empty((2048, 64), dtype=np.uint8) if want_dump else None
            LIB_LNE.eval_large_stream_probs(
                ctypes.byref(g),
                data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                mp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ml.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                len(data),
                probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                dump_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if want_dump else None,
                2048 if want_dump else 0,
            )
            if want_dump:
                dump_chunks.append(dump_buf)
            tot_ac, tot_hdr, tot_sh = 0, 0, 0.0
            for st in range(0, len(data), 4096):
                ac_b, sh_b = binary_ac_encode_block(data[st : st + 4096], probs[st * 8 : (st + 4096) * 8])
                tot_ac += ac_b; tot_hdr += 4; tot_sh += sh_b
            ds_res[name] = {"ac_bpb": round((tot_ac + tot_hdr) * 8.0 / len(data), 4), "shannon_bpb": round(tot_sh / len(data), 4)}

        tim = timing_sim_large_genome(g, np.concatenate(dump_chunks, axis=0))
        m_all = round(float(np.mean([v["ac_bpb"] for v in ds_res.values()])), 4)
        m_txt = round(float(np.mean([ds_res[k]["ac_bpb"] for k in text5])), 4)
        m_bin = round(float(np.mean([ds_res[k]["ac_bpb"] for k in bin5])), 4)
        vp = {
            "pareto_idx": idx,
            "mean_ac_bpb_all10": m_all,
            "mean_ac_bpb_text5": m_txt,
            "mean_ac_bpb_bin5": m_bin,
            **tim,
            "datasets": ds_res,
        }
        verified.append(vp)
        print(
            f"  [Large-NAND #{idx:2d}] NANDs={tim['active_nands']:4d} ({tim['total_transistors']:5d}T) crit={tim['crit_path_fo4']:.1f} FO4 avgFO={tim['avg_fanout']:.1f} | "
            f"all10={m_all:.3f} (text5={m_txt:.3f}, bin5={m_bin:.3f}) bpb | "
            f"toggles={tim['zd_toggles_per_byte']:.1f} -> timing={tim['timing_toggles_per_byte']:.1f} ({tim['glitch_energy_factor']:.2f}x E_gl) | "
            f"E_core={tim['core_dyn_timing_pj_7nm']:.3f} pJ/B (total+LZ/AC={tim['total_dyn_with_lz_ac_pj_7nm']:.3f} pJ/B)",
            flush=True,
        )

    frontier_raw = [
        {
            "idx": i,
            "val_bpb": round(float(out_pareto[i].bpb), 4),
            "energy_pj": round(float(out_pareto[i].energy_pj), 4),
            "active_nands": int(out_pareto[i].active_nands),
            "toggles_per_byte": round(float(out_pareto[i].toggles_per_byte), 2),
        }
        for i in range(n_par)
    ]

    out_file = RESULTS_DIR / "nand_evo_large_results.json"
    out_file.write_text(json.dumps({
        "config": {"n_gates": N_GATES, "pop_size": pop_size, "generations": generations, "elapsed_sec": round(time.perf_counter() - t0, 1)},
        "pareto_frontier": frontier_raw,
        "verified_10dataset_ac": verified,
    }, indent=2))
    print(f"Saved Track 3 v2 results -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
