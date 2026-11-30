#!/usr/bin/env python3
"""Orchestrator for running Gate-Binned MAP-Elites + 4-Cut Rewriting Pure-NAND2 Evolution
remotely on the 32-thread AMD Ryzen 9 5950X (windows-wsl), then pulling back the evolved
bin champions and running exact 10-dataset lossless 4 KB AC + C event-driven multi-pulse
timing simulation (libgate_timing_sim.so) locally!
"""
import ctypes
import json
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES, extract_lz_only
from difflogic_compress import TimingReport
from run_nand_evo import binary_ac_encode_block

ROOT = Path("/home/matt/compression")
LIB_TIM = ctypes.CDLL(str(ROOT / "libgate_timing_sim.so"))
LIB_LNE = ctypes.CDLL(str(ROOT / "libnand_evo_large.so"))

N_IN = 64
N_GATES = 4352
N_BINS = 12


class MapElitesGenome(ctypes.Structure):
    _fields_ = [
        ("in0", ctypes.c_uint16 * N_GATES),
        ("in1", ctypes.c_uint16 * N_GATES),
        ("mode", ctypes.c_uint8 * N_GATES),
        ("bpb", ctypes.c_double),
        ("energy_pj", ctypes.c_double),
        ("toggles_per_byte", ctypes.c_double),
        ("active_nands", ctypes.c_int),
        ("rewrites_saved", ctypes.c_int),
    ]


LIB_TIM.simulate_gate_timing.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
    ctypes.POINTER(TimingReport),
]
LIB_TIM.simulate_gate_timing.restype = None


def ssh_wsl(bash_script: str, stdin_bytes: bytes | None = None, capture: bool = False):
    cmd = [
        "ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
        "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s",
    ]
    if stdin_bytes is not None:
        # Use base64-free binary transfer via command arg when sending binary payload
        raise RuntimeError("Use ssh_wsl_exec for binary pipes")
    return subprocess.run(cmd, input=bash_script.encode(), capture_output=capture, check=True)


def eval_champ_exact(g: MapElitesGenome, test_cache: dict):
    """Exact Python/C evaluation of a MAP-Elites bin champion on all 10 datasets + event-driven timing!"""
    # Reuse libnand_evo_large's eval_large_stream_probs (identical struct prefix in0/in1/mode!)
    # Wait: LargeGenome has active_wires at end, MapElitesGenome has rewrites_saved — exact same layout!
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]

    from run_nand_evo_large import LargeGenome
    lg = LargeGenome()
    ctypes.memmove(ctypes.byref(lg), ctypes.byref(g), ctypes.sizeof(LargeGenome))

    ds_res = {}
    dump_chunks = []
    for name, (data, mp, ml) in test_cache.items():
        probs = np.empty(len(data) * 8, dtype=np.float32)
        want_dump = name in ("claude_raw_jsonl", "source_code", "elf_tar", "raw_image_512")
        dump_buf = np.empty((2048, 64), dtype=np.uint8) if want_dump else None
        LIB_LNE.eval_large_stream_probs(
            ctypes.byref(lg),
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

    # Run C event-driven multi-pulse fan-out/inertial timing sim!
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

    inp_c = np.ascontiguousarray(np.concatenate(dump_chunks, axis=0), dtype=np.uint8)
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
        "core_dyn_timing_pj_7nm": round(float(rep.dyn_energy_timing_pj_7nm), 4),
        "total_dyn_with_lz_ac_pj_7nm": round(float(rep.dyn_energy_timing_pj_7nm) + 2.0, 4),
        "area_total_with_lz_ac_7nm_mm2": round(ge * 0.045 / 1e6 + 0.0025, 5),
        "mean_ac_bpb_all10": round(float(np.mean([v["ac_bpb"] for v in ds_res.values()])), 4),
        "mean_ac_bpb_text5": round(float(np.mean([ds_res[k]["ac_bpb"] for k in text5])), 4),
        "mean_ac_bpb_bin5": round(float(np.mean([ds_res[k]["ac_bpb"] for k in bin5])), 4),
        "datasets": ds_res,
    }


def main():
    t0 = time.perf_counter()
    print("=== Packing 10-Domain Training & Validation Data for windows-wsl (Ryzen 9 5950X, 32T) ===", flush=True)

    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    rng = np.random.default_rng(777)

    tr_bytes = 256  # 64 streams x 256 bytes = 16,384 bytes (131,072 bit-steps) across all 10 domains!
    pick = rng.choice(n_blocks, size=64, replace=False)
    blks = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in pick])
    mp_all, ml_all = extract_lz_only(blks.reshape(-1), block_size=4096)
    mp_all = mp_all.reshape(64, 4096)
    ml_all = ml_all.reshape(64, 4096)

    tr_raw = np.empty((64, tr_bytes), dtype=np.uint8)
    tr_mp = np.empty((64, tr_bytes), dtype=np.uint8)
    tr_ml = np.empty((64, tr_bytes), dtype=np.uint8)
    for i in range(64):
        off = int(rng.integers(512, 4096 - tr_bytes))
        tr_raw[i] = blks[i, off : off + tr_bytes]
        tr_mp[i] = mp_all[i, off : off + tr_bytes]
        tr_ml[i] = ml_all[i, off : off + tr_bytes]

    val_bytes = 256
    val_raw = np.empty((64, val_bytes), dtype=np.uint8)
    val_mp = np.empty((64, val_bytes), dtype=np.uint8)
    val_ml = np.empty((64, val_bytes), dtype=np.uint8)
    test_names = list(TEST_FILES.keys())
    test_cache = {}
    for name, path in TEST_FILES.items():
        data = np.array(np.frombuffer(Path(path).read_bytes()[: 65536], dtype=np.uint8), copy=True)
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

    pack_path = RESULTS_DIR / "nand_mapelites_pack.bin"
    with open(pack_path, "wb") as f:
        f.write(struct.pack("<4i", tr_bytes, val_bytes, len(test_names), 0))
        f.write(tr_raw.tobytes()); f.write(tr_mp.tobytes()); f.write(tr_ml.tobytes())
        f.write(val_raw.tobytes()); f.write(val_mp.tobytes()); f.write(val_ml.tobytes())

    # Transfer nand_mapelites.c and pack.bin to windows-wsl ~/nand_evo/ via clean base64-free ssh pipes
    print("Syncing source & 96 KB binary data pack to windows-wsl:~/nand_evo/ ...", flush=True)
    ssh_wsl("mkdir -p ~/nand_evo")
    for local_f, remote_f in [(ROOT / "nand_mapelites.c", "nand_evo/nand_mapelites.c"), (pack_path, "nand_evo/pack.bin")]:
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
             "windows-wsl", f"wsl -d Ubuntu-24.04 --cd ~ -- tee {remote_f}"],
            input=local_f.read_bytes(), stdout=subprocess.DEVNULL, check=True,
        )

    # Compile & run 4,000 generations on 28 threads of Ryzen 9 5950X!
    print("Compiling & running 4,000 gens on 28 threads of AMD Ryzen 9 5950X (windows-wsl)...", flush=True)
    ssh_wsl("""
set -e
cd ~/nand_evo
gcc -O3 -march=native -fopenmp -o nand_mapelites nand_mapelites.c -lm
./nand_mapelites pack.bin 4000 28 out_me
""")

    # Pull back out_me_summary.json, out_me_champs.bin, out_me_best.v
    for remote_f, local_f in [
        ("nand_evo/out_me_summary.json", RESULTS_DIR / "nand_mapelites_wsl_summary.json"),
        ("nand_evo/out_me_champs.bin", RESULTS_DIR / "nand_mapelites_champs.bin"),
        ("nand_evo/out_me_best.v", RESULTS_DIR / "nand_mapelites_best.v"),
    ]:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
             "windows-wsl", f"wsl -d Ubuntu-24.04 --cd ~ -- cat {remote_f}"],
            capture_output=True, check=True,
        )
        local_f.write_bytes(r.stdout)

    # Run exact 10-dataset lossless 4 KB AC + C event-driven multi-pulse timing on EVERY bin champion!
    print("\n=== Local Exact 10-Dataset Lossless AC + C Event-Driven Timing on All 12 MAP-Elites Bins ===", flush=True)
    raw_ch = (RESULTS_DIR / "nand_mapelites_champs.bin").read_bytes()
    valid_arr = np.frombuffer(raw_ch[: N_BINS * 4], dtype=np.int32)
    champs_buf = raw_ch[N_BINS * 4 :]
    g_sz = ctypes.sizeof(MapElitesGenome)
    wsl_sum = json.loads((RESULTS_DIR / "nand_mapelites_wsl_summary.json").read_text())

    verified_bins = []
    for b in range(N_BINS):
        if not valid_arr[b]:
            continue
        g = MapElitesGenome.from_buffer_copy(champs_buf[b * g_sz : (b + 1) * g_sz])
        res = eval_champ_exact(g, test_cache)
        res["bin"] = b
        verified_bins.append(res)
        print(
            f"  [Bin {b:2d}] NANDs={res['active_nands']:4d} ({res['total_transistors']:5d}T) crit={res['crit_path_fo4']:4.1f} FO4 avgFO={res['avg_fanout']:.1f} | "
            f"all10={res['mean_ac_bpb_all10']:.3f} (text5={res['mean_ac_bpb_text5']:.3f}, bin5={res['mean_ac_bpb_bin5']:.3f}) bpb | "
            f"toggles={res['zd_toggles_per_byte']:6.1f} -> timing={res['timing_toggles_per_byte']:6.1f} ({res['glitch_energy_factor']:.2f}x E_gl) | "
            f"E_core={res['core_dyn_timing_pj_7nm']:.3f} pJ/B (total+LZ/AC={res['total_dyn_with_lz_ac_pj_7nm']:.3f} pJ/B)",
            flush=True,
        )

    out_json = {
        "wsl_summary": wsl_sum,
        "elapsed_total_sec": round(time.perf_counter() - t0, 1),
        "verified_bins": verified_bins,
        "verilog_path": str(RESULTS_DIR / "nand_mapelites_best.v"),
    }
    out_file = RESULTS_DIR / "nand_mapelites_results.json"
    out_file.write_text(json.dumps(out_json, indent=2))
    print(f"Saved MAP-Elites + 4-Cut results -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
