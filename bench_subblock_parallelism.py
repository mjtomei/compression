#!/usr/bin/env python3
"""Spawn-safe multi-process CPU Intra-4KB Parallel Sub-Block Benchmark on trained HashFormerV2!
Evaluates all 29 files (Silesia-12, Modern-7, Orig-10) x 8x4KB blocks x {4096, 2048, 1024, 512, 256} B
with bit-exact O(1) 1-Slot SRAM + libarith_coder.so Binary AC (both payload-only and header-included)."""
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

CKPT = "/home/matt/compression/results/HashFormerV2_6.7M_2L_SubLN_A5_Universal_Hard1.pt"
SUB_SIZES = [4096, 2048, 1024, 512, 256]
N_BLOCKS_4K = 8

_MODEL = None


def _init_worker():
    global _MODEL
    import torch
    from train_v2_canonical import HashFormerV2, PRESETS
    torch.set_num_threads(2)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = HashFormerV2(**PRESETS["6.7M_2L_SubLN"], act_bits=5)
    m.load_state_dict(sd["model"] if isinstance(sd, dict) and "model" in sd else sd, strict=True)
    m.eval()
    _MODEL = m


def _eval_one_file(args):
    import torch
    import torch.nn.functional as F
    from dwn_byte_lut6 import byte_probs_to_bit_probs
    from run_nand_evo import binary_ac_encode_block

    s_name, fname, fpath = args
    raw = np.frombuffer(Path(fpath).read_bytes(), dtype=np.uint8)
    nb4 = min(len(raw) // 4096, N_BLOCKS_4K)
    data = raw[: nb4 * 4096]
    out_pay, out_tot = {}, {}
    with torch.inference_mode():
        for sub_sz in SUB_SIZES:
            P = 4096 // sub_sz
            n_sub = nb4 * P
            chunks = data.reshape(n_sub, sub_sz)
            x_in = np.empty((n_sub, sub_sz), dtype=np.int64)
            x_in[:, 0] = 256
            x_in[:, 1:] = chunks[:, :-1]
            tot_pay_bits = 0.0
            for i in range(0, n_sub, 16):
                xb = torch.from_numpy(x_in[i:i + 16])
                yb = chunks[i:i + 16]
                logits, _, _, _ = _MODEL(xb, exact_sram=True, use_ckpt=False)
                probs = F.softmax(logits.float(), dim=-1).numpy()
                for bi in range(len(yb)):
                    ac_b, _ = binary_ac_encode_block(yb[bi], byte_probs_to_bit_probs(probs[bi], yb[bi]))
                    tot_pay_bits += ac_b * 8.0
            pay_bpb = tot_pay_bits / (nb4 * 4096.0)
            # Realistic framing header: 4B for single 4KB block; 2B per sub-block (length <= 4096 fits in 12b)
            hdr_bytes = 4 if P == 1 else (2 * P)
            tot_bpb = pay_bpb + (hdr_bytes * 8.0) / 4096.0
            out_pay[sub_sz] = round(pay_bpb, 4)
            out_tot[sub_sz] = round(tot_bpb, 4)
    return s_name, fname, out_pay, out_tot


def main():
    from train_v2_canonical import SILESIA_DIR, BENCH_V2_DIR
    from delta_ternary_bench import TEST_FILES

    t0 = time.perf_counter()
    suites = {
        "silesia12": {p.name: str(p) for p in sorted(SILESIA_DIR.iterdir()) if p.is_file()},
        "modern7": {p.stem.replace("heldout_", ""): str(p) for p in sorted(BENCH_V2_DIR.glob("heldout_*.bin"))},
        "orig10": {k: str(v) for k, v in TEST_FILES.items()},
    }
    jobs = [(s, f, p) for s, fm in suites.items() for f, p in fm.items()]
    results = {sz: {k: {} for k in suites} for sz in SUB_SIZES}
    payload_res = {sz: {k: {} for k in suites} for sz in SUB_SIZES}

    print(f"Launching 10 spawn workers across {len(jobs)} files...", flush=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=10, mp_context=ctx, initializer=_init_worker) as ex:
        done = 0
        for s_name, fname, op, ot in ex.map(_eval_one_file, jobs):
            done += 1
            for sz in SUB_SIZES:
                payload_res[sz][s_name][fname] = op[sz]
                results[sz][s_name][fname] = ot[sz]
            if done % 5 == 0 or done == len(jobs):
                print(
                    f"  [{done:2d}/{len(jobs)}] {s_name}/{fname}: "
                    f"4K={ot[4096]:.3f} 2K={ot[2048]:.3f} 1K={ot[1024]:.3f} 512B={ot[512]:.3f} 256B={ot[256]:.3f} "
                    f"({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    summary = {}
    print("\n=== INTRA-4KB PARALLEL SUB-BLOCK BENCHMARK (6.7M_2L_SubLN, Exact 1-Slot AC, 8x4KB x 29 files) ===")
    print(f"{'Sub-Block':>10s} | {'Par P':>5s} | {'Hdr/4KB':>7s} | {'Silesia-12':>10s} | {'Modern-7':>10s} | {'Orig-10':>10s} | {'Avg29 (Pay)':>11s} | {'Avg29 (+Hdr)':>12s} | {'Delta':>7s}")
    base_tot = None
    for sub_sz in SUB_SIZES:
        P = 4096 // sub_sz
        hdr = 4 if P == 1 else 2 * P
        s_m = float(np.mean(list(results[sub_sz]["silesia12"].values())))
        m_m = float(np.mean(list(results[sub_sz]["modern7"].values())))
        o_m = float(np.mean(list(results[sub_sz]["orig10"].values())))
        all_tot = [v for s in suites for v in results[sub_sz][s].values()]
        all_pay = [v for s in suites for v in payload_res[sub_sz][s].values()]
        avg_t = float(np.mean(all_tot))
        avg_p = float(np.mean(all_pay))
        if base_tot is None:
            base_tot = avg_t
        print(f"{sub_sz:8d} B | {P:4d}x | {hdr:5d} B | {s_m:10.4f} | {m_m:10.4f} | {o_m:10.4f} | {avg_p:11.4f} | {avg_t:12.4f} | {avg_t - base_tot:+7.4f}")
        summary[str(sub_sz)] = {
            "parallelism_per_4kb": P,
            "header_bytes_per_4kb": hdr,
            "silesia12_bpb": round(s_m, 4),
            "modern7_bpb": round(m_m, 4),
            "orig10_bpb": round(o_m, 4),
            "avg29_payload_bpb": round(avg_p, 4),
            "avg29_total_bpb": round(avg_t, 4),
            "delta_vs_4096": round(avg_t - base_tot, 4),
            "per_suite": results[sub_sz],
        }
    out_p = Path("/home/matt/compression/results/subblock_parallelism_6.7M_2L_SubLN.json")
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_p} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
