#!/usr/bin/env python3
"""End-to-End Pipeline: Trained DWN_Byte_LUT6 (.npz) -> 32-Thread Memetic Evolution
on windows-wsl (`evo_dwn_byte.c` in BOTH 'boost' and 'pareto' modes) -> Exact 10-Dataset
Lossless 4 KB Arithmetic Coding Verification + Yosys/ABC Standard-Cell Synthesis!
"""
import argparse
import json
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from delta_ternary_bench import RESULTS_DIR, TEST_FILES, extract_lz_only
from dwn_byte_lut6 import DWNByteCompressor, eval_byte_dwn_10datasets

ROOT = Path("/home/matt/compression")


def pack_npz_to_bin(npz_path: Path, out_bin: Path):
    d = np.load(npz_path)
    ws = [len(d[f"l{l}_tt"]) for l in (1, 2, 3, 4)]
    gb = int(d["group_byte"][0])
    gp = int(d["group_ptr"][0])
    bs = float(d["byte_scale"][0])
    ps = d["ptr_scales"].astype(np.float32)
    bb = d["byte_bias"].astype(np.float32)

    with open(out_bin, "wb") as f:
        f.write(struct.pack("<6i", ws[0], ws[1], ws[2], ws[3], gb, gp))
        f.write(struct.pack("<f", bs))
        f.write(ps.tobytes())
        f.write(bb.tobytes())
        for l in (1, 2, 3, 4):
            conn = d[f"l{l}_conn"].astype(np.int32)
            tt = d[f"l{l}_tt"].astype(np.uint8)  # (W, 64)
            # Pack 64 binary entries into uint64 bitmask (bit b = entry b)
            bits = np.zeros(len(tt), dtype=np.uint64)
            for b in range(64):
                bits |= (tt[:, b].astype(np.uint64) << np.uint64(b))
            f.write(conn.tobytes())
            f.write(bits.tobytes())


def load_bin_into_model(bin_path: Path) -> tuple[DWNByteCompressor, dict]:
    with open(bin_path, "rb") as f:
        w0, w1, w2, w3, gb, gp = struct.unpack("<6i", f.read(24))
        bs = struct.unpack("<f", f.read(4))[0]
        ps = np.frombuffer(f.read(16), dtype=np.float32).copy()
        bb = np.frombuffer(f.read(1024), dtype=np.float32).copy()
        conns, tts = [], []
        for w in (w0, w1, w2, w3):
            conn = np.frombuffer(f.read(w * 6 * 4), dtype=np.int32).reshape(w, 6).copy()
            bits = np.frombuffer(f.read(w * 8), dtype=np.uint64).copy()
            tt = np.zeros((w, 64), dtype=np.uint8)
            for b in range(64):
                tt[:, b] = ((bits >> np.uint64(b)) & np.uint64(1)).astype(np.uint8)
            conns.append(conn)
            tts.append(tt)

    model = DWNByteCompressor(hidden_widths=(w0, w1, w2), group_byte=gb, group_ptr=gp).cuda()
    with torch.no_grad():
        for lyr, conn, tt in zip((model.l1, model.l2, model.l3, model.l4), conns, tts):
            lyr.conn.copy_(torch.from_numpy(conn).long().cuda())
            # Exact discrete sign (+1.0 for 1, -1.0 for 0)
            lyr.lut.copy_(torch.from_numpy(np.where(tt > 0, 1.0, -1.0).astype(np.float32)).cuda())
        model.byte_scale.copy_(torch.tensor(bs, device="cuda"))
        model.ptr_scales.copy_(torch.from_numpy(ps).cuda())
        model.byte_bias.copy_(torch.from_numpy(bb).cuda())

    npz_dict = {
        "l1_conn": conns[0], "l1_tt": tts[0],
        "l2_conn": conns[1], "l2_tt": tts[1],
        "l3_conn": conns[2], "l3_tt": tts[2],
        "l4_conn": conns[3], "l4_tt": tts[3],
        "byte_scale": np.array([bs], dtype=np.float32),
        "ptr_scales": ps,
        "byte_bias": bb,
        "group_byte": np.array([gb], dtype=np.int32),
        "group_ptr": np.array([gp], dtype=np.int32),
    }
    return model, npz_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gens", type=int, default=400)
    ap.add_argument("--wsl_only", action="store_true", help="Run WSL evolution & pull binaries without touching local GPU")
    ap.add_argument("--eval_only", action="store_true", help="Verify already-pulled evolved binaries on 10 datasets")
    args = ap.parse_args()

    t0 = time.perf_counter()
    seed_bin = RESULTS_DIR / f"{args.tag}_seed.bin"
    if not args.eval_only:
        pack_npz_to_bin(Path(args.npz), seed_bin)
        print(f"Packed {args.npz} -> {seed_bin.name} ({seed_bin.stat().st_size/1e6:.2f} MB)", flush=True)

        for lf, rf in [(ROOT / "evo_dwn_byte.c", "nand_evo/evo_dwn_byte.c"), (seed_bin, f"nand_evo/{args.tag}_seed.bin")]:
            subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
                 "windows-wsl", f"wsl -d Ubuntu-24.04 --cd ~ -- tee {rf}"],
                input=lf.read_bytes(), stdout=subprocess.DEVNULL, check=True,
            )

        bash = f"""
set -e
cd ~/nand_evo
gcc -O3 -march=native -fopenmp -o evo_dwn_byte evo_dwn_byte.c -lm
./evo_dwn_byte {args.tag}_seed.bin multipack512k.bin {args.gens} 0.00 {args.tag}_boost
./evo_dwn_byte {args.tag}_seed.bin multipack512k.bin {args.gens} 0.45 {args.tag}_pareto
"""
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
             "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
            input=bash.encode(), check=True,
        )

        for mode in ("boost", "pareto"):
            r_j = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
                 "windows-wsl", f"wsl -d Ubuntu-24.04 --cd ~ -- cat nand_evo/{args.tag}_{mode}_summary.json"],
                capture_output=True, text=True, check=True,
            )
            (RESULTS_DIR / f"{args.tag}_{mode}_summary.json").write_text(r_j.stdout)
            r_b = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
                 "windows-wsl", f"wsl -d Ubuntu-24.04 --cd ~ -- cat nand_evo/{args.tag}_{mode}_best.bin"],
                capture_output=True, check=True,
            )
            (RESULTS_DIR / f"{args.tag}_{mode}_best.bin").write_bytes(r_b.stdout)
        if args.wsl_only:
            print(f"Finished WSL evolution & pulled binaries for {args.tag} in {time.perf_counter()-t0:.1f}s!", flush=True)
            return

    torch.cuda.set_per_process_memory_fraction(0.28)
    test_data = {}
    for name, path in TEST_FILES.items():
        raw = Path(path).read_bytes()[: 65536]
        arr = np.array(np.frombuffer(raw, dtype=np.uint8)[: (len(raw) // 4096) * 4096], copy=True)
        mp, ml = extract_lz_only(arr, block_size=4096)
        test_data[name] = (arr, mp, ml)

    out = {"source_npz": args.npz, "tag": args.tag, "modes": {}}
    for mode in ("boost", "pareto"):
        loc_bin = RESULTS_DIR / f"{args.tag}_{mode}_best.bin"
        loc_sum = json.loads((RESULTS_DIR / f"{args.tag}_{mode}_summary.json").read_text())
        model, npz_d = load_bin_into_model(loc_bin)
        np.savez_compressed(RESULTS_DIR / f"{args.tag}_{mode}_lut6.npz", **npz_d)
        ver = eval_byte_dwn_10datasets(model, test_data)
        out["modes"][mode] = {
            "evo_summary": loc_sum,
            "verified_10ds": ver,
        }
        print(
            f"==> [{args.tag}_{mode}] 10-DS LOSSLESS 4KB AC | active_LUT6={ver['active_lut6']:,} "
            f"({ver['asic_gate_equivalents']/1e3:.1f} kGE, 7nm={ver['area_total_with_lz_ac_7nm_mm2']:.4f} mm²) | "
            f"all10={ver['mean_ac_bpb_all10']:.4f} (text5={ver['mean_ac_bpb_text5']:.4f}, bin5={ver['mean_ac_bpb_bin5']:.4f}) bpb | "
            f"toggles={ver['mean_lut_toggles_per_byte']:.0f}/B | E_total={ver['total_dyn_with_lz_ac_pj_7nm']:.1f} pJ/B (7nm)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_json = RESULTS_DIR / f"{args.tag}_evo_verified.json"
    out_json.write_text(json.dumps(out, indent=2))
    print(f"Saved evolved DWN-Byte verified results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
