#!/usr/bin/env python3
"""
MATT END-TO-END SILICON-TO-ARCH STEP 1 — REAL BSIM4 BIST CHIP-DIE SAMPLING
Runs on idle legion-wsl (16 workers, nice -n 15, num_threads=1, zero GPU, 0% load on windows-wsl!):
- 3 Fixed-Rail NO-AVFS Operating Points (55C, hardened 1-gate OR2 anti-aliasing, real -5 mV PSM Mission IR Droop):
    * 0.70V: T_clk = 253 ps (3.95 GHz), BIST guardband = +20 ps
    * 0.55V: T_clk = 545 ps (1.83 GHz), BIST guardband = +35 ps
    * 0.50V: T_clk = 861 ps (1.16 GHz), BIST guardband = +80 ps
- 23 Real Physical Chip Dies per Voltage (69 dies total!):
    * K = 20 random physical dies: correlated die-level (z_gn, z_gp) ~ N(0, I_2) (15 mV indep N/P global Vth)
    * 1 explicit Nominal die (0.0s: z_gn=0, z_gp=0)
    * 1 explicit Slow +2.5s corner die (z_gn=+1.7678, z_gp=-1.7678)
    * 1 explicit Slow +3.0s corner die (z_gn=+2.1213, z_gp=-2.1213)
- On EVERY die, simulates 384 real physical matvec output rows DIRECTLY through 272-FinFET ngspice-42 BSIM4
  Dual-Speed BIST + FT_BootClamp (shared die global Vth + independent 272-FinFET Pelgrom local Vth per row!),
  mapping directly to ALL 5 models via nested prefixes:
    U0 (d=96), D1 (d=128), D2 (d=192), D3 (d=256), D5 (d=384)
  Total: 69 dies x 384 rows = 26,496 real 10.5-cycle 272-FinFET BSIM4 BIST transients!
"""
import concurrent.futures as cf
import json, math, os, random, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

sys.path.insert(0, "/home/matt/b2_bootclamp_spice")
import run_b2_highn_upgrade as hn

OUT_RAW = Path("/home/matt/b2_bootclamp_spice/results/b2_chip_die_sampling_raw.json")
OUT_RAW.parent.mkdir(parents=True, exist_ok=True)

MODEL_DIMS = {"U0": 96, "D1": 128, "D2": 192, "D3": 256, "D5": 384}
N_ROWS_PER_DIE = 384

def main():
    t0 = time.time()
    op_points = [
        ("0.70V", 0.70, 55.0, 0.253, 20.0, 5.0),
        ("0.55V", 0.55, 55.0, 0.545, 35.0, 5.0),
        ("0.50V", 0.50, 55.0, 0.861, 80.0, 5.0),
    ]

    db = {
        "meta": {
            "host": "legion-wsl",
            "max_workers": 16,
            "simulator": "ngspice-42 (BSIM4 v4.8.2 calibrated ASAP7 7nm SLVT FinFETs, 272 FinFETs/row)",
            "circuit": "Extracted wg_w1_bitpar_p4_48x96_u60 critical row + %33 u0_gpu_w1_r0_c0_bootclamp Dual-Speed Self-Compare BIST + 1-gate OR2 anti-aliasing + voltage-scaled BIST guardband + real -5 mV PSM Mission-Mode IR Droop",
            "models_d": MODEL_DIMS,
            "n_random_dies_per_voltage": 20,
            "explicit_corner_dies": ["nominal_0p0s", "slow_2p5s", "slow_3p0s"],
            "n_rows_simulated_per_die": N_ROWS_PER_DIE,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "operating_points": {},
    }

    with cf.ProcessPoolExecutor(max_workers=16) as pool:
        for oi, (vlabel, vdd, temp_c, tclk_ns, gb_ps, droop_mv) in enumerate(op_points):
            tv0 = time.time()
            body, flist, meta = hn.build_hardened_bist_circuit(
                vdd, temp_c, tclk_ns, gb_ps=gb_ps, mission_droop_mv=droop_mv, include_stuck_at_fix=True
            )
            M = len(flist)

            # Construct the 23 chip dies for this operating point (reproducible die global Vth draws)
            rng_die = random.Random(900000 + oi * 10000)
            die_defs = []
            for di in range(20):
                z_gn = rng_die.gauss(0.0, 1.0)
                z_gp = rng_die.gauss(0.0, 1.0)
                # Signed slowness projection along slow axis (+z_gn - z_gp)/sqrt(2)
                z_slow_proj = (z_gn - z_gp) / math.sqrt(2.0)
                die_defs.append({
                    "die_id": f"die_{di:02d}", "kind": "random_physical",
                    "z_gn": round(z_gn, 4), "z_gp": round(z_gp, 4),
                    "z_global_slow_sigma": round(z_slow_proj, 4),
                })
            # 3 explicit reference/corner dies
            die_defs.append({"die_id": "nominal_0p0s", "kind": "explicit_corner", "z_gn": 0.0, "z_gp": 0.0, "z_global_slow_sigma": 0.0})
            z25 = 2.5 / math.sqrt(2.0)
            die_defs.append({"die_id": "slow_2p5s", "kind": "explicit_corner", "z_gn": round(z25, 4), "z_gp": round(-z25, 4), "z_global_slow_sigma": 2.5})
            z30 = 3.0 / math.sqrt(2.0)
            die_defs.append({"die_id": "slow_3p0s", "kind": "explicit_corner", "z_gn": round(z30, 4), "z_gp": round(-z30, 4), "z_global_slow_sigma": 3.0})

            dies_out = []
            total_esc_v = 0
            total_leak_v = 0
            for d_idx, ddef in enumerate(die_defs):
                z_gn, z_gp = ddef["z_gn"], ddef["z_gp"]
                rng_r = random.Random(9500000 + oi * 100000 + d_idx * 1000)
                specs = [(z_gn, z_gp, [rng_r.gauss(0.0, 1.0) for _ in range(M)]) for _ in range(N_ROWS_PER_DIE)]

                # Distribute 384 rows as 12 batches of 32 across 16 workers
                chunks = [specs[i:i + 32] for i in range(0, N_ROWS_PER_DIE, 32)]
                tasks = [(body, flist, meta, ch) for ch in chunks]
                row_res = []
                for ch_res in pool.map(hn.run_batched_trials, tasks):
                    row_res.extend(ch_res)

                clamp_bits = [1 if r["clamped"] else 0 for r in row_res]
                tds = [r["td_ps"] for r in row_res if r["td_ps"] is not None]
                n_esc = sum(1 for r in row_res if r["escape"])
                n_sleak = sum(1 for r in row_res if r["clamped"] and r["ym"] > 0.08 * meta["vdd_miss"])
                total_esc_v += n_esc
                total_leak_v += n_sleak

                per_model_counts = {}
                for mname, ddim in MODEL_DIMS.items():
                    sub_bits = clamp_bits[:ddim]
                    nc = sum(sub_bits)
                    per_model_counts[mname] = {
                        "d": ddim,
                        "n_clamped": nc,
                        "clamp_rate_pct": round(100.0 * nc / ddim, 3),
                        "clamped_row_indices": [i for i, b in enumerate(sub_bits) if b == 1],
                    }

                d_rec = dict(ddef)
                d_rec.update({
                    "td_row_mean_ps": round(sum(tds) / len(tds), 2) if tds else None,
                    "td_row_max_ps": round(max(tds), 2) if tds else None,
                    "n_clamped_384": sum(clamp_bits),
                    "clamp_rate_384_pct": round(100.0 * sum(clamp_bits) / N_ROWS_PER_DIE, 3),
                    "n_mission_escapes": n_esc,
                    "n_steady_clamp_leaks": n_sleak,
                    "clamp_en_bitmap_384": clamp_bits,
                    "per_model": per_model_counts,
                })
                dies_out.append(d_rec)

            # Summary stats across the K=20 random dies + explicit corners
            rand_dies = [d for d in dies_out if d["kind"] == "random_physical"]
            rand_sorted = sorted(rand_dies, key=lambda x: (x["n_clamped_384"], x["z_global_slow_sigma"]))
            med_die = rand_sorted[len(rand_sorted) // 2]
            p95_die = rand_sorted[int(math.ceil(0.95 * len(rand_sorted))) - 1]
            max_die = rand_sorted[-1]
            nom_die = next(d for d in dies_out if d["die_id"] == "nominal_0p0s")
            s25_die = next(d for d in dies_out if d["die_id"] == "slow_2p5s")
            s30_die = next(d for d in dies_out if d["die_id"] == "slow_3p0s")

            db["operating_points"][vlabel] = {
                "vdd_v": vdd, "temp_c": temp_c,
                "tclk_ps": round(tclk_ns * 1e3, 1),
                "fmax_ghz": round(1.0 / tclk_ns, 3),
                "bist_guardband_ps": gb_ps,
                "t_bist_ps": round(tclk_ns * 1e3 - gb_ps, 1),
                "mission_ir_droop_mv": droop_mv,
                "total_rows_simulated": len(dies_out) * N_ROWS_PER_DIE,
                "total_mission_escapes": total_esc_v,
                "total_steady_clamp_leaks": total_leak_v,
                "representative_die_ids": {
                    "nominal_0p0s": nom_die["die_id"],
                    "random_median": med_die["die_id"],
                    "random_p95": p95_die["die_id"],
                    "random_worst": max_die["die_id"],
                    "explicit_slow_2p5s": s25_die["die_id"],
                    "explicit_slow_3p0s": s30_die["die_id"],
                },
                "dies": dies_out,
                "wall_sec": round(time.time() - tv0, 1),
            }
            OUT_RAW.write_text(json.dumps(db, indent=2))
            print(
                f"[{vlabel} | Tclk={tclk_ns*1e3:.0f}ps gb=+{gb_ps:.0f}ps] 23 dies x 384 rows = 8,832 BSIM4 trials | "
                f"escapes={total_esc_v}/8832 leaks={total_leak_v}/8832 | "
                f"D5(384) clamped: nom={nom_die['n_clamped_384']}, rand_med={med_die['n_clamped_384']}, "
                f"rand_P95={p95_die['n_clamped_384']} ({p95_die['clamp_rate_384_pct']:.2f}%), "
                f"slow_2.5s={s25_die['n_clamped_384']} ({s25_die['clamp_rate_384_pct']:.2f}%), "
                f"slow_3.0s={s30_die['n_clamped_384']} ({s30_die['clamp_rate_384_pct']:.2f}%) ({time.time()-tv0:.0f}s)",
                flush=True,
            )

    db["meta"]["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    db["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_RAW.write_text(json.dumps(db, indent=2))
    print(f"=== ALL 69 DIES (26,496 REAL BSIM4 BIST ROW TRANSIENTS) COMPLETE in {(time.time()-t0)/60.0:.2f} min ===", flush=True)

if __name__ == "__main__":
    main()
