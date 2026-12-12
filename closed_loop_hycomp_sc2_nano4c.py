#!/usr/bin/env python3
"""Closed-Loop Track-1 Training with BOTH SC^2-Word32 AND Universal Nano4C-V2!

Hardware shell: HyComp-Full = prefix-free 2-bit top-level selector over
  {Raw (+2b), SC2-Word32 (+1b), C-Pack/EBPC/FP-XOR (+2b/+3b), Universal Nano4C-V2 (+1b)}

Feedback filter: ONLY ev_type == 2 (trigger_of_reref) lines from Train10 (non-crypto)
where ALL FOUR classical/online algorithms (C-Pack, EBPC, FP-XOR, AND SC2-Word32)
AND current Nano4C missed target_bits (2x or 4x)!

Zero neural profiling on Heldout11 (11 strictly unseen workloads); SC2-Word32 uses the
exact same online 0..400K warmup VFT as HyComp-ISCA15 / HyComp-CPack-SC2!
"""
import concurrent.futures
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from arch_sim.export_feedback_and_datasets import HELDOUT_WORKLOADS
from closed_loop_nano4c import (
    TRACES_DIR,
    TraceCache,
    aggregate_sim_jsons,
    calibrate_huff16,
    collect_reref_triggers,
    eval_all_workloads,
    fit_pass0_priors,
    write_sidecar_gpu,
)
from overnight_track1_nano4c import (
    MEMMIX_CORPUS,
    WireGatherNanoCacheNetV2,
    finetune_track1_cumulative,
    sample_balanced_buffer,
    update_cumulative_buffer,
)
from train_cache_neural import CORPUS_PATH, RESULTS_DIR, get_ent_lib

WORK_DIR = Path("/home/matt/arch_sim/hycomp_sc2_nano")
WORK_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "closed_loop_hycomp_sc2_nano4c_results.json"


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ent_lib = get_ent_lib()

    corpus_path = MEMMIX_CORPUS if MEMMIX_CORPUS.exists() else CORPUS_PATH
    corpus_u8 = np.fromfile(corpus_path, dtype=np.uint8)
    rng = np.random.default_rng(2026)
    u_starts = rng.integers(0, len(corpus_u8) - 64, size=65536)
    univ_replay = np.ascontiguousarray(np.stack([corpus_u8[s : s + 64] for s in u_starts], axis=0), dtype=np.uint8)
    univ_cal = univ_replay[:4096]

    traces = sorted(TRACES_DIR.glob("*.llctrc"))
    wls = [t.stem for t in traces]
    train_wls = [w for w in wls if (w not in HELDOUT_WORKLOADS and w != "crypto_aes_sha256")]
    print(f"=== HYCOMP-FULL (C-Pack + EBPC/FP + SC2 + Universal Nano4C-V2) CLOSED LOOP ===", flush=True)
    print(f"Train workloads ({len(train_wls)}): {train_wls}", flush=True)

    tc_map = {t.stem: TraceCache(t, L=64) for t in traces}
    train_prof_pool = np.concatenate([tc_map[w].prof_replay[:2048] for w in train_wls], axis=0)
    cal_pool_train = np.concatenate([train_prof_pool[:3072], univ_cal[:2048]], axis=0)

    specs = {
        "Nano4C_2P": {"name": "Nano4C_V2_2P", "schedule": "2P-MSB16",      "L": 64, "d_nb": 12, "d_ff": 224, "nibble_head": False, "n_taps": 12, "n_copy": 18},
        "Nano4C_4P": {"name": "Nano4C_V2_4P", "schedule": "4P-WordLaneLE", "L": 64, "d_nb": 12, "d_ff": 224, "nibble_head": False, "n_taps": 12, "n_copy": 18},
        "Nano4C_8P": {"name": "Nano4C_V2_8P", "schedule": "8P-Stride8",    "L": 64, "d_nb": 16, "d_ff": 256, "nibble_head": False, "n_taps": 12, "n_copy": 18},
    }

    models, priors = {}, {}
    for key, arm in specs.items():
        m = WireGatherNanoCacheNetV2(arm["schedule"], 64, arm["d_nb"], arm["d_ff"], 4, arm["nibble_head"]).to(device)
        r0_ckpt = RESULTS_DIR / f"cache_net_{arm['name']}_R0.pt"
        sd = torch.load(r0_ckpt, map_location="cpu", weights_only=False)
        m.load_state_dict(sd["model"], strict=True)
        m.eval()
        models[key] = m
        priors[key] = (sd["p_first"].copy(), sd["p_delta"].copy())
        print(f"Loaded {key} from {r0_ckpt.name}", flush=True)

    best_score = {k: -1e9 for k in specs}
    best_state = {k: None for k in specs}
    cum_buffers = {k: {} for k in specs}

    show_codecs = [
        "Uncompressed", "HyComp-ZeroProf", "HyComp-ISCA15", "HyComp-CPack-SC2",
        "Tier3_BDI_HyCompSC2",
        "Nano4C_2P_HyCompFull", "Nano4C_4P_HyCompFull", "Nano4C_8P_HyCompFull",
        "Tier3_BDI_Nano8P_Full", "Tier3_HyCompSC2_Nano8P_Full",
    ]

    # R0 (pretrain) + 4 closed-loop rounds specifically on SC2-missed eviction causers!
    round_configs = [
        (0, "R0_Pretrain",  0,    0.0,    0.0,  0.0,  0.0, 0.0,  False),
        (1, "S1_SC2Missed", 1800, 1.4e-3, 0.50, 0.20, 3.0, 0.0,  True),
        (2, "S2_SC2Missed", 1800, 1.0e-3, 0.45, 0.25, 3.5, 0.0,  True),
        (3, "S3_HuffTop16", 2000, 7.0e-4, 0.40, 0.25, 4.0, 0.35, True),
        (4, "S4_Polish",    2000, 4.5e-4, 0.35, 0.30, 4.5, 0.35, True),
    ]

    history = {"meta": {"train_wls": train_wls, "heldout_wls": sorted(HELDOUT_WORKLOADS)}, "rounds": []}
    last_sc_map = None

    for rnd, phase, steps, lr, f_fr, c_fr, c_bst, t16_w, cal_tr in round_configs:
        train_stats = {}
        if rnd > 0:
            # Collect ONLY trigger_of_reref (ev=2) missed by C-Pack + EBPC/FP-XOR + SC2-Word32 + Nano4C!
            new_trigs = {k: {} for k in specs}
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = {}
                for k in specs:
                    for w in train_wls:
                        futs[(k, w)] = ex.submit(collect_reref_triggers, w, last_sc_map[w], f"{k}_HyCompFull", f"sc2_r{rnd}_{k}")
                for (k, w), fut in futs.items():
                    ln, tg, _ = fut.result()
                    new_trigs[k][w] = (ln, tg)

            for k in specs:
                update_cumulative_buffer(cum_buffers[k], new_trigs[k], max_per_wl=16384)
                fresh_l, fresh_t = sample_balanced_buffer(new_trigs[k], cap_per_wl=16384)
                cum_l, cum_t = sample_balanced_buffer(cum_buffers[k], cap_per_wl=16384)
                loss_v = finetune_track1_cumulative(
                    models[k], fresh_l, fresh_t, cum_l, cum_t, univ_replay, device,
                    steps=steps, batch_size=192, lr=lr, fresh_frac=f_fr, cum_frac=c_fr,
                    cliff_boost=c_bst, top16_pen_w=t16_w, hard_cliff_only=False,
                )
                p0_src = np.concatenate([cum_l[:8192], train_prof_pool[:4096], univ_replay[:4096]], axis=0)
                pf_new, pd_new = fit_pass0_priors(p0_src, models[k].groups[0], priors[k][0], priors[k][1], alpha=0.65)
                priors[k] = (pf_new, pd_new)
                train_stats[k] = {"fresh_triggers": int(len(fresh_l)), "cum_triggers": int(len(cum_l)), "loss": loss_v}

        cals = {}
        for k in specs:
            cal_src = cal_pool_train if cal_tr else univ_cal
            cals[k] = calibrate_huff16(models[k], priors[k][0], priors[k][1], cal_src, device)

        sc_map = {}
        for w in wls:
            scs = []
            for k in specs:
                p_sc = WORK_DIR / f"r{rnd}_{w}.{k}.nside"
                ht, he, sp = cals[k]
                write_sidecar_gpu(tc_map[w], p_sc, models[k], specs[k], priors[k][0], priors[k][1], ht, he, sp, ent_lib, device, k, "huff16_top16")
                scs.append(p_sc)
            sc_map[w] = scs
        last_sc_map = sc_map

        eval_jsons = eval_all_workloads(wls, sc_map, f"sc2_r{rnd}")
        r8 = aggregate_sim_jsons(eval_jsons, llc_mb=8)
        r4 = aggregate_sim_jsons(eval_jsons, llc_mb=4)

        kept = {}
        for k in specs:
            ck = f"{k}_HyCompFull"
            t10_8 = r8["agg"]["train10_non_crypto"][ck]
            t10_4 = r4["agg"]["train10_non_crypto"][ck]
            sc_val = t10_8["q24"] + 0.04 * t10_4["mpki_red_pct"] + 0.04 * t10_8["mpki_red_pct"] - 0.08 * t10_8["bpb"]
            ht, he, sp = cals[k]
            if sc_val > best_score[k]:
                best_score[k] = sc_val
                best_state[k] = (copy.deepcopy(models[k].state_dict()), priors[k][0].copy(), priors[k][1].copy(), ht.copy(), he.copy(), sp)
                torch.save({
                    "arm": specs[k], "model": models[k].state_dict(),
                    "p_first": priors[k][0], "p_delta": priors[k][1],
                    "huff_tbl": ht, "huff_edges": he, "a4_sp": sp, "round": rnd,
                }, RESULTS_DIR / f"cache_net_{specs[k]['name']}_HyCompFull_Best.pt")
                kept[k] = f"NEW_BEST({sc_val:.4f})"
            else:
                kept[k] = f"keep({sc_val:.4f})"

        rec = {"round": rnd, "phase": phase, "elapsed_s": round(time.perf_counter() - t0, 1),
               "train_stats": train_stats, "kept": kept, "llc_8MB": r8["agg"], "llc_4MB": r4["agg"]}
        history["rounds"].append(rec)
        OUT_JSON.write_text(json.dumps(history, indent=2))

        print(f"\n=== [{time.strftime('%H:%M:%S')}] HyComp-Full R{rnd} ({phase}, t={(time.perf_counter()-t0)/60:.1f}m) | {kept} ===", flush=True)
        for k, ts in train_stats.items():
            print(f"  Train {k} (SC2-missed causers): fresh={ts['fresh_triggers']} cum={ts['cum_triggers']} loss={ts['loss']}", flush=True)
        for c in show_codecs:
            if c not in r8["agg"]["avg21_non_crypto"]:
                continue
            a8, h8, t8 = r8["agg"]["avg21_non_crypto"][c], r8["agg"]["heldout11"][c], r8["agg"]["train10_non_crypto"][c]
            a4, h4 = r4["agg"]["avg21_non_crypto"][c], r4["agg"]["heldout11"][c]
            print(
                f"  {c:32s} | A21 8M: bpb={a8['bpb']:.3f} Q24={a8['q24']:.3f}x MPKI={a8['mpki_red_pct']:+5.1f}% DDR5={a8['ddr5_ipc_pct']:+5.2f}% CXL={a8['cxl_ipc_pct']:+5.2f}% Dec={a8['dec_cyc']:.2f}c E={a8['e_d2_ddr5_red_pct']:+5.1f}% "
                f"| T10={t8['q24']:.3f}x | H11 8M: bpb={h8['bpb']:.3f} Q24={h8['q24']:.3f}x MPKI={h8['mpki_red_pct']:+5.1f}% DDR5={h8['ddr5_ipc_pct']:+5.2f}% | 4M A21={a4['mpki_red_pct']:+5.1f}% H11={h4['mpki_red_pct']:+5.1f}%",
                flush=True,
            )

    # Final best evaluation including tANS-1L for Nano4C-V2-8P!
    print("\n=== FINAL BEST EVALUATION (incl. Nano4C_8P_tANS_HyCompFull + Tier3) ===", flush=True)
    final_sc = {w: [] for w in wls}
    for k in specs:
        sd_b, pf_b, pd_b, ht_b, he_b, sp_b = best_state[k]
        models[k].load_state_dict(sd_b, strict=True)
        models[k].eval()
        for w in wls:
            p_h = WORK_DIR / f"final_{w}.{k}.nside"
            write_sidecar_gpu(tc_map[w], p_h, models[k], specs[k], pf_b, pd_b, ht_b, he_b, sp_b, ent_lib, device, k, "huff16_top16")
            final_sc[w].append(p_h)
            if k == "Nano4C_8P":
                p_t = WORK_DIR / f"final_{w}.{k}_tANS.nside"
                write_sidecar_gpu(tc_map[w], p_t, models[k], specs[k], pf_b, pd_b, ht_b, he_b, sp_b, ent_lib, device, f"{k}_tANS", "tans_1L")
                final_sc[w].append(p_t)

    eval_jsons = eval_all_workloads(wls, final_sc, "sc2_final")
    r8 = aggregate_sim_jsons(eval_jsons, llc_mb=8)
    r4 = aggregate_sim_jsons(eval_jsons, llc_mb=4)
    history["final_best"] = {
        "llc_8MB": r8["agg"], "llc_4MB": r4["agg"],
        "per_wl_8MB": r8["per_wl"], "per_wl_4MB": r4["per_wl"],
    }
    OUT_JSON.write_text(json.dumps(history, indent=2))

    final_show = show_codecs + ["Nano4C_8P_tANS_HyCompFull", "Tier3_BDI_Nano8P_tANS_Full", "Tier3_HyCompSC2_Nano8P_tANS_Full"]
    for c in final_show:
        if c not in r8["agg"]["avg21_non_crypto"]:
            continue
        a8, h8, t8 = r8["agg"]["avg21_non_crypto"][c], r8["agg"]["heldout11"][c], r8["agg"]["train10_non_crypto"][c]
        a4, h4 = r4["agg"]["avg21_non_crypto"][c], r4["agg"]["heldout11"][c]
        print(
            f"  {c:32s} | A21 8M: bpb={a8['bpb']:.3f} Q24={a8['q24']:.3f}x MPKI={a8['mpki_red_pct']:+5.1f}% DDR5={a8['ddr5_ipc_pct']:+5.2f}% CXL={a8['cxl_ipc_pct']:+5.2f}% Dec={a8['dec_cyc']:.2f}c E={a8['e_d2_ddr5_red_pct']:+5.1f}% "
            f"| T10={t8['q24']:.3f}x | H11 8M: bpb={h8['bpb']:.3f} Q24={h8['q24']:.3f}x MPKI={h8['mpki_red_pct']:+5.1f}% DDR5={h8['ddr5_ipc_pct']:+5.2f}% | 4M A21={a4['mpki_red_pct']:+5.1f}% H11={h4['mpki_red_pct']:+5.1f}%",
            flush=True,
        )
    print(f"\nDONE -> {OUT_JSON} in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
