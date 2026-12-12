#!/usr/bin/env python3
"""Target-Only Closed-Loop Training for HyComp-Full (SC^2 + C-Pack + EBPC/FP-XOR + Nano4C-V2)!

For EACH workload independently (all 22 real DynamoRIO traces):
  - Starts from universal pre-trained Nano4C-V2 (2P 5c & 8P 24c, never saw these traces).
  - Runs 3 closed-loop rounds (T1 -> T2 -> T3) strictly on THAT workload's [0..400K) profiling prefix
    (exact same window SC^2-Word32 uses!).
  - Trains ONLY on THAT workload's own ev_type==2 (trigger_of_reref) lines that were MISSED by
    C-Pack, EBPC, FP-XOR, AND SC^2-Word32 (+ 15% replay of that workload's own [0..400K) lines),
    with cumulative per-workload causer buffer so earlier rounds are never forgotten!
  - Evaluates EVERY round on the strictly disjoint [400K..1.2M) ROI at 4 MB & 8 MB LLC
    (both Huff16-Top16 and tANS-1L, plus Tier3_BDI_HyCompSC2 vs Tier3_BDI_Nano8P_Full
    vs Tier3_HyCompSC2_Nano8P_Full!).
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
    WireGatherNanoCacheNetV2,
    finetune_track1_cumulative,
)
from train_cache_neural import RESULTS_DIR, get_ent_lib

WORK_DIR = Path("/home/matt/arch_sim/hycomp_full_target")
WORK_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "closed_loop_hycomp_full_target_results.json"


def merge_single_wl_buf(prev: tuple[np.ndarray, np.ndarray] | None, new_l: np.ndarray, new_t: np.ndarray, max_n: int = 24576):
    if len(new_l) == 0:
        return prev if prev is not None else (np.empty((0, 64), dtype=np.uint8), np.empty(0, dtype=np.int32))
    if prev is None or len(prev[0]) == 0:
        return new_l[:max_n].copy(), new_t[:max_n].copy()
    keep_new = min(len(new_l), max_n // 2)
    keep_old = min(len(prev[0]), max_n - keep_new)
    step_o = max(1, len(prev[0]) // max(1, keep_old))
    comb_l = np.concatenate([new_l[:keep_new], prev[0][::step_o][:keep_old]], axis=0)
    comb_t = np.concatenate([new_t[:keep_new], prev[1][::step_o][:keep_old]], axis=0)
    return np.ascontiguousarray(comb_l, dtype=np.uint8), comb_t.astype(np.int32)


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ent_lib = get_ent_lib()

    traces = sorted(TRACES_DIR.glob("*.llctrc"))
    wls = [t.stem for t in traces]
    print(f"=== TARGET-ONLY HYCOMP-FULL (SC2 + C-Pack + EBPC/FP + Target Nano4C-V2) ===", flush=True)
    tc_map = {t.stem: TraceCache(t, L=64) for t in traces}

    specs = {
        "Nano4C_2P": {"name": "Nano4C_V2_2P", "schedule": "2P-MSB16",   "L": 64, "d_nb": 12, "d_ff": 224, "nibble_head": False, "n_taps": 12, "n_copy": 18},
        "Nano4C_8P": {"name": "Nano4C_V2_8P", "schedule": "8P-Stride8", "L": 64, "d_nb": 16, "d_ff": 256, "nibble_head": False, "n_taps": 12, "n_copy": 18},
    }

    models = {}
    base_state = {}
    for k, arm in specs.items():
        m = WireGatherNanoCacheNetV2(arm["schedule"], 64, arm["d_nb"], arm["d_ff"], 4, arm["nibble_head"]).to(device)
        sd = torch.load(RESULTS_DIR / f"cache_net_{arm['name']}_R0.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(sd["model"], strict=True)
        m.eval()
        models[k] = m
        base_state[k] = (copy.deepcopy(sd["model"]), sd["p_first"].copy(), sd["p_delta"].copy())
        print(f"Loaded base {k} from cache_net_{arm['name']}_R0.pt", flush=True)

    # Per-workload states & cumulative SC2-missed causer buffers
    wl_states = {k: {w: (copy.deepcopy(base_state[k][0]), base_state[k][1].copy(), base_state[k][2].copy()) for w in wls} for k in specs}
    wl_cum_buf = {k: {w: None for w in wls} for k in specs}

    # Generate T0 baseline sidecars (using R0 universal checkpoint!) so T1 collects exact R0 HyCompFull causers!
    prev_sc_map = {w: [] for w in wls}
    for k in specs:
        models[k].load_state_dict(base_state[k][0], strict=True)
        pf0, pd0 = base_state[k][1], base_state[k][2]
        # Calibrate once on first train workload's replay just for T0 baseline
        cal0 = np.concatenate([tc_map[w].prof_replay[:256] for w in wls[:16]], axis=0)
        ht0, he0, sp0 = calibrate_huff16(models[k], pf0, pd0, cal0, device)
        for w in wls:
            p_sc = WORK_DIR / f"t0_{w}.{k}.nside"
            write_sidecar_gpu(tc_map[w], p_sc, models[k], specs[k], pf0, pd0, ht0, he0, sp0, ent_lib, device, k, "huff16_top16")
            prev_sc_map[w].append(p_sc)

    show_codecs = [
        "Uncompressed", "HyComp-ISCA15", "HyComp-CPack-SC2", "Tier3_BDI_HyCompSC2",
        "Nano4C_2P_HyCompFull", "Nano4C_8P_HyCompFull",
        "Tier3_BDI_Nano8P_Full", "Tier3_HyCompSC2_Nano8P_Full",
    ]

    history = {"meta": {"workloads": wls, "heldout_wls": sorted(HELDOUT_WORKLOADS)}, "rounds": []}

    # 3 Target-Only Closed-Loop Rounds (T1, T2, T3)
    round_cfgs = [
        (1, "T1_TargetSC2Miss", 600, 2.0e-3, 3.0, 0.0),
        (2, "T2_TargetSC2Miss", 550, 1.2e-3, 4.0, 0.30),
        (3, "T3_TargetPolish",  550, 7.0e-4, 4.5, 0.35),
    ]

    for rnd, phase, steps, lr, c_bst, t16_w in round_cfgs:
        # 1. Regenerate SC2-missed trigger_of_reref causers from each workload's [0..400K) prefix!
        trigs = {k: {} for k in specs}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {}
            for k in specs:
                for w in wls:
                    futs[(k, w)] = ex.submit(collect_reref_triggers, w, prev_sc_map[w], f"{k}_HyCompFull", f"tgt_r{rnd}_{k}")
            for (k, w), fut in futs.items():
                trigs[k][w] = fut.result()

        # 2. Target-only fine-tuning per workload + recalibrate Pass-0 & Huff16 LUT on target's [0..400K)!
        sc_map = {w: [] for w in wls}
        n_trig_wls = 0
        for w in wls:
            tc = tc_map[w]
            rep_w = tc.prof_replay  # strictly [0..400K) of target workload!
            for k in specs:
                sd_w, pf_w, pd_w = wl_states[k][w]
                models[k].load_state_dict(sd_w, strict=True)
                ln, tg, _ = trigs[k][w]
                if len(ln) >= 64:
                    if k == "Nano4C_8P":
                        n_trig_wls += 1
                    wl_cum_buf[k][w] = merge_single_wl_buf(wl_cum_buf[k][w], ln, tg, max_n=24576)
                    cum_l, cum_t = wl_cum_buf[k][w]
                    finetune_track1_cumulative(
                        models[k], ln, tg, cum_l, cum_t, rep_w, device,
                        steps=steps, batch_size=128, lr=lr, fresh_frac=0.55, cum_frac=0.30,
                        cliff_boost=c_bst, top16_pen_w=t16_w, hard_cliff_only=False,
                    )
                    p0_src = np.concatenate([cum_l[:4096], rep_w[:2048]], axis=0)
                    cal_src = np.concatenate([cum_l[:2048], rep_w[:2048]], axis=0)
                else:
                    # Workload has 0 SC2-missed evictions even at 2 MB in [0..400K): adapt on its [0..400K) profiling lines!
                    tg_def = np.full(len(rep_w), 256, dtype=np.int32)
                    finetune_track1_cumulative(
                        models[k], rep_w, tg_def, rep_w, tg_def, rep_w, device,
                        steps=max(250, steps // 2), batch_size=128, lr=lr, fresh_frac=0.50, cum_frac=0.30,
                        cliff_boost=c_bst, top16_pen_w=t16_w, hard_cliff_only=False,
                    )
                    p0_src = rep_w[:4096]
                    cal_src = rep_w[:4096]

                pf_new, pd_new = fit_pass0_priors(p0_src, models[k].groups[0], base_state[k][1], base_state[k][2], alpha=0.88)
                wl_states[k][w] = (copy.deepcopy(models[k].state_dict()), pf_new, pd_new)
                ht, he, sp = calibrate_huff16(models[k], pf_new, pd_new, cal_src, device)

                p_sc = WORK_DIR / f"t{rnd}_{w}.{k}.nside"
                write_sidecar_gpu(tc, p_sc, models[k], specs[k], pf_new, pd_new, ht, he, sp, ent_lib, device, k, "huff16_top16")
                sc_map[w].append(p_sc)

                if rnd == 3 and k == "Nano4C_8P":
                    p_t = WORK_DIR / f"t{rnd}_{w}.{k}_tANS.nside"
                    write_sidecar_gpu(tc, p_t, models[k], specs[k], pf_new, pd_new, ht, he, sp, ent_lib, device, f"{k}_tANS", "tans_1L")
                    sc_map[w].append(p_t)

        prev_sc_map = sc_map
        eval_jsons = eval_all_workloads(wls, sc_map, f"tgt_r{rnd}")
        r8 = aggregate_sim_jsons(eval_jsons, llc_mb=8)
        r4 = aggregate_sim_jsons(eval_jsons, llc_mb=4)

        rec = {
            "round": rnd, "phase": phase, "n_trig_wls": n_trig_wls,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "llc_8MB": r8["agg"], "llc_4MB": r4["agg"],
        }
        if rnd == 3:
            rec["per_wl_8MB"] = r8["per_wl"]
            rec["per_wl_4MB"] = r4["per_wl"]
            show_codecs = show_codecs + ["Nano4C_8P_tANS_HyCompFull", "Tier3_BDI_Nano8P_tANS_Full", "Tier3_HyCompSC2_Nano8P_tANS_Full"]
        history["rounds"].append(rec)
        OUT_JSON.write_text(json.dumps(history, indent=2))

        print(f"\n=== [{time.strftime('%H:%M:%S')}] Target-Only HyComp-Full T{rnd} ({phase}, {n_trig_wls} trigger-active wls, t={(time.perf_counter()-t0)/60:.1f}m) ===", flush=True)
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

    print(f"\nDONE -> {OUT_JSON} in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
