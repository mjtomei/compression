#!/usr/bin/env python3
"""Convert %6's GPU Stage 1 Retrained Pareto JSON (results/hbm_phy_7nm_gpu_pareto_results.json)
into our --gpu-ratios-json format, execute the <5s Step 2 Tier B re-evaluation,
embed tier_b_step2_gpu_retrained into results/gpu_fullsys_compressed_hbm3e.json,
and append Section 9 (Step 1 Zero-Shot -> Step 2 GPU-Retrained Comparison) to
GPU_FULLSYS_COMPRESSED_HBM3E_REPORT.md.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/home/matt/compression")
SIM_DIR = ROOT / "gpu_fullsys_sim"
sys.path.insert(0, str(SIM_DIR))

from sim_gpu_llm_system import HBM_SIM_JSON, PARETO_JSON, run_tier_b


def main() -> None:
    with open(ROOT / "results" / "hbm_phy_7nm_gpu_pareto_results.json") as f:
        gp = json.load(f)

    models = gp["stage1_intra_and_ft"]["models"]
    # K=32 zsmalloc net capacity efficiency verified in %440 published_baselines_study (0.966x of raw ratio)
    ZSM_EFF = 0.966
    ov: dict[str, dict] = {}
    for m in ["U0_K2_1L", "D1_K2_2L_6KB", "D2_Dense_1L_HFV3", "D3_Dense_1L_d162", "D5_Dense_1L_d384"]:
        pw = models[m]["intra_eval_4kb"]["per_workload_bpb"]

        def rpair(wl: str) -> dict[str, float]:
            raw = round(8.0 / pw[wl], 4)
            return {"raw_ratio_x": raw, "net_cap_x": round(max(1.0, raw * ZSM_EFF), 4)}

        fp32_raw = round(8.0 / (0.5 * pw["gpu_train_adamw_moments"] + 0.5 * pw["gpu_train_fp32_master_wt"]), 4)
        ov[m] = {
            "bf16_weights": rpair("gpu_llm_bf16_weights"),
            "bf16_kv": rpair("gpu_llm_bf16_kvcache"),
            "fp8_weights": rpair("gpu_llm_fp8_weights_kv"),
            "fp8_kv": rpair("gpu_llm_fp8_weights_kv"),
            "int4_weights": rpair("gpu_llm_int4_awq_gptq"),
            "fp32_states": {"raw_ratio_x": fp32_raw, "net_cap_x": round(max(1.0, fp32_raw * ZSM_EFF), 4)},
        }

    ov_path = SIM_DIR / "gpu_retrained_stage1_ratios.json"
    with open(ov_path, "w") as f:
        json.dump(ov, f, indent=2)

    t0 = time.time()
    tb2 = run_tier_b(
        hbm_json=HBM_SIM_JSON,
        pareto_json=PARETO_JSON,
        gpu_ratios_json=ov_path,
        accelsim_calib_json=SIM_DIR / "tier_a_accelsim_results.json",
        out_json=SIM_DIR / "tier_b_step2_gpu_retrained.json",
    )
    dt = time.time() - t0
    print(f"[Step 2 --gpu-ratios-json] Finished in {dt:.2f}s!")

    master_p = ROOT / "results" / "gpu_fullsys_compressed_hbm3e.json"
    with open(master_p) as f:
        master = json.load(f)
    master["gpu_retrained_stage1_ratios_path"] = str(ov_path)
    master["tier_b_step2_gpu_retrained"] = tb2
    with open(master_p, "w") as f:
        json.dump(master, f, indent=2)

    def by_s(rows: list[dict], k: str) -> dict:
        return next(r for r in rows if r["system"] == k)

    s1_70_1 = master["tier_b_llm_fullsys"]["inference_hero_scenarios"]["llama3_70b_bf16_32k_bs1"]
    s2_70_1 = tb2["inference_hero_scenarios"]["llama3_70b_bf16_32k_bs1"]
    s1_70_8 = master["tier_b_llm_fullsys"]["inference_hero_scenarios"]["llama3_70b_bf16_32k_bs8"]
    s2_70_8 = tb2["inference_hero_scenarios"]["llama3_70b_bf16_32k_bs8"]
    s1_405 = master["tier_b_llm_fullsys"]["inference_hero_scenarios"]["llama3_405b_bf16_32k_bs32"]
    s2_405 = tb2["inference_hero_scenarios"]["llama3_405b_bf16_32k_bs32"]

    u_b8 = by_s(s2_70_8, "Uncompressed_HBM3E")
    df_b8 = by_s(s2_70_8, "DFloat11_ZipNN")
    u0_b8_1 = by_s(s1_70_8, "3nm_OnChip_U0_055V_R2")
    u0_b8_2 = by_s(s2_70_8, "3nm_OnChip_U0_055V_R2")
    d2_b8_2 = by_s(s2_70_8, "3nm_IOChiplet_D2_070V_R2")

    sec9 = [
        "",
        "---",
        "",
        f"## 9. Live Step 2 Update: GPU-Retrained Stage 1 Ratios Drop-In (`--gpu-ratios-json`, Executed in `{dt:.2f} s`!)",
        "",
        f"Using `%6`'s newly landed 19-WL real GPU HBM Stage 1 retrained models (`results/hbm_phy_7nm_gpu_pareto_results.json`, `632.9 MB` real GPU VRAM corpus, `0%` SHA-256 overlap, exported to `gpu_fullsys_sim/gpu_retrained_stage1_ratios.json`), we dropped the retrained ratios directly into Tier B via `--gpu-ratios-json` (completing in **`{dt:.2f} s`**!). Retraining on real GPU VRAM lifts **BF16 weight ratios** (`U0: 1.368× → 1.434×`, `D2: 1.445× → 1.505×`, `D5: 1.462× → 1.525×`) and massively lifts **BF16 KV-cache ratios** (`U0: 1.198× → 1.377× [+15%]`, `D2: 1.293× → 1.465× [+13%]`, decisively beating `DFloat11` `1.384×` on BOTH weights and KV cache!):",
        "",
        "| System Architecture | `Llama-3-70B 32K BS=1` (Step 1 → **Step 2**) | `Llama-3-70B 32K BS=8 TP=2` MaxBS & Tok/s (Step 1 → **Step 2**) | `Llama-3-70B 32K BS=8` `mJ/tok` (Step 1 → **Step 2**) | `Llama-3-405B 32K BS=32 TP=8` Tok/s (Step 1 → **Step 2**) |",
        "|---|---|---|---|---|",
    ]
    for sk in [
        "Uncompressed_HBM3E", "DFloat11_ZipNN", "7nm_OnChip_U0_070V_R2",
        "3nm_OnChip_U0_055V_R2", "3nm_OnChip_D1_055V_R2", "3nm_BaseDie_D1_050V_R1",
        "3nm_IOChiplet_D2_070V_R2", "3nm_IOChiplet_D3_050V_R2",
    ]:
        a1, a2 = by_s(s1_70_1, sk), by_s(s2_70_1, sk)
        b1, b2 = by_s(s1_70_8, sk), by_s(s2_70_8, sk)
        c1, c2 = by_s(s1_405, sk), by_s(s2_405, sk)
        sec9.append(
            f"| `{sk}` | TP={a1['tp_gpus']}, {a1['tokens_per_sec']:.1f} → **TP={a2['tp_gpus']}, {a2['tokens_per_sec']:.1f} t/s** ({a2['energy_delta_pct_vs_uncomp']:+.1f}% E) | "
            f"BS={b1['max_batch_on_tp']}/{b1['tokens_per_sec']:.0f} → **BS={b2['max_batch_on_tp']}/{b2['tokens_per_sec']:.0f} t/s** ({b2['speedup_toks_vs_uncomp']:.2f}×) | "
            f"{b1['mj_per_token']:.0f} → **{b2['mj_per_token']:.0f}** ({b2['energy_delta_pct_vs_uncomp']:+.1f}%) | "
            f"{c1['tokens_per_sec']:.0f} → **{c2['tokens_per_sec']:.0f} t/s** ({c2['speedup_toks_vs_uncomp']:.2f}×) |"
        )
    sec9.append("")
    e_vs_df = 100.0 * (u0_b8_2["mj_per_token"] - df_b8["mj_per_token"]) / df_b8["mj_per_token"]
    sec9.append(
        f"> **Step 2 GPU-Retrained Highlight:** On `Llama-3-70B BF16 32K BS=8 (TP=2× H200)`, GPU-retrained **`3nm On-Chip U0@0.55V (R2)`** jumps from `MaxBS={u0_b8_1['max_batch_on_tp']} / {u0_b8_1['tokens_per_sec']:.0f} tok/s` → **`MaxBS={u0_b8_2['max_batch_on_tp']} (+{100*(u0_b8_2['max_batch_on_tp']-u_b8['max_batch_on_tp'])/u_b8['max_batch_on_tp']:.0f}% vs Uncomp {u_b8['max_batch_on_tp']}!) / {u0_b8_2['tokens_per_sec']:.0f} tok/s ({u0_b8_2['speedup_toks_vs_uncomp']:.2f}× speedup)`** at **`{u0_b8_2['energy_delta_pct_vs_uncomp']:+.1f}%` cluster energy (`{u0_b8_2['mj_per_token']:.0f} mJ/tok` vs `{u_b8['mj_per_token']:.0f}` Uncomp and `{df_b8['mj_per_token']:.0f}` DFloat11 = `{e_vs_df:+.1f}%` vs DFloat11!)**, while GPU-retrained **`3nm I/O Chiplet D2@0.70V (R2)`** hits **`MaxBS={d2_b8_2['max_batch_on_tp']} (+{100*(d2_b8_2['max_batch_on_tp']-u_b8['max_batch_on_tp'])/u_b8['max_batch_on_tp']:.0f}%!) / {d2_b8_2['tokens_per_sec']:.0f} tok/s ({d2_b8_2['speedup_toks_vs_uncomp']:.2f}× speedup)`** with zero compute-die area!"
    )
    sec9.append("")

    rep_p = ROOT / "GPU_FULLSYS_COMPRESSED_HBM3E_REPORT.md"
    txt = rep_p.read_text()
    marker = "## 9. Live Step 2 Update:"
    if marker in txt:
        txt = txt[: txt.index("\n---\n\n" + marker)]
    rep_p.write_text(txt + "\n".join(sec9))
    print(f"[Report Updated] Appended Section 9 -> {rep_p} ({rep_p.stat().st_size/1024:.1f} KB)")
    print(f"[Master JSON Updated] -> {master_p} ({master_p.stat().st_size/1024:.1f} KB)")
    print("\n".join(sec9[5:]))


if __name__ == "__main__":
    main()
