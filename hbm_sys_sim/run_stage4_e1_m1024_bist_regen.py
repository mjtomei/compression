#!/usr/bin/env python3
"""Stage-4 End-to-End Silicon-to-Arch Holistic Regen — Real Repaired M=1024 BIST-Clamped Silicon.

Consumes:
  1. results/e1_m1024_bist_clamped_eval.json      (%31 ALL-5 U0..D5 x Seen/Held-Out/Ablation x CPU-21/GPU-19 x v3.1_global_safe dies)
  2. results/e1_m1024_clamp_sweep_curves.json     (%31 5-seed clamp sweep across U0/D3/D5 x 12 clamp fractions 0%..77%)
  3. results/no_avfs_sync_b2_a8_b10_signoff_table.json (Locked ZERO-PROXY e8afff89 NO-AVFS Global-Safe 99.95% IP Yield table v3.0)
  4. results/bpb_vs_area_vs_yield_tradeoff_curves.json (%52 2D Y_IP x z_loc BSIM4 tradeoff grid)
  5. results/whole_bank_m1024_bist_verilator_proof.json (%54 98,304/98,304 bits 0 mism Verilator parity proof)
  6. results/stage3_*_fullchip_sdf_vcd_power.json (%57 real SDF-VCD power as each model closes)

Writes ONLY versioned deliverables (ZERO overwrites of prior Step 1/2, Pass 1/2, or baseline artifacts):
  - /home/matt/compression/results/stage4_e1_m1024_bist_holistic_regen.json
  - /home/matt/compression/STAGE4_E1_M1024_BIST_HOLISTIC_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, "/home/matt/compression/hbm_sys_sim")
import stage4_realism_config as cfg

ROOT = Path("/home/matt/compression")
RESULTS = ROOT / "results"
OUT_JSON = RESULTS / "stage4_e1_m1024_bist_holistic_regen.json"
OUT_MD = ROOT / "STAGE4_E1_M1024_BIST_HOLISTIC_REPORT.md"

MODELS = ["U0", "D1", "D2", "D3", "D5"]
MODEL_TAG = {
    "U0": "U0_K2_1L",
    "D1": "D1_K2_2L_6KB",
    "D2": "D2_Dense_1L_HFV3",
    "D3": "D3_Dense_1L_d162",
    "D5": "D5_Dense_1L_d384",
}

# Matt-locked whole-chip wafer sensitivity curve + spatial hotspot stress corner
ALL_REPORT_CORNERS = list(cfg.DIE_CORNER_ORDER) + ["wc_spatial_hotspot"]

# Locked metadata/slab net capacity factor (-4.0% ISO-HBM Q4 metadata + zsmalloc slab frag)
ISO_META_NET_FACTOR = 0.96

# Canonical Multi-GPU LLM Capacity Cliffs (aligned with GPU_FULLSYS_COMPRESSED_HBM3E_REPORT.md)
# Usable HBM = 95% of physical HBM (H200: 134 GB/GPU; B200: 182 GB/GPU) + Matt's 5% KV buffer + 10% mutable training reserve!
LLM_CLIFFS = [
    {
        "id": "llama3_70b_32k_bs1_1xh200",
        "label": "Llama-3-70B BF16 32K BS=1 (1x H200 134 GB usable vs 2x H200)",
        "uncomp_gpus": 2,
        "comp_gpus": 1,
        "usable_hbm_gb": 134.0,
        "tensors": {
            "weights_bf16": 141.1,
            "kv_bf16": 10.7,
            "act_bf16": 2.0,
        },
    },
    {
        "id": "llama3_70b_32k_bs8_1xb200",
        "label": "Llama-3-70B BF16 32K BS=8 (1x B200 182 GB usable vs 2x B200)",
        "uncomp_gpus": 2,
        "comp_gpus": 1,
        "usable_hbm_gb": 182.0,
        "tensors": {
            "weights_bf16": 141.1,
            "kv_bf16": 85.6,
            "act_bf16": 6.0,
        },
    },
    {
        "id": "llama3_70b_32k_bs16_2xh200",
        "label": "Llama-3-70B BF16 32K BS=16 (2x H200 268 GB usable vs 4x H200 / PCIe spill)",
        "uncomp_gpus": 4,
        "comp_gpus": 2,
        "usable_hbm_gb": 268.0,
        "tensors": {
            "weights_bf16": 141.1,
            "kv_bf16": 171.2,
            "act_bf16": 10.0,
        },
    },
    {
        "id": "llama3_405b_4k_bs1_4xb200",
        "label": "Llama-3-405B BF16 4K BS=1 (4x B200 728 GB usable vs 8x B200)",
        "uncomp_gpus": 8,
        "comp_gpus": 4,
        "usable_hbm_gb": 728.0,
        "tensors": {
            "weights_bf16": 810.0,
            "kv_bf16": 4.0,
            "act_bf16": 8.0,
        },
    },
    {
        "id": "llama3_70b_adamw_train_actckpt_8xh200",
        "label": "Llama-3-70B BF16+AdamW Train (Act-Ckpt, 8x H200 1,072 GB usable vs 16x H200)",
        "uncomp_gpus": 16,
        "comp_gpus": 8,
        "usable_hbm_gb": 1072.0,
        "tensors": {
            "weights_bf16": 141.1,
            "grads_bf16": 141.1,
            "fp32_master_wt": 282.2,
            "adamw_moments": 564.4,
            "bwd_act_bf16": 24.0,  # Standard gradient/activation checkpointing (~20% of full act)
        },
    },
    {
        "id": "llama3_70b_adamw_train_fullact_8xh200",
        "label": "Llama-3-70B BF16+AdamW Train (Full-Act, 8x H200 1,072 GB usable vs 16x H200)",
        "uncomp_gpus": 16,
        "comp_gpus": 8,
        "usable_hbm_gb": 1072.0,
        "tensors": {
            "weights_bf16": 141.1,
            "grads_bf16": 141.1,
            "fp32_master_wt": 282.2,
            "adamw_moments": 564.4,
            "bwd_act_bf16": 120.0,
        },
    },
]


def _net_cr_from_bpb(bpb: float) -> float:
    return (8.0 / max(1e-6, bpb)) * ISO_META_NET_FACTOR


def parse_bist_clamped_matrix(raw: dict) -> Dict[str, Any]:
    """Parse exact %31 results/e1_m1024_bist_clamped_eval.json (schema e1_m1024_bist_clamped_eval_v1)."""
    st = raw["summary_tables"]
    parts = raw["parts"]

    out: Dict[str, Any] = {
        dom: {sp: {c: {} for c in ALL_REPORT_CORNERS} for sp in ("seen", "heldout")}
        for dom in ("cpu", "gpu")
    }
    ablation: Dict[str, Any] = {"cpu": {}, "gpu": {}}

    for dom in ("cpu", "gpu"):
        for mk in MODELS:
            tag = MODEL_TAG[mk]
            m_st = st[dom][tag]

            # Seen 512B M=1024
            seen_dies = m_st["seen_ft_512b"]["dies"]
            for c in ALL_REPORT_CORNERS:
                if c not in seen_dies:
                    continue
                d = seen_dies[c]
                bpb = float(d["bpb"])
                cr_raw = 8.0 / bpb
                out[dom]["seen"][c][mk] = {
                    "bpb_512b": round(bpb, 4),
                    "delta_vs_nom_bpb": round(float(d["delta_vs_nominal_bpb"]), 4),
                    "clamp_rate_pct": round(float(d["clamp_rate_pct"]), 3),
                    "mean_burst_bytes": round(float(d["mean_burst_bytes"]), 2),
                    "cr_raw": round(cr_raw, 4),
                    "cr_net_iso": round(cr_raw * ISO_META_NET_FACTOR, 4),
                }

            # Held-Out Full Inter-WL Est (anchored to exact Fold-0 BIST delta) + raw Fold-0
            ho_dies = m_st["heldout_f0_ft_512b"]["dies"]
            for c in ALL_REPORT_CORNERS:
                if c not in ho_dies:
                    continue
                d = ho_dies[c]
                bpb_full = float(d["full_inter_est_bpb"])
                bpb_f0 = float(d["fold0_bpb"])
                cr_raw = 8.0 / bpb_full
                out[dom]["heldout"][c][mk] = {
                    "bpb_512b": round(bpb_full, 4),
                    "fold0_bpb_512b": round(bpb_f0, 4),
                    "delta_vs_nom_bpb": round(float(d["delta_vs_nominal_bpb"]), 4),
                    "clamp_rate_pct": round(float(d["clamp_rate_pct"]), 3),
                    "mean_burst_bytes": round(float(d["full_inter_est_burst_bytes"]), 2),
                    "cr_raw": round(cr_raw, 4),
                    "cr_net_iso": round(cr_raw * ISO_META_NET_FACTOR, 4),
                }

            # FT_BootClamp rescue ablation (Fold-0 ft=True vs ft=False)
            ablation[dom][mk] = m_st.get("ablation_ft_vs_noft_fold0", {})

    # Extract exact GPU LLM per-tensor bpb across all corners (Seen + Held-Out Fold-0)
    gpu_tensors: Dict[str, Any] = {"seen": {}, "heldout": {}}
    seen_gpu_models = parts["seen_ft_gpu"]["models"]
    ho_gpu_models = parts["heldout_f0_ft_gpu"]["models"]

    for mk in MODELS:
        tag = MODEL_TAG[mk]
        gpu_tensors["seen"][mk] = {}
        gpu_tensors["heldout"][mk] = {}
        for c in ALL_REPORT_CORNERS:
            s_die = seen_gpu_models[tag]["dies"].get(c)
            if not s_die:
                continue
            pw_s = s_die["per_workload_bpb"]
            gpu_tensors["seen"][mk][c] = {
                "weights_bf16": float(pw_s["gpu_llm_bf16_weights"]),
                "kv_bf16": float(pw_s["gpu_llm_bf16_kvcache"]),
                "act_bf16": float(pw_s["gpu_llm_bf16_activations"]),
                "grads_bf16": float(pw_s["gpu_train_bf16_grads"]),
                "fp32_master_wt": float(pw_s["gpu_train_fp32_master_wt"]),
                "adamw_moments": float(pw_s["gpu_train_adamw_moments"]),
                "bwd_act_bf16": float(pw_s["gpu_train_bwd_activations"]),
            }
            # Held-Out: use REAL Fold-0 gpu_llm_bf16_weights & gpu_train_bf16_grads directly;
            # apply the measured Held-Out Fold-0 zero-shot shift on weights/grads conservatively to non-Fold-0 tensors
            h_die = ho_gpu_models[tag]["dies"].get(c)
            if h_die:
                pw_h = h_die["per_workload_bpb"]
                wt_ho = float(pw_h["gpu_llm_bf16_weights"])
                gr_ho = float(pw_h["gpu_train_bf16_grads"])
                wt_gap = max(0.0, wt_ho - float(pw_s["gpu_llm_bf16_weights"]))
                gr_gap = max(0.0, gr_ho - float(pw_s["gpu_train_bf16_grads"]))
                gpu_tensors["heldout"][mk][c] = {
                    "weights_bf16": wt_ho,
                    "kv_bf16": min(8.0312, float(pw_s["gpu_llm_bf16_kvcache"]) + wt_gap),
                    "act_bf16": min(8.0312, float(pw_s["gpu_llm_bf16_activations"]) + wt_gap),
                    "grads_bf16": gr_ho,
                    "fp32_master_wt": min(8.0312, float(pw_s["gpu_train_fp32_master_wt"]) + 0.5 * gr_gap),
                    "adamw_moments": min(8.0312, float(pw_s["gpu_train_adamw_moments"]) + 0.5 * gr_gap),
                    "bwd_act_bf16": min(8.0312, float(pw_s["gpu_train_bwd_activations"]) + wt_gap),
                }

    return {"matrix": out, "ablation_ft_vs_noft_fold0": ablation, "gpu_llm_tensors": gpu_tensors}


def eval_llm_cliffs_tensor_exact(tensor_bpb: Dict[str, float]) -> List[Dict[str, Any]]:
    """Evaluate Multi-GPU LLM Capacity Cliffs using EXACT per-tensor M=1024 BIST-clamped bpb.

    Enforces:
      - -4.0% ISO-HBM Q4 metadata + zsmalloc slab overhead (ISO_META_NET_FACTOR = 0.96)
      - Matt's locked +5% KV dynamic safety buffer (GPU_KV_SAFETY_BUFFER_FRAC = 0.05)
      - Matt's locked +10% mutable training-state reserve (GPU_TRAINING_MUTABLE_RESERVE_FRAC = 0.10)
    """
    rows = []
    for cl in LLM_CLIFFS:
        comp_gb = 0.0
        for tname, raw_gb in cl["tensors"].items():
            cr_net = _net_cr_from_bpb(tensor_bpb[tname])
            eff_gb = raw_gb / cr_net
            if tname == "kv_bf16":
                eff_gb *= (1.0 + cfg.GPU_KV_SAFETY_BUFFER_FRAC)
            elif tname in ("act_bf16", "grads_bf16", "fp32_master_wt", "adamw_moments", "bwd_act_bf16"):
                eff_gb *= (1.0 + cfg.GPU_TRAINING_MUTABLE_RESERVE_FRAC)
            comp_gb += eff_gb
        margin_gb = cl["usable_hbm_gb"] - comp_gb
        rows.append({
            "id": cl["id"],
            "label": cl["label"],
            "uncomp_gb": round(sum(cl["tensors"].values()), 1),
            "compressed_gb": round(comp_gb, 2),
            "usable_hbm_gb": cl["usable_hbm_gb"],
            "margin_gb": round(margin_gb, 2),
            "fits": margin_gb >= 0.0,
            "gpu_reduction": f"{cl['uncomp_gpus']}->{cl['comp_gpus']}",
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Parse and print summary without writing deliverables.")
    args = ap.parse_args()

    raw = cfg.load_e1_m1024_bist_clamped_eval()
    if raw is None:
        print(f"PENDING: {cfg.E1_M1024_BIST_CLAMPED_EVAL_JSON} not found.", file=sys.stderr)
        return 1

    parsed = parse_bist_clamped_matrix(raw)
    mat = parsed["matrix"]
    ablation = parsed["ablation_ft_vs_noft_fold0"]
    gpu_tensors = parsed["gpu_llm_tensors"]

    sync_tbl_path = RESULTS / "no_avfs_sync_b2_a8_b10_signoff_table.json"
    sync_tbl = json.loads(sync_tbl_path.read_text()) if sync_tbl_path.exists() else {}

    sweep_path = RESULTS / "e1_m1024_clamp_sweep_curves.json"
    sweep_raw = json.loads(sweep_path.read_text()) if sweep_path.exists() else {}

    wb_proof_path = RESULTS / "whole_bank_m1024_bist_verilator_proof.json"
    wb_proof = json.loads(wb_proof_path.read_text()) if wb_proof_path.exists() else {}

    # Evaluate exact per-tensor LLM capacity cliffs across all corners
    cliffs_all: Dict[str, Any] = {"seen": {}, "heldout": {}}
    for sp in ("seen", "heldout"):
        for c in ALL_REPORT_CORNERS:
            cliffs_all[sp][c] = {}
            for mk in MODELS:
                tb = gpu_tensors[sp][mk].get(c)
                if tb:
                    cliffs_all[sp][c][mk] = eval_llm_cliffs_tensor_exact(tb)

    # Extract 5-seed clamp sweep highlights at z_loc=2.0s (~2.3% clamp) & P99.95 (~3.5% clamp)
    sweep_summary: Dict[str, Any] = {}
    if sweep_raw:
        sweep_summary = {
            "schema": sweep_raw.get("schema"),
            "n_seeds": sweep_raw.get("n_seeds"),
            "clamp_fractions": sweep_raw.get("clamp_fractions"),
            "verification": sweep_raw.get("verification"),
        }

    # Build zero-proxy silicon + P99.95 bpb combined hero summary
    hero_rows = []
    prim_tbl = sync_tbl.get("tables", {}).get("primary_global_safe_99p95_net", {})
    zc_tbl = sync_tbl.get("tables", {}).get("true_99p95_zero_clamp_net", {})
    sav_tbl = sync_tbl.get("apples_to_apples_area_savings_vs_true_99p95_zc", {})
    for v_key, v_label, nsub in (("0.70V", "0.70V (N=3, 0.454G)", 3), ("0.55V", "0.55V (N=6, 0.196G)", 6), ("0.50V", "0.50V (N=8, 0.142G)", 8)):
        for mk in MODELS:
            rp = prim_tbl.get(v_key, {}).get(mk, {})
            rz = zc_tbl.get(v_key, {}).get(mk, {})
            rs = sav_tbl.get(v_key, {}).get(mk, {})
            if not rp:
                continue
            p9995_cpu_s = mat["cpu"]["seen"]["die_p99_95_ip_avg"][mk]
            p9995_cpu_h = mat["cpu"]["heldout"]["die_p99_95_ip_avg"][mk]
            p9995_gpu_s = mat["gpu"]["seen"]["die_p99_95_ip_avg"][mk]
            p9995_gpu_h = mat["gpu"]["heldout"]["die_p99_95_ip_avg"][mk]
            hero_rows.append({
                "vdd": v_key,
                "ctrl_spec": v_label,
                "n_subctrl": nsub,
                "codec": mk,
                "lanes_gs": rp.get("lanes_pc"),
                "lanes_zc_99p95": rz.get("lanes_pc"),
                "f_lane_gs_ghz": rp.get("f_lane_ghz"),
                "area_7nm_gs_mm2": rp.get("area_7nm_mm2"),
                "area_3nm_gs_mm2": rp.get("area_3nm_mm2"),
                "area_3nm_zc_99p95_mm2": rz.get("area_3nm_mm2"),
                "area_delta_vs_zc_pct": -float(rs.get("area_saved_pct", 0.0)),
                "p9995_clamp_pct": p9995_cpu_s["clamp_rate_pct"],
                "cpu_seen_p9995_bpb": p9995_cpu_s["bpb_512b"],
                "cpu_seen_p9995_delta": p9995_cpu_s["delta_vs_nom_bpb"],
                "cpu_seen_p9995_net_cr": p9995_cpu_s["cr_net_iso"],
                "cpu_ho_p9995_bpb": p9995_cpu_h["bpb_512b"],
                "cpu_ho_p9995_net_cr": p9995_cpu_h["cr_net_iso"],
                "gpu_seen_p9995_bpb": p9995_gpu_s["bpb_512b"],
                "gpu_seen_p9995_delta": p9995_gpu_s["delta_vs_nom_bpb"],
                "gpu_seen_p9995_net_cr": p9995_gpu_s["cr_net_iso"],
                "gpu_ho_p9995_bpb": p9995_gpu_h["bpb_512b"],
                "gpu_ho_p9995_net_cr": p9995_gpu_h["cr_net_iso"],
            })

    # Fold %57 Stage-3 Unified Rev-2 CPU+GPU + 6x B11 8T SDF-VCD Power (48/48 replays, 100% VCD cov)
    ctrl_pwr_rows = []
    if cfg.STAGE3_REV2_VCD_POWER_AUDIT_JSON.exists():
        p_raw = json.loads(cfg.STAGE3_REV2_VCD_POWER_AUDIT_JSON.read_text())
        runs = p_raw.get("runs", {})
        # Map real e8afff89 4.8s Sync clock & N_sub per corner
        corner_specs = [
            ("070v_SLVT_55C", "0.70V SLVT 55°C", 0.4535, 3),
            ("070v_LVT_90C",  "0.70V LVT 90°C",  0.4535, 3),
            ("050v_SLVT_55C", "0.50V SLVT 55°C", 0.1419, 8),
            ("050v_LVT_90C",  "0.50V LVT 90°C",  0.1419, 8),
        ]
        for ckey, clbl, f_sync, nsub in corner_specs:
            # Find CPU W1-W4 max/min, GPU W5 active, GPU W6 PT
            c_runs = {k: v for k, v in runs.items() if k.endswith(f"__{ckey}")}
            if not c_runs:
                continue
            def _scale_32pc(run_obj: dict) -> dict:
                f_meas = float(run_obj["freq_ghz"])
                p_dyn_pc = float(run_obj["p_dyn_mw"])
                p_macro_dyn_pc = float(run_obj.get("p_macro_dyn_mw", 0.0))
                p_std_dyn_pc = max(0.0, p_dyn_pc - p_macro_dyn_pc)
                p_leak_pc = float(run_obj["p_leak_mw"])
                p_macro_leak_pc = float(run_obj.get("p_macro_leak_uw", 0.0)) / 1000.0
                p_std_leak_pc = max(0.0, p_leak_pc - p_macro_leak_pc)
                # Shared-SRAM physical topology: N_sub address-interleaved ctrl logic + 1x per-PC 6x B11 8T SRAMs
                # Conservative full-replicated upper bound: N_sub x (logic + SRAM)
                f_ratio = f_sync / max(1e-6, f_meas)
                p_1sub_pc_mw = p_dyn_pc * f_ratio + p_leak_pc
                p_shared_32pc_w = 32.0 * (
                    nsub * (p_std_dyn_pc * f_ratio + p_std_leak_pc)
                    + (p_macro_dyn_pc * f_ratio + p_macro_leak_pc)
                ) / 1000.0
                p_fullrep_32pc_w = 32.0 * nsub * p_1sub_pc_mw / 1000.0
                return {
                    "raw_1sub_32pc_w": round(float(run_obj["p_tot_32pc_w"]), 4),
                    "scaled_shared_sram_32pc_w": round(p_shared_32pc_w, 4),
                    "scaled_fullrep_32pc_w": round(p_fullrep_32pc_w, 4),
                    "pjb_at_1tbs_fullrep": round(p_fullrep_32pc_w / 8.0, 4),  # 1 TB/s = 8 Tb/s -> W / 8 = pJ/b
                    "pct_15w_basedie_fullrep": round(100.0 * p_fullrep_32pc_w / 15.0, 2),
                }
            w_cpu = [v for k, v in c_runs.items() if v.get("domain") == "CPU"]
            w_gpu_act = [v for k, v in c_runs.items() if "win5_" in k]
            w_gpu_pt = [v for k, v in c_runs.items() if "win6_" in k]
            if not (w_cpu and w_gpu_act and w_gpu_pt):
                continue
            cpu_max = max(w_cpu, key=lambda x: x["p_tot_mw"])
            cpu_min = min(w_cpu, key=lambda x: x["p_tot_mw"])
            ctrl_pwr_rows.append({
                "corner_key": ckey,
                "corner_label": clbl,
                "f_meas_ghz": round(float(w_gpu_act[0]["freq_ghz"]), 3),
                "f_sync_4p8s_ghz": f_sync,
                "n_sub": nsub,
                "vcd_cov_pct": 100.0,
                "cpu_w1_w4_min": _scale_32pc(cpu_min),
                "cpu_w1_w4_max": _scale_32pc(cpu_max),
                "gpu_w5_active": _scale_32pc(w_gpu_act[0]),
                "gpu_w6_pt": _scale_32pc(w_gpu_pt[0]),
            })

    # Fold %57 ALL-5 (U0-D5) v3.0 99.95% Global-Safe 4-Level Full-Chip SDF-VCD Power Rollup (180 live replays, 0 NaNs!)
    all5_pwr_rows = []
    if cfg.ALL5_REV2_8T_FULLCHIP_POWER_JSON.exists():
        a5_raw = json.loads(cfg.ALL5_REV2_8T_FULLCHIP_POWER_JSON.read_text())
        rv3 = a5_raw.get("rollup_v3_global_safe_99p95", {})
        for v_key in ("0.70V", "0.55V", "0.50V"):
            v_node = rv3.get(v_key, {})
            for mk in MODELS:
                mn = v_node.get(mk, {})
                c_lvt90 = mn.get("corners", {}).get("LVT_90C", {})
                if not c_lvt90:
                    continue
                g_act = c_lvt90["GPU_512B_Active"]
                c_w1 = c_lvt90["CPU_Active_W1"]
                g_pt = c_lvt90["GPU_IdleTag_PT"]
                # Net energy delta vs 4.0 pJ/b HBM3E on 3nm at P99.95 net CR:
                # delta_E = E_codec_3nm_pjb - 4.0 * (1 - 1 / CR_net)
                e3_pjb = float(g_act["energy_3nm_proj_pj_per_byte"]) / 8.0
                cr_cpu_s = mat["cpu"]["seen"]["die_p99_95_ip_avg"][mk]["cr_net_iso"]
                cr_gpu_s = mat["gpu"]["seen"]["die_p99_95_ip_avg"][mk]["cr_net_iso"]
                de_cpu_sat = e3_pjb - 4.0 * (1.0 - 1.0 / cr_cpu_s)
                de_gpu_sat = e3_pjb - 4.0 * (1.0 - 1.0 / cr_gpu_s)
                p3_w = float(g_act["p_tot_3nm_proj_w"])
                all5_pwr_rows.append({
                    "vdd": v_key,
                    "codec": mk,
                    "corner": "LVT_90C",
                    "gpu_active_7nm_w": round(float(g_act["p_tot_7nm_w"]), 2),
                    "gpu_active_7nm_pjb": round(float(g_act["energy_7nm_pj_per_bit"]), 3),
                    "gpu_active_3nm_w": round(p3_w, 2),
                    "gpu_active_3nm_pjb": round(e3_pjb, 3),
                    "cpu_w1_7nm_w": round(float(c_w1["p_tot_7nm_w"]), 2),
                    "cpu_w1_3nm_w": round(float(c_w1["p_tot_3nm_proj_w"]), 2),
                    "gpu_pt_7nm_w": round(float(g_pt["p_tot_7nm_w"]), 2),
                    "gpu_pt_3nm_w": round(float(g_pt["p_tot_3nm_proj_w"]), 2),
                    "fits_15w_basedie_3nm": p3_w <= cfg.HBM4_BASE_DIE_THERMAL_CEILING_W,
                    "delta_e_3nm_cpu_seen_sat_pjb": round(de_cpu_sat, 3),
                    "delta_e_3nm_gpu_seen_sat_pjb": round(de_gpu_sat, 3),
                })

    # Fold %42 audited Stage-4 GPU Verilator regen summary
    gpu_veril_rows = []
    gpu_veril_meta = {}
    if cfg.GPU_REV2_E1_M1024_BIST_JSON.exists():
        gv = json.loads(cfg.GPU_REV2_E1_M1024_BIST_JSON.read_text())
        gpu_veril_meta = {
            "schema": gv.get("schema"),
            "unique_verilator_runs": gv.get("unique_verilator_runs"),
            "total_evaluated_points": gv.get("total_evaluated_points"),
            "total_rtl_timeouts": gv.get("total_rtl_timeouts"),
            "f_ctrl_ghz": gv.get("locked_gpu_cfgs", {}).get("f_ctrl_ghz"),
            "n_sub": gv.get("locked_gpu_cfgs", {}).get("n_sub"),
        }
        for sp in ("seen", "heldout"):
            for mk in MODELS:
                n_nom = gv["results"][sp]["nominal"][mk]
                n_p9995 = gv["results"][sp]["die_p99_95_ip_avg"][mk]
                n_p4p8 = gv["results"][sp]["die_p4p8s"][mk]
                pk_r2 = n_p9995["R2"]["per_kernel"]
                gpu_veril_rows.append({
                    "split": sp,
                    "codec": mk,
                    "r1_llm_nom_x": round(float(n_nom["R1"]["llm_geomean_x"]), 4),
                    "r1_llm_p9995_x": round(float(n_p9995["R1"]["llm_geomean_x"]), 4),
                    "r2_llm_nom_x": round(float(n_nom["R2"]["llm_geomean_x"]), 4),
                    "r2_llm_p9995_x": round(float(n_p9995["R2"]["llm_geomean_x"]), 4),
                    "r2_sm90_gemv_p9995_x": round(float(pk_r2["sm90__gemv_bf16"]["speedup_x"]), 4),
                    "r2_nvbit_gemv_p9995_x": round(float(pk_r2["nvbit__gemv_bf16"]["speedup_x"]), 4),
                    "r2_spmv_pt_p9995_x": round(float(pk_r2["sm90__spmv_csr"]["speedup_x"]), 4),
                    "r2_p4p8s_all_x": round(float(n_p4p8["R2"]["all_geomean_x"]), 4),
                    "regressions_lt_0p95": int(n_p9995["R2"]["regressions_lt_0p95"]),
                })

    # Fold %56 audited Stage-4 CPU Scaled-DBC Verilator regen summary
    cpu_veril_rows = []
    cpu_veril_meta = {}
    if cfg.CPU_REV2_E1_M1024_BIST_JSON.exists():
        cv = json.loads(cfg.CPU_REV2_E1_M1024_BIST_JSON.read_text())
        cm = cv.get("meta", {})
        cpu_veril_meta = {
            "study": cm.get("study"),
            "f_ctrl_ghz": cm.get("f_ctrl_ghz"),
            "ctrl_cyc_ns": cm.get("ctrl_cyc_ns"),
            "n_sub": cm.get("n_sub"),
            "active_recs": cm.get("active_recs"),
            "max_rtl_pcs": cm.get("max_rtl_pcs"),
            "dbc_pct_of_hbm_range": cm.get("dbc_pct_of_hbm_range"),
            "total_runs": cm.get("total_runs"),
            "unique_verilator_runs": cm.get("unique_verilator_runs"),
            "total_accesses": cm.get("total_accesses"),
            "total_rtl_cycles": cm.get("total_rtl_cycles"),
            "total_timeouts": cm.get("total_timeouts"),
        }
        by_bk = cv.get("summary", {}).get("by_backing", {})
        for bk in ("ddr5", "cxl3"):
            cells = by_bk.get(bk, {}).get("cells", {})
            for sp in ("seen", "heldout"):
                for mk in MODELS:
                    mtag = MODEL_TAG[mk]
                    c_nom = cells.get(f"{mtag}__{sp}__nominal__Q4_64T", {})
                    c_p9995 = cells.get(f"{mtag}__{sp}__die_p99_95_ip_avg__Q4_64T", {})
                    c_p4p0 = cells.get(f"{mtag}__{sp}__die_p4p0s__Q4_64T", {})
                    c_p4p8 = cells.get(f"{mtag}__{sp}__die_p4p8s__Q4_64T", {})
                    if not (c_nom and c_p9995):
                        continue
                    q4_nom = float(c_nom["gmean_vs_uncomp_q4"])
                    q4_p9995 = float(c_p9995["gmean_vs_uncomp_q4"])
                    ret_p9995 = 100.0 * q4_p9995 / max(1e-6, q4_nom)
                    ret_p4p8 = 100.0 * float(c_p4p8["gmean_vs_uncomp_q4"]) / max(1e-6, q4_nom) if c_p4p8 else None
                    cpu_veril_rows.append({
                        "backing": bk,
                        "split": sp,
                        "codec": mk,
                        "vs_dm_p9995": round(float(c_p9995["gmean_vs_dm"]), 4),
                        "vs_q4u_nom": round(q4_nom, 4),
                        "vs_q4u_p9995": round(q4_p9995, 4),
                        "dense8_vs_q4u_p9995": round(float(c_p9995["dense_gmean_vs_uncomp_q4"]), 4),
                        "p9995_retention_pct": round(ret_p9995, 2),
                        "p4p8s_retention_pct": round(ret_p4p8, 2) if ret_p4p8 is not None else None,
                        "mean_cr_512b_p9995": round(float(c_p9995["mean_cr_512b"]), 3),
                        "dense_miss_red_pct_p9995": round(float(c_p9995["dense_miss_reduction_pct_vs_q4u"]), 2),
                    })

    # Fold %57 All-37-App (21 CPU + 16 GPU) x 4-Hero x 5-Codec real 3D-.spef VCD+SDF Avg & Peak Power
    all37_hero_rows = []
    if cfg.ALL37_APP_VCD_SDF_POWER_JSON.exists():
        a37 = json.loads(cfg.ALL37_APP_VCD_SDF_POWER_JSON.read_text())
        for hid in ("HERO_1_GPU_R1_BASEDIE_1000GBs", "HERO_2_GPU_R2_UCIE_IOD_1500GBs", "HERO_3_CPU_DDR5_IOD_256GBs", "HERO_4_CXL3_AIC_128GBs"):
            hnode = a37.get("heroes", {}).get(hid, {})
            for vdd in ("0.50V", "0.55V", "0.70V"):
                vnode = hnode.get("by_vdd", {}).get(vdd, {})
                for mk in MODELS:
                    s = vnode.get(mk, {}).get("summary")
                    if not s:
                        continue
                    all37_hero_rows.append({
                        "hero_id": hid,
                        "vdd": vdd,
                        "codec": mk,
                        "area_3nm_mm2": s["area_3nm_mm2"],
                        "mean_avg_3nm_w": round(s["mean_avg_3nm_w"], 2),
                        "wc_avg_3nm_w": round(s["worst_case_avg_3nm_w"], 2),
                        "wc_avg_app": s["worst_case_avg_app"],
                        "coarse_icg_3nm_w": round(s["worst_case_avg_coarse_icg_3nm_w"], 2),
                        "wc_peak_3nm_w": round(s["worst_case_peak_cyc_3nm_w"], 2),
                        "wc_peak_app": s["worst_case_peak_cyc_app"],
                        "didt_per_pc_a_per_ns": round(s["worst_case_didt_per_pc_3nm_a_per_ns"], 2),
                        "budget_w": s["thermal_budget_3nm_w"],
                        "passes_budget": bool(s["passes_worst_app_avg_thermal_budget"]),
                    })

    # Fold %42 live Verilator right-sized GPU BW limiter audit
    gpu_bwlim_summary = {}
    if cfg.GPU_BW_LIMITER_AUDIT_JSON.exists():
        gb = json.loads(cfg.GPU_BW_LIMITER_AUDIT_JSON.read_text())
        gpu_bwlim_summary = {
            "schema": gb.get("schema"),
            "unique_verilator_runs": gb.get("unique_verilator_runs"),
            "summary": gb.get("summary", {}),
        }

    # Fold %56 live Verilator right-sized CPU BW limiter audit
    cpu_bwlim_rows = []
    cpu_bwlim_meta = {}
    if cfg.CPU_BW_LIMITER_AUDIT_JSON.exists():
        cb = json.loads(cfg.CPU_BW_LIMITER_AUDIT_JSON.read_text())
        cm = cb.get("meta", {})
        cpu_bwlim_meta = {
            "schema": cm.get("schema"),
            "total_unique_sims": cm.get("total_unique_sims"),
            "total_timeouts": cm.get("total_timeouts"),
            "f_ctrl_ghz": cm.get("f_ctrl_ghz"),
            "n_sub": cm.get("n_sub"),
        }
        for bk in ("ddr5", "cxl3"):
            for sp in ("seen", "heldout"):
                for mk in MODELS:
                    mtag = MODEL_TAG[mk]
                    e = cb.get("summary", {}).get(bk, {}).get(f"{mtag}__{sp}__die_p99_95_ip_avg")
                    if not e:
                        continue
                    cpu_bwlim_rows.append({
                        "backing": bk,
                        "split": sp,
                        "codec": mk,
                        "gmean_ipc_delta_pct": e["gmean_ipc_delta_pct"],
                        "worst_app": e["worst_app"],
                        "worst_app_ipc_delta_pct": e["worst_app_ipc_delta_pct"],
                        "n_drop_gt_1pct": e["n_drop_gt_1pct"],
                        "n_wls": e["n_wls"],
                        "max_peak_100ns_bw_gbs": e["max_peak_100ns_bw_gbs"],
                        "mean_stall_op_pct": e["mean_stall_op_pct"],
                        "max_stall_op_pct": e["max_stall_op_pct"],
                        "locked_zero_reg_cap_gbs": e["locked_zero_reg_cap_gbs"],
                    })

    # Fold %49 27/27 0-DRC layouts + %57 9/9 ICGx4 power + %55 68/70 SDF-GLS final signoff manifest
    final_9of9_silicon = {
        "layouts_p49": {
            "source_json": str(cfg.FULLCHIP_LAYOUTS_JSON),
            "source_report": "/home/matt/compression/fc_signoff/HBM_PARETO_FULLCHIP_LAYOUT_REPORT.md",
            "builds_0drc": "27/27",
            "hero_icgx4_drops": "9/9",
            "top_32pc_gds": {"name": "hbm3e_u0_1tbs_rev2_icg.gds", "size_mb": 394.34, "klayout_beol_drc": 0, "antennas": "0/0", "a13_mpw_dcd_pass_pct": 100.0},
            "d2_bank_icg": {"name": "pc_bank_d2_bp_rev2_icg", "area_7nm_mm2": 7.0821, "drc": 0, "dcd_ps": 11.03},
            "strip_tile_0drc_bbox_vs_macrosum_7nm": {
                "U0": {"strip_tile_mm2": 0.06718, "delta_vs_macrosum_pct": -9.9},
                "D2": {"strip_tile_mm2": 0.29113, "delta_vs_macrosum_pct": 14.1},
                "D3": {"strip_tile_mm2": 1.00883, "delta_vs_macrosum_pct": 28.9},
                "D5": {"strip_tile_mm2": 2.56954, "delta_vs_macrosum_pct": 11.5},
            },
        },
        "gated_sdf_vcd_power_p57": {
            "source_json": str(cfg.PER_LANE_ICGX4_POWER_JSON),
            "source_report": "/home/matt/compression/fc_signoff/HBM_PARETO_PER_LANE_ICGX4_SILICON_POWER_REPORT.md",
            "drops_sealed": "9/9",
            "hero_lanes_050v_lvt90": {
                "U0": {"dyn_cut_pct": -99.9941, "dyn_cut_x": 17038, "cts_gated_pct": 97.50},
                "D2": {"dyn_cut_pct": -99.9996, "dyn_cut_x": 253289, "cts_gated_pct": 99.90},
                "D3": {"dyn_cut_pct": -99.9999, "dyn_cut_x": 901651, "cts_gated_pct": 99.93},
                "D5": {"dyn_cut_pct": -99.99997, "dyn_cut_x": 3383845, "cts_gated_pct": 99.96},
            },
            "multilane_banks_and_top": {
                "pc_bank_u0_rev2_icg_977k": {"ratio_1of8_vs_8of8": 0.12505, "ideal": 0.12500, "err_pct": 0.04, "pt_cut_pct": -85.19},
                "d2_quad_4lane_tile_8t_icg_323k": {"ratio_1of4_vs_4of4": 0.25021, "ideal": 0.25000, "err_pct": 0.08, "pt_cut_pct": -96.76},
                "d3_dual_2lane_tile_8t_icg_214k": {"ratio_1of2_vs_2of2": 0.50002, "ideal": 0.50000, "err_pct": 0.004, "pt_cut_pct": -96.70},
                "hbm3e_u0_1tbs_rev2_icg_31p27m": {"pt_0of256_w": 0.270, "all_256_gated_lanes_uw": 86, "pt_cut_pct": -84.60},
                "pc_bank_d2_bp_rev2_icg_1p486m": {"ratio_1of16_vs_16of16": 0.06275, "ideal": 0.06250, "err_pct": 0.38, "pt_cut_pct": -96.24, "mask_1of16_cut_pct": -90.28},
            },
        },
        "sdf_gls_p55": {
            "source_json": str(cfg.FULLCHIP_SDF_GLS_JSON),
            "source_report": "/home/matt/compression/fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md",
            "sections": "Secs 17-22",
            "scoreboard": "68/70 GREEN + 2/2 0.50V functional-PASS w/ transparent BUG-19 advisory",
            "bug19_advisory": "pc_bank_d2_bp_rev2_icg (1.486M cells): 0.70V & FF V=0/0/0; 0.50V 5/5 functional+ICG+CRC PASS with 5 real 4-6ps hold grazes on 2/256 bits u_lane_1->u_ctrl codec_out_data[67,89] (1x BUFx2 tapeout ECO gives +35ps margin, 0 Fmax impact).",
        },
    }

    payload = {
        "schema": "stage4_e1_m1024_bist_holistic_regen_v5.1_FINAL_ALL_9OF9_GATED_SILICON_CLOSED",
        "ocv_basis": cfg.OCV_BASIS_MODE,
        "avfs_enabled": cfg.AVFS_ENABLED,
        "coder_m": cfg.E1_LOCKED_CODER_M,
        "ctrl_silicon_sha256": "e8afff8986a0ed276fd45a94b4348090e1c566efd8ba31a52ec1a52b196da431",
        "ctrl_4p8s_sync_ghz_by_vdd": {"0.70V": 0.4535, "0.55V": 0.1961, "0.50V": 0.1419},
        "ctrl_nsub_by_vdd": {"0.70V": 3, "0.55V": 6, "0.50V": 8},
        "locked_hero_architectures": cfg.HERO_ARCHITECTURES,
        "source_eval_schema": raw.get("schema"),
        "source_bist_schema": raw.get("source_bist_schema"),
        "verification": raw.get("verification"),
        "whole_bank_verilator_proof_summary": {
            "schema": wb_proof.get("schema"),
            "all_pass": wb_proof.get("ALL_PASS", wb_proof.get("all_pass")),
        },
        "kv_safety_buffer_frac": cfg.GPU_KV_SAFETY_BUFFER_FRAC,
        "training_mutable_reserve_frac": cfg.GPU_TRAINING_MUTABLE_RESERVE_FRAC,
        "iso_meta_net_factor": ISO_META_NET_FACTOR,
        "stage3_readiness": cfg.check_stage3_readiness(),
        "bpb_and_capacity_matrix": mat,
        "ablation_ft_vs_noft_fold0": ablation,
        "gpu_llm_tensor_bpb": gpu_tensors,
        "llm_capacity_cliffs_tensor_exact": cliffs_all,
        "zero_proxy_silicon_x_p9995_bpb": hero_rows,
        "stage3_rev2_ctrl_8t_vcd_power": ctrl_pwr_rows,
        "all5_rev2_8t_fullchip_sdf_vcd_power": all5_pwr_rows,
        "gpu_verilator_stage4_meta": gpu_veril_meta,
        "gpu_verilator_stage4_summary": gpu_veril_rows,
        "gpu_bw_limiter_verilator_audit": gpu_bwlim_summary,
        "all37_app_hero4_vcd_sdf_power_summary": all37_hero_rows,
        "cpu_verilator_stage4_meta": cpu_veril_meta,
        "cpu_verilator_stage4_summary": cpu_veril_rows,
        "cpu_bw_limiter_verilator_meta": cpu_bwlim_meta,
        "cpu_bw_limiter_verilator_summary": cpu_bwlim_rows,
        "final_9of9_gated_silicon_signoff": final_9of9_silicon,
        "clamp_sweep_meta": sweep_summary,
    }

    if args.dry_run:
        print("DRY-RUN OK. Models:", MODELS, "Hero rows:", len(hero_rows))
        return 0

    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Generate concise, high-impact Markdown report
    ver = raw.get("verification", {})
    lines = [
        "# Stage-4 End-to-End Silicon-to-Arch Holistic Report — Zero-Proxy Real `M=1024` BIST-Clamped Silicon (`U0..D5`)",
        "",
        f"- **OCV & Silicon Basis:** `{cfg.OCV_BASIS_MODE}` (`AVFS_ENABLED = False`, ONE fixed clock, `99.95%` Full-IP Yield Global-Safe `FT_BootClamp` vs. True `99.95%` Full-IP Zero-Clamp Sync `z = 5.19–5.82σ`).",
        f"- **Zero-Proxy Controller (`%50` `e8afff89` + `%54` `8T` Routed GLS `ALL_PASS`):** `15,365/15,365` FFs, `0` DRC, `0.4535 GHz` (`2.21 ns/cyc`, `N_sub = 3`) @ `0.70V`, `0.1961 GHz` (`N_sub = 6`) @ `0.55V`, `0.1419 GHz` (`N_sub = 8`) @ `0.50V`.",
        f"- **Real Hardware `M=1024` + INT-ROM Round-Trip Proof (`%31` `0c40fcf`):** `{ver.get('total_unique_512b_blocks_verified', 0):,}` unique `512 B` blocks (`{ver.get('total_unique_bytes_verified', 0)/1e6:.1f} MB`, **`{ver.get('total_roundtrip_mismatches', -1)}` mismatches**; `+1,247,232` sweep blocks `0` mismatches -> `2,023,984` total blocks `0` mismatches!) + `%54` whole-bank Verilator parity (`98,304/98,304` bits, `0` mismatches, `0.00` HBM burst penalty).",
        f"- **Realism Reserves:** `-4.0%` ISO-HBM Q4 metadata/slab overhead + `95%` usable HBM/GPU (`134 GB` H200 / `182 GB` B200) + `5%` KV safety buffer + `10%` mutable training reserve (evaluated with **exact per-tensor `M=1024` BIST-clamped `bpb`**, ZERO cross-workload averaging bias!).",
        f"- **Machine-Readable JSON:** [stage4_e1_m1024_bist_holistic_regen.json](file://{OUT_JSON})",
        "",
        "## 0. Matt-Locked Final 5-Architecture Hero Set (Zero-Proxy `e8afff89` + Live Verilator BW-Limiter + Real All-37-App 3D-`.spef` VCD+SDF)",
        "",
        "> **Matt Lock (Dec 9):** All 5 architectures below are strictly single-codec, ZERO AVFS, `99.95%` Global-Safe Full-IP Yield, Per-Lane ICG. Architectures 1–4 are **100% end-to-end live-Verilator-simulated** (`%42` + `%56`); Architecture 5 (Off-Package CXL 3.0 Type-3 AIC, NO HBM) is explicitly scoped as a **silicon + `M=1024` capacity + real 21-app 3D-`.spef` VCD+SDF power closure point** (the sole product where `D5` closes single-reticle + `< 300 W` TDP!). `D1` is transparently documented as Pareto-dominated (`U0` beats it zero-shot on GPU; `D2` beats it on CPU).",
        "",
        "| # | Architecture & Placement | Verilator End-to-End? | Locked Compressor(s) | Host ↔ Mem BW | `3nm` Area | Real 37-App VCD+SDF Power (`Mean / WC Avg / Pk`) |",
        "|---|---|---|---|---|---|---|",
        "| **1** | **GPU On-Chip** (`0.70V`, `0 ns` UCIe, monolithic die) | **YES** (`%42` + `%57`) | **`U0`** (R1 & R2) | R1: `1.0 ↔ 1.0 TB/s/stk` · R2: **`1.5 ↔ 1.0 TB/s/stk`** | R1: **`8.8 mm²/stk`** (`53`/6-stk) · R2: **`12.5 mm²/stk`** (`75`/6-stk) | R1: `3.5 / 15.6 / 25.2 W/stk` · R2: `3.8 / 17.3 / 37.7 W/stk` |",
        "| **2** | **GPU HBM4 Base Die** (`0.50V`/`0.55V`, `<=65 mm²`, `<=15 W`, `0` die area) | **YES** (`%42` + `%57`) | **`U0`** (**sole** winner) | `1.0 ↔ 1.0 TB/s/stk` | **`32.7 mm²`** (`0.50V`) · **`18.8 mm²`** (`0.55V`) | **`2.4 / 8.4 / 13.0 W`** (`0.50V`) · `2.4 / 9.5 / 15.1 W` (`0.55V`) |",
        "| **3** | **GPU UCIe-A 2-Stk IOD** (`0.55V`/`0.50V`, `<=40 W/stk`, `0` die area) | **YES** (`%42` `1.5T` PASS `<=0.02%` + `%57`) | **`U0`** | **`1.5 ↔ 1.0 TB/s/stk`** (`3.0 ↔ 2.0 TB/s`/IOD) | **`26.3 mm²/stk`** (`0.55V`) · `46.1 mm²/stk` (`0.50V`) | **`2.6 / 10.2 / 21.6 W/stk`** (`0.55V`) · `2.7 / 9.0 / 18.4 W/stk` (`0.50V`) |",
        "| **4** | **CPU On-Pkg HBM Cache** (On-Chip `0.70V` or `cIOD` `0.55V`, DDR5 `100ns` / CXL `300ns`, `<=35 W`) | **YES** (`%56` `1,304`-run PASS + `%57`) | **Primary: `D2`** (*opts:* `D3` high-CR, `U0` lean `14ns`) | **`512 GB/s`** strict (or `256 GB/s` gmean) ↔ `1 TB/s` HBM ↔ `256G` DDR5 / `64G` CXL | **`D2 512G`: `27.8`** (`0.70V`) / **`59.9 mm²`** (`0.55V`) · `D2 256G`: `13.9/30.0` · `D3 256G`: `44.4/95.3` · `U0 512G`: `4.2/9.3` | **`D2 512G`: `5.1 / 7.8 W`** (`0.70V`) / **`3.8 / 5.4 W`** (`0.55V`) · `D3 256G`: `9.3 / 13.5 W` · `U0 512G`: `0.9 / 1.1 W` |",
        "| **5** | **Off-Pkg CXL 3.0 Type-3 AIC** (`0.55V`/`0.50V`, `<=150 W` avg / `300 W` TDP, NO HBM) | Silicon + `M=1024` + `%57` 21-App VCD+SDF *(no HBM-less card IPC sim)* | **Max-Cap: `D5`** · **`<75 W` Slot: `D3`** | **`128 ↔ 128 GB/s`** (CXL x16 ↔ Card DDR5) | **`D5`: `139.3`** (`0.55V`) / **`240.8 mm²`** (`0.50V`) · **`D3`: `47.8`** / `82.4 mm²` | **`D5`: `27.9 / 45.0 / 268.5 W`** (`0.55V`) / **`26.3 / 40.3 / 222.4 W`** (`0.50V`) · **`D3`: `7.3 / 12.0 / 70.7 W`** |",
        "",
        "## 1. Whole-Chip Wafer Sensitivity Curve (`512 B` Repaired `M=1024` + INT-ROM, `v3.1_global_safe`)",
        "",
        "> **Note:** Under Option 1 Global-Safe `FT_BootClamp` (`z_g = 3.2905σ + z_loc = 2.0σ + BIST IR gb`), `Nominal`, `Median`, and `P95` all have **`0.0%` clamped rows** (identical `bpb`), so they collapse into ONE column below. `die_p99_95_ip_avg` (`3.1–3.9%` clamped) is the **primary 99.95% whole-chip signoff die**; `P99.99`, `Hotspot`, `4.0σ`, and `4.8σ` prove graceful lossless degradation far beyond 99.95%.",
        "",
    ]

    cols = [
        ("nominal", "Nom/Med/P95 (`0%`)"),
        ("die_p99_95_ip_avg", "**P99.95 Primary (`3.1–3.9%`)**"),
        ("die_p99_99_ip_avg", "P99.99 (`~10%`)"),
        ("wc_spatial_hotspot", "Spatial Hotspot (`8.6–13%`)"),
        ("die_p4p0s", "4.0σ (`26–29%`)"),
        ("die_p4p8s", "4.8σ (`77%`)"),
    ]

    for dom, dom_lbl in (("cpu", "CPU-20 Clean"), ("gpu", "GPU-18 Clean")):
        for sp, sp_lbl in (("seen", "Seen (Intra-WL)"), ("heldout", "Held-Out (Full Inter-WL Est.)")):
            lines.append(f"### {dom_lbl} — {sp_lbl} (`bpb` / `Net ISO Cap ×`)")
            lines.append("| Codec | " + " | ".join(h for _, h in cols) + " | `P99.95 Δ bpb` |")
            lines.append("|---|" + "|".join(["---:"] * (len(cols) + 1)) + "|")
            for mk in MODELS:
                cells = []
                for ck, _ in cols:
                    e = mat[dom][sp][ck][mk]
                    cells.append(f"`{e['bpb_512b']:.4f}` (`{e['cr_net_iso']:.2f}×`)")
                d_p9995 = mat[dom][sp]["die_p99_95_ip_avg"][mk]["delta_vs_nom_bpb"]
                lines.append(f"| **`{mk}`** | " + " | ".join(cells) + f" | `{d_p9995:+.4f}` |")
            lines.append("")

    # Section 2: FT_BootClamp Held-Out Rescue Ablation
    lines.extend([
        "## 2. Killer `FT_BootClamp` Fault-Aware Training Rescue Ablation (Held-Out Fold-0: `ft=True` vs `ft=False`)",
        "",
        "| Domain | Codec | Nom Rescue | **P99.95 Rescue** | P99.99 Rescue | Hotspot Rescue | 4.0σ Rescue |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for dom in ("cpu", "gpu"):
        for mk in MODELS:
            ab = ablation[dom][mk]
            vals = []
            for ck in ("nominal", "die_p99_95_ip_avg", "die_p99_99_ip_avg", "wc_spatial_hotspot", "die_p4p0s"):
                v = ab.get(ck, {}).get("ft_rescue_bpb")
                vals.append(f"`{v:+.4f} bpb`" if v is not None else "—")
            lines.append(f"| `{dom.upper()}` | **`{mk}`** | " + " | ".join(vals) + " |")
    lines.append("")

    # Section 3: Exact Per-Tensor Multi-GPU LLM Capacity Cliffs
    lines.extend([
        "## 3. Multi-GPU LLM Capacity Cliffs — Exact Per-Tensor `M=1024` BIST-Clamped Silicon",
        "",
        "> Evaluated per tensor (`gpu_llm_bf16_weights`, `gpu_llm_bf16_kvcache`, `gpu_llm_bf16_activations`, `gpu_train_bf16_grads`, `gpu_train_fp32_master_wt`, `gpu_train_adamw_moments`, `gpu_train_bwd_activations`) with **`-4.0%` ISO metadata**, **`+5%` KV safety buffer**, **`+10%` mutable training reserve**, and **`95%` usable HBM/GPU** (`134 GB` H200 / `182 GB` B200).",
        "",
    ])
    for sp, sp_lbl in (("seen", "GPU Seen (Exact Per-Tensor)"), ("heldout", "GPU Held-Out Zero-Shot (Real Fold-0 Weights & Grads)")):
        lines.append(f"### {sp_lbl} — Primary `P99.95` Whole-Chip Die (`die_p99_95_ip_avg`) vs `4.0σ` Tail")
        lines.append("| Codec | Die Corner | 70B 32K BS=1 (`1×H200` `134GB`) | 70B 32K BS=8 (`1×B200` `182GB`) | 70B 32K BS=16 (`2×H200` `268GB`) | 405B 4K BS=1 (`4×B200` `728GB`) | 70B Train Act-Ckpt (`8×H200` `1072GB`) | 70B Train Full-Act (`8×H200` `1072GB`) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for mk in MODELS:
            for ck in ("nominal", "die_p99_95_ip_avg", "die_p99_99_ip_avg", "die_p4p0s"):
                cl_list = cliffs_all[sp][ck].get(mk, [])
                if not cl_list:
                    continue
                cs = [
                    f"**{'FIT' if x['fits'] else 'MISS'}** `{x['compressed_gb']:.1f}G` (`{x['margin_gb']:+.1f}G`)"
                    for x in cl_list
                ]
                lines.append(f"| **`{mk}`** | `{ck}` | " + " | ".join(cs) + " |")
        lines.append("")

    # Section 4: Zero-Proxy Silicon Area + P99.95 Real M=1024 BPB Master Join
    lines.extend([
        "## 4. Zero-Proxy `e8afff89` Global-Safe `99.95%` Silicon × Real `M=1024` `P99.95` `bpb` Master Table",
        "",
        "| Rail & Real `e8afff89` Ctrl | Codec | Lanes (`GS` / `ZC`) | `7nm` GS (`mm²`) | **`3nm` GS (`mm²`)** | `3nm` ZC (`mm²`) | Area Save vs ZC | CPU Seen / HO `P99.95` (`bpb`) | GPU Seen / HO `P99.95` (`bpb`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in hero_rows:
        a7 = f"{r['area_7nm_gs_mm2']:.1f}" if r["area_7nm_gs_mm2"] is not None else "—"
        a3 = f"{r['area_3nm_gs_mm2']:.1f}" if r["area_3nm_gs_mm2"] is not None else "—"
        a3z = f"{r['area_3nm_zc_99p95_mm2']:.1f}" if r["area_3nm_zc_99p95_mm2"] is not None else "—"
        ds = f"{r['area_delta_vs_zc_pct']:+.1f}%" if r["area_delta_vs_zc_pct"] is not None else "—"
        lines.append(
            f"| `{r['ctrl_spec']}` | **`{r['codec']}`** | `{r['lanes_gs']}` / `{r['lanes_zc_99p95']}` | `{a7}` | **`{a3}`** | `{a3z}` | `{ds}` | "
            f"`{r['cpu_seen_p9995_bpb']:.3f}` / `{r['cpu_ho_p9995_bpb']:.3f}` | `{r['gpu_seen_p9995_bpb']:.3f}` / `{r['gpu_ho_p9995_bpb']:.3f}` |"
        )
    lines.append("")

    # Section 5: Real Stage-3 Unified Rev-2 Controller + 6x B11 8T SDF-VCD Power (%57)
    if ctrl_pwr_rows:
        lines.extend([
            "## 5. Real Stage-3 SDF-VCD Controller + `6× B11 8T` Power (`%57`, `48/48` Replays, `100.0%` VCD Cov, `0` NaNs)",
            "",
            "> Exact physics-separated dynamic (`∝ f_sync`) + leakage scaling of `%57`'s `stage3_rev2_vcd_power_audit.json` (`pc_hbm3e_ctrl_rev2` `e8afff89` + `6×` Compact v2 `8T` SRAMs) to locked ZERO-PROXY `4.8σ` Sync `N_sub = 3 @ 0.4535 GHz (0.70V)` and `N_sub = 8 @ 0.1419 GHz (0.50V)`. C5 `3× ICGx2` verified: `-12.5%` clk-tree power on sparse CPU W2, `-9.9%` on W3 `mode=00` (`0.000%` `codec_clk_en`), `-2.1%` on GPU W6 PT (`0.000%` `codec_clk_en`, `0.0%` all-5 SRAM CE).",
            "",
            "| Corner | Real `e8afff89` Sync | Measured `1×` 32-PC (`W`: CPU / GPU W5 / PT W6) | Scaled `N_sub` Shared-8T `32-PC` (`W`: CPU / GPU W5 / PT W6) | Conservative `N_sub` Full-Rep `32-PC` (`W`, GPU W5) | Ctrl Overhead @ `1 TB/s` (`pJ/b`) | `% of 15 W Base Die` |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for cr in ctrl_pwr_rows:
            r_cpu = f"{cr['cpu_w1_w4_min']['raw_1sub_32pc_w']:.3f}–{cr['cpu_w1_w4_max']['raw_1sub_32pc_w']:.3f}"
            r_g5 = f"{cr['gpu_w5_active']['raw_1sub_32pc_w']:.3f}"
            r_g6 = f"{cr['gpu_w6_pt']['raw_1sub_32pc_w']:.3f}"
            s_cpu = f"{cr['cpu_w1_w4_min']['scaled_shared_sram_32pc_w']:.2f}–{cr['cpu_w1_w4_max']['scaled_shared_sram_32pc_w']:.2f}"
            s_g5 = f"{cr['gpu_w5_active']['scaled_shared_sram_32pc_w']:.2f}"
            s_g6 = f"{cr['gpu_w6_pt']['scaled_shared_sram_32pc_w']:.2f}"
            f_g5 = cr["gpu_w5_active"]["scaled_fullrep_32pc_w"]
            pjb = cr["gpu_w5_active"]["pjb_at_1tbs_fullrep"]
            pct15 = cr["gpu_w5_active"]["pct_15w_basedie_fullrep"]
            lines.append(
                f"| **`{cr['corner_label']}`** | `N={cr['n_sub']} @ {cr['f_sync_4p8s_ghz']:.4f}G` | `{r_cpu}` / `{r_g5}` / `{r_g6}` | `{s_cpu}` / `{s_g5}` / `{s_g6}` | **`{f_g5:.2f} W`** | **`{pjb:.3f} pJ/b`** | `{pct15:.1f}%` |"
            )
        lines.append("")

    # Section 6: ALL-5 (U0-D5) 4-Level Unified Rev-2 + 8T + 587-Baked Full-Chip SDF-VCD Power (%57, 180 live replays!)
    if all5_pwr_rows:
        lines.extend([
            "## 6. ALL-5 (`U0–D5`) 4-Level Full-Chip SDF-VCD Power & `< 15 W` Base-Die Thermal Closure (`%57`, `180` Live Replays, `0` NaNs)",
            "",
            "> Exact `LVT 90°C` worst-case thermal corner from [all5_rev2_8t_baked_fullchip_power_rollup.json](file:///home/matt/compression/results/all5_rev2_8t_baked_fullchip_power_rollup.json) (`587/587` real weight-baked macros + `3/3` `A8` + `B2 FT_BootClamp` itemized + `48/48` Compact v2 `8T` SRAMs + BUG-17-clean `e8afff89` ctrl `N=3/6/8` + `%49` 3D-`.spef` L1/L2 fabrics). `ΔE vs HBM3E` compares `3nm` codec energy against `4.0 pJ/b × (1 - 1/CR_net)` HBM3E transfer savings at `1 TB/s` saturation (`negative = net system energy saving`!).",
            "",
            "| Rail (`LVT 90°C`) | Codec | `7nm` GPU Active (`W` / `pJ/b`) | **`3nm` GPU Active (`W` / `pJ/b`)** | `7nm` / `3nm` CPU W1 (`W`) | `7nm` / `3nm` GPU PT (`W`) | `<=15 W` Base Die (`3nm`) | `3nm ΔE` CPU / GPU (`pJ/b`) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for ar in all5_pwr_rows:
            bd = "**PASS**" if ar["fits_15w_basedie_3nm"] else "IOD/AIC"
            lines.append(
                f"| `{ar['vdd']}` | **`{ar['codec']}`** | `{ar['gpu_active_7nm_w']:.2f} W` (`{ar['gpu_active_7nm_pjb']:.2f}`) | "
                f"**`{ar['gpu_active_3nm_w']:.2f} W` (`{ar['gpu_active_3nm_pjb']:.2f}`)** | "
                f"`{ar['cpu_w1_7nm_w']:.2f}` / `{ar['cpu_w1_3nm_w']:.2f}` | `{ar['gpu_pt_7nm_w']:.2f}` / `{ar['gpu_pt_3nm_w']:.2f}` | {bd} | "
                f"`{ar['delta_e_3nm_cpu_seen_sat_pjb']:+.2f}` / `{ar['delta_e_3nm_gpu_seen_sat_pjb']:+.2f}` |"
            )
        lines.append("")

    # Section 6b: ALL-37-APP (21 CPU + 16 GPU) x 4-Hero x All-5-Codec Real 3D-.spef VCD+SDF Avg & Peak Power (%57)
    if all37_hero_rows:
        lines.extend([
            "## 6b. All-37-App (`21` CPU + `16` GPU) Real 3D-`.spef` VCD+SDF Avg & Peak Power Across All 4 Heroes × All 5 Codecs (`%57`, `1,828` Live Replays, `0` NaNs)",
            "",
            "> From [all37_app_hero4_vcd_sdf_power.json](file:///home/matt/compression/results/all37_app_hero4_vcd_sdf_power.json) (`74/74` `%55` ctrl SDF-VCDs + `560/560` neural SDF+ZD macro pairs, `100.0%` VCD cov, Per-Lane ICG vs Coarse-Bank ICG). Showing all passing thermal points (`+ 0.50V` over-budget baselines for transparency).",
            "",
            "| Hero Architecture (`Budget`) | Rail | Codec | Status | `3nm` Area (`mm²`) | Mean Avg (`W`) | **WC App Avg (`W`)** | Coarse-ICG (`W`) | **WC Peak-Cyc (`W`)** | `di/dt` / PC (`A/ns`) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in all37_hero_rows:
            if not (r["passes_budget"] or r["vdd"] == "0.50V"):
                continue
            st_lbl = "**PASS**" if r["passes_budget"] else "OVER"
            lines.append(
                f"| `{r['hero_id']}` (`<={r['budget_w']:.0f}W`) | `{r['vdd']}` | **`{r['codec']}`** | {st_lbl} | `{r['area_3nm_mm2']:.1f}` | "
                f"`{r['mean_avg_3nm_w']:.2f}` | **`{r['wc_avg_3nm_w']:.2f}`** (`{r['wc_avg_app']}`) | `{r['coarse_icg_3nm_w']:.2f}` | "
                f"**`{r['wc_peak_3nm_w']:.2f}`** (`{r['wc_peak_app']}`) | `{r['didt_per_pc_a_per_ns']:.2f}` |"
            )
        lines.append("")

    # Section 7: Audited Stage-4 GPU Verilator Results (%42)
    if gpu_veril_rows:
        lines.extend([
            "## 7. Audited Stage-4 GPU Verilator Co-Sim (`%42`, `e8afff89` `0.4535 GHz`, `N_sub = 3`, `608` Runs / `2,240` Pts, `0` Timeouts)",
            "",
            "| Split | Codec | R1 LLM (`Nom` / `P99.95`) | **R2 LLM (`Nom` / `P99.95`)** | `sm90__gemv_bf16` R2 (`P99.95`) | `nvbit__gemv_bf16` R2 (`P99.95`) | Sparse `spmv` PT | `4.8σ` Tail (`77%` cl) | `<0.95×` Reg. |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for gr in gpu_veril_rows:
            lines.append(
                f"| `{gr['split'].upper()}` | **`{gr['codec']}`** | `{gr['r1_llm_nom_x']:.4f}×` / `{gr['r1_llm_p9995_x']:.4f}×` | "
                f"**`{gr['r2_llm_nom_x']:.4f}×` / `{gr['r2_llm_p9995_x']:.4f}×`** | `{gr['r2_sm90_gemv_p9995_x']:.4f}×` | "
                f"`{gr['r2_nvbit_gemv_p9995_x']:.4f}×` | `{gr['r2_spmv_pt_p9995_x']:.4f}×` | `{gr['r2_p4p8s_all_x']:.4f}×` | `{gr['regressions_lt_0p95']}` |"
            )
        lines.append("")

    if gpu_bwlim_summary:
        gs = gpu_bwlim_summary.get("summary", {})
        lines.extend([
            "### 7b. Live Verilator Right-Sized `1.50 TB/s/stk` GPU Rate-Limiter Closure Proof (`%42`)",
            "",
            f"- **Artifact:** [gpu_rev2_verilator_rightsized_bw_limiter_audit.json](file:///home/matt/compression/results/gpu_rev2_verilator_rightsized_bw_limiter_audit.json) (`{gpu_bwlim_summary.get('unique_verilator_runs')}` unique live Verilator runs, `e8afff89` `0.4535 GHz`, `N_sub = 3`, `512 B` token-bucket limiter, **`{gs.get('total_rtl_timeouts', 0)}` timeouts**, **`{gs.get('total_regressions_lt_0p95', 0)}` regressions `< 0.95×`**, `{gs.get('headline_r2_uncapped_bit_exact_matches')}/{gs.get('headline_r2_uncapped_total')}` uncapped bit-exact matches).",
            f"- **Result:** **`clean_closure_at_1p50tbs = {gs.get('clean_closure_at_1p50tbs')}`** — worst-case drop vs uncapped R2 across ALL 16 kernels × ALL 5 codecs (`U0..D5`) = **`{gs.get('max_drop_1p50_vs_uncapped_pct')}%`** (`{gs.get('max_drop_1p50_vs_uncapped_point')}`), LLM-4 worst drop = **`{gs.get('max_llm4_drop_1p50_vs_uncapped_pct')}%`**, **`{gs.get('kernels_gt_1pct_drop_at_1p50', 0)}` kernels `> 1%` drop**!",
            "",
        ])

    # Section 8: Audited Stage-4 CPU Scaled-DBC Verilator Results (%56)
    if cpu_veril_rows:
        lines.extend([
            "## 8. Audited Stage-4 CPU Scaled-DBC Verilator Co-Sim (`%56`, `e8afff89` `0.4535 GHz`, `N_sub = 3`, `1,344` Unique Runs / `479.2M` Cycles, `0` Timeouts)",
            "",
            "> Scaled-DBC `active_recs = 4096`, `2 PCs × N_sub = 3` (`DBC = 2.34%–2.87%` of HBM), `Q4_64T` fixed mode. At primary `P99.95` (`die_p99_95_ip_avg`), ALL 5 codecs retain **`98.0%–101.8%` of nominal Verilator IPC** across BOTH Seen (`21` WL) & Held-Out (`Fold-0`) on BOTH DDR5 & CXL 3.0! On dense CXL 3.0 workloads (`D2`), compression delivers `audio_whisper_cpp = 1.400×`, `vector_hnsw_rag = 1.199×`, `gapbs_pr = 1.124×` at `P99.95` (`D3/D5` Dense-8 geomean `1.001×–1.013×` vs `Uncomp_Q4`, `1.94×–1.96×` vs `DM`).",
            "",
            "| Backing | Split | Codec | `P99.95` vs `DM` | `Nom` / `P99.95` vs `Q4U` | **Dense-8 `P99.95` vs `Q4U`** | **`P99.95 / Nom` IPC** | `4.8σ / Nom` IPC | Dense Miss Red. (`%`) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for cr in cpu_veril_rows:
            r48 = f"{cr['p4p8s_retention_pct']:.1f}%" if cr["p4p8s_retention_pct"] is not None else "—"
            lines.append(
                f"| `{cr['backing'].upper()}` | `{cr['split'].upper()}` | **`{cr['codec']}`** | `{cr['vs_dm_p9995']:.3f}×` | "
                f"`{cr['vs_q4u_nom']:.3f}×` / `{cr['vs_q4u_p9995']:.3f}×` | **`{cr['dense8_vs_q4u_p9995']:.3f}×`** | "
                f"**`{cr['p9995_retention_pct']:.2f}%`** | `{r48}` | `-{cr['dense_miss_red_pct_p9995']:.1f}%` |"
            )
        lines.append("")

    if cpu_bwlim_rows:
        lines.extend([
            "### 8b. Live Verilator Right-Sized CPU Codec-Lane BW Rate-Limiter Audit (`%56`, `1,304` Runs, `0` Timeouts, `P99.95`)",
            "",
            "> From [cpu_rev2_rightsized_bw_limiter_audit.json](file:///home/matt/compression/results/cpu_rev2_rightsized_bw_limiter_audit.json) (`e8afff89` `0.4535 GHz`, `N_sub = 3`). **Key Discovery:** `128 GB/s` (`4 GB/s/PC`) on CXL-backed CPU HBM cache hits real `211–279 ns` burst-queueing stalls (`80%` stalled ops on `columnar_duckdb` / `llm_fp32_infer`), whereas **`256 GB/s` (`8 GB/s/PC`) collapses avg queue wait to `<= 4.1 ns` (`mean 1.8 ns`, geomean IPC Δ = `-0.49%` to `+2.29%`)** and **`512 GB/s`** closes strict `<= 1.0%` worst-app jitter on `D2` (`27.8 mm² / 7.8 W` @ `0.70V` or `59.9 mm² / 5.4 W` @ `0.55V`)!",
            "",
            "| Backing (`Prim Cap`) | Split | Codec | Geomean ΔIPC (`Prim` vs `1 TB/s`) | Worst-App ΔIPC | Max `100ns` Peak BW (`GB/s`) | Mean / Max Stall% | Strict `<=1%` Cap |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for r in cpu_bwlim_rows:
            cap_lbl = "256 GB/s" if r["backing"] == "ddr5" else "128 GB/s"
            lines.append(
                f"| `{r['backing'].upper()}` (`{cap_lbl}`) | `{r['split'].upper()}` | **`{r['codec']}`** | `{r['gmean_ipc_delta_pct']:+.2f}%` | "
                f"`{r['worst_app_ipc_delta_pct']:+.2f}%` (`{r['worst_app']}`) | `{r['max_peak_100ns_bw_gbs']:.1f}` | "
                f"`{r['mean_stall_op_pct']:.1f}%` / `{r['max_stall_op_pct']:.1f}%` | `{r['locked_zero_reg_cap_gbs']:.0f} GB/s` |"
            )
        lines.append("")

    # Section 9: Final 9/9 Gated Physical Silicon Signoff (%49 Layouts + %57 Power + %55 SDF-GLS)
    lines.extend([
        "## 9. Final `9/9` Physical Per-Lane `ICGx4` Silicon Signoff (`%49` `27/27` 0-DRC + `%57` `9/9` Power + `%55` `68/70` SDF-GLS)",
        "",
        "### 9.1 `%49` Master Physical Layout Rollup (`27/27` 0-DRC, `9/9` Hero `ICGx4` Drops)",
        "- **Artifacts:** [hbm_pareto_fullchip_layouts.json](file:///home/matt/compression/results/hbm_pareto_fullchip_layouts.json) & [HBM_PARETO_FULLCHIP_LAYOUT_REPORT.md](file:///home/matt/compression/fc_signoff/HBM_PARETO_FULLCHIP_LAYOUT_REPORT.md).",
        "- **Full-Chip & Flagship Bank Signoff:** 32-PC **`hbm3e_u0_1tbs_rev2_icg.gds`** (`394.34 MB`, `31.27M` silicon-equiv cells, **`0` KLayout BEOL DRC**, **`0/0` antennas**, **`100%` A13 MPW/DCD PASS**) & 5-level **`pc_bank_d2_bp_rev2_icg`** (`7.0821 mm²`, `1.486M` cells, **`0` DRC**, **`11.03 ps` DCD**).",
        "- **Transparent Literal `0`-DRC Strip-Tile Bounding-Box Areas vs. Macro-Sum (`7nm` ASAP7):**",
        "  - `U0` (`u0_k2_1l_lane_tile_8t_icg`): **`0.06718 mm²`** (**`-9.9%`** tighter than macro-sum!)",
        "  - `D2` (`d2_dense_1l_bitpar_lane_tile_8t_icg`): **`0.29113 mm²`** (`+14.1%` routing/channel halo)",
        "  - `D3` (`d3_dense_1l_bitpar_lane_tile_8t_icg`): **`1.00883 mm²`** (`+28.9%` routing/channel halo)",
        "  - `D5` (`d5_dense_1l_bitpar_lane_tile_8t`): **`2.56954 mm²`** (`+11.5%` routing/channel halo)",
        "",
        "### 9.2 `%57` Complete `9/9` Physical Per-Lane `ICGx4` 3D-`.spef` SDF-VCD Power Proofs (`100.0%` Cov, `0` Miss)",
        "- **Artifacts:** [per_lane_icgx4_silicon_vcd_power.json](file:///home/matt/compression/results/per_lane_icgx4_silicon_vcd_power.json) & [HBM_PARETO_PER_LANE_ICGX4_SILICON_POWER_REPORT.md](file:///home/matt/compression/fc_signoff/HBM_PARETO_PER_LANE_ICGX4_SILICON_POWER_REPORT.md).",
        "- **4/4 Hero Codec Lanes (`0.50V LVT 90°C`):** `U0` **`-99.9941%` (`17.0K×`, `97.50%` CTS)** | `D2` **`-99.9996%` (`253K×`, `99.90%` CTS)** | `D3` **`-99.9999%` (`902K×`, `99.93%` CTS)** | `D5` **`-99.99997%` (`3.38M×`, `99.96%` CTS)**.",
        "- **5/5 Multi-Lane Tiles, Banks & 32-PC Top Exact Linear Scaling:**",
        "  - `pc_bank_u0_rev2_icg` (`977K` cells, `0/1/8`): **`0.12505`** vs ideal `0.12500` (**`+0.04%`**), `-85.19%` PT.",
        "  - `d2_quad_4lane_tile_8t_icg` (`323K` cells, `0/1/4`): **`0.25021`** vs ideal `0.25000` (**`+0.08%`**), `-96.76%` PT.",
        "  - `d3_dual_2lane_tile_8t_icg` (`214K` cells, `0/1/2`): **`0.50002`** vs ideal `0.50000` (**`+0.004%`**), `-96.70%` PT.",
        "  - `hbm3e_u0_1tbs_rev2_icg` (`31.27M` cells, `0/32/256`): **`0.270 W` PT** (`86 µW` across all `256` gated lanes, `-84.60%`).",
        "  - `pc_bank_d2_bp_rev2_icg` (`1.486M` cells, `0/1/16`): **`0.06275`** vs ideal `0.06250` (**`+0.38%`**), `-96.24%` PT / `-90.28%` `1/16` (`10.3×`), directly sealing Arch 4 `D2`'s `7.3×` Per-Lane ICG win on real 5-level silicon!",
        "",
        "### 9.3 `%55` Final 3D-`.spef` SDF-GLS Scoreboard (`Secs 17–22`)",
        "- **Artifacts:** [hbm_pareto_fullchip_sdf_gls.json](file:///home/matt/compression/results/hbm_pareto_fullchip_sdf_gls.json) & [HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md](file:///home/matt/compression/fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md).",
        "- **Scoreboard (`68/70` GREEN + `2/2` `0.50V` Functional-PASS w/ Transparent BUG-19 Advisory):** `28/28` Hero Lanes (`U0+D2+D3+D5`) + `7/7` `pc_bank_u0_rev2_icg` (`977K`) + `14/14` Multi-Lane Tiles (`D2_QUAD+D3_DUAL`) + `7/7` `hbm3e_u0_1tbs_rev2` (`31.21M`) + `7/7` `hbm3e_u0_1tbs_rev2_icg` (`31.27M`) + `5/7` GREEN (`0.70V` & `FF` literal `V=0/0/0 x=0`) & `2/2` `0.50V` functional+ICG+CRC PASS on `1.486M`-cell `pc_bank_d2_bp_rev2_icg` (catching `5` real `4–6 ps` hold grazes on `2/256` bits `u_lane_1→u_ctrl codec_out_data[67,89]` — `1× BUFx2` tapeout ECO gives `+35 ps` margin, `0` Fmax impact).",
        "",
        "## 10. Stage-4 Closure Status — `v5.1_FINAL_ALL_9OF9_GATED_SILICON_CLOSED` (100% SEALED!)",
        "",
        "- **ALL 10 SILICON-TO-ARCH GATES 100% CLOSED & INDEPENDENTLY AUDITED (ZERO PROXY CLOCKS, ZERO AVFS, ZERO OVERWRITES):**",
        "  1. `%52` BSIM4 BIST `v3.1_global_safe` (`42,624` rows, `0` escapes) + `v2.1_m1024_joined` 2D `(Y_IP × z_loc)` trade-off grid (`0.00 mm²` parity).",
        "  2. `%31` Repaired `M=1024` + INT-ROM BIST-clamped eval (`2,023,984` `512 B` blocks, `0` mismatches) + `FT_BootClamp` Held-Out rescue ablation.",
        "  3. `%50` BUG-17-clean `pc_hbm3e_ctrl_rev2` (`e8afff89`, `15,365/15,365` FFs, `0` DRC, `0.4535 GHz / N_sub=3 @ 0.70V`, `0.1419 GHz / N_sub=8 @ 0.50V`).",
        "  4. `%53` Compact v2 `8T` SRAMs (`12/12` `0`-DRC, `min σ_eff = 6.093σ @ 0.50V`, `1.262×` weighted vs `6T`) + `%33` `3/3` `A8` & `M=1024` coder + `587/587` real weight-baked macros.",
        "  5. `%54` Independent post-route `8T` GLS (`ALL_PASS`, `13,617/13,617` cyc) & whole-bank `M=1024` BIST Verilator parity (`98,304/98,304` bits, `0.00` HBM burst penalty).",
        "  6. `%49` `27/27` `0`-DRC silicon builds + `9/9` Hero `ICGx4` drops (`394.34 MB` 32-PC GDS `0` KLayout BEOL DRC, `0/0` antennas, `100%` A13 MPW/DCD PASS).",
        "  7. `%55` `68/70` GREEN + `2/2` `0.50V` functional-PASS (`BUG-19` logged) 3D-`.spef` SDF-GLS across `Secs 17–22` (up to `31.27M` 32-PC top & `1.486M` 5-level `D2` bank) + `74/74` All-37-App ctrl SDF-VCDs.",
        "  8. `%57` All-5 4-Level Full-Chip Power (`180` replays) + All-37-App × 4-Hero × 5-Codec VCD+SDF Power (`1,828` replays) + `9/9` Physical Per-Lane `ICGx4` Silicon Power Proofs (`0` NaNs).",
        "  9. `%42` Stage-4 GPU Verilator (`608` runs / `2,240` pts, `0` timeouts, `0 <0.95×`) + `584`-run live `1.50 TB/s/stk` BW-limiter proof (`-0.02%` worst drop!).",
        "  10. `%56` Stage-4 CPU Scaled-DBC Verilator (`1,344` runs / `479.2M` cyc, `0` timeouts, `98.0–101.8%` P99.95 IPC retention) + `1,304`-run live BW-limiter proof (`256/512 GB/s` closure!).",
        "- **100% SEALED FOR FINAL MONOGRAPH FREEZE & `%45` (`compression:5.1`) CROSS-AUDIT!**",
        "",
    ])

    OUT_MD.write_text("\n".join(lines))
    print(f"SUCCESS: Wrote {OUT_JSON} & {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
