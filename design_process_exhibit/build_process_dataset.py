#!/usr/bin/env python3
"""
Reproducible data builder for the Design-Process Speedup Exhibit (Rev 2 — Complete).
Reads saved AGY session transcripts (30 prior compression sessions), the parallel
Claude Code compression session, git commit history, and workspace artifacts up to
the updated cutoff timestamp: 2026-12-08T22:25:00Z (2026-12-08 16:25:00 CST).

Includes:
  - All 29 sourced cross-layer design iterations, reversals, & closure backtracks (DI-01..DI-29)
  - Full A7 5-pillar open-source signoff suite + post-09:10 CST Stage-4 holistic closures
  - Counterfactual work-package model (WP-1..WP-8) across 4 explicit baselines:
      B0: Path-Matched Full Co-Design Scope (incl. reversals & A7)
      B1: Standard Linear ("Oracle-Spec") Process for Same Final IP (zero detours)
      B2a/B2b: Same IP Without Variation Awareness / Low-V (0.70V nominal; reduced scope)
      B3: Reduced-Spec Single-Point NC-1 Prototype (stock cells, compiler SRAM; reduced scope)
      B4: Commercial Foundry Tapeout Context (scope-mismatched reference only)

Outputs machine-readable JSON and CSV tables in design_process_exhibit/data/.
"""
import csv
import json
import os
import re
import sqlite3
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

REPO = "/home/matt/compression"
BRAIN_DIR = "/home/matt/.gemini/antigravity-cli/brain"
DB_PATH = "/home/matt/.gemini/antigravity-cli/conversation_summaries.db"
CLAUDE_SESSIONS = [
    "/home/matt/.claude/projects/-home-matt-compression/d9c51f8b-81ed-4c95-8063-9355c8ff83fe.jsonl",
    "/home/matt/.claude/projects/-home-matt-compression/b403a450-eca5-4af4-8924-93d1673d7b61.jsonl",
]
THIS_CID = "efd729fe-d803-4e42-b73c-804019fe848d"
EXCLUDED_WAFERSCALE_CIDS = {
    "875f507a-aeb5-4426-940f-e32fe9f09b2e",  # compression-waferscale (Via-Only V4 LLM macros)
    "5577a94c-4e17-4c9f-a78b-2d1ce4c66991",  # Ternary LLM Training Cost Estimation (6:training-overhead)
    "cbd1f9d5-2ea5-42fd-89e4-cbd3077645b0",  # Hardware LLM Batching And Throughput (7:waferscale)
    "2bb3be11-f160-42c2-833a-01b9330a115c",  # Subagent of 42fb713a: Waferscale LM survey (Paper 2)
    "5ae6dba8-1687-46bd-81ce-0cde329cf653",  # Subagent of 42fb713a: Waferscale LM audit (Paper 2)
    "d30a60c1-c181-419f-80d5-d393415ad44e",  # Subagent of 42fb713a: Analog CMOS / transistor audit (Paper 4)
    "6e6f0104-f9a0-4470-b150-496cbc17524e",  # Wafer-Scale Attention 7nm Hardening (13:attn-hardening)
    "4758f50c-8c90-4506-886b-f7ae66dfc409",  # Active Learning For LLMs (14:cirriculum)
}
# Session e3821dca (hashformer-attention) switched after 2026-12-08T22:25:00Z to 0.6B/150M waferscale LLM attention experiments
SESSION_CUTOFF_OVERRIDES = {
    "e3821dca-df6c-4488-8c70-49c948e7fc4b": datetime(2026, 12, 8, 22, 25, 0, tzinfo=timezone.utc).timestamp(),
}
# Individual off-project (transistor / waferscale / attention-hardening) prompts inside shared sessions
EXCLUDED_OFFPROJECT_PROMPTS = {
    # Dec 9-10 pure transistor / waferscale prompts in 42fb713a
    ("42fb713a", "2026-12-09T17:54:03"),
    ("42fb713a", "2026-12-10T03:54:55"),
    ("42fb713a", "2026-12-10T16:27:58"),
    ("42fb713a", "2026-12-10T16:38:02"),
    ("42fb713a", "2026-12-10T16:41:34"),
    ("42fb713a", "2026-12-10T16:47:23"),
    ("42fb713a", "2026-12-10T16:51:17"),
    # Dec 11-12 pure transistor & waferscale-attention prompts in 42fb713a
    ("42fb713a", "2026-12-11T20:19:45"),
    ("42fb713a", "2026-12-11T20:20:48"),
    ("42fb713a", "2026-12-11T20:30:41"),
    ("42fb713a", "2026-12-11T20:47:33"),
    ("42fb713a", "2026-12-11T20:51:16"),
    ("42fb713a", "2026-12-11T20:51:59"),
    ("42fb713a", "2026-12-12T02:57:01"),
    ("42fb713a", "2026-12-12T02:58:34"),
    ("42fb713a", "2026-12-12T03:05:01"),
    ("42fb713a", "2026-12-12T03:06:44"),
    ("42fb713a", "2026-12-12T03:08:20"),
    ("42fb713a", "2026-12-12T12:53:00"),
    ("42fb713a", "2026-12-12T13:15:01"),
    ("42fb713a", "2026-12-12T13:17:23"),
    ("42fb713a", "2026-12-12T13:18:06"),
    ("42fb713a", "2026-12-12T13:26:18"),
    ("42fb713a", "2026-12-12T13:29:31"),
    # Dec 15 waferscale attention hardening launch in 3f332589
    ("3f332589", "2026-12-15T23:23:32"),
    # Dec 16 pure transistor paper rewrite burst in 42fb713a (keeping #3657 circuits schematics)
    ("42fb713a", "2026-12-16T13:43:32"),
    ("42fb713a", "2026-12-16T13:47:07"),
    ("42fb713a", "2026-12-16T13:48:15"),
    ("42fb713a", "2026-12-16T13:50:13"),
    ("42fb713a", "2026-12-16T13:54:53"),
    ("42fb713a", "2026-12-16T14:12:09"),
    ("42fb713a", "2026-12-16T14:20:52"),
    ("42fb713a", "2026-12-16T17:50:37"),
    ("42fb713a", "2026-12-16T17:55:55"),
    # Dec 18 pure transistor / Thompson abstract burst in 42fb713a (before #3990 compression switch)
    ("42fb713a", "2026-12-18T12:47:37"),
    ("42fb713a", "2026-12-18T12:50:11"),
    ("42fb713a", "2026-12-18T12:52:40"),
    ("42fb713a", "2026-12-18T12:53:25"),
    ("42fb713a", "2026-12-18T12:54:50"),
    ("42fb713a", "2026-12-18T12:56:42"),
    ("42fb713a", "2026-12-18T13:11:40"),
    ("42fb713a", "2026-12-18T13:14:44"),
    ("42fb713a", "2026-12-18T13:15:56"),
    ("42fb713a", "2026-12-18T13:18:15"),
}
OUT_DATA = os.path.join(REPO, "design_process_exhibit", "data")

CST = timezone(timedelta(hours=-6))
CUTOFF_UTC = datetime(2026, 12, 25, 16, 22, 0, tzinfo=timezone.utc)
CUTOFF_TS = CUTOFF_UTC.timestamp()


def parse_ts(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def fmt_utc(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fmt_cst(ts):
    return datetime.fromtimestamp(ts, tz=CST).strftime("%Y-%m-%d %H:%M:%S CST")


def extract_req(content):
    m = re.search(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", content, re.S)
    return m.group(1).strip() if m else content.strip()


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def load_compression_cids():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        """
        SELECT conversation_id, title, parent_conversation_id, nesting_depth
        FROM conversation_summaries
        WHERE workspace_uris LIKE '%compression%'
        """
    ).fetchall()
    conn.close()
    return {
        r[0]: {"title": r[1], "parent": r[2], "depth": r[3]}
        for r in rows
        if r[0] != THIS_CID and r[0] not in EXCLUDED_WAFERSCALE_CIDS
    }


def active_time_from_events(timestamps, gap_min, pad_min=0.0):
    ts = sorted(t for t in timestamps if t is not None)
    if not ts:
        return 0.0, 0, []
    gap_s = gap_min * 60.0
    pad_s = pad_min * 60.0
    bursts = []
    b_start = b_end = ts[0]
    b_cnt = 1
    for t in ts[1:]:
        if t - b_end <= gap_s:
            b_end = t
            b_cnt += 1
        else:
            bursts.append((b_start, b_end, b_cnt))
            b_start = b_end = t
            b_cnt = 1
    bursts.append((b_start, b_end, b_cnt))
    total_s = sum((e - s) + pad_s for s, e, _ in bursts)
    return total_s / 3600.0, len(bursts), bursts


def intervals_from_steps(timestamps, gap_min):
    ts = sorted(t for t in timestamps if t is not None)
    if not ts:
        return []
    gap_s = gap_min * 60.0
    ivs = []
    s = e = ts[0]
    for t in ts[1:]:
        if t - e <= gap_s:
            e = t
        else:
            ivs.append((s, max(e, s + 10.0)))
            s = e = t
    ivs.append((s, max(e, s + 10.0)))
    return ivs


def union_intervals(all_ivs):
    if not all_ivs:
        return []
    ivs = sorted(all_ivs)
    merged = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def build_sourced_event_ledger():
    """
    29 rigorously scoped, independently verifiable design iterations, reversals, and
    closure backtracks (DI-01..DI-29) through 2026-12-08 16:25 CST.
    """
    events = [
        {
            "date_cst": "2026-11-27 to 2026-11-28",
            "timestamp_utc": "2026-11-28T14:17:51Z",
            "type": "Reversal",
            "is_reversal": True,
            "is_substantial_relayout": False,
            "is_closure_backtrack": False,
            "direction": "ML -> Circuits",
            "upward_feedback": False,
            "title": "DiffLogic / LUT-6 / Evo-NAND / VQ Abandoned -> Ternary HashFormer Pivot",
            "trigger": "LUT-6, DiffLogic, evolutionary NAND, sparse/EMA hash, and VQ codebooks failed to beat zstd+dict at viable hardware cost.",
            "outcome": "Archived 4 dropped directions to failed/* git branches; pivoted to W1.58 ternary HashFormer with O(1) hash-indexed memory.",
            "turnaround_note": "~20 h exploration to pivot",
            "git_commits": ["fa69b00", "8782b08", "0a94a72", "9af032d", "8a5b7e4"],
            "artifacts": ["README.md"],
            "transcript_anchors": ["d5daa29e#0", "d5daa29e#1315"],
        },
        {
            "date_cst": "2026-11-29 to 2026-12-02",
            "timestamp_utc": "2026-11-29T14:18:46Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": False,
            "direction": "ML -> Circuits -> Layout",
            "upward_feedback": False,
            "title": "Gen-1 Heterogeneous CSE Macro Compiler & Unrolled 2.1M ASAP7 Full-Flow P&R",
            "trigger": "Needed real placed-and-routed 7nm area/energy/timing rather than analytical MAC estimates.",
            "outcome": "Built SKY130/ASAP7 CSE macro compiler (0.095 um2/MAC Track A, frozen-FEOL ECO Track B) and closed full-flow ASAP7 P&R of unrolled 2.1M HashFormer.",
            "turnaround_note": "~2.5 d Gen-1 compiler + full-flow P&R",
            "git_commits": ["8c37def"],
            "artifacts": ["MACRO_HANDOFF_BRIEF.md", "asic_unrolled_v3_2m/FULL_FLOW_ASAP7_REPORT.md"],
            "transcript_anchors": ["be5a1ff4#0"],
        },
        {
            "date_cst": "2026-12-01 to 2026-12-03",
            "timestamp_utc": "2026-12-01T22:54:53Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": False,
            "direction": "Arch <-> ML",
            "upward_feedback": True,
            "title": "Cache-Line Latency Track (NanoCache-4C) & Closed-Loop Arch-Sim Feedback",
            "trigger": "Explored 1-5 cycle 64B/128B LLC compression and built closed-loop simulator exporter feeding uncompressible eviction-triggering lines back to training.",
            "outcome": "Quantified cache-line vs 4KB/512B HBM latency/ratio trade-offs; established Ramulator2/O3 architectural sim infrastructure reused for HBM.",
            "turnaround_note": "~28 h track launch + closed-loop sim",
            "git_commits": ["65b8002"],
            "artifacts": ["CACHE_COMPRESSION_HANDOFF_BRIEF.md", "ARCH_SIM_HANDOFF_BRIEF.md", "reports/Cache_Compression_Results_Report.pdf"],
            "transcript_anchors": ["0984be63#0", "1acf48d7#0", "0984be63#40"],
        },
        {
            "date_cst": "2026-12-01",
            "timestamp_utc": "2026-12-02T00:55:37Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": False,
            "direction": "Circuits -> ML",
            "upward_feedback": True,
            "title": "HashFormerV3 Lock-In (W1.58 x A4 INT4 + ReLU^2 + SubLN + Tied-Key + 4-Way Copy)",
            "trigger": "Silicon area/switching-energy feedback motivated eliminating multipliers, shrinking activation width to INT4, and maximizing dynamic FFN sparsity (also pruned GDN and ROM-heavy front end).",
            "outcome": "Standardized all tracks on W1.58 x A4 + ReLU^2 (97.5% FFN zeros enabling Chunk32 zero-skip), shared K/Q, and 4-way direct byte copy.",
            "turnaround_note": "~6 h sweep to cross-track lock-in",
            "git_commits": ["4faa0c2", "ffdc9f7", "b049b4e", "e849604"],
            "artifacts": ["README.md"],
            "transcript_anchors": ["be5a1ff4#206", "3f332589#276", "b28a6892#230"],
        },
        {
            "date_cst": "2026-12-02 to 2026-12-04",
            "timestamp_utc": "2026-12-04T14:23:55Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": False,
            "direction": "Circuits <-> Layout",
            "upward_feedback": True,
            "title": "LAGS Bit-Serial Macros & 5-Track v6-ECO Full-Chip Signoff + Custom Cell .lib Char",
            "trigger": "Low-voltage energy target motivated LAGS bit-serial macros and replacing analytical estimates with native SPICE-characterized custom cells (mirror adder, 7:3 counter, 4b TCFF) + initial 8T SRAM/ROM + 5 parallel signoff specialists.",
            "outcome": "Closed 39-macro v6-ECO signoff (10,174 routed nets) with multi-V SPICE .libs (0.70/0.50/0.40/0.34V) and produced P&R playbook fed into HBM PHY.",
            "turnaround_note": "~23.5 h from 5-track launch to v6-ECO signoff",
            "git_commits": ["8c37def", "e10232a"],
            "artifacts": ["fc_signoff/FULLCHIP_SIGNOFF_REPORT_v6_eco.md", "fc_signoff/FC_FEEDBACK_FOR_HBM_COMPRESSOR.md"],
            "transcript_anchors": ["be5a1ff4#217", "4eeab4d9#0", "a32892d4#196", "3f332589#3169"],
        },
        {
            "date_cst": "2026-12-04 to 2026-12-05",
            "timestamp_utc": "2026-12-05T01:18:03Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": False,
            "direction": "Circuits -> ML",
            "upward_feedback": True,
            "title": "Variable-Sigma SPICE Monte Carlo -> FT_BootClamp Fault-Aware Training",
            "trigger": "Near-threshold variation (4.8sigma delay tails) threatened excessive lane counts; compression-mc characterized variable-sigma (1.0-6.0sigma) delay distributions.",
            "outcome": "Trained all 5 models with random row clamping (FT_BootClamp); 10-seed eval showed <=0.010 bpb CPU / <=0.006 bpb GPU loss at 1.2% clamped rows.",
            "turnaround_note": "~13 h from MC char handoff to 10-seed eval",
            "git_commits": ["cea574e", "257591d"],
            "artifacts": ["FT_BOOTCLAMP_V6_ECO_TRAINING_HANDOFF.md", "HBM_PHY_7NM_FINAL_PARETO_FT_REPORT.md"],
            "transcript_anchors": ["a32892d4#374", "d5daa29e#4931"],
        },
        {
            "date_cst": "2026-12-04 to 2026-12-05",
            "timestamp_utc": "2026-12-05T03:39:33Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": True,
            "direction": "Circuits -> Layout",
            "upward_feedback": True,
            "title": "Full Stock-Cell (103 ASAP7) + Custom-Cell (21 GDS) Multi-V SPICE .lib Recharacterization",
            "trigger": "Stock ASAP7 PDK ships only nominal 0.70V/0.63V libraries; Matt asked to replace analytical low-V estimates with native SPICE-characterized .libs down to 0.50/0.40/0.34V (TT/SS, SLVT/LVT).",
            "outcome": "Characterized 103/103 used stock ASAP7 standard cells (asap7_used71_<VT>_<CORNER>.lib) + 21/21 custom GDS cells (v5_custom_cells) from transistor-level SPICE, replacing scaled estimates across all STA/P&R flows.",
            "turnaround_note": "~13.5 h parallel SPICE cell characterization across corners",
            "git_commits": [],
            "artifacts": ["fc_signoff/HANDOFF_CELLS.md", "fc_signoff/FULLCHIP_SIGNOFF_REPORT_v6_eco.md", "fc_signoff/A7_OPENSOURCE_SIGNOFF_REPORT.md"],
            "transcript_anchors": ["4eeab4d9#0", "4eeab4d9#1212", "a32892d4#1308"],
        },
        {
            "date_cst": "2026-12-04",
            "timestamp_utc": "2026-12-05T03:06:39Z",
            "type": "Reversal",
            "is_reversal": True,
            "is_substantial_relayout": False,
            "is_closure_backtrack": True,
            "direction": "Layout / Arch -> ML",
            "upward_feedback": True,
            "title": "Multi-Stream HBM-MoE Killed -> Pure In-Order Dense (E=1) 5-Point Pareto Pivot",
            "trigger": "Signoff-calibrated matched showdown showed fixed front/back-end energy eroded MoE gains, while in-order HBM delivery required per-expert queues/crossbars and 22x area for 32 experts.",
            "outcome": "Matt killed MoE for HBM PHY and pivoted the entire roadmap to 5 Pure-Dense models (NC-1..NC-5 / U0, D1, D2, D3, D5).",
            "turnaround_note": "~5 h from showdown completion to cross-track pivot",
            "git_commits": ["1a7a3f0", "ba3e1f9", "60475f6", "e10232a", "7bbb5bc"],
            "artifacts": ["DENSE_VS_MOE_V2_SHOWDOWN_REPORT.md", "HBM_PHY_7NM_DENSE_SHOOTOUT_REPORT.md"],
            "transcript_anchors": ["3f332589#3523", "d5daa29e#5079", "a32892d4#748"],
        },
        {
            "date_cst": "2026-12-05",
            "timestamp_utc": "2026-12-05T13:07:39Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": False,
            "direction": "Circuits -> ML",
            "upward_feedback": True,
            "title": "Hardware Divider Removal -> ExactNorm + Power-of-2 ShiftRescale Retraining",
            "trigger": "Circuit signoff flagged floating/divider normalization overhead in compact PHY lanes.",
            "outcome": "Replaced normalization with integer ExactNorm + power-of-2 ShiftRescale; retrained models improved compression (-0.142 bpb on U0).",
            "turnaround_note": "~6 h retrain + Pareto eval",
            "git_commits": ["d92671f"],
            "artifacts": ["HBM_PHY_7NM_EXACTNORM_PARETO_REPORT.md"],
            "transcript_anchors": ["d5daa29e#5352", "d5daa29e#5405"],
        },
        {
            "date_cst": "2026-12-05",
            "timestamp_utc": "2026-12-05T18:21:45Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": True,
            "direction": "Arch -> ML",
            "upward_feedback": True,
            "title": "Real-Memory Corpus SHA-256 Deduplication & 40-Fold Zero-Shot LOO Re-Validation",
            "trigger": "Audit of initial real-memtrace corpora flagged page overlap; required strict 0% SHA-256 train/test deduplication and unseen-workload generalization proofs.",
            "outcome": "Rebuilt clean deduplicated 21-WL CPU + 19-WL GPU corpora and completed 40-fold LOO evals (NC-3/NC-4 beat zstd-3 zero-shot on CPU; NC-1 beats zstd-19 & DFloat11 on GPU).",
            "turnaround_note": "~13 h end-to-end dedup + 40-fold LOO",
            "git_commits": ["58ccf0f", "cf1d5de", "88511bf", "2bf4dd0", "622b42e", "303473e", "7fc0630"],
            "artifacts": ["HBM_PHY_7NM_MEMTRACE_PARETO_REPORT.md", "HBM_PHY_7NM_GPU_PARETO_REPORT.md"],
            "transcript_anchors": ["d5daa29e#5580"],
        },
        {
            "date_cst": "2026-12-05",
            "timestamp_utc": "2026-12-05T19:24:14Z",
            "type": "Reversal",
            "is_reversal": True,
            "is_substantial_relayout": False,
            "is_closure_backtrack": False,
            "direction": "Layout / Arch -> Microarch",
            "upward_feedback": True,
            "title": "Design A (bw_only) Dropped -> Unified Design B (cap_bw + Tri-Mode) Locked",
            "trigger": "Physical area rollout showed Design B (capacity + bandwidth + pass-through) cost only +0.14 mm2/TB (+0.76%) over bandwidth-only Design A.",
            "outcome": "Dropped Design A across all 5 Pareto points to focus physical signoff on unified capacity+bandwidth controller.",
            "turnaround_note": "<1 h decision propagated across panes",
            "git_commits": [],
            "artifacts": ["HBM3E_1TBPS_IO_BANKING_REPORT.md", "fc_signoff/HBM_PARETO_FULLCHIP_LAYOUT_REPORT.md"],
            "transcript_anchors": ["319039d4#160"],
        },
        {
            "date_cst": "2026-12-05",
            "timestamp_utc": "2026-12-05T21:53:33Z",
            "type": "Reversal",
            "is_reversal": True,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Circuits / Layout -> Microarch",
            "upward_feedback": True,
            "title": "Bit-Serial (BitSer_TDM4) Reversed -> Tiled Bit-Parallel (BitPar_TDM1) Across D1-D5",
            "trigger": "Hardened Pass-1 BitPar_TDM1 vs Pass-2 BitSer_TDM4 macros (10/10 0-DRC) showed tiled BitPar_TDM1 avoided bit-serial latency/control overhead at competitive density.",
            "outcome": "Matt approved switching D1, D2, D3, and D5 off 4-cut BitSer_TDM4 onto tiled BitPar_TDM1 macros for full-chip layouts.",
            "turnaround_note": "~19 h from BitSer/BitPar dual hardening to switch",
            "git_commits": [],
            "artifacts": ["HBM_PHY_7NM_MACROS_V2_REPORT.md", "fc_signoff/HBM_PARETO_FULLCHIP_LAYOUT_REPORT.md"],
            "transcript_anchors": ["319039d4#602"],
        },
        {
            "date_cst": "2026-12-05",
            "timestamp_utc": "2026-12-05T22:44:54Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Verification -> Layout",
            "upward_feedback": True,
            "title": "BUG-01 (2,002 Flop Reset/Set Swap) & BUG-02 (Bank Deadlock) Tapeout ECOs",
            "trigger": "Independent 4-state post-route gate-level sim caught Yosys .RESETN/.SETN inversion on 2,002 controller flops (0/8 pass) and bank arbiter deadlock despite 0-DRC closure.",
            "outcome": "Re-synthesized, re-hardened controller (Fmax 1.390 -> 1.415 GHz, identical footprint/pins, 0 DRC) and fixed 34-flop bank arbiter; independently re-verified 8/8 in 19 minutes.",
            "turnaround_note": "19 min discovery -> PnR ECO -> independent signoff",
            "git_commits": [],
            "artifacts": ["fc_signoff/HBM_PARETO_32PC_VERIFICATION_REPORT.md", "HBM3E_1TBPS_IO_BANKING_REPORT.md"],
            "transcript_anchors": ["3f332589#4248", "ad68e999#447", "ad68e999#522"],
        },
        {
            "date_cst": "2026-12-05",
            "timestamp_utc": "2026-12-05T22:53:53Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": False,
            "direction": "Circuits -> Microarch",
            "upward_feedback": True,
            "title": "Single-Rail N-Way Bank-Interleaved Sub-Controller Architecture",
            "trigger": "Multi-voltage operation (0.70/0.55/0.50/0.45V) risked level-shifter & dual-rail complexity between lanes and controller.",
            "outcome": "Locked single-rail N-way interleaved sub-controllers per PC (2/3/4/6-way glue macros hardened and verified) keeping entire codec on one supply rail.",
            "turnaround_note": "~1 h arch lock; glue hardened Dec 6",
            "git_commits": [],
            "artifacts": ["CTRL_ZSMALLOC_AND_NWAY_GLUE_HANDOFF.md", "HBM3E_1TBPS_IO_BANKING_REPORT.md"],
            "transcript_anchors": ["319039d4#791", "ad68e999#494"],
        },
        {
            "date_cst": "2026-12-05 to 2026-12-06",
            "timestamp_utc": "2026-12-06T04:41:55Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Signoff (SDF-GLS) -> Circuits / Layout",
            "upward_feedback": True,
            "title": "BUG-03 (3 Leaf Macros CTS+Hold) & BUG-04/05 (6-Tile + Bank H-Tree Re-Layout)",
            "trigger": "3D-SPEF timing-annotated SDF-GLS invalidated earlier ideal-clock 0-DRC blocks: 11,425+ hold violations (BUG-03), coder X-circulation (BUG-04), and 4.7-23.5 ns clock skew (BUG-05).",
            "outcome": "Rebuilt CTS & hold buffers on 3 pin-locked leaf macros and executed 6/6 symmetric BUFx24 H-tree tile re-layouts + 3-corner SDF-GLS signoff in 2h 10m.",
            "turnaround_note": "2h 10m for 6/6 tile H-tree ECO + 3-corner SDF-GLS",
            "git_commits": [],
            "artifacts": ["HBM_PHY_7NM_MACROS_V2_REPORT.md", "fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md"],
            "transcript_anchors": ["dd5c2933#888", "dd5c2933#1051", "319039d4#1657"],
        },
        {
            "date_cst": "2026-12-06 to 2026-12-07",
            "timestamp_utc": "2026-12-07T01:55:23Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": True,
            "direction": "Audit (Monograph) -> Full Stack",
            "upward_feedback": True,
            "title": "Independent Monograph Audit (WEAKNESSES.md) + B7 0.80x Energy Factor Retracted",
            "trigger": "Parallel Claude monograph audit cataloged P0/P1 physical gaps (stand-in weights A1/A2, black-box SRAMs A10, unbuilt BootClamp B2, normalizer A8, MC tail B10, 6T Vmin B11, coder E1, controller D1-D9) and invalidated the 0.80x SPICE energy factor (B7, flipping 3 placement verdicts).",
            "outcome": "Dropped 0.80x factor for full stimulus-replayed VCD power and launched coordinated multi-pane closure sprint across all active hardware, MC, SRAM, macro, verification, and arch panes.",
            "turnaround_note": "~10 h audit -> 36 h closure sprint",
            "git_commits": ["84c52f8"],
            "artifacts": ["reports/claude/WEAKNESSES.md", "POST_SIGNOFF_COSIM_SPEC.md"],
            "transcript_anchors": ["d9c51f8b#32", "1acf48d7#1630"],
        },
        {
            "date_cst": "2026-12-06 to 2026-12-07",
            "timestamp_utc": "2026-12-07T08:25:51Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Signoff (SDF-GLS) -> Layout",
            "upward_feedback": True,
            "title": "Top-Level 32-PC Clock Collapse (BUG-06/07/08a/08b) -> 264x INVx13 Zero-DCD Clock Rebuild",
            "trigger": "Hierarchical SDF-GLS invalidated earlier 0-DRC bank/top closures: BUG-06 in pc_bank_u0/d1, BUG-07 in SRAM Verilator link, and critical BUG-08a/b on 32-PC top (3.9 ns unbalanced branch + +330 ps buffer duty-cycle pulse collapse failing 0.342/1.20 GHz).",
            "outcome": "Closed BUG-06 (16/16 corners on U0+D1 banks) and rebuilt 32-PC top clock distribution using 264x INVx13 zero-DCD inverter pairs.",
            "turnaround_note": "~1.5 h from BUG-08a/b catch to zero-DCD top fix",
            "git_commits": [],
            "artifacts": ["fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md", "reports/claude/WEAKNESSES.md"],
            "transcript_anchors": ["ad68e999#702", "3f332589#4893", "3f332589#5087", "319039d4#2813", "3f332589#5129"],
        },
        {
            "date_cst": "2026-12-06 to 2026-12-07",
            "timestamp_utc": "2026-12-07T14:42:29Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": False,
            "direction": "Arch -> Microarch",
            "upward_feedback": True,
            "title": "CPU DRAM-Cache 10-Variant Architecture Exploration -> CPU_HBM_DRAM_CACHE_CTRL_SPEC",
            "trigger": "Full-system CPU+HBM+DDR5/CXL sims revealed 4KB read/write amplification and true in-HBM tag capacity overhead.",
            "outcome": "Iterated 10 architectural variants in ~18 h (Lazy Comp, 512B Sectored, 4KB Miss Filter, Set-Dueling FITS, Hybrid 64B/512B, Dual-Mode, True-Tag, 3-Wall, Strict R1), locking pure 512B CPU mode.",
            "turnaround_note": "~18 h across 10 full-system report iterations",
            "git_commits": [],
            "artifacts": [
                "CPU_DBC_LLC_MODE_PREDICTOR_REPORT.md",
                "CPU_HBM_DRAM_CACHE_TRUE_TAG_AUDIT_REPORT.md",
                "CPU_HBM_DRAM_CACHE_CTRL_SPEC.md",
            ],
            "transcript_anchors": ["ab460672#1011", "3f332589#5240"],
        },
        {
            "date_cst": "2026-12-07",
            "timestamp_utc": "2026-12-07T16:40:47Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": True,
            "direction": "Verification / SDF-GLS -> Microarch / Layout",
            "upward_feedback": True,
            "title": "1.66B-Cycle Verilator Deadlock (BUG-10..13) & 836k-Cell Bank Feedthrough Backtrack (BUG-14/A4)",
            "trigger": "Full 308-run Verilator sweep (1.66B cycles) exposed BUG-10a/b/c, BUG-11a/b/c, BUG-12, and permanent silicon deadlock BUG-13a/b; meanwhile 836,893-cell zero-blackbox bank SDF-GLS caught BUG-14 and 3.5-3.7 ns comb feedthrough capping the 'closed' NC-1 bank at 0.26-0.30 GHz.",
            "outcome": "Fixed all Verilator RTL deadlocks and baked mandatory registered 256-bit controller I/O boundaries directly into Unified Rev-2 spec.",
            "turnaround_note": "~4 h from deadlock/A4 catch to Rev-2 spec lock",
            "git_commits": [],
            "artifacts": ["CPU_DRAMCACHE_STAGE1_VERILATOR_COSIM_V2_REPORT.md", "fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md"],
            "transcript_anchors": ["319039d4#3106", "cb5d3c7b#963", "cb5d3c7b#993", "319039d4#3125"],
        },
        {
            "date_cst": "2026-12-07",
            "timestamp_utc": "2026-12-07T21:38:58Z",
            "type": "Reversal",
            "is_reversal": True,
            "is_substantial_relayout": False,
            "is_closure_backtrack": True,
            "direction": "Arch + Signoff -> Microarch",
            "upward_feedback": True,
            "title": "Regime-2 Paused & Tri-Mode Replaced -> Unified 512B-Only Rev-2 Controller + Verilator Co-Sim",
            "trigger": "Combined CPU (2,920 runs) + GPU pre-spec proofs with 836k-cell bank SDF-GLS feedthrough finding (A4) and D1/D3/D9/D11/D15 controller audit.",
            "outcome": "Paused Regime-2, unified onto 512B-only Rev-2 Controller (32KB/PC DBC, N_MSHR bumped 16->32, registered 256b I/O), closed BUG-R2-01..09 in Verilator, and reconciled D11/D15 behavioral-vs-RTL hold.",
            "turnaround_note": "~7 h from Regime-2 pivot to 9/9 green Verilator Rev-2",
            "git_commits": [],
            "artifacts": [
                "UNIFIED_REV2_CONTROLLER_SPEC.md",
                "CPU_REV2_STAGE1_VERILATOR_COSIM_REPORT.md",
                "GPU_REV2_STAGE1_VERILATOR_COSIM_REPORT.md",
                "CPU_REV2_4561851B_UNIFIED_ALL21_REPORT.md",
            ],
            "transcript_anchors": ["319039d4#2995", "3f332589#5457", "3f332589#5489", "1acf48d7#2397"],
        },
        {
            "date_cst": "2026-12-06 to 2026-12-07",
            "timestamp_utc": "2026-12-07T23:44:34Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": False,
            "direction": "ML -> Layout",
            "upward_feedback": False,
            "title": "587/587 Real Trained GPU-Weight-Baked Macros Placed, Routed & Verified (0 DRC)",
            "trigger": "Weakness A1/A2: first-pass layouts used generic stand-in weight tiles rather than actual trained weights across NC-1..NC-5.",
            "outcome": "Restructured CSE adder trees and placed/routed 584 matrix/head macros + 3 state controllers (2,485,992 ternary weights, 869,472 nonzeros, >=2.00 GHz @ 0.70V, 0 DRC, pin-compatible).",
            "turnaround_note": "~28 h sharded across local + legion-wsl + windows-wsl",
            "git_commits": [],
            "artifacts": ["WEIGHT_BAKED_ALL5_MACROS_HANDOFF.md", "HBM_PHY_7NM_ALL5_WEIGHT_BAKED_MACROS_REPORT.md"],
            "transcript_anchors": ["3f332589#5350", "319039d4#3321"],
        },
        {
            "date_cst": "2026-12-07",
            "timestamp_utc": "2026-12-08T01:55:39Z",
            "type": "Reversal",
            "is_reversal": True,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Circuits (BSIM4) -> Layout",
            "upward_feedback": True,
            "title": "6T HD SRAM Reversed -> Decoupled-Read 8T SRAM Redesign & 12-Macro Re-Layout (B11 Pass 1)",
            "trigger": "After closing 15 custom 1:1:1 6T HD SRAM/ROM blocks (A10), BSIM4 near-threshold read-stability audit (B11) exposed 6T SNM failure at 0.50V.",
            "outcome": "Matt ordered upgrading all 12 R/W SRAMs to 0-DRC Decoupled-Read 8T (0.0583 um2/bit, 9.37sigma read / 6.16-6.32sigma write @ 0.50V w/ capacitive WL boost).",
            "turnaround_note": "~9.5 h from 6T report to 8T 12-macro closure",
            "git_commits": [],
            "artifacts": [
                "fc_signoff/HBM_PARETO_COMPILED_SRAMS_REPORT.md",
                "fc_signoff/HBM_PARETO_COMPILED_SRAMS_8T_REPORT.md",
            ],
            "transcript_anchors": ["5e47db0e#527", "319039d4#3340"],
        },
        {
            "date_cst": "2026-12-07 to 2026-12-08",
            "timestamp_utc": "2026-12-08T03:04:09Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Circuits (SRAM) -> Layout",
            "upward_feedback": True,
            "title": "B11 Compact v2 8T Bitcell Re-Spin (2.0x -> 1.30x Area) + Baked-Lane Re-Layouts & BUG-15/16 ECOs",
            "trigger": "First 8T pass doubled SRAM area (2.00x of 6T); subsequently rebuilding baked lanes on Compact v2 8T exposed BUG-15a/b in D2_8T and BUG-16 clock skew in D3_8T.",
            "outcome": "Compacted 8T bitcell to 0.0379 um2/bit (1.30x of 6T, 12-15% lower energy, 9.37sigma read / 6.09-6.27sigma write @ 0.50V), re-hardened all 12 SRAMs + baked lanes, and closed BUG-15a/b & BUG-16 (21/21 SDF-GLS green).",
            "turnaround_note": "~6 h from Compact v2 8T libs to 21/21 baked-lane SDF-GLS",
            "git_commits": [],
            "artifacts": ["fc_signoff/HBM_PARETO_COMPILED_SRAMS_8T_REPORT.md", "fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md"],
            "transcript_anchors": ["3790dd35#733", "319039d4#3710", "319039d4#3914", "319039d4#3925"],
        },
        {
            "date_cst": "2026-12-07",
            "timestamp_utc": "2026-12-08T03:05:41Z",
            "type": "Reversal",
            "is_reversal": True,
            "is_substantial_relayout": False,
            "is_closure_backtrack": True,
            "direction": "Circuits (MC Tail) -> Microarch / Arch",
            "upward_feedback": True,
            "title": "AVFS / Replica-PMIC Loop Dropped Completely -> Pure Fixed-Rail Worst-Case Sync",
            "trigger": "144,000-trial High-N + Importance-Sampled BSIM4 MC (B10) invalidated lognormal tails and exposed heavier 4.8sigma spread; Matt rejected unbuilt AVFS/PMIC loop assumptions.",
            "outcome": "Hard reversal ('DROP AVFS COMPLETELY!'): re-derived 100% self-contained single-rail synchronous clocks & lane counts with global-safe BIST clamps (42,624 rows, 0 escapes).",
            "turnaround_note": "~12 h from directive to zero-proxy locked signoff table",
            "git_commits": [],
            "artifacts": ["B1_B10_A8_OCV_AREA_DELTA_AUDIT.md", "NO_AVFS_SYNC_B2_A8_B10_SIGNOFF_TABLE.md"],
            "transcript_anchors": ["1acf48d7#3232", "631aa6e5#695", "be5a1ff4#3305"],
        },
        {
            "date_cst": "2026-12-07 to 2026-12-08",
            "timestamp_utc": "2026-12-08T04:01:41Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Signoff (A7) -> Circuits / Layout",
            "upward_feedback": True,
            "title": "A7 5-Pillar Open-Source Signoff (LEC/SS-STA/IR/1.71M-FinFET LVS/Antenna/DFT) + M7 PDN ECO",
            "trigger": "Monograph P0 A7 required formal LEC, SS slow-corner STA, IR-drop, hierarchical LVS, antenna audit, and scan/DFT pilot; PDNSim caught an M7=314-344 um IR-drop bug on U0.",
            "outcome": "Verified M5/M6/M7 PDN ECO (13.7x-29x IR-drop cut, folded into Rev-2 fullchip flow), passed 8/8 LEC (83,679 cones), 35/35 SS STA, 12/12 KLayout LVS (1.71M FinFETs clean), 167k-net antenna audit, and blk_tans4b scan/DFT pilot.",
            "turnaround_note": "~14.5 h U0 + BUG-17-clean Rev-2 5-pillar A7 closure",
            "git_commits": [],
            "artifacts": ["fc_signoff/A7_OPENSOURCE_SIGNOFF_REPORT.md"],
            "transcript_anchors": ["3f332589#5891", "3f332589#6447"],
        },
        {
            "date_cst": "2026-12-07",
            "timestamp_utc": "2026-12-08T04:50:00Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Signoff / MC -> Circuits / Layout",
            "upward_feedback": True,
            "title": "B2 Physical FT_BootClamp Silicon Build & A8/B1 1-Stage Normalizer/Coder Re-Pipeline",
            "trigger": "Weaknesses B2 (unbuilt clamp hardware) and A8/B1 (unclampable normalizer capped at 1.93 GHz < 2.0 GHz lane clock).",
            "outcome": "Built physical BootClamp latches/row-gating into matrix macro and added 1 pipeline stage to blk_exactnorm_96 & blk_tans4b (4/4 0-DRC hardened macros >=2.69 GHz).",
            "turnaround_note": "~2 h from Matt approval to 4/4 0-DRC signoff",
            "git_commits": [],
            "artifacts": ["B2_A8_BOOTCLAMP_EXACTNORM_REPORT.md"],
            "transcript_anchors": ["be5a1ff4#3164"],
        },
        {
            "date_cst": "2026-12-08",
            "timestamp_utc": "2026-12-08T08:55:37Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": False,
            "direction": "ML / Verification -> Circuits / Layout",
            "upward_feedback": True,
            "title": "E1 Bit-Exact M=1024 Nibble Entropy Coder Silicon Seal & 25.18 GB Lossless Verification",
            "trigger": "Monograph P0 E1 required bit-exact hardware entropy coder closure and full-corpus lossless round-trip verification at 10-bit resolution (M=64 -> M=1024).",
            "outcome": "Verified 27.66M blocks (25.18 GB, 0 mismatches) and hardened M=1024 nibble softmax + tANS macros in 0-DRC silicon faster than M=64 originals (14/14 3D-SPEF SDF-GLS).",
            "turnaround_note": "1h 09m silicon hardening + SDF-GLS seal",
            "git_commits": ["6de5e00"],
            "artifacts": ["E1_HW_CODER_EXACT_EVAL_REPORT.md", "E1_M1024_CODER_SILICON_REPORT.md"],
            "transcript_anchors": ["be5a1ff4#3513", "dd5c2933#3725", "1acf48d7#3361"],
        },
        {
            "date_cst": "2026-12-08",
            "timestamp_utc": "2026-12-08T12:23:27Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Signoff (SDF-GLS) -> Layout",
            "upward_feedback": True,
            "title": "BUG-17 Critical Always-On ICGx4 Clock-Root Backtrack on Hardened pc_hbm3e_ctrl_rev2",
            "trigger": "3D-SPEF SDF audit on freshly hardened pc_hbm3e_ctrl_rev2 caught BUG-17 (always-on ICGx4 clock root producing 235,445 -nan SDF lines & -52.2 ps violation), halting downstream power/STA.",
            "outcome": "Replaced root with BUFx16f + 3x ICGx2, re-hardened e8afff89 (0 DRC, 15,365 FFs), passed 164,934/164,934 3-corner SDF-GLS (28/28, 54,468 cycles) and all 4 A7 signoff pillars.",
            "turnaround_note": "~2.5 h from BUG-17 catch to clean e8afff89 PnR; ~7 h incl. full A7 + 28/28 SDF-GLS",
            "git_commits": [],
            "artifacts": ["HBM3E_1TBPS_IO_BANKING_REPORT.md", "fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md", "fc_signoff/A7_OPENSOURCE_SIGNOFF_REPORT.md"],
            "transcript_anchors": ["ad68e999#2547", "3790dd35#794", "3f332589#6447", "3f332589#6463"],
        },
        {
            "date_cst": "2026-12-08",
            "timestamp_utc": "2026-12-08T15:08:45Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": False,
            "direction": "Layout -> Microarch -> Arch",
            "upward_feedback": True,
            "title": "Rev-2 Controller Real PnR Silicon (e8afff89, 0.4535 GHz) -> N_sub=3 Fed Back to Stage-4 Arch Sims",
            "trigger": "BUG-17-clean OpenROAD PnR of Unified Rev-2 controller (e8afff89, 0 DRC, 15,365 FFs) measured real 0.4535 GHz @ 0.70V 4.8sigma Sync IS (2.21 ns/cycle).",
            "outcome": "Forced N_sub=3 address-interleaved sub-controllers/PC at 0.70V (N_sub=6 @ 0.55V, N_sub=8 @ 0.50V) to sustain 1 TB/s, locked zero-proxy into Stage-4 CPU & GPU Verilator sims.",
            "turnaround_note": "~17.5 h from Rev-2 spec lock -> RTL -> Verilator -> BUG-17 ECO -> PnR -> Stage-4 arch sync",
            "git_commits": [],
            "artifacts": ["NO_AVFS_SYNC_B2_A8_B10_SIGNOFF_TABLE.md", "HBM3E_1TBPS_IO_BANKING_REPORT.md"],
            "transcript_anchors": ["34ff7a99#1494", "ab460672#2697", "3f332589#6406"],
        },
        {
            "date_cst": "2026-12-08",
            "timestamp_utc": "2026-12-08T19:41:26Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": False,
            "direction": "Full-Stack Silicon -> Arch",
            "upward_feedback": True,
            "title": "Stage-4 Holistic Closure: Real BIST-Clamped M=1024 + All-5 Rev-2/8T VCD Power + CPU/GPU Verilator",
            "trigger": "Monograph realism gate required zero-proxy, zero-AVFS, bit-exact M=1024 BIST-clamped codecs coupled with BUG-17-clean Rev-2 + Compact v2 8T full-chip VCD power and Stage-4 CPU/GPU Verilator regen.",
            "outcome": "Verified 2.02M 512B BIST-clamped blocks (0 mismatches), B2 bpb-area-yield curves, 48/48 Rev-2 + All-5 (U0..D5) 4-level SDF-VCD power rollups, and unified Stage-4 CPU & GPU Verilator reports.",
            "turnaround_note": "~4.5 h post-09:10 CST holistic silicon-to-arch closure wave",
            "git_commits": ["0c40fcf"],
            "artifacts": [
                "E1_M1024_BIST_CLAMPED_REPORT.md",
                "fc_signoff/mc/B2_BPB_AREA_YIELD_TRADEOFF_REPORT.md",
                "fc_signoff/HBM_PARETO_ALL5_REV2_8T_FULLCHIP_POWER_REPORT.md",
                "STAGE4_E1_M1024_BIST_HOLISTIC_REPORT.md",
            ],
            "transcript_anchors": ["3f332589#6449", "3f332589#6467", "3f332589#6478"],
        },
        {
            "date_cst": "2026-12-08 to 2026-12-10",
            "timestamp_utc": "2026-12-09T00:32:00Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": False,
            "direction": "Physical Layout <-> SDF-GLS",
            "upward_feedback": True,
            "title": "First Full-Silicon 4-Level Zero-Blackbox Banks & 32-PC Top Closed (U0/D1/D3 + 31.2M-Cell hbm3e_u0_1tbs_rev2)",
            "trigger": "Closed zero-blackbox 4-level Rev-2+8T PC banks and full 11.014mm 32-PC chip-level P&R + 3D-.spef SDF-GLS prior to right-sizing and per-lane ICGx4 supersession.",
            "outcome": "Closed pc_bank_u0_rev2 (975,226 SDF cells, 7/7), d3_dual_2lane_tile_8t (214,239 cells, 7/7), pc_bank_d1_bp_rev2 (1,179,104 cells, 7/7), and 32-PC hbm3e_u0_1tbs_rev2 (27.69 mm2, 31.21M silicon-equiv cells, 0 DRC, 0 antennas, 7/7 SDF-GLS) before right-sizing & ICGx4 gating superseded them.",
            "turnaround_note": "~32 h parallel P&R + local ARM64 OpenSTA 7-corner SDF-GLS wave",
            "git_commits": [],
            "artifacts": [
                "fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md",
                "fc_signoff/hbm_pareto_gls/hbm3e_u0_1tbs_rev2_32pc_sdf_gls.json",
                "fc_signoff/hbm_pareto_gls/pc_bank_d1_rev2_zero_blackbox_4level_sdf_gls.json",
                "fc_signoff/hbm_pareto_fc/u0_k2_1l_rev2_fullchip_pr_results.json",
            ],
            "transcript_anchors": ["319039d4#4534", "3f332589#6899", "3f332589#7130"],
        },
        {
            "date_cst": "2026-12-09",
            "timestamp_utc": "2026-12-09T22:11:00Z",
            "type": "Reversal",
            "is_reversal": True,
            "is_substantial_relayout": False,
            "is_closure_backtrack": True,
            "direction": "Power Audit -> Computer Arch <-> RTL Sim",
            "upward_feedback": True,
            "title": "Worst-Case Power & Area Overflow Forces Full-Stack Right-Sizing, All-37-App VCD+SDF Power, 1,888-Run Verilator BW-Limiter Re-Sim & 5-Hero Lock",
            "trigger": "Matt audited worst-case app power & area across all 37 apps (3f332589#6773-#6893); real 3D-.spef VCD+SDF power (74 ctrl + 1,120 neural VCDs = 1,828 C++17 replays) proved full-BW 1-1.5 TB/s D2/D3/D5 blew GPU thermal/area budgets (91-1,385 W WC avg) and coarse-bank ICG inflated CPU D2 7.3x (4.05->29.75 W) & blew D3 (86.3 W).",
            "outcome": "Abandoned oversized full-BW codec provisioning; right-sized CPU DDR5 IOD to 512/256 GB/s and CXL 3.0 AIC to 128 GB/s (-74.5% to -87.8% 3nm area), retired D1 as Pareto-dominated, proved zero peak-burst regression via 1,888 live Verilator token-bucket BW-limiter runs (1,304 CPU + 584 GPU, <= -0.020% GPU drop), and locked Final 5-Architecture Hero Set (v5.0) with mandatory per-lane ICG.",
            "turnaround_note": "~3.2 h (16:11-19:25 CST) for 1,828 VCD+SDF power replays + 1,888 Verilator BW-limiter runs + v5.0 lock",
            "git_commits": [],
            "artifacts": [
                "fc_signoff/HBM_PARETO_HERO_ALL37_VCD_SDF_POWER_REPORT.md",
                "CPU_REV2_RIGHTSIZED_BW_LIMITER_AUDIT_REPORT.md",
                "GPU_REV2_VERILATOR_RIGHTSIZED_BW_LIMITER_AUDIT_REPORT.md",
                "STAGE4_E1_M1024_BIST_HOLISTIC_REPORT.md",
            ],
            "transcript_anchors": ["3f332589#6816", "3f332589#6851", "1acf48d7#3722", "3f332589#6973"],
        },
        {
            "date_cst": "2026-12-09 to 2026-12-11",
            "timestamp_utc": "2026-12-10T01:36:33Z",
            "type": "Reversal",
            "is_reversal": True,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Power Audit -> Physical Layout <-> SDF-GLS",
            "upward_feedback": True,
            "title": "Abandoned Un-Gated Closed & In-Flight Designs (pc_bank_d2 Killed Mid-Route) -> Full Physical Per-Lane ICGx4 8T Re-Layout Across All Hero Codecs (7/9 Closed 56/56 GREEN)",
            "trigger": "Matt caught that reported per-lane clock gating was not yet physically hardened in silicon (3f332589#7005: 'we are reporting numbers for clock gating but not actually gating?' -> 'yes lets have all hero designs closed with gating').",
            "outcome": "Stopped un-gated pc_bank_d2_bp_rev2 mid-route (freeing 63.4 GB RAM) and superseded closed un-gated U0/D2/D3 lanes, pc_bank_u0_rev2, and hbm3e_u0_1tbs_rev2; re-hardened 7/9 physical native-ICGx4 drops (u0/d2/d3/d5_8t lanes, 977k-cell pc_bank_u0_rev2_icg, d2_quad_icg, d3_dual_icg -> 5/5 codecs 8T & 4/4 hero codecs physical ICGx4) to 0-DRC + 56/56 GREEN SDF-GLS + 0.000% gated clk edges, with final 2/9 (hbm3e_u0_1tbs_rev2_icg & pc_bank_d2_bp_rev2_icg after 21.3x corridor ECO) converging at cutoff.",
            "turnaround_note": "~14 h to first 7/9 closed (56/56 GREEN); ~36.5 h through final 2/9 convergence",
            "git_commits": [],
            "artifacts": [
                "fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md",
                "fc_signoff/hbm_pareto_gls/icg_lanes_8t_sdf_gls.json",
                "fc_signoff/hbm_pareto_gls/pc_bank_u0_rev2_icg_zero_blackbox_4level_sdf_gls.json",
                "results/per_lane_icgx4_silicon_vcd_power.json",
            ],
            "transcript_anchors": ["3f332589#7005", "3f332589#7030", "3f332589#7042", "3f332589#7197", "3f332589#7298"],
        },
        {
            "date_cst": "2026-12-09 to 2026-12-10",
            "timestamp_utc": "2026-12-10T05:47:16Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "SDF-GLS -> Physical Layout -> SDF-GLS",
            "upward_feedback": True,
            "title": "BUG-18 Per-Sink Intra-Leaf Positive Clock Skew Caught in D3_ICG (+61.1/+43.4 ps), Fixed via 2-Coord Counter-Flow ECO (2h 14m) & Pre-Folded into D5_8T",
            "trigger": "0.0001 ps per-sink 3D-.spef SDF-GLS on 107,100-cell d3_dense_1l_bitpar_lane_tile_8t_icg caught 2 intra-leaf positive-skew taps (+61.1 ps vs 20.6 ps wire; +43.4 ps vs 15.0 ps wire) firing $setup/$hold at 0.70V & FF.",
            "outcome": "Relocated u_ht_lf_top_en_1 & u_ht_lf_top_sm_1 to counter-flow right taps in 2h 14m (first-try 0-DRC, reversing skew to -32.7/-57.4 ps & -12.1/-34.0 ps), flipping D3_ICG + D3_DUAL_ICG to 7/7 GREEN (60/60 VCD replays refreshed) and pre-folding into D5_8T for first-try 7/7 GREEN.",
            "turnaround_note": "2h 14m 0-DRC ECO + 1.5h full 7-corner SDF-GLS & 60/60 VCD power refresh",
            "git_commits": [],
            "artifacts": [
                "fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md",
                "fc_signoff/hbm_pareto_gls/icg_lanes_8t_sdf_gls.json",
                "fc_signoff/hbm_pareto_gls/icg_multi_tiles_8t_sdf_gls.json",
            ],
            "transcript_anchors": ["319039d4#5098", "319039d4#5219", "319039d4#5221"],
        },
        {
            "date_cst": "2026-12-10",
            "timestamp_utc": "2026-12-10T08:13:34Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": True,
            "direction": "Paper Audit -> ML Eval <-> Computer Arch",
            "upward_feedback": True,
            "title": "Binary-Corpus Neural Baselines, UCIe Standardization & Held-Out Workload/IPC Audit",
            "trigger": "Paper outline/figure review (42fb713a#2446-#2780) flagged non-standard Blackwell HBI, non-binary external neural baseline points on Fig. 1, and missing held-out workload compression/IPC & per-app BW/latency/energy/MPKI plots.",
            "outcome": "Switched GPU I/O model to standard UCIe, benchmarked external neural compressors directly on exact CPU-21 binary memory pages (results/neural_baselines_cpu21_binary.json), and added held-out workload compression ratios, held-out IPC, and working-set sweeps across both Architecture and Circuits paper outlines.",
            "turnaround_note": "~3 h audit-to-benchmark closure across 21 CPU workloads",
            "git_commits": [],
            "artifacts": [
                "results/neural_baselines_cpu21_binary.json",
                "reports/Four_Paper_Abstracts.txt",
                "STAGE4_E1_M1024_BIST_HOLISTIC_REPORT.md",
            ],
            "transcript_anchors": ["42fb713a#2446", "42fb713a#2641", "42fb713a#2760", "42fb713a#2780"],
        },
        {
            "date_cst": "2026-12-11 to 2026-12-13",
            "timestamp_utc": "2026-12-11T23:55:00Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Signoff (A7) -> Circuits / Layout",
            "upward_feedback": True,
            "title": "Rev-2 Full Physical Tapeout ECO Wave: Real Interior M5-M9 PDN (<5% IR), Chip-Wide repair_antennas & R2-B06b FF Hold (10/11 Blocks, 99/99 SDF-GLS)",
            "trigger": "Matt audited RC extraction & PDN closure (3f332589#7449/#7478/#7494); A7 PDNSim exposed that previous lane/bank/top TCLs placed M7 straps only at left/right edges without interior M5/M6 straps, plus R2-B06b -20.98ps FF hold on pc_hbm3e_ctrl_rev2 and un-repaired antennas.",
            "outcome": "Re-closed pc_hbm3e_ctrl_rev2 and 10/11 Rev-2 blocks with interior M5-M9 PDN (1.82%/1.72% IR on 32-PC top), chip-wide repair_antennas, FF hold closure, and 99/99 V=0/0/0 SDF-GLS (archived at commit b00fd30).",
            "turnaround_note": "~42 h multi-host PDN+Antenna+Hold re-closure across 10/11 blocks",
            "git_commits": ["b00fd30"],
            "artifacts": [
                "fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md",
                "fc_signoff/A7_OPENSOURCE_SIGNOFF_REPORT.md",
            ],
            "transcript_anchors": ["3f332589#7494", "3f332589#7498", "319039d4#5565", "3f332589#7641"],
        },
        {
            "date_cst": "2026-12-13",
            "timestamp_utc": "2026-12-13T13:47:00Z",
            "type": "Reversal",
            "is_reversal": True,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Audit (Monograph) -> Full Stack",
            "upward_feedback": True,
            "title": "Rev-2 Retired -> Full Rev-3 Spec Lock (REV3_SIGNOFF_SPEC.json): True Physical MIXED_LVT_SLVT, 0-AVFS, 1GHz Stage-K6 Ctrl & Machine-Checked Gatekeeper",
            "trigger": "Independent audit exposed (1) uncompressed 512B cache beating Rev-2 compressed cache due to victim-buffer/pipelining/0.4535GHz ctrl limits, (2) silent leaf timing regressions, (3) synthetic VT remapping in earlier power vs physical dual-VT silicon, and (4) lingering AVFS canary wrappers.",
            "outcome": "Retired Rev-2 and locked formal Rev-3 spec (REV3_SIGNOFF_SPEC.json + check_rev3_signoff.py): true physical MIXED_LVT_SLVT (timing_vt==power_vt, synthetic_vt_remap=False), 0 AVFS, 1.3375G/0.9283G pc_hbm3e_ctrl_rev3 (ECO11b), repiped M=1024 coders/exactnorm/bootclamp, S9 +80ps SPICE clamps (8,000 trials, 0 escapes), and full 10-block re-closure.",
            "turnaround_note": "~10 h audit-to-spec lock, gatekeeper, S9 SPICE & 49/49 MIXED_LVT_SLVT leaves (4463e09)",
            "git_commits": ["4463e09", "4524308"],
            "artifacts": [
                "REV3_SIGNOFF_SPEC.json",
                "STAGE4_REV3_HOLISTIC_SIGNOFF_REPORT.md",
                "fc_signoff/A7_REV3_OPENSOURCE_SIGNOFF_REPORT.md",
            ],
            "transcript_anchors": ["3f332589#7986", "1acf48d7#3866", "1acf48d7#3899", "3f332589#8044"],
        },
        {
            "date_cst": "2026-12-14 to 2026-12-18",
            "timestamp_utc": "2026-12-14T12:41:29Z",
            "type": "Cross-Layer Iteration",
            "is_reversal": False,
            "is_substantial_relayout": False,
            "is_closure_backtrack": True,
            "direction": "Arch -> Microarch",
            "upward_feedback": True,
            "title": "Rev-3 Stage-K6 Controller & Realistic 64-Core 16GB HBM Capacity-Cliff Study (1,642 Live Verilator Runs Across GPU, CPU & Hero-5 CXL AIC)",
            "trigger": "Matt questioned downsized 8 MB CPU HBM cache modeling (1acf48d7#4971-#4987) and required beating the Q4 uncompressed 64B+512B adaptive baseline with realistic multi-core capacity-cliff working sets + Rev-3 pipeline latency.",
            "outcome": "Validated 64-core 16 GB HBM capacity cliff vs Uncomp_2Mode (CXL3 @32GB: U0 2.63-3.90x, D2 1.95-2.88x; DDR5 @32GB: U0 1.39-2.24x; AES 1.00x) alongside 1,120 GPU (min 0.9802x, 1.50T clean), 334 CPU, and 188 Hero-5 CXL 3.0 AIC (D5 2.34x, D3 2.35x vs DM) live Verilator Stage-K6 runs.",
            "turnaround_note": "~12 h simulator upgrade + 1,642 live Verilator runs (4524308, 22abed3)",
            "git_commits": ["4524308", "22abed3"],
            "artifacts": [
                "STAGE4_REV3_HOLISTIC_SIGNOFF_REPORT.md",
                "results/stage4_rev3_holistic_signoff.json",
            ],
            "transcript_anchors": ["1acf48d7#4936", "1acf48d7#4987", "42fb713a#3990"],
        },
        {
            "date_cst": "2026-12-16 to 2026-12-24",
            "timestamp_utc": "2026-12-18T16:49:00Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Signoff / MC -> Circuits / Layout",
            "upward_feedback": True,
            "title": "BSIM4 0.50V 1-Fin LVT DFF Master-Latch Cliff Uncovered by Direct ngspice-42 4.8sigma Sync IS -> 0-LVT-DFF Promotion & swapMaster Closure (16/16 A7)",
            "trigger": "Direct ngspice-42 4.8sigma Sync Importance Sampling (N_crude=2,000 + N_IS=2,000) with unit-exact SPEF RC caught a physical 1-fin LVT DFFHQNx1_ASAP7_75t_L pass-gate vs keeper contention cliff at 0.50V.",
            "outcome": "Executed footprint-identical 0-DRC DFF_L -> DFF_SL promotion (0-LVT-DFF) + O(V) 0.50V pin-slack swapMaster: closed 16/16 Dual-VT LEC PROVEN_EQUIV, 16/16 KLayout LVS CLEAN, 12/12 0.50V 3.0sigma PASS, and 9/9 Core Blocks 4.8sigma PASS (U0 +18.6% above Arch-2), documenting 3/3 wrapper pure-SLVT 4.8sigma ceilings.",
            "turnaround_note": "Multi-day autonomous ngspice-42 4.8sigma IS + 0-DRC swapMaster closure wave",
            "git_commits": ["dc4ba78"],
            "artifacts": [
                "fc_signoff/A7_REV3_OPENSOURCE_SIGNOFF_REPORT.md",
                "results/a7_rev3_opensource_signoff_suite.json",
                "fc_signoff/mc/pc_bank_d2_bp_rev3_050v_3s_4p8s_sync_is.json",
            ],
            "transcript_anchors": ["3f332589#9418", "3f332589#9462", "3f332589#9556"],
        },
        {
            "date_cst": "2026-12-23 to 2026-12-25",
            "timestamp_utc": "2026-12-24T11:46:00Z",
            "type": "Re-Layout / Silicon ECO",
            "is_reversal": False,
            "is_substantial_relayout": True,
            "is_closure_backtrack": True,
            "direction": "Full-Stack Silicon -> Arch",
            "upward_feedback": True,
            "title": "Final Rev-3 10/10 Real MIXED_LVT_SLVT Silicon Signoff: 177/177 SDF-GLS, 108/108 Strict-VT Power & 36/36+15/15 Timed Lossless Round-Trip (50.14M-Equiv Top)",
            "trigger": "Final SHA-locked closure of all 10 Rev-3 physical blocks + Matt directive (3f332589#10453/#10463) to prove end-to-end compression & decompression bit-exactness directly on the closed post-route netlists.",
            "outcome": "Sealed 10/10 Rev-3 blocks (u0/d2/d3/d5 lanes, d2_quad, d3_dual, pc_hbm3e_ctrl_rev3 ECO11b, pc_bank_u0, 5-level pc_bank_d2, 45.35mm2 50.14M-equiv 32-PC top): 177/177 SDF-GLS GREEN, 108/108 live --strict-vt SDF-VCD power + 169/169 leaves (33K-2.56M x ICGx4 cut), 36/36 post-route whole-bank lossless round-trip (147,456b, 0 errs) & 15/15 timed 3D-SPEF SDF round-trip (155,839 cells, 100% sw_ref).",
            "turnaround_note": "~22 h from Matt end-to-end round-trip directive to sealed commit dc4ba78",
            "git_commits": ["dc4ba78"],
            "artifacts": [
                "STAGE4_REV3_HOLISTIC_SIGNOFF_REPORT.md",
                "fc_signoff/HBM_PARETO_REV3_MIXED_VT_SILICON_POWER_REPORT.md",
                "fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md",
                "results/rev3_u0_m1024_sdf_lossless_roundtrip.json",
                "results/rev3_whole_bank_u0_lossless_roundtrip.json",
            ],
            "transcript_anchors": ["3f332589#10453", "3f332589#10463", "3f332589#10869"],
        },
    ]
    return events


def build_counterfactual_model(
    elapsed_days, human_hrs_low, human_hrs_base, human_hrs_high,
    total_active_low, total_active_base, total_active_high
):
    """
    Transparent, assumption-explicit counterfactual effort model (WP-1..WP-8) across
    four explicit baselines (B0 Path-Matched, B1 Standard Linear Oracle-Spec,
    B2a/B2b No-Variation/0.70V Reduced Scope, B3 Single-Point Reduced Scope) plus
    B4 Commercial Foundry Tapeout context (not a comparable speedup numerator).
    """
    wps = [
        {
            "wp": "WP-1",
            "name": "ML Architecture Exploration, Pivots & 40-Fold Corpus Validation",
            "roles": "ML Systems / Compression Researcher",
            "scope": "DiffLogic/LUT/VQ pruning; HashFormerV1->V3 (W1.58xA4+ReLU^2+Tied+Copy); MoE->Pure-Dense pivot; ExactNorm+ShiftRescale; FT_BootClamp training; 21-WL CPU + 19-WL GPU SHA-256 dedup & 40-fold LOO; E1 M=1024 25.18 GB + 2.02M BIST-clamped exact eval.",
            "low_pw": 6.0, "base_pw": 10.0, "high_pw": 18.0,
            "b1_linear_pw": 6.0, "b2b_novar_linear_pw": 5.0, "b3_reduced_pw": 5.0,
            "basis": "Low: ready GPU pipeline; Base: iterative pivots + 40-fold LOO + E1 BIST-clamped; High: multi-researcher rebuilds.",
        },
        {
            "wp": "WP-2",
            "name": "Stock Std-Cell (103) + Custom Cell (21) Multi-V SPICE Rechar & High-Sigma MC",
            "roles": "Library / Custom Circuit Engineer",
            "scope": "Full transistor-level SPICE recharacterization of 103/103 used stock ASAP7 std cells (asap7_used71) + 21/21 custom GDS cells (mirror adder, 7:3 counter, 4b TCFF) across 0.70/0.50/0.40/0.34V (TT/SS, SLVT/LVT); 2,000-sample + 144,000-trial IS BSIM4 MC; variable-sigma clamp curves & B2 bpb-area-yield tradeoff; AVFS eval & drop.",
            "low_pw": 6.0, "base_pw": 10.0, "high_pw": 16.0,
            "b1_linear_pw": 7.5, "b2b_novar_linear_pw": 1.5, "b3_reduced_pw": 1.0,
            "basis": "Includes full 124-cell multi-V/multi-corner SPICE .lib recharacterization (stock ASAP7 lacks low-V libs) plus 2 MC campaigns incl. 144k IS tail closure.",
        },
        {
            "wp": "WP-3",
            "name": "Custom 6T->8T->Compact v2 8T SRAM/ROM Compiler & Multi-Corner Char",
            "roles": "Memory Circuit / Layout Engineer",
            "scope": "Initial v6-ECO 8T SRAMs; 15 compiled 1:1:1 6T HD SRAM/ROM/replica arrays (507 KB); B11 BSIM4 SNM audit -> full 12-macro Decoupled-Read 8T redesign (2.0x area) -> Compact v2 8T bitcell re-spin (1.30x area, WL boost, 48/48 corners).",
            "low_pw": 4.5, "base_pw": 9.0, "high_pw": 15.5,
            "b1_linear_pw": 5.0, "b2b_novar_linear_pw": 2.0, "b3_reduced_pw": 2.0,
            "basis": "Updated +1 pw Base to capture the Compact v2 8T bitcell re-spin (2.0x -> 1.30x area) & 48-corner char.",
        },
        {
            "wp": "WP-4",
            "name": "Macro Hardening, 587 Weight-Baked Macros & Multi-Pass Layout/ECOs",
            "roles": "Physical Design (P&R) Engineer(s)",
            "scope": "Gen-1 CSE + 2.1M full-flow; LAGS->BitPar_TDM1 switch; v6-ECO + v2 leaf macros; 587/587 GPU-weight-baked macros; B2+A8 BootClamp/normalizer; E1 M=1024 coder; bank/top + BUG-03..08b (6-tile H-tree + 264x INVx13 zero-DCD top) + Compact v2 8T baked lanes (BUG-15/16).",
            "low_pw": 9.0, "base_pw": 15.5, "high_pw": 26.5,
            "b1_linear_pw": 9.5, "b2b_novar_linear_pw": 7.5, "b3_reduced_pw": 4.5,
            "basis": "Updated +1.5 pw Base for BUG-08a/b zero-DCD top clock rebuild & Compact v2 8T baked-lane re-layouts (BUG-15/16).",
        },
        {
            "wp": "WP-5",
            "name": "Controller RTL/PnR (Rev-1->Rev-2), 32-PC Verif, SDF-GLS & All-5 VCD Power",
            "roles": "RTL Design & Verification Engineer(s)",
            "scope": "Tri-Mode cap_bw + allocator + N-way glue; Unified 512B Rev-2 RTL + PnR (e8afff89) + BUG-17 ICGx4 clock-root ECO; 4-state post-route verif; 32-PC 1 TB/s; 836k-cell bank & 165k-cell Rev-2 3D-SPEF SDF-GLS; 120+48-replay & All-5 full-chip VCD power; 26+ RTL/netlist bugs (BUG-01..17, BUG-R2-01..09).",
            "low_pw": 8.0, "base_pw": 14.5, "high_pw": 24.5,
            "b1_linear_pw": 9.0, "b2b_novar_linear_pw": 7.5, "b3_reduced_pw": 5.0,
            "basis": "Updated +1.5 pw Base for BUG-10..14 deadlocks, BUG-17 Rev-2 ECO + 28/28 SDF-GLS, and All-5 Rev-2/8T VCD power.",
        },
        {
            "wp": "WP-6",
            "name": "Computer Architecture Invention, CPU/GPU Full-System Sim & Stage 1-4 Verilator Co-Sim",
            "roles": "Computer Architect / Performance Modeling Engineer",
            "scope": "System-architecture invention & co-design: Regime 1 (PHY/base-die) vs Regime 2 (I/O chiplet + shoreline package floorplan); 64c CPU compressed HBM DRAM-cache in front of DDR5/CXL (10 architectural variants); GPU flat compressed HBM serving/training (Llama-3-70B/405B, adaptive bypass, N_MSHR=32, 32KB DBC); Unified Rev-2 spec; Ramulator2/O3 + patched Accel-Sim + NVBit traces + Stage 1-4 live Verilator RTL co-sim (incl. D11/D15 & zero-proxy e8afff89/M=1024 BIST-clamped regen).",
            "low_pw": 8.0, "base_pw": 14.0, "high_pw": 22.0,
            "b1_linear_pw": 9.0, "b2b_novar_linear_pw": 8.0, "b3_reduced_pw": 4.5,
            "basis": "Credits both original computer-architecture development (CPU DRAM-cache + GPU HBM + Regime-2 package floorplanning + Unified Rev-2 spec) and simulator/Verilator co-sim infrastructure.",
        },
        {
            "wp": "WP-7",
            "name": "Cross-Layer Coordination, Rework Handoffs, Monograph & Audit Closure",
            "roles": "Tech Lead / All Specialists",
            "scope": "Cross-discipline spec reviews across 4 layers & 7 reversals; 27-page LaTeX + interactive HTML monograph & layout explorer; independent WEAKNESSES.md audit & closure tracking.",
            "low_pw": 5.0, "base_pw": 9.0, "high_pw": 16.0,
            "b1_linear_pw": 5.0, "b2b_novar_linear_pw": 4.5, "b3_reduced_pw": 4.0,
            "basis": "Low: co-located tiger team; Base: reviews + full monograph/explorer/audit; High: siloed handoff queues.",
        },
        {
            "wp": "WP-8",
            "name": "Open-Source Physical & Formal Signoff Suite (A7: LEC, SS-STA, IR+PDN ECO, LVS, Antenna, DFT Pilot)",
            "roles": "Physical Verification / Signoff Engineer",
            "scope": "Formal LEC (Yosys/ABC, 8/8 blocks, 83,679 cones); 35/35 native-SPEF SS slow-corner OpenSTA; PDNSim static IR-drop (7.9M-node top, catching & fixing M7 PDN bug); KLayout hierarchical LVS (12/12 clean, 1.71M FinFETs on Rev-2); 167k-net M1-M9 antenna audit; blk_tans4b 100% scan/DFT pilot.",
            "low_pw": 3.0, "base_pw": 5.0, "high_pw": 8.0,
            "b1_linear_pw": 5.0, "b2b_novar_linear_pw": 5.0, "b3_reduced_pw": 0.0,
            "basis": "New dedicated WP capturing the 5-pillar open-source A7 signoff suite (previously omitted); B3 academic single-point drops A7.",
        },
    ]

    tot_low_pw = sum(w["low_pw"] for w in wps)
    tot_base_pw = sum(w["base_pw"] for w in wps)
    tot_high_pw = sum(w["high_pw"] for w in wps)

    tot_low_h = tot_low_pw * 40.0
    tot_base_h = tot_base_pw * 40.0
    tot_high_h = tot_high_pw * 40.0

    # Calendar critical path for 5-6 parallel specialists (~3.3-3.6x effective utilization)
    cal_low_wk, cal_base_wk, cal_high_wk = 15.0, 24.0, 42.0

    # Alternative counterfactual baselines (explicitly parameterized)
    # B1: Standard Linear ("Oracle-Spec") Process for Same Final IP (incl. A7, std-cell rechar, arch dev; zero detours)
    b1_pw = {"low": 32.0, "base": round(sum(w["b1_linear_pw"] for w in wps), 1), "high": 96.0}
    b1_cal_wk = {"low": 10.0, "base": 16.0, "high": 27.0}

    # B2a / B2b: Same IP Without Variation Awareness / Low-V (0.70V nominal only; reduced scope)
    b2a_pw = {"low": 35.0, "base": 63.0, "high": 108.0}
    b2a_cal_wk = {"low": 11.0, "base": 18.0, "high": 31.0}
    b2b_pw = {"low": 24.0, "base": round(sum(w["b2b_novar_linear_pw"] for w in wps), 1), "high": 70.0}
    b2b_cal_wk = {"low": 8.0, "base": 12.0, "high": 21.0}

    # B3: Heavily Reduced Single-Point Academic Prototype (NC-1 only, stock cells, 0.70V, compiler SRAM, no A7)
    b3_pw = {"low": 15.0, "base": round(sum(w["b3_reduced_pw"] for w in wps), 1), "high": 46.5}
    b3_cal_wk_small = {"low": 6.0, "base": 10.0, "high": 17.0}  # 2-3 engineers
    b3_cal_wk_team = {"low": 5.0, "base": 8.0, "high": 14.0}    # 4-5 engineers

    def ratio_block(pw_dict, cal_wk_dict):
        h_lo, h_b, h_hi = pw_dict["low"] * 40.0, pw_dict["base"] * 40.0, pw_dict["high"] * 40.0
        return {
            "effort_person_weeks": pw_dict,
            "effort_engineer_hours": {"low": h_lo, "base": h_b, "high": h_hi},
            "calendar_weeks": cal_wk_dict,
            "calendar_days": {k: v * 7.0 for k, v in cal_wk_dict.items()},
            "wall_clock_multiplier": {
                "low": round((cal_wk_dict["low"] * 7.0) / elapsed_days, 1),
                "base": round((cal_wk_dict["base"] * 7.0) / elapsed_days, 1),
                "high": round((cal_wk_dict["high"] * 7.0) / elapsed_days, 1),
            },
            "human_hour_multiplier_at_base": {
                "low": round(h_lo / human_hrs_base, 1),
                "base": round(h_b / human_hrs_base, 1),
                "high": round(h_hi / human_hrs_base, 1),
            },
            "human_hour_joint_envelope": {
                "min": round(h_lo / human_hrs_high, 1),
                "base": round(h_b / human_hrs_base, 1),
                "max": round(h_hi / human_hrs_low, 1),
            },
            "total_active_hour_multiplier_at_base": {
                "low": round(h_lo / total_active_base, 1),
                "base": round(h_b / total_active_base, 1),
                "high": round(h_hi / total_active_base, 1),
            },
            "total_active_hour_joint_envelope": {
                "min": round(h_lo / total_active_high, 1),
                "base": round(h_b / total_active_base, 1),
                "max": round(h_hi / total_active_low, 1),
            },
        }

    b0_block = ratio_block(
        {"low": tot_low_pw, "base": tot_base_pw, "high": tot_high_pw},
        {"low": cal_low_wk, "base": cal_base_wk, "high": cal_high_wk},
    )
    b1_block = ratio_block(b1_pw, b1_cal_wk)
    b2a_block = ratio_block(b2a_pw, b2a_cal_wk)
    b2b_block = ratio_block(b2b_pw, b2b_cal_wk)
    b3_block = ratio_block(b3_pw, b3_cal_wk_team)
    b3_block["calendar_weeks_2to3_eng"] = b3_cal_wk_small

    return {
        "assumptions": {
            "person_week_hours": 40,
            "reference_team_size": "5-6 experienced specialists (ML, custom circuits/MC, SRAM/layout, P&R, RTL/verif, physical signoff, computer architecture)",
            "scope_boundary": "Matched strictly to documented open-source ASAP7/OpenROAD/ngspice/KLayout/Yosys/Verilator/Accel-Sim Rev-3 research-prototype scope (10/10 SHA-locked MIXED_LVT_SLVT blocks: 32-PC full-chip top closed for NC-1/U0 only; D2 closed to 1-PC 5L bank; D3 to 2-lane dual tile; D5 to 1-lane tile; shared pc_hbm3e_ctrl_rev3; interior M5-M9 PDN; chip-wide repair_antennas; 16/16 Dual-VT LEC/LVS). Explicitly EXCLUDES commercial foundry PDK/golden signoff (Calibre/PrimeTime-SI/RedHawk-SC), scan DFT/ATPG (dft_required=False), full chip-top physical integration for D2/D3/D5, CPU-corpus weight baking across all codecs, dynamic IR/EM/crosstalk/CMP fill/ESD, and post-silicon bring-up.",
            "maturity_placement": "Qualitative boundary (no unmeasured readiness percentage claimed): exceeds typical academic architecture papers in physical/formal/MC/GLS depth while stopping short of commercial foundry tapeout (reflected quantitatively in 34.4% hardware verification share vs. Wilson Research Group 53-57%).",
            "epistemic_label": "COUNTERFACTUAL MODEL (assumption-driven engineering estimate; NOT measured telemetry).",
        },
        "work_packages": wps,
        "totals": {
            "effort_person_weeks": {"low": tot_low_pw, "base": tot_base_pw, "high": tot_high_pw},
            "effort_engineer_hours": {"low": tot_low_h, "base": tot_base_h, "high": tot_high_h},
            "calendar_weeks_5to6_team": {"low": cal_low_wk, "base": cal_base_wk, "high": cal_high_wk},
            "calendar_days_5to6_team": {"low": cal_low_wk * 7, "base": cal_base_wk * 7, "high": cal_high_wk * 7},
        },
        "comparable_speedup_ratios": {
            "wall_clock_schedule_compression": {
                "formula": "Counterfactual Team Calendar Days / Observed Elapsed Wall-Clock Days",
                "observed_denominator_days": round(elapsed_days, 2),
                "observed_denominator_weeks": round(elapsed_days / 7.0, 2),
                **b0_block["wall_clock_multiplier"],
            },
            "human_effort_leverage": {
                "formula": "Counterfactual Human Engineer-Hours / Observed Matt Active Human Hours (AGY+Claude)",
                "observed_denominator_hours": {
                    "tight_G5m_p2m": round(human_hrs_low, 2),
                    "base_G15m_p2m": round(human_hrs_base, 2),
                    "loose_G30m_p5m": round(human_hrs_high, 2),
                },
                "at_base_human_hours": b0_block["human_hour_multiplier_at_base"],
                "joint_uncertainty_envelope": {
                    "min_lowCF_over_highHuman": b0_block["human_hour_joint_envelope"]["min"],
                    "base_over_base": b0_block["human_hour_joint_envelope"]["base"],
                    "max_highCF_over_lowHuman": b0_block["human_hour_joint_envelope"]["max"],
                },
            },
            "total_active_execution_hour_ratio": {
                "formula": "Counterfactual Human Engineer-Hours / (Observed Active Human Hours + Aggregate Parallel Agent-Hours)",
                "observed_denominator_hours": {
                    "low_bound": round(total_active_low, 2),
                    "base_G15m_g10m": round(total_active_base, 2),
                    "high_bound": round(total_active_high, 2),
                },
                "at_base_total_active_hours": b0_block["total_active_hour_multiplier_at_base"],
                "joint_uncertainty_envelope": {
                    "min_lowCF_over_highActive": b0_block["total_active_hour_joint_envelope"]["min"],
                    "base_over_base": b0_block["total_active_hour_joint_envelope"]["base"],
                    "max_highCF_over_lowActive": b0_block["total_active_hour_joint_envelope"]["max"],
                },
            },
        },
        "alternative_baselines": {
            "B0_path_matched_full_scope": {
                "label": "B0. Path-Matched Full Co-Design (incl. 7 reversals & A7)",
                "same_scope_comparable": True,
                **b0_block,
            },
            "B1_oracle_spec_linear_same_ip": {
                "label": "B1. Standard Linear ('Oracle-Spec'), Same Final IP (zero detours)",
                "same_scope_comparable": True,
                "note": "Conservative lower-bound floor assuming a team magically knew the converged final spec up front without paying for any of the 7 reversals.",
                **b1_block,
            },
            "B2a_no_variation_path_matched": {
                "label": "B2a. No Variation / 0.70V Nominal Only (path-matched; reduced scope)",
                "same_scope_comparable": False,
                "note": "Asymmetric scope (our observed hours include variation work omitted here). Technically breaks HBM3E break-even energy at 0.70V or 7nm U0 base-die fit at 0.55V.",
                **b2a_block,
            },
            "B2b_no_variation_linear": {
                "label": "B2b. No Variation / 0.70V Nominal Only (linear; reduced scope)",
                "same_scope_comparable": False,
                "note": "Asymmetric scope; drops both detours and variation/low-V/8T SRAM.",
                **b2b_block,
            },
            "B3_reduced_single_point_nc1": {
                "label": "B3. Reduced-Spec Single-Point NC-1 (stock cells, 0.70V, 3 macros, no A7)",
                "same_scope_comparable": False,
                "note": "Asymmetric scope; typical small academic prototype. Even this stripped-down spec requires more calendar & human time than our full 5-point stack.",
                **b3_block,
            },
            "B4_commercial_foundry_tapeout_context": {
                "label": "B4. Commercial Foundry Tapeout (context only — NOT a speedup numerator)",
                "same_scope_comparable": False,
                "effort_person_weeks_range": "110-250+ pw",
                "calendar_months_range": "9-18 months (6-10 specialists)",
                "note": "Includes commercial 7nm/3nm PDK, Calibre/PrimeTime-SI/RedHawk-SC golden signoff, full antenna/DFT/ATPG/EM/dynamic-IR/fill/ESD, excluding post-silicon bring-up. Scope-mismatched vs. open-source prototype.",
            },
        },
    }


def main():
    os.makedirs(OUT_DATA, exist_ok=True)
    cids = load_compression_cids()

    outgoing_tmux = []
    user_inputs = []
    session_stats = {}
    session_step_times = {}

    for cid, meta in sorted(cids.items()):
        p = os.path.join(BRAIN_DIR, cid, ".system_generated", "logs", "transcript_full.jsonl")
        if not os.path.exists(p):
            p = os.path.join(BRAIN_DIR, cid, ".system_generated", "logs", "transcript.jsonl")
        if not os.path.exists(p):
            continue

        step_times = []
        n_steps = n_planner = n_tool_calls = 0
        in_tok = cache_tok = out_tok = 0
        with open(p, "r", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                ts = parse_ts(obj.get("created_at"))
                eff_cutoff = SESSION_CUTOFF_OVERRIDES.get(cid, CUTOFF_TS)
                if ts is not None and ts > eff_cutoff:
                    continue
                n_steps += 1
                if ts is not None:
                    step_times.append(ts)
                tp = obj.get("type")
                if tp == "USER_INPUT":
                    txt = extract_req(str(obj.get("content", "")))
                    user_inputs.append(
                        {
                            "cid": cid,
                            "title": meta["title"],
                            "step_index": obj.get("step_index"),
                            "created_at": obj.get("created_at"),
                            "ts": ts,
                            "text": txt,
                        }
                    )
                elif tp == "PLANNER_RESPONSE":
                    n_planner += 1
                    in_tok += int(obj.get("input_tokens") or 0)
                    cache_tok += int(obj.get("cache_read_tokens") or 0)
                    out_tok += int(obj.get("output_tokens") or 0)
                    tcs = obj.get("tool_calls") or []
                    n_tool_calls += len(tcs)
                    for tc in tcs:
                        if tc.get("name") == "run_command":
                            cmd = str((tc.get("args") or {}).get("CommandLine", ""))
                            if "tmux" in cmd and any(
                                k in cmd for k in ("send-keys", "load-buffer", "paste-buffer", "set-buffer")
                            ):
                                outgoing_tmux.append((ts or 0.0, cid, cmd))

        step_times.sort()
        session_step_times[cid] = step_times
        session_stats[cid] = {
            "cid": cid,
            "title": meta["title"],
            "parent": meta["parent"],
            "depth": meta["depth"],
            "n_steps": n_steps,
            "n_planner": n_planner,
            "n_tool_calls": n_tool_calls,
            "in_tokens": in_tok,
            "cache_read_tokens": cache_tok,
            "out_tokens": out_tok,
            "t_start": step_times[0] if step_times else None,
            "t_end": step_times[-1] if step_times else None,
        }

    # Parse Claude Code compression sessions up to CUTOFF_TS (excluding 7791acfa waferscale attention session)
    claude_user_msgs = []
    claude_step_times = []
    claude_lines = 0
    for cpath in CLAUDE_SESSIONS:
        if not os.path.exists(cpath):
            continue
        with open(cpath, "r", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                ts = parse_ts(obj.get("timestamp"))
                if ts is not None and ts > CUTOFF_TS:
                    continue
                claude_lines += 1
                if ts is not None:
                    claude_step_times.append(ts)
                t = obj.get("type")
                if t == "user" and not obj.get("isMeta"):
                    msg = obj.get("message", {})
                    c = msg.get("content")
                    parts = []
                    if isinstance(c, str):
                        parts.append(c)
                    elif isinstance(c, list):
                        for item in c:
                            if isinstance(item, dict) and item.get("type") == "text":
                                parts.append(item.get("text", ""))
                    txt = "\n".join(parts).strip()
                    if txt and not txt.startswith("<command-message>") and not txt.startswith("<local-command"):
                        claude_user_msgs.append({"ts": ts, "created_at": obj.get("timestamp"), "text": txt})
                elif t == "assistant":
                    c = obj.get("message", {}).get("content")
                    if isinstance(c, list):
                        for item in c:
                            if isinstance(item, dict) and item.get("type") == "tool_use" and item.get("name") == "Bash":
                                cmd = str((item.get("input") or {}).get("command", ""))
                                if "tmux" in cmd and any(
                                    k in cmd for k in ("send-keys", "load-buffer", "paste-buffer")
                                ):
                                    outgoing_tmux.append((ts or 0.0, "claude-writeup", cmd))
    claude_step_times.sort()

    # Classify AGY USER_INPUTs
    out_norm = [(ts, cid, norm(cmd)) for ts, cid, cmd in outgoing_tmux]

    def match_outgoing(msg_ts, msg_cid, txt):
        if msg_ts is None:
            return None
        nt = norm(txt)
        if len(nt) < 18:
            return None
        probes = [nt[:45], nt[:25]]
        if "[" in nt[1:120]:
            idx = nt.find("[", 1, 120)
            probes.append(nt[idx : idx + 45])
        for ots, ocid, ocmd in out_norm:
            if ocid == msg_cid:
                continue
            if -30 <= (msg_ts - ots) <= 240:
                for pr in probes:
                    if len(pr) >= 18 and pr in ocmd:
                        return ocid
        return None

    INTERAGENT_RE = re.compile(
        r"^(?:"
        r"\[[^\]]*(?:->|→|%[0-9]+|FORWARDED|Coordinator|Worker|Lead|From\s|from\s|UPDATE|SYNC|HANDOFF|ACK|STATUS|ALERT|DONE|COMPLETE|BUG|FIX|PASS|READY|NOTE|PING|URGENT|FYI|hbm-cap-sim|arch-sim|full-chip|gls|power-vcd|compression-)"
        r"|(?:o?Addendum(?:\s+#\d+)?\s+from\s+Matt)"
        r"|(?:New directive from\s+%?\d+)"
        r"|(?:CLEAN HANDOFF from)"
        r"|(?:UPDATE from Matt\s*\(%)"
        r"|(?:FYI from\s+%)"
        r"|(?:CRITICAL TAPEOUT ECO FROM)"
        r"|(?:ARCHITECTURE SWITCH APPROVED by Matt)"
        r"|(?:ADDITION APPROVED by Matt)"
        r"|(?:MATT PRIORITY #\d+)"
        r"|(?:PRE-STAGE REV-2)"
        r"|(?:GO!!\s+%\d+)"
        r"|(?:You are [a-z0-9_-]+ \()"
        r"|(?:Welcome to the .+ track! Please read /home/matt/compression/)"
        r"|(?:Quick SSH tip from pane)"
        r"|(?:Quick update from )"
        r"|(?:Update from (?:pane|%))"
        r"|(?:From (?:pane|%)\d+)"
        r"|(?:HANDOFF (?:from|TO|COMPLETE|READY))"
        r"|(?:STATUS (?:CHECK|UPDATE|PING))"
        r"|(?:SYNC (?:FROM|UPDATE))"
        r"|(?:ACK from )"
        r")",
        re.I,
    )
    VOICE_RELAY_RE = re.compile(r"^Matt (?:requests|asks) on the journal call:", re.I)
    COLLISION_RE = re.compile(r"^.{3,150}\[[^\]]*(?:->|→|%[0-9]+)[^\]]*\]")

    force_inter_agent = {
        ("319039d4", "2026-12-05T20:26:05"),
        ("631aa6e5", "2026-12-08T12:43:09"),
        ("ab460672", "2026-12-07T13:06:14"),
        ("ab460672", "2026-12-07T16:27:37"),
        ("b28a6892", "2026-12-01T12:49:57"),
        ("d5daa29e", "2026-12-04T02:25:16"),
        # Post-Dec-8 multi-line tmux paste-buffer continuations from %35 coordinator
        ("42fb713a", "2026-12-10T01:30:30"),
        ("42fb713a", "2026-12-10T08:12:24"),
        ("42fb713a", "2026-12-10T08:31:48"),
        ("42fb713a", "2026-12-10T15:44:15"),
        ("319039d4", "2026-12-10T01:36:20"),
        ("319039d4", "2026-12-10T01:54:25"),
        ("dd5c2933", "2026-12-10T01:38:32"),
        ("dd5c2933", "2026-12-10T01:40:32"),
        ("3790dd35", "2026-12-10T01:38:22"),
        ("3790dd35", "2026-12-10T01:40:33"),
        # Post-Dec-11 multi-line tmux paste-buffer continuations & escaped DONE dispatches
        ("3f332589", "2026-12-12T13:23:14"),
        ("1acf48d7", "2026-12-11T23:49:48"),
        ("42fb713a", "2026-12-11T23:50:41"),
        ("cb5d3c7b", "2026-12-11T23:58:35"),
        ("4eeab4d9", "2026-12-12T00:01:22"),
        ("ad68e999", "2026-12-11T23:58:32"),
        ("319039d4", "2026-12-12T00:09:56"),
        ("dd5c2933", "2026-12-11T23:58:58"),
        ("3790dd35", "2026-12-11T23:58:17"),
    }
    force_collision = {
        ("3f332589", "2026-12-05T23:01:41"),
        ("3f332589", "2026-12-05T23:14:02"),
    }

    per_sess_msg_counts = defaultdict(Counter)
    post_dec8_humans = []
    for m in user_inputs:
        key = (m["cid"][:8], str(m["created_at"])[:19])
        txt = m["text"]
        matched_src = match_outgoing(m["ts"], m["cid"], txt)
        if key in EXCLUDED_OFFPROJECT_PROMPTS:
            cat = "excluded_offproject_prompt"
        elif key in force_inter_agent:
            cat = "inter_agent_audited"
        elif key in force_collision or COLLISION_RE.match(txt):
            cat = "collision_human_and_agent"
        elif VOICE_RELAY_RE.match(txt):
            cat = "human_voice_relay"
        elif matched_src is not None:
            cat = "inter_agent_matched_tx"
        elif INTERAGENT_RE.match(txt):
            cat = "inter_agent_pattern"
        elif re.search(r"\[[^\]]*(?:->|→|%[0-9]+)[^\]]*\]", txt):
            cat = "collision_human_and_agent"
        else:
            cat = "human_direct"
        m["category"] = cat
        m["matched_src"] = matched_src
        per_sess_msg_counts[m["cid"]][cat] += 1
        if cat == "human_direct" and str(m["created_at"]) > "2026-12-08T22:25:00Z":
            post_dec8_humans.append((m["cid"][:8], m["created_at"][:19], txt[:110].replace("\n", " ")))

    print(f"Audit: post-Dec-8 human_direct messages ({len(post_dec8_humans)}):")
    for x in post_dec8_humans[:12]:
        print(" ", x)
    if len(post_dec8_humans) > 12:
        print(f"  ... ({len(post_dec8_humans) - 12} more)")

    # Classify Claude user messages
    for m in claude_user_msgs:
        t = m["text"].strip()
        if t.startswith("<task-notification>"):
            m["category"] = "system_task_notification"
        elif t.startswith("<artifact-content-authored-by-others"):
            m["category"] = "system_compaction"
        elif t.startswith("<command-name>"):
            m["category"] = "cli_slash_command"
        elif re.match(r"^(?:<pasted_content[^>]*>\s*)?\[(?:From |Coordinator )", t, re.I):
            m["category"] = "inter_agent_dispatch"
        else:
            m["category"] = "human_direct"

    agy_cats = Counter(m["category"] for m in user_inputs)
    claude_cats = Counter(m["category"] for m in claude_user_msgs)
    human_agy = [m for m in user_inputs if m["category"] in ("human_direct", "human_voice_relay", "collision_human_and_agent")]
    ia_agy = [m for m in user_inputs if m["category"].startswith("inter_agent")]
    human_claude = [m for m in claude_user_msgs if m["category"] == "human_direct"]

    all_step_ts = [t for ts in session_step_times.values() for t in ts]
    t0, t1 = min(all_step_ts), max(all_step_ts)
    elapsed_h = (t1 - t0) / 3600.0
    elapsed_d = elapsed_h / 24.0

    h_ts_agy = [m["ts"] for m in human_agy if m["ts"] is not None]
    h_ts_all = h_ts_agy + [m["ts"] for m in human_claude if m["ts"] is not None]
    naive_ts = [m["ts"] for m in user_inputs if m["ts"] is not None]

    def build_sens(ts_list):
        out = {}
        for g in [5, 10, 15, 20, 30]:
            row = {}
            nb = 0
            for p in [0, 1, 2, 3, 5]:
                hrs, nb, _ = active_time_from_events(ts_list, g, p)
                row[f"pad_{p}m"] = round(hrs, 2)
            row["bursts"] = nb
            out[f"gap_{g}m"] = row
        return out

    sens_agy = build_sens(h_ts_agy)
    sens_all = build_sens(h_ts_all)
    naive_15_2, naive_bursts, _ = active_time_from_events(naive_ts, 15, 2)

    worker_sens = {}
    all_step_maps = dict(session_step_times)
    all_step_maps_plus_claude = dict(session_step_times)
    if claude_step_times:
        all_step_maps_plus_claude["claude-d9c51f8b"] = claude_step_times

    for g in [3, 5, 10, 15]:
        per_agy = {cid: intervals_from_steps(ts, g) for cid, ts in all_step_maps.items()}
        sum_agy_h = sum((e - s) for ivs in per_agy.values() for s, e in ivs) / 3600.0
        wall_agy_h = sum((e - s) for s, e in union_intervals([iv for ivs in per_agy.values() for iv in ivs])) / 3600.0

        per_both = {cid: intervals_from_steps(ts, g) for cid, ts in all_step_maps_plus_claude.items()}
        sum_both_h = sum((e - s) for ivs in per_both.values() for s, e in ivs) / 3600.0
        wall_both_h = sum((e - s) for s, e in union_intervals([iv for ivs in per_both.values() for iv in ivs])) / 3600.0
        claude_h = sum((e - s) for s, e in intervals_from_steps(claude_step_times, g)) / 3600.0

        bins_agy = defaultdict(set)
        for cid, ivs in per_agy.items():
            for s, e in ivs:
                for b in range(int(s // 300), int(e // 300) + 1):
                    bins_agy[b].add(cid)
        peak_agy = max((len(v) for v in bins_agy.values()), default=0)

        bins_both = defaultdict(set)
        for cid, ivs in per_both.items():
            for s, e in ivs:
                for b in range(int(s // 300), int(e // 300) + 1):
                    bins_both[b].add(cid)
        peak_both = max((len(v) for v in bins_both.values()), default=0)

        worker_sens[f"step_gap_{g}m"] = {
            "agy_worker_hours": round(sum_agy_h, 2),
            "agy_wall_union_hours": round(wall_agy_h, 2),
            "agy_mean_concurrency": round(sum_agy_h / wall_agy_h, 2) if wall_agy_h else 0,
            "agy_peak_5m_sessions": peak_agy,
            "claude_worker_hours": round(claude_h, 2),
            "combined_worker_hours": round(sum_both_h, 2),
            "combined_wall_union_hours": round(wall_both_h, 2),
            "combined_mean_concurrency": round(sum_both_h / wall_both_h, 2) if wall_both_h else 0,
            "combined_peak_5m_sessions": peak_both,
        }

    # Daily breakdown (CST local dates)
    per_sess_ivs10 = {cid: intervals_from_steps(ts, 10) for cid, ts in all_step_maps.items()}
    claude_ivs10 = intervals_from_steps(claude_step_times, 10)
    days = sorted(set(datetime.fromtimestamp(t, tz=CST).strftime("%Y-%m-%d") for t in all_step_ts))
    daily = []
    for d in days:
        dt0 = datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=CST).timestamp()
        dt1 = dt0 + 86400.0
        h_d_agy = [m["ts"] for m in human_agy if m["ts"] and dt0 <= m["ts"] < dt1]
        h_d_cl = [m["ts"] for m in human_claude if m["ts"] and dt0 <= m["ts"] < dt1]
        h_d_all = h_d_agy + h_d_cl
        ia_d = [m["ts"] for m in ia_agy if m["ts"] and dt0 <= m["ts"] < dt1]
        h_hrs_all, _, _ = active_time_from_events(h_d_all, 15, 2)
        h_hrs_agy, _, _ = active_time_from_events(h_d_agy, 15, 2)

        day_ivs_agy = []
        active_sids = set()
        bins = defaultdict(set)
        for cid, ivs in per_sess_ivs10.items():
            for s, e in ivs:
                cs, ce = max(s, dt0), min(e, dt1)
                if ce > cs:
                    day_ivs_agy.append((cs, ce))
                    active_sids.add(cid)
                    for b in range(int(cs // 300), int(ce // 300) + 1):
                        bins[b].add(cid)
        cl_day_s = sum(max(0.0, min(e, dt1) - max(s, dt0)) for s, e in claude_ivs10)
        w_agy_h = sum(e - s for s, e in day_ivs_agy) / 3600.0
        u_agy_h = sum(e - s for s, e in union_intervals(day_ivs_agy)) / 3600.0
        p_conc = max((len(v) for v in bins.values()), default=0)

        daily.append(
            {
                "date_cst": d,
                "human_msgs_agy": len(h_d_agy),
                "human_msgs_claude": len(h_d_cl),
                "human_msgs_total": len(h_d_all),
                "inter_agent_msgs_agy": len(ia_d),
                "human_active_hrs_agy_15m_2m": round(h_hrs_agy, 2),
                "human_active_hrs_all_15m_2m": round(h_hrs_all, 2),
                "agy_worker_hrs_10m": round(w_agy_h, 2),
                "claude_worker_hrs_10m": round(cl_day_s / 3600.0, 2),
                "combined_worker_hrs_10m": round(w_agy_h + cl_day_s / 3600.0, 2),
                "agy_wall_union_hrs_10m": round(u_agy_h, 2),
                "active_agy_sessions": len(active_sids),
                "peak_concurrent_agy_5m": p_conc,
            }
        )

    git_out = subprocess.check_output(
        ["git", "-C", REPO, "log", "--all", "--reverse", "--format=%H|%ai|%s"], text=True
    ).strip().splitlines()
    git_commits = []
    for line in git_out:
        parts = line.split("|", 2)
        if len(parts) == 3:
            git_commits.append({"hash": parts[0][:7], "date": parts[1], "subject": parts[2]})

    tmux_windows = []
    try:
        tw = subprocess.check_output(
            ["tmux", "list-windows", "-t", "compression", "-F", "#{window_index}|#{window_name}|#{window_panes}"],
            text=True,
        ).strip().splitlines()
        for line in tw:
            idx, name, panes = line.split("|")
            tmux_windows.append({"window_index": int(idx), "window_name": name, "panes": int(panes)})
    except Exception:
        pass

    sess_rows = []
    for cid, st in sorted(session_stats.items(), key=lambda kv: kv[1]["t_start"] or 0):
        c = per_sess_msg_counts[cid]
        w10 = sum(e - s for s, e in per_sess_ivs10[cid]) / 3600.0
        h_cnt = c["human_direct"] + c["human_voice_relay"] + c["collision_human_and_agent"]
        ia_cnt = c["inter_agent_matched_tx"] + c["inter_agent_pattern"] + c["inter_agent_audited"]
        sess_rows.append(
            {
                "conversation_id": cid,
                "short_id": cid[:8],
                "title": st["title"],
                "start_utc": fmt_utc(st["t_start"]) if st["t_start"] else "",
                "end_utc": fmt_utc(st["t_end"]) if st["t_end"] else "",
                "steps": st["n_steps"],
                "planner_turns": st["n_planner"],
                "tool_calls": st["n_tool_calls"],
                "human_turns": h_cnt,
                "inter_agent_dispatches": ia_cnt,
                "worker_active_hrs_10m": round(w10, 2),
            }
        )
    with open(os.path.join(OUT_DATA, "session_inventory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sess_rows[0].keys()))
        w.writeheader()
        w.writerows(sess_rows)

    # Event ledger: compute exact day_offset, sort chronologically, assign DI-01..DI-29, verify artifacts
    ledger = build_sourced_event_ledger()
    for ev in ledger:
        ets = parse_ts(ev["timestamp_utc"])
        ev["day_offset"] = round((ets - t0) / 86400.0, 2) if ets else 0.0
    ledger.sort(key=lambda e: e["timestamp_utc"])
    for idx, ev in enumerate(ledger, 1):
        ev["id"] = f"DI-{idx:02d}"

    missing_arts = []
    for ev in ledger:
        for a in ev["artifacts"]:
            if not os.path.exists(os.path.join(REPO, a)):
                missing_arts.append((ev["id"], a))
    if missing_arts:
        print("WARNING: missing ledger artifacts:", missing_arts)

    with open(os.path.join(OUT_DATA, "sourced_event_ledger.json"), "w") as f:
        json.dump(ledger, f, indent=2)
    with open(os.path.join(OUT_DATA, "sourced_event_ledger.csv"), "w", newline="") as f:
        fields = [
            "id", "date_cst", "timestamp_utc", "day_offset", "type",
            "is_reversal", "is_substantial_relayout", "is_closure_backtrack",
            "direction", "upward_feedback",
            "title", "turnaround_note", "trigger", "outcome",
            "git_commits", "artifacts", "transcript_anchors",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for ev in ledger:
            row = dict(ev)
            row["git_commits"] = "; ".join(ev["git_commits"])
            row["artifacts"] = "; ".join(ev["artifacts"])
            row["transcript_anchors"] = "; ".join(ev["transcript_anchors"])
            w.writerow(row)

    h_low = sens_all["gap_5m"]["pad_2m"]
    h_base = sens_all["gap_15m"]["pad_2m"]
    h_high = sens_all["gap_30m"]["pad_5m"]
    w_low = worker_sens["step_gap_3m"]["combined_worker_hours"]
    w_base = worker_sens["step_gap_10m"]["combined_worker_hours"]
    w_high = worker_sens["step_gap_15m"]["combined_worker_hours"]

    cf_model = build_counterfactual_model(
        elapsed_d, h_low, h_base, h_high, h_low + w_low, h_base + w_base, h_high + w_high
    )
    with open(os.path.join(OUT_DATA, "counterfactual_effort_model.json"), "w") as f:
        json.dump(cf_model, f, indent=2)

    coverage = {
        "cutoff_utc": fmt_utc(CUTOFF_TS),
        "cutoff_cst": fmt_cst(CUTOFF_TS),
        "agy_sessions_included": len(session_stats),
        "claude_sessions_included": 2,
        "git_commits_total": len(git_commits),
        "git_first_commit_date": git_commits[0]["date"] if git_commits else "",
        "git_last_commit_date": git_commits[-1]["date"] if git_commits else "",
        "git_failed_branches": [
            "failed/difflogic-dwn-nand-evo",
            "failed/soft-mode-and-l4096-schedule",
            "failed/sparse-sram-and-ema-hash",
            "failed/weight-compression-vq",
        ],
        "archived_tarball_snapshot": {
            "path": "session_transcripts.tar.xz",
            "snapshot_date_cst": "2026-12-05 13:56 CST",
            "sessions_in_tarball": 24,
            "note": "Superseded by live ~/.gemini/antigravity-cli/brain/ transcripts (30 total prior sessions through Dec 8 16:25 CST).",
        },
        "tmux_inventory_snapshot": {
            "session_group": "compression (grouped with compression1)",
            "total_windows": len(tmux_windows),
            "prior_project_windows": len([w for w in tmux_windows if w["window_name"] != "design-process-exhibit"]),
            "total_panes": sum(w["panes"] for w in tmux_windows),
            "prior_project_panes": sum(w["panes"] for w in tmux_windows if w["window_name"] != "design-process-exhibit"),
            "windows": tmux_windows,
            "interpretation_caveat": "Activity/workspace-organization proxy ONLY; NOT equated to engineer-hours or continuous concurrency.",
        },
        "explicit_exclusions": [
            "Current analysis session efd729fe.",
            "Waferscale / hardcoded-LLM, analog-transistor & LLM-curriculum side-track sessions (8 AGY sessions excluded: 875f507a, cbd1f9d5, 5577a94c, 6e6f0104 [Wafer-Scale Attention 7nm Hardening], 4758f50c [Active Learning For LLMs], plus 3 d=1 subagents 2bb3be11, 5ae6dba8 [Waferscale LM Paper 2] and d30a60c1 [Analog CMOS Paper 4]; plus 1 Claude Code session 7791acfa [waferscale attention report]).",
            "Post-Dec-8 0.6B/150M waferscale LLM attention activity in e3821dca (truncated at 2026-12-08T22:25:00Z) and 44 pure transistor/waferscale prompts inside multi-paper writeup session 42fb713a & 3f332589.",
            "Unrelated transistor-evolution session d516dde3 (/home/matt/transistor).",
            "Compression benchmark corpus files data/{agy,claude,codex}_transcript.txt.",
            "External Colab GPU / windows-wsl / arch-home background EDA compute time is reflected only via active agent step timestamps, never billed as human hours.",
        ],
    }
    with open(os.path.join(OUT_DATA, "evidence_coverage.json"), "w") as f:
        json.dump(coverage, f, indent=2)

    timing = {
        "cutoff_utc": fmt_utc(CUTOFF_TS),
        "project_start_utc": fmt_utc(t0),
        "project_end_utc": fmt_utc(t1),
        "project_start_cst": fmt_cst(t0),
        "project_end_cst": fmt_cst(t1),
        "elapsed_hours": round(elapsed_h, 2),
        "elapsed_days": round(elapsed_d, 2),
        "elapsed_weeks": round(elapsed_d / 7.0, 2),
        "message_classification": {
            "agy_total_user_inputs": len(user_inputs),
            "agy_human_turns": len(human_agy),
            "agy_human_breakdown": {
                "human_direct": agy_cats["human_direct"],
                "human_voice_relay": agy_cats["human_voice_relay"],
                "collision_human_and_agent": agy_cats["collision_human_and_agent"],
            },
            "agy_inter_agent_dispatches": len(ia_agy),
            "agy_inter_agent_breakdown": {
                "matched_outgoing_tmux": agy_cats["inter_agent_matched_tx"],
                "structural_pattern": agy_cats["inter_agent_pattern"],
                "manual_audit_override": agy_cats["inter_agent_audited"],
            },
            "claude_human_turns": len(human_claude),
            "claude_inter_agent_dispatches": claude_cats["inter_agent_dispatch"],
            "claude_system_and_cli_events": claude_cats["system_task_notification"]
            + claude_cats["system_compaction"]
            + claude_cats["cli_slash_command"],
            "combined_human_turns": len(human_agy) + len(human_claude),
            "combined_inter_agent_dispatches": len(ia_agy) + claude_cats["inter_agent_dispatch"],
        },
        "matt_active_human_hours_sensitivity": {
            "agy_only": sens_agy,
            "agy_plus_claude": sens_all,
            "naive_unfiltered_agy_15m_2m_hours": round(naive_15_2, 2),
            "naive_unfiltered_inflation_pct": round(
                100.0 * (naive_15_2 - sens_agy["gap_15m"]["pad_2m"]) / sens_agy["gap_15m"]["pad_2m"], 1
            ),
        },
        "parallel_worker_hours_sensitivity": worker_sens,
        "agy_telemetry": {
            "total_steps": sum(v["n_steps"] for v in session_stats.values()),
            "total_planner_turns": sum(v["n_planner"] for v in session_stats.values()),
            "total_tool_calls": sum(v["n_tool_calls"] for v in session_stats.values()),
            "input_tokens": sum(v["in_tokens"] for v in session_stats.values()),
            "cache_read_tokens": sum(v["cache_read_tokens"] for v in session_stats.values()),
            "output_tokens": sum(v["out_tokens"] for v in session_stats.values()),
            "claude_jsonl_records": claude_lines,
        },
        "ledger_counts": {
            "total_distinct_iterations": len(ledger),
            "reversals": sum(1 for e in ledger if e["is_reversal"]),
            "substantial_relayout_or_eco_passes": sum(1 for e in ledger if e["is_substantial_relayout"]),
            "closure_backtracks": sum(1 for e in ledger if e["is_closure_backtrack"]),
            "primary_type_counts": dict(Counter(e["type"] for e in ledger)),
            "upward_feedback_events": sum(1 for e in ledger if e["upward_feedback"]),
            "iterations_per_calendar_day": round(len(ledger) / elapsed_d, 2),
        },
        "daily_timeline": daily,
    }
    with open(os.path.join(OUT_DATA, "timing_and_interaction_metrics.json"), "w") as f:
        json.dump(timing, f, indent=2)

    print("=== REV-2 CUTOFF-LOCKED DATASET BUILT SUCCESSFULLY ===")
    print(f"Cutoff: {timing['cutoff_utc']} ({coverage['cutoff_cst']})")
    print(f"Elapsed: {timing['elapsed_hours']} h = {timing['elapsed_days']} days ({timing['elapsed_weeks']} weeks)")
    print(f"AGY USER_INPUTs: {timing['message_classification']['agy_total_user_inputs']} "
          f"(Human={timing['message_classification']['agy_human_turns']}, "
          f"Inter-Agent={timing['message_classification']['agy_inter_agent_dispatches']})")
    print(f"Claude Human turns: {timing['message_classification']['claude_human_turns']} "
          f"(Inter-Agent={timing['message_classification']['claude_inter_agent_dispatches']})")
    print(f"Matt Active Hours (AGY+Claude): Tight(5m+2m)={h_low}h | Base(15m+2m)={h_base}h | Loose(30m+5m)={h_high}h")
    print(f"Naive Unfiltered AGY Inflation: {timing['matt_active_human_hours_sensitivity']['naive_unfiltered_agy_15m_2m_hours']}h "
          f"vs {sens_agy['gap_15m']['pad_2m']}h (+{timing['matt_active_human_hours_sensitivity']['naive_unfiltered_inflation_pct']}%)")
    print(f"Combined Worker-Hours (g=10m): {w_base}h (AGY={worker_sens['step_gap_10m']['agy_worker_hours']}h, Claude={worker_sens['step_gap_10m']['claude_worker_hours']}h)")
    print(f"Wall-Clock Active Union (AGY, g=10m): {worker_sens['step_gap_10m']['agy_wall_union_hours']}h | Mean conc={worker_sens['step_gap_10m']['agy_mean_concurrency']}x | Peak={worker_sens['step_gap_10m']['agy_peak_5m_sessions']}")
    print(f"Ledger: {timing['ledger_counts']}")
    for k, b in cf_model["alternative_baselines"].items():
        if "wall_clock_multiplier" in b:
            print(f"  {k}: pw={b['effort_person_weeks']} | wall={b['wall_clock_multiplier']} | human_hr={b['human_hour_multiplier_at_base']} (joint={b['human_hour_joint_envelope']}) | active_hr={b['total_active_hour_multiplier_at_base']}")


if __name__ == "__main__":
    main()
