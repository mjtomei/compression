# Methodology, Provenance & Counterfactual Model Documentation (Final — Through Rev-3 10/10 Sealed Signoff)

> **Reproducibility Commands:**
> ```bash
> python3 /home/matt/compression/design_process_exhibit/build_process_dataset.py
> python3 /home/matt/compression/design_process_exhibit/fit_counterfactual_models.py
> python3 /home/matt/compression/design_process_exhibit/generate_exhibit_figures.py
> ```
> **Cutoff Timestamp:** `2026-12-25T16:22:00Z` (`2026-12-25 10:22:00 CST`), capturing the complete three-generation project (`Rev-1 → Rev-2 PDN+ICG → Rev-3 10/10 MIXED_LVT_SLVT`) through sealed commit `dc4ba78` (`177/177` SDF-GLS, `108/108` `--strict-vt` power, `16/16` Dual-VT A7 LEC/LVS, `12/12` `3.0σ` & `9/9` Core `4.8σ` `ngspice-42` Sync IS, and `36/36 + 15/15` timed lossless round-trip).

---

## 1. Evidence Coverage & Exclusions

### Included Primary Evidence Sources
1. **Live AGY Session Transcripts (`~/.gemini/antigravity-cli/brain/<cid>/.system_generated/logs/transcript_full.jsonl`):**
   - **30 prior HBM/compression conversations** bound to `file:///home/matt/compression` (`27` primary + `3` HBM-compression paper-audit `d=1` subagents `0411bde6`, `c0888e1d`, `a0da0fec`, excluding `8` waferscale/analog-transistor/curriculum sessions listed below), covering `2026-11-27T18:09:47Z` through `2026-12-25T16:22:00Z` (exact per-session inventory in [session_inventory.csv](file:///home/matt/compression/design_process_exhibit/data/session_inventory.csv)).
   - **100% end-to-end duration coverage:** First AGY prompt (`d5daa29e#0`, `2026-11-27 12:09:47 CST`) precedes the earliest repo file (`.venv/pyvenv.cfg`, `12:12 CST`) by 2 minutes.
2. **Parallel Claude Code Sessions (`~/.claude/projects/-home-matt-compression/`):**
   - `d9c51f8b` (monograph authoring, interactive layout explorer, `WEAKNESSES.md` physical signoff audit, README sync) + `b403a450` (Dec 23 README headline bullets): combined `29` direct human turns, `11` inter-agent dispatches, `6.07 h` active worker time at `g=10m` (excluding `7791acfa`, a Dec 20 waferscale attention report session).
3. **Git History & Workspace Artifacts:**
   - **76 commits** on `main` (`8a5b7e4` Nov 30 → `dc4ba78` Dec 25) + **4 `failed/*` archive branches** + `>150` timestamped handoff briefs, Rev-2/Rev-3 signoff reports, and machine-checked JSON gates (`REV3_SIGNOFF_SPEC.json`, `STAGE4_REV3_HOLISTIC_SIGNOFF_REPORT.md`, `A7_REV3_OPENSOURCE_SIGNOFF_REPORT.md`, `HBM_PARETO_REV3_MIXED_VT_SILICON_POWER_REPORT.md`).
4. **`tmux` Session/Window Inventory Snapshot (Activity Proxy Only):**
   - Live `compression` group: `11+` core project windows (`0:bpb` through `10:logs`, plus writeup/exhibit/abstract windows; side-track windows `7:waferscale`, `13:attn-hardening`, `14:cirriculum` excluded from scope).
   - **Explicit Caveat:** Reported strictly as a workspace-organization / activity proxy—**never** equated to engineer-hours or continuous parallelism (actual peak 5-min active AGY concurrency was `14` sessions on Dec 12; mean concurrency over active wall hours was `1.83×`).

### Explicit Exclusions
- Current analysis conversation `efd729fe`.
- **Waferscale / hardcoded-LLM, analog-transistor & LLM-curriculum side-track sessions (`8` AGY + `1` Claude excluded):** `875f507a` (`compression-waferscale`), `cbd1f9d5` (`Hardware LLM Batching And Throughput`), `5577a94c` (`Ternary LLM Training Cost Estimation`), `6e6f0104` (`Wafer-Scale Attention 7nm Hardening`), `4758f50c` (`Active Learning For LLMs`), `3` `d=1` subagents (`2bb3be11`, `5ae6dba8` Waferscale LM; `d30a60c1` Analog CMOS), plus Claude session `7791acfa` (waferscale attention report).
- **Off-project activity inside shared sessions:** `e3821dca` (`hashformer-attention`) is truncated at `2026-12-08T22:25:00Z` (100% of post-Dec-8 activity is `0.6B/150M` waferscale LLM attention); `44` pure transistor/waferscale prompts inside multi-paper writeup session `42fb713a` & `3f332589` are excluded from Matt's HBM-compression active human timeline.
- Unrelated `/home/matt/transistor` session `d516dde3` ("Evolving Transistor Arrays For Inference").
- Pre-existing text-compression benchmark inputs `data/{agy,claude,codex}_transcript.txt`.
- External Colab GPU / `windows-wsl` / `arch-home` background EDA compute time is reflected only via active agent step timestamps, never billed as human hours.

---

## 2. Separating Human Prompts from Inter-Agent Dispatch

Multi-agent coordination used `tmux send-keys` / `paste-buffer` between sibling panes, causing inter-agent dispatches to be logged as `type="USER_INPUT", source="USER_EXPLICIT"` in receiving transcripts.

### Audited 3-Stage Classification Pipeline
1. **Direct Outgoing Transmission Matching:** All outgoing `tmux` `send-keys`/`load-buffer`/`paste-buffer` commands across all compression AGY + Claude sessions were indexed; incoming `USER_INPUT`s matching an outgoing payload within `[-30 s, +240 s]` were tagged `inter_agent_matched_tx`.
2. **Structural Pattern Rules:** Explicit inter-agent headers (`[Coordinator %35 -> ...]`, `[DONE from ...]`, `[COMMIT-SYNC ...]`, `You are ...`, `CRITICAL TAPEOUT ECO FROM`, etc.) caught script-dispatched messages.
3. **Full Manual Audit:** Audited every `human_direct` message `>220` chars, every specialist-worker `USER_INPUT`, and every post-Dec-8/post-Dec-11 prompt (`force_inter_agent` caught `25` multi-line `tmux paste-buffer` continuations & escaped headers), while preserving genuine mid-typing collisions and voice-journal relays as **human interactions**.

### Empirical Impact (Through `Dec 25 10:22 CST`, Excl. Waferscale/Analog/Curriculum)
- **AGY `USER_INPUT`s:** `4,246` = **`1,535` Human (`36.2%`)** + **`2,667` Inter-Agent (`62.8%`)** + `44` excluded off-project prompts (`1.0%`).
- **AGY + Claude Combined (In-Scope):** **`1,564` Human (`36.9%`)** + **`2,678` Inter-Agent (`63.1%`)**.
- **Naive Unfiltered Inflation Proof:** Leaving inter-agent dispatches unfiltered inflates Matt's AGY active interaction time (`G=15m, +2m/burst`) from **`76.75 h`** to **`121.15 h` (+57.9% upward bias)**—rising sharply from `+33.3%` on Dec 11 because the Dec 11–25 Rev-3 closure ran predominantly via autonomous inter-agent handoffs (`1,338` new inter-agent dispatches vs. `158` new human turns).

---

## 3. Measured Time Denominators & Sensitivity Matrices `[MEASURED]`

### A. Matt's Active Human Interaction Time (Unified Human Timeline, AGY + Claude, `n = 1,564` Prompts)

All `1,564` audited human prompts are pooled onto one chronological timeline (one human switching panes). Consecutive prompts separated by `≤ G` min form a burst `[t_start, t_end]` with duration `(t_end - t_start) + P`.

| Max Intra-Burst Gap `G` | Bursts | `+0m` (raw) | `+1m/burst` | **`+2m/burst`** | `+3m/burst` | `+5m/burst` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5 min`** (tight typing) | 457 | 37.91 h | 45.53 h | **53.14 h** *(Tight)* | 60.76 h | 75.99 h |
| **`10 min`** | 258 | 60.35 h | 64.65 h | **68.95 h** | 73.25 h | 81.85 h |
| **`15 min` (Base)** | **203** | 71.42 h | 74.81 h | **78.19 h** *(Base)* | 81.57 h | 88.34 h |
| **`20 min`** | 169 | 81.35 h | 84.17 h | **86.98 h** | 89.80 h | 95.43 h |
| **`30 min` (loose reading)** | 129 | 98.02 h | 100.17 h | **102.32 h** | 104.47 h | **108.77 h** *(Loose)* |

### B. Parallel Worker (Agent) Active Time vs. Wall-Clock Union Time

| Step-Gap `g` | AGY Worker-Hrs | Claude Worker-Hrs | **Combined Worker-Hrs** | AGY Wall Union-Hrs | Mean Concurrency | Peak 5m Sessions |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3 min` | 215.02 h | 4.98 h | **220.00 h** | 141.46 h | 1.52× | 14 |
| `5 min` | 274.51 h | 5.37 h | **279.89 h** | 168.61 h | 1.63× | 14 |
| **`10 min` (Base)** | **400.02 h** | **6.07 h** | **406.09 h** | **218.01 h** | **1.83×** | **14** |
| `15 min` | 513.17 h | 6.43 h | **519.61 h** | 254.76 h | 2.01× | 14 |

---

## 4. Complexity-Adjusted Parametric Counterfactual Models (`Models 1–3` & Empirical Literature Calibration) `[COUNTERFACTUAL MODEL]`

> **Reproducible Model Code & Output:** [fit_counterfactual_models.py](file:///home/matt/compression/design_process_exhibit/fit_counterfactual_models.py) → [fitted_parametric_model.json](file:///home/matt/compression/design_process_exhibit/data/fitted_parametric_model.json) (context-only reduced-scope baselines `B2a/B2b/B3/B4` remain in [counterfactual_effort_model.json](file:///home/matt/compression/design_process_exhibit/data/counterfactual_effort_model.json)).
>
> **Why Artifact-Count × Unit-Rate Rather Than Raw SLOC/COCOMO II:** Raw repository line counts (`>3.6M` lines) are dominated by generated gate-level netlists, SPICE decks, and Verilator C++ outputs, making raw SLOC/COCOMO II invalid for custom physical-design & circuit projects. Instead, we replace opaque point judgments with three auditable models calibrated against published agile/academic ASIC tapeout data:
> 1. **Model 1 (Bottom-Up Measured-Artifact × Unit-Rate × Complexity):** Every work package `WP-1`–`WP-8` is decomposed into measurable repo deliverables $N_i$ (e.g., `124` characterized cells, `3` SRAM bitcell topologies, `587` weight-baked macros, `20` ECO passes, `30` tracked bugs/cliffs), multiplied by explicit three-point unit rates $r_i \in \{O, M, P\}$ (person-weeks per unit) and a work-package complexity multiplier $C_{\text{wp}}$:
>    $$E_{\text{wp}}^{(k)} = C_{\text{wp}} \sum_i N_i \, r_i^{(k)}, \qquad k \in \{O, M, P\}$$
> 2. **Model 2 (Three-Point PERT & Dual Uncertainty Envelopes):** Each work package has PERT expected effort $E_{\text{PERT}} = (O + 4M + P)/6$ and standard deviation $\sigma_{\text{wp}} = (P - O)/6$. Project totals are reported under **both** uncertainty regimes:
>    - **Independent-WP `±2σ` (~95% CI):** $E_{\text{tot}} \pm 2\sqrt{\sum \sigma_{\text{wp}}^2}$ (appropriate when unit-rate errors across disciplines partially cancel).
>    - **Fully Correlated `O..P` Envelope:** $[\sum O_{\text{wp}},\, \sum P_{\text{wp}}]$ (appropriate when systemic team/tool productivity shifts all WPs together).
> 3. **Model 3 (Amdahl/Brooks Critical-Path Calendar):** Maps person-weeks to elapsed team calendar weeks for $N_{\text{team}} = 5.5$ specialists (`5–6` engineers) with Brooks coordination efficiency $\eta = 1 / [1 + c_{\text{comm}}(N_{\text{team}} - 1)]$ ($c_{\text{comm}} = 0.05 / 0.07 / 0.10 \Rightarrow \eta = 0.816 / 0.760 / 0.690$) and a non-parallelizable serial critical path $T_{\text{serial}}$ (cross-layer pivots, characterization-before-PnR, and bug-discovery closure chains):
>    $$T_{\text{cal}} = T_{\text{serial}} + \frac{\max(0,\, E_{\text{tot}} - 1.5\,T_{\text{serial}})}{N_{\text{team}}\,\eta}$$

### A. Model 1 & 2: Itemized Artifact-Count × Unit-Rate × Complexity Breakdown (`WP-1` – `WP-8`, `1 pw = 40 h`)

| WP & Complexity ($C_{\text{wp}}$) | Measured Deliverables ($N_{\text{B0}}$ / $N_{\text{B1}}$) & Unit Rate $r\,[O, M, P]$ (`pw`/unit) | **B0 Path-Matched** `PERT` (`±σ`) [`O–P`] (`pw`) | **B1 Oracle Linear** `PERT` (`±σ`) [`O–P`] (`pw`) |
| :--- | :--- | :---: | :---: |
| **WP-1** (`C=1.15`)<br>*ML Arch, 40-Fold LOO & Binary Baselines* | `4`/`1` arch pivots `[0.75, 1.25, 2.25]`; `3`/`3` HW-aware mechanisms `[0.40, 0.70, 1.20]`; `2`/`2` corpora+LOO `[0.50, 0.85, 1.50]`; `1`/`1` E1 M=1024 coder suite `[0.40, 0.75, 1.30]`; `1`/`1` binary-corpus external neural baselines `[0.25, 0.45, 0.80]` | **`12.2`** (`±2.3`)<br>[`6.7–20.4`] | **`7.6`** (`±1.4`)<br>[`4.1–12.6`] |
| **WP-2** (`C=1.35`)<br>*Dual-VT SPICE Rechar & `4.8σ` Sync IS* | `1.5`/`1.5` multi-V + collision-free Dual-VT `MIXED_LVT_SLVT` & per-VT 55/90°C leakage flow `[1.00, 1.60, 2.50]`; `124`/`124` stock+custom cells `[0.015, 0.025, 0.040]`; `3`/`2` BSIM4 MC campaigns (`2k` + `144k` IS + Rev-3 `S9` `8k` SPICE + `12`-blk direct `ngspice-42` `4.8σ` Sync IS) `[0.80, 1.40, 2.25]` | **`13.5`** (`±2.2`)<br>[`7.8–20.9`] | **`11.6`** (`±1.9`)<br>[`6.7–17.8`] |
| **WP-3** (`C=1.30`)<br>*6T→8T→Compact v2 8T SRAM* | `3`/`1` custom bitcell topologies `[0.75, 1.35, 2.25]`; `3`/`1.5` array compiler & macro passes (`39` macros) `[0.45, 0.90, 1.55]` | **`9.1`** (`±1.7`)<br>[`4.7–14.8`] | **`3.6`** (`±0.7`)<br>[`1.9–6.0`] |
| **WP-4** (`C=1.25`)<br>*Rev-1→2→3 `10/10` Dual-VT P&R & ECOs* | `13`/`7` unique P&R templates (Gen-1..BitPar, Rev-2 PDN+`ICGx4`, Rev-3 repiped `M=1024`/bootclamp leaves, `10/10` `MIXED_LVT_SLVT` blocks: `D5` 1-lane, `D3` 2-lane, `D2` 1-PC 5L bank, `U0` 1-PC bank & **single `NC-1`/`U0`-only** `50.14M`-equiv 32-PC top) `[0.45, 0.75, 1.25]`; `587`/`587` baked macros `[0.0025, 0.0045, 0.0080]`; `20`/`4` re-layout/PDN/antenna/`ICGx4`/`0-LVT-DFF` `swapMaster` ECO passes `[0.30, 0.55, 0.95]` | **`30.6`** (`±5.6`)<br>[`16.7–49.9`] | **`13.2`** (`±2.4`)<br>[`7.3–21.6`] |
| **WP-5** (`C=1.25`)<br>*Ctrl Rev-1→3, `177/177` GLS, `108/108` Power & Round-Trip* | `3`/`1` HBM3E controller RTL+PnR gens (`Rev-1`, `Rev-2`, `Rev-3` `ECO11b` `1.3375G/0.9283G`) `[1.20, 2.00, 3.20]`; `9`/`6.5` signoff harnesses (`check_rev3_signoff.py` + `177/177` Rev-3 GLS, `108/108` `--strict-vt` power + `169` leaves, `36/36+15/15` timed lossless round-trip, plus earlier Rev-1/2 suites) `[0.60, 1.10, 1.85]`; `30`/`10` tracked bugs & cliffs `[0.06, 0.12, 0.22]` | **`25.3`** (`±4.6`)<br>[`13.5–41.1`] | **`13.4`** (`±2.4`)<br>[`7.1–21.8`] |
| **WP-6** (`C=1.20`)<br>*Arch Invention, `16 GB` Cliff & `Stage-K6` Sim* | `5.5`/`3.0` system arch specs (incl. Right-Sized 5-Hero `v5.0` & Rev-3 `Stage-K6` `16 GB` HBM + `Q4` `64B/512B`) `[0.75, 1.30, 2.10]`; `3`/`2.5` full-system sim stacks `[0.90, 1.65, 2.65]`; `4`/`2.5` closed-loop campaigns (incl. `1,888` BW-limiter + `1,642` Rev-3 `Stage-K6` + `64c 16 GB` capacity cliff) `[0.45, 0.80, 1.30]` | **`18.9`** (`±3.2`)<br>[`10.4–29.6`] | **`12.4`** (`±2.1`)<br>[`6.8–19.4`] |
| **WP-7** (`C=1.15`)<br>*Sync, Monograph, Dual Outlines & Audit* | `10`/`2` cross-layer reversal reviews (40 iters / 10 reversals) `[0.25, 0.50, 0.90]`; `1.6`/`1.3` monograph, Rev-3 Arch+Circuits paper outlines/schematics, GitHub Pages & `WEAKNESSES.md` audit `[2.50, 4.30, 7.20]` | **`14.3`** (`±2.7`)<br>[`7.5–23.6`] | **`7.9`** (`±1.4`)<br>[`4.3–12.8`] |
| **WP-8** (`C=0.90`)<br>*`A7` Dual-VT `16/16` LEC/LVS, PDN & Antenna* | `10`/`7.5` signoff pillars across Rev-2 & Rev-3 (`16/16` Dual-VT LEC, `16/16` KLayout Dual-VT LVS, 5-corner Dual-VT STA, interior M5–M9 PDN `<5%` IR, chip-wide `repair_antennas`; DFT omitted) `[0.55, 0.95, 1.55]` | **`8.9`** (`±1.5`)<br>[`5.0–14.0`] | **`6.6`** (`±1.1`)<br>[`3.7–10.5`] |
| **TOTAL** | **PERT Expected (`E`), Mode (`M`), Independent `±2σ`, Correlated `O..P`** | **`132.8 pw`** (`5,310 h`)<br>`M=127.6`; `±2σ: 114.4–151.1`<br>`corr: 72.1–214.2 pw` | **`76.4 pw`** (`3,054 h`)<br>`M=73.4`; `±2σ: 66.3–86.4`<br>`corr: 41.9–122.4 pw` |

### B. Primary External Literature Anchor (Two-Axis Complexity OLS on Published Agile/Academic ASIC Tapeouts)

To ground the counterfactual in **independent published data** first—before introducing our more conservative bottom-up model—we construct a **Two-Axis Complexity Index** separating **Horizontal Subsystem Breadth** ($F_{\text{breadth}}$: `0.45` for a single specialized codec IP family with **32-PC chip top closed for `NC-1`/`U0` only** + `D2` 1-PC bank, `D3` 2-lane tile, and `D5` 1-lane tile, vs. `1.00–1.50` for multi-core SoCs) from **Vertical Physical/Circuit/Signoff Depth** ($D_{\text{vert}}$: `3.47–4.28` for 7nm sub-Vt dual-VT `MIXED_LVT_SLVT`, 4L/5L hierarchy, `124`-cell SPICE rechar + direct `ngspice-42` `4.8σ` Sync IS, custom 8T SRAM, interior M5–M9 PDN, chip-wide antenna repair, `177/177` SDF-GLS, `108/108` `--strict-vt` power, and timed lossless round-trip):
$$I_{\text{comp}} = F_{\text{breadth}} \times \underbrace{\left[F_{\text{node}} \cdot \bigl(1 + 0.20(H - 1)\bigr) \cdot F_{\text{custom}} \cdot F_{\text{verif}}\right]}_{D_{\text{vert}}} \times F_{\text{reuse}} \times F_{\text{scope}}$$

Fitting log-linear OLS ($\ln E = \ln \alpha + \beta \ln I_{\text{comp}}$) to published academic/agile ASIC tapeout efforts (visualized in [fig_empirical_complexity_fit.png](file:///home/matt/compression/design_process_exhibit/figures/fig_empirical_complexity_fit.png)):

| Empirical Fit & Published Data Sources | Fitted Power Law & Goodness of Fit | External OLS Prediction for Our Project (`±1σ` band) | Our Conservative Bottom-Up PERT (`B0` / `B1`) | Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| **Fit A: Physical Design + Signoff (`n = 5`)**<br>*Liew et al. (DAC 2022) Hammer Test-Chip Low (`4 pm`), High (`8 pm`), WaterSerpent (`10 pm`), Eagle (`22 pm`); Wentzlaff/Balkind (HotChips) Piton PD (`24 pm`)* | $E_{\text{PD}}\text{ (pm)} = 12.27 \, I_{\text{comp}}^{0.901}$<br>`R²_log = 0.976`, `RMSE_log = 0.133` | **B0:** `58.9 pw` (`51.5–67.3`)<br>**B1:** `38.8 pw` (`34.0–44.4`) | **B0 (`WP-4+8`):** **`39.4 pw`**<br>**B1 (`WP-4+8`):** **`19.9 pw`** | Bottom-up PERT sits **`33–49%` below** the published agile-PD curve. |
| **Fit A′: Direct-Reported-Only Hammer Sensitivity (`n = 4`, ZERO FTE assumptions)**<br>*Excludes Piton PD; uses only directly published DAC 2022 `4, 8, 10, 22 pm` values* | $E_{\text{PD,dir}}\text{ (pm)} = 11.93 \, I_{\text{comp}}^{0.865}$<br>`R²_log = 0.970`, `RMSE_log = 0.153` | **B0:** `57.0 pw`<br>**B1:** `38.2 pw` | **B0:** `39.4 pw` / **B1:** `19.9 pw` | Agrees to `~2–3%`, ruling out FTE-conversion bias. |
| **Fit B: Full Pre-Si Hardware (`n = 4`)**<br>*Hammer Small Agile SoC (`14 pm`); Carloni et al. EPOCHS-1 (`28 pm`, Columbia ESP); Piton (`67 pm`); Davidson et al. Celerity (`100 pm`, IEEE Micro)* | $E_{\text{HW}}\text{ (pm)} = 32.76 \, I_{\text{comp}}^{0.982}$<br>`R²_log = 0.989`, `RMSE_log = 0.114` | **B0:** `190.7 pw` (`170.2–213.7`)<br>**B1:** `119.7 pw` (`106.8–134.1`) | **B0 (`WP-2..5+8`):** **`87.4 pw`**<br>**B1 (`WP-2..5+8`):** **`48.5 pw`** | Bottom-up PERT sits **`54–59%` below** full tapeout SoCs, reflecting prototype scope. |
| **Sanity Check: Verification Share**<br>*Wilson Research Group / Siemens EDA (2020/2024 ASIC Functional Verification Study)* | Industry ASIC verification share: **`53–57%`** (`56%` in 2020; `47%` debug share in 2024) | — | Our HW verif/signoff share: **`34.4%`** | Rose from `30.9% → 34.4%` after Rev-3 closure; still honestly below commercial `56%` (`dft_required=False`). |

*Why We Present Both the External Anchor and Our Conservative Bottom-Up Model:*
1. **External published estimates** provide an independent, non-self-authored primary scale (`190.7 pw` HW-only / `236.1 pw` full-stack B0 → `97.6–120.8×` human-hr, `13.3–16.6×` wall-clock; `119.7 / 147.6 pw` B1 → `61.2–75.5×` human-hr, `8.0–9.9×` wall-clock), with the Hammer-only `n=4` check confirming negligible sensitivity to Piton/Celerity FTE assumptions.
2. **Our bottom-up parametric PERT + Amdahl/Brooks model** (`132.8 pw` B0 / `76.4 pw` B1) is a complementary methodological contribution because published agile-ASIC datasets omit ML/computer-architecture co-design (`WP-1, WP-6, WP-7`) and bundle full commercial tapeout verification (`~56%` vs. our `34.4%`). Showing that an auditable, deliverable-by-deliverable conservative model—discounting hardware `33–54%` below published agile tapeout scaling—still yields `39.1–67.9×` human-hour leverage and `5.6–10.4×` wall-clock compression guards against both self-anchoring bias and scope inflation.

### C. Model 3 Calendar & Comparable-Denominator Speedup Equations

1. **External-Literature-Anchored Primary Estimates (using Fit B HW / Fit A PD + Model 3 Calendar `N=5.5, η=0.76`):**
   - **External Full-HW-Anchored Full Stack (`Fit B` HW + PERT non-HW `WP-1,6,7`):** **B0** = `236.1 pw` (`66.1 wks`) → **`120.8×`** human-hr, **`16.6×`** wall-clock, **`19.5×`** active-hr; **B1 linear** = `147.6 pw` (`39.5 wks`) → **`75.5×`** human-hr, **`9.9×`** wall-clock, **`12.2×`** active-hr.
   - **External HW-Only Strict Scope Lower Bound (`Fit B` `WP-2..5+8` only vs. full-project observed hours):** **B0** = `190.7 pw` (`53.0 wks`) → **`97.6×`** human-hr, **`13.3×`** wall-clock, **`15.8×`** active-hr; **B1 linear** = `119.7 pw` (`31.8 wks`) → **`61.2×`** human-hr, **`8.0×`** wall-clock, **`9.9×`** active-hr.
   - **External Hammer PD-Anchored Full Stack (`Fit A` PD + PERT remaining WPs):** **B0** = `152.2 pw` (`46.0 wks`) → **`77.9×`** human-hr, **`11.5×`** wall-clock, **`12.6×`** active-hr; **B1 linear** = `95.3 pw` (`27.0 wks`) → **`48.8×`** human-hr, **`6.8×`** wall-clock, **`7.9×`** active-hr.
2. **Conservative Bottom-Up PERT — Same-Scope Path-Matched (`B0` — PERT `132.8 pw` [`±2σ: 114.4–151.1`; corr `72.1–214.2`]; `T_serial = 10.5/15.0/21.0 wks` → `T_cal = 23.1 / 41.4 / 69.2 wks`):**
   - **Human-Hour Multiplier** (`5,310 h ÷ 78.19 h`): **`67.9×`** (`58.5–77.3×` indep 95%; `36.9–109.6×` corr `O..P`; joint CF×Obs across `53.14–108.77 h`: **`26.5×–161.2×`**).
   - **Wall-Clock vs. Team** (`289.6 d ÷ 27.92 d`): **`10.4×`** (`5.8–17.3×`).
   - **Total Active-Hour Ratio** (`5,310 h ÷ 484.28 h`): **`11.0×`** (`6.0–17.7×` corr; joint across `273.14–628.38 h`: **`4.6×–31.4×`**).
3. **Conservative Bottom-Up PERT — Same-Scope Oracle-Spec Linear Floor (`B1` — PERT `76.4 pw` [`±2σ: 66.3–86.4`; corr `41.9–122.4`]; `T_serial = 4.5/6.5/9.5 wks` → `T_cal = 12.3 / 22.4 / 38.0 wks`, zero detours):**
   - **Human-Hour Multiplier** (`3,054 h ÷ 78.19 h`): **`39.1×`** (`33.9–44.2×` indep 95%; `21.4–62.6×` corr `O..P`; joint: **`15.4×–92.1×`**).
   - **Wall-Clock vs. Team** (`157.1 d ÷ 27.92 d`): **`5.6×`** (`3.1–9.5×`).
   - **Total Active-Hour Ratio** (`3,054 h ÷ 484.28 h`): **`6.3×`** (`3.5–10.1×` corr; joint: **`2.7×–17.9×`**).
4. **Asymmetric Reduced-Scope Context (`B2a/B2b` No-Variation `0.70 V` only: `63 / 41 pw`; `B3` Single-Point `NC-1` academic prototype: `26 pw` / `8–10 wks`, in [counterfactual_effort_model.json](file:///home/matt/compression/design_process_exhibit/data/counterfactual_effort_model.json)):** Provided strictly for scope sensitivity—not same-spec speedups—showing that even stripping down to a single-point `0.70 V` stock-cell prototype takes `~2×` longer on the calendar and `~13×` more human engineering hours than our entire three-generation Rev-3 dual-VT stack.
5. **Commercial Foundry Tapeout Context (`B4`, `~110–250+ pw` / `9–18 months`):** Scope-mismatched vs. our open-source prototype (excludes full chip-top physical closure for `D2`/`D3`/`D5` beyond `NC-1`/`U0`, qualified foundry PDK/golden tools, scan DFT/ATPG [`dft_required=False`], CPU-corpus weight baking across all codecs, EM/dynamic-IR/SI/CMP-fill/ESD, and silicon bring-up); **never** used as a speedup numerator.
