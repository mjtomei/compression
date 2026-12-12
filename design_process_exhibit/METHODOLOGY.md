# Methodology, Provenance & Counterfactual Model Documentation (Rev 4 — Through Dec 11 Right-Sizing & Physical `ICGx4` Re-Layout)

> **Reproducibility Commands:**
> ```bash
> python3 /home/matt/compression/design_process_exhibit/build_process_dataset.py
> python3 /home/matt/compression/design_process_exhibit/fit_counterfactual_models.py
> python3 /home/matt/compression/design_process_exhibit/generate_exhibit_figures.py
> ```
> **Cutoff Timestamp:** `2026-12-11T14:15:00Z` (`2026-12-11 08:15:00 CST`), capturing the full project through the Dec 9–11 worst-case power/area right-sizing reversal, All-37-App 3D-`.spef` VCD+SDF power audit, `1,888`-run live Verilator BW-limiter re-sim, abandonment of un-gated closed/in-flight silicon, and physical per-lane `ICGx4` 8T re-layout (`7/9` closed `56/56` GREEN + `BUG-18` ECO; final `2/9` converging).

---

## 1. Evidence Coverage & Exclusions

### Included Primary Evidence Sources
1. **Live AGY Session Transcripts (`~/.gemini/antigravity-cli/brain/<cid>/.system_generated/logs/transcript_full.jsonl`):**
   - **30 prior HBM/compression conversations** bound to `file:///home/matt/compression` (`27` primary + `3` Dec 9–10 HBM-compression paper-audit `d=1` subagents `0411bde6`, `c0888e1d`, `a0da0fec`, excluding 6 waferscale/analog-transistor sessions listed below), covering `2026-11-27T18:09:47Z` through `2026-12-11T14:15:00Z` (exact per-session inventory in [session_inventory.csv](file:///home/matt/compression/design_process_exhibit/data/session_inventory.csv)).
   - **100% end-to-end duration coverage:** First AGY prompt (`d5daa29e#0`, `2026-11-27 12:09:47 CST`) precedes the earliest repo file (`.venv/pyvenv.cfg`, `12:12 CST`) by 2 minutes. Supersedes the intermediate 24-session `session_transcripts.tar.xz` snapshot archived on Dec 5.
2. **Parallel Claude Code Session (`~/.claude/projects/-home-matt-compression/d9c51f8b-81ed-4c95-8063-9355c8ff83fe.jsonl`):**
   - Monograph authoring, interactive layout explorer, and independent `WEAKNESSES.md` physical signoff audit (`Dec 6–8`, `18` direct human turns, `11` inter-agent dispatches, `5.10 h` active worker time at `g=10m`).
3. **Git History & Workspace Artifacts:**
   - **54 commits** on `main` (`8a5b7e4` Nov 30 → `0c40fcf` Dec 8) + **4 `failed/*` archive branches** + `>130` timestamped handoff briefs, signoff reports, and Dec 8–11 right-sizing / VCD+SDF / `ICGx4` SDF-GLS deliverables.
4. **`tmux` Session/Window Inventory Snapshot (Activity Proxy Only):**
   - Live `compression` group: **12 windows / 29 panes** (**11 prior project windows / 28 panes** excluding `11:design-process-exhibit`): `0:bpb` (2), `1:microarch` (4), `2:compression-loss` (2), `3:arch` (4), `4:vllm-compress` (1), `5:writeup` (2), `6:training-overhead` (1), `7:waferscale` (1), `8:full-chip` (6), `9:test` (4), `10:logs` (1), `11:design-process-exhibit` (1).
   - **Explicit Caveat:** Reported strictly as a workspace-organization / activity proxy—**never** equated to engineer-hours or continuous parallelism (actual peak 5-min active AGY concurrency was `10` sessions; mean concurrency over active wall hours was `1.91×`).

### Explicit Exclusions
- Current analysis conversation `efd729fe`.
- **Waferscale / hardcoded-LLM & analog-transistor side-track sessions (`6` sessions excluded):** `875f507a` (`compression-waferscale`), `cbd1f9d5` (`Hardware LLM Batching And Throughput` in `7:waferscale`), `5577a94c` (`Ternary LLM Training Cost Estimation` in `6:training-overhead`), plus `3` post-Dec-8 `d=1` subagents spawned by `42fb713a` (`2bb3be11` & `5ae6dba8` for Paper 2 Waferscale LM; `d30a60c1` for Paper 4 Analog CMOS / `/home/matt/transistor`).
- **Off-project activity inside shared sessions:** `e3821dca` (`hashformer-attention`) is truncated at `2026-12-08T22:25:00Z` because 100% of its Dec 8–11 activity (`13` `USER_INPUT`s: 2 accidental wrong-session messages + 11 `0.6B/150M` Mamba/ternary waferscale LLM prompts) belongs to the waferscale LLM side-track; `7` pure transistor/waferscale prompts inside multi-paper writeup session `42fb713a` (`12-09 11:54`, `12-09 21:54`, and the 5-prompt `12-10 10:27–10:51 CST` transistor-on-waferscale burst) are excluded from Matt's HBM-compression active human timeline.
- Unrelated `/home/matt/transistor` session `d516dde3` ("Evolving Transistor Arrays For Inference").
- Pre-existing text-compression benchmark inputs `data/{agy,claude,codex}_transcript.txt`.
- External Colab GPU / `windows-wsl` OpenROAD background compute time is reflected only via active agent step timestamps, never billed as human hours.

---

## 2. Separating Human Prompts from Inter-Agent Dispatch

Multi-agent coordination used `tmux send-keys` / `paste-buffer` between sibling panes, causing inter-agent dispatches to be logged as `type="USER_INPUT", source="USER_EXPLICIT"` in receiving transcripts.

### Audited 3-Stage Classification Pipeline
1. **Direct Outgoing Transmission Matching:** All outgoing `tmux` `send-keys`/`load-buffer`/`paste-buffer` commands across all compression AGY + Claude sessions were indexed; incoming `USER_INPUT`s matching an outgoing payload within `[-30 s, +240 s]` were tagged `inter_agent_matched_tx`.
2. **Structural Pattern Rules:** Explicit inter-agent headers (`[Coordinator %35 -> ...]`, `[DONE from ...]`, `You are ...`, `CRITICAL TAPEOUT ECO FROM`, etc.) caught script-dispatched messages.
3. **Full Manual Audit:** Audited every `human_direct` message `>220` chars, every `human_direct` message inside specialist worker sessions, and every post-Dec-8 `USER_INPUT` (`333` messages), catching `10` additional multi-line `tmux paste-buffer` continuations (`force_inter_agent`) while preserving genuine mid-typing collisions (`23` messages where an agent's `tmux` message landed while Matt was typing, including `3f332589#6867`, `#6973`, `#7005`, `#7013`, `#7030`) and voice-journal relays (`2` messages) as **human interactions**.

### Empirical Impact (Through `Dec 11 08:15 CST`, Excl. Waferscale/Analog)
- **AGY `USER_INPUT`s:** `2,713` = **`1,377` Human (`50.8%`)** + **`1,329` Inter-Agent (`49.0%`)** + `7` excluded off-project prompts (`0.3%`).
- **AGY + Claude Combined (In-Scope):** **`1,395` Human (`51.0%`)** + **`1,340` Inter-Agent (`49.0%`)**.
- **Naive Unfiltered Inflation Proof:** Leaving inter-agent dispatches unfiltered inflates Matt's AGY active interaction time (`G=15m, +2m/burst`) from **`69.13 h`** to **`92.13 h` (+33.3% upward bias)**.

---

## 3. Measured Time Denominators & Sensitivity Matrices `[MEASURED]`

### A. Matt's Active Human Interaction Time (Unified Human Timeline, AGY + Claude, `n = 1,395` Prompts)

All `1,395` audited human prompts are pooled onto one chronological timeline (one human switching panes). Consecutive prompts separated by `≤ G` min form a burst `[t_start, t_end]` with duration `(t_end - t_start) + P`.

| Max Intra-Burst Gap `G` | Bursts | `+0m` (raw) | `+1m/burst` | **`+2m/burst`** | `+3m/burst` | `+5m/burst` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5 min`** (tight typing) | 382 | 34.95 h | 41.32 h | **47.69 h** *(Tight)* | 54.05 h | 66.79 h |
| **`10 min`** | 198 | 55.56 h | 58.86 h | **62.16 h** | 65.46 h | 72.06 h |
| **`15 min` (Base)** | **149** | 65.30 h | 67.79 h | **70.27 h** *(Base)* | 72.75 h | 77.72 h |
| **`20 min`** | 122 | 73.14 h | 75.17 h | **77.20 h** | 79.24 h | 83.30 h |
| **`30 min`** (loose reading) | 90 | 86.30 h | 87.80 h | **89.30 h** | 90.80 h | **93.80 h** *(Loose)* |

### B. Parallel Worker (Agent) Active Time vs. Wall-Clock Union Time

| Step-Gap `g` | AGY Worker-Hrs | Claude Worker-Hrs | **Combined Worker-Hrs** | AGY Wall Union-Hrs | Mean Concurrency | Peak 5m Sessions |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3 min` | 148.51 h | 4.28 h | **152.79 h** | 92.64 h | 1.60× | 10 |
| `5 min` | 186.30 h | 4.67 h | **190.97 h** | 109.33 h | 1.70× | 10 |
| **`10 min` (Base)** | **264.28 h** | **5.10 h** | **269.38 h** | **138.28 h** | **1.91×** | **10** |
| `15 min` | 332.90 h | 5.29 h | **338.19 h** | 158.62 h | 2.10× | 11 |

---

## 4. Complexity-Adjusted Parametric Counterfactual Models (`Models 1–3` & Empirical Literature Calibration) `[COUNTERFACTUAL MODEL]`

> **Reproducible Model Code & Output:** [fit_counterfactual_models.py](file:///home/matt/compression/design_process_exhibit/fit_counterfactual_models.py) → [fitted_parametric_model.json](file:///home/matt/compression/design_process_exhibit/data/fitted_parametric_model.json) (context-only reduced-scope baselines `B2a/B2b/B3/B4` remain in [counterfactual_effort_model.json](file:///home/matt/compression/design_process_exhibit/data/counterfactual_effort_model.json)).
>
> **Why Artifact-Count × Unit-Rate Rather Than Raw SLOC/COCOMO II:** Raw repository line counts (`>3.6M` lines) are dominated by generated gate-level netlists, SPICE decks, and Verilator C++ outputs, making raw SLOC/COCOMO II invalid for custom physical-design & circuit projects. Instead, we replace opaque point judgments with three auditable models calibrated against published agile/academic ASIC tapeout data:
> 1. **Model 1 (Bottom-Up Measured-Artifact × Unit-Rate × Complexity):** Every work package `WP-1`–`WP-8` is decomposed into measurable repo deliverables $N_i$ (e.g., `124` characterized cells, `3` SRAM bitcell topologies, `587` weight-baked macros, `9` ECO passes, `26` tracked bugs), multiplied by explicit three-point unit rates $r_i \in \{O, M, P\}$ (person-weeks per unit) and a work-package complexity multiplier $C_{\text{wp}}$:
>    $$E_{\text{wp}}^{(k)} = C_{\text{wp}} \sum_i N_i \, r_i^{(k)}, \qquad k \in \{O, M, P\}$$
> 2. **Model 2 (Three-Point PERT & Dual Uncertainty Envelopes):** Each work package has PERT expected effort $E_{\text{PERT}} = (O + 4M + P)/6$ and standard deviation $\sigma_{\text{wp}} = (P - O)/6$. Project totals are reported under **both** uncertainty regimes:
>    - **Independent-WP `±2σ` (~95% CI):** $E_{\text{tot}} \pm 2\sqrt{\sum \sigma_{\text{wp}}^2}$ (appropriate when unit-rate errors across disciplines partially cancel).
>    - **Fully Correlated `O..P` Envelope:** $[\sum O_{\text{wp}},\, \sum P_{\text{wp}}]$ (appropriate when systemic team/tool productivity shifts all WPs together).
> 3. **Model 3 (Amdahl/Brooks Critical-Path Calendar):** Maps person-weeks to elapsed team calendar weeks for $N_{\text{team}} = 5.5$ specialists (`5–6` engineers) with Brooks coordination efficiency $\eta = 1 / [1 + c_{\text{comm}}(N_{\text{team}} - 1)]$ ($c_{\text{comm}} = 0.05 / 0.07 / 0.10 \Rightarrow \eta = 0.816 / 0.760 / 0.690$) and a non-parallelizable serial critical path $T_{\text{serial}}$ (cross-layer pivots, characterization-before-PnR, and bug-discovery closure chains):
>    $$T_{\text{cal}} = T_{\text{serial}} + \frac{\max(0,\, E_{\text{tot}} - 1.5\,T_{\text{serial}})}{N_{\text{team}}\,\eta}$$

### A. Model 1 & 2: Itemized Artifact-Count × Unit-Rate × Complexity Breakdown (`WP-1` – `WP-8`, `1 pw = 40 h`)

| WP & Complexity ($C_{\text{wp}}$) | Measured Deliverables ($N_{\text{B0}}$ / $N_{\text{B1}}$) & Unit Rate $r\,[O, M, P]$ (`pw`/unit) | **B0 Path-Matched** `PERT` (`±σ`) [`O–P`] (`pw`) | **B1 Oracle Linear** `PERT` (`±σ`) [`O–P`] (`pw`) |
| :--- | :--- | :---: | :---: |
| **WP-1** (`C=1.15`)<br>*ML Arch, 40-Fold LOO & Binary Baselines* | `4`/`1` arch pivots `[0.75, 1.25, 2.25]`; `3`/`3` HW-aware mechanisms `[0.40, 0.70, 1.20]`; `2`/`2` corpora+LOO `[0.50, 0.85, 1.50]`; `1`/`1` E1 M=1024 coder suite `[0.40, 0.75, 1.30]`; `1`/`1` binary-corpus external neural baselines & held-out audit `[0.25, 0.45, 0.80]` | **`12.2`** (`±2.3`)<br>[`6.7–20.4`] | **`7.6`** (`±1.4`)<br>[`4.1–12.6`] |
| **WP-2** (`C=1.35`)<br>*124-Cell Multi-V SPICE & MC* | `1`/`1` multi-V flow `[1.00, 1.60, 2.50]`; `124`/`124` stock+custom cells `[0.015, 0.025, 0.040]`; `2`/`1` BSIM4 MC campaigns (`144k` IS + B2) `[0.80, 1.40, 2.25]` | **`10.4`** (`±1.7`)<br>[`6.0–16.2`] | **`8.5`** (`±1.4`)<br>[`4.9–13.1`] |
| **WP-3** (`C=1.30`)<br>*6T→8T→Compact v2 8T SRAM* | `3`/`1` custom bitcell topologies `[0.75, 1.35, 2.25]`; `3`/`1.5` array compiler & macro passes (`39` macros) `[0.45, 0.90, 1.55]` | **`9.1`** (`±1.7`)<br>[`4.7–14.8`] | **`3.6`** (`±0.7`)<br>[`1.9–6.0`] |
| **WP-4** (`C=1.25`)<br>*587 Baked Macros, 32-PC & `ICGx4` Re-Layouts* | `10`/`6` unique P&R templates (incl. Rev-2+8T banks, 32-PC top, physical `ICGx4` hero family) `[0.45, 0.75, 1.25]`; `587`/`587` baked macros `[0.0025, 0.0045, 0.0080]`; `14`/`3` re-layout/CTS/H-tree/DCD/abandoned-to-`ICGx4`/`BUG-18` ECO passes `[0.30, 0.55, 0.95]` | **`23.3`** (`±4.2`)<br>[`12.7–38.1`] | **`11.5`** (`±2.1`)<br>[`6.3–18.8`] |
| **WP-5** (`C=1.25`)<br>*Ctrl Rev-1→2, `56/56` SDF-GLS & 37-App VCD* | `2`/`1` HBM3E controller RTL+PnR gens `[1.20, 2.00, 3.20]`; `6`/`5.0` signoff harnesses (32-PC, `977k/1.18M` 4L GLS, `165k` Rev-2 GLS, `120+48` VCD, `1,828`-replay All-37-App VCD+SDF avg/peak/`di/dt`, `56/56` `ICGx4` partial-mask GLS) `[0.60, 1.10, 1.85]`; `27`/`9` tracked bugs (`BUG-01..18`, `BUG-R2-01..09`) `[0.06, 0.12, 0.22]` | **`18.0`** (`±3.3`)<br>[`9.5–29.3`] | **`11.1`** (`±2.0`)<br>[`5.9–18.0`] |
| **WP-6** (`C=1.20`)<br>*Arch Invention, 5-Hero Lock & BW-Limiter Sim* | `5`/`2.5` system arch specs (incl. Right-Sized 5-Hero `v5.0` + UCIe) `[0.75, 1.30, 2.10]`; `3`/`2.5` full-system sim stacks `[0.90, 1.65, 2.65]`; `3`/`2` closed-loop campaigns (incl. `1,888`-run live Verilator BW-limiter audit) `[0.45, 0.80, 1.30]` | **`17.1`** (`±2.9`)<br>[`9.4–26.8`] | **`11.1`** (`±1.9`)<br>[`6.0–17.4`] |
| **WP-7** (`C=1.15`)<br>*Cross-Layer Sync, Monograph & Dual Outlines* | `9`/`2` cross-layer reversal reviews (35 iters / 9 reversals) `[0.25, 0.50, 0.90]`; `1.35`/`1.2` monograph, Arch+Circuits HTML paper outlines & `WEAKNESSES.md` audit `[2.50, 4.30, 7.20]` | **`12.4`** (`±2.3`)<br>[`6.5–20.5`] | **`7.4`** (`±1.3`)<br>[`4.0–12.0`] |
| **WP-8** (`C=0.85`)<br>*`A7` 5-Pillar Open-Source Signoff* | `6`/`6` signoff pillars (LEC `83.7k` cones, `35`-corner SS STA, PDNSim+`M7` ECO, `1.71M`-FinFET LVS, `167k`-net antenna audit, `blk_tans4b` DFT pilot) `[0.55, 0.95, 1.55]` *(0.85× open-source scope discount)* | **`5.0`** (`±0.9`)<br>[`2.8–7.9`] | **`5.0`** (`±0.9`)<br>[`2.8–7.9`] |
| **TOTAL** | **PERT Expected (`E`), Mode (`M`), Independent `±2σ`, Correlated `O..P`** | **`107.6 pw`** (`4,304 h`)<br>`M=103.3`; `±2σ: 92.8–122.3`<br>`corr: 58.3–174.0 pw` | **`65.9 pw`** (`2,636 h`)<br>`M=63.3`; `±2σ: 57.2–74.5`<br>`corr: 36.0–105.8 pw` |

### B. Primary External Literature Anchor (Two-Axis Complexity OLS on Published Agile/Academic ASIC Tapeouts)

To ground the counterfactual in **independent published data** first—before introducing our more conservative bottom-up model—we construct a **Two-Axis Complexity Index** separating **Horizontal Subsystem Breadth** ($F_{\text{breadth}}$: `0.45` for a single specialized codec IP vs. `1.00–1.50` for multi-core SoCs) from **Vertical Physical/Circuit/Signoff Depth** ($D_{\text{vert}}$: `3.29–3.97` for 7nm sub-Vt, 4-level hierarchy, `124`-cell SPICE rechar, custom 8T SRAM, `56/56` per-lane `ICGx4` SDF-GLS, and `1,828`-replay 37-app VCD+SDF power):
$$I_{\text{comp}} = F_{\text{breadth}} \times \underbrace{\left[F_{\text{node}} \cdot \bigl(1 + 0.20(H - 1)\bigr) \cdot F_{\text{custom}} \cdot F_{\text{verif}}\right]}_{D_{\text{vert}}} \times F_{\text{reuse}} \times F_{\text{scope}}$$

Fitting log-linear OLS ($\ln E = \ln \alpha + \beta \ln I_{\text{comp}}$) to published academic/agile ASIC tapeout efforts (visualized in [fig_empirical_complexity_fit.png](file:///home/matt/compression/design_process_exhibit/figures/fig_empirical_complexity_fit.png)):

| Empirical Fit & Published Data Sources | Fitted Power Law & Goodness of Fit | External OLS Prediction for Our Project (`±1σ` band) | Our Conservative Bottom-Up PERT (`B0` / `B1`) | Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| **Fit A: Physical Design + Signoff (`n = 5`)**<br>*Liew et al. (DAC 2022) Hammer Test-Chip Low (`4 pm`), High (`8 pm`), WaterSerpent (`10 pm`), Eagle (`22 pm`); Wentzlaff/Balkind (HotChips) Piton PD (`24 pm`)* | $E_{\text{PD}}\text{ (pm)} = 12.27 \, I_{\text{comp}}^{0.901}$<br>`R²_log = 0.976`, `RMSE_log = 0.133` | **B0:** `44.9 pw` (`39.3–51.2`)<br>**B1:** `32.0 pw` (`28.0–36.6`) | **B0 (`WP-4+8`):** **`28.4 pw`**<br>**B1 (`WP-4+8`):** **`16.5 pw`** | Bottom-up PERT sits **`37–48%` below** the published agile-PD curve. |
| **Fit A′: Direct-Reported-Only Hammer Sensitivity (`n = 4`, ZERO FTE assumptions)**<br>*Excludes Piton PD; uses only directly published DAC 2022 `4, 8, 10, 22 pm` values* | $E_{\text{PD,dir}}\text{ (pm)} = 11.93 \, I_{\text{comp}}^{0.865}$<br>`R²_log = 0.970`, `RMSE_log = 0.153` | **B0:** `43.9 pw`<br>**B1:** `31.7 pw` | **B0:** `28.4 pw` / **B1:** `16.5 pw` | Agrees to `~2%`, ruling out FTE-conversion bias. |
| **Fit B: Full Pre-Si Hardware (`n = 4`)**<br>*Hammer Small Agile SoC (`14 pm`); Carloni et al. EPOCHS-1 (`28 pm`, Columbia ESP); Piton (`67 pm`); Davidson et al. Celerity (`100 pm`, IEEE Micro)* | $E_{\text{HW}}\text{ (pm)} = 32.76 \, I_{\text{comp}}^{0.982}$<br>`R²_log = 0.989`, `RMSE_log = 0.114` | **B0:** `138.5 pw` (`123.6–155.2`)<br>**B1:** `94.8 pw` (`84.6–106.2`) | **B0 (`WP-2..5+8`):** **`65.9 pw`**<br>**B1 (`WP-2..5+8`):** **`39.8 pw`** | Bottom-up PERT sits **`52–58%` below** full tapeout SoCs, reflecting prototype scope. |
| **Sanity Check: Verification Share**<br>*Wilson Research Group / Siemens EDA (2020/2024 ASIC Functional Verification Study)* | Industry ASIC verification share: **`53–57%`** (`56%` in 2020; `47%` debug share in 2024) | — | Our HW verif/signoff share: **`30.9%`** | Explains why our prototype PERT sits below full commercial tapeout fits. |

*Why We Present Both the External Anchor and Our Conservative Bottom-Up Model:*
1. **External published estimates** provide an independent, non-self-authored primary scale (`138.5 pw` HW-only / `180.2 pw` full-stack B0 → `78.8–102.6×` human-hr, `19.7–25.7×` wall-clock; `94.8 / 120.8 pw` B1 → `54.0–68.8×` human-hr, `12.9–16.5×` wall-clock), with the Hammer-only `n=4` check confirming negligible sensitivity to Piton/Celerity FTE assumptions.
2. **Our bottom-up parametric PERT + Amdahl/Brooks model** (`107.6 pw` B0 / `65.9 pw` B1) is a complementary methodological contribution because published agile-ASIC datasets omit ML/computer-architecture co-design (`WP-1, WP-6, WP-7`) and bundle full commercial tapeout verification (`~56%` vs. our `30.9%`). Showing that an auditable, deliverable-by-deliverable conservative model—discounting hardware `37–52%` below published agile tapeout scaling—still yields `37.5–61.2×` human-hour leverage and `9.9–16.9×` wall-clock compression guards against both self-anchoring bias and scope inflation.

### C. Model 3 Calendar & Comparable-Denominator Speedup Equations

1. **External-Literature-Anchored Primary Estimates (using Fit B HW / Fit A PD + Model 3 Calendar `N=5.5, η=0.76`):**
   - **External Full-HW-Anchored Full Stack (`Fit B` HW + PERT non-HW `WP-1,6,7`):** **B0** = `180.2 pw` (`50.8 wks`) → **`102.6×`** human-hr, **`25.7×`** wall-clock, **`21.2×`** active-hr; **B1 linear** = `120.8 pw` (`32.6 wks`) → **`68.8×`** human-hr, **`16.5×`** wall-clock, **`14.2×`** active-hr.
   - **External HW-Only Strict Scope Lower Bound (`Fit B` `WP-2..5+8` only vs. full-project observed hours):** **B0** = `138.5 pw` (`38.9 wks`) → **`78.8×`** human-hr, **`19.7×`** wall-clock, **`16.3×`** active-hr; **B1 linear** = `94.8 pw` (`25.6 wks`) → **`54.0×`** human-hr, **`12.9×`** wall-clock, **`11.2×`** active-hr.
   - **External Hammer PD-Anchored Full Stack (`Fit A` PD + PERT remaining WPs):** **B0** = `124.1 pw` (`37.4 wks`) → **`70.6×`** human-hr, **`18.9×`** wall-clock, **`14.6×`** active-hr; **B1 linear** = `81.3 pw` (`23.2 wks`) → **`46.3×`** human-hr, **`11.7×`** wall-clock, **`9.6×`** active-hr.
2. **Conservative Bottom-Up PERT — Same-Scope Path-Matched (`B0` — PERT `107.6 pw` [`±2σ: 92.8–122.3`; corr `58.3–174.0`]; `T_serial = 8.5/12.0/17.0 wks` → `T_cal = 18.7 / 33.4 / 56.2 wks`):**
   - **Human-Hour Multiplier** (`4,304 h ÷ 70.27 h`): **`61.2×`** (`52.8–69.6×` indep 95%; `33.2–99.0×` corr `O..P`; joint CF×Obs across `47.69–93.80 h`: **`24.9×–145.9×`**).
   - **Wall-Clock vs. Team** (`233.9 d ÷ 13.84 d`): **`16.9×`** (`9.4–28.4×`).
   - **Total Active-Hour Ratio** (`4,304 h ÷ 339.65 h`): **`12.7×`** (`6.9–20.5×` corr; joint across `200.48–431.99 h`: **`5.4×–34.7×`**).
3. **Conservative Bottom-Up PERT — Same-Scope Oracle-Spec Linear Floor (`B1` — PERT `65.9 pw` [`±2σ: 57.2–74.5`; corr `36.0–105.8`]; `T_serial = 4.0/5.8/8.5 wks` → `T_cal = 10.7 / 19.5 / 33.0 wks`, zero detours):**
   - **Human-Hour Multiplier** (`2,636 h ÷ 70.27 h`): **`37.5×`** (`32.6–42.4×` indep 95%; `20.5–60.2×` corr `O..P`; joint: **`15.4×–88.7×`**).
   - **Wall-Clock vs. Team** (`136.4 d ÷ 13.84 d`): **`9.9×`** (`5.4–16.7×`).
   - **Total Active-Hour Ratio** (`2,636 h ÷ 339.65 h`): **`7.8×`** (`4.2–12.5×` corr; joint: **`3.3×–21.1×`**).
4. **Asymmetric Reduced-Scope Context (`B2a/B2b` No-Variation `0.70 V` only: `63 / 41 pw`; `B3` Single-Point `NC-1` academic prototype: `26 pw` / `8–10 wks`, in [counterfactual_effort_model.json](file:///home/matt/compression/design_process_exhibit/data/counterfactual_effort_model.json)):** Provided strictly for scope sensitivity—not same-spec speedups—showing that even stripping down to a single-point `0.70 V` stock-cell prototype takes far more calendar and human time than our entire right-sized, variation-closed, per-lane-gated stack.
5. **Commercial Foundry Tapeout Context (`B4`, `~110–250+ pw` / `9–18 months`):** Scope-mismatched vs. our open-source prototype (excludes qualified foundry PDK/golden tools, chip-wide antenna diode repair, chip-wide DFT/ATPG, CPU-corpus weight baking across all codecs, EM/dynamic-IR/SI/CMP-fill/ESD, and silicon bring-up); **never** used as a speedup numerator.
