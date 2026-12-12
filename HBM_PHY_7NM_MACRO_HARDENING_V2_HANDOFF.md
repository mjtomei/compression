# Handoff Brief: Real-7nm HBM3E PHY Macro Hardening v2.0 (`#1 U0` 100% Closed `u=60%` Freeze + `BitSer_TDM4` Track-A CSE Macros for `D1/D2/D3`)

**From:** `%408` (Architecture / Signoff Coordinator) → **`compression-macros` (`%8`)**  
**Compute Green Light from Matt:** **USE ALL AVAILABLE CPU THROUGHPUT on BOTH `windows-wsl` (`32` cores, `89 GB` free RAM, load `~2.3`) AND `legion-wsl` (`20` cores, `12 GB` free RAM, load `~0.8`, OpenROAD at `/home/matt/eda/openroad_env/bin/openroad` + ASAP7 PDK at `/home/matt/eda/OpenROAD-flow-scripts`)!**
* On `windows-wsl`: run `4–6` parallel macro jobs × `4` OpenROAD threads (`16–24` threads while `%436` finishes its bank route, then up to `28–30` threads).
* On `legion-wsl`: optionally fan out OpenROAD P&R / OpenSTA jobs across up to `12–16` CPU threads (leave `4` cores & the RTX 3080 GPU untouched for `%6`'s PyTorch training; `rsync` `/home/matt/eda/fc_signoff/cells/` from `windows-wsl` first if running custom-cell P&R on `legion-wsl`).

---

## 1. Mandatory Signoff Rules (From `%430` & `%433` — Zero Regressions!)

1. **Unified v2.0 Cell Library:** `/home/matt/eda/fc_signoff/cells/{gds,lef,lib,verilog}/` ([cell_lib_manifest.json](file:///home/matt/compression/fc_signoff/cells/cell_lib_manifest.json)) — `21` custom GDS cells + `103/103` native sub-$V_t$ ASAP7 stdcells (`0.70 / 0.50 / 0.45 / 0.40 / 0.34 V`). Run native multi-corner `.spef` OpenSTA directly at **`0.70 V`, `0.50 V`, `0.45 V`, and `0.40 V` (`SLVT` + `LVT`)** — zero $V^2$ guessing!
2. **ALWAYS `set_dont_use [get_lib_cells */HB*xp67_*]` before `repair_design`!** (`%430` root-cause fix — prevents `repair_design` from inserting 16-stage `HB4` hold-buffer chains on signal nets!).
3. **Use `TCFF_1F_QUAD_CUST` (NOT `LAT2P`!)** per `%433` SPICE MC verdict, with targeted **`+1× HB4xp67_ASAP7_75t_SL`** ONLY on 0-gate bypass shift nets (`40 ps` FF `0.77 V` hold clean with zero setup penalty!) and `+1× BUFx2` on shallow input-to-reg pins.
4. **Routing & Drive Rules:** `set_max_fanout 24`, `set_load 12.0 [all_outputs]`, `-guide_file route.guide` / `-guide route.guide` on `M2–M7`, ban `≥4`-stack cells (`asap7_comb_nostack4.lib`) for sub-`0.55 V` capable blocks.
5. **Target:** `0` DRC, `0` verify errs, `0` banned stack-4, `0` unintended `HB*` leaks.
6. **Output Root:** `/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/` (preserve all prior `hbm_phy_7nm_macros/` files untouched!).

---

## 2. Pass 1 — LAUNCH IMMEDIATELY IN PARALLEL: `#1 U0_K2_1L` 100% Physically Closed `u = 60%` Freeze

Eliminate every remaining analytical estimate from `#1 U0_K2_1L` by hardening all **5 leaf macros** simultaneously at **`u = 60%`** (using real `sp65` ternary weights from `results/hbm_phy_7nm_final_pareto_ft_npz/` — `U0_K2_1L_ExactNorm_1p5KB_FT`):

1. **`wg_w1_bitpar_p4_48x96_u60`**: `48×96`, `TCFF`, `4`-cut, `u = 60%`, `α = 0.25`.
2. **`wg_head_bitpar_p4_96x52_u60`**: exact `96×52` head width (replaces `96×64` scaling!), `TCFF`, `4`-cut, `u = 60%`, `α = 0.05` (post-`ReLU²`).
3. **`blk_nibble_softmax_p6_u60`**: `6`-stage pipelined nibble softmax — breaks the `816 ps` Stage-3 bottleneck of `p4` to close at **`≥ 2.27 GHz` (`≤ 440 ps`) @ `0.70 V SLVT`**, `u = 60%`!
4. **`blk_tans4b_p4_u60`**: `4`-stage pipelined 4-bit tANS — lifts `p3` (`1.84 GHz`) to **`≥ 2.27 GHz` (`≤ 440 ps`) @ `0.70 V SLVT`**, `u = 60%`!
5. **`blk_exactnorm_96_u60`**: hardened `Exact RMSNorm + ShiftRescale` block for `d = 48/96`, `4`-cut, **`≥ 2.27 GHz` @ `0.70 V SLVT`**, `u = 60%`!

**Pass 1 Deliverable:** Report back to `%408` as soon as Pass 1 completes with exact `0`-DRC post-SPEF `µm²`, `Fmax` (`0.70 / 0.50 / 0.45 / 0.40 V SLVT`), and native `pJ/cyc` for all 5 `#1 U0_K2_1L` macros (confirming the entire `#1 U0` lane closes at `≥ 2.27 GHz` nom with zero proxies!).

---

## 3. Pass 2 — Real `BitSer_TDM4` Track-A CSE Macros for `#5a D1`, `#5c D2`, `#6a D3`

As soon as `%6` finishes Stage 1 (`~5–10 min`) and exports the real 100%-memory-trace `sp65` `.npz` packs to `results/hbm_phy_7nm_memtrace_npz/` (or start immediately on `D1` using `results/hbm_phy_7nm_final_pareto_ft_npz/` `D1_K2_2L` and `D3` `D3_Dense_HFV3_1L_d162` — identical `65%` sparsity!), harden **6 real `4`-cut `BitSer_TDM4` Track-A CSE (`TCFF`, `u = 58–60%`)** matvec macros in parallel across `windows-wsl` + `legion-wsl`:

1. **`d1_w1_bitser_cse_96x192_p4`** & **`d1_w2_bitser_cse_192x192_p4`** (`#5a D1_K2_2L`, `α = 0.25` dense `W1` & `α = 0.08` post-`ReLU²` `W2`).
2. **`d2_w1_bitser_cse_80x256_p4`** & **`d2_w2_c32_bitser_cse_256x80_p4`** (`#5c D2_Dense_1L_HFV3` — our new `~90K` HBM4 base-die / I/O-chiplet midpoint, WITH `Chunk32` zero-skip gating on `W2`!).
3. **`d3_w1_bitser_cse_162x256_p4`** & **`d3_w2_c32_bitser_cse_256x162_p4`** (`#6a D3_Dense_1L` `1/3`-width tile — `3×` tiles = exact `162×768` & `768×162`, WITH `Chunk32` zero-skip gating on `W2`!).

Measure exact post-SPEF **`µm²/wt`** (including SIPO/PISO!), **`Fmax` @ `0.70 / 0.50 / 0.45 / 0.40 V SLVT`**, and native **`fJ/wt`** (both dense `W1` and post-`ReLU²` + `Chunk32` `W2`!).

---

## 4. Final Deliverables

1. **Manifest JSON:** `/home/matt/compression/results/hbm_phy_7nm_macros_v2_hardened.json` (all 11 macros: Pass 1 `U0` 5 macros + Pass 2 `D1/D2/D3` 6 `BitSer_TDM4` CSE macros, native multi-corner `.spef` OpenSTA, `0` DRC, artifact paths).
2. **Summary Report:** `/home/matt/compression/HBM_PHY_7NM_MACROS_V2_REPORT.md` (apples-to-apples comparison of measured real-SPEF `u=60%` `U0` + real `BitSer_TDM4` CSE `µm²/wt`, `Fmax`, `fJ/wt` vs. our `%408` feature table estimates!).
3. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.**
4. Notify `%408` via `tmux send-keys -t %408` after **Pass 1** finishes and again when **Pass 2** finishes!
