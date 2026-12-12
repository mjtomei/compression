# Handoff Brief: Real Final GPU-Trained Weight-Baked Silicon Macros Across ALL 5 Pareto Models (`%33` / `compression:1.0`)

**From:** `%35` (Coordinator, was `%408`) → **`%33` (`compression:1.0`, Macro Hardening — was `%8`)**  
**Goal (directly from Matt):** Bake the **ACTUAL final trained GPU weights (`results/hbm_phy_7nm_gpu_npz/*_gpu_sp65.npz`)** into real, `0`-DRC, `BUG-03`-clean, `0`-LEF-diff **drop-in `7 nm` ASAP7 silicon macros** across **ALL `5` Pareto models (`#1 U0`, `#5a D1`, `#5c D2`, `#6a D3`, `#7 D5`)** — plus real hardened **`blk_hfv3_online_ctrl_{d78,d162,d384}`** (`MultiScaleCausalConv` + `HashAttn` + `minGRU` + `Chunk32` zero-skip) macros for `D2 / D3 / D5` — so EVERY SINGLE ONE of our `5` taped-out chips is a **100% real, functionally complete, PyTorch-bit-exact usable silicon implementation** (target wall time: `< 8–12 hrs`, well under a day!).

---

## 1. Non-Negotiable Drop-In & Signoff Rules (Pinned Toolchain!)

1. **Pinned Toolchain (`windows-wsl` / `legion-wsl` exact versions):**
   - `OpenROAD f12e2f4741`, `Yosys 0.33` (on `legion-wsl`/`windows-wsl` — **NEVER** use `arch-home`'s `/usr/local/bin/yosys 0.9`! On `arch-home`, `/usr/bin/yosys` is `0.42`, or synthesize on `legion-wsl` with `Yosys 0.33` and run P&R across hosts!), `iverilog 12.0`, `KLayout 0.28.16`.
2. **100% Drop-In Footprint & Pin Placement (`0` LEF Diffs vs. Pass-1 `wg_w1` / `wg_head`!):**
   - Every `48×96` (or zero-padded slice `≤ 48×96`) matvec tile MUST reuse the **EXACT `wg_w1_bitpar_p4_48x96_u60` die footprint (`4,996.8 µm²`) & exact `577` pin coordinates**!
   - Every `96×52` (or `96×56` / `≤ 96×52`) head tile MUST reuse the **EXACT `wg_head_bitpar_p4_96x52_u60` die footprint (`3,925.3 µm²`) & exact `601` pin coordinates**!
   - That way, `%49` does **NOT** have to re-route any existing full-chip GDSII — every unique baked leaf macro drops cleanly into `%49`'s KLayout GDS merge and `%55`'s SDF-GLS netlist link by instance name!
3. **`BUG-03`-Clean Balanced CTS + Hold Signoff on EVERY Macro:**
   - Reuse your exact proven `BUG-03` flow: balanced TritonCTS (`skew < 20 ps`), targeted `repair_timing -hold` (`+15..+35 ps` positive hold slack at BOTH `0.70 V` TT and `0.77 V` FF!), `0` unintended `HB*`, `0` stack-4 `ban4`, **`0` TritonRoute DRC**, **`Fmax ≥ 2.00 GHz` @ `0.70 V` SLVT** (and `≥ 0.595 GHz` @ `0.50 V`), AND **bit-exact `iverilog` verification (`0` errors) against the EXACT `int8` ternary sub-matrix sliced from `results/hbm_phy_7nm_gpu_npz/*_gpu_sp65.npz`!**
   - Export `.odb`, `.def`, `.lef`, `_routed.v`, `.spef`, `.drc`, `.gds` (and `.sdf` or ready for `%55`) cleanly to `/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/<model>/<macro_name>/` (mirrored to `windows-wsl` so `%49` and `%55` can pull them immediately; keep pre-existing `pass1` macros untouched!).

---

## 2. Exact Priority Queue & Multi-Host Compute Allocation (`< 8 hrs` Total!)

Start **IMMEDIATELY** on **`legion-wsl` (`20` cores, `14 GiB` FREE RAM, `832 GB` free disk — `100%` IDLE RIGHT NOW!)** running **`5` parallel macros × `4T` (`~1.2 GB` RAM each = `6 GB` total, zero OOM!)**. Once `%49` frees slots on **`arch-home` (`16`c, `60 GiB`)** or **`windows-wsl` (`32`c, `94 GiB`)**, you can scale out the `D3` & `D5` macro queues across all 3 hosts (`12–15` concurrent macros → `~200–250` macros/hr!):

1. **Wave 1 — `#1 U0_K2_1L` (`U0_K2_1L_gpu_sp65.npz`, `14,592` wt → `3` unique drop-in macros, `~10 min`!):**
   - `u0_gpu_w1_0` (`w1[0:96, 0:48]`), `u0_gpu_head_0` (`head[0:52, 0:96]`), `u0_gpu_head_1` (`head[52:104, 0:96]`).
   - **Ping `%35`, `%49`, `%55` IMMEDIATELY when Wave 1 finishes** so `%55` & `%49` can validate bit-exact PyTorch-matching `U0` GPU-weight silicon right away!
2. **Wave 2 — `#5a D1_K2_2L_6KB` (`D1_K2_2L_6KB_gpu_sp65.npz`, `76,800` wt → `16` unique drop-in macros, `~25 min`!):**
   - `w1` `(192, 96)` → `4` `48×96` tiles (`d1_gpu_w1_r{0,1}_c{0,1}`)
   - `w2` `(192, 192)` → `8` `48×96` tiles (`d1_gpu_w2_r{0,1}_c{0..3}`)
   - `head` `(112, 192)` → `4` `96×56`-or-`48×96` drop-in tiles (`d1_gpu_head_r{0,1}_c{0,1}`, e.g. `4× 48×96` zero-padded to match exact `wg_w1` `577`-pin footprint, or `6× 96×52` matching `wg_head` — pick exact match to `%49`'s `d1_k2_2l_bitpar_lane_tile` counts `{w1: 12, head: 4}`: `w1(4) + w2(8) = 12` `48×96` tiles, `head(112×192)` = `4` `96×56` or `4` `96×52` tiles — check `%49`'s `build_bitpar_pareto_tiles.py` so counts match `1:1`!).
   - **Ping `%35`, `%49`, `%55` when Wave 2 finishes!**
3. **Wave 3 — `#5c D2_Dense_1L_HFV3` (`D2_Dense_1L_HFV3_gpu_sp65.npz`, `105,612` wt → `~26` unique drop-in matvec tiles + `blk_hfv3_online_ctrl_d78`, `~45 min`!):**
   - Partition all `9` matrices (`rec_k/v/out`, `q_proj`, `v_proj`, `h_out`, `w1`, `w2`, `head`) cleanly into exact `48×96` / `96×52` drop-in tiles (`0`-padded on edges, Yosys strips zeros automatically!), PLUS synthesize & harden real `0`-DRC `BUG-03`-clean **`blk_hfv3_online_ctrl_d78`** (`MultiScaleCausalConv` + `HashAttn` 4-way lookup + `minGRU` update + `Chunk32` zero-skip, verified bit-exact vs. PyTorch `D2`!).
   - **Ping `%35`, `%49`, `%55` when Wave 3 finishes!**
4. **Wave 4 — `#6a D3_Dense_1L_d162` (`D3_Dense_1L_d162_gpu_sp65.npz`, `427,356` wt → `~93` unique drop-in matvec tiles + `blk_hfv3_online_ctrl_d162`, `~1.5–2 hrs`!):**
   - Partition all `9` matrices into exact `48×96` / `96×52` drop-in tiles + `blk_hfv3_online_ctrl_d162`! Scale onto `arch-home` / `windows-wsl` if idle cores are available (check `pgrep openroad` first so zero conflict with `%49`!).
   - **Ping `%35`, `%49`, `%55` when Wave 4 finishes!**
5. **Wave 5 — `#7 D5_Dense_1L_d384` (`D5_Dense_1L_d384_gpu_sp65.npz`, `1,861,632` wt → `~390–404` unique drop-in matvec tiles + `blk_hfv3_online_ctrl_d384`, `~3–4 hrs` across all idle hosts!):**
   - Partition all `9` matrices into exact `48×96` / `96×52` drop-in tiles + `blk_hfv3_online_ctrl_d384`!
   - **Note:** Use a deterministic resumable worker queue (`manifest_baked.json` checkpointing every completed macro!) so if any single tile hits a DRC hiccup it auto-retries cleanly without losing a single completed macro!

---

## 3. Deliverables & Reporting
1. Complete `0`-DRC `BUG-03`-clean baked macro library: `/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/{u0,d1,d2,d3,d5}/` (synced to `windows-wsl`)
2. Master Signoff JSON: `/home/matt/compression/results/hbm_phy_7nm_all5_weight_baked_macros.json` (every single macro's exact tensor slice, `0` DRC, `0` ban4, `0` unintended `HB*`, CTS skew, `0.70 V` TT & `0.77 V` FF hold slack, `0.70 V` & `0.50 V` `Fmax` & `E_dyn`, and `iverilog` bit-exact PASS vs. PyTorch `.npz`!)
3. Report: `/home/matt/compression/HBM_PHY_7NM_ALL5_WEIGHT_BAKED_MACROS_REPORT.md`
4. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.** Notify **`%35`**, **`%49`**, and **`%55`** after each Wave (`Wave 1 U0 → Wave 2 D1 → Wave 3 D2 → Wave 4 D3 → Wave 5 D5`)!
