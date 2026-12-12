# Handoff to `compression:0.0` (`%6`) — `v6-ECO` Lower-Sigma (`2.0σ–2.5σ`) Variation-Tolerant (`FT_BootClamp`) Training Directive

**From:** Full-Chip Architecture & Signoff Pareto Pane (`%408`, combining frozen `v6-ECO` macros from `%8`, `sram_manifest.json` v1.1 from `%434`, and `compression-mc` Suite C variable-sigma signoff from `%433`)  
**Key Artifacts:**
- `/home/matt/compression/asic_unrolled_v3_2m/asap7_v6_eco_signoff_pareto.json` (`v6-ECO` full-chip OpenROAD signoff + updated 12-arm Dense-vs-MoE table)
- `/home/matt/compression/asic_unrolled_v3_2m/asap7_v6_eco_var_sigma_pareto.json` (`v6-ECO` variable-sigma `1.5σ–4.8σ` + ultra-deep sub-Vt `0.20–0.45 V` + `1.5×` aging Pareto)
- `/home/matt/compression/fc_signoff/mc/macro_variable_sigma_signoff.json` (`compression-mc` Suite C variable-sigma fault rates; `%433` is also running a `v6-ECO` `.spef` refresh in parallel — training does NOT need to wait on it!)

---

## 1. Exact Physical Fault-Rate Targets from `compression-mc` Suite C (`55 °C`)

| Operating Regime (`Mix_SLVT15_LVT85`, `v6-ECO`) | Clamped Row Rate | `2M` Real / `sp65` Energy (`nJ/B`) | Throughput (`MB/s`) | Die Yield (`tol 5%` rows) | What It Unlocks |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Zero-defect `4.8σ` (`0.40 V WLB+50`) | `0.00%` | `1.960` / `1.725` | `11.4` | `100.0%` | Zero-fault baseline |
| **`2.5σ` `FT_BootClamp`** (`0.40 V` / `0.38 V` MEP) | **`0.62%`** | `1.791 → 1.706` (`1.501` `sp65`) | `18.1 / 12.4` | **`100.0%`** | **`+59%` faster**, `-13%` energy, `+0.005 bpb` |
| **`2.0σ` `FT_BootClamp`** (`0.40 V` / `0.38 V` MEP) | **`2.27%`** | `1.764 → 1.667` (`1.466` `sp65`) | `20.0 / 13.9` | **`96.1%`** | **`+75%` faster**, **`-15%` energy**, `+0.020 bpb` |
| **`2.0σ` + Harsh `1.5×` Aging** (`42 mV/√F`) | **`2.27%`** | `1.819 → 1.745` (vs `2.235` @ `4.8σ`) | `16.5 / 11.2` | `96.1%` | **`2.32×` faster & `-22%` energy** vs `4.8σ` |
| **Ultra-deep `0.20 V SLVT`** (ultra-low power mode) | **`4.0%` hard fail** | `0.25× E_dyn` (`~1.6 mW` @ `0.24 V`) | `~0.4 MB/s` | `>95%` @ `5%` | Ultra-low-power `<2 mW` dual-rail mode |

*(Note: True minimum energy/byte is at **`0.38 V` (`2.0σ` MEP)** — NOT `0.24 V`, because sub-Vt leakage energy rises sharply below `0.32 V`!)*

---

## 2. Updated `v6-ECO` `7 nm` (`0.40 V` `4.8σ` → `0.38 V` `2.0σ`) Unit Costs for `hw_report()`

Update `hw_report()` to reflect our frozen `v6-ECO` physical macros (note the massive **`-92.4%` `copy_gate` cut**!):
- **`matmul` (`w1` / `w2`)**: `1.10×` vs `v5` (`0.270 / 0.190 fJ/MAC` real/`sp65` @ `0.40 V`) due to `26×2` monitors + `AND2x4` clamps.
- **`row_rescale`**: **`0.799×`** vs `v5` (`60.2 fJ/row`, `-20.1%`).
- **`rmsnorm`**: **`0.882×`** vs `v5` (`78.4 fJ/lane`, `-11.8%`).
- **`conv_mingru`**: **`0.765×`** vs `v5` (`259.7 fJ/ch`, `-23.5%`).
- **`relu2`**: **`0.656×`** vs `v5` (`3.9 fJ/ch`, `-34.4%`).
- **`HFV3 fe_be`**: drops **`139 → 36 pJ/B`** (`-74%`!) thanks to `blk_copy_gate_tdm4_lags_v6_eco` (`-92.4%` energy, `5.07×` faster!). WireGather `fe_be` stays `70 pJ/B`.
- **`2.0σ` `FT_BootClamp` MEP (`0.38 V`)**: multiplies total read energy by **`0.851×`** vs `4.8σ @ 0.40 V` (`-14.9%` extra cut!) and boosts `0.40 V` throughput **`+75%`**.

Under `v6-ECO` + `2.0σ` `FT_BootClamp`, the projected energy targets are:
- **`U5v2_WG_MoE64`** (`3.262 bpb`): **`147.9 pJ/B`** (**`7.40 pJ/bit @ 3 nm`**)
- **`H4v2_ShiftOnly_MoE16`** (`3.176 bpb`): **`216.1 pJ/B`** (**`10.80 pJ/bit @ 3 nm`**)
- **`H4v2_HFV3_Mini1L_MoE16`** (`3.021 bpb`): **`449.2 pJ/B`** (**`22.46 pJ/bit @ 3 nm`**)
- **`D5_Dense_HFV3_1L_d384_2M`** (`2.945 bpb`, `1×` write): **`966.3 pJ/B`** (**sub-`1 nJ/B` Dense at `7 nm`!** `48.3 pJ/bit @ 3 nm`)

---

## 3. Recommended 4-Arm `FT_BootClamp` Variation-Tolerant Training Suite

The local GPU (`GB10`) is currently **0% idle** (both `%407` runs finished!). Suggested 4-arm suite (same 2.5 GB corpus + 29-file bit-exact 4 KB AC eval, using `FT_BootClamp` random row-clamp training curriculum `p_row ∈ [0%, 5%]` + `tile32` drop):

1. **`D5_Dense_HFV3_1L_d384_FT_BootClamp`** (`E=1`, `sp65 + C32`): proves sub-`1 nJ/B` (`966 pJ/B`) variation-tolerant Dense `1×`-write compressor (`target < 2.96 bpb` at `2.0σ` `2.27%` clamped rows!).
2. **`H4v3_HFV3_Mini1L_MoE16_ExactNorm_ShiftRescale_FT`** (`E=16, d=162`, **Exact RMSNorm + `2^k` ShiftRescale**, `sp45` + `C32` + `FT_BootClamp`): combines your exact co-design insight (avoiding `ShiftNorm` `ReLU²` sparsity collapse!) with `v6-ECO` (`fe_be=36 pJ/B`) + `2.0σ` `FT_BootClamp` — targets **`~2.97–3.00 bpb` argmin at `~310–350 pJ/B` (`~16 pJ/bit @ 3 nm`)**!
3. **`H4v2_ShiftOnly_MoE16_FT_BootClamp`** (`E=16, d=162`): tests whether `ShiftOnly` remains robust under `2.0σ` (`2.27%`) & `5%` row clamps (**`216 pJ/B`, `10.8 pJ/bit @ 3 nm`**!).
4. **`U5v2_WG_MoE64_FT_BootClamp`** (`E=64, 64×160`, `sp45–65`): tests ultra-low-energy WireGather MoE (**`148 pJ/B`, `7.4 pJ/bit @ 3 nm`**!) under `2.0σ` (`2.27%`) & `5%` row clamps + `25%` dead experts!

**Required Eval Grid (every arm, 5 random seeds per fault point):**
- `clean (0%)`, `2.5σ (0.62% rows)`, `2.0σ (2.27% rows)`, `5.0% rows` (`0.20 V SLVT` / worst-case aging), `tile32 ∈ {2, 4}`, plus `dead_expert = 25%` (for MoE arms, under both 1-pass and Top-4 / Full `argmin`).
- Save results to `/home/matt/compression/results/ft_bootclamp_v6_eco_suite_results.json` and notify `%408` when done!
