# Rev-3 Circuit Gate S9 — BIST `FT_BootClamp` Signoff Closure Report

**Verdict:** **PASS (3/3 S9 GATES CLOSED IN REAL BSIM4 SPICE + 0-DRC SILICON)** — Executed 100% on `legion-wsl` (**0% `windows-wsl` load**), fully compliant with [REV3_SIGNOFF_SPEC.json](file:///home/matt/compression/REV3_SIGNOFF_SPEC.json).

**Machine-Readable Deliverables:**
- Gate S9 Summary JSON: [rev3_s9_bootclamp_signoff.json](file:///home/matt/compression/results/rev3_s9_bootclamp_signoff.json)
- Updated BSIM4 Escape Proof (`+80 ps` replacing `+65 ps`): [b2_bootclamp_bist_spice_fault_proof.json](file:///home/matt/compression/results/b2_bootclamp_bist_spice_fault_proof.json)
- True Independent Per-Supply Clamp Maps (`070v`, `055v`, `050v`): [b2_bist_sampled_chip_clamps.json](file:///home/matt/compression/results/b2_bist_sampled_chip_clamps.json)
- Hardened Anti-Aliased BootClamp Macro (LEF/Verilog/SPICE): [fc_signoff/mc/bootclamp_rev3_antialias/](file:///home/matt/compression/fc_signoff/mc/bootclamp_rev3_antialias)

## 1. S9-(1): Locked `+80.0 ps @ 0.50V` BSIM4 `ngspice` Zero-Escape Proof (Replaces Old `+65 ps` 1-Escape Run)

| Operating Point (`0.50V`, `55°C`, `-5 mV` PSM Droop) | `T_clk` / `T_bist` | Guardband | Crude `N=2,000` | Tail-IS `N=2,000` | **Total Escapes** | `95%` Escape UB (`σ` LB) |
|---|---|---:|---:|---:|---:|---:|
| **Direct `+65 ps` Replacement** (`T_clk = 866 ps`) | `866 / 786 ps` | **`+80.0 ps`** (`9.24%`) | `6/2000` cl · **`0` esc** | `1,244/2000` cl · **`0` esc** | **`0 / 4,000`** | `< 1.20e-06` (`>4.716σ`) |
| **Locked Global-Safe Option 1** (`T_clk_gs = 1,050 ps`) | `1,050 / 970 ps` | **`+80.0 ps`** (`7.62%`) | `0/2000` cl · **`0` esc** | `807/2000` cl · **`0` esc** | **`0 / 4,000`** | `< 1.22e-08` (`>5.578σ`) |
| **Combined Rev-3 S9 `0.50V +80 ps` Total** | — | **`+80.0 ps`** | **`0 / 4,000` esc** | **`0 / 4,000` esc** | **`0 / 8,000`** | **PASS (`max_escapes = 0`)** |

## 2. S9-(2): True Independent Per-Supply Clamp Maps (`070v`, `055v`, `050v` — Zero Reused `0.55V` Maps!)

| Supply | `T_clk_gs` (`Fmax`) | BIST GB | Independent BSIM4 Rows (`Fresh + v3.1`) | **Escapes** | `D5` Typ-10 Max | `U0` `P99.95` avg / wl | `D5` `P99.95` avg / wl | `D5` `P99.99` avg | `D5` `P99.95` SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`070v`** (`0.70V`) | `274 ps` (`3.65 GHz`) | `+20 ps` | `4,608 + 3,072 = 7,680` | **`0`** | `0.00%` | `2.08% / 8.33%` | `3.38% / 5.73%` | `9.12%` | `394adb6e051f2c27` |
| **`055v`** (`0.55V`) | `612 ps` (`1.63 GHz`) | `+35 ps` | `4,608 + 3,072 = 7,680` | **`0`** | `1.04%` | `3.12% / 11.46%` | `3.91% / 7.81%` | `14.06%` | `4cc39bed5cb872d6` |
| **`050v`** (`0.50V`) | `1050 ps` (`0.95 GHz`) | `+80 ps` | `4,608 + 3,072 = 7,680` | **`0`** | `0.00%` | `1.04% / 8.33%` | `2.60% / 4.95%` | `10.94%` | `563c51b39614f456` |

> **Pairwise Distinctness Proof:** All 5 codecs (`U0, D1, D2, D3, D5`) have strictly distinct SHA-256 bitmaps across `070v != 055v != 050v` (zero reused `0.55V` maps!), exposed cleanly under top-level `per_supply_clamp_maps["070v" | "055v" | "050v"]` in [b2_bist_sampled_chip_clamps.json](file:///home/matt/compression/results/b2_bist_sampled_chip_clamps.json).

## 3. S9-(3): Hardened Aliasing-Fix `OR2x2_ASAP7_75t_SL` BootClamp Macro (`u0_gpu_w1_r0_c0_bootclamp`)

- **Drop-In Pin Interface (Zero Extra Pins for `%49`):** Uses unused BIST opcode `{bist_cap_ref, bist_cmp} = 2'b11` (Phase C) to gate sticky non-zero activity (`u_bist_nz_ff_0..95`) into explicit hardened `96× OR2x2_ASAP7_75t_SL` (`u_bist_antialias_or_0..95`).
- **Physical Closure (`legion-wsl`):** **`71.82 × 71.82 µm` (`5158.1 µm²` — `0.0 µm²` die growth!)**, stdcell `3444.8 µm²`, **`0` TritonRoute DRC**, **`0/0` pre/post `iverilog` errs** (including live Test 5a healthy Phase-C `0` false clamps & Test 5b catastrophic `> 2×T_clk` dead-row `0 == 0` catch via `u_bist_antialias_or_5`!).
- **`REV3_SIGNOFF_SPEC.json` Invariant Audit:** **`0` `HB[0-9]+xp` cells** (down from `122` in Rev-2!), **`0` `DFFASRHQN`**, **`0` banned `>=4`-stack cells**, 100% SLVT VT-consistent, **`96/96` `OR2x2_ASAP7_75t_SL`** verified in `_routed.v`, `.def`, `.spef` (`C_wire = 0.2831 fF`), and merged **`22.19 MB` KLayout `.gds`** (`80` polygon shapes in `OR2x2_ASAP7_75t_SL`, `0` `HB*` cells in GDS!).
- **3-Corner Propagated OpenSTA:** `0.70V TT` **`2.1356 GHz`** (mission datapath `c1→c4` **`2.7611 GHz`**, hold `+20.12 ps`), `0.77V 0C FF` hold **`+13.46 ps`**, `0.50V TT` **`1.2655 GHz`** (hold `+11.02 ps`).
- **BSIM4 `ngspice` A/B Anti-Aliasing Proof (`u0_gpu_w1_r0_c0_bootclamp_antialias_or2.sp`):** On a catastrophic `> 2×T_clk` dead row at `P99.95` global corner (`0.55V` & `0.50V`), `without_or2_fix` **ESCAPES** (`0 == 0` aliasing), whereas `with_hardened_or2_fix` **CATCHES & PERMANENTLY CLAMPS** across ALL 3 rails (`070v`, `055v`, `050v`) with `0` nominal false clamps!
