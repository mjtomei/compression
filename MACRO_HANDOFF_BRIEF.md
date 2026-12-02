# Handoff Brief: Heterogeneous CSE + P&R-Aware Ternary Macro Compiler (`SKY130` & `ASAP7`)

*(Handed off from window 0 so macro/synthesis/P&R/SPICE work runs in parallel on CPU while window 0 runs GPU training!)*

## Critical Resource & Communication Rules
1. **Communication:** Matt is reading on **glasses** — keep replies concise, scannable, and clickable (`file://` links).
2. **Do NOT use GPUs** on local GB10 or `windows-wsl` (RTX 3080 Ti) — window 0 is actively training models on both GPUs! All EDA/synthesis/OpenROAD/ngspice/CSE work is **CPU-only**.
3. **Local GB10 RAM safety:** Keep `MemAvailable >= 12 GiB` (`< 90%`). Wrap heavy local CPU builds in `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`.
4. **Remote build host (Ryzen 9 5950X 32 threads, `93 GiB` RAM):**
   - Already has `Yosys 0.33 + ABC` and `ngspice 42` installed!
   - **SSH rule:** NEVER put single quotes inside Windows `cmd.exe` SSH commands. Always run bash via stdin:
     `ssh -o BatchMode=yes -o RemoteCommand=none -o RequestTTY=no windows-wsl "wsl -d Ubuntu-24.04 -- bash -s" <<'EOF' ... EOF`
   - Stream files via: `tar -cf - <files> | ssh ... "wsl -d Ubuntu-24.04 --cd /home/matt/compression -- tar -xf -"`

---

## Locked-In HashFormer Architecture (What the Macros Target!)
- **Model:** `23.0M` zero-multiplier `W1.58` Ternary (`{-1, 0, +1}`) × **`A5` (`INT5`, `[-15, +15]`)** HashFormer (`8L × d_model=512 × d_ff=1152`, `12H × 9-bit = 512` slots, `val_bits=16`).
  - **Activation width update:** Our `A8 / A6 / A5 / A4 / A3` ablation just locked in **`A5` (`INT5`, `[-15, +15]`)** as the clear Pareto winner (`+0.046 bpb` QAT vs `A8`, **`-57%` bit-flips**, **`37.5%` narrower adder trees & wires**, **`62–65%` exact `eq0` temporal zero-flip skip!**).
  - **SRAM update:** Locked in **Dense `1-Slot 1R1W`** (`W=100%, R=100%`, `512 × 16b` per head = `96 KB` total across 8L×12H; `3.77 fJ/access` on ASAP7 = `<1%` of chip energy).
  - **Architecture Update (`1L_RecThenPar_SubLN` — Next-Gen Base):** Our new base `6.7M` architecture is `1L_RecThenPar_SubLN` (`Stage 1: single wider Conv+MinGRU d=744 → Stage 2: HashAttn || FFN in parallel`, with BitNet b1.58 `SubLN` `RMSNorm` before `w3` & `rec_out`). Identical `2`-stage (`5`-hop) critical path to `2L_wide_parallel`, ~`30%` less recurrent state SRAM (`744` vs `2×528`), half the modules, and `-0.045 bpb` better (`2.449` vs `2.494`)! Also at equal SRAM (`64 KB` or `16 KB`), wider value width beats deeper `S` (`S=512, vb=32` beat `S=1024, vb=16` by `-0.020 bpb`). Full-corpus retraining of the new base checkpoints is gated on finalizing attention + `L`/`S`/block-size targeting.
  - **Dot-product dimensions in real trained weights:** `512 → 2304` (`w12`), `1152 → 512` (`w3`), `512 → 512` (`rec_k/v/out`), `512 → 108` (`q_proj`), `512 → 192` (`v_proj`), `192 → 512` (`out_proj`), `512 → 256` (`head`). Weight zero-sparsity is **`~34%`** (and window 0 is also testing weight-compressibility loss that pushes zero-sparsity + 2D CSE even higher!).
- **Real trained checkpoint on disk (use real weights, not random!):**
  - `/home/matt/compression/results/Ternary_W158_8L_d512_12H9b_1Slot_DenseVerify_2GB.pt` (`23.0M`, `2.7350 bpb` exact 1-Slot!)
  - `/home/matt/compression/results/HashFormer_W158_23M_A5_Dense1Slot_FullEp1_backup_25k.pt` (native `A5` checkpoint!)
- **Existing macro/SPICE baseline already completed:**
  - `/home/matt/compression/ternary_macro_spice_wsl.py`
  - `/home/matt/compression/results/ternary_macro_sky130_asap7.json`
  - Prior numbers (`A8` 8-wide): `M0` Std-Cell INT8 MAC8 (`5,208 T/MAC`, `SKY130 147.6 pJ`, `ASAP7 1,943 fJ`), `M1` Prog Ternary (`645 T/MAC`, `12.2 pJ` / `161 fJ`), `M2` Constant-Ternary + `ABC` CSE (`199 T/MAC`, `5.63 pJ` / `74.1 fJ`), `M3` Sparse `(* keep_hierarchy *) iso_gate` (`626 T/MAC`, `5.85/3.01 pJ` / `77.0/39.7 fJ`), `M4` Charge-Sharing StrongARM (`SKY130 209/189/71 fJ`, `ASAP7 10.6/9.0 fJ` — **needs `VDD/2` precharge / PMOS input pair fix for `1-of-8` sparse at `0.7 V`!**), `M5` `1R1W` SRAM (`SKY130 186 fJ`, `ASAP7 3.77 fJ`).

---

## Core Goals (Matt's Exact Directions)
1. **Arbitrary-Width Common Sub-Expression (CSE) Analysis on Real Trained Weights:**
   - Do **NOT** restrict macros to fixed size 8! Analyze real CSE reuse across arbitrary group widths (`k = 2, 3, 4, 5, 6, 8, ...`) on real `23M` Ternary matrices (`w12`, `w3`, `rec_k`, `out_proj`) with `A5` (`INT5`) inputs.
   - Explore Mailman / T-MAC pre-sum factoring (`k = 2, 3, 4`), sparse-input operand isolation (`(* keep_hierarchy *) iso_gate5`), and arbitrary-width `3:2`/`4:2` CSA reduction trees.
2. **Placement-and-Route-Aware Multi-Objective Heterogeneous Macro Optimizer (`OpenROAD` + `Yosys/ABC` + `ngspice 42`):**
   - Check/install `OpenROAD` + `SKY130` & `ASAP7` PDK LEF/LIB files (on `windows-wsl` or local Linux).
   - Build an optimizer that **allows DIFFERENT macros/widths to be chosen for the SAME portions of a dot product** (e.g., high-reuse slices → `PreSum-k` CSE macro; high-`eq0`-skip slices → `ISO` Sparse CSA; ultra-low-energy slices → fixed `M4` Charge-Sharing StrongARM; irregular remainders → local std-cell CSA).
   - Run **real placement & routing (`OpenROAD`)** so wire congestion, routing length, macro halo/pin-access, area, timing, and power are evaluated **post-P&R** in a **multi-objective (Area × Power × Delay) Pareto optimization**!
3. **Apples-to-Apples Standard-Cell Comparison + Real Gate-Level Internal Toggle Power:**
   - Compare every heterogeneous P&R macro solution against **plain Verilog through the exact same standard-cell `Yosys → OpenROAD` flow** (`M0` INT5/INT8 MAC AND plain flattened Ternary Verilog).
   - Measure **real gate-level internal net switching (VCD toggle count across internal CSA/carry-chain nets)** driven by **real consecutive `A5` activations** from our trained model (Matt specifically noted input-bus flips miss internal adder-tree/carry flips!).
4. **Fix `ASAP7` `M4` StrongARM `1-of-8` Sparse Margin:**
   - Update `M4` SPICE netlist at `0.7 V` (`ASAP7`) with `VDD/2` precharge / PMOS input pair (and test `A5` bit-slices!) so all sparsity levels pass `ok=True` with healthy noise margin.
5. **NEW PRIORITY (Approved by Matt — Dec 2, 2026): Locally Async, Globally Sync (`LAGS`) Bit-Serial `A4` (`INT4` / `UINT3 ReLU²`) Macro Track:**
   - **Why:** Audits of Section 3 in `README.md` showed bit-parallel `INT4/5` hits a routing & 1-bit-vs-5-bit area wall (`~3–6B` on 2R `3 nm`), whereas **Bit-Serial `A4` (`4` local self-timed bit-planes on ONE `47T` 1-bit `M4` + `28T` shift-CSA)** cuts activation wires **`4×`**, recovers **`~12–20B` (`3 nm`) / `~25–40B` (`2 nm`)** unrolled inside a `1,000–1,200 W` dual-reticle datacenter TDP at `250–400M tok/s`!
   - **Locally asynchronous features to test inside the `.lef`/`.lib` macro (keeping global inter-layer boundaries strictly synchronous for OpenROAD STA):**
     1. **Self-Timed `M4` Precharge-to-Eval Loop (`done = out_p ^ out_n`):** Native dual-rail StrongARM completion detect — eliminates global high-speed clock tree inside the 4-bit burst and tracks `0.45 V` PVT corners automatically. Please verify `M4` margin at **both `0.7 V` AND `0.45 V`** in `ngspice 42`!
     2. **1-Bit Shift-CSA Accumulator (`LSB → MSB`):** Single `28T` FA per output bit (`S_next, C_next = FA(pop_b, S>>1, C)`), zero wide carry chain during the 4-bit burst (`~0.9–1.1 ns` @ `0.7 V`, `~2.2–2.8 ns` @ `0.45 V` on `ASAP7`).
     3. **Early-Zero / Leading-Zero Skip on `w2` (`97.5%` exact `UINT3 ReLU² == 0`):** Local group NOR zero-detect + MSB-detect terminates `0` groups in 0 pulses and `{1}` / `{2,3}` groups in 1–2 pulses (~`10–30×` lower `w2` dynamic energy!).
     4. **Optional Self-Timed Carry-Completion Adder (CCA)** at the end of the CSA tree (`O(log W)` avg carry at `1×` ripple area) & **self-timed dummy-bitline replica** for `0.45 V` Hash/Copy SRAM sense amps.
   - **Real V3 Checkpoints Ready Locally:** `results/HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt`, `results/HashFormerV3_6.7M_A4_Universal_1.5GB.pt`, and `results/HashFormerV3_8.5M_IsoArea_A4_Universal_1.5GB.pt` (`97.8%` FFN `A4==0`!).
