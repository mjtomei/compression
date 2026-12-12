# Handoff Brief: True Event-Driven Time-Based SDF-VCD Stimulus Power Analysis (`power-vcd` in `compression:9`)

**From:** `%35` (Coordinator, was `%408`) → **`power-vcd`** (new pane in `compression:9` `test` window — sibling to `%54` `test`, `%55` `gls`, `%56` `hbm-cap-sim`)  
**Goal (from Matt):** Build and execute a **TRUE Event-Driven, Time-Based Stimulus Power Analysis engine** (the open-source equivalent of **Synopsys PrimePower Time-Based**) driven directly by **real `.sdf`-annotated gate-level `.vcd` waveforms** from `%55` (`gls`) — **NOT** averaged `set_power_activity` factors!

---

## 1. Core Methodology (Why This Is True Stimulus Power, Not Averaged Activity)

Build a fast compiled **C++17 (`-O3`) / Python event-driven `.vcd + .lib + .spef` time-based power engine** (you may also inspect/benchmark Antmicro's open-source `trace2power` if helpful, OR write a clean, self-contained C++17 streaming VCD-event evaluator that directly reads our exact ASAP7 + custom-cell `.lib` & 3D `.spef` files with zero external fragility!):

For **every single timestamped signal transition `(t, net, old_val → new_val)`** in a real `iverilog 12.0 -g2012 -gspecify` `.sdf`-annotated `.vcd` dump:
1. **Exact Switching Energy (`E_sw`):**
   - Using exact per-net total capacitance `C_net = C_spef(net) + Σ C_pin(receivers)` from our real 3D `.spef` + `.lib`: add `0.5 × C_net × VDD²` on every `0→1` and `1→0` transition (exact `C_net × VDD²` per full toggle cycle!).
2. **Exact State-Dependent `.lib` Internal Energy (`E_int`):**
   - Look up the exact 2D `NLPM` `internal_power(when, related_pin, rise/fall, input_slew, total_output_cap)` table in our characterized ASAP7 + custom-cell `.lib` (`0.70 V` SLVT & `0.50 V` SLVT, reusing real OpenSTA per-pin slews from `%55`'s `.sdf`/STA logs!), evaluating the cell's **live instantaneous input pin logic state at timestamp `t`** for `when` conditions!
3. **Exact State-Dependent Leakage Power (`P_leak(t)`):**
   - Integrate `.lib` `leakage_power(when)` over exact dwell time spent in each cell logic state!
4. **Exact Glitch Energy Accounting (`E_glitch` & Glitch `%`):**
   - Track transitions per net within each clock cycle: flag any net that transitions `> 1` time in a single cycle (hazard / glitch transitions caused by unequal `.sdf` path delays!) — AND run BOTH **Zero-Delay VCD** and **SDF-Annotated VCD** on identical stimulus to isolate exact **combinational glitch power overhead `%`**!
5. **Cycle-by-Cycle `P(t)` & `I_dd(t)` Waveforms:**
   - Emit exact per-cycle `P(t)` (`mW`) and `I_dd(t)` (`mA`) time-series (mean power, **peak cycle power**, peak `di/dt` window, energy per byte / **`pJ/bit`**) + crisp PNG waveform plots (`P(t)` active vs. Pass-Through, glitch vs. functional breakdown)!

---

## 2. Mandatory Cross-Validation & Stimulus Verification Suite

### Step 1 — Gold-Standard Cross-Validation Against `%52`'s Real `ngspice-42` `3,350`-FinFET BSIM4 Transient (`Exp 2`)!
- Inspect [HBM_PHY_7NM_E2E_SPICE_TRANSIENT_REPORT.md](file:///home/matt/compression/fc_signoff/mc/HBM_PHY_7NM_E2E_SPICE_TRANSIENT_REPORT.md) & [hbm_phy_7nm_e2e_spice_transient.json](file:///home/matt/compression/fc_signoff/mc/hbm_phy_7nm_e2e_spice_transient.json) (`%52` measured split-rail BSIM4 SPICE energy = `8.22 pJ/cyc` vs. OpenSTA `10.26 pJ/cyc` = `0.80×`, and `0.50 V / 0.70 V` scaling = `0.461×`!).
- Replay the **exact same `wg_w1_bitpar_p4_48x96_u60` stimulus** through our SDF-VCD time-based power engine at `0.70 V` (`2.00 GHz`) and `0.50 V` (`0.595 GHz`), reporting exact agreement vs. real BSIM4 `ngspice-42` AND vs. vectorless OpenSTA `-global 0.25`!

### Step 2 — Real Memory-Trace & GPU-Trace Stimulus Power Across All `5` `BUG-03`-Clean Pass-1 Leaf Macros (`0.70 V` & `0.50 V` SLVT)
- Reuse `%55`'s (`fc_signoff/hbm_pareto_gls/`) `BUG-03`-clean SDF-GLS harnesses (`100%` SDF-annotated, `0` errors!) for:
  - `wg_w1_bitpar_p4_48x96_u60`
  - `wg_head_bitpar_p4_96x52_u60`
  - `blk_exactnorm_96_p6_u60`
  - `blk_nibble_softmax_p10_u60`
  - `blk_tans4b_p7_u60`
- Drive them with **real data vectors from our real CPU memory traces (`data/hbm_real_mem_pages/`) AND real GPU HBM traces (`data/hbm_real_gpu_pages/`)** — including **real post-`ReLU²` sparse activations (`act_z = 86.7%`)** for `wg_head` / `W2`!
- Measure for every macro at `0.70 V` & `0.50 V`:
  - **Zero-Delay VCD `pJ/cyc`**, **SDF-Annotated VCD `pJ/cyc`**, **Exact Glitch `%`**, **Vectorless OpenSTA `-global 0.25` `pJ/cyc`**, **Peak-to-Average Power Ratio (`PAPR`)**, and **Real-Stimulus `#1 U0_K2_1L` Lane `pJ/bit`** (comparing CPU traces vs. GPU traces vs. uniform synthetic `α = 0.25`)!

### Step 3 — Tri-Mode Design B Controller (`pc_hbm3e_ctrl_cap_bw_routed.v`, `31,721` Cells, `BUG-01` Clean) Real Mode-by-Mode `P(t)` & `pJ/bit`!
- Reuse `%55`'s `100%` SDF-annotated `pc_hbm3e_ctrl_cap_bw` harness and measure **exact real-stimulus `P(t)` waveforms & `pJ/bit`** separately across all 3 modes at `0.70 V` (`1.20 GHz`) & `0.50 V` (`0.342 GHz`):
  1. **Consumer Pass-Through (`mode = 2'b00`, `codec_clk_en = 0`)** — directly proves true gate-level Pass-Through `pJ/bit` (checking our `~0.011 pJ/b` claim from real SDF-VCD toggles!),
  2. **`4 KB` Cap+BW (`mode = 2'b10`, `MTC` hit vs. miss, in-place vs. append)**,
  3. **`512 B` Cap+BW (`mode = 2'b01`)**!

### Step 4 — Full Hierarchical `43,511`-Cell `pc_bank_u0_cap_bw_routed.v` (and Upcoming `D1/D2/D3/D5` Banks as `%49`/`%55` Land Them!)
- Reuse `%55`'s unmodified hierarchical `43,511`-cell `pc_bank_u0_cap_bw` SDF-GLS (`BUG-04+05` clean!) to measure **true end-to-end PC-Bank stimulus `P(t)`, Peak `mW`, Glitch `%`, Active vs. Pass-Through `pJ/bit`, and full `32`-PC `1.0 TB/s` Power Rollup (`W`)**!

---

## 3. Compute Etiquette & Tool Pinning
- **Pinned Toolchain:** Strictly match `windows-wsl`/`legion-wsl` (`iverilog 12.0`, `OpenROAD f12e2f4741`).
- **Compute Hosts:** Run VCD generation + C++17 event-driven power replay on **`spark-424d`** (local) and/or **`legion-wsl`** (`20` cores, `14 GiB` FREE RAM, `832 GB` disk, `iverilog 12.0` + `openroad` installed — **100% idle!**) — do **NOT** load `windows-wsl` or `arch-home` (reserved for `%49`'s active full-chip P&R!).
- **Coordinate directly with `%55` (`gls`)** to reuse its `.sdf` files, ASAP7 SDF-ready cell library, and testbenches cleanly (read-only — never modify `%55`'s active scripts!).

---

## 4. Deliverables
1. Engine & scripts: `/home/matt/compression/fc_signoff/hbm_pareto_power/` (`vcd_timebased_power.cpp` + `run_sdf_vcd_power.py`)
2. Master JSON: `/home/matt/compression/results/hbm_pareto_sdf_vcd_power.json` (zero NaNs, full SPICE cross-val, all `5` leaf macros, `pc_hbm3e_ctrl_cap_bw` tri-mode, `pc_bank_u0_cap_bw`, glitch %, PAPR, CPU vs. GPU trace `pJ/bit`!)
3. Report + `P(t)` waveform PNGs: `/home/matt/compression/fc_signoff/HBM_PARETO_SDF_VCD_POWER_REPORT.md`
4. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.** Notify **`%35` (Coordinator)** via `tmux send-keys -t %35` on completion!
