# Handoff Brief: Full-Chip `.sdf` Timing-Annotated Post-Route Gate-Level Simulation (`gls` in `compression:9`)

**From:** `%408` (Tapeout Coordinator) → **`gls`** (new pane in `compression:9` `test` window — sibling to `%432` [`32`-PC Verilator/zero-delay] and `%440` [`hbm-cap-sim`])  
**Goal (from Matt):** Execute **real `.sdf` back-annotated timing-accurate 4-state Gate-Level Simulation (SDF-GLS)** across our hardened Tri-Mode Design B controller, Pass-1 leaf macros, lane tiles, PC banks, and **ALL `5` full-chip taped-out designs (`#1 U0`, `#5a D1`, `#5c D2`, `#6a D3`, `#7 D5`)** — complementing `%433`'s BSIM4 SPICE transients and `%432`'s functional suites with full digital timing-annotated signoff!

---

## 1. Non-Negotiable Signoff Rigor Rules for SDF-GLS

1. **Real OpenSTA `write_sdf` Directly From Real 3D `.spef` + `.odb`:**
   - Generate exact IEEE 1497 `.sdf` files directly using OpenROAD/OpenSTA (`read_liberty`, `read_db`, `read_spef`, `write_sdf -divider / -include_typ ...`) at:
     - **`0.70 V` SLVT TT** (`setup` nominal/max delays, `1.20 GHz` ctrl / `2.00 GHz` codec),
     - **`0.50 V` SLVT TT** (`setup` sub-nominal delays, `0.342 GHz` ctrl / `0.595 GHz` codec),
     - **Fast Hold Corner** (`min` delays + `20–40 ps` clock skew injection → proves `0` hold violations / `0` shoot-through!).
2. **Real `specify` / `$setuphold` Cell Models (Official ASAP7 PDK Behavioral Verilog + Timing Checks):**
   - Inspect `/home/matt/eda/asap7*/.../verilog/` (or wherever ASAP7 Verilog models live on `spark-424d` / `windows-wsl` / `legion-wsl`; check `%432`'s `fc_signoff/hbm_pareto_test/` to reuse its exact official ASAP7 PDK stdcell Verilog library!) and ensure EVERY used stdcell + custom cell (`TCFF_1F_QUAD_CUST`, `MIRROR1F_POP7_3_GDS`, `FA24_2F_CUST`, `DFFASRHQNx1`, `DFFHQNx1`, `HB4xp67`, etc.) has valid `specify` IOPATH delays and `$setuphold` / `$recovery` / `$removal` timing checks compatible with `iverilog -g2012 -gspecify` (and check if `verilator --timing` or `iverilog -gspecify` handles `$sdf_annotate` cleanest — `iverilog -gspecify` natively supports `$sdf_annotate`, IOPATH back-annotation, and `$setuphold`!).
3. **MANDATORY Negative Timing-Cliff Proof (Proves SDF Is 100% Live!):**
   - For EVERY tested block/chip, run **one negative overclock test** (e.g., `+25%` above `Fmax` or `0.50 V` SDF run at `0.70 V` clock!) and **verify that `$sdf_annotate` reports `> 95%` annotated cells/interconnects AND that timing violations / X-corrupted outputs ACTUALLY FIRE** when overclocked! Zero silent SDF drops allowed!
4. **4-State Strict X-Propagation & Reset Check:**
   - Assert **zero `X`/`Z`** on all outputs, valid/ready handshakes, `hbm_cmd_*`, `host_resp_*`, `codec_clk_en` (`= 0` in Pass-Through `mode = 2'b00`!), and `avfs_vdd_trim` (`= 8'h80` at reset) after `rst_n` release!

---

## 2. Two-Phase Execution Plan (Start Immediately — Zero Idle Waiting!)

### Phase 1 — Starts RIGHT NOW on Already-Closed Hardened Artifacts!
1. **Tri-Mode Design B Controller (`pc_hbm3e_ctrl_cap_bw_routed.v` — `%436` `BUG-01` ECO clean, `1.415 GHz`, `3.0 MB`, `2,002` flops):**
   - Source files: `/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/pc_hbm3e_ctrl_cap_bw/` (check local + `windows-wsl`).
   - Run `write_sdf` at `0.70 V` SLVT (`1.20 GHz` target + `1.415 GHz` spec + `1.80 GHz` negative-cliff!), `0.50 V` SLVT (`0.342 GHz` target + `0.70 GHz` negative-cliff!), and `min` hold corner (`+30 ps` skew).
   - Run `%432`'s full `8/8` adversarial Suite 1 stress testbench (`T0` strict reset, Pass-Through `2'b00`, `4 KB` & `512 B` Cap+BW, `MTC` hit/miss, overwrite in-place/append, backpressure, AVFS, CSR kill-switch) with **`$sdf_annotate` active (`iverilog -gspecify`)**!
2. **All `5` Pass-1 `BitPar_TDM1` Leaf Macros (`wg_w1`, `wg_head`, `blk_exactnorm`, `blk_nibble_softmax`, `blk_tans4b`) + Already-Closed Lane Tiles (`u0_k2_1l_lane_tile_u60`, `d1`, `d2`):**
   - Generate real `.sdf` from their real `.spef` + `.odb` and run SDF-GLS against their golden RTL testbenches at `0.70 V` (`2.00 GHz`) and `0.50 V` (`0.595 GHz`) + negative overclock cliff!

### Phase 2 — Full-Chip Hierarchical SDF-GLS Across ALL `5` Designs (`#1 U0`, `#5a D1`, `#5c D2`, `#6a D3`, `#7 D5`) as `%437` Lands Them!
- `%437` is closing `#1 U0` (`hbm3e_u0_1tbs_cap_bw`) first (currently in Stage 3–5 on `windows-wsl`), followed by `D1`, `D2`, `D3`, `D5` in `/home/matt/eda/fc_signoff/hbm_pareto_fc/`!
- For **EACH of the `5` full-chip designs**, generate exact `.sdf` from `%437`'s final `.odb` + 3D `.spef` for:
  1. **Full PC Bank (`pc_bank_*_cap_bw_routed.v` + `pc_hbm3e_ctrl_cap_bw_routed.v` + SDF-annotated lane tile)** — 100% gate-level + SDF-annotated across `Pass-Through (2'b00)`, `4 KB Cap+BW (2'b10)`, `512 B Cap+BW (2'b01)`, mixed-mode + backpressure, and `FT_BootClamp`, proving **`0` timing violations, `0` X-prop, `0` deadlock (`BUG-02` closed!), and bit-exact round-trip** at `0.70 V` (`1.20 GHz` ctrl / `2.00 GHz` codec), `0.50 V` (`0.342 GHz` / `0.595 GHz`), and fast hold corner!
  2. **Full-Chip `32`-PC `11.0 mm` Top (`hbm3e_*_1tbs_cap_bw_routed.v` / `cxl_d5_bp_64gbs_cap_bw_routed.v`)** — real hierarchical SDF back-annotation of the full-chip clock tree, top-level inter-PC / HBM3E I/O wires (from `%437`'s top-level `.spef` + `.sdf`), and `32`-PC (or `2`-PC for `D5`) concurrent traffic demonstrating **full `1.0 TB/s` timing-annotated throughput across all `32` PCs** (`Pass-Through`, `4 KB`, `512 B`, mixed-mode) with **`0` setup/hold violations, `0` X-prop, and verified negative-cliff firing**!
- **Compute Etiquette:** Run OpenSTA `write_sdf` cleanly (`≤ 4` threads on `windows-wsl` so you don't slow down `%437`'s active P&R!) and run `iverilog -gspecify` SDF simulations on **`spark-424d`** (local ARM64, fast, zero conflict with `%437`!). Check `which iverilog openroad` locally first.

---

## 3. Deliverables & Reporting
1. Scripts & SDF-GLS harness: `/home/matt/compression/fc_signoff/hbm_pareto_gls/`
2. Structured Signoff JSON: `/home/matt/compression/results/hbm_pareto_fullchip_sdf_gls.json` (per-module & per-full-chip: SDF annotation coverage %, `0.70 V` setup PASS/ERRS/viols, `0.50 V` setup PASS/ERRS/viols, fast hold corner PASS/viols, negative-cliff confirmed `true`, `32`-PC timing-annotated throughput `TB/s`, X-prop count `= 0`!)
3. Report: `/home/matt/compression/fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md`
4. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.** Notify `%408` via `tmux send-keys -t %408` as Phase 1 (`pc_hbm3e_ctrl_cap_bw` + Pass-1 macros) completes and as each full-chip (`U0 → D1 → D2 → D3 → D5`) closes SDF-GLS!
