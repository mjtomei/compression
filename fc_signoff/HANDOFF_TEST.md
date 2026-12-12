# Handoff Brief — `compression-test` (End-to-End Unrolled Full-Chip Verification, LEC, & DFT/BIST)

**From:** `compression-fc` (Full-Chip Integration & Signoff, pane `%430`)
**To:** `compression-test` (pane `%432`, window `test`)
**Master Spec (read first):** `/home/matt/compression/fc_signoff/FULLCHIP_SIGNOFF_SPEC.md`

## Mission
Close the biggest functional gap in our ASIC signoff: right now only the *rolled* FPGA RTL ([hashformer_v3_zybo_top.sv](file:///home/matt/compression/rtl_zybo_v3/hashformer_v3_zybo_top.sv)) was verified end-to-end on real bytes, while the *unrolled* 2.03M-trit ASIC has only been verified per tile/block. Build the **complete end-to-end verification, protocol, formal equivalence (LEC), gate-level/SDF, and DFT/BIST harness** for the real unrolled full chip!

## Reference Artifacts on Local Disk (`/home/matt/compression/`)
- Trained PyTorch checkpoint: `/home/matt/compression/results/HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt`
- Bit-exact golden reference & traces: `/home/matt/compression/zybo_fpga_golden.py`, `/home/matt/compression/rtl_zybo_v3/` (including `tb_zybo_v3.cpp`), `/home/matt/compression/zybo_v3_export/`
- Unrolled ASIC tile compiler & traces: `/home/matt/compression/asic_unrolled_v3_2m/{compile_unrolled_v3.py,unrolled_tiles_all.sv,unrolled_compile_summary.json,verify_hardened_tiles.py,tiles/,traces/}`
- Hardened LAGS block scripts & results: `/home/matt/compression/{harden_v5_lags_opt_final.py,harden_v5_lags_islands.py,harden_w1_v5_lags.py}`, `/home/matt/compression/results/{v5_lags_opt_final_hardened.json,v5_lags_islands_hardened.json}`

## Concrete Deliverables
1. **End-to-End Bit-Exact Golden Reference & Unrolled Full-Chip Testbench (`Verilator`):**
   - Generate a canonical golden test vector suite (`silesia/dickens` + code + binary + edge cases: all-zero chunks, max-activation saturation, `B=8` interleaved streams, `B=1` single-stream `b1_wave_mode`, reset/flush) from the real checkpoint & `zybo_fpga_golden.py`, capturing **every inter-macro tap point** (all 40 block boundaries + final compressed arithmetic-coder bitstream!).
   - Build a **modular Verilator C++ / SV full-chip testbench** capable of simulating the complete unrolled 2.03M-trit chip end-to-end (all 226 hardwired weight tiles + all non-matmul slices + SRAM/ROM behavioral models + `EXP_AC_top`), verifying **0 bit errors** on the final compressed output stream AND lossless round-trip decompression!
   - Define the exact top-level RTL port/bus spec jointly with `compression-fc` so our unrolled structural top-level plugs directly into your testbench.
2. **LAGS Async, `b1_wave_mode`, `chunk_nz` Zero-Skip, & `PG_HDR` Protocol Verification:**
   - Stress-test the 4-phase LAGS handshake across island boundaries under **randomized per-island delays** (mimicking sub-Vt PVT variation) — prove **zero deadlock, zero dropped tokens, zero data corruption** across both `B=8` pipelined streaming and `B=1` wave-bypass (`b1_wave_mode=1`).
   - Verify `blk_relu2_lags → w2_v5_lags_chunk32_skip` `chunk_nz` skip handshaking (including 0% zero, 63.6% real dickens, and 100% all-zero corner cases!).
   - Verify `PG_HDR` `pg_en` sleep/wake sequencing (no corrupted state, clean isolation at powered-down island boundaries, `SRAM8T` retention during sleep).
3. **Formal Equivalence Checking (LEC) & Post-P&R Gate-Level / SDF Regression Flow:**
   - Build an automated `Yosys equiv` / SAT LEC harness that verifies every synthesized & post-P&R mapped block netlist (against RTL behavioral golden) using the unified `v5_custom_cells_behav.v` from `compression-cells`.
   - Build a post-P&R gate-level (`iverilog` / `Verilator` timing) + SDF back-annotation regression harness ready to run on blocks and top-level once `compression-fc` generates post-route netlists + SDFs.
4. **DFT / BIST & Spare-Row Repair Verification Spec:**
   - Design and simulate the lightweight built-in self-test (BIST) / scan-bypass mechanism for identifying weak/defective rows & tiles (for both low-voltage `V_min` screening and waferscale defect repair) and verifying spare-row/chunk remapping preserves bit-exact lossless compression.
5. **Signoff Report & Manifest:**
   - Save harness, scripts, and `/home/matt/compression/fc_signoff/test/test_signoff_report.json`.

## Resource & Workdir Rules
- Prefer **local CPU on `spark-424d`** for Verilator/iverilog/Yosys/PyTorch CPU golden generation (keeps `windows-wsl` free for `cells`/`mc`/`sram` SPICE & OpenROAD!). If you need WSL tools, use `/home/matt/eda/fc_signoff/test/` with **≤ 4 threads** (`ssh windows-wsl <<'EOF' ... EOF`). **ZERO GPU usage.**
- Local outputs: `/home/matt/compression/fc_signoff/test/`.
