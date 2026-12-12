# Handoff Brief: Upgrade `pc_hbm3e_ctrl_cap_bw` to Hardware `K = 32` `zsmalloc` (0-LEF-Diff Drop-In) + Harden Single-Rail `N = 2/3/6` Glue (`%50` / `compression:8.2`)

**From:** `%35` (Coordinator, was `%408`) → **`%50` (`compression:8.2`, Controller Owner — was `%436`)**  
**Goal (directly from Matt):** Achieve **100% architecture-to-silicon parity** on the controller by:
1. Upgrading **`pc_hbm3e_ctrl_cap_bw`** from Log-Structured `50%` GC to our winning **Hardware `K = 32` Uniform (`4 KB`) / `K = 16` Exact (`512 B`) Segregated Size-Class Slab Allocator (`zsmalloc`)** (which jumped `4 KB` net HBM3E capacity `+26.8%` from `1.68× → 2.13×` with `WA = 1.000×` and `0.000 ns` GC latency!) — keeping the **EXACT SAME `155.520 × 69.120 µm` footprint & exact same pin list/coordinates (`0` LEF diffs!)** so it drops cleanly into `%49`'s `U0–D5` full-chips with zero re-routing!
2. Hardening the standalone **Single-Rail `N = 2`, `N = 3`, and `N = 6` Bank-Interleaving Glue Macros** (`pc_hbm3e_nway_glue_n2`, `pc_hbm3e_nway_glue_n3`, `pc_hbm3e_nway_glue_n6`, based on `%54`'s Suite-3-verified `pc_hbm3e_ctrl_nway_bank_interleaved.v`) into `0`-DRC `7 nm` GDSII + `.spef` + STA!

---

## 1. Exact Drop-In Spec for `pc_hbm3e_ctrl_cap_bw` (`K = 32` Hardware `zsmalloc`)

1. **100% Identical Footprint & Pins (`0` LEF Diffs!):**
   - Exact die size: **`155.520 × 69.120 µm`** (`10,750 µm²`).
   - Exact same module name, port list, and pin coordinates as your current `BUG-01`-clean `pc_hbm3e_ctrl_cap_bw.lef`! (Backup the pre-zsmalloc log-structured controller cleanly to `pre_zsmalloc_backup/` before overwriting!).
2. **Hardware `K = 32` `zsmalloc` Allocator Microarchitecture (Zero Reconfiguration Required!):**
   - **Size-Class Mapping (combinational, `0` cycle latency):**
     - In **`512 B` mode (`mode == 2'b01`):** `K = 16` Exact `[1..16]` burst classes (`cls = (xfer_bursts > 0) ? (xfer_bursts - 1) : 0`, `slot_bursts = xfer_bursts` → **`0.00%` quantization slack!**).
     - In **`4 KB` mode (`mode == 2'b10`):** `K = 32` Uniform `4`-burst (`128 B`) classes (`cls = (xfer_bursts > 0) ? ((xfer_bursts - 1) >> 2) : 0`, `slot_bursts = (cls + 1) << 2` → **`+3.4%` quantization slack!**).
   - **Per-Class State (`32` classes, compact register array — fits easily inside `155.52 × 69.12 µm`!):**
     - `cls_active_slab[0..31]` (`14`-bit slab ID per class) + `cls_active_off[0..31]` (`11`-bit burst offset inside `64 KB` slab) — OR compact `64 × 25`-bit register/latch array (`~200 B`!) + per-class `1`-deep/`2`-deep **O(1) LIFO free-slot cache** (`cls_free_valid[0..31]`, `cls_free_slab[0..31]`, `cls_free_off[0..31]`)!
     - **Same-class overwrite (`old_valid && new_cls == old_cls`):** **100% in-place overwrite** (`host_resp_inplace <= 1'b1`, `0` wasted bursts, `0` dead space!).
     - **Cross-class overwrite (`old_valid && new_cls != old_cls`):** Push freed `(old_slab_id, old_offset)` into `cls_free_*[old_cls]` (`O(1)` instant reuse by the very next write in `old_cls`!) and allocate in `new_cls` (pop `cls_free_*[new_cls]` if valid, else bump `cls_active_off[new_cls]` by `slot_bursts`, sealing/allocating a fresh `64 KB` slab if `off + slot_bursts > 2048`!).
     - **Exact Pin Bandwidth Preservation:** The `32`-bit `BTT` descriptor STILL stores the **exact `xfer_bursts`** (NOT the rounded `slot_bursts`!) so HBM3E pin reads/writes transfer **zero padding bursts** (`0.00%` BW penalty!).
     - **Keep `compact_req` / `compact_slab_id` ports cleanly active** as an optional empty-slab reclaim / free-list-spill telemetry signal (zero port changes!).
3. **Preserve ALL Signed-Off Controller Guarantees:**
   - **Tri-Mode:** `mode = 2'b00` Consumer Pass-Through (`codec_clk_en = 0`, `0` MTC/Buf/Codec ops, `+0.83 ns`), `2'b01` `512 B`, `2'b10` `4 KB`, global `cfg_passthrough_all` kill-switch, `4`-way `MTC`, `AVFS` (`avfs_vdd_trim = 8'h80` at reset).
   - **`BUG-01` Protection:** Apply your proven post-Yosys `.RESETN ↔ .SETN` fix on ALL `DFFASRHQNx1` flops (or use sync-reset `DFFHQNx1` where appropriate!) and verify `T0` strict reset + `1'bx` 4-state `iverilog 12.0` testbench (`0` errors, `0` X-prop, `avfs_vdd_trim = 8'h80`, `0` spurious HBM cmds, plus explicit **same-class in-place & cross-class `O(1)` free-slot reuse unit tests!**).
   - **Signoff Targets:** **`0` DRC, `0` OVF, `0` M8/M9/Pad, `0` ban4, `0` unintended `HB*`, balanced CTS + positive TT & FF hold slack, `Fmax ≥ 1.25–1.40 GHz` @ `0.70 V` SLVT** (well above `1.20 GHz`!).

---

## 2. Harden Single-Rail `N = 2 / 3 / 6` Bank-Interleaving Glue Macros

- Inspect `%54`'s Suite-3-verified RTL (`pc_hbm3e_ctrl_nway_bank_interleaved.v` in `fc_signoff/hbm_pareto_test/`) and extract the standalone bank-interleaving demux + round-robin HBM arbiter glue (`pc_hbm3e_nway_glue_n2`, `pc_hbm3e_nway_glue_n3`, `pc_hbm3e_nway_glue_n6`).
- Harden all `3` tiny glue macros in pinned `Yosys 0.33` + `OpenROAD f12e2f4741` (`0` DRC, `0` ban4, `0` `HB*`, `0` `iverilog` errors, 3D `.spef` STA @ `0.70 / 0.55 / 0.50 / 0.45 V`, `.gds` + `.lef` + `_routed.v` + `.spef`)!

---

## 3. Compute Etiquette & Deliverables
- **Pinned Toolchain:** Strictly `Yosys 0.33`, `OpenROAD f12e2f4741`, `iverilog 12.0`, `KLayout 0.28.16` on **`windows-wsl`** (`≤ 4T` — `39 GiB` free RAM; do NOT touch `legion-wsl` while `%33` finishes Wave 2!).
- **Deliverables:**
  1. Upgraded `0`-LEF-diff drop-in controller at `/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/pc_hbm3e_ctrl_cap_bw/` (backup of pre-zsmalloc in `pre_zsmalloc_backup/`!)
  2. Hardened `N = 2/3/6` glue macros at `/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/nway_glue/pc_hbm3e_nway_glue_n{2,3,6}/`
  3. Updated `both_controllers_hardened.json`, `results/hbm3e_1tbps_io_banking_signoff.json`, and `HBM3E_1TBPS_IO_BANKING_REPORT.md` (DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or PDFs!).
  4. Notify **`%35` (Coordinator)**, **`%49` (`fc-layout`)**, **`%54` (`test`)**, and **`%55` (`gls`)** via `tmux send-keys` when complete so `%54` + `%55` immediately run independent Suite 1 + 3-corner SDF-GLS signoff!
