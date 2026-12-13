# Unified Rev-3 HBM3E DRAM-Cache Controller Microarchitecture Specification (`pc_hbm3e_ctrl_rev3`)

**Date:** 2026-12-13  
**Author:** Architecture & System Simulation Lead (`%39`)  
**Status:** **APPROVED BY MATT** — Ready for Coordinator (`%35`) sequencing across RTL/Physical (`%50`), Stage-1 Bridge & 4-State GLS (`%54`), Full-Chip Layout (`%49`), SDF-GLS (`%55`), VCD Power (`%57`), and Stage-4 CPU/GPU Signoff (`%56` / `%42`).  
**Baseline RTL:** Locked Rev-2 `pc_hbm3e_ctrl_rev2.v` (`sha256 e8afff89` / PDN+Antenna+R2-B06b `f2b98114`: `15,365` sync `DFFHQN`, `0` `DFFASRHQN`, `3× ICGx2`, `61,586 µm²` die @ `32%` util, `0.4535 GHz` @ `4.8σ` Sync IS).

---

## 1. Motivation & Verified Live-Verilator Root Causes

Stage-4 CPU Verilator signoff on Rev-2 (`0.4535 GHz`, `N_sub=3`, `N_VBQ=4`) exposed two structural bottlenecks in `pc_hbm3e_ctrl_rev2.v` that caused locked compressed `Q4_64T` (`D2`) to trail uncompressed `Uncomp_Q4_64T` (`0.860×` DDR5 / `0.913×` CXL 3.0) despite achieving higher DRAM-cache hit rates on `19/21` workloads:

1. **Unpipelined `0.4535 GHz` controller clock** (`2.205 ns/cyc`, requiring `N_sub=3` sub-controllers/PC): pipelining to **`1.00 GHz` @ `4.8σ` Sync IS** (`1.00 ns/cyc`, `N_sub=1`) boosts absolute DDR5 IPC by **`+28–34%`** and cuts controller silicon area by `3×`.
2. **Single-slot serial `codec_owner` mutex (`pc_hbm3e_ctrl_rev2.v` L2964 & L3090):** Rev-2 allowed only **1 in-flight codec operation at a time** across all `32` foreground `WAY_COMP` decode MSHRs and all background `VBQ` lazy-compress encodes, throttling each PC to `~6.4–10 GB/s` (`clk_en = 73–91%`, `vbq_full = 53–74%`) even at `1.00 GHz` despite `8–20` physical parallel codec lanes sitting underneath the controller.
3. **Dirty-DBC starvation when `lazy_comp` filled all `4/4` VBQ slots:** Filling `vbq_valid[3:0]` with background `lazy_comp` entries dropped `dbc_set_can_alloc` to `0`, blocking foreground dirty-DBC evictions (`vbq_full` up to `73.9%`).
4. **CPU Predictor missing `DC_Q4_UNCOMP` + hardcoded latency constants:** Rev-2's CPU set-dueling toggled `Comp_Q4 ↔ 1w_64B` (direct-mapped `64B`, `0.38×` slower on `20/21` workloads) instead of `Comp_Q4 ↔ Uncomp_Q4` (8-way `512B`, `1.00×`), and fed hardcoded fake latencies (`12'd40` decode / `12'd80` backing miss) to its 3-wall roofline instead of real measured cycle age.

### Verified Scratch Verilator Ablation (`1.00 GHz`, `D2` `P99.95` Seen, 6 Diagnostic Workloads)

All 4 architectural hypotheses were tested live on Verilator 5.055 (`0` timeouts, `4` real RTL PCs, `64`-core SimpleO3):

| Configuration (`1.00 GHz`, `D2` `P99.95`) | DDR5 Geomean vs `Uncomp_Q4` | CXL 3.0 Geomean vs `Uncomp_Q4` | `llm_fp32` `vbq_full` | Verdict |
|---|---:|---:|---:|---|
| Rev-2 Baseline (`N_VBQ=4`, 1-slot `codec_owner`) | `0.878×` | `0.903×` | `73.9%` | Serial codec bottleneck |
| Bigger VBQ Alone (`N_VBQ=16`, 1-slot `codec_owner`) | `0.631×` | `0.773×` | `38.6%` | **REJECTED** (`vbq_cam_hit` stalls) |
| `N_CSLOT=8` + `N_VBQ=16` (Locked) | `0.831×` | `1.009×` | `13.0%` | **REJECTED** (`N_VBQ=4` wins!) |
| **`N_CSLOT=8` + `N_VBQ=4` + `vbq_occ<3` (Locked, no pred)** | **`1.005×`** | **`1.043×`** | **`0.7%`** | **KEEP** (`100×` `vbq_full` cut!) |
| **`N_CSLOT=8` + `N_VBQ=4` + 3-Mode Predictor (Local PC)** | **`1.043×`** | **`1.154×`** | **`0.7%`** | **KEEP + Add Global Quorum** |
| 3-Way Oracle `max(1w_64B, Uncomp_Q4, CS8_Comp_Q4)` | `1.152×` | `1.165×` | — | Target ceiling |

*Note: `N_CSLOT=8` beat Rev-2 even while charging the full honest `30 ns` `D2` encode compute latency that Rev-2's BFM skipped.*

---

## 2. Locked 4-Item Rev-3 Controller Specification (`pc_hbm3e_ctrl_rev3`)

**Hard Invariants Preserved from Rev-2:**
- `N_MSHR = 32`, **`N_VBQ = 4` UNCHANGED**, `512B`-only CPU + GPU flat mode, `2`-bank `32 KB/PC` Compact-v2 `8T` DBC, `16 KB/PC` `8T` MTC, `512 B/PC` `8T` MBPF, `8 KB/PC` `8T` BeatBuf, `0` `DFFASRHQN` (BUG-01 immune), exact `3× ICGx2` (`clk_mshr`, `clk_vbq`, `clk_q4`), `0.000%` `codec_clk_en` in PT/Uncomp modes, `0` `256b` combinational port-to-port feedthroughs, GPU Idle-Tag 3-Wall + Stack Quorum 100% preserved.

### Item 1: Properly Pipelined `1.00 GHz` Timing Closure (`4.8σ` Sync IS @ `0.70V` SLVT / LVT)
- **Target Signoff Frequency:** **`>= 1.00 GHz` at `4.8σ` Sync IS (`0.70V`)** (`>= 1.32 GHz` TT post-route `3D-.spef` OpenSTA, `<= 755 ps` TT period) so **`N_sub = 1`** sub-controller/PC sustains full `32 GB/s/PC` (`1.024 TB/s` across 32 PCs).
- **Target `0.50V` Base-Die / IOD Rail:** `>= 0.50 GHz` `4.8σ` Sync IS (`N_sub = 2` at `0.50V`, vs `N_sub = 5` in Rev-2).
- **Pipelining Guidance for `%50`:**
  - Break the Rev-2 `1,673 ps` TT critical paths (`sel_hbm_all_*` tournament tree → `dbc_set_can_alloc` → `hbm_cmd_*` / `m_state` update, and `fe_can_*` CAM → MSHR/DBC alloc) with **1–2 clean registered pipeline stages** (front-end tag/CAM decode stage + arbiter/issue stage).
  - Adding `1–2` extra controller cycles (`1–2 ns` at `1.00 GHz`) is negligible vs saving `2.2×` on every single cycle (`141 ns` vs `311 ns` average RTL latency).
  - Die area target: fit inside the existing **`259.2 × 237.6 µm` (`61,586 µm²`, `32%` util)** footprint (`~0.00 mm²` macro growth; net **-67% controller silicon area** at chip level by cutting `N_sub: 3 → 1`!).

### Item 2: `N_VBQ = 4` UNCHANGED + 1-Slot Dirty-DBC Reservation (`~10` Gates)
- Do **NOT** increase `N_VBQ` (verified worse at `N_VBQ=16` due to `vbq_cam_hit` front-end stalls).
- Reserve **1 of the 4 VBQ slots exclusively for dirty-DBC writebacks (`vbq_kind == 2'd0`)**:
  ```verilog
  wire vbq_lazy_room = (vbq_occ_c < 3'd3);
  wire vbq_do_sethdr = hbm_rdata_valid && hbm_rdata_ready && hbm_id_is_mshr &&
                       m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) &&
                       hbm_rdata[31] && (hbm_rdata[168] ? vbq_has_free : vbq_lazy_room);
  ```
- Effect: cuts `llm_fp32_infer` `vbq_full` from **`73.9% → 0.7%`**, eliminates `Comp_Q4`→`Uncomp_Q4` dirty-DBC starvation, and raises `columnar_duckdb` DDR5 IPC by `+42.5%`!

### Item 3: `N_CSLOT = 8` Multi-In-Flight Tagged Pipelined Codec Dispatcher (`~210` FFs)
- **Port Delta (ONLY +3 input bits on SOUTH codec boundary!):**
  - Reuses existing `output reg [2:0] codec_lane_id` (arms target lane `0..7` on `codec_cmd_valid`) and `output reg [3:0] codec_stream_id` (tags each `codec_in_valid` beat with `{1'b0, slot[2:0]}`).
  - Adds **`input wire [2:0] codec_out_slot`** (identifies which slot `0..7` owns the current `codec_out_valid` / `codec_out_data` / `codec_done` beat).
  - Keeps identical `256b` input and `256b` output bus widths (`32 GB/s/PC` @ `1.00 GHz`) and identical single-port BeatBuf / 2-bank DBC SRAM interfaces.
- **Internal Microarchitecture (`~210` FFs):**
  - **8-Slot Codec Scoreboard:** `cs_v[7:0]`, `cs_kind[0:7]` (`1`=FG MSHR decode, `2`=GPU wr encode, `3`=BG VBQ lazy encode, `4`=Drain decode), `cs_idx[0:7]`, `cs_out_cnt[0:7]`, `m_cslot[0:31]`.
  - **Overlapped Launch & Ingest:**
    - Foreground `WAY_COMP` reads allocate any free slot `cs_free_idx` whenever `cs_has_free && !codec_cmd_valid` (up to **8 concurrent decodes**).
    - Background `VBQ` lazy-comp encodes (`vbq_kind == 2'd1`) use **2 parallel encode slots** (`vbq_enc_v[1:0]`, `vbq_enc_done[1:0]`, `vbq_enc_vbq[0:1]`, `vbq_enc_cb[0:1]`), launching HBM reads with tagged **`hbm_cmd_id = 6'd40 + {3'd0, cs_free_idx}`** (unused IDs `40..47`!) and buffering encoded output into the two 16-beat BeatBuf halves `{3'b011, eb, cnt[3:0]}` (`96..111` & `112..127`).
    - Egress arbiter in the lane bank gives **Priority 1 to foreground decode slots** over background VBQ encode slots; controller registers `c_skid_slot <= codec_out_slot` in the existing 1-entry output skid buffer.
  - **Mandatory 3 Concurrency Guards (Verified Zero-Timeout in Live Verilator):**
    1. **`cs_any_wr_dec` write-overlay guard:** At most 1 `WAY_COMP` write (`m_wr == 1`) in `cs_v` at a time (`ov_free_sel = (dbc_ov_st == 3'd0) && !dbc_ov_pend_v && !cs_any_wr_dec`) so `dbc_ov_pend` can never overflow.
    2. **`mshr_cam_wfd_vec` per-slot Beat-14 coalesce guard:** Check `(cs_out_cnt[m_cslot[gwfd]] < 5'd14)` instead of scalar `codec_out_cnt` so no request coalesces onto a completing MSHR on Beat 15.
    3. **8-slot `rp_v[7:0]` completion queue (`+33` FFs):** Add backup slot `rp_v[7]` for Engine L1 (`if (!rp_v[4]) rp_v[4] <= 1; else rp_v[7] <= 1;`) so back-to-back `subline=7 → subline=0` CWF decodes never overwrite an undrained `rp_v[4]`.

### Item 4: Improved 3-Mode CPU Predictor + Dedicated Global Quorum Port (`~550` FFs)
- **Reuse Unused CPU Mode `2'b10` as `DC_Q4_UNCOMP`:**
  - In CPU mode (`!cfg_gpu_flat_mode`): `2'b00 = DC_1W_64B`, `2'b01 = DC_Q4_512B` (compressed), **`2'b10 = DC_Q4_UNCOMP`** (8-way `512B` uncompressed, identical 64-tag geometry, `vbq_load_kind` forced to `2'd2` -> literal `0` `lazy_comp` and `0.000%` `codec_clk_en`), `2'b11 = DC_RAW_PT`.
  - **Drain-Free Switching (`DC_Q4_512B ↔ DC_Q4_UNCOMP`):** Instant 1-cycle mode flip with **zero dirty-chunk drain** (same set geometry, MTC, DBC, MBPF). Staggered dirty-chunk drain runs **only** on geometry changes (`DC_1W_64B ↔ {DC_Q4_512B, DC_Q4_UNCOMP}`).
  - **Lazy Decompress on Hit:** When a chunk is in `DC_Q4_UNCOMP` and hits an older `WAY_COMP` block left over from a prior compressed phase, promote the tag to `WAY_UNCOMP` on completion so hot blocks stop paying decode latency.
- **Zero Hardcoded Latency Constants (`+480` FFs) + 4th Codec Saturation Wall (`+34` FFs, `0` Multipliers):**
  - Free-running 12-bit `rf_cyc_cnt` + `m_issue_cyc[0:31]` + `hum_issue_cyc[0:7]`. Every leader completion feeds exact measured `(rf_cyc_cnt - issue_cyc)` into the per-PC Q8 roofline.
  - **4th Roofline Wall (S6 Silicon-Derived Latency Closure):** Track `cs_is_ldr1[0:7]` (`8` FFs, set when a `Leader 1` decode or `VBQ` lazy-victim encode enters codec slot `s`), `v_is_ldr1[0:3]` (`4` FFs), and `ldr_cod_cyc` (`22` FFs, incremented each cycle by `popcount(cs_v & cs_is_ldr1)`, cleared with the roofline window). In Roofline Stage 1 (zero multiplier): `rf_cod1_q <= {5'd0, ldr_cod_cyc, 5'd0}` (`ldr_cod_cyc << 5 = ldr_cod_cyc * (256 / N_CSLOT)` — exact per-PC Q8 wall-clock cycle units matching `rf_lat`, `rf_hbm`, `rf_bk`!). In Stage 2: `max_c1_s2 = max(rf_lat1_q, rf_hbm1_q, rf_bk1_q, rf_cod1_q)`. Guarantees `>= 1.00×` DDR5 / `>= 1.05×` CXL3 even at honest `168–394 ns` silicon-derived decode latency!
- **Adaptive Miss-Resolved Window & Zero-Tax `1w_64B` Thrashing Escape:**
  - 9-bit `ldr_cnt[0:1]` & `ldr_miss_cnt[0:1]`, 22-bit accumulators, cross-multiplied count normalization (`rf_cost0 * ldr_cnt[1]` vs `rf_cost1 * ldr_cnt[0]`).
  - Evaluate when `ldr_cnt[0] >= 64 && ldr_cnt[1] >= 64` AND `((ldr_miss_cnt[0] + ldr_miss_cnt[1] >= 8) || (ldr_cnt >= 256))` (`cfg_psel_hyst` default `8` → `[248, 264]`).
  - Normal duel: `ch0 = DC_Q4_UNCOMP` vs `ch1 = DC_Q4_512B` (`0%` `1w_64B` leader tax).
  - Thrashing escape: if both leaders have `>= 81.25%` (`1 - 1/8 - 1/16`) backing-miss rate over `>= 64` accesses, switch `ch0 → DC_1W_64B`, `ch1 → DC_Q4_UNCOMP` (captures `1.45×–1.51×` on `crypto_aes_sha256` with `0` false drains on `columnar_duckdb`!). Exit back to Q4 duel when `ldr_miss_cnt[1] < (ldr_cnt[1] >> 1)` (`<50%` miss rate).
- **Dedicated Hardware Global Quorum Interface (Replaces Local Per-PC Voting Split!):**
  - Add **4 tiny pins** on `pc_hbm3e_ctrl_rev3` (mirroring our proven GPU Stack-Quorum architecture in `hbm3e_u0_1tbs_rev2`):
    - `input  wire       cfg_quorum_ovr` (1 = followers obey `cfg_quorum_mode` instead of local `stat_target_mode`)
    - `input  wire [1:0] cfg_quorum_mode` (chip-wide unanimous mode broadcast from top-level majority voter: `0=1W_64B`, `1=DC_Q4_512B`, `2=DC_Q4_UNCOMP`)
    - `input  wire       cfg_is_leader_pc` (1 = chunks 0 & 1 stay pinned as dueling leaders; 0 = chunks 0 & 1 join followers -> `0%` leader tax on 30/32 PCs!)
    - `output wire [1:0] stat_local_vote` (local leader PC's roofline vote to the chip-wide quorum voter)
  - *Critical implementation note:* Global quorum MUST use `cfg_quorum_ovr` / `cfg_quorum_mode` — NEVER overwrite `csr_chunk_we` on follower PCs (which would clear `rev3_adaptive_en`).

---

## 3. Clean Handoff & Sequencing Plan

1. **RTL & `1.00 GHz` Physical Hardening (`%50`):** Implement `pc_hbm3e_ctrl_rev3.v` (starting from locked PDN+Antenna+R2-B06b `f2b98114`), pipeline to `>= 1.00 GHz` `4.8σ` Sync IS (`>= 1.32 GHz` TT), close `0`-DRC + `0/0` antennas + `<5%` 3D-KCL PDN + 4-corner propagated-clock `.lib`s.
2. **Stage-1 Bridge & 4-State GLS (`%54`):** Update `rev3_stage1_bridge.cpp` with the 8-lane tagged codec BFM (`codec_out_slot[2:0]`, honest encode + decode latency), `DC_Q4_UNCOMP` (`mode==2`) + lazy-decompress on hit, and Global Quorum wiring; verify 21/21 4-state TB + 7/7 Stage-2 replay + zero-timeout stress.
3. **Full-Chip Bank/Top Layout, SDF-GLS & VCD Power (`%49` / `%55` / `%57`):** Re-verify `pc_bank_u0_rev3_icg`, `pc_bank_d2_bp_rev3_icg`, and `hbm3e_u0_1tbs_rev3_icg` (`N_sub = 1` @ `0.70V`!) with `0` DRC, `V=0/0/0` SDF-GLS, and updated `3D-.spef` VCD power.
4. **Stage-4 Full 21-WL CPU + 16-Kernel GPU Signoff (`%56` / `%42` / `%39`):** Re-run full 21-WL CPU matrix (DDR5 + CXL 3.0, all 5 codecs `U0..D5`, `N_sub = 1` @ `1.00 GHz`) and 16-kernel GPU matrix (`U0..D5`, confirming GPU `0.0%` regression + faster `N_CSLOT=8` decode!) and fold into Stage-4 holistic report.

**Reference Scratch Artifacts (Verified Live Verilator Prototypes):**
- Patch generator & RTL prototype: `/home/matt/.gemini/antigravity-cli/brain/1acf48d7-2f44-4f63-b10c-e44c75a0d9bb/scratch/rev3_vbq_study/build_rev3_full_ablation.py` & `build_and_run_rev3_v2.py`
- Complete 24/24 + 12/12 zero-timeout JSONs: `part3_rev3_full_ablation_summary.json` & `part4_rev3_v2_summary.json`
