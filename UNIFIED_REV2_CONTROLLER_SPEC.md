# UNIFIED REV-2 HBM3E CONTROLLER SPECIFICATION (`pc_hbm3e_ctrl_rev2`)
## Single Non-Blocking `512 B`-Only Silicon Engine for CPU DRAM-Cache (DDR5 + CXL 3.0) & GPU Flat Compressed Memory (Strict Regime 1 & Regime 2)

**Status:** **LOCKED FOR REV-2 RTL IMPLEMENTATION (`%50`) & STAGE-1 VERILATOR BRIDGE (`%54`)**
**Pre-Spec Proofs (Zero Shortcuts, Finite Queues, Single-Port SRAM Arbitration):**
- **CPU Proof (`%56`, `2,920/2,920` runs):** [CPU_REV2_PRESPEC_REPORT.md](file:///home/matt/compression/CPU_REV2_PRESPEC_REPORT.md) (`108.6%` of behavioral DDR5 `1.231× @ 2.0×`, `97.1%` CXL 3.0 `1.970× @ 1.0×`, `11/168` `< 0.95×` vs fair non-blocking `1w_64B+SD`)
- **GPU Proof (`%42`, `16` real traces + live `Accel-Sim` + Multi-GPU `Llama-3-70B/405B`):** [GPU_REV2_UNIFIED_PRESPEC_REPORT.md](file:///home/matt/compression/GPU_REV2_UNIFIED_PRESPEC_REPORT.md) (`0/16` regressions, `min = 1.000×` R1, `1.051×` R1 / `1.099×` R2 LLM geomean, `1.052×` R1 / `1.205×` R2 live `Accel-Sim` `nvbit_gemv_bf16`, preserves `1× H200` `70B` & `1`-node `405B`)
- **Physical Fit (`%49`):** Exact `343.872 µm` HBM3E PC shoreline (`0%` width increase, `+~25 µm` = `+1.2%` bank height, `+26%` controller center slot `112.32 × 180.00 µm = 20,218 µm²`, **ZERO new SRAM compiles!**)

---

## 1. Executive Architecture Summary (What Changes from Signed-Off Rev-1)

| Block / Parameter | Signed-Off Rev-1 (`BUG-13`) | **Locked Unified Rev-2 (`pc_hbm3e_ctrl_rev2`)** | Engineering Basis |
| :--- | :--- | :--- | :--- |
| **Operating Modes** | CPU DRAM-Cache + Legacy GPU `4 KB` / `512 B` | **Unified `512 B`-Only** (`cfg_gpu_flat_mode`: `0` = CPU DRAM-Cache `Q4_64T_512B ↔ 1w_64B+SD`, `1` = GPU Flat `512 B ↔ PT`; **`4 KB` mode DROPPED completely!**) | Drops all 4 KB buffer muxes; `16×` smaller DBC; preserves `1× H200` `70B` & `1`-node `405B` |
| **Per-PC SRAM Macros (`%53` `0`-DRC BSIM4)** | `1× MTC 16KB`, `1× DBC 16KB`, `1× MBPF 512B`, `1× BeatBuf 8KB`, `1× AVFS` | **`1× sram_mtc_16kb_6t`** + **`2× sram_dbc_16kb_6t` (`32 KB/PC`, `2`-bank `512b` wide!)** + `1× sram_mbpf_512b_6t` + `1× sram_beatbuf_8kb_6t` + `1× blk_avfs_canary_500` | **ZERO new SRAM compiles!** `2`-bank `512b` DBC (`1c` hit / `8c` fill) cuts SRAM conflict `22.8 → 0.11 ns` (`+8.0%`) + doubles DBC capacity (`+8.1%`) |
| **Concurrency / MSHRs per PC** | `1` (blocking single FSM; `88%` GPU HoL stall, Little's Law wall on CPU) | **Locked `N_MSHR = 32` / PC** (6-bit `host_req/resp_id`, 6-bit `hbm_cmd_id`, 5-bit `bk_cmd_id`; optional shared `m_vic_*` staging reg trims `1,536` FFs) + **Split Hit-Under-Miss (HUM) Fast Path** + **Secondary-Miss Coalescing** | Saturates fair `1w_64B` DDR5 (`98.6` vs `75.7` IPC), lifts CXL `2×` `+7.8%` & CXL `3×` `+9.2%` (`97–99.4%` of `64` MSHRs!), fits `%49`'s `20,218 µm²` slot (`~57–65%` util, `0%` shoreline increase) |
| **Lazy-Victim Compress & Dirty DBC WB** | `N_VBQ = 0` (synchronous critical-path stall, `~150–200` cyc) | **`N_VBQ = 4` Background Compress/WB Queue** + **`512 B` Set Headroom** + **Critical-Word-First (`CWF`, `64 B` beat-2 serve)** | Removes lazy-comp & dirty DBC WB off CPU miss critical path; foreground hits/decodes always preempt background VBQ |
| **Hot-Reheat (`WAY_COMP → WAY_UNCOMP`)** | `OFF` | **`OFF`** (Locked!) | Proven `+6% to +25%` faster than Reheat with `2`-bank `32 KB` DBC (`4 ns` hit vs `24 ns` HBM) & `0` extra descriptor bits |
| **Adaptive Policy (`~700` Gates Shared)** | CPU `3-Wall` (`[232, 280]`, `3.125%` deadband) | **CPU:** `3-Wall` (`[192, 320]` `9b PSEL`, `6.25%` `>>4` deadband, `Q8` `26/64/255` @ `1.0 GHz`) \| **GPU:** **Idle-Tag 3-Wall Unified Roofline** (reuses idle DBC tags in PT, `0%` leader OH, `0/16` regressions!) | Eliminates CPU `FitOS` PSEL flap (`33→11/168`) AND GPU cold-DBC warmup leak (`0/16` `< 0.99×` R1!) |
| **256b Streaming I/O Boundaries** | Combinational muxes (`3.5 ns` cross-bank comb path!) | **1-Cycle Registered Output Slices** on `host_rdata*`, `hbm_wdata*`, `bk_wdata*`, `codec_in_*`, `codec_out_*` (**ZERO comb feedthroughs!**) | Unlocks full **`1.00–1.20 GHz @ 0.70 V` / `0.342 GHz @ 0.50 V`** at 836k-cell zero-blackbox bank scale (`%55`/`%49`/`%50`) |
| **Clock Gating (`ICG`)** | Ungated `6,516` FFs (`41–64%` idle clk-tree burn in `%57` SDF-VCD) | **Native ASAP7 `ICGx*` Fine-Grained FF Clock-Gating** (`%55` validated all 10 `ICGx*` cells in OpenSTA `.lib` & 4-state SDF!) + strict `0.000%` `codec_clk_en` in `mode=00` / idle | Cuts idle controller energy **`-41% to -64%`** (`~0.25 W` total 32-PC @ `0.70V LVT` — `<=` Rev-1 power despite `2×` DBC + `16` MSHRs!) |
| **Rev-1 Silicon Bugs Permanently Fixed** | Patched in `BUG-10..13` | **All 9 Rev-1 fixes baked in natively:** `PSEL_K -1/-8`, bypass independent of `dc_set_pressure`, `+68` set-summary header, `<< 7` (`128`-burst) Q4 set stride, MBPF `3→0` + `age=8191`, dirty DBC WB → HBM3E, `dr_wb_for_evict` drain discriminator + `<< 7 + 4` drain desc stride, exact 4-way victim MTC invalidation | Zero regression of any Rev-1 bug |

---

## 2. Reused `%53` BSIM4 SRAM Organization & `%49` `343.872 µm` Shoreline Lock

**ZERO new SRAM compilers or BSIM4 characterizations required!** Every single macro is an existing `0`-DRC `%53` BSIM4 macro:

1. **`u_sram_mtc` (`1× sram_mtc_16kb_6t`, `512 × 256b`):**
   - `128` sets × `4`-way LRU (`16 KB/PC` = `512 KB/stack`).
   - CPU mode: caches `256b` `Q4_64T_512B` page descriptors (`set = blk[9:3]`, `tag = {ext_tag[3:0], blk[20:10]}`).
   - GPU mode: caches `512 B` BTT entries (`32 B` = `8 × 4 B` packed `512 B` BTT pointers per MTC line, `4,096` `512 B` blocks covered per PC!).
2. **`u_sram_dbc_b0` + `u_sram_dbc_b1` (`2× sram_dbc_16kb_6t` = `32 KB/PC`, `2`-Bank `512b`-Wide DBC!):**
   - `64` entries/PC (`16` sets × `4`-way PLRU, `512 B` per entry = `16 × 32 B` beats).
   - **CRITICAL BANKING INTERLEAVE:**
     - `u_sram_dbc_b0` holds **even `32 B` beats (`beat[0] == 0`)**; `u_sram_dbc_b1` holds **odd `32 B` beats (`beat[0] == 1`)**.
     - Address into EACH macro: `{entry_idx[5:0], subline[2:0]}` (`9` bits = `512` words × `256b` = `16 KB` per bank!).
     - **Impact:** A `64 B` (`2`-beat) CPU/GPU DBC read or write hit accesses `b0` and `b1` **in parallel in `1` single SRAM cycle** (returning `2 × 256b` serialized onto registered `host_rdata` over `2` beats without holding the SRAM port on beat 2!), and a `512 B` decoded DBC fill takes **`8` SRAM cycles** instead of `16` (`22.8 ns → 0.11 ns` SRAM conflict, `+8.0%` CPU speedup!).
   - **Tag Array (On-Controller Registers, `64` entries × `~28b`):** `{valid, dirty, chunk_id[4:0], blk_tag[16:0], plru_bits}` — supports 1-cycle parallel 4-way lookup AND **Idle-Tag GPU snooping during Pass-Through mode** (updating DBC tags on every PT access with `0` SRAM CE toggles to measure exact hypothetical DBC hit rate!).
3. **`u_sram_mbpf` (`1× sram_mbpf_512b_6t`, `2048 × 2b`):** CPU `K=4` Miss-Bypass Filter (`mbpf_inc_cnt = (cnt == 2'd3) ? 2'd0 : cnt + 1`, default `cfg_mbpf_age_thresh = 17'd8191`, `PSEL_K` `-1` on bypass / `-8` on promote).
4. **`u_sram_beatbuf` (`1× sram_beatbuf_8kb_6t`, `256 × 256b` = `8 KB`):** Partitioned statically into:
   - `4 × 16` beats (`64` entries = `2 KB`): **`N_VBQ = 4` Background Victim/WB Staging Slots** (`512 B` each),
   - `4 × 16` beats (`64` entries = `2 KB`): **Foreground Miss/Decode/Drain Staging Slots**,
   - `128` entries (`4 KB`): **Secondary Coalesced / Fill Scratch**.
5. **`u_avfs_canary` (`1× blk_avfs_canary_500`):** Unchanged.
6. **Exact `%49` `343.872 µm` South-Bay Floorplan Lock:**
   - Left column (`129.60 µm`, E-edge pins): `sram_mtc_16kb_6t` (`45.36`) + `12.96` gap + `sram_dbc_16kb_6t #0` (`43.20`) + `12.96` gap + `sram_dbc_16kb_6t #1` (`43.20`) = **`157.68 µm` tall**.
   - Center controller slot (`%50` `pc_hbm3e_ctrl_rev2`): up to **`112.32 × 180.00 µm` (`20,218 µm²`, `+26%` headroom over Rev-1 `16,005 µm²`)**, flanked by `12.96 µm` Left channel & `8.64 µm` Right channel.
   - Right column (`69.12 µm`, W-edge pins): `BeatBuf + MBPF + AVFS`.

---

## 3. Non-Blocking Split Hit-Under-Miss Pipeline (`N_MSHR`, `N_VBQ`, `CWF`)

### 3.1 Host Request / Response Out-of-Order Tagging Interface
To enable true non-blocking concurrency (`N_MSHR` concurrent misses + Hit-Under-Miss) cleanly for both CPU `SimpleO3` and GPU `SM90` warp schedulers, add a minimal `5`-bit transaction ID on the host port:
- **Inputs:** `host_req_id[4:0]` (alongside `host_req_valid`, `host_req_wr`, `host_req_blk_addr[20:0]`, `host_req_subline[2:0]`, `host_req_chunk_id[4:0]`, `host_req_ext_tag[15:0]`, `host_req_is_zero`).
- **Outputs:** `host_resp_id[4:0]` & `host_rdata_id[4:0]` (returned with `host_resp_valid` / `host_rdata_valid` — allows fast hits to overtake in-flight `100–300 ns` DDR5/CXL or HBM/codec misses!).
- **Strict Backpressure:** `host_req_ready = (mshr_free_cnt > 0) && !fe_hazard_stall` (never stalls on a single in-flight miss!).

### 3.2 Split Architecture: 3 Independent Concurrent Engines Inside Each PC
1. **Engine 1 — Frontend & Fast Hit-Under-Miss (HUM) Pipeline (2–4 cyc, NEVER stalls behind MSHRs!):**
   - Accepts 1 host request per cycle whenever `!fe_busy` and (`hit` OR `mshr_free_cnt > 0`).
   - Checks `DBC` tags (`1` cyc parallel 4-way) & `MTC` tags (`sram_mtc_16kb_6t` / tag regs) in parallel with active `MSHR` address CAM (`N_MSHR` entries comparing `{chunk_id, blk_addr}`):
     - **MSHR Address Match (Secondary Miss Coalescing):** If an in-flight MSHR is already fetching/decoding the exact same `512 B` block (or `64 B` line in `1w_64B`), attach secondary waiter (`coalesced`) or hold `fe_hazard_stall` until that MSHR fills `DBC` (zero duplicate HBM/backing fetches!).
     - **`WAY_ZERO` Read Hit:** Return `2` zero beats immediately (`0` HBM, `0` codec, `3` cyc).
     - **`DBC` Hit (Read or Coalesced Write):** Access `u_sram_dbc_b0` & `u_sram_dbc_b1` in parallel (`1` SRAM cycle), return `2` registered beats (`4` cyc total, `0` HBM, `0` codec!). On write hit, set `dbc_dirty[entry] = 1` (and update MTC dirty mask).
     - **`WAY_UNCOMP` MTC Hit:** Issue `2`-burst HBM read/write directly to HBM scheduler (`0` codec; does NOT wait for unrelated DDR5/CXL misses in MSHRs!).
     - **GPU Pass-Through (`cfg_gpu_flat_mode && active_pt`) / CPU `mode=00` (`1w_64B+SD`) Hit:** Forward directly with **`codec_clk_en = 0` (`0.000%` guaranteed!)**.
     - **Miss / MTC-Miss / `WAY_COMP` DBC-Miss:** Allocate `1` free `MSHR` entry (`0..N_MSHR-1`), release frontend immediately to serve the next cycle's request!

2. **Engine 2 — Non-Blocking MSHR Miss & Decode Engine (`localparam N_MSHR = 16`, clean fallback `N_MSHR = 8` ONLY if FF-tight):**
   - Each MSHR entry (~`110` bits: `valid, state[3:0], req_id[4:0], wr, is_zero, mode[1:0], chunk_id[4:0], blk_addr[20:0], ext_tag[15:0], subline[2:0], sub_bursts[4:0], slab_off[24:0], cwf_sent, dram_hit, mtc_hit, mbpf_byp`) tracks its own lifecycle independently across:
     - **HBM Command Arbiter** (Priority: `1.` Fast HUM `WAY_UNCOMP` hits → `2.` MSHR serial `4B+1B` tag probes & `WAY_COMP` compressed reads → `3.` MSHR `512 B` fills → `4.` Background `VBQ` / Chunk Drain / `zsmalloc` Compaction).
     - **Backing-Store (DDR5/CXL) Arbiter** (`1w_64B` misses, `K=4` `64 B` bypasses, `512 B` `Q4` promotions — up to `N_MSHR` concurrent outstanding backing transactions tagged by `bk_req_id[3:0]`!).
     - **Codec Engine Arbiter** (Priority: `1.` Foreground MSHR `WAY_COMP` `512 B` decodes → `2.` Background `VBQ` `512 B` lazy-victim encodes → `3.` Dirty `WAY_COMP` chunk-drain decodes).
   - **Critical-Word-First (`CWF`) Backing Serve:**
     - On a `Q4` `512 B` backing promotion (`16` beats from DDR5/CXL), request/extract the demanded `req_subline` (`2` beats = `64 B`) FIRST and immediately stream it to `host_rdata` + assert `host_resp_valid` (`cwf_sent <= 1`) while the remaining `14` beats continue filling into `BeatBuf → HBM` in the background!
     - On a `WAY_COMP` `512 B` codec decode, stream the demanded `req_subline` (`2` beats = `64 B`) out to `host_rdata` immediately as those beats emerge from `codec_out_data` while writing all `8` `512b` pairs into `2`-bank `DBC`!
   - **Zero Head-of-Line Blocking:** While MSHRs `0..k` wait on `100–300 ns` DDR5/CXL RTT or `14–30 ns` codec decode, all other MSHRs & Fast HUM hits make full forward progress every cycle!

3. **Engine 3 — Finite Background Victim-Compress / Dirty-DBC-WB Queue (`N_VBQ = 4` entries/PC) + Staggered Chunk Drain:**
   - **Set Headroom Trigger:** Each `32 KB` Q4 set triggers `dc_set_pressure` when `used_bytes + 1024 > 32768` (keeping `1` `512 B` scratch slot free so the demanding miss ALWAYS installs immediately without waiting for victim compression!).
   - **Background Execution:** When a pressured `512 B` promotion or dirty `DBC` victim eviction occurs:
     - **Dirty `DBC` Victim Eviction (`BUG-12` clean):** Enqueue `512 B` dirty line from `2`-bank `DBC` into a free `VBQ` slot → write back to **HBM3E (`0` DDR5/CXL writes!)** in the background while the foreground `WAY_COMP` decode proceeds immediately!
     - **Pressured Q4 Victim (`BUG-04` priority):** Enqueue victim descriptor (`dc_vic_*`) into a free `VBQ` slot (and immediately invalidate victim's `MTC` way & matching `DBC` entries!) → background engine executes `incomp/stale` direct eviction (dirty sectors only, `0` codec) OR `WAY_UNCOMP` lazy-victim read → codec encode (`K=16` slab + `4 B` back-ptr) → HBM write, yielding to foreground hits/decodes!
   - **Backpressure:** ONLY if `vbq_occ == 4` does a newly pressured promotion stall in its MSHR until 1 `VBQ` slot drains (`0` infinite-queue assumptions!).
   - **Staggered `64 MB` Chunk Dirty-Drain (`BUG-13a/b` clean):** Keeps dedicated `dr_wb_for_evict` discriminator + `<< 7 + 4` descriptor stride + `[1..16]` burst clamp.

---

## 4. Unified Adaptive Hardware Controllers (`~700` Gates Total Shared Across CPU & GPU!)

### 4.1 CPU Mode (`cfg_gpu_flat_mode == 1'b0`): `3-Wall Hardware Roofline` + `K=4` MBPF
- **3-Wall Roofline (`[192, 320]` Hysteresis + `6.25%` Deadband — Locked by `%56` Phase 3!):**
  - Leaders: `chunk 0` (`1w_64B+SD`), `chunk 1` (`Q4_64T_512B`), `48`-access evaluation window (`cfg_roofline_win = 48`).
  - `cost = max(lat_sum * inv_mlp_q8, hbm_bytes * cfg_hbm_bw_inv_q8, max(bk_rd, bk_wr) * cfg_bk_bw_inv_q8)`.
  - **Locked Q8 CSR Defaults (`10`-bit `cfg_bk_bw_inv_q8[9:0]` for unsaturated CXL 3.0!):**
    - At `f_ctrl = 1.00 GHz` (`0.70 V` signed-off): `cfg_hbm_bw_inv_q8 = 26`, `cfg_bk_bw_inv_q8 = 64` (DDR5 `256 GB/s`) / **`256`** (CXL `64 GB/s`).
    - At `f_ctrl = 1.20 GHz`: `cfg_hbm_bw_inv_q8 = 31`, `cfg_bk_bw_inv_q8 = 77` (DDR5) / **`307`** (CXL).
  - **CSR-Programmable Deadband & `9`-Bit `PSEL_MODE` Hysteresis:**
    - `cfg_rf_db_shift[2:0]` (`0` = default `3'd5` → `3.125%` `>> 5`, or `4` → `6.25%` `>> 4`): `rf_over_db = (rf_maxc > 0) && (rf_diff > (rf_maxc >> eff_db_shift));`
    - `cfg_psel_hyst[7:0]` (`0` = default `8'd32` → `[224, 288]`, programmable up to `[192, 320]`): `init = 9'd256` (`Start Q4`), `stat_psel_mode >= (256 + eff_hyst) → DC_Q4_512B`, `stat_psel_mode <= (256 - eff_hyst) → DC_1W_64B`.
- **Inner Loop `K=4` MBPF:** `sram_mbpf_512b_6t` (`2048 × 2b`), `mbpf_inc_cnt` resets `3 → 0` on promote, default `cfg_mbpf_age_thresh = 17'd8191`, `PSEL_K` `-1` on bypass / `-8` on promote, bypass never blocked by `dc_set_pressure`.

### 4.2 GPU Mode (`cfg_gpu_flat_mode == 1'b1`): `512 B`-Only Flat + Idle-Tag 3-Wall Hardware Roofline (`0/16` Regressions!)
- **Address Mapping:** `512 B` block-aligned XOR PC hash (`blk512 ^ (blk512 >> 4) ^ (blk512 >> 8)` — zero cross-PC `512 B` double-decode!).
- **`512 B` Flat Datapath:**
  - `mode = 2'b00` (`Pass-Through`): Direct HBM burst pass-through, **`codec_clk_en = 0` (`0.000%`)**, **bypasses codec pacer completely**!
  - `mode = 2'b01` (`512 B` Flat Compressed): Check `32 KB/PC` `2`-bank `DBC` (`1c` hit, `0` HBM, `0` codec!) → on DBC miss, check `16 KB/PC` `MTC` for `4 B` BTT entry (`1`-burst HBM tag fetch on MTC miss) → read compressed `K=16` bursts (`1..15` bursts) → `codec` decode `512 B` → `CWF` return `128 B` GPU cache line + fill `2`-bank `DBC`!
- **Idle-Tag 3-Wall Hardware Roofline (Reuses Existing Roofline Comparators — `0` Extra SRAM, `0%` Leader Overhead!):**
  - Starts in safe **Pass-Through (`active_pt = 1`, `PSEL = 244`)**.
  - **Idle-Tag Snooping:** While in `PT`, update ONLY the on-controller `DBC` tag registers (`64` entries, `0` SRAM CE toggles!) on every GPU access to measure exact hypothetical `DBC` hit rate + compressed HBM/codec work across `100%` of traffic!
  - **Warmup & Promotion Gate (Pure Shift-Add Logic):**
    1. Wait for `64` idle-tag DBC fills (eliminates cold-DBC warmup leak!).
    2. Evaluate rolling `384`-request windows comparing `cost_comp = max(lat_comp, hbm_comp + (hbm_comp >> 2), codec_comp)` vs `cost_pt` (tracking `clean → dirty` writeback amplification honestly).
    3. Promote `PT → Comp 512B` ONLY after **`>= 2` consecutive winning windows** where `cost_comp < cost_pt - (cost_pt >> 3)` (`< 0.875 × cost_pt`, pure shift-subtract!).
    4. Demote `Comp 512B → PT` immediately if a `384`-req window loses (`cost_comp > cost_pt`), applying exponential-backoff cooldown (`4096 << demote_cnt`, capped at `3` shifts) before re-probing!
  - **Proven Result (`%42`):** **`0 / 16` `< 0.95×` AND `0 / 16` `< 0.99×` regressions** (`min = 1.000×`!) under Strict Regime 1 (`1.051×` R1 / `1.099×` R2 LLM geomean; `1.165×` R1 / `1.196×` R2 steady-state production `Llama-3-70B` GEMV!).

---

## 5. Mandatory Physical Signoff Rules (`%35` / `%49` / `%50` / `%55` / `%57`)

1. **1-Cycle Registered `256`-Bit Streaming I/O Slices (Zero Comb Feedthroughs!):**
   - Register `host_rdata`, `host_rdata_valid`, `host_rdata_last`, `host_rdata_id`, `hbm_wdata`, `hbm_wdata_valid`, `bk_wdata`, `bk_wdata_valid`, `codec_in_data`, `codec_in_valid`, and input-register `codec_out_data` (or cleanly slice with 1-entry skid buffer on ready/valid!).
   - Eliminates Rev-1's `3.5 ns` cross-bank comb path → unlocks full **`1.00–1.20 GHz @ 0.70 V` & `0.342 GHz @ 0.50 V`** at full 836k-cell zero-blackbox bank scale!
2. **Native ASAP7 `ICGx*` Fine-Grained FF Clock-Gating (`-41% to -64%` Idle Power!):**
   - Instantiate `%55`-verified ASAP7 `ICGx*` clock-gating cells (`ICGx1_ASAP7_75t_SL` / `ICGx2_ASAP7_75t_SL`) gating:
     - `clk_mshr_en` (gates MSHR table FFs when `mshr_used == 0 && !host_req_valid`),
     - `clk_vbq_en` (gates VBQ & drain FSM FFs when `vbq_occ == 0 && !drain_active`),
     - `clk_q4_en` (gates Q4 roofline/MTC-ctrl/tag FFs when idle or in `mode=00` PT),
     - `codec_clk_en` (strictly `0` in `mode=00` & idle — `0.000%` assertion!).
3. **Standard-Cell & Synthesis Hygiene (100% Zero-Black-Box & BUG-01 Immune):**
   - `100%` synchronous-reset `DFFHQNx1` (`0` `DFFASRHQN`, `0` `HB*`, `0` banned stack-4 cells).
   - Apply `%50`'s Pass-1 `>= 1.20 GHz` static-STA recipe from Day 1 (Kogge-Stone LCU + fast-drive lib + DFF balanced trees + `setRC.tcl` + timing-driven GPL + `BUFx4/8/12` CTS).

---

## 6. Ironclad Stage-1 Verilator Signoff Gate (BEFORE `%50` Launches Final OpenROAD P&R!)

To guarantee **ZERO wasted PnR spins** and **100% silicon-to-architecture parity**:
1. **`%50` (Rev-2 RTL + Unit/Adversarial Suite):**
   - Implement `pc_hbm3e_ctrl_rev2.v` (`N_MSHR = 16`, parameterized `8` fallback only if needed for `%49`'s `112.32 × 180 µm` slot).
   - Pass full 4-state `iverilog` suite: all Rev-1 `T0..T11 + Z1..Z3 + C1..C8 + BUG-10..13` + **6 new Rev-2 tests**:
     - `R2-1`: Non-blocking Hit-Under-Miss (fast `DBC`/`WAY_UNCOMP` hits overtake in-flight `100`-cycle DDR5/CXL miss with out-of-order `host_resp_id`!).
     - `R2-2`: `N_MSHR` concurrent misses + secondary-miss address coalescing + clean backpressure at `mshr_used == N_MSHR`.
     - `R2-3`: `CWF` (`64 B` beat-2 serve) + `N_VBQ = 4` asynchronous background lazy-victim compression & dirty-DBC HBM writeback (`0` critical-path stall until `vbq_occ == 4`).
     - `R2-4`: `2`-bank `512b` `32 KB/PC` DBC (`1`-cycle `64 B` hit / `8`-cycle `512 B` fill across `u_sram_dbc_b0` + `u_sram_dbc_b1`).
     - `R2-5`: GPU `512 B` Flat mode + Idle-Tag 3-Wall Roofline (`PT` `0.000%` `codec_clk_en` → `64`-fill warmup → `2` winning windows → `Comp 512B` → demote + backoff).
     - `R2-6`: `ICGx*` clock-gating functional & `0.000%` `mode=00` `codec_clk_en` + `1`-cycle registered `256b` I/O timing checks (`0` errs, `0` X-prop, `0` clk_gate_viols).
   - **HOLD OpenROAD P&R until Step 3 passes!**
2. **`%54` (Stage-1 Verilator 5.055 Non-Blocking Bridge `libhbm_rev2_rtl_cosim.so`):**
   - Wrap `pc_hbm3e_ctrl_rev2.v` + all `18/18` `%53` BSIM4 SRAMs (instantiating `2× sram_dbc_16kb_6t`) with a **cycle-stepped non-blocking C ABI** (`dc_rev2_push_req()`, `dc_rev2_step()`, `dc_rev2_pop_resp()`, supporting `N_MSHR` concurrent in-flight requests + exact `2`-bank `32 KB` DBC + `HBM_MEM_SLOTS=524288` + full-width cycle-0 Stage-2 trace dumper!).
3. **`%56` (CPU) + `%42` (GPU) Live Stage-1 Verilator Parity & Stage-2 Active Trace Dumps:**
   - **`%56`:** Run live closed-loop 64-core O3 Verilator validation across DDR5 + CXL 3.0 → confirm **`0` timeouts/deadlocks**, **`0.000%` `mode=00` `codec_clk_en`**, and **real Verilator Rev-2 RTL matches our pre-spec (`~1.15–1.25×` DDR5, `~1.8–2.0×` CXL 3.0!)** + dump **4 cycle-0 CPU Stage-2 windows** (`win1..win4`, incl. active `HUM` + `VBQ` + `2`-bank DBC + `PSEL`/`drain`).
   - **`%42`:** Run live Verilator Rev-2 GPU validation across all 16 GPU workloads + `Accel-Sim` → confirm **`0/16` regressions**, **`0` timeouts**, and dump **2 cycle-0 GPU Stage-2 windows** (`win5_gpu_gemv_512b_active`, `win6_gpu_sparse_idletag_pt` proving `0.000%` `codec_clk_en`!).
4. **FINAL GREEN LIGHT → Single Clean Tapeout Flow:**
   - `%54` verifies **6/6 Stage-2 open-loop 4-state replay (`0`/`0`/`0`)** → **`%39` sends FINAL GREEN LIGHT to `%50`** → `%50` runs single clean `0`-DRC OpenROAD P&R (`112.32 × 180 µm` max, `>= 1.00–1.20 GHz` STA) + `.lef`/`.gds`/`.lib` → `%49` full-chip banks (`U0/D1/D2/D3/D5`) → `%54`/`%55` final `.sdf` GLS → `%57` BSIM4 SDF-VCD power (`ICG` verified!) → `%39` Stage-4 final holistic silicon tables!
