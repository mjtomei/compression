# CPU Hardware Compressed HBM3E DRAM-Cache Controller Specification
## RTL Extension Spec for `pc_hbm3e_ctrl_cap_bw.v` (`Tri-Mode + 3-Wall Roofline Dual-Mode + K=16 zsmalloc`)

**Author:** `%39` (`arch-sim-lead`)  
**Handoff:** `%35` (Hardware Lead / Coordinator) → `%50` (`io-banking / ctrl`)  
**Status:** **LOCKED BY MATT** (Zero-Shortcut Verified Across 21 Real Workloads × 4 Tiers × Local DDR5 & Pooled CXL 3.0)  
**Design Constraints:** **Zero OS modifications, zero CPU LLC modifications, zero Way Predictor required, strict Regime-1 (`1 TB/s` / `32 GB/s/PC`) CPU sizing, full Stage-4 voltage/area compliance.**

---

## 1. Executive Architectural Overview

This specification extends our already-hardened `0`-DRC `pc_hbm3e_ctrl_cap_bw` controller (`32` PCs per `36 GB` HBM3E stack, `256`-bit host↔HBM datapath, `K=32`/`K=16` `zsmalloc`) into a **100% OS-transparent Tri-Mode HBM3E DRAM-Cache & GPU Flat-Memory Controller**:

| `mode[1:0]` | Mode Name | Granularity & Tag Layout | Codec / `codec_clk_en` | Target Use Case |
| :---: | :--- | :--- | :--- | :--- |
| **`2'b00`** | **`1w_64B + SD`** *(Direct-Mapped Inline ECC)* | `64 B` cache line, `1`-way inline ECC (`0.0%` HBM meta), `1` HBM read/hit | **Gated OFF** (`0`, `0.24 W` @ `0.50V`) | Sparse/random/incompressible CPU phases & `FitOS` latency-sensitive chunks |
| **`2'b01`** | **`Q4_64T_512B`** *(Lazy-Victim Compressed DRAM-Cache)* | `4 KB` tags (`32 KB` sets, `8` uncomp ways / up to `64` compact tags/set), `512 B` subsectors (`8b` V + `8b` D), `4.0%` total HBM meta | **Lazy Victim** (`0.5–13%` avg duty, R1 `1 TB/s`) | Capacity-bound CPU phases on DDR5 & CXL 3.0 (**Default `Start Q4`**) |
| **`2'b10`** | **GPU Flat `4 KB` Eager Regime 2** | Existing `4 KB` BTT + `K=32` `zsmalloc` (`0` changes to GPU datapath!) | Eager `4 KB` (`R1`/`R2`) | GPU LLM Inference & Training (existing hardened path) |
| **`2'b11`** | **Raw Consumer Pass-Through** | Direct `host ↔ HBM3E` `256`-bit mux (`1`-cycle bypass) | **Gated OFF** (`0`) | Flat uncompressed debug / CSR kill-switch (`cfg_passthrough_all`) |

---

## 2. Stage-4 Compliant CPU Silicon Tiers (Strict Regime-1 `1 TB/s` Provisioning)

Per Stage 4 of `POST_SIGNOFF_COSIM_SPEC.md`, the exact same **`~1.02 mm²` (`7 nm`) / `~0.48 mm²` (`3 nm`)** Dual-Mode controller pairs with three physically compliant `1×` Regime-1 (`1 TB/s`) CPU codec options (**`#5c D2` MUST run at `0.70 V` on I/O Chiplet, NEVER `0.50 V`**):

| CPU Silicon Tier (3 nm, Strict R1 `1 TB/s`) | Codec Area / Stack | Vdd / Corner | `512 B` Decode | DDR5 `Fit / 1× / 2× / 3×` (`ΔEDP @ 2×`) | CXL 3.0 `Fit / 1× / 2× / 3×` (`ΔE / ΔEDP @ 2×`) | `<0.95×` (`168` cases) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **On-Chip Hero: `#1 U0`** (`U0_K2_1L`) | `~7.5 mm²` (`45 mm²`/6-stk) | `0.70 V` SLVT | `14 ns` | `1.021 / 1.128 / 1.151 / 0.997×` (**`-24.1%`**) | `1.192 / 1.969 / 1.519 / 1.019×` (`-32.9% / -55.9%`) | `4 / 168` (`97.6%`) |
| **HBM4 Base-Die Hero: `#5a D1`** (`D1_K2_2L_6KB`) | `~46 mm²` (`<65 mm²` usable) | `0.50 V` LVT `90°C` | `42 ns` | `1.021 / 1.139 / 1.143 / 1.042×` (`-23.3%`, `<=15W`) | `1.192 / 1.951 / 1.516 / 1.138×` (`-32.8% / -55.7%`) | **`3 / 168` (`98.2%`)** |
| **I/O-Chiplet Hero: `#5c D2`** (`D2_Dense_1L_HFV3`) | `~40 mm²` (`~80 mm²`/2-stk IOD) | **`0.70 V` SLVT** | `30 ns` | **`1.021 / 1.145 / 1.160 / 1.085×`** (`-20.2%`) | **`1.191 / 2.076 / 1.575 / 1.259×`** (**`-31.9% / -56.7%`**) | `4 / 168` (`97.6%`) |
| *Prior Ref: Compresso `64 B` BPC (`512`-MTC, `-2.4%`)* | *`~0.3 mm²`* | *`0.70 V`* | *`8 ns`* | *`0.917 / 1.110 / 1.025 / 1.095×`* | *`1.155 / 1.399 / 1.142 / 1.249×`* | *—* |
| *Prior Ref: HyComp `64 B` Line-Tag (`512`-MTC, `-12.8%`)* | *`~0.7 mm²`* | *`0.70 V`* | *`10 ns`* | *`0.917 / 1.077 / 1.067 / 1.049×`* | *`1.155 / 1.550 / 1.296 / 1.259×`* | *—* |

*Note: All numbers are zero-shortcut verified (`CPU_HBM_DRAM_CACHE_STRICT_R1_REPORT.md` & `CPU_HBM_DRAM_CACHE_3WALL_DUALMODE_REPORT.md`): strict `-4.0%` total HBM metadata/slab-tail deduction, `+4 B` in-slab back-pointer in payload, real finite `512`-entry MTC, strictly serial `4B+1B` HBM tag reads on MTC miss, real staggered dirty chunk flush, and strict `1 TB/s` R1 codec + North bus caps.*

---

## 3. Detailed Microarchitecture & RTL Blocks to Add to `pc_hbm3e_ctrl_cap_bw.v`

### 3.1 Physical Address & `64 MB`-Chunk Partitioning
- A `36 GB` HBM3E stack (`32` PCs × `1.125 GB/PC`) is partitioned into **`576` independent `64 MB` chunks** (`18` chunks/PC, `1,024` `64 KB` `zsmalloc` slabs per chunk).
- **Per-PC Mode Table:** `18 × 2`-bit register (`36` bits/PC) holding `chunk_mode[1:0]` (`00` = `1w_64B + SD`, `01` = `Q4_64T_512B`, `10` = GPU Flat `4 KB`, `11` = Pass-Through) plus a `1`-bit `chunk_draining` flag per chunk.
- **Static OS/VM Override CSR:** Optional `36`-bit CSR mask allowing firmware/OS to pin specific `1 GB` physical zones statically (`0` runtime switches/flushes).
- **Chunk Mapping:** Contiguous `4 KB` pages map to a single chunk (`chunk_id`) in both `mode=00` and `mode=01` so every `64 B` line of a `4 KB` page resides in the same chunk.

### 3.2 `Q4_64T_512B` Associative Tag Array (In-HBM DRAM, `3.13%` Capacity) & `512 KB` On-Chip MTC
- **Set Geometry (`32 KB` Physical Data Budget / Set, `1.18 M` Sets / Stack):**
  - Supports up to **`8` uncompressed `4 KB` ways** OR up to **`64` compact compressed/sparse `4 KB` tag slots** per set (eliminates `max_tags=32` tag starvation on sparse `512 B`-sectored workloads!).
  - **Two-Stage Compact Tag Layout in Same HBM Row (`1,024 B` / `32 KB` set = `3.13%` of HBM):**
    1. **Compact Hash-Tag Match Vector (`128 B` = `4` HBM bursts):** `64` slots × `2 B` (`1b` valid + `15b` page-tag hash) co-located in the same HBM row as the set's hot uncompressed ways.
    2. **Matched Way Descriptor (`16 B`, read in `1` HBM burst ONLY on match):** Full remaining tag bits, `8b` `valid_mask` (`512 B` subsectors), `8b` `dirty_mask`, `2b` `state` (`00`=`WAY_UNCOMP`, `01`=`WAY_COMP`, `10`=`WAY_ZERO`), `1b` `incomp_bypass`, `6b` LRU rank, and `zsmalloc` slab-slot pointer + per-sector burst count (`sub_bursts[0..7]`).
- **On-Chip Metadata/Tag Cache (MTC): `16 KB / PC` (`512 KB / stack`, `4`-way LRU):**
  - Upgrade existing `9.125 KB/PC` MTC to **`16 KB/PC`** (`512` `32 B` entries/PC = `16,384` `4 KB` page entries/stack = `64 MB` hot working set).
  - **MTC Hit:** `2 ns` SRAM lookup → direct HBM data read (`2` bursts for `WAY_UNCOMP`, `cb` bursts for `WAY_COMP`) or immediate backing-tier miss/bypass!
  - **MTC Miss:** Strictly serial `4`-burst (`128 B`) compact hash-tag vector read from HBM; if matched, `1`-burst (`32 B`) descriptor read → install into MTC → issue data read; if missed, issue backing-tier fetch/bypass.

### 3.3 Lazy-Victim Compression Policy & `K=16` `zsmalloc` Compaction Hook
- **Hot Uncompressed Insertion (No-Reheat):**
  - Promoted `512 B` sectors install directly in `WAY_UNCOMP` (`phys_bytes += 512`, `0 ns` decode on hot hits!).
  - Cold `WAY_COMP` hits decode the demanded `512 B` chunk into the **`16 KB/PC` DBC** and stay `WAY_COMP` (NO reheat-to-uncomp, avoiding ping-pong churn).
- **Eviction & Lazy-Victim Priority (BUG-04 Clean!):**
  - When a set lacks physical bytes (`used + need > 32 KB`) or tag slots (`valid_cnt >= 64`):
    1. **Stale / Incompressible LRU First:** If the global LRU way is `WAY_UNCOMP` with `incomp_bypass == 1` and older than the oldest compressible `WAY_UNCOMP` way, **evict it directly** (writing back only dirty `512 B` sectors where `dirty_mask[s] == 1`) before compressing fresher pages!
    2. **Otherwise Compress LRU Compressible `WAY_UNCOMP` Victim:** Read its valid `512 B` sectors, run `#5c D2` / `#5a D1` / `#1 U0` encoder:
       - If compressed ratio `< 1.15×` (`comp_b >= 0.87 * valid_b`): stamp `incomp_bypass = 1` and keep uncompressed.
       - Else: allocate `K=16` `zsmalloc` `32 B`-burst slots (scoped inside the owning `64 MB` chunk!), transition way to `WAY_COMP`, and free `(valid_b - comp_b)` bytes back to the set.
    3. **Zero-Fill Reclaim (`WAY_ZERO`):** All-zero `512 B` write frees physical bytes immediately (`phys_bytes = 0`, `state = WAY_ZERO`, `2 ns` zero read hit).
- **`zsmalloc` Compaction & Back-Pointer Interlock:**
  - Every compressed `512 B` slot in a `64 KB` slab starts with a **`4 B` in-slab back-pointer** (`{set_idx, way_idx, sec_idx}` — already billed in `+4 B` chunk payload).
  - Maintain **`1 B` `live_count` per `64 KB` slab** (`1 KB` per `64 MB` chunk = `576 KB` in HBM = `0.0015%`).
  - When a size class accumulates two slabs with `live_count_A + live_count_B <= slots_per_slab`, a low-priority background `2`-to-`1` compactor copies live slots from Slab B → Slab A, follows each slot's `4 B` back-pointer to atomically update its `4 KB` tag descriptor (and MTC entry if resident), and frees Slab B.

### 3.4 On-Controller `16 KB/PC` `512 B` Decoded-Block Cache (DBC)
- **`16 KB / PC` (`512 KB / stack`)** `4`-way LRU write-back SRAM (`32` entries × `512 B` per PC; `0.18 mm²` @ `7 nm` / `0.10 mm²` @ `3 nm`).
- Checked on every `WAY_COMP` read AND write hit (coalescing consecutive `64 B` accesses within a decoded `512 B` chunk in `2 ns` without re-decoding!). Invalidated on page eviction or chunk drain.
- **Unified `64 B` Bypass SRAM is DROPPED** (verified only `3.7%` hit rate behind CPU LLC).

### 3.5 Inner Loop: `16 KB` `2`-Bit Counting Miss-Bypass Filter + `10`-Bit `PSEL` Set-Dueling (`~150` Gates)
- **`64K`-entry `2`-bit saturating counter table (`16 KB` SRAM total = `512 B/PC`):** Indexed by `hash(blk512_id)` in `Q4` or `hash(line64_id)` in `1w_64B`; right-shifts all counters by `1` every `128K` filter accesses (aging).
- **`10`-bit `PSEL_K` (`0..1023`, init `512`):** `~3.1%` Leader sets fixed at `K=1` (always promote) vs. `~3.1%` Leader sets fixed at `K=4` (bypass `64 B` directly from DDR5/CXL until 4th miss promotes `512 B` into HBM). Increments by `backing_bytes / 64` on `K=1` leader, decrements on `K=4` leader. Followers use `K=4` when `PSEL_K >= 512`, else `K=1`. **Zero flush required!**

### 3.6 Outer Loop: `~700`-Gate 3-Wall Hardware Roofline Chunk Set-Dueling + Staggered `64 MB`-Chunk Drain
- **Leader Chunks (`2 / 576 = 0.35%` of HBM):**
  - `chunk 0` permanently locked in `mode = 2'b00` (`1w_64B + SD`).
  - `chunk 1` permanently locked in `mode = 2'b01` (`Q4_64T_512B`).
  - `chunks 2..575` (`574` Followers) default at reset to **`mode = 2'b01` (`Start Q4`)** and track `target_mode`.
- **Per-Leader Accumulators (48-access window, `~700` gates total across stack):**
  - Track per leader `m ∈ {0, 1}`: `lat_sum` (uncongested service latency, charging `1.5×` weight on `WAY_COMP` DBC-miss decode latency + real serial tag-read latency), `hbm_bytes_sum` (ALL HBM bursts including tag reads, lazy compression, and evictions!), `bk_rd_bytes_sum`, `bk_wr_bytes_sum`, and `acc_cnt`.
  - Measure **`MLP_live`** directly from the controller's live average in-flight read-queue depth divided by active cores (clamped `[2.0, 32.0]`).
  - Every `48` accesses on both leaders, compute the **3-Wall Hardware Roofline** (fixed-point shift/multiply):
    - `lat_wall_m = (lat_sum_m / 48) / MLP_live`
    - `hbm_wall_m = (N_cores * (hbm_bytes_sum_m / 48)) / 640 GB/s`
    - `bk_wall_m  = (N_cores * max(bk_rd_bytes_sum_m, bk_wr_bytes_sum_m) / 48) / BW_backing` *(CSR-configured: `256 GB/s` DDR5 or `64 GB/s` CXL 3.0)*
    - `cost_m     = max(lat_wall_m, hbm_wall_m, bk_wall_m)`
  - **`9`-bit Saturating `PSEL_MODE` (`0..511`, init `256`):**
    - Relative advantage `rel = (cost_0 - cost_1) / max(cost_0, cost_1)`. If `|rel| > 3%`, update `PSEL_MODE = clamp(0, 511, PSEL_MODE + round(16 * rel))`.
    - Hysteresis: `PSEL_MODE >= 280 → target_mode = 2'b01 (Q4)`; `PSEL_MODE <= 232 → target_mode = 2'b00 (1w_64B)`.
- **Staggered Background `64 MB`-Chunk Dirty-Drain FSM (Zero Global Stall!):**
  - When `target_mode` flips, a per-chunk dwell cooldown (`>= 32K` accesses) prevents ping-ponging.
  - Drain **at most `1` follower chunk at a time** (staggered across `574` chunks):
    1. Set `chunk_draining[ch] = 1` (incoming misses to `ch` bypass directly to DDR5/CXL at `64 B`; hits to not-yet-drained lines still serve normally).
    2. Walk valid tags in `ch`; for dirty lines/sectors (`dirty_mask != 0`), read from HBM (decompressing `WAY_COMP` via codec), write back to DDR5/CXL, and invalidate MTC/DBC entries for `ch`.
    3. Flip `chunk_mode[ch] = target_mode`, reset `ch`'s tag array & `zsmalloc` free lists (cold empty), clear `chunk_draining[ch] = 0`.
  - **Drain Cost:** `~10–15 MB` dirty data per `64 MB` chunk → **`~50 µs` on `256 GB/s` DDR5** or **`~190 µs` on `64 GB/s` CXL 3.0** while the other `575` chunks operate at full speed (`< 1%` overhead over a `100 ms` epoch).

---

## 4. Silicon Area & HBM Metadata Budget (Per `36 GB` Stack = `32` PCs)

| Component | SRAM Size (`Stack` / `Per-PC`) | `7 nm` ASAP7 Area (`1.20×` Halo) | `3 nm` N3 Area | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Hardened `pc_hbm3e_ctrl_cap_bw` base + `BeatBuf` | `256 KB` BeatBuf + `292 KB` old MTC | `0.678 mm²` | `~0.30 mm²` | Already closed `0` DRC (`%50`) |
| **MTC Upgrade (`9.125 → 16 KB/PC`)** | `+220 KB` (`512 KB` total) | `+0.080 mm²` | `+0.04 mm²` | `16,384` `4 KB` tags/stack |
| **`512 B` DBC SRAM (`16 KB/PC`)** | `512 KB` (`16 KB/PC`) | `+0.180 mm²` | `+0.10 mm²` | Write-back `4`-way LRU |
| **`2`-Bit Counting Miss-Bypass Filter** | `16 KB` (`512 B/PC`) | `+0.006 mm²` | `+0.003 mm²` | `64K` × `2b` |
| **New DRAM-Cache + 3-Wall Roofline + Drain FSM** | `36b`/PC mode regs + `~850` gates | `+0.080 mm²` | `+0.04 mm²` | `~15–20%` ctrl logic delta |
| **TOTAL Controller + ALL On-Chip Arrays** | **`1.28 MB` total SRAM** | **`~1.02 mm²`** | **`~0.48 mm²`** | **`3.0%` of `16 mm²` HBM3E PHY** |
| **In-HBM DRAM Metadata Overhead** | — | **`4.0%` of `36 GB`** | **`4.0%` of `36 GB`** | `3.13%` `64T` tags + `0.87%` slab tails (`+4 B` back-ptrs in payload) |

---

## 5. Verification & Signoff Checklist for `%50` / `%54` / `%55`
1. **Backward Compatibility (`0` GPU Regressions):** All existing `T0..T11` + `zsmalloc` `Z1..Z3` + `mode=2'b10` GPU tests pass bit-exact (`0` X-prop, `0` errors).
2. **New CPU DRAM-Cache RTL & Post-Route Tests (`C1..C8`):**
   - `C1`: `mode=2'b00` (`1w_64B + SD`) inline-ECC hit/miss + `K=4` bypass + `codec_clk_en = 0`.
   - `C2`: `mode=2'b01` (`Q4_64T_512B`) `512 B` sub-sector miss inside resident `4 KB` tag (`8b` V/`8b` D update).
   - `C3`: Lazy-Victim compression trigger + `incomp_bypass` (`CR < 1.15×`) + stale/incomp-LRU eviction priority.
   - `C4`: `16 KB/PC` write-back DBC read/write coalescing + eviction invalidation.
   - `C5`: Two-stage HBM tag probe on MTC miss (`4B` hash vector + `1B` ptr read) + MTC refill.
   - `C6`: `zsmalloc` `4 B` back-pointer `2`-to-`1` background slab compaction + atomic tag/MTC update interlock.
   - `C7`: 3-Wall Roofline `9`-bit `PSEL` convergence (`hbm_wall` spike flips `Q4 → 1w_64B`; `bk_wall` win flips `1w_64B → Q4`).
   - `C8`: Staggered `64 MB`-chunk dirty-drain FSM (`chunk_draining` bypass, dirty `WAY_COMP` decode + writeback, clean cold transition, zero data loss!).
3. **Physical Signoff Target:** `0` DRC, `0` GRT overflow, timing closed at `1.20 GHz` (`0.70 V` SLVT `N=1`) and `0.342 GHz` (`0.50 V` LVT `N=3`) with `noisy_clk_io` jittered SDF-GLS passing `100%`.

---

## 6. Reference Audit Artifacts
- Strict Regime-1 Sufficiency (`4` Stage-4 CPU tiers): `/home/matt/compression/CPU_HBM_DRAM_CACHE_STRICT_R1_REPORT.md`
- 3-Wall Roofline Dual-Mode (`4/168` `<0.95×`, `97.6%` regression-free): `/home/matt/compression/CPU_HBM_DRAM_CACHE_3WALL_DUALMODE_REPORT.md`
- True-Tag v2 Zero-Shortcut Audit: `/home/matt/compression/CPU_HBM_DRAM_CACHE_TRUETAG_V2_DUALMODE_REPORT.md`
- Existing Hardened Controller Baseline (`%50`): `/home/matt/compression/HBM3E_1TBPS_IO_BANKING_REPORT.md`
- Stage-4 Realism Spec: `/home/matt/compression/POST_SIGNOFF_COSIM_SPEC.md`
