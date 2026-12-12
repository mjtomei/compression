# Handoff Brief: Holistic Cycle-Accurate Compressed HBM3E Architecture Characterization — Capacity, Latency, Bandwidth & System Energy on Real Memory Traces (`hbm-cap-sim`)

**From:** `%408` (Architecture / Signoff Coordinator) → **`hbm-cap-sim`** (new pane in `compression:9` `test` window)  
**Goal (updated directly by Matt):** Build and run a **holistic, cycle-accurate Compressed HBM3E Memory System Architecture Simulator** implementing our exact **Tri-Mode Design B (`64 KB` slab-packed `BTT` + `4`-way `MTC` + in-place/append + GC + `1`-bit zero/const bypass + `bypass=1` zero-expansion + Single-Rail `N`-Way Bank-Interleaved Sub-Controllers)** across our **21 clean real DynamoRIO LLC memory traces** (`legion-wsl:/home/matt/arch_sim/traces/*.llctrc` & `data/hbm_real_mem_pages/`) + **Llama-3 GPU VRAM** — measuring **ALL FOUR holistic system axes**:
1. **True Net Effective HBM3E Capacity (`×`)** (waterfall: raw ratio → `32 B` rounding → `BTT` → slab frag + GC),
2. **Cycle-Accurate End-to-End Memory Latency (`ns` — mean, p50, p95, p99)** (per-PC/per-bank DRAM row-buffer & bank-group timing + bus queueing + `MTC` miss serialization + exact codec pipeline depth + GC contention),
3. **Cycle-Accurate Measured Bandwidth (`GB/s` & `×` Amplification)** (trace-paced AND saturated high-MLP load curves + `N = 1/2/3/6` bank-group interleaving efficiency), AND
4. **Holistic System-Level Memory Energy (`pJ/logical bit` & total system `W` @ `1 TB/s`)** (real 7 nm compressor + `N`-way controller energy at `0.70/0.55/0.50/0.45 V` + actual HBM3E DRAM/PHY/I/O energy on reduced physical bursts + `BTT`/GC traffic + HBM refresh/stack power savings — quantifying exact system-level energy breakeven vs. uncompressed HBM3E!)

across all 5 locked Pareto models (`#1 U0`, `#5a D1`, `#5c D2`, `#6a D3`, `#7 D5`) vs. `LZ4`, `zstd -3`, `zstd -19`, **Consumer Pass-Through (`mode = 00`)**, and **Uncompressed HBM3E**!

---

## 1. Dedicated Compute Host — `legion-wsl` (100% Free!)

* Both `%6` (RTX 3080 ML) and `%433` (SPICE transient) are **100% DONE** — **`legion-wsl` (`RTX 3080 GPU` 100% free; `10/20` CPU cores currently free while `%437` finishes one short D2 macro route, so cap parallel CPU workers at `≤ 8` threads until `openroad` clears, then full speed; `12+ GB` free RAM)!**
* All `22` raw `.llctrc` chronological memory-access traces (`6.9 GB`, `1.2M` real LLC misses/writebacks per workload with `instr_count`, `line_addr`, `flags` [read/write/writeback], `data[256]`) live on `legion-wsl:/home/matt/arch_sim/traces/*.llctrc` (drop dead `100%`-zero `npb_mg` → `21` clean workloads: `20` non-crypto + `crypto_aes_sha256`!).
* All trained Stage 1 & Stage 2 clean real-memory-trace checkpoints, `sp65` `.npz` packs, and master JSON live in `/home/matt/compression/results/hbm_phy_7nm_memtrace_*` (and `legion-wsl` — check [HBM_PHY_7NM_MEMTRACE_PARETO_REPORT.md](file:///home/matt/compression/HBM_PHY_7NM_MEMTRACE_PARETO_REPORT.md) & [results/hbm_phy_7nm_memtrace_pareto_results.json](file:///home/matt/compression/results/hbm_phy_7nm_memtrace_pareto_results.json)).
* Exact Design B hardware spec & latencies live in [HBM3E_1TBPS_IO_BANKING_REPORT.md](file:///home/matt/compression/HBM3E_1TBPS_IO_BANKING_REPORT.md) & [results/hbm3e_1tbps_io_banking_signoff.json](file:///home/matt/compression/results/hbm3e_1tbps_io_banking_signoff.json).

---

## 2. Exact Design B Compressed HBM3E System Model (`hbm_sys_sim/sim_compressed_hbm3e.py`)

Model the **exact hardware microarchitecture** of our taped-out Tri-Mode Design B controller (`pc_hbm3e_ctrl_cap_bw`):

1. **HBM3E Geometry & Interleaving:**
   * `32` independent Pseudo-Channels (`PC = (page_addr) & 31` or standard `4 KB`/PC stripe), **`32 B` atomic BL8 burst** (`256`-bit), `31.25 GB/s` sustained per PC (`1.0 TB/s` total), HBM `tRCD+tCL ≈ 35 ns`, `tRP ≈ 15 ns`.
2. **Design B `64 KB` Slab Allocator & `BTT` Storage Accounting:**
   * Physical HBM divided into **`64 KB` slabs (`2,048 × 32 B` bursts/slab)** aligned to DRAM row boundaries.
   * Each logical block (`4 KB` = `128` bursts, or `512 B` = `16` bursts) compresses to exact **`len_bursts = ceil((comp_bytes + hdr_bytes) / 32)`** (`4 B` hdr for `4 KB`, `2 B` hdr for `512 B`).
   * **Zero/Constant-Page 1-Bit Hardware Bypass:** If a block is all-zero or constant `uint32` word (detectable in 1 cycle during ingest!), `len_bursts = 0` (`0` HBM data bursts written/read — stored strictly in the `BTT` descriptor!). Report **BOTH**:
     * **(A) Clean Non-Trivial Capacity** (all-zero/const pages stripped — purely measuring neural/classical compression + `32 B` quantization + `BTT` + slab fragmentation + GC!), AND
     * **(B) Full Realistic Workload Capacity** (all real trace pages including `1`-bit zero/const bypass — showing the true end-to-end DRAM footprint reduction!).
   * **Incompressible Bypass (`bypass = 1`):** If `len_bursts > max_comp` (`126` for `4 KB`, `15` for `512 B`), store raw (`128` or `16` bursts, `0` expansion!).
   * **Exact `BTT` Footprint in HBM:** `4 B` per logical block (`0.098%` of logical capacity in `4 KB` mode; `0.781%` in `512 B` mode), counted **directly against net physical HBM used**!
3. **Exact Dynamic Write/Update, Slab Fragmentation & Background Compaction (GC):**
   * Replay the **real chronological read/write/writeback access stream** from all `21` `.llctrc` traces (`1.2M` events each, grouped to `4 KB` / `512 B` transactions with realistic dirty-writeback size changes from actual per-page measured compressed byte counts!):
     * **First write:** Bump-allocate `len_bursts` in the PC's open `64 KB` slab (if `offset + len_bursts > 2048`, seal current slab — counting tail-slack internal fragmentation! — and open a new slab).
     * **Overwrite (`new_bursts <= old_bursts`):** **Overwrite in-place** (`0` slab allocation; unused `old_bursts - new_bursts` becomes internal slack unless updated!).
     * **Overwrite (`new_bursts > old_bursts`):** Append to active slab bump pointer, increment old slab's `dead_bursts += old_bursts`.
     * **Background Slab Compaction (GC):** When any sealed slab reaches `dead_bursts / 2048 >= gc_thresh` (simulate `50%` default + sensitivity sweep `25% / 50% / 75%`!), compact live blocks out of the slab and reclaim the `64 KB` slab — tracking **exact GC read/write traffic (Write Amplification `WA`)** and **steady-state live-occupancy + slab overhead (`physical_HBM_bytes / logical_HBM_bytes`)**!
4. **Exact On-Die `MTC` Cache Simulation (`4 KB`, `8 KB`, and `16 KB` / PC, 4-Way LRU) + Single-Rail `N`-Way Bank-Interleaved Sub-Controller Sweep (`N = 1/2/3/6`):**
   * **Locked Architecture Decision (Matt):** To avoid dual-rail PDN / level shifters while sustaining full `1.0 TB/s` at sub-nominal voltages (`0.70 V` → `N = 1`, `0.55 V` → `N = 2`, `0.50 V` → `N = 3`, `0.45 V` → `N = 6`), each Pseudo-Channel uses `N` identical bank-interleaved copies of our hardened `256 b` `pc_hbm3e_ctrl_cap_bw` across the `16` DRAM banks/PC (each sub-controller owning `16 / N` banks and its own local `MTC` slice — e.g. `4 KB` per sub-controller, or shared/fixed total `MTC` budget `4/8/16 KB` per PC partitioned across `N` bank groups).
   * Each `32 B` `BTT` fetch loads **`8` contiguous descriptors** (`32 KB` coverage in `4 KB` mode, `4 KB` in `512 B` mode).
   * Replay the real chronological `1.2M`-access streams across all `21` workloads and measure:
     * Exact **`MTC` hit rate (%)** per workload and mean (`4 KB` vs `512 B` mode, `4 KB / 8 KB / 16 KB` MTC size, AND **`N = 1 / 2 / 3 / 6` bank-interleaved sub-controller partitioning** both at fixed `4 KB`/sub-ctrl and fixed total MTC/PC!),
     * Exact **metadata HBM bandwidth overhead (%)** (`BTT` miss fills + dirty `BTT` writebacks),
     * Exact **effective HBM pin bandwidth amplification (`×`)** (logical host bytes / total physical HBM pin bytes including `32 B` burst rounding + `BTT` misses + GC traffic!),
     * Exact **average memory access latency (`ns`)** vs. uncompressed HBM3E (`~35 ns`) and vs. **Consumer Pass-Through (`+0.83 ns`)**!
5. **Cycle-Accurate Per-PC / Per-Bank HBM3E DRAM Timing & Queueing Model (Fast C++17 / Numba / Cython Kernel!):**
   * **DO NOT approximate latency with static formulas!** Build a true **cycle-accurate discrete-event / cycle-stepped HBM3E memory controller + DRAM bank simulator** (compile a fast `-O3` C++17 engine driven by Python so replaying `1.2M` events × `21` traces × all configs takes seconds, not hours!):
     * **Exact HBM3E DRAM Geometry & JEDEC Timing (`1.2 GHz` controller / `9.6 Gbps` HBM3E):**
       * `32` Pseudo-Channels × `16` DRAM banks/PC (`4` bank groups × `4` banks/BG), `2 KB` DRAM row page size per bank.
       * Exact bank state machine tracking `open_row[pc][bank]`, `bank_free_ns`, `bg_last_access_ns`, `pc_data_bus_free_ns`, `pc_cmd_bus_free_ns`, `pc_last_dir` (`RD`/`WR`), and periodic **`tREFI = 3.9 µs` / `tRFC = 260 ns`** all-bank/per-bank refresh!
       * Exact JEDEC HBM3E timing parameters: `tCL = 14 ns` (row-buffer HIT), `tRCD = 14 ns` (row ACTIVATE), `tRP = 14 ns` (PRECHARGE), `tRAS = 28 ns`, `tCCD_S = 1.67 ns` (diff bank group), `tCCD_L = 3.33 ns` (same bank group), `tRTW = 4.0 ns`, `tWTR = 5.0 ns`, burst data transfer = `len_bursts × (32 B / 31.25 GB/s)` (`1.024 ns` per `32 B` burst at `1.0 TB/s` PC rate, or scaled by `f_ctrl(Vdd)` & `N` sub-controllers!).
     * **Exact End-to-End Request Critical Path (Cycles & `ns`, reporting `mean`, `p50`, `p95`, `p99`!):**
       * **Arrival:** Replay chronological `.llctrc` `instr_count` deltas across realistic **load / memory-intensity sweep** (e.g., `1×` trace-paced, plus **`25% / 50% / 75% / 90% / 100%` offered HBM bandwidth saturation sweep** to expose true queueing latency vs. bandwidth curves!).
       * **Controller + `MTC` Stage:** `1` cycle (`0.83 ns` @ `1.20 GHz`) for `MTC` hit; on `MTC` miss, schedule a real `1`-burst (`32 B`) `BTT` read through the exact HBM3E bank/bus scheduler BEFORE issuing the data read (fully capturing serialized `BTT` miss latency + bank contention!).
       * **Data Burst + Queueing Stage:** Schedule exact `len_bursts` (`0` for `1`-bit zero/const bypass, `1..126` for compressed `4 KB`, `128` for raw `4 KB`; `1..15` / `16` for `512 B`) on the target PC/bank — directly measuring how shorter compressed bursts slash DRAM data-bus occupancy, row conflicts, and queueing delay!
       * **Exact Hardened Codec Pipeline Latency (`0.70 / 0.55 / 0.50 / 0.45 V`):** Add exact silicon-verified codec latency from our hardened macros (`%8` / `%436` / `%437` / `%433`):
         * Consumer Pass-Through (`mode = 00`): **`+0.83 ns` (`1` cycle @ `1.20 GHz`)**, `0` MTC/codec stall.
         * Compressed `512 B` & `4 KB` (`U0 / D1 / D2 / D3 / D5`): exact pipeline stages (`w1 p4` + `exactnorm p6` + `head p4` + `softmax p10` + `tans4b p7` = `31` stages + buffer/inter-stage regs ≈ `36–40` cycles for `1L` `U0/D2/D3/D5`, `~55` cycles for `2L` `D1`, plus block serialization / store-and-forward bursts as wired in Design B!) scaled by real `f_clk(Vdd)` at `0.70 / 0.55 / 0.50 / 0.45 V`!
       * **Background GC Contention:** Schedule real GC slab-compaction reads & writes into the exact same HBM3E bank/bus queues (at lower priority than demand reads) so GC queueing interference is **measured directly, not guessed**!
     * **Single-Rail `N`-Way Bank-Interleaved Sub-Controllers (`N = 1/2/3/6`):** Explicitly simulate `N` sub-controllers per PC (`0.70 V: N=1`, `0.55 V: N=2`, `0.50 V: N=3`, `0.45 V: N=6`), each owning `16 / N` DRAM banks and its partitioned `MTC` slice — measuring both bank-group load imbalance and `MTC` hit-rate delta!

6. **Holistic System-Level Memory Energy & Power Characterization (`pJ/logical bit` & Total `W` @ `1 TB/s`):**
   * Combine **actual HBM3E DRAM + Base-Die PHY + Interposer I/O energy** with **our real taped-out 7 nm compressor + `N`-way controller energy** across **`0.70 V`, `0.55 V`, `0.50 V`, and `0.45 V`**:
     * **HBM3E Physical Energy Model (standard JEDEC HBM3E literature breakdown, explicitly documented & sensitivity-swept at `3.5`, `4.0`, and `4.5 pJ/physical bit`):**
       * Row ACT + Precharge energy (`E_ACT` per row miss, directly driven by our cycle-accurate bank row-hit/miss counter!),
       * DRAM array RD/WR + TSV + PHY + interposer I/O toggle energy (`pJ/physical bit` × exact physical bursts transferred, including `32 B` rounding + `BTT` miss fetches/writebacks + GC compaction reads/writes!),
       * Background HBM3E refresh & standby power (`IDD2N`/`IDD5B`, `~5–8 W` per `36 GB` HBM3E stack) amortized per logical GB — **explicitly showing both fixed-stack power AND capacity-normalized power** (where `2.2–3.2×` effective capacity replaces `2–3` HBM3E stacks with `1` stack!).
     * **Real 7 nm Compressor + Tri-Mode Design B Controller Energy (from `%8`, `%436`, `%437`, `%433`):**
       * Report BOTH **OpenSTA signoff energy** AND **real BSIM4 SPICE calibrated energy (`0.80×` OpenSTA from `%433` Exp 2)** across `0.70 / 0.55 / 0.50 / 0.45 V` (`U0`: `4.63 → 2.03 pJ/b` OpenSTA / `1.62 pJ/b` SPICE @ `0.50 V`; `D1`: `11.2 → 4.97`; `D2`: `28.5 → 12.7`; `D3`: `104 → 46.3`; `D5`: `347 → 154`; plus `N = 1/2/3/6` single-rail controller `0.104 / 0.064 / 0.053 / 0.043 pJ/b`; Consumer Pass-Through = `0.015 pJ/b`!).
       * **Zero/Const Bypass Energy Savings:** `1`-bit zero/const pages bypass both the neural codec AND HBM data bursts!
     * **Key Output:** Exact **Net System Energy (`pJ/logical bit`)** and **Total System Power (`W` @ `1 TB/s` delivered)** vs. Uncompressed HBM3E — pinpointing exactly where compressed HBM3E is **NET ENERGY-SAVING** (e.g., `U0 @ 0.50 V / 0.45 V`!), where it is energy-neutral, and the exact `pJ/b` vs. `Capacity (×)` vs. `Latency (ns)` vs. `BW (TB/s)` Pareto frontier!

7. **Three Physical Architectural Placements Simulated End-to-End (Requested Directly by Matt!):**
   * Explicitly model and compare **ALL THREE** physical placement architectures inside the exact same cycle-accurate latency, bandwidth, and energy simulator:
     1. **Placement A — On-Chip (Compute SoC Die, Upstream of `2.5D` HBM PHY):**
        * **Datapath:** `Compute/LLC → [Compressor + Design B Ctrl] → 2.5D Interposer PHY (COMPRESSED) → HBM Base Die & TSVs (COMPRESSED) → HBM DRAM Banks`.
        * **Cycle-Accurate Timing:** `+0 ns` extra interconnect hop; BOTH the `2.5D` interposer data bus (`31.25 GB/s`/PC) AND DRAM banks carry **compressed `len_bursts`** → multiplies **effective HBM interposer pin bandwidth (`~1.8–2.5×`)** and slashes interposer + DRAM queueing!
        * **Energy:** Saves **BOTH** `2.5D` Interposer HBM PHY energy (`~1.0 pJ/b`) **AND** HBM TSV + DRAM core + ACT energy (`~3.0 pJ/b`, total `~4.0 pJ/physical bit` saved on eliminated bursts) + capacity-normalized HBM stack refresh savings!
        * **Feasible Models (Reticle-Constrained):** `U0`, `D1`, `D2` (`3 nm`).
     2. **Placement B — HBM Logic Base Die (Transparent Drop-In Stack, Downstream of `2.5D` HBM PHY):**
        * **Datapath:** `Compute/LLC → 2.5D Interposer PHY (UNCOMPRESSED, 1.0× standard HBM interface!) → [HBM Base Die: Compressor + Design B Ctrl] → HBM TSVs & DRAM Banks (COMPRESSED)`.
        * **Cycle-Accurate Timing:** `+0 ns` extra UCIe hop, **BUT** explicitly model the **two separate buses**: (i) the `2.5D` interposer bus transfers **uncompressed** logical bursts (`128` bursts for `4 KB`, `16` for `512 B` — so interposer pin BW remains capped at `1.0× = 1.0 TB/s`, exposing exact interposer queueing at high load!), while (ii) the internal DRAM TSVs + `16` DRAM banks/PC transfer **compressed `len_bursts`** (slashing DRAM bank occupancy, row conflicts, and internal refresh contention, and delivering the full **`2–3×` net capacity**!). Note `~90°C` stacked-die thermal leakage margin (`+10–15%` static leakage note).
        * **Energy:** Pays full uncompressed `2.5D` Interposer PHY energy (`~1.0 pJ/logical bit`), while saving **HBM TSV + DRAM core + ACT energy (`~3.0 pJ/physical bit`)** on compressed bursts + capacity-normalized stack refresh savings!
        * **Feasible Models (`~121 mm²` Base Die):** `U0` (`7 nm` & `3 nm`), `D1` (`7 nm` & `3 nm`), `D2` (`3 nm`).
     3. **Placement C — Disaggregated I/O Chiplet (Between Compute Die via UCIe D2D and HBM3E via `2.5D` Interposer):**
        * **Datapath:** `Compute/LLC → UCIe Die-to-Die Link (UNCOMPRESSED, +4.0 ns RT latency [2.0 ns/dir], ~0.50 pJ/logical bit) → [I/O Chiplet: Compressor + Design B Ctrl] → 2.5D Interposer PHY (COMPRESSED) → HBM TSVs & DRAM Banks (COMPRESSED)`.
        * **Cycle-Accurate Timing:** Adds realistic UCIe D2D round-trip latency (`+4.0 ns`, sensitivity `+3.0 / +4.0 / +6.0 ns`) and wide UCIe link bandwidth (`≥ 2.5 TB/s` non-bottlenecking to HBM), while **BOTH** the `2.5D` HBM interposer bus AND DRAM banks carry **compressed `len_bursts`** → **still multiplies effective HBM3E stack pin bandwidth by `~1.8–2.5×`**!
        * **Energy:** Pays uncompressed UCIe D2D energy (`~0.50 pJ/logical bit`), while saving **BOTH** `2.5D` HBM PHY (`~1.0 pJ/b`) **AND** HBM TSV + DRAM core (`~3.0 pJ/b`) on eliminated bursts + stack refresh savings!
        * **Feasible Models (Zero Compute-Die Reticle Overhead):** **ALL 5 (`U0`, `D1`, `D2`, `D3`, `D5`)** — uniquely unlocking `D3` (`3.21×` Intra / `2.19×` Inter) & `D5` (`3.44×` Intra)!

8. **Models & Baselines Evaluated (Both `4 KB` & `512 B` Modes, Both Intra & Inter-Workload Unseen):**
   * Uncompressed HBM3E (`1.00×` baseline for each placement!), **Consumer Pass-Through (`mode = 00`)**, `LZ4`, `zstd -3`, `zstd -19`,
   * **`#1 U0_K2_1L`**, **`#5a D1_K2_2L`**, **`#5c D2_1L_HFV3`**, **`#6a D3_1L_d162`**, **`#7 D5_1L_d384`** (use exact per-page bit-exact compressed byte distributions from our real checkpoints on `legion-wsl` RTX 3080 — fast, takes `< 3 min` to dump exact per-page byte sizes if not already saved in JSON — plus **Llama-3 GPU VRAM** `297 MB` weights + `8.1 MB` KV cache!).

---

## 3. Deliverables & Reporting

1. **Cycle-Accurate Simulator Code:** `/home/matt/compression/hbm_sys_sim/sim_compressed_hbm3e.py` + fast compiled C++17 engine (`hbm_sys_sim/hbm3e_cycle_sim.cpp`)
2. **Structured JSON:** `/home/matt/compression/results/hbm3e_compressed_capacity_bw_sim.json` (per-workload & aggregate `avg20` / `avg21` + Llama-3 VRAM across all 4 holistic axes:
   - **Capacity:** raw ratio → `32 B` burst rounding → `BTT` → slab frag + GC → **TRUE net HBM3E capacity (`×`)**;
   - **Cycle-Accurate Latency (`ns`):** `mean`, `p50`, `p95`, `p99` + exact latency breakdown (`queueing`, `MTC/BTT miss`, `HBM DRAM row/burst`, `codec pipeline`, `GC interference`) across trace-paced & `25/50/75/90/100%` load sweep;
   - **Cycle-Accurate Bandwidth:** delivered host `GB/s` & effective HBM pin BW amplification (`×`), `MTC` hit rate (`4/8/16 KB` & `N = 1/2/3/6` bank-interleaved sub-controllers), GC write amplification;
   - **Holistic System Energy:** `pJ/logical bit` & total system `W` @ `1 TB/s` combining HBM3E DRAM/ACT/PHY/I/O/refresh + real 7 nm compressor/controller across `0.70/0.55/0.50/0.45 V` [OpenSTA & `0.80×` SPICE], fixed-stack & capacity-normalized!).
3. **Report:** `/home/matt/compression/HBM3E_COMPRESSED_CAPACITY_BW_SIM_REPORT.md` (crisp holistic architecture report with capacity waterfall, cycle-accurate latency/tail & load-vs-latency tables, `N = 1/2/3/6` interleaving & `MTC` sweep, and system-level energy breakeven vs. Uncompressed HBM3E & Consumer Pass-Through — side-by-side for `4 KB` & `512 B`, Intra & Inter Unseen, plus Llama-3 VRAM!).
4. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.** Notify `%408` via `tmux send-keys -t %408` when complete!
