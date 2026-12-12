# Handoff Brief: Realistic HBM3E `1 TB/s` Codec Banking, Compressed Memory Layout, Translation Layer & Dual-Mode (`4 KB` / `512 B`) OpenROAD Physical Layout

**From:** `%408` (Architecture / Signoff Coordinator) → **`compression-io` (`%436`)**  
**Goal:** Strengthen our real-7 nm **`1 TB/s` HBM3E PHY area & energy signoff** by building and physically laying out **realistic HBM3E Pseudo-Channel codec banks** — including the **JEDEC HBM3E interface**, a **spec'd compressed HBM data layout + hardware address translation layer**, a **dual-mode `4 KB` (high compression) / `512 B` (low latency) controller**, and **real OpenROAD post-route silicon P&R** of a full pitch-matched Pseudo-Channel bank (`× 32 PCs = 1.0–1.2 TB/s`)!

---

## 1. Locked Technology, Constraints & Upstream Hardened Macros

* **Technology:** Strictly **real stock ASAP7 7 nm** (`SLVT/LVT/RVT`, `/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/`) + `%8`'s hardened `0`-DRC HBM-PHY leaf macros + commercial push-rule 7 nm SRAM (`6T HD 0.036 µm²/bit` at `≥ 0.55 V`; `8T 0.048 µm²/bit` at `0.45 V`; SPICE-verified energies in `fc_signoff/sram/sram_manifest.json`). **NO 3 nm scaling in the primary signoff numbers; NO Multi-Stream MoE queues/crossbar.**
* **Polite Compute Rule:** Always use **`<= 4` CPU threads** on `windows-wsl` (remember `ssh windows-wsl <<'EOF' ... EOF` heredoc syntax because `~/.ssh/config` sets `RemoteCommand`). Preserve all existing directories/JSONs untouched; put all new remote OpenROAD work under `/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/`.
* **Upstream Hardened Leaf Macros (ALREADY BUILT, `0` DRC, `0` verify errs, `0` banned stack-4):**
  * Manifest: `/home/matt/compression/results/hbm_phy_7nm_macros_hardened.json`
  * Remote root on `windows-wsl`: `/home/matt/eda/hetero_pr/hbm_phy_7nm_macros/`
    * `wg_w1_bitpar_p4_48x96`: `5,960 µm²` (`5,388 µm²` `LAT2P`), `373 ps` (`2.53 GHz` @ `0.70 V SLVT`), `9.19 pJ/cyc` (`7.94 pJ` `LAT2P`)
    * `wg_head_bitpar_p4_96x64`: `5,266 µm²` (`4,760 µm²` `LAT2P`; scaled `52/64` = `3,868 µm²`), `418 ps` (`2.27 GHz` @ `0.70 V SLVT`), `4.47 pJ/cyc` (`α=0.05` post-`ReLU²`!)
    * `blk_nibble_softmax_p4`: `1,642 µm²`, `1.85 pJ/cyc` (`816 ps` Stage-3 bottleneck — note `2×` interleaved or `p6` matches `2.27 GHz`!)
    * `blk_tans4b_p3`: `630 µm²`, `0.70 pJ/cyc` (`522 ps` / `1.84 GHz` @ `0.70 V SLVT`)
  * Also note `fc_signoff/sram/sram_manifest.json` (`SRAM8T_COPY4H_BANK_4H`: `1.81 pJ` read + `1.22 pJ` write for a `72 KB` 4-head bank @ `0.70 V`; `ROM_EMB_288`: `0.40 pJ` read @ `0.70 V`).
  * **Primary Target Model (`#1 U0_K2_1L_ExactNorm_1p5KB`, Pure In-Order Dense `E = 1`, `K = 2 B/cyc`):**
    * `48×96 → 2×52` (`14.6K` `sp65` ternary params), `4.75 KB` 4-bit Lean ROM, `1.5 KB/stream` `128×2×(2,4)` Copy SRAM (`24 KB/lane` for `16` interleaved streams), `ExactNorm + ShiftRescale`.
    * Measured 29-file compression (`HBM_PHY_7NM_EXACTNORM_PARETO_REPORT.md`): **`4.193 bpb` (`1.91×`) @ 4 KB**, **`3.740` (`2.14×`, beats `zstd -19`!) on `Modern-7`**, **`4.349` (`1.84×`) @ 512 B**, **`4.511` (`1.77×`) @ 256 B**.
    * Pre-I/O-banking area estimate: **`7.4 mm²/TB`** (`FT 2.5σ`) / **`8.1 mm²/TB`** (`No-FT 4.8σ`) & **`2.12 pJ/b`** @ `0.70 V SLVT` (`2.27 GHz = 4.54 GB/s/lane`).
    * Secondary Pareto points to roll up analytically once the real PC wrapper overhead is measured: **`#3 D0_K2_2L`** (`48×96×96`, `23.8K`, `4.176 bpb`) and **`#5 D1_K2_2L`** (`96×192×192`, `75K` `BitSer CSE` + `6 KB` Copy).

---

## 2. Deliverable 1 — Realistic JEDEC HBM3E Interface & Pseudo-Channel Bank Architecture

Design the exact **HBM3E Stack → Pseudo-Channel (`PC`) → Codec Bank** mapping with **ZERO inter-channel crossbar**:

1. **HBM3E Physical & Logical Specs (JEDEC JESD238A / HBM3E 9.6 Gbps):**
   * **`16` Channels × `2` Pseudo-Channels = `32` independent Pseudo-Channels (`PC0..PC31`)** along an **`~11.0 mm`** PHY shoreline (`~15.5–16.5 mm²` total HBM3E PHY footprint → **`~344 µm` shoreline pitch per Pseudo-Channel!**).
   * **Per Pseudo-Channel (`PC`) bus:** `32`-bit DQ (`+4b` ECC/DMI) @ `9.6 Gbps/pin` DDR = **`38.4 GB/s` peak** (`31.25 GB/s` sustained @ `81%` bus efficiency → `32 × 31.25 = 1,000 GB/s = 1.0 TB/s`).
   * **Atomic HBM burst (`BL8`):** **`32 Bytes` (`256 bits`)** per PC transaction; `16` DRAM banks/PC, `1 KB–2 KB` row page.
   * **Host-side interface (per PC):** `256`-bit (`32 B`) wide AXI4 / NoC beat interface matching HBM `BL8` cadence (`~1.0–1.2 GHz` internal controller clock = `32–38.4 GB/s` per PC, or `512`-bit @ `600 MHz`).
2. **Per-PC Codec Bank Sizing (`U0_K2_1L` @ `2.27 GHz` = `4.54 GB/s/lane`, or `1.84 GHz` = `3.68 GB/s/lane`):**
   * **`7` or `8` `U0_K2_1L` lanes per Pseudo-Channel** (`7 × 4.54 = 31.8 GB/s` sustained, `8 × 4.54 = 36.3 GB/s` with `16%` headroom → `32 PCs × 7–8 = 224–256` lanes total!).
   * **16-stream interleaving across the `7–8` lanes** (hiding the `~15`-cycle `BitPar` + `softmax` + `tANS` decode feedback latency): specify cleanly how `32 B` HBM beats feed the lane input FIFOs (compress) and reassemble decoded `512 B` / `4 KB` blocks (decompress) **in-order per transaction** with deterministic per-lane arbitration (NO global reorder buffer across PCs!).
   * Show the exact **bandwidth-compression speedup** vs. uncompressed HBM3E (since compressed reads/writes only transfer `~52%–55%` as many `32 B` bursts on the HBM3E pins, `32` PCs deliver **`~1.84–2.14 TB/s` effective logical bandwidth** OR `1.0 TB/s` logical bandwidth at **`~52%` HBM pin utilization**!).

---

## 3. Deliverable 2 — Spec'd Compressed HBM Data Layout & Hardware Address Translation Layer

Specify BOTH the **memory layout in HBM3E DRAM** AND the **synthesizable hardware translation layer** inside each Pseudo-Channel controller:

1. **Dual-Mode Block Granularity (`mode_sel`: `0 = 512 B Low-Latency`, `1 = 4 KB High-Compression`):**
   * **Runtime Mode Control:**
     * Per-region `8`-entry Base/Mask Region Mode Table (CSR-programmed, e.g., latency-critical pointer/cache regions in **`512 B` mode**, bulk weights/KV/pages in **`4 KB` mode**) + optional per-request AXI `AWUSER/ARUSER` override.
     * Same physical `U0_K2_1L` codec hardware runs **both** modes identically — only the per-stream block-reset counter (`256` `K=2` steps for `512 B`, `2,048` steps for `4 KB`), bypass threshold (`480 B` / `4,064 B`), and translation metadata format change!
     * Quantify **exact mode-switch / latency vs. ratio tradeoff** (`512 B`: `4.349 bpb / 1.84×`, `~113 ns` decode latency; `4 KB`: `4.193 bpb / 1.91×` [`3.740 / 2.14×` on `Modern-7`], `~902 ns` serial or `~113 ns` with `8×` `512 B` sub-blocks / `~225 ns` with `4×` `1 KB` sub-blocks!).
2. **Compressed HBM3E Data Layout (Spec BOTH Tier-A Bandwidth-Only AND Tier-B Capacity+Bandwidth, and implement the full Tier-B hardware translation layer!):**
   * **Tier A — Direct-Mapped Bandwidth-Only Mode (Zero Fragmentation, Zero Compaction):**
     * Logical block stays at its natural aligned HBM base address; only `ceil(C_bytes / 32)` bursts are transferred on the HBM pins; `bypass=1` stores raw uncompressed bytes (`0` expansion!).
     * Metadata overhead: **`1 Byte` per `4 KB` page (`0.024%`)** or **`1 Byte` per `512 B` block (`0.195%`)** (`len_32B[6:0]`, `bypass[0]` — packed `32` metadata entries per `32 B` HBM metadata burst!).
   * **Tier B — Slab-Packed Capacity + Bandwidth Mode (Full Address Translation Layer):**
     * Divide each PC's HBM space into **`64 KB` physical slabs** (aligned to DRAM row boundaries for max row-buffer hit rate!), packing `32 B`-aligned variable-length compressed blocks sequentially inside active slabs.
     * **Block Translation Table (`BTT`):** Stored in reserved HBM region (`~0.10%` of HBM in `4 KB` mode, `~0.78%` in `512 B` mode); `32-bit` (or `48-bit` for 32 GB HBM3E) descriptor per logical block: `{slab_id, offset_32B, len_32B, mode_4k_512b, bypass, valid}`.
     * **On-Die Per-PC Metadata Translation Cache (`MTC`):** e.g., `4 KB–8 KB` 4-way set-associative SRAM per PC (`128–256 KB` across 32 PCs = **`~0.04–0.08 mm²` total** at push-rule 7 nm SRAM!). A single `32 B` HBM `BTT` miss fetch loads `8` contiguous block descriptors (`32 KB` spatial coverage in `4 KB` mode / `4 KB` in `512 B` mode → `> 95%` hit rate!).
     * **Write / Update & Compaction Path:**
       * Compress incoming `512 B` / `4 KB` write → if `new_len_32B <= old_len_32B`, overwrite in place (`0` allocation, update `len` in `MTC`/`BTT`); if `new_len_32B > old_len_32B` (or first write), append to the PC's open active `64 KB` slab bump-pointer, atomically update `MTC`+`BTT`, and increment the old slab's `dead_bursts` counter for background slab compaction when `dead_bursts > 50%`!
     * **Read Path (1-RTT on `MTC` hit):** Lookup `MTC` (1–2 cycles) → if `bypass=1`, stream raw directly to host (bypassing codec!); else issue exact `len_32B` burst read to HBM3E MC → stream into assigned idle/interleaved codec lane → emit uncompressed `512 B`/`4 KB` back to host!
     * **Fallback / Speculative Pre-Fetch Option:** Quantify `MTC` miss latency (`+1` HBM `tRCD+tCL` `~35 ns`) and effective metadata bandwidth overhead (`< 0.5%` on `MTC` hit rate `> 95%`).

---

## 4. Deliverable 3 — Synthesizable RTL, Verification & Real OpenROAD Physical Layout of 1 Pitch-Matched HBM3E Pseudo-Channel Bank

1. **Synthesizable Verilog RTL + Bit-Exact Functional Verification (`iverilog` / Verilator):**
   * Build clean synthesizable Verilog for **`pc_hbm3e_codec_ctrl`** containing:
     * `256`-bit (`32 B`) HBM3E MC ingress/egress skid & burst-packing FIFOs,
     * **Dual-Mode `4 KB` / `512 B` Region Mode Table & Block Scheduler**,
     * **Address Translation Layer (`MTC` tag/way compare, LRU replacement, `BTT` miss FSM, bump-pointer slab allocator, in-place overwrite vs. append decision, bypass path)**,
     * **`7`- or `8`-Lane Codec Bank Arbiter & `16`-Stream Context Dispatcher**.
   * Verify **0-error** end-to-end simulation covering: `512 B` write→read hit, `4 KB` write→read hit, `MTC` miss→`BTT` fill→read, in-place shrink overwrite, grow-reallocate append, `bypass=1` incompressible block, and mixed `4 KB`/`512 B` regions!
2. **Real OpenROAD P&R on `windows-wsl` (`<= 4` threads, stock ASAP7 7 nm `SLVT/LVT`):**
   * **Step A:** Synthesize & route **`pc_hbm3e_codec_ctrl`** standalone in OpenROAD (`0` overflow, `0` DRC, real `.spef` OpenSTA @ `0.70 V / 0.62 V / 0.55 V SLVT`!) to get its **exact post-route silicon area (`µm²`) and energy (`pJ/beat` → `pJ/bit`)**!
   * **Step B:** Build the **Real Physical Floorplan & Top-Level OpenROAD P&R of ONE Complete Pitch-Matched HBM3E Pseudo-Channel Codec Bank (`pc_codec_bank_u0k2`)**:
     * Lock width to **`344 µm`** (exact HBM3E Pseudo-Channel shoreline pitch = `11.0 mm / 32 PCs`!) and let depth (`H µm`) pack:
       * `7` (or `8`) hardened `U0_K2_1L` codec lanes (instantiating `%8`'s real `.lef` macros: `wg_w1_bitpar_p4_48x96`, `wg_head_bitpar_p4_96x64`, `blk_nibble_softmax_p4`, `blk_tans4b_p3`, plus `ExactNorm` + push-rule `24 KB` Copy SRAM + `4.75 KB` Lean ROM blackbox LEFs!),
       * Hardened `pc_hbm3e_codec_ctrl` + `MTC` SRAM (`4–8 KB` push-rule SRAM) + `32 B` ingress/egress buffer SRAMs,
       * Real top-level HBM-side pin placement along the **South edge** (`344 µm` HBM3E PHY shoreline) and Host/NoC AXI pins along the **North edge**!
     * Run OpenROAD macro placement, PDN, global route, detailed route (`0` overflow, `0` DRC), and `.spef` extraction → extract **TRUE routed bank depth (`H µm`), bank area (`mm²`), and `× 32 PCs` = TRUE `1 TB/s` HBM3E PHY Area (`mm²/TB`), `% of 16 mm² PHY`, total routing wirelength, and exact I/O + Translation energy adder (`pJ/bit`)!**
   * **Step C:** Compute the exact `1 TB/s` roll-up table comparing:
     * **Bare neural+copy estimate** (from `%408`: `7.4 mm²/TB` @ `0.70 V`) vs. **TRUE Full-Bank Routed `1 TB/s` (incl. HBM3E interface + `MTC`/Translation Layer + `4 KB`/`512 B` Mode Control + Shoreline Pitch-Matching!)** across `0.70 V`, `0.62 V`, `0.55 V`, and `0.45 V`, for `#1 U0_K2_1L` (physically routed!) plus `#3 D0_K2_2L` and `#5 D1_K2_2L` (adding the exact measured `pc_hbm3e_codec_ctrl` + `MTC` + shoreline overhead!).

---

## 5. Expected Deliverables & Reporting Back

1. **Spec & Report:** `/home/matt/compression/HBM3E_1TBPS_IO_BANKING_REPORT.md` (with exact HBM3E layout diagram, `BTT`/`MTC` descriptor spec, `4 KB` vs `512 B` latency/bandwidth table, and full OpenROAD routed `1 TB/s` area/energy breakdown).
2. **Structured JSON:** `/home/matt/compression/results/hbm3e_1tbps_io_banking_signoff.json` (machine-readable area, energy, wirelength, DRC, latency in `4 KB` & `512 B` modes, `MTC` overhead, and `× 32 PC` roll-up).
3. **RTL & OpenROAD scripts** in `/home/matt/compression/hbm_phy_io_bank/` (remote P&R artifacts in `/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/`).
4. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.**
5. When finished (or at major milestones), notify `%408` via `tmux send-keys -t %408`.
