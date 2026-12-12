# Regime 2 GPU & CPU Package Floorplans, Shoreline Bandwidth-Density Analysis & Controller I/O Bill of Materials

**Prepared by:** `arch-sim-lead` (`%39`) for Paper Writeup (`window 5`) & Hardware Signoff (`%35`)  
**Source Silicon & Architecture Reports:**  
- Controller & Banking Signoff: [`HBM3E_1TBPS_IO_BANKING_REPORT.md`](HBM3E_1TBPS_IO_BANKING_REPORT.md) (`pc_hbm3e_ctrl_cap_bw.v`)  
- GPU Full-System Step 2 (GPU-Retrained + Unseen Inter-CV): [`GPU_FULLSYS_COMPRESSED_HBM3E_STEP2_REPORT.md`](GPU_FULLSYS_COMPRESSED_HBM3E_STEP2_REPORT.md)  
- CPU + CXL Full-System Pass 2 (`traces_large/`, `Ramulator 2.0` `1.55%` validated): [`CPU_CXL_FULLSYS_COMPRESSED_HBM3E_LARGE_REPORT.md`](CPU_CXL_FULLSYS_COMPRESSED_HBM3E_LARGE_REPORT.md)

---

## 1. Why Regime 2 Works Physically: The `12–16×` Shoreline Bandwidth-Density Mismatch

A modern reticle-limited AI GPU die (e.g., `H100`/`H200`, `~814 mm²` ≈ `25 × 33 mm`) is **100% shoreline-limited by HBM stacks**, yet has **massive shoreline headroom for die-to-die (`UCIe-A`) and on-die metal interconnects**:

| Interconnect / Interface | Physical Pitch & Signaling | Linear Shoreline Density | For `6 × HBM3E` (`66 mm` West+East Edge) | Regime 2 Bottleneck? |
| :--- | :--- | :---: | :---: | :--- |
| **JEDEC HBM3E (`JESD238A`)** | `1,024` DQ pins / `11.0 mm` stack @ `9.6 Gbps` | **`~0.11 TB/s/mm`** (`1.23 TB/s` peak/stack) | **`7.37 TB/s` peak** (`4.8–6.0 TB/s` nominal) | **YES — 100% full (`6 × 11 mm = 66 mm`)** |
| **Blackwell `NV-HBI` (Prod D2D)** | CoWoS-L LSI bridge (~`30 mm` edge) | **`~0.33 TB/s/mm` uni** (`~0.67` bidir) | `~22 TB/s` uni | No |
| **`UCIe-A` (Advanced Pkg D2D)** | CoWoS-L / EMIB, `25–55 µm` bump @ `32 Gbps` | **`1.3–1.8 TB/s/mm`** (`12–16×` HBM!) | **`86–119 TB/s`** (`2.5 TB/s/stack` uses **`< 20%`**!) | **NO — `5–7×` headroom at `2.5×` R2!** |
| **On-Die Upper Metal (`M6–M9`)** | `512` wires across `344 µm` PC (`0.67 µm` pitch) | **`> 10 TB/s/mm`** (`~100×` HBM!) | **`> 600 TB/s`** (`< 15%` of 1 metal layer) | **NO — trivially sparse** |
| **GPU L2 Cache & Crossbar (`H200`)** | Existing `132`-SM memory-partition L2 slices | — | **`~12–16 TB/s`** (`2.5–3.3×` HBM3E pin BW) | **NO — already overprovisioned!** |

**Core Physical Mechanism of Regime 2:**  
- **South of the codec (HBM3E 2.5D interposer pins):** Stays **100% standard JEDEC (`1.0×` physical pin rate, zero extra HBM stacks, zero extra interposer HBM traces)**. A `4 KB` (`128 × 32 B`) page compressed at `2.0×` occupies the HBM pins for only `64 × 32 B` bursts (`50%` of pin time).
- **North of the codec (Controller → GPU L2 / UCIe-A):** Decompressed logical lines stream out at `R_eff × 1.0 TB/s` (`~1.5–2.5 TB/s` per stack) across widened `512`-bit on-die metal (Layout A) or `UCIe-A` (Layout B) straight into the GPU's existing `12–16 TB/s` L2 memory partitions.

---

## 2. Example Regime 2 GPU Package Layouts (`6`-Stack `H200`-Class)

### Layout A: On-Die GPU Shoreline (`3nm On-Chip U0` R2 — Standard `CoWoS-S`, `~50 × 35 mm`)

Fits cleanly inside a **standard `CoWoS-S` (`2×–3.3×` reticle) package** with zero chiplets and zero UCIe overhead:

```text
  |<-- 11mm -->|          |<------------ ~28 mm (GPU Compute Die, 33 mm tall) ----------->|          |<-- 11mm -->|
  +------------+          +---------+-------------------------------------------+---------+          +------------+
  | HBM3E #0   |--1TB/s-->| 1.6mm   |                                           |   1.6mm |<--1TB/s--| HBM3E #3   |
  | (11x11 mm) |  JEDEC   | 3nm U0  |--2.0 TB/s (512b M7/M8, 0.67um pitch)-->   |  3nm U0 |   JEDEC  | (11x11 mm) |
  +------------+  32 PCs  | R2 Strip|            GPU Compute Core               | R2 Strip|   32 PCs +------------+
  | HBM3E #1   |--1TB/s-->| 32 PCs  |      (132 SMs + 12-16 TB/s L2 Cache)      |  32 PCs |<--1TB/s--| HBM3E #4   |
  | (11x11 mm) |  344um   | + 512b  |   North/South Edges: NVLink 4.0 + PCIe    |  + 512b |   344um  | (11x11 mm) |
  +------------+  pitch   | N=2 Ctrl|<--2.0 TB/s (512b M7/M8, 0.67um pitch)--   | N=2 Ctrl|<--1TB/s--| HBM3E #5   |
  | HBM3E #2   |--1TB/s-->| (11mm)  |                                           |  (11mm) |   JEDEC  | (11x11 mm) |
  +------------+          +---------+-------------------------------------------+---------+          +------------+
```

- **Area Budget per HBM3E Stack (`11.0 mm` shoreline):**
  - **Stock JEDEC HBM3E PHY (unchanged):** `16.0 mm²` (`11.0 × 1.45 mm`)
  - **`3nm U0@0.70V` R2 (`2.0×`) codec + `N=2` North controller:** `~9.0 mm²` (`~0.82 mm` deep) → **`~54 mm²` (`6.6%` of `814 mm²` H200 die across 6 stacks)**
  - **`3nm U0@0.55V` R2 (`2.0×`, Min-Energy `-24.4% mJ/tok`):** `~18.5 mm²` (`~1.68 mm` deep) → **`~111 mm²` (`13.6%` of die across 6 stacks)**
- **How Extra Effective Channels Fit:** Each `344 µm` PC stays `344 µm` wide on the South HBM side; on the North side facing the L2 slice, widening the data bus from `256b` → `512b` (`64 B/cyc`) takes `512` wires across `344 µm` = **`0.67 µm` pitch** (`< 15%` of a single upper metal layer).

---

### Layout B: `CoWoS-L` Dedicated Compression I/O Chiplets (`3nm D2@0.70V` R2 — Blackwell-Class `~65 × 35 mm`)

Uses **two symmetric West & East Compression I/O Chiplets** connected to the GPU compute die via **CoWoS-L Local Silicon Interconnect (LSI) bridges (`UCIe-A`)** — moving **both** the large neural codecs **and** the HBM3E PHYs off the reticle-limited GPU compute die:

```text
  <-11mm->       <---- 9mm ---->          <-------- ~25 mm (GPU Compute Die) -------->          <---- 9mm ---->       <-11mm->
  +------+       +-------------+          +------+----------------------------+------+          +-------------+       +------+
  |HBM #0|-1TB/s>|  West Comp  |--2.5TB/s>|UCIe-A|                            |UCIe-A|<2.5TB/s--|  East Comp  |<1TB/s-|HBM #3|
  +------+ JEDEC |  I/O Die    |  UCIe-A  | PHY  |     GPU Compute Core       | PHY  |  UCIe-A  |  I/O Die    | JEDEC +------+
  |HBM #1|-1TB/s>| 3x 3nm D2   |  (LSI)   |(2.5  |  (NO HBM3E PHYs on die!    |(2.5  |  (LSI)   | 3x 3nm D2   |<1TB/s-|HBM #4|
  +------+  PHY  | @0.70V R2   |--2.5TB/s>| mm2/ |   96 mm2 HBM PHYs removed  | mm2/ |<2.5TB/s--| @0.70V R2   |  PHY  +------+
  |HBM #2|-1TB/s>| (33 x 9 mm  | 0.23TB/s |stack)|   -> NET ~80 mm2 FREED!)   |stack)| 0.23TB/s | (33 x 9 mm  |<1TB/s-|HBM #5|
  +------+       |  = 297 mm2) |  per mm  +------+----------------------------+------+  per mm  |  = 297 mm2) |       +------+
```

- **Key Packaging Win — Net Compute-Die Area Reduction (`~80 mm²` Freed!):**
  - Moving all `6` JEDEC HBM3E PHYs off the GPU compute die onto the outer edges of the West/East I/O chiplets **removes `6 × 16 = 96 mm²`** from the reticle-limited GPU compute die.
  - Replacing them with `2.5 TB/s/stack` `UCIe-A` D2D PHYs along the same `66 mm` West+East edges (`0.23 TB/s/mm` = **`15–20%` of `UCIe-A` density**) costs only **`~12–15 mm²` total** (`~2.0–2.5 mm²/stack`) on the GPU die — **net freeing `~80 mm²` on the GPU compute die** (more than paying for the widened `512b`/`64 B/cyc` L2 fill ports!).
  - **I/O Chiplet Dimensions:** Each West/East chiplet is `33.0 mm × ~9.0 mm` = **`297 mm²`** (`3 × 97 mm²` `3nm D2@0.70V` R2 + HBM3E & UCIe PHYs) — `35%` of the `858 mm²` reticle limit (high manufacturing yield!).
  - **Package Footprint:** `11 + 9 + 25 + 9 + 11` = **`~65 × 35 mm`**, fitting cleanly inside modern **Blackwell-class `CoWoS-L` (`~75 × 75 mm`, `3.3×–5.5×` reticle)**.
  - **Regime 1 Slim Option (Capacity/Training-First):** Running the exact same I/O chiplet in **Regime 1 (`1.0×` BW)** shrinks each chiplet **`2.5×`** to **`33.0 × ~4.2 mm` (`~139 mm²`)** and keeps standard `1.0 TB/s` UCIe links while preserving **100%** of GPU count consolidation (`70B` infer `2→1`, `70B` train `16→8`, `Mixtral 128K` `4→2`).

---

### Layout C: HBM4 Base Die (Strictly Regime 1 Under Standard JEDEC)

- Under standard JEDEC HBM3E/HBM4, the codec sits **inside the HBM base die beneath the DRAM stack**, so the external 2.5D interposer microbumps carry **decompressed** data and cap logical bandwidth at **`1.0×` pin BW (Regime 1 only)**.
- Enabling Regime 2 directly from a base die would require a **non-JEDEC custom UCIe HBM4 base die** replacing the JEDEC `1,024`/`2,048`-bit PHY with `UCIe-A` (`1.3–1.8 TB/s/mm`), effectively collapsing Layout B's I/O chiplet into the HBM base die.

---

## 3. Itemized Regime 2 Controller & SoC Bill of Materials (What Changes vs. Hardened `N=1` RTL)

Our hardened `pc_hbm3e_ctrl_cap_bw` macro (`155.52 × 69.12 µm`, `0.68 mm²/TB` across 32 PCs incl. `9.1 KB` MTC + `8 KB` BeatBuf SRAM) currently exposes a symmetric **`256`-bit North (`host_rdata/wdata`)** and **`256`-bit South (`hbm_rdata/wdata`)** interface (`1.23 TB/s` sustained @ `0.70 V, N=1`). To physically sustain **`2.0–2.5 TB/s`** logical output per stack in Regime 2:

| Subsystem Component | Needed for Regime 2? | Exact Architectural Change | Real Cost (per `1 TB/s` HBM3E Stack) | Accounted in Prior Sim Area/Energy? |
| :--- | :---: | :--- | :--- | :---: |
| **Codec Lanes (`R_scale ×`)** | **Yes** | Scale codec bank by `2.0×` (`U0`), `2.2×` (`D1`), `2.5×` (`D2`), `2.8×` (`D3`) | `+8.5 mm²` (`7nm U0`) / `+4.5–9 mm²` (`3nm U0`) | **Yes** (already billed) |
| **North Host/NoC Bus + BeatBuf** | **Yes** | Either instantiate `N_R2 = ceil(R_scale)` bank-interleaved `256b` `pc_hbm3e_ctrl_cap_bw` sub-controllers (`N=2 → 2.46 TB/s` @ `0.70V`), OR widen North port + BeatBuf to `512b` (`64 B/cyc`) | **`+0.68 mm²` (`7nm` `N=2`, `+4%` of U0 R2)** or `~+0.35 mm²` (`512b` port); **`+0.00 pJ/b`** dynamic, `~+1.8 mW` LVT leakage | **Explicitly add `+0.35–0.68 mm²/stack`** |
| **South HBM `N:1` Burst Mux** | **Yes** (if `N_R2 > 1`) | `32` tiny `2:1` / `3:1` 256-bit muxes merging onto `1.0 TB/s` South HBM pins | `< 0.02 mm²` (negligible) | Negligible |
| **MTC / BTT Lookup SRAM** | **NO** | Unchanged — 1 lookup per `4 KB`/`512 B` block @ `1.2 GHz` has **`7.7×` (`512 B`) to `61×` (`4 KB`) headroom** at `2.5 TB/s`! | **`0 mm²`, `0 pJ/b`** | **Yes** |
| **Host GPU L2 / CPU Mesh Fill Port** | **Yes** | Widen MC→L2/NoC fill port `32 B → 64 B/cyc` + `16–32 KB` fill/MSHR buffers | `< 0.05 mm²` per stack | Implicit in SoC (`Accel-Sim` measured `77.1%` real L2/NoC conv. eff.) |
| **Compute-Die `UCIe-A` PHY** | **Layout B only** | `2.5 TB/s/stack` `UCIe-A` RX/TX PHY (`0.23 TB/s/mm`) replacing `16 mm²` HBM PHY | `~1.5–2.5 mm²/stack` (**net `-13.5 mm²/stack` = `-80 mm²` saved** vs HBM PHY!); `0.50 pJ/b` D2D energy | Energy **Yes**; net `-80 mm²` die savings **new win!** |

---

## 4. Regime 1 vs. Regime 2 Deployment Verdict: CPU vs. GPU (Verified Numbers)

| Platform & Target Workload | **Regime 1** (`1.0×` BW, `1×` Codec Area, Stock `256b` North) | **Regime 2** (`2.0–2.8×` BW, Widened `512b` North / `UCIe-A`) | Engineering Verdict |
| :--- | :--- | :--- | :--- |
| **64-Core OoO CPU + CXL** (`traces_large/`, `36 GB` HBM + `64 GB/s` CXL) | Single-tier `0.937×` (`7nm U0`); CXL Spill `72/96/108 GB` = **`2.16× / 2.03× / 1.94×`** (`3nm Base Die U0`) | Single-tier `0.942×` (`7nm U0`); CXL Spill `72/96/108 GB` = **`2.20× / 2.04× / 1.95×`** (CPUs average `538 GB/s < 1 TB/s`!) | **Use Regime 1 on CPUs** — captures **`~98%`** of `2.2–4.3×` CXL speedup with `2.5×` smaller area & zero mesh/North-bus widening! |
| **GPU `SM90_H200` Tier A** (`Accel-Sim`, Step 2 GPU-retrained) | `7nm U0@0.70V` = **`1.064×`** geomean (`1.11×` GEMV/SDPA, `1.20×` SpMV) | `7nm U0@0.70V` = **`1.172×`** geomean (**`1.30×` GEMV**, **`1.28×` SDPA**, **`1.40×` SpMV**); `3nm D2/D3@0.70V` = **`1.326–1.327×`** real `NVBit` `gemv_bf16` | **Regime 2 wins `+10–38%` real SM IPC** on HBM-saturated GPU kernels! |
| **Multi-GPU LLM (`H200` `Llama-3-70B 32K`, Step 2)** | `BS=1`: **`2 → 1 GPU` (`-50%`)**, `26.8 tok/s/G`, `-11.8%` `mJ/tok` (`Base Die U0@0.45V`); `BS=8`: **`MaxBS 11 → 20–22`**, `1.00×` tok/s; `70B` Train (`D2`): **`16 → 8 GPUs`** | `BS=1`: **`2 → 1 GPU` (`-50%`)**, **`33.7–35.1 tok/s/G` (`1.33–1.38×/G`)**, **`-24.4%` `mJ/tok`** (`3nm On-Chip U0@0.55V`); `BS=8`: **`MaxBS 20–22`**, **`1.23–1.28×` tok/s** (`339–352 tok/s`) | **R1** captures **100%** of GPU-count consolidation (`2→1`, `16→8`); **R2** adds **`+23–38%` throughput** & doubles energy savings (`-24.4%` vs `-11.8%`)! |
