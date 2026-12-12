# Stage-3 Unified Rev-2 CPU+GPU SDF-VCD Power, 3× `ICGx2` Clock-Gating & Thermal Signoff Report

**Date:** 2026-12-08  
**Design Under Audit:** `pc_hbm3e_ctrl_rev2` (`rtl_sha256: e8afff89...`, BUG-17-clean `BUFx16f` + `3× ICGx2`, `165,138` stdcells, `15,365` DFFs, `0` DRC, `259.2 × 237.6 µm`) + **6× B11 Compact-v2 `*_8t` Dual-Vt BSIM4 SRAM/AVFS Macros** (`1× sram_mtc_16kb_8t`, `2× sram_dbc_16kb_8t` [`32 KB/PC` 2-bank], `1× sram_mbpf_512b_8t`, `1× sram_beatbuf_8kb_8t`, `1× blk_avfs_canary_500`)  
**Engine & Signoff Inputs:** Event-driven C++17 `vcd_timebased_power` + `606,409/606,409` finite native OpenSTA `3.2.0` post-3D-`.spef` pin slews (`0` NaN/`inf`, `0` black boxes, `0` warnings) + `ngspice-42` BSIM4 thermal leakage calibration (`55°C`/`90°C`, `SLVT`/`LVT`) + 12 quiescent Stage-2 3D-SPEF SDF-GLS VCDs (`win1..win6 × 0.70V @ 0.580 GHz & 0.50V @ 0.275 GHz`) = **48 full replays, `100.00%` VCD net coverage, `0` NaNs**.  
**Primary Artifacts:** [stage3_rev2_vcd_power_audit.json](file:///home/matt/compression/results/stage3_rev2_vcd_power_audit.json) | [fig_stage3_rev2_vcd_audit.png](file:///home/matt/compression/fc_signoff/fig_stage3_rev2_vcd_audit.png) | [run_stage3_rev2_vcd_audit.py](file:///home/matt/compression/fc_signoff/hbm_pareto_power/run_stage3_rev2_vcd_audit.py)

---

## 1. Executive Signoff Summary (32-PC Regime-1 Controller + 6× B11 8T/AVFS Stack)

| Corner (`Vdd / VT / T`) | Freq (GHz) | 1-PC Range (mW) | **32-PC CPU (W1–W4)** | **32-PC GPU (W5–W6)** | 32-PC Leak Floor | Min VCD Cov |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0.70V LVT 55°C`** | `0.580` | `12.03 – 13.56` | **`0.3850 – 0.4335 W`** | **`0.4267 – 0.4340 W`** | `28.5 mW` | `100.00%` |
| **`0.70V LVT 90°C`** | `0.580` | `13.80 – 15.33` | **`0.4416 – 0.4901 W`** | **`0.4832 – 0.4906 W`** | `85.1 mW` | `100.00%` |
| **`0.50V LVT 55°C`** | `0.275` | `3.04 – 3.41` | **`0.0973 – 0.1088 W`** | **`0.1068 – 0.1090 W`** | `11.6 mW` | `100.00%` |
| **`0.50V LVT 90°C`** | `0.275` | `3.80 – 4.16` | **`0.1215 – 0.1329 W`** | **`0.1309 – 0.1331 W`** | `35.7 mW` | `100.00%` |
| `0.70V SLVT 55°C` | `0.580` | `18.94 – 20.63` | `0.6061 – 0.6595 W` | `0.6529 – 0.6601 W` | `208.5 mW` | `100.00%` |
| `0.70V SLVT 90°C` | `0.580` | `28.47 – 30.16` | `0.9111 – 0.9642 W` | `0.9578 – 0.9651 W` | `513.6 mW` | `100.00%` |
| `0.50V SLVT 55°C` | `0.275` | `5.07 – 5.46` | `0.1621 – 0.1745 W` | `0.1725 – 0.1748 W` | `67.1 mW` | `100.00%` |
| `0.50V SLVT 90°C` | `0.275` | `8.29 – 8.68` | `0.2652 – 0.2774 W` | `0.2754 – 0.2777 W` | `170.1 mW` | `100.00%` |

- **LVT Advantage at `90°C`:** Switching the Rev-2 controller from SLVT to LVT cuts `90°C` total 32-PC power by **`2.0–2.1×` at `0.70V`** (`0.91–0.97 W → 0.44–0.49 W`) and **`2.1–2.2×` at `0.50V`** (`265–278 mW → 121–133 mW`), keeping the entire 32-PC Unified CPU+GPU controller + `192 KB` B11 8T SRAM stack well below **`0.50 W` @ `0.70V 90°C`** and **`0.133 W` @ `0.50V 90°C`**.
- **6× B11 Compact-v2 `*_8t` + AVFS Budget (`90°C`):** Total macro standby leakage is `370.7 µW/PC` (`11.86 mW/32PC`) at `0.70V 90°C` and `127.3 µW/PC` (`4.07 mW/32PC`) at `0.50V 90°C`; live CE-gated active macro dynamic power is `0.604–0.800 mW/PC` (`0.70V`) and `0.146–0.194 mW/PC` (`0.50V`), dropping to pure standby (`0.0%` CE across all 5 SRAMs) on `win6` GPU Idle-Tag passthrough.

---

## 2. Per-Workload CPU & GPU Breakdown (`0.70V LVT 90°C` & `0.50V LVT 90°C`)

### `0.70V LVT 90°C` (`0.580 GHz`, `1,724.1 ps`)

| Window | Dom | `P_tot` (mW) | 32-PC (W) | `P_clk` (mW) | `P_log` (mW) | `P_macD` (mW) | `P_leak` (mW) | Active / Idle (mW) | `ICG (m/q/v)` (%) | `cdc_en` (%) | Clk Save vs W5 | Glitch (%) | Peak `di/dt` (A/ns) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `win1` CPU PR (HUM+2B-DBC) | CPU | `14.245` | `0.4558` | `10.580` | `0.283` | `0.718` | `2.663` | `15.68 / 13.59` | `68.6 / 68.6 / 67.1` | `8.241` | **`-7.5%` (`-0.86 mW`)** | `16.18` | `4.09` |
| `win2` CPU BFS Sparse MBPF | CPU | `13.860` | `0.4435` | `10.010` | `0.480` | `0.700` | `2.670` | `16.20 / 12.83` | `47.6 / 47.6 / 47.4` | `0.000` | **`-12.5%` (`-1.43 mW`)** | `19.28` | `5.26` |
| `win3` CPU AES `mode=00` ICG | CPU | `13.801` | `0.4416` | `10.310` | `0.226` | `0.605` | `2.659` | `15.81 / 13.37` | `58.3 / 58.3 / 61.1` | **`0.000`** | **`-9.9%` (`-1.13 mW`)** | `19.61` | `3.81` |
| `win4` CPU Q4→1w64 Drain | CPU | `15.314` | `0.4901` | `11.369` | `0.519` | `0.769` | `2.657` | `15.91 / 14.90` | `97.8 / 97.4 / 94.5` | `0.000` | `-0.6%` (`-0.07 mW`) | `15.59` | `5.28` |
| `win5` GPU GEMV 512B Active | GPU | `15.332` | `0.4906` | `11.441` | `0.432` | `0.800` | `2.658` | `15.33 / —` | `100.0 / 100.0 / 99.9` | `99.899` | `0.0%` (ref) | `14.44` | `5.25` |
| `win6` GPU Sparse Idle-Tag PT | GPU | `15.101` | `0.4832` | `11.197` | `0.643` | `0.604` | `2.657` | `15.10 / —` | `100.0 / 100.0 / 0.0` | **`0.000`** | **`-2.1%` (`-0.24 mW`)** | `19.51` | `3.76` |

### `0.50V LVT 90°C` (`0.275 GHz`, `3,636.4 ps`)

| Window | Dom | `P_tot` (mW) | 32-PC (mW) | `P_clk` (mW) | `P_log` (mW) | `P_macD` (mW) | `P_leak` (mW) | Active / Idle (mW) | Clk Save vs W5 | Glitch (%) | Peak `di/dt` (A/ns) | PAPR |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `win1` CPU PR | CPU | `3.901` | `124.8` | `2.548` | `0.061` | `0.174` | `1.118` | `4.24 / 3.75` | **`-7.5%` (`-6.6 mW/32PC`)** | `13.55` | `2.73` | `1.32×` |
| `win2` CPU BFS | CPU | `3.802` | `121.7` | `2.411` | `0.104` | `0.170` | `1.118` | `4.35 / 3.56` | **`-12.5%` (`-11.0 mW/32PC`)** | `16.37` | `3.52` | `1.53×` |
| `win3` CPU AES `mode=00` | CPU | `3.795` | `121.5` | `2.483` | `0.048` | `0.147` | `1.118` | `4.25 / 3.70` | **`-9.9%` (`-8.7 mW/32PC`)** | `16.03` | `3.00` | `1.33×` |
| `win4` CPU Drain | CPU | `4.152` | `132.9` | `2.737` | `0.111` | `0.186` | `1.117` | `4.29 / 4.06` | `-0.6%` (`-0.5 mW/32PC`) | `12.14` | `3.52` | `1.18×` |
| `win5` GPU GEMV Active | GPU | `4.160` | `133.1` | `2.754` | `0.095` | `0.194` | `1.117` | `4.16 / —` | `0.0%` (ref) | `12.17` | `3.52` | `1.33×` |
| `win6` GPU Idle-Tag PT | GPU | `4.092` | `130.9` | `2.695` | `0.133` | `0.146` | `1.117` | `4.09 / —` | **`-2.1%` (`-1.9 mW/32PC`)** | `14.92` | `2.93` | `1.22×` |

---

## 3. Physical Proof of C5 Native `3× ICGx2` Clock-Gating & Honest Architectural Tradeoff

1. **Exact Netlist-to-Waveform Agreement (`0.1%`):**
   - Physical `pc_hbm3e_ctrl_rev2_routed.v` partition (`0` unmapped DFFs): `11,964` ungated DFFs (`77.87%`, `558` CTS bufs via `BUFx16f`) + `3,401` gated DFFs (`22.13%`, `232` CTS bufs across `3× ICGx2`: `u_icg_mshr` = `1,600` FFs, `u_icg_q4` = `1,465` FFs, `u_icg_vbq` = `336` FFs).
   - Measured clock-tree power slope across the real SDF-VCDs (`win5` `100.0%` → `win2` `47.6%` gated-FF duty): the `3× ICGx2` domains account for **`23.8%–23.9%` of total clock-tree power** (`2.731 mW/PC` = `87.4 mW/32PC` @ `0.70V LVT`; `0.656 mW/PC` = `21.0 mW/32PC` @ `0.50V LVT`), agreeing with the physical FF + CTS-buffer partition to `0.1%`!
2. **Real Per-Workload C5 Savings:**
   - Up to **`-12.5%` clock-tree power reduction** (`-45.8 mW/32PC` @ `0.70V LVT`, `-11.0 mW/32PC` @ `0.50V LVT`) on sparse `win2`, **`-9.9%`** (`-36.2 mW/32PC`) on `win3` `mode=00` (with **`0.000%` `codec_clk_en`**), **`-7.5%`** on `win1`, and **`-2.1%`** + **`0.000%` `codec_clk_en`** + **`0.0%` all-5 SRAM CE** on `win6` GPU Idle-Tag PT.
   - At `0.50V LVT`, `win2`'s effective clock energy per FF drops to **`0.570 fJ/cyc/FF`** — beating Rev-1's ungated `0.581 fJ/cyc/FF` even with `2.36×` more FFs (`15,365` vs `6,516`)!
3. **Honest Residual Idle Clock-Tree Opportunity:**
   - Because `77.9%` of FFs (`11,964` DFFs, `76.1%` of clock tree: host/HBM/BK staging + always-on MSHR array state) remain on the ungated `BUFx16f` root, bursty CPU windows (`win1–win4`, `17.7%–41.2%` txn active) still experience `38.8%–60.1%` idle-bubble clock-tree share (`0.50V/0.70V LVT 90°C`). Bank-level per-MSHR-entry ICGs represent a clean future Rev-3 lever (`~3–5 mW/PC` additional reduction) if needed, though Rev-2's `0.12–0.13 W` (`0.50V`) / `0.44–0.49 W` (`0.70V`) 32-PC total is already `<0.5%` of the HBM3E thermal envelope.

![Stage-3 Unified Rev-2 CPU+GPU SDF-VCD Power & ICG Audit](file:///home/matt/compression/fc_signoff/fig_stage3_rev2_vcd_audit.png)
