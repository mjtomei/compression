# Rev-2 Compression-Isolation Waterfall Ablation (CPU + GPU)

> **Goal:** Rigorously isolate the **pure effect of BitPar neural compression** from every other architectural improvement in Unified Rev-2 (`N_MSHR=32`, `+32 KB/PC` 2-bank SRAM cache, `512 B` spatial sectoring + `64`-way set associativity, `WAY_ZERO` zero-page elision, and `3-Wall DualMode` / `Idle-Tag Roofline PT`).
> **Strict Iso-Hardware Controls:** Every CPU and GPU configuration runs at identical `N_MSHR = 32`, Strict Regime-1 (`1 TB/s` codec + `1 TB/s` North bus), and `-4.0%` ISO-HBM Q4 metadata deduction (`0%` on `1w_64B`). Step 1 gives the `CR=1.0×` baseline the **exact same `32 KB/PC` 2-bank SRAM budget** (`2× sram_dbc_16kb_6t`, `1`-cycle hit)!

## 1. CPU 6-Step Compression-Isolation Waterfall (`21` Workloads, `N_MSHR = 32`, `#5c D2 @ 0.70V 1.00 GHz` & `#1 U0 @ 0.70V`)

### 1.1 Local DDR5 (`256 GB/s`, `100 ns` RTT)

| Step (Adding ONE Technique at a Time) | FitOS | 1.0× | 2.0× | 3.0× | Avg DBC/SRAM Hit | Avg Bk Miss (`2.0×`) | Codec Ops (`2.0×`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Step 0: 1w_64B+SD Baseline (0 KB SRAM, CR=1.0x) | `1.0000×` | `1.0000×` | `1.0000×` | `1.0000×` | `0.0%` | `80.3%` | `0` |
| Step 1: Iso-SRAM 1w_64B+SD + 32 KB/PC SRAM (CR=1.0x) | `0.9527×` | `0.9894×` | `0.9953×` | `0.9990×` | `1.3%` | `80.2%` | `0` |
| Step 2: Q4_512B + 32 KB/PC DBC (CR=1.0x, WAY_ZERO=OFF) | `0.8929×` | `1.0534×` | `0.8075×` | `0.7601×` | `0.0%` | `56.0%` | `0` |
| Step 3: + WAY_ZERO Only (CR=1.0x, Codec OFF) | `0.8929×` | `1.0534×` | `0.8076×` | `0.7602×` | `0.0%` | `56.0%` | `0` |
| Step 4a: + BitPar Neural Codec (#5c D2 @ 0.70V, Locked Q4) | `0.8994×` | `1.1338×` | `1.0332×` | `0.9061×` | `75.0%` | `44.1%` | `147,626` |
| Step 4b: + BitPar Neural Codec (#1 U0 @ 0.70V, Locked Q4) | `0.9021×` | `1.1171×` | `1.0285×` | `0.8254×` | `75.2%` | `45.8%` | `142,076` |
| Step 5a: + DualMode 3-Wall (#5c D2 @ 0.70V, Rev-2 Silicon) | `1.0102×` | `1.1350×` | `1.1125×` | `1.0432×` | `84.3%` | `63.1%` | `76,602` |
| Step 5b: + DualMode 3-Wall (#1 U0 @ 0.70V, Rev-2 Silicon) | `1.0117×` | `1.1236×` | `1.1053×` | `0.9701×` | `83.2%` | `63.6%` | `80,867` |

**Exact Multiplicative Factor Decomposition (Pure Contribution of Each Technique):**

| Isolated Factor | FitOS | 1.0× | 2.0× | 3.0× |
|---|---:|---:|---:|---:|
| **(A) Pure `+32 KB/PC` SRAM Cache (`S1 / S0`, `CR=1.0×`)** | `0.9527×` | `0.9894×` | `0.9953×` | `0.9990×` |
| **(B) `512 B` Sectoring + `64`-Way Assoc + DBC (`S2 / S1`, `CR=1.0×`, `WAY_ZERO=OFF`)** | `0.9372×` | `1.0647×` | `0.8113×` | `0.7609×` |
| **(C) `WAY_ZERO` Zero-Page Elision Only (`S3 / S2`, `CR=1.0×`)** | `1.0000×` | `1.0000×` | `1.0001×` | `1.0001×` |
| **(D1) PURE BitPar Neural Compression `#5c D2` (`S4a / S3`)** | `1.0073×` | `1.0763×` | `1.2793×` | `1.1919×` |
| **(D2) PURE BitPar Neural Compression `#1 U0` (`S4b / S3`)** | `1.0103×` | `1.0605×` | `1.2735×` | `1.0858×` |
| **(E1) `3-Wall DualMode` Protection `#5c D2` (`S5a / S4a`)** | `1.1232×` | `1.0011×` | `1.0768×` | `1.1513×` |
| **(E2) `3-Wall DualMode` Protection `#1 U0` (`S5b / S4b`)** | `1.1215×` | `1.0058×` | `1.0747×` | `1.1753×` |
| **TOTAL Rev-2 `#5c D2` vs. Step 0 (`1w_64B+SD`)** | `1.0102×` | `1.1350×` | `1.1125×` | `1.0432×` |
| **TOTAL Rev-2 `#5c D2` vs. Step 1 (Iso-SRAM `1w_64B + 32 KB/PC`)** | `1.0604×` | `1.1472×` | `1.1178×` | `1.0442×` |
| **TOTAL Rev-2 `#1 U0` vs. Step 1 (Iso-SRAM `1w_64B + 32 KB/PC`)** | `1.0619×` | `1.1356×` | `1.1105×` | `0.9711×` |

### 1.2 Pooled CXL 3.0 (`64 GB/s`, `300 ns` RTT)

| Step (Adding ONE Technique at a Time) | FitOS | 1.0× | 2.0× | 3.0× | Avg DBC/SRAM Hit | Avg Bk Miss (`2.0×`) | Codec Ops (`2.0×`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Step 0: 1w_64B+SD Baseline (0 KB SRAM, CR=1.0x) | `1.0000×` | `1.0000×` | `1.0000×` | `1.0000×` | `0.0%` | `80.2%` | `0` |
| Step 1: Iso-SRAM 1w_64B+SD + 32 KB/PC SRAM (CR=1.0x) | `0.9915×` | `1.0011×` | `0.9953×` | `1.0018×` | `1.3%` | `80.2%` | `0` |
| Step 2: Q4_512B + 32 KB/PC DBC (CR=1.0x, WAY_ZERO=OFF) | `1.2308×` | `1.3462×` | `0.6444×` | `0.6087×` | `0.0%` | `55.7%` | `0` |
| Step 3: + WAY_ZERO Only (CR=1.0x, Codec OFF) | `1.2308×` | `1.3484×` | `0.6444×` | `0.6086×` | `0.0%` | `55.7%` | `0` |
| Step 4a: + BitPar Neural Codec (#5c D2 @ 0.70V, Locked Q4) | `1.2407×` | `2.0692×` | `1.3051×` | `0.9389×` | `75.4%` | `44.1%` | `145,471` |
| Step 4b: + BitPar Neural Codec (#1 U0 @ 0.70V, Locked Q4) | `1.2443×` | `1.9651×` | `1.2505×` | `0.7690×` | `75.4%` | `45.8%` | `140,241` |
| Step 5a: + DualMode 3-Wall (#5c D2 @ 0.70V, Rev-2 Silicon) | `1.1756×` | `1.9962×` | `1.2753×` | `1.1220×` | `84.5%` | `66.7%` | `72,070` |
| Step 5b: + DualMode 3-Wall (#1 U0 @ 0.70V, Rev-2 Silicon) | `1.1781×` | `1.8841×` | `1.3021×` | `0.9239×` | `83.4%` | `65.4%` | `78,634` |

**Exact Multiplicative Factor Decomposition (Pure Contribution of Each Technique):**

| Isolated Factor | FitOS | 1.0× | 2.0× | 3.0× |
|---|---:|---:|---:|---:|
| **(A) Pure `+32 KB/PC` SRAM Cache (`S1 / S0`, `CR=1.0×`)** | `0.9915×` | `1.0011×` | `0.9953×` | `1.0018×` |
| **(B) `512 B` Sectoring + `64`-Way Assoc + DBC (`S2 / S1`, `CR=1.0×`, `WAY_ZERO=OFF`)** | `1.2414×` | `1.3447×` | `0.6474×` | `0.6076×` |
| **(C) `WAY_ZERO` Zero-Page Elision Only (`S3 / S2`, `CR=1.0×`)** | `1.0000×` | `1.0016×` | `1.0000×` | `0.9998×` |
| **(D1) PURE BitPar Neural Compression `#5c D2` (`S4a / S3`)** | `1.0080×` | `1.5346×` | `2.0253×` | `1.5427×` |
| **(D2) PURE BitPar Neural Compression `#1 U0` (`S4b / S3`)** | `1.0110×` | `1.4574×` | `1.9406×` | `1.2636×` |
| **(E1) `3-Wall DualMode` Protection `#5c D2` (`S5a / S4a`)** | `0.9475×` | `0.9647×` | `0.9772×` | `1.1950×` |
| **(E2) `3-Wall DualMode` Protection `#1 U0` (`S5b / S4b`)** | `0.9468×` | `0.9588×` | `1.0413×` | `1.2014×` |
| **TOTAL Rev-2 `#5c D2` vs. Step 0 (`1w_64B+SD`)** | `1.1756×` | `1.9962×` | `1.2753×` | `1.1220×` |
| **TOTAL Rev-2 `#5c D2` vs. Step 1 (Iso-SRAM `1w_64B + 32 KB/PC`)** | `1.1857×` | `1.9940×` | `1.2813×` | `1.1200×` |
| **TOTAL Rev-2 `#1 U0` vs. Step 1 (Iso-SRAM `1w_64B + 32 KB/PC`)** | `1.1882×` | `1.8820×` | `1.3082×` | `0.9222×` |

## 2. GPU 5-Step Compression-Isolation Waterfall (`16` Real Traces, `N_MSHR = 32`, Strict R1 `1 TB/s`)

| Step (Adding ONE Technique at a Time) | All-16 GM | LLM-4 GM | Non-LLM-12 GM | Min Kernel | `< 0.99×` Reg | Avg SRAM/DBC Hit | Avg HBM Amp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Step 0: Baseline HBM3E PT (0 KB extra SRAM, CR=1.0x) | `0.9986×` | **`0.9984×`** | `0.9986×` | `0.9982×` (`sm90__gemv_bf16`) | `0/16` | `0.0%` | `1.000×` |
| Step 1a: Iso-SRAM PT + 32 KB/PC 32B-Sector SRAM (CR=1.0x) | `0.9745×` | **`0.9981×`** | `0.9668×` | `0.7940×` (`sm90__adamw_opt_step`) | `3/16` | `1.0%` | `1.025×` |
| Step 1b: Iso-SRAM PT + 32 KB/PC 128B-Line SRAM (CR=1.0x) | `0.6655×` | **`0.6428×`** | `0.6733×` | `0.3191×` (`nvbit__spmv_csr_fp32`) | `15/16` | `34.6%` | `1.729×` |
| Step 2: Uncompressed 512B + 32 KB/PC DBC (CR=1.0x, 0 codec) | `0.6372×` | **`0.8850×`** | `0.5711×` | `0.1433×` (`nvbit__graph_bfs_pr`) | `15/16` | `76.6%` | `2.269×` |
| Step 3a: + BitPar Neural Codec (#5c D2 @ 0.70V, Locked 512B) | `0.7500×` | **`1.0925×`** | `0.6616×` | `0.2248×` (`nvbit__spmv_csr_fp32`) | `10/16` | `76.6%` | `1.179×` |
| Step 3b: + BitPar Neural Codec (#1 U0 @ 0.70V, Locked 512B) | `0.7315×` | **`1.0644×`** | `0.6456×` | `0.2248×` (`nvbit__graph_bfs_pr`) | `11/16` | `76.6%` | `1.378×` |
| Step 4a: + Idle-Tag 3-Wall PT (#5c D2 @ 0.70V, Rev-2 Silicon) | `1.0125×` | **`1.0511×`** | `0.9999×` | `0.9999×` (`sm90__adamw_opt_step`) | `0/16` | `20.9%` | `0.972×` |
| Step 4b: + Idle-Tag 3-Wall PT (#1 U0 @ 0.70V, Rev-2 Silicon) | `1.0083×` | **`1.0336×`** | `0.9999×` | `0.9999×` (`sm90__adamw_opt_step`) | `0/16` | `11.0%` | `0.986×` |

### GPU Per-Kernel Breakdown (`CR = 1.0×` Iso-SRAM `32B`/`128B` vs. `512 B` Uncomp vs. BitPar `#5c D2` & `#1 U0`)

| GPU Kernel | CR (`D2`/`U0`) | G0 Base | G1a Iso-SRAM 32B (`CR=1.0×`) | G1b Iso-SRAM 128B (`CR=1.0×`) | G2 512B Uncomp (`CR=1.0×`) | G4 Rev-2 `#5c D2` | G4 Rev-2 `#1 U0` | Pure Lift (`G4_D2 / G1a`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nvbit__gemv_bf16` | `1.48×` / `1.41×` | `0.9982×` | `0.9986×` (`0.0%`) | `0.5202×` (`26.2%`) | `0.8572×` (`1.16×`) | **`1.0526×`** | **`0.9999×`** | **`1.0541×`** |
| `nvbit__sdpa_decode_bf16` | `1.46×` / `1.37×` | `0.9989×` | `0.9999×` (`0.0%`) | `0.7050×` (`3.8%`) | `0.9258×` (`1.14×`) | **`1.0167×`** | **`1.0000×`** | **`1.0168×`** |
| `sm90__gemv_bf16` | `1.48×` / `1.41×` | `0.9982×` | `0.9972×` (`0.0%`) | `0.6898×` (`51.8%`) | `0.8895×` (`1.13×`) | **`1.0642×`** | **`1.0647×`** | **`1.0672×`** |
| `sm90__sdpa_kv_decode` | `1.46×` / `1.37×` | `0.9982×` | `0.9966×` (`0.0%`) | `0.6749×` (`51.0%`) | `0.8689×` (`1.14×`) | **`1.0718×`** | **`1.0722×`** | **`1.0755×`** |
| `nvbit__adamw_step_fp32` | `1.20×` / `1.11×` | `0.9982×` | `0.9953×` (`0.0%`) | `0.7624×` (`48.4%`) | `0.9005×` (`1.09×`) | **`0.9999×`** | **`0.9999×`** | **`1.0046×`** |
| `nvbit__stencil3d_fp32` | `1.29×` / `1.16×` | `0.9982×` | `1.0021×` (`0.4%`) | `0.6769×` (`43.9%`) | `0.8557×` (`1.21×`) | **`0.9999×`** | **`0.9999×`** | **`0.9978×`** |
| `nvbit__spmv_csr_fp32` | `3.93×` / `2.53×` | `0.9982×` | `1.0461×` (`5.8%`) | `0.3191×` (`12.5%`) | `0.1869×` (`5.68×`) | **`0.9999×`** | **`0.9999×`** | **`0.9558×`** |
| `nvbit__graph_bfs_pr` | `3.26×` / `2.72×` | `0.9982×` | `1.0407×` (`6.5%`) | `0.3968×` (`24.8%`) | `0.1433×` (`7.21×`) | **`0.9999×`** | **`0.9999×`** | **`0.9608×`** |

