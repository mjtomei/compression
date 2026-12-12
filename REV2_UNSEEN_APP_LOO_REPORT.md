# Rev-2 Zero-Shot Strictly-Unseen-App (`LOO-21` CPU / `LOO-19` GPU) IPC Sensitivity

> **Controls:** Identical Rev-2 hardware (`N_MSHR=32`, `32 KB/PC` 2-bank DBC, `N_VBQ=4`, `-4.0%` ISO-HBM Q4 tag deduct, Strict R1). Compares Stage-1 **Intra** (shared model on disjoint held-out pages) vs. Stage-2 **Unseen `LOO`** (ZERO pages from the tested app ever in training!).

## 1. CPU `21`-Workload Geomeans (`Intra` vs. Strictly Unseen `LOO-21`)

| Backing | Config | FitOS | 1.0× | **2.0×** | **3.0×** | `2.0×` Retention (`LOO / Intra`) |
|---|---|---:|---:|---:|---:|---:|
| DDR5 | `#5c D2` Live DualMode (**Intra**) | `1.0102×` | `1.1350×` | **`1.1125×`** | `1.0432×` | — |
| DDR5 | `#5c D2` Live DualMode (**Unseen `LOO-21`**) | `1.0098×` | `1.1185×` | **`1.0608×`** | `0.9714×` | **`95.4%`** |
| DDR5 | `#5c D2` Locked Q4 (**Intra**) | `0.8994×` | `1.1338×` | **`1.0332×`** | `0.9061×` | — |
| DDR5 | `#5c D2` Locked Q4 (**Unseen `LOO-21`**) | `0.8992×` | `1.0961×` | **`0.9646×`** | `0.8059×` | **`93.4%`** |
| DDR5 | `#1 U0` Live DualMode (**Intra**) | `1.0117×` | `1.1236×` | **`1.1053×`** | `0.9701×` | — |
| DDR5 | `#1 U0` Live DualMode (**Unseen `LOO-21`**) | `1.0107×` | `1.1278×` | **`1.0085×`** | `0.9712×` | **`91.2%`** |
| CXL3 | `#5c D2` Live DualMode (**Intra**) | `1.1756×` | `1.9962×` | **`1.2753×`** | `1.1220×` | — |
| CXL3 | `#5c D2` Live DualMode (**Unseen `LOO-21`**) | `1.1749×` | `1.8878×` | **`1.1579×`** | `0.9120×` | **`90.8%`** |
| CXL3 | `#5c D2` Locked Q4 (**Intra**) | `1.2407×` | `2.0692×` | **`1.3051×`** | `0.9389×` | — |
| CXL3 | `#5c D2` Locked Q4 (**Unseen `LOO-21`**) | `1.2384×` | `1.8906×` | **`1.0998×`** | `0.7162×` | **`84.3%`** |
| CXL3 | `#1 U0` Live DualMode (**Intra**) | `1.1781×` | `1.8841×` | **`1.3021×`** | `0.9239×` | — |
| CXL3 | `#1 U0` Live DualMode (**Unseen `LOO-21`**) | `1.1768×` | `1.7594×` | **`1.0254×`** | `0.9116×` | **`78.7%`** |

## 2. GPU `16`-Workload Geomeans (`Intra` vs. Strictly Unseen `LOO-19`)

| Corner (`IdleTag 3-Wall PT`) | All-16 GM | **LLM-4 GM** | `< 0.95×` Reg | `sm90__gemv` | `sm90__sdpa` |
|---|---:|---:|---:|---:|---:|
| `R1_D2_Intra` | `1.0125×` | **`1.0511×`** | `0/16` | `1.0642×` | `1.0718×` |
| `R1_D2_LOO19` | `1.0082×` | **`1.0334×`** | `0/16` | `1.0641×` | `1.0718×` |
| `R1_U0_Intra` | `1.0083×` | **`1.0336×`** | `0/16` | `1.0647×` | `1.0722×` |
| `R1_U0_LOO19` | `1.0072×` | **`1.0294×`** | `0/16` | `1.0472×` | `1.0722×` |
| `R2_D2_Intra` | `1.0153×` | **`1.0990×`** | `2/16` | `1.1817×` | `1.1580×` |
| `R2_D2_LOO19` | `1.0029×` | **`1.0480×`** | `1/16` | `1.1103×` | `1.0865×` |
