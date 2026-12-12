# Real-7nm HBM4 Base Die — Direct `0.50V` AVFS Local-Only (`z_gn=z_gp=0`) High-N (`N=2,000`) & Nonlinear-Refined MPFP IS (`N_IS=2,000`) Closure Report

**Compute Host:** `legion-wsl` (`16` idle cores, `num_threads=1`, `nice -n 15`, **zero GPU**; `0%` load on `windows-wsl`)  
**Corner:** `SLVT_TT_0500_55C` (`0.50V`, `55°C`, **AVFS / Replica Local-Only `z_gn = z_gp = 0`**)  
**Total SPICE Trials:** **`25,999`** (`6` hardened critical macros × `2,000` crude MC + `2,000` nonlinear-refined full-dimensional MPFP IS [`4,000` with 2-step iHLRF on `wg_head`], total `18.1 min`, valid convergence: `2000–2000/2,000` crude = **`100.0%`**, `1,999–2,000/2,000` & `3,999/4,000` IS = **`>99.95%`**)

## 1. Executive Summary (`0.50V` AVFS Direct Closure for B1+B10+A8 Audit)

1. **Direct `0.50V` AVFS `4.8σ` Tail Pinned Directly in SPICE (Zero Extrapolation!):** Across all `6` critical macros at `0.50V` AVFS Local-Only, the exact unbiased IS-vs-lognormal `4.8σ` tail multiplier is **`1.0177× – 1.1109×`** (`+1.77%` to `+11.09%`), with ultra-high **Kish `ESS = 46–294`** (boosted by 1-step nonlinear MPFP refinement right on the `4.8σ` failure surface!).
2. **Massive Total `4.8σ` OCV Reduction vs `0.50V` Sync:** Compared to `0.50V` Sync (`4.8σ` exact IS OCV `1.9605×–2.3446×`, tail excess `+7.7%–+19.7%`), `0.50V` AVFS slashes total `4.8σ` OCV by **`-30.4% to -37.3%`** down to **`1.2301× – 1.5945×`**, and shrinks the non-Gaussian BSIM4 tail excess by `30%–82%` on `cap_bw`/`wg_w1`/`wg_head`/`exactnorm`/`tans4b` (while revealing that high-fanout `dramcache` retains a `+11.09%` local nonlinear tail at `0.50V` — impossible to see without direct `0.50V` AVFS IS!).
3. **`3.0σ` (`FT_BootClamp`) Direct Empirical Tail @ `0.50V` AVFS:** Direct `p99.865` empirical quantiles track lognormal `3.0σ` within **`0.9999× – 1.0193×`**, with `σ_loc` pinned to **`±3.10%`** (exact $\chi^2$ 95% CI).

## 2. Direct `0.50V` AVFS Local-Only High-N (`N=2,000`) + Nonlinear-Refined MPFP IS (`N_IS=2,000`)

| Macro | `td0` (ps) | `ρ_emp` (`0.50V`) | `σ_loc` (`±95% CI`) | `G₁` / `G₂` | Emp/LN `3.0σ` | `β*` (`u₀→u*`, `cos`) | **Unbiased `P_fail` @ `4.8σ`** (`95% CI`) | **Exact `σ_eff`** (`95% CI`) | **Kish `ESS`** | LN `4.8σ` OCV | **Exact IS `4.8σ` OCV** | **IS/LN `4.8σ`** |
|---|---:|---:|---|---|---:|---|---|---|---:|---:|---:|---:|
| `pc_hbm3e_ctrl_cap_bw` | 1849.1 | 0.907 | **0.0346** (±3.1%) | +0.13 / -0.08 | 0.9999× | 4.78→4.69 (0.978) | **5.70e-06** `[4.84e-06, 6.56e-06]` | **4.389** `[4.358, 4.424]` | **155** | 1.2088× | **1.2301×** | **1.0177×** |
| `pc_hbm3e_ctrl_dramcache` | 4293.0 | 0.890 | **0.0393** (±3.1%) | +0.14 / +0.08 | 1.0118× | 4.34→3.94 (0.928) | **1.09e-04** `[9.73e-05, 1.20e-04]` | **3.698** `[3.672, 3.726]` | **294** | 1.2327× | **1.3694×** | **1.1109×** |
| `wg_w1_bitpar_p4_48x96_u60` | 432.7 | 0.662 | **0.0780** (±3.1%) | +0.07 / -0.14 | 1.0095× | 4.59→4.52 (0.988) | **1.34e-05** `[1.12e-05, 1.56e-05]` | **4.199** `[4.165, 4.239]` | **136** | 1.4927× | **1.5945×** | **1.0682×** |
| `wg_head_bitpar_p4_96x52_u60` | 414.4 | 0.726 | **0.0699** (±3.1%) | +0.14 / -0.17 | 1.0044× | 4.84→4.67 (0.957) | **1.24e-05** `[8.81e-06, 1.59e-05]` | **4.218** `[4.160, 4.293]` | **46** | 1.4452× | **1.5488×** | **1.0717×** |
| `blk_exactnorm_96_p6_u60` | 863.8 | 0.909 | **0.0333** (±3.1%) | +0.28 / +0.05 | 1.0077× | 4.34→4.11 (0.947) | **8.05e-05** `[6.85e-05, 9.25e-05]` | **3.773** `[3.739, 3.813]` | **160** | 1.2329× | **1.3159×** | **1.0673×** |
| `blk_tans4b_p7_u60` | 897.5 | 0.925 | **0.0318** (±3.1%) | +0.16 / +0.26 | 1.0193× | 5.00→4.84 (0.958) | **1.08e-05** `[7.96e-06, 1.37e-05]` | **4.247** `[4.194, 4.316]` | **54** | 1.2157× | **1.2517×** | **1.0296×** |

## 3. Direct Comparison: `0.50V` AVFS vs `0.55V` AVFS vs `0.50V` Sync (`4.8σ` Exact IS OCV)

| Macro | `σ_loc` (`0.55V` → `0.50V`, ratio) | `0.55V` AVFS Exact `4.8σ` OCV (IS/LN) | **`0.50V` AVFS Exact `4.8σ` OCV (IS/LN)** | `0.50V` Sync Exact `4.8σ` OCV (IS/LN) | `0.50V` AVFS OCV Savings vs Sync |
|---|---|---|---|---|---:|
| `pc_hbm3e_ctrl_cap_bw` | 0.0277 → **0.0346** (1.25×) | 1.1662× (1.0110×) | **1.2301× (1.0177×)** | 1.9605× (1.1005×) | **-37.3%** |
| `pc_hbm3e_ctrl_dramcache` | 0.0321 → **0.0393** (1.22×) | 1.2398× (1.0482×) | **1.3694× (1.1109×)** | 2.0154× (1.1176×) | **-32.0%** |
| `wg_w1_bitpar_p4_48x96_u60` | 0.0618 → **0.0780** (1.26×) | 1.4107× (1.0298×) | **1.5945× (1.0682×)** | 2.3446× (1.1969×) | **-32.0%** |
| `wg_head_bitpar_p4_96x52_u60` | 0.0562 → **0.0699** (1.24×) | 1.3571× (1.0191×) | **1.5488× (1.0717×)** | 2.2256× (1.1281×) | **-30.4%** |
| `blk_exactnorm_96_p6_u60` | 0.0276 → **0.0333** (1.21×) | 1.1939× (1.0284×) | **1.3159× (1.0673×)** | 1.9605× (1.0963×) | **-32.9%** |
| `blk_tans4b_p7_u60` | 0.0254 → **0.0318** (1.25×) | 1.1636× (1.0085×) | **1.2517× (1.0296×)** | 1.9765× (1.0771×) | **-36.7%** |

---
*Preserves `results/hbm_phy_7nm_mc_highn_is_signoff.json` and all prior signoff reports 100% untouched.*
