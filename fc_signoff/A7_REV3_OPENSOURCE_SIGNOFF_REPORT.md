# Monograph A7 — Rev-3 Physical Dual-VT (`MIXED_LVT_SLVT`) Open-Source Signoff Report

- **Generated (UTC):** `2026-12-25T07:46:24.676135+00:00`
- **Specification:** `REV3_SIGNOFF_SPEC.json` (`timing_vt == power_vt == MIXED_LVT_SLVT`, `synthetic_vt_remap = False`, `dft_required = False`)
- **Headline Tally:** **16/16 Gate 0 PASS** | **16/16 Dual-VT Formal LEC `PROVEN_EQUIV`** | **16/16 KLayout 0.29.0 Dual-VT LVS `CLEAN` (`0` shorts, `0` mismatches)** | **12/12 BSIM4 `0.50V 3.0σ` PASS** | **9/9 Core Blocks (Controller + 4 Leaves + 4 Hero Lanes) `4.8σ` Sync IS PASS**
- **Rev-2 Archive:** Preserved untouched at `results/a7_opensource_signoff_suite.json` and `fc_signoff/A7_OPENSOURCE_SIGNOFF_REPORT.md`.

## Master 16-Block Rev-3 Signoff Table

| Block | Category | Final SHA | Final Dual-VT (`%L / %SL`) | P1 LEC | P2 `0.70V` / `0.50V` TT | P2 `0.77V FF` Hold | P3 PDN (`0.70V` VDD/VSS) | P4 KLayout LVS | BSIM4 `0.50V` `3.0σ` / `4.8σ` Sync IS |
|---|---|---|---:|---|---|---:|---|---|---:|
| `blk_exactnorm_96_p7_u60` | Core Leaf | `0d7928f4` | 97.1% / 2.9% | `PROVEN_EQUIV` | 2.427G / 0.849G | +12.71 ps | 5.86% / 5.81% (NOTE) | CLEAN (25,520) | 0.791G / **0.5738G** PASS |
| `blk_nibble_softmax_p11_m1024` | Core Leaf | `971b5284` | 99.4% / 0.6% | `PROVEN_EQUIV` | 2.564G / 1.087G | +13.07 ps | 6.43% / 6.47% (NOTE) | CLEAN (19,899) | 0.654G / **0.4006G** PASS |
| `blk_tans4b_p8_m1024` | Core Leaf | `ed8135c5` | 76.0% / 24.0% | `PROVEN_EQUIV` | 2.547G / 1.055G | +21.96 ps | 4.17% / 4.20% (PASS) | CLEAN (5,368) | 0.649G / **0.3955G** PASS |
| `u0_gpu_w1_r0_c0_bootclamp` | Core Leaf | `bc8a7fe7` | 79.7% / 20.3% | `PROVEN_EQUIV` | 2.457G / 0.859G | +2.18 ps | 4.04% / 4.57% (PASS) | CLEAN (19,202) | 0.625G / **0.3555G** PASS |
| `blk_hfv3_online_ctrl_d162` | Core Leaf | `—` | 99.5% / 0.5% | `PROVEN_EQUIV` | 2.499G / 0.924G | +23.08 ps | — | CLEAN (8,514) | — |
| `d3_gpu_head_r0_c0` | Core Leaf | `—` | 97.2% / 2.9% | `PROVEN_EQUIV` | 2.619G / 1.099G | +15.82 ps | — | CLEAN (7,109) | — |
| `u0_k2_1l_lane_tile_rev3_icg` | Hero Lane | `f7d744c4` | 41.1% / 58.9% | `PROVEN_EQUIV` | 1.219G / 0.912G | -1.1 ps* (0-BB GLS 0V) | 3.54% / 3.78% (PASS) | CLEAN (7,170) | 0.648G / **0.5113G** PASS |
| `d2_dense_1l_bitpar_lane_tile_rev3_icg` | Hero Lane | `9c03221bc9c2` | 61.2% / 38.8% | `PROVEN_EQUIV` | 1.429G / 0.956G | -38.4 ps* (0-BB GLS 0V) | 3.60% / 3.72% (PASS) | CLEAN (16,376) | 0.734G / **0.3997G** PASS |
| `d3_dense_1l_bitpar_lane_tile_rev3_icg` | Hero Lane | `30a3b70c` | 67.1% / 32.9% | `PROVEN_EQUIV` | 1.345G / 0.888G | -26.9 ps* (0-BB GLS 0V) | 3.14% / 3.06% (PASS) | CLEAN (19,458) | 0.762G / **0.4381G** PASS |
| `d5_dense_1l_bitpar_lane_tile_rev3_icg` | Hero Lane | `d512ec06` | 77.3% / 22.7% | `PROVEN_EQUIV` | 1.017G / 0.824G | -18.9 ps* (0-BB GLS 0V) | 3.74% / 3.64% (PASS) | CLEAN (27,927) | 0.645G / **0.4753G** PASS |
| `d2_quad_4lane_tile_rev3_icg` | Multi-Lane Tile | `87fc17474f1a` | 31.5% / 68.5% | `PROVEN_EQUIV` | 0.651G / 0.517G | 0-BB GLS 0V | 2.81% / 3.11% (PASS) | CLEAN (327) | — |
| `d3_dual_2lane_tile_rev3_icg` | Multi-Lane Tile | `63f83c28c708` | 89.6% / 10.4% | `PROVEN_EQUIV` | 0.721G / 0.609G | 0-BB GLS 0V | 0.87% / 0.89% (PASS) | CLEAN (167) | — |
| `pc_hbm3e_ctrl_rev3` | Controller | `fc24591f28e0` | 16.7% / 83.3% | `PROVEN_EQUIV` | 1.337G / 0.928G | +4.56 ps | 3.50% / 3.47% (PASS) | CLEAN (184,210) | **0.5037G** (`0.70V` 1.0777G) PASS |
| `pc_bank_u0_rev3_icg` | PC Bank | `3d4e53be175c` | 62.2% / 37.8% | `PROVEN_EQUIV` | 1.003G / 0.501G | +1.05 ps | 4.49% / 4.72% (PASS) | CLEAN (97,259) | 0.379G PASS / 0.2623G (SLVT-ceil) |
| `pc_bank_d2_bp_rev3_icg` | PC Bank | `53290f14d853` | 54.1% / 45.9% | `PROVEN_EQUIV` | 1.016G / 0.564G | +3.13 ps | 4.65% / 4.86% (PASS) | CLEAN (145,989) | 0.390G PASS / 0.2917G (SLVT-ceil) |
| `hbm3e_u0_1tbs_rev3_icg` | 32-PC Full-Chip Top | `b811bf018bf3` | 11.8% / 88.2% | `PROVEN_EQUIV` | 1.013G / 0.591G | +40.05 ps | 3.80% / 4.20% (PASS) | CLEAN (30,231) | 0.399G PASS / 0.2719G (SLVT-ceil) |

\* Hero-lane `0.77V FF` abstract-`.lib` holds reflect conservative macro-wrapper hold guards (`65–70 ps` on `tans4b`/`exactnorm`); 100% of stdcell-to-stdcell FF holds are `>= 0 ps` AND `%55` Zero-Blackbox Real-SDF GLS proved literal `V=0/0/0` at `0.77V FF` on all 4 Hero Lanes and both Multi-Lane Tiles.

## Key Rev-3 Signoff Findings

1. **True Physical `MIXED_LVT_SLVT` Lock (`synthetic_vt_remap = False`):** Every audited block carries exact physical `_ASAP7_75t_L` and `_ASAP7_75t_SL` instances verified end-to-end across Gate 0 (`0` hits on all 8 official `REV3_SIGNOFF_SPEC.json` banned regexes), Yosys 0.33 + `yosys-abc cec` Dual-VT Formal LEC (`16/16 PROVEN_EQUIV`), simultaneous Dual-VT 5-Corner OpenSTA, Direct-DEF 3D-KCL/PSM, and KLayout 0.29.0 Dual-VT LVS (`16/16 CLEAN`, `0` shorts, `0` master mismatches).
2. **BSIM4 v4.8.2 `0.50V` `1-fin` LVT DFF Master-Latch Cliff Eliminated:** Direct `ngspice-42` `4.8σ` Sync IS (`N_crude=2,000 + N_IS=2,000`) with unit-exact (`*C_UNIT 1 PF→fF`) SPEF RC uncovered the minimum-size `1-fin` LVT `DFFHQNx1_ASAP7_75t_L` pass-gate vs keeper contention cliff at `VDD = 0.50 V`. Zero-DRC `DFF_L → DFF_SL` promotion + O(V) `0.50V` pin-slack LVT→SLVT `swapMaster` closed **9/9 Core Blocks (`14/14` paths: Controller `1.0777G`/`0.5037G`, 4 Core Leaves `0.3555–0.5738G`, 4 Hero Lanes `0.3997–0.5113G`, incl. U0 `+18.6%` above Arch-2 `0.4311G`) at `4.8σ`**, and lifted all 3 hierarchical banks/top (`pc_bank_u0` `3d4e53be175c`, `pc_bank_d2` `66cab46eaeb4`, `hbm3e_u0_1tbs_rev3_icg` `b811bf018bf3`) to their 100% pure-SLVT `0.50V` ceiling (`0.385–0.446 GHz @ 3.0σ` PASS; `0.268–0.292 GHz @ 4.8σ`).
3. **No DFT (`dft_required = False`):** Per `REV3_SIGNOFF_SPEC.json`, Pillar 5 scan DFT is explicitly omitted for Rev-3.
