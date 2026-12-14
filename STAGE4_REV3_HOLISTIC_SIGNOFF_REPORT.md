# Rev-3 Stage-4 Holistic Signoff Rollup

- **Generated (UTC):** `2026-12-14T15:10:12Z`
- **Spec:** `REV3_SIGNOFF_SPEC.json` (`rev3_signoff_spec_v1.0`)

## Gate Status Summary

| Domain | Owner | Status | Key Metrics |
|--------|-------|--------|-------------|
| S9 +80ps SPICE & Per-Supply Clamps | `%52` | **PASS** | `PASS` |
| GPU 16-WL Verilator (Hero 1/2/3) | `%42` | **PASS** | `Stage-K6` (`e5c14be69c9e`), min=`0.9802×` (`>=0.95×`), `to=0`, `1.50T` clean=`True` |
| CPU 21-WL Verilator (Hero 4) | `%56` | **CHECK_GATES** | rtl=`e5c14be69c9e`, `U0` DDR5=`1.014`/CXL3=`1.0254`, `D2` DDR5=`1.0212`/CXL3=`1.0207`, `to=0` |
| Hero 5 Off-Pkg CXL 3.0 AIC (128 GB/s) | `%39` | **PASS** | rtl=`e5c14be69c9e`, `0.55V` `D5`=`1.0054×`/`2.3382×`, `D3`=`1.0115×`/`2.3523×`, `to=0` |
| CPU 16 GB Multi-Core Capacity Cliff (vs `Uncomp_2Mode`) | `%39` | **PASS** | CXL3 @32GB: `U0`=`2.63–3.90×` (`D2`=`1.95–2.88×`), DDR5 @32GB: `U0`=`1.39–2.24×`, AES=`1.00×`, 128MB-check=`2.96×` |
| Physical 169-Macro `MIXED_LVT_SLVT` Prestage | `%49/%57` | **READY** | `169/169` zero-err (`miss=0, bb=0, slew_inf=0`) |
| Rev-3 `MIXED_LVT_SLVT` SDF-VCD Power (1 closed) | `%57` | **PASS** | `u0_k2_1l_lane_tile_rev3_icg` (`168453`c, `95.7%L/4.3%SL`, `0.50V`: `19.78→1.31mW` [`32904×`]) |
