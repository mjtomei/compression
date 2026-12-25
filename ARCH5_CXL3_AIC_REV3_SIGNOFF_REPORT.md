# Hero Architecture 5 (`arch5_offpkg_cxl3_aic`) — Sealed `3.0σ` `MIXED_LVT_SLVT` Rev-3 Verilator Signoff

- **Owner:** `%39` (`arch-sim-lead`) | **Silicon Lock:** `3.0σ` `MIXED_LVT_SLVT` (`ctrl=fc24591f28e0`, `D3=30a3b70c502b`, `D5=d512ec061b59`)
- **Backing Tier:** Off-Package CXL 3.0 x16 AIC (`128 GB/s` full-duplex, `300 ns` RTT, `4 ns` fabric, `128 GB/s` codec cap)
- **RTL / Bridge / Driver:** `pc_hbm3e_ctrl_rev3.v` (`e5c14be69c9e9e8f`), `libhbm_rev3_rtl_cosim.so` (`807073e330e7`), `libhbm_dramcache_rev3_verilator_cosim.so` (`567a1f2bbadb`)
- **Integrity:** `188/188` runs, `timeouts = 0`, `non_zero_rc = 0`, wall `728.1s`

## Summary Matrix (Exact Sealed `3.0σ` Clocks + Inline `%57` `90°C` 3nm Watts)

| Rail | Codec | Split | f_ctrl / f_lane | 512B Enc/Dec (ns) | vs `Uncomp_DM` | vs `Uncomp_Q4` | Avg `codec_clk` | Lanes (128GB/s) | Avg 3nm W | Modes (1W/Comp/Uncomp) | Quorum |
|------|-------|-------|-----------------|-------------------|----------------|----------------|-----------------|----------------:|----------:|------------------------|--------|
| `055v` | `D5` | `seen` (21) | `0.534G / 0.722G` | `765.5 / 765.5` | **2.160×** | **1.027×** | `11.9%` | 178 | **34.93W** | `1/0/20` | PASS |
| `055v` | `D5` | `heldout` (5) | `0.534G / 0.722G` | `765.5 / 765.5` | **2.194×** | **1.007×** | `15.1%` | 178 | **42.58W** | `0/0/5` | PASS |
| `055v` | `D3` | `seen` (21) | `0.534G / 0.849G` | `649.1 / 649.1` | **2.173×** | **1.033×** | `12.4%` | 151 | **9.53W** | `1/1/19` | PASS |
| `055v` | `D3` | `heldout` (5) | `0.534G / 0.849G` | `649.1 / 649.1` | **2.181×** | **1.001×** | `16.9%` | 151 | **12.37W** | `0/0/5` | PASS |
| `050v` | `D5` | `seen` (21) | `0.390G / 0.630G` | `878.1 / 878.1` | **1.948×** | **1.020×** | `11.9%` | 204 | **27.85W** | `1/1/19` | PASS |
| `050v` | `D5` | `heldout` (5) | `0.390G / 0.630G` | `878.1 / 878.1` | **1.897×** | **1.016×** | `14.9%` | 204 | **33.80W** | `0/0/5` | PASS |
| `050v` | `D3` | `seen` (21) | `0.390G / 0.699G` | `788.7 / 788.7` | **1.934×** | **1.013×** | `11.4%` | 184 | **7.12W** | `1/2/18` | PASS |
| `050v` | `D3` | `heldout` (5) | `0.390G / 0.699G` | `788.7 / 788.7` | **1.845×** | **0.988×** | `13.8%` | 184 | **8.34W** | `0/0/5` | PASS |
