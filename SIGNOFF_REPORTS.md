# Authoritative Signoff Reports

- [`STAGE4_REV3_HOLISTIC_SIGNOFF_REPORT.md`](STAGE4_REV3_HOLISTIC_SIGNOFF_REPORT.md) — Master Rev-3 10/10 SHA-locked gate rollup across SPICE, RTL, physical P&R (`MIXED_LVT_SLVT`), VCD power, and architecture (`dc4ba78`)
- [`fc_signoff/A7_REV3_OPENSOURCE_SIGNOFF_REPORT.md`](fc_signoff/A7_REV3_OPENSOURCE_SIGNOFF_REPORT.md) — 16-block Rev-3 Dual-VT LEC (`16/16 PROVEN_EQUIV`), KLayout 0.29.0 LVS (`16/16 CLEAN`), 3D-KCL IR, and BSIM4 `0.50 V` Sync IS (`12/12 3.0σ`, `9/9 Core 4.8σ` + Wave-3 ceiling note)
- [`fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md`](fc_signoff/HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md) — `177/177` at-speed 3D-`.spef` `MIXED_LVT_SLVT` SDF-GLS (`V=0/0/0`) up to 2.249M-cell 5-level `NC-3` bank & 50.14M-equiv 32-PC top + timed lossless roundtrips
- [`fc_signoff/HBM_PARETO_REV3_MIXED_VT_SILICON_POWER_REPORT.md`](fc_signoff/HBM_PARETO_REV3_MIXED_VT_SILICON_POWER_REPORT.md) — `10/10` blocks (`108/108` live `--strict-vt` SDF-VCD replays + `169/169` leaves, `0` AVFS/remap) & honest Arch 2 / Arch 5 duty-cycled power closures
- [`CPU_16GB_HBM_CAPACITY_STUDY_REPORT.md`](CPU_16GB_HBM_CAPACITY_STUDY_REPORT.md) — 64-core 16 GB HBM3E multi-core capacity cliff (CXL 3.0 & DDR5 vs. `Uncomp_2Mode`) and `128 MB` (`3,932`-set) scale-invariance check
- [`CPU_REV3_STAGE4_SIGNOFF_REPORT.md`](CPU_REV3_STAGE4_SIGNOFF_REPORT.md) · [`GPU_REV3_STAGE4_VERILATOR_SIGNOFF_REPORT.md`](GPU_REV3_STAGE4_VERILATOR_SIGNOFF_REPORT.md) · [`ARCH5_CXL3_AIC_REV3_SIGNOFF_REPORT.md`](ARCH5_CXL3_AIC_REV3_SIGNOFF_REPORT.md)
- [`WAFER_ATTENTION_06B_REPORT.md`](WAFER_ATTENTION_06B_REPORT.md) — `30M → 150M → 0.6B` (`4K–131K`) waferscale long-context attention validation
- [`reports/claude/WEAKNESSES.md`](reports/claude/WEAKNESSES.md) — Open items, pre-silicon verification boundary, and signoff audit
