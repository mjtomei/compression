# Repository Map

| Path | Contents |
|---|---|
| [`reports/`](reports/) | Four HTML paper outlines, web monograph & Silicon Explorer ([`reports/claude/`](reports/claude/)), and interactive architecture dashboards |
| [`fc_signoff/`](fc_signoff/) | 7 nm `ASAP7` OpenROAD P&R flows, custom 1-fin cells, 8T SRAMs, 3D `.spef` extraction, 4-state SDF-GLS, VCD power replays, and SPICE Monte Carlo |
| [`hbm_phy_io_bank/`](hbm_phy_io_bank/) | Hardened Rev-2 & Rev-3 (`pc_hbm3e_ctrl_rev3`) non-blocking 512 B HBM/CXL cache controller RTL and physical builds |
| [`hbm_sys_sim/`](hbm_sys_sim/) & [`gpu_fullsys_sim/`](gpu_fullsys_sim/) | Live Verilator RTL co-simulation harnesses, 64-core 16 GB HBM3E cycle-accurate server simulator, and Ramulator 2.0 / Accel-Sim calibration scripts |
| [`attn_hardening/`](attn_hardening/) | `0.6B` `131K` Mamba-2 + shared-bank `INT4` YOCO attention validation and pre-RTL fixed-point hardening |
| [`design_process_exhibit/`](design_process_exhibit/) | Cross-layer iteration telemetry (`40` iterations, `78.2 h` active human across `27.9 d`) and external agile-ASIC / PERT counterfactual calibration |
| [`session_transcripts.tar.xz`](session_transcripts.tar.xz) | Full agent session transcripts & tmux windows archive |
| [`results/`](results/) | Sealed JSON result datasets backing paper tables, figures, and signoff gates |
| [`vllm_lossless_mdl/`](vllm_lossless_mdl/) | Online/offline lossless BF16 LLM weight compression MDL benchmarks |
| [**`mjtomei/transistor`**](https://github.com/mjtomei/transistor) | Companion repository for Paper 4 (BSIM4/BSIM-CMG GPU simulator, PPA-aware backprop, `SKY130A` & `ASAP7` GDSII layouts, and high-sigma Xyce/ngspice yield signoff) |

*Archived dead-end explorations are preserved with quantitative `RESULT` headers on the [`failed/*`](https://github.com/mjtomei/compression/branches/all?query=failed) git branches.*
