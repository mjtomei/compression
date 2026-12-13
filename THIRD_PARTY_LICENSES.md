# Third-Party Code & Licenses

This repository contains original research code, RTL, physical-design drivers, simulation harnesses, reports, and signoff datasets. Where third-party open-source files are vendored, derived, or patched, their upstream repositories, pinned commits, and exact licenses are documented below and preserved in [`licenses/`](licenses/) as well as alongside the corresponding subtrees.

## 1. ASU ASAP7 7 nm Predictive PDK (BSD 3-Clause)
- **Upstream:** Arizona State University ASAP7 PDK / Standard Cell Library (`asap7sc7p5t`)
- **Copyright:** Copyright 2020–2022 Lawrence T. Clark, Vinay Vashishtha, or Arizona State University
- **License:** BSD 3-Clause — full text in [`licenses/LICENSE.ASAP7`](licenses/LICENSE.ASAP7)
- **Files in this repository:**
  - Vendored standard-cell Verilog models (inline BSD 3-Clause headers preserved):
    - `fc_signoff/hbm_pareto_test/netlists/asap7sc7p5t_AO_RVT_TT_201020.v`
    - `fc_signoff/hbm_pareto_test/netlists/asap7sc7p5t_INVBUF_RVT_TT_201020.v`
    - `fc_signoff/hbm_pareto_test/netlists/asap7sc7p5t_OA_RVT_TT_201020.v`
    - `fc_signoff/hbm_pareto_test/netlists/asap7sc7p5t_SEQ_RVT_TT_220101.v`
    - `fc_signoff/hbm_pareto_test/netlists/asap7sc7p5t_SIMPLE_RVT_TT_201020.v`
  - Derived behavioral / SDF-annotated simulation cell wrappers generated from the above models:
    - `fc_signoff/hbm_pareto_gls/lib/asap7_slvt_sdf_gls.v`
    - `fc_signoff/hbm_pareto_test/netlists/asap7_slvt_behav.v`
    - `fc_signoff/hbm_pareto_test/netlists/asap7_lvt_slvt_behav.v`
    - `fc_signoff/hbm_pareto_test/netlists/asap7_behav.v`
    - `fc_signoff/hbm_pareto_test/whole_bank_verilator/asap7_slvt_bist.v`
    - `fc_signoff/fullchip/tile_factory/asap7_mini_behav.v`
- **Excluded derivatives:** Full PDK `.lib`, `.lef`, `.gds`, and SPICE libraries are read from external local OpenROAD-flow-scripts installations at runtime and excluded via `.gitignore`.

## 2. Ramulator 2 (MIT License)
- **Upstream:** `https://github.com/CMU-SAFARI/ramulator2.git` (pinned commit `7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da`)
- **Copyright:** Copyright (c) 2023 SAFARI Research Group at ETH Zurich and Carnegie Mellon University
- **License:** MIT License — full text in [`licenses/LICENSE.Ramulator2`](licenses/LICENSE.Ramulator2) and [`hbm_sys_sim/ramulator2_ref/RAMULATOR2_UPSTREAM_LICENSE`](hbm_sys_sim/ramulator2_ref/RAMULATOR2_UPSTREAM_LICENSE)
- **Files in this repository:**
  - Rather than committing the 81 MB upstream clone/build tree (`hbm_sys_sim/ramulator2_ref/ramulator2/`, excluded via `.gitignore`), our exact modifications are committed as [`hbm_sys_sim/ramulator2_ref/ramulator2_local_mods.patch`](hbm_sys_sim/ramulator2_ref/ramulator2_local_mods.patch) with reproduction metadata in [`hbm_sys_sim/ramulator2_ref/RAMULATOR2_UPSTREAM_INFO.txt`](hbm_sys_sim/ramulator2_ref/RAMULATOR2_UPSTREAM_INFO.txt).

## 3. Accel-Sim Framework (BSD 3-Clause)
- **Upstream:** `https://github.com/accel-sim/accel-sim-framework.git` (pinned commit `7ba54ded`)
- **Copyright:** Copyright (c) 2018–2021, Vijay Kandiah, Junrui Pan, Mahmoud Khairy, Scott Peverelle, Timothy Rogers, Tor M. Aamodt, Nikos Hardavellas (Northwestern University, Purdue University, The University of British Columbia)
- **License:** BSD 3-Clause — full text in [`licenses/LICENSE.Accel-Sim`](licenses/LICENSE.Accel-Sim) and [`gpu_fullsys_sim/accel_sim_hbm_patch/LICENSE.accel-sim-framework`](gpu_fullsys_sim/accel_sim_hbm_patch/LICENSE.accel-sim-framework)
- **Files in this repository:**
  - Rather than committing the 549 MB upstream clone/build tree (`gpu_fullsys_sim/accel-sim-framework/`, excluded via `.gitignore`), our exact Makefile patches are committed in [`gpu_fullsys_sim/accel_sim_hbm_patch/accel_sim_framework_makefiles.patch`](gpu_fullsys_sim/accel_sim_hbm_patch/accel_sim_framework_makefiles.patch) with reproduction instructions in [`gpu_fullsys_sim/accel_sim_hbm_patch/UPSTREAM_REPRO.md`](gpu_fullsys_sim/accel_sim_hbm_patch/UPSTREAM_REPRO.md).

## 4. GPGPU-Sim Distribution (BSD 3-Clause)
- **Upstream:** `https://github.com/accel-sim/gpgpu-sim_distribution` (pinned commit `4195dd4f`)
- **Copyright:** Copyright (c) 2009–2021, Tor M. Aamodt and contributors, The University of British Columbia
- **License:** BSD 3-Clause — full text in [`licenses/COPYRIGHT.GPGPU-Sim`](licenses/COPYRIGHT.GPGPU-Sim) and [`gpu_fullsys_sim/accel_sim_hbm_patch/COPYRIGHT.gpgpu-sim`](gpu_fullsys_sim/accel_sim_hbm_patch/COPYRIGHT.gpgpu-sim)
- **Files in this repository:**
  - Exact compressed-HBM3E Stage-1 co-simulation patches in [`gpu_fullsys_sim/accel_sim_hbm_patch/compressed_hbm3e_stage1_cosim_gpgpusim_final.patch`](gpu_fullsys_sim/accel_sim_hbm_patch/compressed_hbm3e_stage1_cosim_gpgpusim_final.patch) and [`gpu_fullsys_sim/accel_sim_hbm_patch/compressed_hbm3e_gpgpusim.patch`](gpu_fullsys_sim/accel_sim_hbm_patch/compressed_hbm3e_gpgpusim.patch).

## 5. External Open-Source EDA Toolchains (Not Vendored)
Our physical-design, verification, and SPICE scripts invoke external installations of OpenROAD / OpenROAD-flow-scripts ([`licenses/LICENSE.OpenROAD-flow-scripts`](licenses/LICENSE.OpenROAD-flow-scripts), BSD 3-Clause), OpenSTA (GPL-3.0 / BSD components), Yosys (ISC), KLayout (GPL-2.0+), Icarus Verilog (GPL-2.0+), Verilator (LGPL-3.0 / Artistic-2.0), and ngspice (BSD 3-Clause). None of these tool binaries or libraries are vendored in this repository.
