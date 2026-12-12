# Upstream Accel-Sim & GPGPU-Sim Reproduction & Licensing

The nested `gpu_fullsys_sim/accel-sim-framework/` directory (~549 MB) is intentionally excluded from Git via `.gitignore` and reproduced cleanly from upstream + patches in this directory:

1. **`accel-sim-framework`**
   - Upstream: `https://github.com/accel-sim/accel-sim-framework.git`
   - Pinned Commit: `7ba54ded60c4ba0083410c37d22d719166acd6dc`
   - License: BSD (`LICENSE.accel-sim-framework`, Northwestern / Purdue / UBC)
   - Patch: `accel_sim_framework_makefiles.patch` (adds `-I../util/tracer_nvbit/tracer_tool`, drops `-lGL`, adds `-ldl` + `-Wl,-rpath` for `dlopen()` co-sim shims)

2. **`gpgpu-sim_distribution`** (cloned at `accel-sim-framework/gpu-simulator/gpgpu-sim`)
   - Upstream: `https://github.com/accel-sim/gpgpu-sim_distribution.git`
   - Pinned Commit: `4195dd4f229cbf03f4f38c49139ae94d01d23f03`
   - License: BSD 3-Clause (`COPYRIGHT.gpgpu-sim`, Tor M. Aamodt & UBC)
   - Patch: `compressed_hbm3e_stage1_cosim_gpgpusim_final.patch` + headers `hbm_comp_ctrl_stage1_cosim.h`, `hbm_cosim_abi.h`, `hbm_cosim_bridge.h`
