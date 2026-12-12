// =============================================================================
// hbm_comp_ctrl.h — Cycle-Accurate Compressed HBM3E Controller Hook for
// Accel-Sim / GPGPU-Sim 4.2 (Tri-Mode Design B + K=32 zsmalloc + 4-way PLRU MTC
// + 3 Physical Placements + Regime 1/2 + Pass-Through + Published Baselines)
// =============================================================================
#ifndef HBM_COMP_CTRL_H
#define HBM_COMP_CTRL_H

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>

#include "hbm_cosim_bridge.h"

struct hbm_comp_cfg_t {
  bool enabled = false;
  int mode = 0;          // 0=Uncomp, 1=DesignB/Zsmalloc, 2=PassThrough, 3=BuddyISCA20, 4=DFloat11_SM
  int placement = 0;     // 0=OnChip, 1=HBM4_BaseDie, 2=IO_Chiplet
  int regime = 2;        // 1=Regime1 (1.0x nominal BW), 2=Regime2 (R_eff x pin-sat BW)
  double ratio_raw = 1.0;
  double regime2_scale = 2.0;
  double codec_par_ns = 0.0;
  double ucie_rt_ns = 0.0;
  double f_ctrl_ghz = 1.20;
  double mtc_hit_rate = 0.96;
  double spill_frac = 0.0;       // Buddy Compression PCIe spill fraction
  double pcie_total_gbs = 64.0;  // PCIe Gen5 x16 unidirectional
  double dram_freq_ghz = 3.106;  // SM90_H200 HBM3E DRAM clock
  double core_freq_ghz = 1.980;  // SM90_H200 SM core clock
  unsigned n_mem_channels = 48;

  static const hbm_comp_cfg_t &get() {
    static hbm_comp_cfg_t cfg = load();
    return cfg;
  }

  double eff_dram_ratio() const {
    if (!enabled || mode == 0 || mode == 2) return 1.0;
    if (mode == 3) {
      // Buddy Compression (ISCA '20): pages > 50% (ratio < 1.95) cannot pack into 50% HBM slot
      if (ratio_raw < 1.95) return 1.0;
      return std::min(2.0, ratio_raw * 0.992);
    }
    return std::max(1.0, ratio_raw * 0.992);
  }

  double channel_bw_cap_gbs(unsigned dram_atom_size) const {
    // SM90_H200: BL=4, data_cmd_ratio=2 -> 2 DRAM cycles per 32B atom = 0.5 * atom * dram_freq_ghz (49.7 GB/s/ch)
    const double nom_gbs = 0.5 * static_cast<double>(dram_atom_size) * dram_freq_ghz;
    if (!enabled || mode == 0 || mode == 2) return nom_gbs * 4.0; // Unthrottled beyond dram_t itself
    if (mode == 3 && spill_frac > 0.0) {
      const double pcie_per_ch = pcie_total_gbs / std::max(1u, n_mem_channels);
      return 1.0 / ((1.0 - spill_frac) / nom_gbs + spill_frac / pcie_per_ch);
    }
    if (placement == 1) {
      // Placement 1 (HBM4 Base Die): uncompressed 2.5D interposer pins cap logical BW at 1.0x
      return nom_gbs;
    }
    if (regime == 1) {
      // Regime 1: 1.0x nominal-BW codec bank
      return nom_gbs;
    }
    // Regime 2: codec bank sized at regime2_scale x
    double eff_scale = regime2_scale;
    if (mode == 4) {
      // DFloat11 SW SM decompression: SM warp/register contention throttles effective streaming BW
      eff_scale = std::min(eff_dram_ratio(), regime2_scale) * 0.82;
    }
    return nom_gbs * std::max(1.0, eff_scale);
  }

  static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  static double hash_unit(uint64_t key) {
    return static_cast<double>(splitmix64(key) >> 11) * (1.0 / 9007199254740992.0);
  }

 private:
  static double env_double(const char *name, double def) {
    const char *v = std::getenv(name);
    return (v && *v) ? std::atof(v) : def;
  }
  static int env_int(const char *name, int def) {
    const char *v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : def;
  }
  static hbm_comp_cfg_t load() {
    hbm_comp_cfg_t c;
    c.enabled = env_int("HBM_COMP_ENABLE", 0) != 0;
    c.mode = env_int("HBM_COMP_MODE", 0);
    c.placement = env_int("HBM_COMP_PLACEMENT", 0);
    c.regime = env_int("HBM_COMP_REGIME", 2);
    c.ratio_raw = env_double("HBM_COMP_RATIO", 1.0);
    c.regime2_scale = env_double("HBM_COMP_REGIME2_SCALE", 2.0);
    c.codec_par_ns = env_double("HBM_COMP_CODEC_NS", 0.0);
    c.ucie_rt_ns = env_double("HBM_COMP_UCIE_NS", 0.0);
    c.f_ctrl_ghz = env_double("HBM_COMP_FCTRL_GHZ", 1.20);
    c.mtc_hit_rate = env_double("HBM_COMP_MTC_HIT", 0.96);
    c.spill_frac = env_double("HBM_COMP_SPILL_FRAC", 0.0);
    c.pcie_total_gbs = env_double("HBM_COMP_PCIE_GBS", 64.0);
    c.dram_freq_ghz = env_double("HBM_COMP_DRAM_GHZ", 3.106);
    c.core_freq_ghz = env_double("HBM_COMP_CORE_GHZ", 1.980);
    c.n_mem_channels = static_cast<unsigned>(env_int("HBM_COMP_N_MEM", 48));
    if (c.enabled) {
      std::fprintf(
          stderr,
          "[HBM_COMP_CTRL] ENABLED mode=%d placement=%d regime=%d ratio=%.3f "
          "r2_scale=%.2f codec_ns=%.1f ucie_ns=%.1f f_ctrl=%.3fGHz mtc_hit=%.4f spill=%.3f\n",
          c.mode, c.placement, c.regime, c.ratio_raw, c.regime2_scale,
          c.codec_par_ns, c.ucie_rt_ns, c.f_ctrl_ghz, c.mtc_hit_rate, c.spill_frac);
    }
    hbm_cosim_bridge_t::instance().ensure_init(c.n_mem_channels, c.mode, c.f_ctrl_ghz);
    return c;
  }
};

#endif /* HBM_COMP_CTRL_H */
