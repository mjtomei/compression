# =============================================================================
# OpenSTA Variable-Sigma OCV Timing Derates from compression-mc
# Supports BOTH zero-defect signoff (target_sigma=3.0..5.5) AND failure-tolerant
# training operating points (target_sigma=1.5..2.5) + variable process mismatch
# severity (sigma_mult=0.50..1.50, verified in ngspice-42).
#
# Usage in compression-fc top-level STA:
#   source /home/matt/compression/fc_signoff/mc/opensta_ocv_derates.tcl
#   apply_mc_ocv_derates LVT_TT_0400_55C lags          ;# default: 3.0-sigma, 1.0x
#   apply_mc_ocv_derates LVT_TT_0400_55C lags 2.0 1.0  ;# FT_BootClamp 2-sigma (~2.3% clamped rows)
#   apply_mc_ocv_derates SLVT_TT_0340_55C lags 2.5 1.25;# 2.5-sigma @ 1.25x aging/mismatch
# =============================================================================
proc apply_mc_ocv_derates { corner_tag {mode "lags"} {target_sigma 3.0} {sigma_mult 1.0} } {
    # Envelope lognormal parameters (sigma_ln_sync, sigma_ln_lags, sigma_ln_early, droop_fac, is_ext)
    switch -exact -- $corner_tag {
        "RVT_TT_0700_25C" { set sd_s 0.11480; set sd_l 0.06380; set sd_e 0.10752; set drp 1.0200; set ext 0 }
        "RVT_SS_0630_85C" { set sd_s 0.20800; set sd_l 0.06380; set sd_e 0.10752; set drp 1.0200; set ext 1 }
        "RVT_FF_0770_0C" { set sd_s 0.09610; set sd_l 0.06380; set sd_e 0.10550; set drp 1.0200; set ext 1 }
        "RVT_TT_0450_55C" { set sd_s 0.46500; set sd_l 0.26890; set sd_e 0.36724; set drp 1.1000; set ext 0 }
        "LVT_TT_0450_55C" { set sd_s 0.43260; set sd_l 0.26890; set sd_e 0.36724; set drp 1.1000; set ext 0 }
        "LVT_TT_0400_55C" { set sd_s 0.44760; set sd_l 0.25250; set sd_e 0.36724; set drp 1.1500; set ext 0 }
        "LVT_TT_0340_55C" { set sd_s 0.54460; set sd_l 0.30250; set sd_e 0.36724; set drp 1.1500; set ext 0 }
        "SLVT_TT_0400_55C" { set sd_s 0.36030; set sd_l 0.19980; set sd_e 0.36724; set drp 1.1500; set ext 0 }
        "SLVT_TT_0340_55C" { set sd_s 0.47120; set sd_l 0.29170; set sd_e 0.34681; set drp 1.1500; set ext 0 }
        "SLVT_TT_0300_55C" { set sd_s 0.49180; set sd_l 0.29170; set sd_e 0.34681; set drp 1.1500; set ext 0 }
        default {
            puts "WARN: Unknown corner_tag $corner_tag, falling back to LVT_TT_0400_55C"
            set sd_s 0.44760; set sd_l 0.25250; set sd_e 0.36724; set drp 1.1500; set ext 0
        }
    }
    # Scale lognormal sigmas by empirical sigma_mult (verified linear in Suite C ngspice sweep)
    set s_eff [expr {$sd_s * $sigma_mult}]
    set l_eff [expr {$sd_l * $sigma_mult}]
    set e_eff [expr {$sd_e * $sigma_mult}]
    set k [expr {double($target_sigma)}]
    set late_sync [expr {exp($k * $s_eff - 0.5 * $s_eff * $s_eff) * $drp}]
    set late_lags [expr {exp($k * $l_eff - 0.5 * $l_eff * $l_eff) * $drp}]
    if {$late_lags > $late_sync} { set late_lags $late_sync }
    set early_val [expr {exp(-$k * $e_eff)}]
    if {$early_val < 0.15} { set early_val 0.15 }
    if {$ext == 1} {
        set late_sync [expr {1.0 + ($late_sync - 1.0) * 0.65}]
        set late_lags [expr {1.0 + ($late_lags - 1.0) * 0.85}]
        if {$late_lags > $late_sync} { set late_lags $late_sync }
        set early_val [expr {1.0 - (1.0 - $early_val) * 0.65}]
    }
    set late_val [expr {$mode eq "sync" ? $late_sync : $late_lags}]
    set late_fmt  [format "%.4f" $late_val]
    set early_fmt [format "%.4f" $early_val]
    set_timing_derate -late  $late_fmt
    set_timing_derate -early $early_fmt
    puts "Applied Variable-Sigma MC OCV derates for $corner_tag ($mode, k=${target_sigma}sigma, mult=${sigma_mult}x): -late $late_fmt -early $early_fmt"
}

# Pre-computed lookup reference (LVT_TT_0400_55C, sigma_mult=1.0x):
#   k=1.5sigma (row_exceed= 6.681%): sync_late=2.0360  lags_late=1.6268  early=0.5765  w1_lags_spdup_vs_4p8s=2.02x
#   k=2.0sigma (row_exceed= 2.275%): sync_late=2.5467  lags_late=1.8457  early=0.4798  w1_lags_spdup_vs_4p8s=1.81x
#   k=2.5sigma (row_exceed= 0.621%): sync_late=3.1854  lags_late=2.0941  early=0.3993  w1_lags_spdup_vs_4p8s=1.63x
#   k=3.0sigma (row_exceed= 0.135%): sync_late=3.9844  lags_late=2.3759  early=0.3323  w1_lags_spdup_vs_4p8s=1.47x
#   k=3.5sigma (row_exceed= 0.023%): sync_late=4.9838  lags_late=2.6956  early=0.2766  w1_lags_spdup_vs_4p8s=1.32x
#   k=4.0sigma (row_exceed= 0.003%): sync_late=6.2338  lags_late=3.0584  early=0.2302  w1_lags_spdup_vs_4p8s=1.19x
#   k=4.8sigma (row_exceed= 0.000%): sync_late=8.9180  lags_late=3.7430  early=0.1716  w1_lags_spdup_vs_4p8s=1.00x
#   k=5.5sigma (row_exceed= 0.000%): sync_late=12.1994  lags_late=4.4666  early=0.1500  w1_lags_spdup_vs_4p8s=0.86x
