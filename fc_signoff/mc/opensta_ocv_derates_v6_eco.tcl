# =============================================================================
# OpenSTA Variable-Sigma OCV Timing Derates for v6-ECO Frozen Macros (9 Blocks)
# Usage in compression-fc top-level STA:
#   source /home/matt/compression/fc_signoff/mc/opensta_ocv_derates_v6_eco.tcl
#   apply_mc_ocv_derates_v6 LVT_TT_0400_55C lags 3.0 1.0  ;# 3-sigma default
#   apply_mc_ocv_derates_v6 LVT_TT_0400_55C lags 4.8 1.0  ;# 4.8-sigma zero-defect
#   apply_mc_ocv_derates_v6 LVT_TT_0400_55C lags 2.0 1.0  ;# FT_BootClamp 2-sigma
# =============================================================================
proc apply_mc_ocv_derates_v6 { corner_tag {mode "lags"} {target_sigma 3.0} {sigma_mult 1.0} } {
    switch -exact -- $corner_tag {
        "RVT_TT_0700_25C" { set sd_s 0.17338; set sd_l 0.04330; set sd_e 0.11633; set drp 1.0372; set ext 0 }
        "RVT_SS_0630_85C" { set sd_s 0.21156; set sd_l 0.04330; set sd_e 0.11633; set drp 1.0372; set ext 1 }
        "RVT_FF_0770_0C" { set sd_s 0.14791; set sd_l 0.04330; set sd_e 0.09687; set drp 1.0372; set ext 1 }
        "RVT_TT_0450_55C" { set sd_s 0.52118; set sd_l 0.25970; set sd_e 0.43967; set drp 1.1500; set ext 0 }
        "RVT_SS_0450_85C" { set sd_s 0.51538; set sd_l 0.25970; set sd_e 0.43967; set drp 1.1500; set ext 1 }
        "LVT_TT_0450_55C" { set sd_s 0.43454; set sd_l 0.25970; set sd_e 0.43967; set drp 1.1500; set ext 0 }
        "LVT_TT_0400_55C" { set sd_s 0.56495; set sd_l 0.27450; set sd_e 0.43967; set drp 1.1500; set ext 0 }
        "LVT_TT_0340_55C" { set sd_s 0.66357; set sd_l 0.33300; set sd_e 0.43967; set drp 1.1500; set ext 0 }
        "LVT_TT_0300_55C" { set sd_s 0.66404; set sd_l 0.33300; set sd_e 0.43967; set drp 1.1500; set ext 0 }
        "SLVT_TT_0400_55C" { set sd_s 0.29424; set sd_l 0.17310; set sd_e 0.43967; set drp 1.1500; set ext 0 }
        "SLVT_TT_0340_55C" { set sd_s 0.63969; set sd_l 0.37540; set sd_e 0.45497; set drp 1.1500; set ext 0 }
        "SLVT_TT_0300_55C" { set sd_s 0.63720; set sd_l 0.37540; set sd_e 0.45497; set drp 1.1500; set ext 0 }
        default {
            puts "WARN: Unknown corner_tag $corner_tag, using LVT_TT_0400_55C"
            set sd_s 0.56495; set sd_l 0.27450; set sd_e 0.43967; set drp 1.1500; set ext 0
        }
    }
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
    puts "Applied v6-ECO Variable-Sigma OCV ($corner_tag, $mode, k=${target_sigma}s, mult=${sigma_mult}x): -late $late_fmt -early $early_fmt"
}
