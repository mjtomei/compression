# 2D Spatial Recursive-Bisection Balanced Buffer Tree Builder (Post-GPL, Pre-DPL/CTS)
# Eliminates 8-stage repair_design linear daisy-chains & high-cap cross-die fanout nets
# by clustering every fo > 14 net strictly by real 2D (x, y) placement coordinates!

proc sp_clamp {v lo hi} {
  if {$v < $lo} { return $lo }
  if {$v > $hi} { return $hi }
  return $v
}

proc sp_net_drv_xy {net} {
  foreach it [$net getITerms] {
    if {[[$it getMTerm] getIoType] eq "OUTPUT"} {
      return [[$it getInst] getLocation]
    }
  }
  foreach bt [$net getBTerms] {
    if {[$bt getIoType] eq "INPUT"} {
      set bps [$bt getBPins]
      if {[llength $bps] > 0} {
        set bb [[lindex $bps 0] getBBox]
        return [list [expr {([$bb xMin] + [$bb xMax]) / 2}] [expr {([$bb yMin] + [$bb yMax]) / 2}]]
      }
    }
  }
  return [list 129600 118800]
}

proc sp_bisect_2d {items max_sz} {
  set n [llength $items]
  if {$n <= $max_sz} {
    return [list $items]
  }
  set first [lindex $items 0]
  set xmin [lindex $first 0]; set xmax $xmin
  set ymin [lindex $first 1]; set ymax $ymin
  foreach e $items {
    set x [lindex $e 0]; set y [lindex $e 1]
    if {$x < $xmin} { set xmin $x }
    if {$x > $xmax} { set xmax $x }
    if {$y < $ymin} { set ymin $y }
    if {$y > $ymax} { set ymax $y }
  }
  if {($xmax - $xmin) >= ($ymax - $ymin)} {
    set sorted [lsort -integer -index 0 $items]
  } else {
    set sorted [lsort -integer -index 1 $items]
  }
  set mid [expr {$n / 2}]
  set left  [lrange $sorted 0 [expr {$mid - 1}]]
  set right [lrange $sorted $mid end]
  return [concat [sp_bisect_2d $left $max_sz] [sp_bisect_2d $right $max_sz]]
}

proc sp_build_tree {blk m_leaf m_trunk root_net drv_x drv_y load_items fan_leaf radix tid} {
  set cx_lo 5400; set cx_hi 253800; set cy_lo 5400; set cy_hi 232200
  set n_bufs 0
  set clusters [sp_bisect_2d $load_items $fan_leaf]
  set lvl 0
  set cur_level {}
  set idx 0
  foreach cl $clusters {
    set sx 0.0; set sy 0.0
    foreach e $cl {
      set sx [expr {$sx + [lindex $e 0]}]
      set sy [expr {$sy + [lindex $e 1]}]
    }
    set cnt [llength $cl]
    set cx [expr {int($sx / $cnt)}]
    set cy [expr {int($sy / $cnt)}]
    set bx [sp_clamp [expr {int(0.25 * $drv_x + 0.75 * $cx)}] $cx_lo $cx_hi]
    set by [sp_clamp [expr {int(0.25 * $drv_y + 0.75 * $cy)}] $cy_lo $cy_hi]
    set ln [odb::dbNet_create $blk "_sp_n_${tid}_${lvl}_${idx}"]
    set bi [odb::dbInst_create $blk $m_leaf "_sp_b_${tid}_${lvl}_${idx}"]
    $bi setLocation $bx $by
    $bi setPlacementStatus PLACED
    [$bi findITerm "Y"] connect $ln
    foreach e $cl {
      set it [lindex $e 2]
      $it disconnect
      $it connect $ln
    }
    lappend cur_level [list $bx $by [$bi findITerm "A"]]
    incr idx
    incr n_bufs
  }
  while {[llength $cur_level] > $radix} {
    incr lvl
    set clusters [sp_bisect_2d $cur_level $radix]
    set next_level {}
    set idx 0
    foreach cl $clusters {
      set sx 0.0; set sy 0.0
      foreach e $cl {
        set sx [expr {$sx + [lindex $e 0]}]
        set sy [expr {$sy + [lindex $e 1]}]
      }
      set cnt [llength $cl]
      set cx [expr {int($sx / $cnt)}]
      set cy [expr {int($sy / $cnt)}]
      set bx [sp_clamp [expr {int(0.35 * $drv_x + 0.65 * $cx)}] $cx_lo $cx_hi]
      set by [sp_clamp [expr {int(0.35 * $drv_y + 0.65 * $cy)}] $cy_lo $cy_hi]
      set ln [odb::dbNet_create $blk "_sp_n_${tid}_${lvl}_${idx}"]
      set bi [odb::dbInst_create $blk $m_trunk "_sp_b_${tid}_${lvl}_${idx}"]
      $bi setLocation $bx $by
      $bi setPlacementStatus PLACED
      [$bi findITerm "Y"] connect $ln
      foreach e $cl {
        set it [lindex $e 2]
        $it connect $ln
      }
      lappend next_level [list $bx $by [$bi findITerm "A"]]
      incr idx
      incr n_bufs
    }
    set cur_level $next_level
  }
  foreach e $cur_level {
    set it [lindex $e 2]
    $it connect $root_net
  }
  return [list $n_bufs [expr {$lvl + 1}]]
}

proc run_spatial_tree_buffering {{fo_thresh 32} {fan_leaf 14} {radix 10}} {
  set db [ord::get_db]
  set blk [[$db getChip] getBlock]
  set m_leaf  [$db findMaster "BUFx8_ASAP7_75t_SL"]
  set m_trunk [$db findMaster "BUFx12f_ASAP7_75t_SL"]
  if {$m_leaf eq "NULL" || $m_trunk eq "NULL"} { error "Missing BUFx8/BUFx12f master!" }
  set cx_lo 5400; set cx_hi 253800; set cy_lo 5400; set cy_hi 232200

  # Pass 0: collect all non-clock high-fanout signal nets
  array set hi_fo {}
  set cand_nets {}
  foreach net [$blk getNets] {
    if {[$net getSigType] ne "SIGNAL"} { continue }
    set nn [$net getName]
    if {$nn eq "clk" || [string match "*gclk*" $nn] || [string match "u_icg_*" $nn] || [string match "clk_*" $nn]} { continue }
    set is_clk 0
    set n_in 0
    foreach it [$net getITerms] {
      set mn [[$it getMTerm] getName]
      if {$mn eq "CLK" || $mn eq "GCLK"} { set is_clk 1; break }
      if {[[$it getMTerm] getIoType] eq "INPUT"} { incr n_in }
    }
    if {$is_clk} { continue }
    if {$n_in > $fo_thresh} {
      set hi_fo($nn) $n_in
      lappend cand_nets $net
    }
  }
  puts "SPATIAL_BUF: found [llength $cand_nets] signal nets with fanout > $fo_thresh" ; flush stdout

  # Pass 1: identify high-fanout INV/CKINV loads to root-tap in parallel & pull next to driver
  array set root_tap_it {}
  set n_tapped_inv 0
  foreach net $cand_nets {
    set nn [$net getName]
    if {$nn eq "rst_n"} { continue }
    set dloc [sp_net_drv_xy $net]
    set dx [lindex $dloc 0]; set dy [lindex $dloc 1]
    set off 0
    foreach it [$net getITerms] {
      if {[[$it getMTerm] getIoType] ne "INPUT"} { continue }
      set inst [$it getInst]
      set mname [[$inst getMaster] getName]
      if {[string match "INV*" $mname] || [string match "CKINV*" $mname]} {
        set yit [$inst findITerm "Y"]
        if {$yit ne "NULL"} {
          set ynet [$yit getNet]
          if {$ynet ne "NULL" && [info exists hi_fo([$ynet getName])]} {
            set root_tap_it($it) 1
            incr off 540
            $inst setLocation [sp_clamp [expr {$dx + $off}] $cx_lo $cx_hi] [sp_clamp $dy $cy_lo $cy_hi]
            $inst setPlacementStatus PLACED
            incr n_tapped_inv
          }
        }
      }
    }
  }
  puts "SPATIAL_BUF: parallel root-tapped & driver-colocated $n_tapped_inv high-fanout INVs" ; flush stdout

  # Pass 2: build 2D spatial recursive-bisection balanced BUFx16f trees
  set tid 0
  set tot_bufs 0
  set tot_trees 0
  set max_depth 0
  foreach net $cand_nets {
    set nn [$net getName]
    set dloc [sp_net_drv_xy $net]
    set dx [lindex $dloc 0]; set dy [lindex $dloc 1]
    set loads {}
    foreach it [$net getITerms] {
      if {[[$it getMTerm] getIoType] ne "INPUT"} { continue }
      if {[info exists root_tap_it($it)]} { continue }
      set loc [[$it getInst] getLocation]
      lappend loads [list [lindex $loc 0] [lindex $loc 1] $it]
    }
    set nl [llength $loads]
    if {$nn eq "rst_n" || $nl > 2000} {
      if {$nl > 32} {
        set r [sp_build_tree $blk $m_leaf $m_trunk $net $dx $dy $loads 32 12 $tid]
        incr tot_bufs [lindex $r 0]
        incr tot_trees
        puts "SPATIAL_BUF: mega-net $nn ($nl sinks) -> [lindex $r 0] bufs (depth=[lindex $r 1])" ; flush stdout
        incr tid
      }
    } elseif {$nl > $fo_thresh} {
      set r [sp_build_tree $blk $m_leaf $m_trunk $net $dx $dy $loads $fan_leaf $radix $tid]
      incr tot_bufs [lindex $r 0]
      incr tot_trees
      if {[lindex $r 1] > $max_depth} { set max_depth [lindex $r 1] }
      incr tid
    }
  }
  puts "SPATIAL_BUF_DONE: trees=$tot_trees total_bufs=$tot_bufs max_sig_depth=$max_depth" ; flush stdout
}
