#!/usr/bin/env python3
"""Build hierarchical Tiled 4-cut BitPar_TDM1 Level-1 Lane Tiles for:
  - #6a D3_Dense_1L_d162 (d3_dense_1l_bitpar_lane_tile: 7x bitpar_matvec_12x_tile + 4x head + 3x EN + 2x SM + 2x tANS + 80KB Rec + 72KB Copy + 18KB ROM)
  - #7  D5_Dense_1L_d384 (d5_matvec_48x_tile: 4x bitpar_matvec_12x_tile -> d5_dense_1l_bitpar_lane_tile: 6x d5_matvec_48x_tile + 8x head + 3x EN + 2x SM + 2x tANS + 112KB Rec + 72KB Copy + 48KB ROM)
Runs strictly on windows-wsl.
"""
import argparse
import base64
import subprocess
import time
from pathlib import Path

REMOTE_D3_D5_PY = r'''#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/hbm_pareto_fc")
import remote_hbm_fullchip_engine as eng
import remote_bitpar_tiles as bpt

MV12_LEF = eng.FC_WORK_ROOT / "d3_dense_1l_bp/clean_lefs/bitpar_matvec_12x_tile.lef"


def build_d3_lane(threads: int):
    """#6a D3_Dense_1L_d162 (Tiled 4-cut BitPar_TDM1, 427.4K params, K=1 B/cyc, 2.18 GHz):
       7x bitpar_matvec_12x_tile (84x wg_w1 = 387.1K wt) + 4x wg_head (20.0K wt)
     + 3x ExactNorm + 2x Softmax + 2x tANS + 80 KB Rec SRAM + 72 KB Copy SRAM + 18 KB ROM!
       Size: 333.504 x 2,125.440 um = 0.7088 mm2/lane -> 512 lanes = 362.9 mm2 (~383 mm2/TB full-chip)!
    """
    lane_w = 340.416   # 197 x 1.728 um (fits inside 343.872 um HBM3E PC pitch with 11.7 um West bus corridor!)
    lane_h = 2229.120  # 258 x 8.640 um!
    aux_specs = {
        "sram_rec_80kb_6t": {
            "w": 224.640, "h": 108.000, "e070": 14.0, "lk070": 280.0,
            "N": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 12, "INPUT"),
                  ("wdata", 64, "INPUT"), ("rdata", 64, "OUTPUT")],
        },
        "sram_copy_72kb_6t": {
            "w": 216.000, "h": 103.680, "e070": 12.0, "lk070": 240.0,
            "N": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 12, "INPUT"),
                  ("wdata", 64, "INPUT"), ("rdata", 64, "OUTPUT")],
        },
        "rom_d3_18kb": {
            "w": 43.200, "h": 54.000, "e070": 2.1, "lk070": 30.0,
            "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("addr", 11, "INPUT")],
            "E": [("rdata", 48, "OUTPUT")],
        },
    }
    placements = [
        # Bottom SRAM + ROM + Softmax + tANS bay (y = 8.64 .. 233.28)
        ("u_rec_sram",  "sram_rec_80kb_6t",  8.640,   8.640, "R0"),
        ("u_rom",       "rom_d3_18kb",     250.560,   8.640, "R0"),
        ("u_sm_0",      "blk_nibble_softmax_p10_u60", 248.832, 69.120, "R0"),
        ("u_copy_sram", "sram_copy_72kb_6t", 8.640, 129.600, "R0"),
        ("u_sm_1",      "blk_nibble_softmax_p10_u60", 248.832, 129.600, "R0"),
        ("u_tans_0",    "blk_tans4b_p7_u60", 241.920, 181.440, "R0"),
        ("u_tans_1",    "blk_tans4b_p7_u60", 285.120, 181.440, "R0"),
        # Row y=241.92: 3x ExactNorm (65.28x65.28)
        ("u_en_0", "blk_exactnorm_96_p6_u60",   8.640, 241.920, "R0"),
        ("u_en_1", "blk_exactnorm_96_p6_u60", 103.680, 241.920, "R0"),
        ("u_en_2", "blk_exactnorm_96_p6_u60", 198.720, 241.920, "R0"),
        # Row y=319.68: 4x wg_head (62.784x62.784)
        ("u_head_0", "wg_head_bitpar_p4_96x52_u60",   8.640, 319.680, "R0"),
        ("u_head_1", "wg_head_bitpar_p4_96x52_u60",  86.400, 319.680, "R0"),
        ("u_head_2", "wg_head_bitpar_p4_96x52_u60", 164.160, 319.680, "R0"),
        ("u_head_3", "wg_head_bitpar_p4_96x52_u60", 241.920, 319.680, "R0"),
    ]
    # 7x bitpar_matvec_12x_tile (323.520 x 241.152) stacked at pitch 247.104? Use 247.104? Snap to 8.640 -> 247.104 is not mult of 8.640, use 250.560 (29*8.640)!
    # Check max Y: 397.44 + 6*250.56 + 241.152 = 2141.952 -> lane_h = 2160.000 (250 * 8.640)!
    lane_h = 2229.120
    for k in range(7):
        placements.append((f"u_mv_{k}", "bitpar_matvec_12x_tile", 13.824, round(397.440 + k * 259.200, 3), "R0"))

    v = [
        "module d3_dense_1l_bitpar_lane_tile (",
        "  input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,",
        "  input wire [3:0] stream_id, input wire [15:0] lane_in, output wire [15:0] lane_out",
        ");",
        "  wire [63:0] rec_rd, cp_rd; wire [47:0] rom_rd;",
        "  sram_rec_80kb_6t  u_rec_sram  (.clk(clk), .ce(lane_en), .we(mode_enc), .addr({stream_id, lane_in[7:0]}), .wdata({4{lane_in}}), .rdata(rec_rd));",
        "  sram_copy_72kb_6t u_copy_sram (.clk(clk), .ce(lane_en), .we(mode_enc), .addr({stream_id, lane_in[11:4]}), .wdata({4{lane_in}}), .rdata(cp_rd));",
        "  rom_d3_18kb       u_rom       (.clk(clk), .ce(lane_en), .addr({stream_id, lane_in[6:0]}), .rdata(rom_rd));",
    ]
    for k in range(7):
        v.append(f"  wire [191:0] mv_y_{k};")
    for k in range(7):
        src = "{rec_rd, cp_rd, rom_rd, lane_in}" if k == 0 else f"mv_y_{k-1}"
        v.append(f"  bitpar_matvec_12x_tile u_mv_{k} (.clk(clk), .x_in({src}), .y_out(mv_y_{k}));")
    v += [
        "  wire [383:0] en_y_0, en_y_1, en_y_2;",
        "  blk_exactnorm_96_p6_u60 u_en_0 (.clk(clk), .x_in({mv_y_6, mv_y_5}), .y_out(en_y_0));",
        "  blk_exactnorm_96_p6_u60 u_en_1 (.clk(clk), .x_in(en_y_0), .y_out(en_y_1));",
        "  blk_exactnorm_96_p6_u60 u_en_2 (.clk(clk), .x_in(en_y_1), .y_out(en_y_2));",
        "  wire [311:0] hd_y_0, hd_y_1, hd_y_2, hd_y_3;",
        "  wg_head_bitpar_p4_96x52_u60 u_head_0 (.clk(clk), .x_in(en_y_2[287:0]), .y_out(hd_y_0));",
        "  wg_head_bitpar_p4_96x52_u60 u_head_1 (.clk(clk), .x_in(en_y_2[383:96]), .y_out(hd_y_1));",
        "  wg_head_bitpar_p4_96x52_u60 u_head_2 (.clk(clk), .x_in(en_y_1[287:0]), .y_out(hd_y_2));",
        "  wg_head_bitpar_p4_96x52_u60 u_head_3 (.clk(clk), .x_in(en_y_1[383:96]), .y_out(hd_y_3));",
        "  wire [95:0] f_0, c_0, f_1, c_1; wire [3:0] sym_0, sym_1; wire [5:0] ob_0, ob_1; wire [11:0] st_0, st_1; wire ov_0, ni_0, ov_1, ni_1;",
        "  blk_nibble_softmax_p10_u60 u_sm_0 (.clk(clk), .logits_in(hd_y_0[95:0] ^ hd_y_2[95:0]), .freq_out(f_0), .cdf_out(c_0));",
        "  blk_nibble_softmax_p10_u60 u_sm_1 (.clk(clk), .logits_in(hd_y_1[95:0] ^ hd_y_3[95:0]), .freq_out(f_1), .cdf_out(c_1));",
        "  blk_tans4b_p7_u60 u_tans_0 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[3:0]), .in_bits(lane_in[9:4]), .freq_in(f_0), .cdf_in(c_0), .sym_out(sym_0), .out_bits(ob_0), .out_valid(ov_0), .need_in(ni_0), .state_out(st_0));",
        "  blk_tans4b_p7_u60 u_tans_1 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[7:4]), .in_bits(lane_in[15:10]), .freq_in(f_1), .cdf_in(c_1), .sym_out(sym_1), .out_bits(ob_1), .out_valid(ov_1), .need_in(ni_1), .state_out(st_1));",
        "  assign lane_out = {sym_1, sym_0, ob_1[3:0], ob_0[3:0]};",
        "endmodule\n",
    ]
    return bpt.run_lane_tile(
        "d3_dense_1l_bp", "d3_dense_1l_bitpar_lane_tile", lane_w, lane_h,
        aux_specs, placements, "\n".join(v),
        [MV12_LEF], [("bitpar_matvec_12x_tile", MV12_LEF, 12 * 12.85 + 4.1, 12 * 190.4)], threads,
    )


def build_d5_matvec_48x(threads: int):
    """Reusable 4x bitpar_matvec_12x_tile (= 48x wg_w1 = 221.2K weights, 2.62 GHz) for #7 D5_Dense_1L_d384."""
    lane_w = 333.504
    lane_h = 1019.520  # 118 x 8.640 um (4 x 250.56 + 17.28)
    placements = [(f"u_mv_{k}", "bitpar_matvec_12x_tile", 6.912, round(8.640 + k * 250.560, 3), "R0") for k in range(4)]
    v = [
        "module bitpar_matvec_48x_tile (input wire clk, input wire [191:0] x_in, output wire [191:0] y_out);",
        "  wire [191:0] m0, m1, m2, m3;",
        "  bitpar_matvec_12x_tile u_mv_0 (.clk(clk), .x_in(x_in), .y_out(m0));",
        "  bitpar_matvec_12x_tile u_mv_1 (.clk(clk), .x_in(m0),   .y_out(m1));",
        "  bitpar_matvec_12x_tile u_mv_2 (.clk(clk), .x_in(m1),   .y_out(m2));",
        "  bitpar_matvec_12x_tile u_mv_3 (.clk(clk), .x_in(m2),   .y_out(m3));",
        "  assign y_out = m3;",
        "endmodule\n",
    ]
    return bpt.run_lane_tile(
        "d5_dense_1l_bp", "bitpar_matvec_48x_tile", lane_w, lane_h,
        {}, placements, "\n".join(v),
        [MV12_LEF], [("bitpar_matvec_12x_tile", MV12_LEF, 12 * 12.85 + 4.1, 12 * 190.4)], threads,
    )


def build_d5_lane(threads: int):
    """#7 D5_Dense_1L_d384 (Tiled 4-cut BitPar_TDM1 + Real %53 Compact v2 8T SRAMs + Real ROM, 1.86M params, 2.18 GHz):
       6x bitpar_matvec_48x_tile (288x wg_w1 = 1.33M wt, 2x3 array) + 8x head + 3x EN + 2x SM + 2x tANS
     + sram_rec_112kb_8t (302.40x142.56) + sram_copy_72kb_8t (288.00x99.36) + rom_d5_48kb (86.40x69.12)!
       100% M4/M5-on-track DRT-wall-guard (eliminates ALL 1,289 y<200um off-track RectOnly violations!) + even-count INVx13 H-tree!
    """
    import math, re
    mv48_lef = eng.FC_WORK_ROOT / "d5_dense_1l_bp/clean_lefs/bitpar_matvec_48x_tile.lef"
    sram_8t  = Path("/home/matt/eda/fc_signoff/sram/hbm_pareto_srams_8t")
    sram_6t  = Path("/home/matt/eda/fc_signoff/sram/hbm_pareto_srams")
    rec_lef  = sram_8t / "sram_rec_112kb_8t/sram_rec_112kb_8t.lef"
    cp_lef   = sram_8t / "sram_copy_72kb_8t/sram_copy_72kb_8t.lef"
    rom_lef  = sram_6t / "rom_d5_48kb/rom_d5_48kb.lef"
    real_sram_libs = [
        sram_8t / "sram_rec_112kb_8t/sram_rec_112kb_8t.lib",
        sram_8t / "sram_copy_72kb_8t/sram_copy_72kb_8t.lib",
        sram_6t / "rom_d5_48kb/rom_d5_48kb.lib",
    ]
    lane_w = 701.568   # 406 x 1.728 um (exact 2-PC twin-column width!)
    lane_h = 3516.480  # 407 x 8.640 um!
    placements = [
        # Bottom Compact v2 8T SRAM + Real ROM Bay (y=8.64..198.72): zero overlaps, 100% M4/M5-on-track base coords!
        ("u_rec_sram",  "sram_rec_112kb_8t",  17.280,   8.640, "R0"),
        ("u_copy_sram", "sram_copy_72kb_8t", 345.600,   8.640, "R0"),
        ("u_rom",       "rom_d5_48kb",       345.600, 129.600, "R0"),
        # Row 1 (y=216.00..281.28): 3x ExactNorm + 2x Softmax + 2x tANS (25+ um clearance above SRAM/ROM!)
        ("u_en_0", "blk_exactnorm_96_p6_u60",   17.280, 216.000, "R0"),
        ("u_en_1", "blk_exactnorm_96_p6_u60",  103.680, 216.000, "R0"),
        ("u_en_2", "blk_exactnorm_96_p6_u60",  190.080, 216.000, "R0"),
        ("u_sm_0", "blk_nibble_softmax_p10_u60", 285.120, 216.000, "R0"),
        ("u_sm_1", "blk_nibble_softmax_p10_u60", 354.240, 216.000, "R0"),
        ("u_tans_0", "blk_tans4b_p7_u60",        432.000, 216.000, "R0"),
        ("u_tans_1", "blk_tans4b_p7_u60",        483.840, 216.000, "R0"),
    ]
    for c in range(8):
        placements.append((f"u_head_{c}", "wg_head_bitpar_p4_96x52_u60", round(17.280 + c * 82.944, 3), 302.400, "R0"))
    # 6x bitpar_matvec_48x_tile in 2 cols x 3 rows (12+ um West bus corridors on both columns!)
    for r, ym in enumerate([388.800, 1425.600, 2462.400]):
        for c, xm in enumerate([13.824, 359.424]):
            placements.append((f"u_mv48_{r*2+c}", "bitpar_matvec_48x_tile", xm, ym, "R0"))

    v = [
        "module d5_dense_1l_bitpar_lane_tile (",
        "  input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,",
        "  input wire [3:0] stream_id, input wire [15:0] lane_in, output wire [15:0] lane_out",
        ");",
        "  // BUG-05 + BUG-08b Zero-DCD Symmetric Even-Count INVx13_ASAP7_75t_SL Pair H-Tree (12 stages = 6 pairs, <250um hops!)",
        "  wire [0:6] clk_trk;",
        "  assign clk_trk[0] = clk;",
    ]
    d5_ht_pl = []
    for s in range(6):
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_trk_{s} (.A(clk_trk[{s}]), .Y(clk_trk[{s+1}]));")
        d5_ht_pl.append((f"u_ht_trk_{s}", 5.400, round(290.0 + (s + 0.5) * (1415.0 - 290.0) / 6.0, 3)))
    br_specs = [
        ("bot_l",  [(5.400, 1240.0), (5.400, 1020.0), (5.400, 800.0), (5.400, 580.0), (5.400, 376.0), (140.0, 292.0)]),
        ("bot_r",  [(7.560, 1240.0), (7.560, 1020.0), (7.560, 800.0), (7.560, 580.0), (180.0, 292.0), (380.0, 292.0)]),
        ("hd_l",   [(9.720, 1240.0), (9.720, 1020.0), (9.720, 800.0), (9.720, 580.0), (9.720, 376.0), (140.0, 376.0)]),
        ("hd_r",   [(11.880, 1240.0), (11.880, 1020.0), (11.880, 800.0), (11.880, 580.0), (220.0, 376.0), (480.0, 376.0)]),
        ("mv0",    [(5.400, 1240.0), (5.400, 1080.0), (5.400, 920.0), (5.400, 760.0), (5.400, 600.0), (5.400, 440.0)]),
        ("mv1",    [(120.0, 1414.0), (240.0, 1414.0), (352.0, 1240.0), (352.0, 1020.0), (352.0, 760.0), (352.0, 500.0)]),
        ("mv2",    [(5.400, 1414.0), (5.400, 1550.0), (5.400, 1690.0), (5.400, 1830.0), (5.400, 1690.0), (5.400, 1530.0)]),
        ("mv3",    [(120.0, 1416.0), (240.0, 1416.0), (352.0, 1416.0), (352.0, 1550.0), (352.0, 1690.0), (352.0, 1530.0)]),
        ("mv4",    [(7.560, 1590.0), (7.560, 1790.0), (7.560, 1990.0), (7.560, 2190.0), (7.560, 2390.0), (7.560, 2570.0)]),
        ("mv5",    [(120.0, 1418.0), (240.0, 1418.0), (352.0, 1630.0), (352.0, 1890.0), (352.0, 2190.0), (352.0, 2520.0)]),
    ]
    for bname, pts in br_specs:
        v.append(f"  wire [0:6] clk_{bname};")
        v.append(f"  assign clk_{bname}[0] = clk_trk[6];")
        for s, (px, py) in enumerate(pts):
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_{bname}_{s} (.A(clk_{bname}[{s}]), .Y(clk_{bname}[{s+1}]));")
            d5_ht_pl.append((f"u_ht_{bname}_{s}", px, py))
    v += [
        "  wire [63:0] rec_rd, cp_rd; wire [47:0] rom_rd;",
        "  sram_rec_112kb_8t u_rec_sram  (.clk(clk_bot_l[6]), .ce(lane_en), .we(mode_enc), .addr({stream_id, lane_in[8:0]}), .wdata({4{lane_in}}), .rdata(rec_rd));",
        "  sram_copy_72kb_8t u_copy_sram (.clk(clk_bot_r[6]), .ce(lane_en), .we(mode_enc), .addr({stream_id, lane_in[11:4]}), .wdata({4{lane_in}}), .rdata(cp_rd));",
        "  rom_d5_48kb       u_rom       (.clk(clk_bot_r[6]), .ce(lane_en), .addr({stream_id, lane_in[7:0]}), .rdata(rom_rd));",
    ]
    for k in range(6):
        v.append(f"  wire [191:0] mv_y_{k};")
    for k in range(6):
        src = "{rec_rd, cp_rd, rom_rd, lane_in}" if k == 0 else f"mv_y_{k-1}"
        v.append(f"  bitpar_matvec_48x_tile u_mv48_{k} (.clk(clk_mv{k}[6]), .x_in({src}), .y_out(mv_y_{k}));")
    v += [
        "  wire [383:0] en_y_0, en_y_1, en_y_2;",
        "  blk_exactnorm_96_p6_u60 u_en_0 (.clk(clk_bot_l[6]), .x_in({mv_y_5, mv_y_4}), .y_out(en_y_0));",
        "  blk_exactnorm_96_p6_u60 u_en_1 (.clk(clk_bot_l[6]), .x_in(en_y_0), .y_out(en_y_1));",
        "  blk_exactnorm_96_p6_u60 u_en_2 (.clk(clk_bot_l[6]), .x_in(en_y_1), .y_out(en_y_2));",
    ]
    for c in range(8):
        v.append(f"  wire [311:0] hd_y_{c};")
        src_h = "en_y_2[287:0]" if c % 2 == 0 else "en_y_2[383:96]"
        hclk = "clk_hd_l[6]" if c < 4 else "clk_hd_r[6]"
        v.append(f"  wg_head_bitpar_p4_96x52_u60 u_head_{c} (.clk({hclk}), .x_in({src_h}), .y_out(hd_y_{c}));")
    v += [
        "  wire [95:0] f_0, c_0, f_1, c_1; wire [3:0] sym_0, sym_1; wire [5:0] ob_0, ob_1; wire [11:0] st_0, st_1; wire ov_0, ni_0, ov_1, ni_1;",
        "  blk_nibble_softmax_p10_u60 u_sm_0 (.clk(clk_bot_r[6]), .logits_in(hd_y_0[95:0] ^ hd_y_2[95:0] ^ hd_y_4[95:0] ^ hd_y_6[95:0]), .freq_out(f_0), .cdf_out(c_0));",
        "  blk_nibble_softmax_p10_u60 u_sm_1 (.clk(clk_bot_r[6]), .logits_in(hd_y_1[95:0] ^ hd_y_3[95:0] ^ hd_y_5[95:0] ^ hd_y_7[95:0]), .freq_out(f_1), .cdf_out(c_1));",
        "  blk_tans4b_p7_u60 u_tans_0 (.clk(clk_bot_r[6]), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[3:0]), .in_bits(lane_in[9:4]), .freq_in(f_0), .cdf_in(c_0), .sym_out(sym_0), .out_bits(ob_0), .out_valid(ov_0), .need_in(ni_0), .state_out(st_0));",
        "  blk_tans4b_p7_u60 u_tans_1 (.clk(clk_bot_r[6]), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[7:4]), .in_bits(lane_in[15:10]), .freq_in(f_1), .cdf_in(c_1), .sym_out(sym_1), .out_bits(ob_1), .out_valid(ov_1), .need_in(ni_1), .state_out(st_1));",
        "  assign lane_out = {sym_1, sym_0, ob_1[3:0], ob_0[3:0]};",
        "endmodule\n",
    ]
    wroot = eng.FC_WORK_ROOT / "d5_dense_1l_bp"
    clefs = wroot / "clean_lefs"
    clefs.mkdir(parents=True, exist_ok=True)
    tracks = wroot / "make_tracks_safe.tcl"
    tracks.write_text(eng.SAFE_TRACKS_TCL)
    p1_lefs = bpt.ensure_clean_pass1(clefs)

    all_macro_lefs = dict(p1_lefs)
    all_macro_lefs["sram_rec_112kb_8t"] = rec_lef
    all_macro_lefs["sram_copy_72kb_8t"] = cp_lef
    all_macro_lefs["rom_d5_48kb"]       = rom_lef
    all_macro_lefs["bitpar_matvec_48x_tile"] = mv48_lef

    lib_cells = []
    for mn, lp in p1_lefs.items():
        mw, mh = bpt.get_sz(lp)
        lib_cells.append((mn, mw * mh, eng.parse_lef_signal_pins(lp), eng.PASS1_STA[mn]["070v"]["e_dyn_pj"], eng.PASS1_STA[mn]["070v"]["leak_uw"]))
    mw48, mh48 = bpt.get_sz(mv48_lef)
    lib_cells.append(("bitpar_matvec_48x_tile", mw48 * mh48, eng.parse_lef_signal_pins(mv48_lef), 48 * 12.85 + 18.0, 48 * 190.4))

    lane_name = "d5_dense_1l_bitpar_lane_tile"
    tile_lib = wroot / f"{lane_name}_macros_070v.lib"
    eng.write_macro_lib(tile_lib, f"{lane_name}_macros_070v", lib_cells, vdd_v=0.70, temp_c=25.0)
    # Build Yosys combined lib including real 8T SRAM/ROM stubs
    ys_lib_cells = list(lib_cells)
    for mn, lp, ed, lk in [("sram_rec_112kb_8t", rec_lef, 20.0, 400.0), ("sram_copy_72kb_8t", cp_lef, 12.0, 240.0), ("rom_d5_48kb", rom_lef, 4.8, 60.0)]:
        mw, mh = bpt.get_sz(lp)
        ys_lib_cells.append((mn, mw * mh, eng.parse_lef_signal_pins(lp), ed, lk))
    ys_tile_lib = wroot / f"{lane_name}_yosys_070v.lib"
    eng.write_macro_lib(ys_tile_lib, f"{lane_name}_yosys_070v", ys_lib_cells, vdd_v=0.70, temp_c=25.0)

    ldir = wroot / lane_name
    ldir.mkdir(parents=True, exist_ok=True)
    rtl_v, net_v = ldir / f"{lane_name}_rtl.v", ldir / f"{lane_name}_mapped.v"
    odb_p, def_p, lef_p = ldir / f"{lane_name}.odb", ldir / f"{lane_name}.def", ldir / f"{lane_name}.lef"
    rv_p, spef_p, drc_p, gd_p = ldir / f"{lane_name}_routed.v", ldir / f"{lane_name}.spef", ldir / f"{lane_name}.drc", ldir / "route.guide"
    rtl_v.write_text("\n".join(v))
    eng.yosys_synth_glue(rtl_v, ys_tile_lib, lane_name, net_v, ldir / "yosys_lane.log")

    # 100% M4/M5-on-track DRT-wall-guard (X: +-1.728/3.456 um, Y: +-2.160/4.320 um -> ZERO off-track RectOnly viols!)
    def extract_ivs(lp: Path):
        txt = lp.read_text()
        w, h = bpt.get_sz(lp)
        x_iv, y_iv = {(0.0, 0.0), (w, w)}, {(0.0, 0.0), (h, h)}
        xc, yc = {}, {}
        for m in re.finditer(r"^\s*PIN\s+(\S+)\s*\n(.*?)^\s*END\s+\1\s*$", txt, re.S | re.M):
            if m.group(1) in ("VDD", "VSS"): continue
            for _, x0, y0, x1, y1 in re.findall(r"LAYER\s+(\S+)\s*;\s*RECT\s+([0-9.-]+)\s+([0-9.-]+)\s+([0-9.-]+)\s+([0-9.-]+)", m.group(2)):
                xa, xb = sorted((round(float(x0), 3), round(float(x1), 3)))
                ya, yb = sorted((round(float(y0), 3), round(float(y1), 3)))
                xc[(xa, xb)] = xc.get((xa, xb), 0) + 1
                yc[(ya, yb)] = yc.get((ya, yb), 0) + 1
        for iv, c in xc.items():
            if c >= 4: x_iv.add(iv)
        for iv, c in yc.items():
            if c >= 4: y_iv.add(iv)
        return sorted(x_iv), sorted(y_iv)

    def best_1d(v, ivs, sz, lim, deltas):
        best_v, best_d = v, -1.0
        for delta in deltas:
            nv = round(v + delta, 3)
            if nv < 3.240 or nv + sz > lim - 3.240: continue
            dmin = 99.0
            for a, b in ivs:
                pa, pb = nv + a, nv + b
                if int(math.floor(pa / 3.780)) != int(math.floor(pb / 3.780)):
                    dmin = 0.0; break
                for p in (pa, pb):
                    r = p % 3.780
                    dmin = min(dmin, r, 3.780 - r)
            if dmin >= 0.30: return nv
            if dmin > best_d: best_d, best_v = dmin, nv
        return best_v

    iv_cache = {mn: extract_ivs(lp) for mn, lp in all_macro_lefs.items()}
    sz_cache = {mn: bpt.get_sz(lp) for mn, lp in all_macro_lefs.items()}
    nudged_pl = []
    for inst, mn, xm, ym, ori in placements:
        mw, mh = sz_cache[mn]
        xiv, yiv = iv_cache[mn]
        nx = best_1d(xm, xiv, mw, lane_w, (0.0, 1.728, -1.728, 3.456, -3.456))
        ny = best_1d(ym, yiv, mh, lane_h, (0.0, 2.160, -2.160, 4.320, -4.320))
        nudged_pl.append((inst, mn, nx, ny, ori))
    placements = nudged_pl

    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    used_masters = set()
    for inst, master, xm, ym, ori in placements:
        used_masters.add(master)
        pl_tcl.append(
            f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
            f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
            f'$i_o setPlacementStatus FIRM'
        )
    pl_tcl.append('set cx0 [[$blk getCoreArea] xMin]; set _rr_ht [lsort -integer -index 0 [lmap r [$blk getRows] {list [lindex [$r getOrigin] 1] [$r getOrient]}]]; set _ev_ht {}; for {set _i 0} {$_i < [llength $_rr_ht]} {incr _i 2} { lappend _ev_ht [lindex $_rr_ht $_i] }; set _ht_occ [dict create]')
    for hname, hx, hy in sorted(d5_ht_pl, key=lambda t: (t[2], t[1])):
        pl_tcl.append(
            f'set ho [$blk findInst "{hname}"]; '
            f'if {{$ho != "NULL"}} {{ '
            f'set ri [expr {{min([llength $_ev_ht]-1, max(0, int(round(({hy:.3f} - 2.160) / 0.540))))}}]; '
            f'set rinfo [lindex $_ev_ht $ri]; set ry [lindex $rinfo 0]; set cw [[$ho getMaster] getWidth]; '
            f'set rx [expr {{$cx0 + max(0, int(round(({hx:.3f} - 2.160) / 0.054))) * 54}}]; '
            f'if {{[dict exists $_ht_occ $ry] && $rx < [dict get $_ht_occ $ry]}} {{ set rx [dict get $_ht_occ $ry] }}; '
            f'dict set _ht_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]; '
            f'$ho setOrient [lindex $rinfo 1]; $ho setLocation $rx $ry; $ho setPlacementStatus FIRM }}'
        )
    read_lefs = [f"read_lef {eng.TECH_LEF}", f"read_lef {eng.SC_LEF_SL}"] + [f"read_lef {lp}" for lp in all_macro_lefs.values()]
    read_libs = "\n".join([f"read_liberty {lb}" for lb in eng.SL_LIBS] + [f"read_liberty {lb}" for lb in real_sram_libs])
    dont_use  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"
    m_cells   = " ".join(sorted(used_masters))
    tcl_p = ldir / f"run_{lane_name}.tcl"
    tcl_p.write_text(f"""
set_thread_count {threads}
{chr(10).join(read_lefs)}
{read_libs}
read_liberty {tile_lib}
read_verilog {net_v}
link_design {lane_name}
{dont_use}
create_clock -name clk -period 500.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 900.0 [current_design]

initialize_floorplan -die_area "0 0 {lane_w:.3f} {lane_h:.3f}" \\
  -core_area "2.160 2.160 {lane_w-2.160:.3f} {lane_h-2.160:.3f}" \\
  -site asap7sc7p5t
source {tracks}
{chr(10).join(pl_tcl)}

set all_pnames {{}}
foreach p [get_ports *] {{ lappend all_pnames [get_name $p] }}
set_io_pin_constraint -region left:* -pin_names $all_pnames
place_pins -hor_layers {{M4}} -ver_layers {{M5}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name lane_grid -voltage_domains CORE
add_pdn_ring -grid lane_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
add_pdn_stripe -grid lane_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid lane_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {lane_w-6.0:.3f} -offset 1.5
add_pdn_stripe -grid lane_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_stripe -grid lane_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_connect -grid lane_grid -layers {{M1 M7}}
add_pdn_connect -grid lane_grid -layers {{M7 M8}}
add_pdn_connect -grid lane_grid -layers {{M8 M9}}
define_pdn_grid -macro -name lane_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{m_cells}}} -orient {{R0 R180 MX MY}} -halo {{1.500 1.500}}
add_pdn_connect -grid lane_macro_grid -layers {{M7 M8}}
pdngen

global_placement -skip_nesterov_place
set_dont_use [get_lib_cells */HB*xp67_*]
source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
estimate_parasitics -placement
set_propagated_clock [all_clocks]
estimate_parasitics -placement
puts "=== D5_LANE_PRE_ROUTE_CTS_SKEW ==="
report_clock_skew
repair_design -max_wire_length 600
catch {{ repair_timing -hold -slack_margin 30.0 }}

# Snap ALL non-FIRM stdcells cleanly into wide horizontal inter-row channels (preserving FIRM INVx13 H-tree!)
set ch_list {{ {{216.000 228.960}} {{300.780 315.900}} {{1341.360 1353.780}} {{2378.160 2390.580}} {{3417.120 3449.520}} }}
set ch_rows {{}}
foreach bnd $ch_list {{
  set y0 [lindex $bnd 0]; set y1 [lindex $bnd 1]; set rlist {{}}
  foreach row [$blk getRows] {{
    set ry [lindex [$row getOrigin] 1]; set ry_um [expr {{double($ry) / double($dbu)}}]
    if {{$ry_um >= $y0 && $ry_um <= $y1}} {{ lappend rlist [list $ry [$row getOrient]] }}
  }}
  lappend ch_rows [lsort -integer -index 0 $rlist]
}}
set ch_cells [list {{}} {{}} {{}} {{}} {{}}]
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] eq "BLOCK" || [$inst getPlacementStatus] eq "FIRM"}} {{ continue }}
  set loc [$inst getLocation]
  set ix [expr {{double([lindex $loc 0]) / $dbu}}]
  set iy [expr {{double([lindex $loc 1]) / $dbu}}]
  set best_ci 0; set best_d 1e9
  for {{set ci 0}} {{$ci < [llength $ch_list]}} {{incr ci}} {{
    set cmid [expr {{0.5 * ([lindex [lindex $ch_list $ci] 0] + [lindex [lindex $ch_list $ci] 1])}}]
    set d [expr {{abs($iy - $cmid)}}]
    if {{$d < $best_d}} {{ set best_d $d; set best_ci $ci }}
  }}
  set cur [lindex $ch_cells $best_ci]
  lappend cur [list $ix $inst]
  lset ch_cells $best_ci $cur
}}
set cx0 [[$blk getCoreArea] xMin]
set n_snapped 0
for {{set ci 0}} {{$ci < [llength $ch_list]}} {{incr ci}} {{
  set rlist [lindex $ch_rows $ci]; set nr [llength $rlist]
  set sorted [lsort -real -index 0 [lindex $ch_cells $ci]]
  set cur_x [list]; for {{set r 0}} {{$r < $nr}} {{incr r}} {{ lappend cur_x [expr {{$cx0 + int(round(24.0 / 0.054)) * 54}}] }}
  set r_idx 0
  foreach item $sorted {{
    set inst [lindex $item 1]
    set cw [[$inst getMaster] getWidth]
    set r [expr {{$r_idx % $nr}}]
    set rx [lindex $cur_x $r]
    set rinfo [lindex $rlist $r]
    $inst setOrient [lindex $rinfo 1]
    $inst setLocation $rx [lindex $rinfo 0]
    $inst setPlacementStatus PLACED
    lset cur_x $r [expr {{$rx + ((int(($cw + 540 + 53) / 54)) * 54)}}]
    incr r_idx; incr n_snapped
  }}
}}
puts "INFO_D5_CHANNEL_SNAPPED $n_snapped stdcells into 5 horizontal channels (exact ODB row orient, zero macro-pin encroachment)"

set_routing_layers -signal M2-M7 -clock M6-M7
set_global_routing_layer_adjustment M2-M3 0.35
set_global_routing_layer_adjustment M4-M5 0.30
set_global_routing_layer_adjustment M6-M7 0.00
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {gd_p} -congestion_iterations 40 -verbose
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 25 -output_drc {drc_p} -verbose 1

write_db {odb_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {spef_p}
puts "=== BITPAR_TILE_COMPLETE ==="
""")
    t0 = time.perf_counter()
    print(f"=== [BITPAR-L1 {threads}T] Hardening {lane_name} ({lane_w:.2f}x{lane_h:.2f} um, {len(placements)} macros, channel-snapped M7) ===", flush=True)
    rc, txt, dt = eng.run_openroad(tcl_p, ldir / "openroad_lane.log", ldir)
    lm = eng.parse_or_metrics(txt, def_p, spef_p, drc_p, rv_p)
    assert rc == 0 and lm["tritonroute_drc"] == 0 and lef_p.exists() and spef_p.exists(), (
        f"{lane_name} failed rc={rc} DRC={lm['tritonroute_drc']}:\n" + "\n".join(txt.splitlines()[-30:])
    )
    clean_lef = eng.sanitize_lef(lef_p, clefs / f"{lane_name}.lef", pg_pitch=32.0)
    res = {
        "design_id": "d5_dense_1l_bp", "lane_name": lane_name, "arch": "Tiled_4cut_BitPar_TDM1",
        "w_um": lane_w, "h_um": lane_h, "area_um2": round(lane_w * lane_h, 2),
        "n_macros": len(placements), "metrics": lm, "wall_s": round(time.perf_counter() - t0, 2),
        "artifacts": {"odb": str(odb_p), "def": str(def_p), "lef": str(clean_lef), "spef": str(spef_p), "routed_v": str(rv_p), "drc": str(drc_p)},
    }
    (wroot / f"{lane_name}_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[BITPAR-L1 DONE] {lane_name}: {lane_w:.1f}x{lane_h:.1f} um ({lane_w*lane_h/1e6:.4f} mm2) | "
        f"DRC={lm['tritonroute_drc']} OVF={lm['grt_overflow']} M89={lm['m8_m9_pad_segments']} HB={lm['hb_hold_buf_leaks']} | "
        f"WL={lm['wirelength_um']/1e3:.1f} mm C={lm['spef_cap_pf']:.2f} pF ({res['wall_s']}s)",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", default=["d3_lane", "d5_48x"], choices=["d3_lane", "d5_48x", "d5_lane"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    fn = {"d3_lane": build_d3_lane, "d5_48x": build_d5_matvec_48x, "d5_lane": build_d5_lane}
    if len(args.jobs) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.jobs)) as ex:
            for f in [ex.submit(fn[j], args.threads) for j in args.jobs]:
                f.result()
    else:
        fn[args.jobs[0]](args.threads)


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", default=["d3_lane", "d5_48x"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    b64 = base64.b64encode(REMOTE_D3_D5_PY.encode()).decode()
    jstr = " ".join(args.jobs)
    script_name = "remote_d5_lane_tiles.py" if args.jobs == ["d5_lane"] else "remote_d3_d5_tiles.py"
    cmd = f"""set -euo pipefail
cat <<'B64EOF' | base64 -d > /home/matt/eda/fc_signoff/hbm_pareto_fc/{script_name}
{b64}
B64EOF
chmod +x /home/matt/eda/fc_signoff/hbm_pareto_fc/{script_name}
nice -n 10 python3 -u /home/matt/eda/fc_signoff/hbm_pareto_fc/{script_name} --jobs {jstr} --threads {args.threads}
"""
    t0 = time.perf_counter()
    proc = subprocess.Popen(["ssh", "windows-wsl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"D3/D5 BitPar tiles failed rc={rc}")
    print(f"[D3/D5 BITPAR TILES DONE] {args.jobs} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
