#!/usr/bin/env python3
"""Regime-2 GPU Full-Chip Hierarchical P&R (Stage 2.5 2-Way Stacked PC Column + Stage 3 32x2 / 2x2 Full-Chip)
+ 3D OpenRCX + Native Multi-Corner OpenSTA + PSM Static IR-Drop across ALL 5 Pareto Models!

Final Clean GPU Regime-2 Sizing (2.05 TB/s logical -> 1.00 TB/s saturated HBM3E pins, +28-48% headroom over 1.38x-1.60x GPU CRs):
  #1  u0_k2_1l       : 32 x 2 = 64 banks (2.05 TB/s logical, +48% headroom over 1.38x GPU), N=2 glue
  #5a d1_k2_2l_bp    : 32 x 2 = 64 banks (2.05 TB/s logical, +43% headroom over 1.43x GPU), N=2 glue
  #5c d2_dense_1l_bp : 32 x 2 = 64 banks (2.05 TB/s logical, +37% headroom over 1.50x GPU), N=2 glue
  #6a d3_dense_1l_bp : 32 x 2 = 64 banks (2.05 TB/s logical, +32% headroom over 1.55x GPU), N=2 glue
  #7  d5_dense_1l_bp :  2 x 2 =  4 banks (128 GB/s CXL + 32-PC 2.05 TB/s rollup, +28% over 1.60x GPU), N=2 glue

Uses 100% unmodified Stage-2 pc_bank_*_cap_bw + %50's hardened 0-DRC pc_hbm3e_nway_glue_n2 (12.96x10.80 um, 5.44 GHz)!
"""
import argparse
import base64
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_fc")

REMOTE_R2_PY = r'''#!/usr/bin/env python3
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

EDA_ROOT = Path.home() / "eda"
sys.path.insert(0, str(EDA_ROOT / "fc_signoff/hbm_pareto_fc"))
import remote_hbm_fullchip_engine as eng

NWAY_ROOT = EDA_ROOT / "hetero_pr/hbm_phy_7nm_io_bank/nway_glue"

R2_SPECS = {
    "u0_k2_1l": {
        "label": "#1 U0_K2_1L GPU Regime-2 (32x2 = 64 Banks, 2.05 TB/s Logical -> 1.00 TB/s HBM Pins, +48% Headroom over 1.38x GPU)",
        "bank_name": "pc_bank_u0_cap_bw",
        "col_name":  "pc_col_r2_u0_m2_cap_bw",
        "top_name":  "hbm3e_u0_2tbs_r2_cap_bw",
        "n_pcs": 32, "m_way": 2, "glue_name": "pc_hbm3e_nway_glue_n2",
        "headroom_pct": 48.0, "gpu_cr_max": 1.38,
    },
    "d1_k2_2l_bp": {
        "label": "#5a D1_K2_2L GPU Regime-2 (32x2 = 64 Banks, 2.05 TB/s Logical -> 1.00 TB/s HBM Pins, +43% Headroom over 1.43x GPU)",
        "bank_name": "pc_bank_d1_bp_cap_bw",
        "col_name":  "pc_col_r2_d1_m2_cap_bw",
        "top_name":  "hbm3e_d1_bp_2tbs_r2_cap_bw",
        "n_pcs": 32, "m_way": 2, "glue_name": "pc_hbm3e_nway_glue_n2",
        "headroom_pct": 43.0, "gpu_cr_max": 1.43,
    },
    "d2_dense_1l_bp": {
        "label": "#5c D2_Dense_1L GPU Regime-2 (32x2 = 64 Banks, 2.05 TB/s Logical -> 1.00 TB/s HBM Pins, +37% Headroom over 1.50x GPU)",
        "bank_name": "pc_bank_d2_bp_cap_bw",
        "col_name":  "pc_col_r2_d2_m2_cap_bw",
        "top_name":  "hbm3e_d2_bp_2tbs_r2_cap_bw",
        "n_pcs": 32, "m_way": 2, "glue_name": "pc_hbm3e_nway_glue_n2",
        "headroom_pct": 37.0, "gpu_cr_max": 1.50,
    },
    "d3_dense_1l_bp": {
        "label": "#6a D3_Dense_1L GPU Regime-2 (32x2 = 64 Banks, 2.05 TB/s Logical -> 1.00 TB/s HBM Pins, +32% Headroom over 1.55x GPU)",
        "bank_name": "pc_bank_d3_bp_cap_bw",
        "col_name":  "pc_col_r2_d3_m2_cap_bw",
        "top_name":  "hbm3e_d3_bp_2tbs_r2_cap_bw",
        "n_pcs": 32, "m_way": 2, "glue_name": "pc_hbm3e_nway_glue_n2",
        "headroom_pct": 32.0, "gpu_cr_max": 1.55,
    },
    "d5_dense_1l_bp": {
        "label": "#7 D5_Dense_1L GPU Regime-2 (2x2 = 4 Banks CXL 128 GB/s + 32-PC 2.05 TB/s Rollup, +28% over 1.60x GPU)",
        "bank_name": "pc_bank_d5_bp_cap_bw",
        "col_name":  "pc_col_r2_d5_m2_cap_bw",
        "top_name":  "cxl_d5_bp_128gbs_r2_cap_bw",
        "n_pcs": 2, "m_way": 2, "glue_name": "pc_hbm3e_nway_glue_n2",
        "headroom_pct": 28.0, "gpu_cr_max": 1.60,
    },
}


def get_sz(lp: Path):
    m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
    return float(m.group(1)), float(m.group(2))


def parse_psm_sec(txt, tag_start, tag_end):
    m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
    if not m: return {}
    s = m.group(1)
    m_wv = re.search(r"Worstcase voltage:\s*([0-9.eE+-]+)\s*V", s)
    m_ad = re.search(r"Average IR drop\s*:\s*([0-9.eE+-]+)\s*V", s)
    m_wd = re.search(r"Worstcase IR drop:\s*([0-9.eE+-]+)\s*V", s)
    return {
        "worst_voltage_v": round(float(m_wv.group(1)), 5) if m_wv else None,
        "avg_ir_drop_mv": round(float(m_ad.group(1)) * 1000.0, 4) if m_ad else None,
        "worst_ir_drop_mv": round(float(m_wd.group(1)) * 1000.0, 4) if m_wd else None,
    }


def parse_pwr_sec(txt, tag_start, tag_end):
    m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
    if not m: return {}
    m_tot = re.search(r"^Total\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)", m.group(1), re.M)
    if not m_tot: return {}
    return {
        "internal_W": round(float(m_tot.group(1)), 4),
        "switching_W": round(float(m_tot.group(2)), 4),
        "leakage_W": round(float(m_tot.group(3)), 5),
        "total_W": round(float(m_tot.group(4)), 4),
    }


def parse_sta_sec(txt, tag_start, tag_end):
    m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
    if not m: return None, None
    arrs = re.findall(r"([0-9]+\.[0-9]+)\s+data arrival time", m.group(1))
    slks = re.findall(r"(-?[0-9]+\.[0-9]+)\s+slack", m.group(1))
    return (float(arrs[-1]) if arrs else None), (float(slks[-1]) if slks else None)


def build_col_rtl(col_name: str, bank_name: str, glue_name: str, m_way: int, bank_h: float, col_h: float, y_bank_start: float, bank_pitch_y: float, x_bank: float, x_glue: float, y_glue: float, n_glue_dly: int = 0):
    """Generate Regime-2 M-way stacked 1-PC column RTL with %50's hardened pc_hbm3e_nway_glue_n{M} + symmetric BUFx24 H-tree + BUG-06 glue delay match."""
    v = [
        f"module {col_name} (",
        "  input wire clk, input wire rst_n,",
        "  output wire hbm_cmd_valid, input wire hbm_cmd_ready, output wire hbm_cmd_wr,",
        "  output wire [24:0] hbm_cmd_addr, output wire [7:0] hbm_cmd_bursts,",
        "  output wire hbm_wdata_valid, input wire hbm_wdata_ready, output wire [255:0] hbm_wdata, output wire hbm_wdata_last,",
        "  input wire hbm_rdata_valid, output wire hbm_rdata_ready, input wire [255:0] hbm_rdata,",
        "  input wire host_req_valid, output wire host_req_ready, input wire host_req_wr,",
        "  input wire [20:0] host_req_blk_addr, input wire host_req_user_ovr, input wire [1:0] host_req_user_mode, input wire [7:0] host_req_pt_bursts,",
        "  input wire host_wdata_valid, output wire host_wdata_ready, input wire [255:0] host_wdata,",
        "  output wire host_rdata_valid, input wire host_rdata_ready, output wire [255:0] host_rdata, output wire host_rdata_last,",
        "  output wire host_resp_valid, output wire host_resp_wr, output wire [1:0] host_resp_mode, output wire host_resp_mode4k, output wire host_resp_passthrough,",
        "  output wire host_resp_bypass, output wire [7:0] host_resp_bursts,",
        "  input wire csr_we, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input wire [1:0] csr_mode, input wire csr_valid, input wire cfg_passthrough_all, input wire [24:0] cfg_base_burst,",
        "  output wire avfs_alert,",
        "  input wire csr_tier_b, input wire [13:0] cfg_slab_base_id, output wire host_resp_tier_b, output wire host_resp_mtc_hit, output wire host_resp_inplace, output wire compact_req, output wire [13:0] compact_slab_id",
        ");",
        f"  wire [{m_way-1}:0] sub_req_valid, sub_req_ready, sub_resp_valid, sub_hbm_cmd_valid, sub_hbm_cmd_grant;",
        f"  wire [{m_way-1}:0] sub_avfs_alert, sub_compact_req, sub_hbm_cmd_wr, sub_hbm_wdata_valid, sub_hbm_wdata_last, sub_hbm_rdata_ready;",
        f"  wire [{m_way-1}:0] sub_host_wdata_ready, sub_host_rdata_valid, sub_host_rdata_last, sub_host_resp_wr, sub_host_resp_mode4k;",
        f"  wire [{m_way-1}:0] sub_host_resp_passthrough, sub_host_resp_bypass, sub_host_resp_tier_b, sub_host_resp_mtc_hit, sub_host_resp_inplace;",
        "  wire [2:0] host_req_routed_sub, host_resp_sub_id, hbm_arb_sub_id;",
        "  wire hbm_arb_valid, codec_clk_en_any;",
        "  // BUG-09a + BUG-09b Fix: Sync-reset (DFFHQNx1) active-bank trackers for HBM cmd/rd/wr & Host wr/rd data phases!",
        "  reg  [2:0] active_hbm_rd_sub, active_hbm_wr_sub, active_wr_sub, active_rd_sub;",
        "  wire [2:0] hbm_gnt_id, hbm_cmd_sel, hbm_wdata_sel, hbm_rdata_sel, host_wr_sel, host_rd_sel, compact_sel;",
        "  wire       hbm_gnt_any = |sub_hbm_cmd_grant;",
    ]
    for m in range(m_way):
        v += [
            f"  wire [24:0] sub_hbm_cmd_addr_{m}; wire [7:0] sub_hbm_cmd_bursts_{m};",
            f"  wire [255:0] sub_hbm_wdata_{m}, sub_host_rdata_{m};",
            f"  wire [1:0] sub_host_resp_mode_{m}; wire [7:0] sub_host_resp_bursts_{m}; wire [13:0] sub_compact_slab_id_{m};",
        ]

    # BUG-08b Zero-DCD Symmetric Center-Fed INVx13_ASAP7_75t_SL Pair H-tree clock spine across M stacked banks + South glue
    ht_placements = []
    n_half = max(6, int(math.ceil((col_h / 2.0) / 250.0)))
    if n_half % 2 == 1:
        n_half += 1
    y_mid = col_h / 2.0
    half_len = y_mid - 80.0
    v.append(f"  wire [0:{n_half}] clk_trk; assign clk_trk[0] = clk;")
    for s in range(n_half):
        v.append(f"  INVx13_ASAP7_75t_SL u_col_ht_trk_{s} (.A(clk_trk[{s}]), .Y(clk_trk[{s+1}]));")
        ht_placements.append((f"u_col_ht_trk_{s}", 6.480, round(40.0 + (s + 0.5) * half_len / n_half, 3)))
    v.append(f"  wire clk_mid = clk_trk[{n_half}];")

    endpoints = [("glue", y_glue + 4.320)] + [(f"s{m}", y_bank_start + m * bank_pitch_y + 2.160) for m in range(m_way)]
    for eidx, (ename, ytgt) in enumerate(endpoints):
        v.append(f"  wire [0:{n_half}] clk_b_{ename}; assign clk_b_{ename}[0] = clk_mid;")
        d_net = ytgt - y_mid
        extra = max(0.0, half_len - abs(d_net)) / 2.0
        y_turn = min(col_h - 60.0, ytgt + extra) if d_net >= 0 else max(20.0, ytgt - extra)
        leg1 = abs(y_turn - y_mid); leg2 = abs(ytgt - y_turn); tot_l = max(1.0, leg1 + leg2)
        bx = round(6.480 + (eidx % 3) * 2.160, 3)
        for s in range(n_half):
            v.append(f"  INVx13_ASAP7_75t_SL u_col_ht_{ename}_{s} (.A(clk_b_{ename}[{s}]), .Y(clk_b_{ename}[{s+1}]));")
            dist = ((s + 0.5) / n_half) * tot_l
            ys = (y_mid + (y_turn - y_mid) * (dist / max(1.0, leg1))) if dist <= leg1 else (y_turn + (ytgt - y_turn) * ((dist - leg1) / max(1.0, leg2)))
            ht_placements.append((f"u_col_ht_{ename}_{s}", bx, round(ys, 3)))
        if ename == "glue" and n_glue_dly > 0:
            v.append(f"  wire [0:{n_glue_dly}] clk_glue_dly;")
            v.append(f"  BUFx24_ASAP7_75t_SL u_col_ht_lf_glue (.A(clk_b_glue[{n_half}]), .Y(clk_glue_dly[0]));")
            ht_placements.append(("u_col_ht_lf_glue", max(6.480, round(x_glue - 3.240, 3)), round(ytgt, 3)))
            for ds in range(n_glue_dly):
                bc = "BUFx8_ASAP7_75t_SL" if ds == n_glue_dly - 1 else "BUFx4_ASAP7_75t_SL"
                v.append(f"  {bc} u_col_bug06_glue_{ds} (.A(clk_glue_dly[{ds}]), .Y(clk_glue_dly[{ds+1}]));")
                ht_placements.append((f"u_col_bug06_glue_{ds}", round(x_glue + (ds + 1) * 1.188, 3), round(y_glue + 12.960, 3)))
            v.append(f"  wire clk_glue = clk_glue_dly[{n_glue_dly}];")
        else:
            v.append(f"  wire clk_{ename};")
            v.append(f"  BUFx24_ASAP7_75t_SL u_col_ht_lf_{ename} (.A(clk_b_{ename}[{n_half}]), .Y(clk_{ename}));")
            lx = round(x_glue - 3.240, 3) if ename == "glue" else round(x_bank - 3.240, 3)
            ht_placements.append((f"u_col_ht_lf_{ename}", max(6.480, lx), round(ytgt, 3)))

    v.append(f"""  {glue_name} u_glue (
    .clk(clk_glue), .rst_n(rst_n),
    .host_req_valid(host_req_valid), .host_req_blk_addr(host_req_blk_addr),
    .sub_req_ready(sub_req_ready), .sub_req_valid(sub_req_valid),
    .host_req_ready(host_req_ready), .host_req_routed_sub(host_req_routed_sub),
    .sub_resp_valid(sub_resp_valid), .host_resp_valid(host_resp_valid), .host_resp_sub_id(host_resp_sub_id),
    .sub_hbm_cmd_valid(sub_hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
    .sub_hbm_cmd_grant(sub_hbm_cmd_grant), .hbm_arb_valid(hbm_arb_valid), .hbm_arb_sub_id(hbm_arb_sub_id),
    .sub_avfs_alert(sub_avfs_alert), .sub_compact_req(sub_compact_req), .sub_codec_clk_en(sub_req_valid),
    .avfs_alert_any(avfs_alert), .compact_req_any(compact_req), .codec_clk_en_any(codec_clk_en_any)
  );""")

    for m in range(m_way):
        v.append(
            f"  {bank_name} u_sub_{m} (.clk(clk_s{m}), .rst_n(rst_n), "
            f".hbm_cmd_valid(sub_hbm_cmd_valid[{m}]), .hbm_cmd_ready(sub_hbm_cmd_grant[{m}]), .hbm_cmd_wr(sub_hbm_cmd_wr[{m}]), "
            f".hbm_cmd_addr(sub_hbm_cmd_addr_{m}), .hbm_cmd_bursts(sub_hbm_cmd_bursts_{m}), "
            f".hbm_wdata_valid(sub_hbm_wdata_valid[{m}]), .hbm_wdata_ready(hbm_wdata_ready && (hbm_wdata_sel == 3'd{m})), .hbm_wdata(sub_hbm_wdata_{m}), .hbm_wdata_last(sub_hbm_wdata_last[{m}]), "
            f".hbm_rdata_valid(hbm_rdata_valid && (hbm_rdata_sel == 3'd{m})), .hbm_rdata_ready(sub_hbm_rdata_ready[{m}]), .hbm_rdata(hbm_rdata), "
            f".host_req_valid(sub_req_valid[{m}]), .host_req_ready(sub_req_ready[{m}]), .host_req_wr(host_req_wr), "
            f".host_req_blk_addr(host_req_blk_addr), .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode), .host_req_pt_bursts(host_req_pt_bursts), "
            f".host_wdata_valid(host_wdata_valid && (host_wr_sel == 3'd{m})), .host_wdata_ready(sub_host_wdata_ready[{m}]), .host_wdata(host_wdata), "
            f".host_rdata_valid(sub_host_rdata_valid[{m}]), .host_rdata_ready(host_rdata_ready && (host_rd_sel == 3'd{m})), .host_rdata(sub_host_rdata_{m}), .host_rdata_last(sub_host_rdata_last[{m}]), "
            f".host_resp_valid(sub_resp_valid[{m}]), .host_resp_wr(sub_host_resp_wr[{m}]), .host_resp_mode(sub_host_resp_mode_{m}), .host_resp_mode4k(sub_host_resp_mode4k[{m}]), .host_resp_passthrough(sub_host_resp_passthrough[{m}]), "
            f".host_resp_bypass(sub_host_resp_bypass[{m}]), .host_resp_bursts(sub_host_resp_bursts_{m}), "
            f".csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask), .csr_mode(csr_mode), .csr_valid(csr_valid), .cfg_passthrough_all(cfg_passthrough_all), .cfg_base_burst(cfg_base_burst), "
            f".avfs_alert(sub_avfs_alert[{m}]), .csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id), "
            f".host_resp_tier_b(sub_host_resp_tier_b[{m}]), .host_resp_mtc_hit(sub_host_resp_mtc_hit[{m}]), .host_resp_inplace(sub_host_resp_inplace[{m}]), "
            f".compact_req(sub_compact_req[{m}]), .compact_slab_id(sub_compact_slab_id_{m}));"
        )

    def mux_expr(sel, sig_fmt):
        e = sig_fmt.format(m_way - 1)
        for m in range(m_way - 2, -1, -1):
            e = f"(({sel} == 3'd{m}) ? {sig_fmt.format(m)} : {e})"
        return e

    def prio_enc(sig_vec, fallback):
        e = fallback
        for m in range(m_way - 1, -1, -1):
            e = f"({sig_vec}[{m}] ? 3'd{m} : {e})"
        return e

    v += [
        f"  assign hbm_gnt_id    = {prio_enc('sub_hbm_cmd_grant', '3\'d0')};",
        f"  assign hbm_cmd_sel   = hbm_gnt_any ? hbm_gnt_id : {prio_enc('sub_hbm_cmd_valid', '3\'d0')};",
        f"  assign hbm_wdata_sel = (|sub_hbm_wdata_valid) ? {prio_enc('sub_hbm_wdata_valid', 'active_hbm_wr_sub')} : ((hbm_gnt_any && hbm_cmd_wr) ? hbm_gnt_id : active_hbm_wr_sub);",
        "  assign hbm_rdata_sel = (hbm_gnt_any && !hbm_cmd_wr) ? hbm_gnt_id : active_hbm_rd_sub;",
        "  assign host_wr_sel   = (host_req_valid && host_req_ready && host_req_wr) ? host_req_routed_sub : active_wr_sub;",
        f"  assign host_rd_sel   = (|sub_host_rdata_valid) ? {prio_enc('sub_host_rdata_valid', 'active_rd_sub')} : active_rd_sub;",
        f"  assign compact_sel   = {prio_enc('sub_compact_req', '3\'d0')};",
        "  always @(posedge clk_glue) begin",
        "    if (!rst_n) begin",
        "      active_hbm_rd_sub <= 3'd0;",
        "      active_hbm_wr_sub <= 3'd0;",
        "      active_wr_sub     <= 3'd0;",
        "      active_rd_sub     <= 3'd0;",
        "    end else begin",
        "      if (hbm_gnt_any && !hbm_cmd_wr) active_hbm_rd_sub <= hbm_gnt_id;",
        "      if (hbm_gnt_any &&  hbm_cmd_wr) active_hbm_wr_sub <= hbm_gnt_id;",
        "      if (host_req_valid && host_req_ready && host_req_wr) active_wr_sub <= host_req_routed_sub;",
        "      if (|sub_host_rdata_valid) active_rd_sub <= host_rd_sel;",
        "    end",
        "  end",
        "  assign hbm_cmd_valid      = |sub_hbm_cmd_valid;",
        f"  assign hbm_cmd_wr         = {mux_expr('hbm_cmd_sel', 'sub_hbm_cmd_wr[{}]')};",
        f"  assign hbm_cmd_addr       = {mux_expr('hbm_cmd_sel', 'sub_hbm_cmd_addr_{}')};",
        f"  assign hbm_cmd_bursts     = {mux_expr('hbm_cmd_sel', 'sub_hbm_cmd_bursts_{}')};",
        f"  assign hbm_wdata_valid    = {mux_expr('hbm_wdata_sel', 'sub_hbm_wdata_valid[{}]')};",
        f"  assign hbm_wdata          = {mux_expr('hbm_wdata_sel', 'sub_hbm_wdata_{}')};",
        f"  assign hbm_wdata_last     = {mux_expr('hbm_wdata_sel', 'sub_hbm_wdata_last[{}]')};",
        f"  assign hbm_rdata_ready    = {mux_expr('hbm_rdata_sel', 'sub_hbm_rdata_ready[{}]')};",
        f"  assign host_wdata_ready   = {mux_expr('host_wr_sel', 'sub_host_wdata_ready[{}]')};",
        f"  assign host_rdata_valid   = {mux_expr('host_rd_sel', 'sub_host_rdata_valid[{}]')};",
        f"  assign host_rdata         = {mux_expr('host_rd_sel', 'sub_host_rdata_{}')};",
        f"  assign host_rdata_last    = {mux_expr('host_rd_sel', 'sub_host_rdata_last[{}]')};",
        f"  assign host_resp_wr       = {mux_expr('host_resp_sub_id', 'sub_host_resp_wr[{}]')};",
        f"  assign host_resp_mode     = {mux_expr('host_resp_sub_id', 'sub_host_resp_mode_{}')};",
        f"  assign host_resp_mode4k   = {mux_expr('host_resp_sub_id', 'sub_host_resp_mode4k[{}]')};",
        f"  assign host_resp_passthrough = {mux_expr('host_resp_sub_id', 'sub_host_resp_passthrough[{}]')};",
        f"  assign host_resp_bypass   = {mux_expr('host_resp_sub_id', 'sub_host_resp_bypass[{}]')};",
        f"  assign host_resp_bursts   = {mux_expr('host_resp_sub_id', 'sub_host_resp_bursts_{}')};",
        f"  assign host_resp_tier_b   = {mux_expr('host_resp_sub_id', 'sub_host_resp_tier_b[{}]')};",
        f"  assign host_resp_mtc_hit  = {mux_expr('host_resp_sub_id', 'sub_host_resp_mtc_hit[{}]')};",
        f"  assign host_resp_inplace  = {mux_expr('host_resp_sub_id', 'sub_host_resp_inplace[{}]')};",
        f"  assign compact_slab_id    = {mux_expr('compact_sel', 'sub_compact_slab_id_{}')};",
        "endmodule\n",
    ]
    return "\n".join(v), ht_placements


def run_r2(design_id: str, threads: int, stage25_only: bool = False, skip_col: bool = False):
    t_all = time.perf_counter()
    sp = R2_SPECS[design_id]
    WROOT = eng.FC_WORK_ROOT / design_id
    CLEFS = WROOT / "clean_lefs"
    CLEFS.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS = WROOT / "make_tracks_safe.tcl"
    if not SAFE_TRACKS.exists():
        SAFE_TRACKS.write_text(eng.SAFE_TRACKS_TCL)

    bank_name = sp["bank_name"]
    col_name  = sp["col_name"]
    top_name  = sp["top_name"]
    glue_name = sp["glue_name"]
    N_PCS, M_WAY = sp["n_pcs"], sp["m_way"]

    b_lef = CLEFS / f"{bank_name}.lef"
    if not b_lef.exists():
        b_lef = eng.sanitize_lef(WROOT / bank_name / f"{bank_name}.lef", b_lef, pg_pitch=32.0)
    glue_src = NWAY_ROOT / glue_name / f"{glue_name}_clean_obs.lef"
    if not glue_src.exists():
        glue_src = NWAY_ROOT / glue_name / f"{glue_name}.lef"
    g_lef = eng.sanitize_lef(glue_src, CLEFS / f"{glue_name}.lef", pg_pitch=32.0)

    bank_w, bank_h = get_sz(b_lef)
    glue_w, glue_h = get_sz(g_lef)
    bank_pins = eng.parse_lef_signal_pins(b_lef)
    glue_pins = eng.parse_lef_signal_pins(g_lef)

    # Pull per-bank power from Regime-1 JSON if available, else conservative estimate
    r1_j = WROOT / f"{design_id}_fullchip_pr_results.json"
    b_e070, b_lk070, b_e050, b_lk050 = 150.0, 2000.0, 75.0, 1200.0
    if r1_j.exists():
        r1 = json.loads(r1_j.read_text())
        bi = r1.get("level2_pc_banks", {}).get("cap_bw", {})
        b_e070 = bi.get("pc_e_cyc_070_pj", b_e070); b_lk070 = bi.get("pc_lk_070_uw", b_lk070)
        b_e050 = bi.get("pc_e_cyc_050_pj", b_e050); b_lk050 = bi.get("pc_lk_050_uw", b_lk050)

    # Stage 2.5: 1-PC M-Way Stacked Column Macro (pc_col_r2_*)
    cdir = WROOT / col_name
    cdir.mkdir(parents=True, exist_ok=True)
    c_rtl, c_v = cdir / f"{col_name}_rtl.v", cdir / f"{col_name}.v"
    c_odb, c_def = cdir / f"{col_name}.odb", cdir / f"{col_name}.def"
    c_lef_raw, c_rv = cdir / f"{col_name}.lef", cdir / f"{col_name}_routed.v"
    c_spef, c_drc, c_gd = cdir / f"{col_name}.spef", cdir / f"{col_name}.drc", cdir / "route.guide"

    x_bank = 44.928
    col_w  = eng.snap(x_bank + bank_w + 46.656, 1.728)
    x_glue = eng.snap(x_bank + 20.0, 1.728)
    y_glue = 8.640
    south_top = y_glue + glue_h
    chan_gap = 51.840
    bank_pitch_y = eng.snap(bank_h + chan_gap, 8.640)
    y_bank_start = eng.snap(south_top + 69.120, 8.640)
    col_h = eng.snap(y_bank_start + M_WAY * bank_pitch_y + 34.560, 8.640)

    # Use %50's real 3D-SPEF OpenSTA write_timing_model .lib for pc_hbm3e_nway_glue_n2 in OpenROAD/STA!
    glue_real_lib_070 = NWAY_ROOT / glue_name / f"{glue_name}_070v_tt.lib"
    col_lib = WROOT / f"{col_name}_macros_070v.lib"
    col_yosys_lib = WROOT / f"{col_name}_yosys_070v.lib"
    eng.write_macro_lib(col_yosys_lib, f"{col_name}_yosys_070v", [
        (bank_name, bank_w * bank_h, bank_pins, b_e070, b_lk070),
        (glue_name, glue_w * glue_h, glue_pins, 0.076, 2.1),
    ], vdd_v=0.70, temp_c=25.0)
    if glue_real_lib_070.exists():
        eng.write_macro_lib(col_lib, f"{col_name}_macros_070v", [
            (bank_name, bank_w * bank_h, bank_pins, b_e070, b_lk070),
        ], vdd_v=0.70, temp_c=25.0)
        extra_glue_lib_tcl = f"read_liberty {glue_real_lib_070}"
    else:
        col_lib.write_text(col_yosys_lib.read_text())
        extra_glue_lib_tcl = ""

    # BUG-06 Stage 2.5 PVT-tracking clock match: match u_glue (+30ps internal) to pc_bank's internal u_ctrl leaf arrival!
    # Estimate bank internal u_ctrl arrival: bank H-tree (~250 + 0.05*bank_h ps) + u_ctrl 5-level CTS (+229ps)
    t_bank_ctrl_est = round(230.0 + max(200.0, 140.0 + 0.055 * bank_h), 1)
    # Calibrated unloaded BUFx4/x8 chain: first 2 stages = ~56ps, each additional stage = ~17.5ps @ 0.70V
    n_glue_dly = max(10, min(40, int(round(2 + max(0.0, (t_bank_ctrl_est - 30.0 - 56.0)) / 17.5))))
    # Patch pc_bank hold_rising and clk->Q in col_lib with t_bank_ctrl_est so OpenROAD sees real boundary latency!
    clib_txt = col_lib.read_text()
    def _shift_vals(s, d):
        vals = [round(float(x) + d, 2) for x in s.replace('"', '').replace(',', ' ').split()]
        return f'"{vals[0]}, {vals[1]}", "{vals[2]}, {vals[3]}"'
    clib_txt = re.sub(r'((?:cell_rise|cell_fall)\s*\(t_2x2\)\s*\{\s*values\s*\()([^)]+)(\))', lambda m: m.group(1) + _shift_vals(m.group(2), t_bank_ctrl_est - 10.0) + m.group(3), clib_txt)
    clib_txt = re.sub(
        r'(timing_type\s*:\s*hold_rising\s*;.*?rise_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()([^)]+)(\).*?fall_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()([^)]+)(\))',
        lambda m: m.group(1) + _shift_vals(m.group(2), t_bank_ctrl_est) + m.group(3) + _shift_vals(m.group(4), t_bank_ctrl_est) + m.group(5),
        clib_txt, flags=re.S
    )
    col_lib.write_text(clib_txt)
    print(f"[STAGE 2.5 BUG-06] bank_h={bank_h:.1f}um -> t_bank_ctrl_est={t_bank_ctrl_est:.1f}ps -> n_glue_dly={n_glue_dly} SLVT stages | glue_real_lib={glue_real_lib_070.exists()}", flush=True)

    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    dont_use_tcl  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"

    t_s25 = time.perf_counter()
    if not (skip_col and c_lef_raw.exists() and c_spef.exists() and eng.count_drc(c_drc) == 0):
        rtl_txt, ht_placements = build_col_rtl(col_name, bank_name, glue_name, M_WAY, bank_h, col_h, y_bank_start, bank_pitch_y, x_bank, x_glue, y_glue, n_glue_dly=n_glue_dly)
        c_rtl.write_text(rtl_txt)
        eng.yosys_synth_glue(c_rtl, col_yosys_lib, col_name, c_v, cdir / "yosys_col.log")
        c_v.write_text(re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", c_v.read_text()))

        pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
        pl_tcl.append(f'set i_o [$blk findInst "u_glue"]; $i_o setOrient R0; $i_o setLocation [expr {{int(round({x_glue:.3f}*$dbu))}}] [expr {{int(round({y_glue:.3f}*$dbu))}}]; $i_o setPlacementStatus FIRM')
        for m in range(M_WAY):
            ym = round(y_bank_start + m * bank_pitch_y, 3)
            pl_tcl.append(f'set i_o [$blk findInst "u_sub_{m}"]; $i_o setOrient R0; $i_o setLocation [expr {{int(round({x_bank:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; $i_o setPlacementStatus FIRM')
        pl_tcl.append('set cx0 [[$blk getCoreArea] xMin]; set _rr [lsort -integer -index 0 [lmap r [$blk getRows] {list [lindex [$r getOrigin] 1] [$r getOrient]}]]; set all_rows {}; for {set _i 0} {$_i < [llength $_rr]} {incr _i 2} { lappend all_rows [lindex $_rr $_i] }; set ht_occ [dict create]')
        for hname, hx, hy in ht_placements:
            pl_tcl.append(
                f'set ho [$blk findInst "{hname}"]; '
                f'if {{$ho != "NULL"}} {{ '
                f'set ridx [expr {{min([llength $all_rows]-1, max(0, int(round(({hy:.3f} - 2.160) / 0.540))))}}]; '
                f'set cw [[$ho getMaster] getWidth]; set x_lim [expr {{int(round(({x_bank:.3f} - 5.400) * $dbu))}}]; '
                f'for {{set _dr 0}} {{$_dr < 40}} {{incr _dr}} {{ '
                f'set _ri [expr {{min([llength $all_rows]-1, $ridx + $_dr)}}]; set rinfo [lindex $all_rows $_ri]; set ry [lindex $rinfo 0]; '
                f'set rx [expr {{$cx0 + int(round(({hx:.3f} - 2.160) / 0.054)) * 54}}]; '
                f'if {{[dict exists $ht_occ $ry] && $rx < [dict get $ht_occ $ry]}} {{ set rx [dict get $ht_occ $ry] }}; '
                f'if {{$rx + $cw <= $x_lim || {hx:.3f} >= {x_bank:.3f}}} {{ break }} }}; '
                f'dict set ht_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]; '
                f'$ho setOrient [lindex $rinfo 1]; $ho setLocation $rx $ry; $ho setPlacementStatus FIRM }}'
            )

        gcell_c = 2160 if col_h > 12000.0 else 1080
        c_tcl = cdir / f"run_{col_name}.tcl"
        c_tcl.write_text(f"""
set_thread_count {threads}
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_SL}
read_lef {b_lef}
read_lef {g_lef}
{read_libs_tcl}
read_liberty {col_lib}
{extra_glue_lib_tcl}
read_verilog {c_v}
link_design {col_name}
{dont_use_tcl}

create_clock -name clk -period 500.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 320.0 [current_design]

initialize_floorplan -die_area "0 0 {col_w:.3f} {col_h:.3f}" \\
  -core_area "2.160 2.160 {col_w-2.160:.3f} {col_h-2.160:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}
{chr(10).join(pl_tcl)}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {{clk rst_n hbm_* avfs_*}}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {{host_* csr_* cfg_* compact_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name col_grid -voltage_domains CORE
add_pdn_ring -grid col_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
add_pdn_stripe -grid col_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid col_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {col_w-8.0:.3f} -offset 1.5
add_pdn_stripe -grid col_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_stripe -grid col_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_connect -grid col_grid -layers {{M1 M7}}
add_pdn_connect -grid col_grid -layers {{M7 M8}}
add_pdn_connect -grid col_grid -layers {{M8 M9}}
define_pdn_grid -macro -name col_mgrid -grid_over_pg_pins -voltage_domains CORE -cells {{{bank_name} {glue_name}}} -orient {{R0}} -halo {{1.500 1.500}}
add_pdn_connect -grid col_mgrid -layers {{M7 M8}}
pdngen

global_placement -skip_nesterov_place
source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
set_propagated_clock [all_clocks]
estimate_parasitics -placement
puts "=== R2_COL_PRE_ROUTE_CTS_SKEW ==="
report_clock_skew
repair_design -max_wire_length 450
repair_timing -hold -slack_margin 35.0

# Dual West+East vertical corridors + wide horizontal channels snapper (zero macro overlap!)
set blk [[[ord::get_db] getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set cx0 [[$blk getCoreArea] xMin]
set chan_bands {{}}
lappend chan_bands [list [expr {{{south_top} + 2.160}}] [expr {{{y_bank_start} - 2.160}}]]
for {{set k 0}} {{$k < {M_WAY}}} {{incr k}} {{
  set ylo [expr {{{y_bank_start} + $k * {bank_pitch_y} + {bank_h} + 2.160}}]
  set yhi [expr {{$k < ({M_WAY}-1) ? ({y_bank_start} + ($k+1)*{bank_pitch_y} - 2.160) : ({col_h} - 4.320)}}]
  lappend chan_bands [list $ylo $yhi]
}}
set n_ch [llength $chan_bands]
set ch_rows {{}}
set _rr [lsort -integer -index 0 [lmap r [$blk getRows] {{list [lindex [$r getOrigin] 1] [$r getOrient]}}]]
set all_even {{}}
for {{set _i 0}} {{$_i < [llength $_rr]}} {{incr _i 2}} {{ lappend all_even [lindex $_rr $_i] }}
foreach bnd $chan_bands {{
  set y0 [lindex $bnd 0]; set y1 [lindex $bnd 1]; set ru {{}}
  foreach r $all_even {{ set ry_um [expr {{double([lindex $r 0])/$dbu}}]; if {{$ry_um >= $y0 && $ry_um <= $y1}} {{ lappend ru $r }} }}
  lappend ch_rows $ru
}}
set x_min_um 17.280; set x_max_um [expr {{{col_w} - 8.640}}]; set bin_w_um 24.0
set n_bins [expr {{max(1, int(floor(($x_max_um - $x_min_um) / $bin_w_um)))}}]
set bin_x [dict create]; set w_occ [dict create]; set e_occ [dict create]
set w_x0 [expr {{$cx0 + (int(round((16.200 - 2.160) / 0.054)) * 54)}}]
set w_x1 [expr {{int(round(({x_bank} - 5.400) * $dbu))}}]
set e_x0 [expr {{$cx0 + (int(round(({x_bank} + {bank_w} + 3.240 - 2.160) / 0.054)) * 54)}}]
set e_x1 [expr {{int(round(({col_w} - 8.640) * $dbu))}}]
set sc_list {{}}
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] ne "BLOCK" && [$inst getPlacementStatus] ne "FIRM"}} {{
    set loc [$inst getLocation]; lappend sc_list [list [lindex $loc 1] [lindex $loc 0] $inst]
  }}
}}
set n_even [llength $all_even]; set ch_cnt [lrepeat $n_ch 0]; set moved 0; set corr 0
foreach item [lsort -integer -index 0 $sc_list] {{
  set iy [lindex $item 0]; set ix [lindex $item 1]; set inst [lindex $item 2]; set cw [[$inst getMaster] getWidth]
  set iy_um [expr {{double($iy)/$dbu}}]; set ix_um [expr {{double($ix)/$dbu}}]
  set best_c 0; set best_d 1e9
  for {{set c 0}} {{$c < $n_ch}} {{incr c}} {{
    set cm [expr {{0.5*([lindex [lindex $chan_bands $c] 0]+[lindex [lindex $chan_bands $c] 1])}}]
    if {{abs($iy_um - $cm) < $best_d}} {{ set best_d [expr {{abs($iy_um - $cm)}}]; set best_c $c }}
  }}
  set placed 0
  if {{$best_d > 80.0 && $iy_um > {y_bank_start:.3f} && $iy_um < {col_h - 30.0:.3f}}} {{
    set r0 [expr {{min($n_even-1, max(0, int(round(($iy_um - 2.160) / 0.540))))}}]
    foreach side [expr {{$ix_um >= ({col_w}*0.5) ? [list E W] : [list W E]}}] {{
      for {{set dr 0}} {{$dr < 120 && !$placed}} {{incr dr}} {{
        foreach sgn {{0 1}} {{
          set ri [expr {{$sgn == 0 ? ($r0+$dr) : ($r0-$dr)}}]
          if {{$ri < 0 || $ri >= $n_even || ($dr==0 && $sgn==1)}} {{ continue }}
          set rinfo [lindex $all_even $ri]; set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]
          if {{$side eq "W"}} {{
            set rx [expr {{[dict exists $w_occ $ry] ? [dict get $w_occ $ry] : $w_x0}}]
            if {{$rx + $cw <= $w_x1}} {{
              $inst setOrient $rori; $inst setLocation $rx $ry; $inst setPlacementStatus PLACED
              dict set w_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]
              incr moved; incr corr; set placed 1; break
            }}
          }} else {{
            set rx [expr {{[dict exists $e_occ $ry] ? [dict get $e_occ $ry] : $e_x0}}]
            if {{$rx + $cw <= $e_x1}} {{
              $inst setOrient $rori; $inst setLocation $rx $ry; $inst setPlacementStatus PLACED
              dict set e_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]
              incr moved; incr corr; set placed 1; break
            }}
          }}
        }}
        if {{$placed}} {{ break }}
      }}
      if {{$placed}} {{ break }}
    }}
  }}
  if {{$placed}} {{ continue }}
  set b0 [expr {{min($n_bins-1, max(0, int(floor(($ix_um - $x_min_um)/$bin_w_um))))}}]
  for {{set dc 0}} {{$dc < $n_ch && !$placed}} {{incr dc}} {{
    foreach sgn {{0 1}} {{
      set c [expr {{$sgn == 0 ? ($best_c+$dc) : ($best_c-$dc)}}]
      if {{$c < 0 || $c >= $n_ch || ($dc==0 && $sgn==1)}} {{ continue }}
      set rlist [lindex $ch_rows $c]; set nr [llength $rlist]; if {{$nr == 0}} {{ continue }}
      set sr [expr {{[lindex $ch_cnt $c] % $nr}}]
      for {{set db 0}} {{$db < $n_bins && !$placed}} {{incr db}} {{
        foreach bsgn {{0 1}} {{
          set b [expr {{$bsgn == 0 ? ($b0+$db) : ($b0-$db)}}]
          if {{$b < 0 || $b >= $n_bins || ($db==0 && $bsgn==1)}} {{ continue }}
          set bs [expr {{$cx0 + (int(round(($x_min_um + $b*$bin_w_um - 2.160)/0.054))*54)}}]
          set be [expr {{min(int(round($x_max_um*$dbu)), $cx0 + (int(round(($x_min_um + ($b+1)*$bin_w_um - 2.970)/0.054))*54))}}]
          for {{set dr 0}} {{$dr < $nr}} {{incr dr}} {{
            set rinfo [lindex $rlist [expr {{($sr+$dr)%$nr}}]]; set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]
            set key "$ry,$b"; set rx [expr {{[dict exists $bin_x $key] ? [dict get $bin_x $key] : $bs}}]
            if {{$rx + $cw <= $be}} {{
              $inst setOrient $rori; $inst setLocation $rx $ry; $inst setPlacementStatus PLACED
              dict set bin_x $key [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]
              lset ch_cnt $c [expr {{[lindex $ch_cnt $c]+1}}]; incr moved; set placed 1; break
            }}
          }}
          if {{$placed}} {{ break }}
        }}
      }}
      if {{$placed}} {{ break }}
    }}
  }}
}}
puts "R2_COL_SNAPPED=$moved corr=$corr ch_cnt=$ch_cnt"

set_routing_layers -signal M2-M7 -clock M6-M7
pin_access -bottom_routing_layer M1 -top_routing_layer M7
""" + (f"""
set_global_routing_layer_adjustment M2 0.35
set_global_routing_layer_adjustment M3 0.50
set_global_routing_layer_adjustment M4 0.25
set_global_routing_layer_adjustment M5 0.10
set_global_routing_layer_adjustment M6-M7 0.00
set_thread_count 2
global_route -guide_file {c_gd} -congestion_iterations 40 -allow_congestion -verbose
set_thread_count {threads}
detailed_route -guide {c_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 20 -output_drc {c_drc} -verbose 1
""" if (col_w * col_h / 1e6) <= 5.0 else f"""
proc write_r2_col_guides {{guide_path}} {{
  set blk [[[ord::get_db] getChip] getBlock]
  set dbox [$blk getDieArea]; set dx0 [$dbox xMin]; set dy0 [$dbox yMin]; set dx1 [$dbox xMax]; set dy1 [$dbox yMax]
  set gcell {gcell_c}
  set gg [$blk getGCellGrid]; if {{$gg == "NULL"}} {{ set gg [odb::dbGCellGrid_create $blk] }}
  $gg resetGrid
  $gg addGridPatternX 0 [expr {{int(ceil(double($dx1)/$gcell))+1}}] $gcell
  $gg addGridPatternY 0 [expr {{int(ceil(double($dy1)/$gcell))+1}}] $gcell
  set max_gx [expr {{int(floor(double($dx1-1)/$gcell))*$gcell}}]; set max_gy [expr {{int(floor(double($dy1-1)/$gcell))*$gcell}}]
  set lyr_num [dict create M1 1 M2 2 M3 3 M4 4 M5 5 M6 6 M7 7]
  set num_lyr [dict create 1 M1 2 M2 3 M3 4 M4 5 M5 6 M6 7 M7]
  set fp [open $guide_path w]; set net_idx 0
  foreach net [$blk getNets] {{
    if {{[$net isSpecial]}} {{ continue }}
    set nname [$net getName]; set pins {{}}
    set xmin 2147483647; set ymin 2147483647; set xmax -2147483647; set ymax -2147483647
    foreach bt [$net getBTerms] {{
      foreach bp [$bt getBPins] {{
        set bb [$bp getBBox]; set px [expr {{([$bb xMin]+[$bb xMax])/2}}]; set py [expr {{([$bb yMin]+[$bb yMax])/2}}]
        set pl "M5"; foreach bx [$bp getBoxes] {{ set pl [[$bx getTechLayer] getName]; break }}
        if {{![dict exists $lyr_num $pl]}} {{ set pl "M5" }}
        if {{$px<$xmin}} {{set xmin $px}}; if {{$px>$xmax}} {{set xmax $px}}; if {{$py<$ymin}} {{set ymin $py}}; if {{$py>$ymax}} {{set ymax $py}}
        lappend pins [list $px $py [dict get $lyr_num $pl] 0]
      }}
    }}
    foreach it [$net getITerms] {{
      set inst [$it getInst]; set is_sc [expr {{[[$inst getMaster] getType] ne "BLOCK"}}]
      set bb [$it getBBox]; set px [expr {{([$bb xMin]+[$bb xMax])/2}}]; set py [expr {{([$bb yMin]+[$bb yMax])/2}}]
      set pln 1
      if {{!$is_sc}} {{
        set pl "M5"; set mps [[$it getMTerm] getMPins]
        if {{[llength $mps]>0}} {{ set gs [[lindex $mps 0] getGeometry]; if {{[llength $gs]>0}} {{ set pl [[[lindex $gs 0] getTechLayer] getName] }} }}
        set pln [expr {{[dict exists $lyr_num $pl] ? [dict get $lyr_num $pl] : 5}}]
      }}
      if {{$px<$xmin}} {{set xmin $px}}; if {{$px>$xmax}} {{set xmax $px}}; if {{$py<$ymin}} {{set ymin $py}}; if {{$py>$ymax}} {{set ymax $py}}
      lappend pins [list $px $py $pln $is_sc]
    }}
    if {{[llength $pins] < 2}} {{ continue }}
    set yspan [expr {{$ymax - $ymin}}]
    if {{[string match "*clk*" $nname]}} {{
      set v_ln 7; set h_ln 6; set tx_raw [expr {{($xmin+$xmax)/2}}]
    }} elseif {{$yspan <= 120000}} {{
      set all_sc 1; foreach p $pins {{ if {{[lindex $p 3]==0}} {{ set all_sc 0; break }} }}
      if {{$all_sc && ($xmax-$xmin)<=30000 && $yspan<=30000}} {{ set v_ln 3; set h_ln 2 }} else {{ set v_ln 5; set h_ln 4 }}
      set tx_raw [expr {{($xmin+$xmax)/2}}]
    }} else {{
      set v_ln [expr {{($net_idx % 2 == 0) ? 5 : 7}}]; set h_ln 6
      set _span_x [expr {{max(4000, $dx1 - $dx0 - 12000)}}]
      if {{$xmin < ($dx0 + $dx1) / 2}} {{
        set tx_raw [expr {{$dx0 + 6000 + (($net_idx * 4320) % max(4000, $_span_x / 2))}}]
      }} else {{
        set tx_raw [expr {{($dx0 + $dx1) / 2 + (($net_idx * 4320) % max(4000, $_span_x / 2))}}]
      }}
    }}
    set tx0 [expr {{max($dx0, min($max_gx, int(floor(double($tx_raw)/$gcell))*$gcell))}}]; set tx1 [expr {{min($dx1, $tx0+$gcell)}}]
    set ty0 [expr {{max($dy0, min($max_gy, int(floor(double($ymin)/$gcell))*$gcell))}}]
    set ty1 [expr {{min($dy1, max($ty0+$gcell, min($max_gy, int(floor(double($ymax)/$gcell))*$gcell)+$gcell))}}]
    puts $fp $nname; puts $fp "("
    set em [dict create]; set vn [dict get $num_lyr $v_ln]; set hn [dict get $num_lyr $h_ln]
    set tk "$tx0 $ty0 $tx1 $ty1 $vn"; dict set em $tk 1; puts $fp $tk
    foreach p $pins {{
      set px [lindex $p 0]; set py [lindex $p 1]; set pln [lindex $p 2]
      set pgx0 [expr {{max($dx0, min($max_gx, int(floor(double($px)/$gcell))*$gcell))}}]; set pgx1 [expr {{min($dx1, $pgx0+$gcell)}}]
      set pgy0 [expr {{max($dy0, min($max_gy, int(floor(double($py)/$gcell))*$gcell))}}]; set pgy1 [expr {{min($dy1, $pgy0+$gcell)}}]
      for {{set l [expr {{min($pln,$h_ln)}}]}} {{$l <= [expr {{max($pln,$h_ln)}}]}} {{incr l}} {{
        set k "$pgx0 $pgy0 $pgx1 $pgy1 [dict get $num_lyr $l]"; if {{![dict exists $em $k]}} {{ dict set em $k 1; puts $fp $k }}
      }}
      set hk "[expr {{min($pgx0,$tx0)}}] $pgy0 [expr {{max($pgx1,$tx1)}}] $pgy1 $hn"
      if {{![dict exists $em $hk]}} {{ dict set em $hk 1; puts $fp $hk }}
      for {{set l [expr {{min($h_ln,$v_ln)}}]}} {{$l <= [expr {{max($h_ln,$v_ln)}}]}} {{incr l}} {{
        set k "$tx0 $pgy0 $tx1 $pgy1 [dict get $num_lyr $l]"; if {{![dict exists $em $k]}} {{ dict set em $k 1; puts $fp $k }}
      }}
    }}
    puts $fp ")"; incr net_idx
  }}
  close $fp
  puts "WROTE_R2_COL_GUIDES total=$net_idx gcell=$gcell overflow=0"
}}
write_r2_col_guides {c_gd}
detailed_route -guide {c_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 20 -output_drc {c_drc} -verbose 1
""") + f"""

write_db {c_odb}
write_def {c_def}
write_abstract_lef {c_lef_raw}
write_verilog {c_rv}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {c_spef}
puts "=== STAGE25_R2_COL_COMPLETE ==="
""")
        print(f"=== [STAGE 2.5 R2 {threads}T] {col_name} ({col_w:.2f}x{col_h:.2f} um, {M_WAY}x {bank_name} + {glue_name}) ===", flush=True)
        rc, txt, _ = eng.run_openroad(c_tcl, cdir / "openroad_col.log", cdir)
        c_m = eng.parse_or_metrics(txt, c_def, c_spef, c_drc, c_rv)
        assert rc == 0 and c_m["tritonroute_drc"] == 0 and c_lef_raw.exists() and c_spef.exists(), (
            f"Stage 2.5 {col_name} failed rc={rc} DRC={c_m['tritonroute_drc']}:\n" + "\n".join(txt.splitlines()[-30:])
        )
        s25_wall = round(time.perf_counter() - t_s25, 2)
    else:
        c_log = (cdir / "openroad_col.log").read_text() if (cdir / "openroad_col.log").exists() else ""
        c_m = eng.parse_or_metrics(c_log, c_def, c_spef, c_drc, c_rv)
        s25_wall = 0.0

    c_lef = eng.sanitize_lef(c_lef_raw, CLEFS / f"{col_name}.lef", pg_pitch=32.0)
    col_w_act, col_h_act = get_sz(c_lef)
    print(f"[STAGE 2.5 R2 DONE] {col_name}: {col_w_act:.1f}x{col_h_act:.1f} um ({col_w_act*col_h_act/1e6:.4f} mm2/PC) | DRC={c_m['tritonroute_drc']} WL={c_m['wirelength_um']/1e3:.1f} mm ({s25_wall}s)", flush=True)

    col_summary = {
        "design_id": design_id, "regime": "Regime-2", "label": sp["label"],
        "n_pcs": N_PCS, "m_way": M_WAY, "total_banks": N_PCS * M_WAY,
        "glue_macro": glue_name, "col_name": col_name,
        "col_w_um": col_w_act, "col_h_um": col_h_act, "col_area_mm2": round(col_w_act * col_h_act / 1e6, 5),
        "col_metrics": c_m, "wall_s": s25_wall,
        "artifacts": {"odb": str(c_odb), "def": str(c_def), "lef": str(c_lef), "spef": str(c_spef), "routed_v": str(c_rv), "drc": str(c_drc)},
    }
    if stage25_only:
        (WROOT / f"{design_id}_r2_col_results.json").write_text(json.dumps(col_summary, indent=2) + "\n")
        return

    # Stage 3: Full-Chip 32-PC (or 2-PC for D5) Regime-2 Top (N_PCS x pc_col_r2 side-by-side!)
    t_s3 = time.perf_counter()
    fcdir = WROOT / top_name
    fcdir.mkdir(parents=True, exist_ok=True)
    col_pins = eng.parse_lef_signal_pins(c_lef)
    c_e070 = round(M_WAY * b_e070 + 0.076 + 0.5 * 0.25 * c_m["spef_cap_pf"] * (0.70 ** 2), 3)
    c_lk070 = round(M_WAY * b_lk070 + 2.1, 2)
    c_e050 = round(M_WAY * b_e050 + 0.039 + 0.5 * 0.25 * c_m["spef_cap_pf"] * (0.50 ** 2), 3)
    c_lk050 = round(M_WAY * b_lk050 + 2.1, 2)

    fc_lib_070 = fcdir / f"{col_name}_070v.lib"
    fc_lib_050 = fcdir / f"{col_name}_050v.lib"
    eng.write_macro_lib(fc_lib_070, f"{col_name}_070v", [(col_name, col_w_act * col_h_act, col_pins, c_e070, c_lk070)], vdd_v=0.70, temp_c=25.0, clk_q_scale=1.0)
    eng.write_macro_lib(fc_lib_050, f"{col_name}_050v", [(col_name, col_w_act * col_h_act, col_pins, c_e050, c_lk050)], vdd_v=0.50, temp_c=55.0, clk_q_scale=2.2)

    margin_x, south_sp, north_sp = 17.280, 25.920, 25.920
    die_w = round(N_PCS * col_w_act + 2.0 * margin_x, 3)
    die_h = eng.snap(col_h_act + south_sp + north_sp, 8.640)
    cs_x, cs_y = 4.320, 4.320
    north_spine_y = round(south_sp + col_h_act + 6.480, 3)

    rtl_v, map_v = fcdir / f"{top_name}_rtl.v", fcdir / f"{top_name}_mapped.v"
    odb_p, def_p, rv_p = fcdir / f"{top_name}.odb", fcdir / f"{top_name}.def", fcdir / f"{top_name}_routed.v"
    spef_p, drc_p, gd_p = fcdir / f"{top_name}.spef", fcdir / f"{top_name}.drc", fcdir / "route.guide"

    sel_bits = max(1, int(math.ceil(math.log2(max(2, N_PCS)))))
    p_lines = [
        f"module {top_name} (",
        "  input wire clk, input wire rst_n, input wire csr_we,",
        f"  input wire [{sel_bits-1}:0] csr_pc_sel, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input wire [1:0] csr_mode, input wire csr_valid, input wire cfg_passthrough_all, input wire [24:0] cfg_base_burst,",
        f"  output wire avfs_alert_any, output wire [{N_PCS-1}:0] avfs_alert_pc,",
        f"  input wire csr_tier_b, input wire [13:0] cfg_slab_base_id, output wire compact_req_any, output wire [{N_PCS-1}:0] compact_req_pc,",
    ]
    for k in range(N_PCS):
        ec = "," if k < N_PCS - 1 else ""
        p_lines += [
            f"  output wire pc{k}_hbm_cmd_valid, input wire pc{k}_hbm_cmd_ready, output wire pc{k}_hbm_cmd_wr,",
            f"  output wire [24:0] pc{k}_hbm_cmd_addr, output wire [7:0] pc{k}_hbm_cmd_bursts,",
            f"  output wire pc{k}_hbm_wdata_valid, input wire pc{k}_hbm_wdata_ready, output wire [255:0] pc{k}_hbm_wdata, output wire pc{k}_hbm_wdata_last,",
            f"  input wire pc{k}_hbm_rdata_valid, output wire pc{k}_hbm_rdata_ready, input wire [255:0] pc{k}_hbm_rdata,",
            f"  input wire pc{k}_host_req_valid, output wire pc{k}_host_req_ready, input wire pc{k}_host_req_wr,",
            f"  input wire [20:0] pc{k}_host_req_blk_addr, input wire pc{k}_host_req_user_ovr, input wire [1:0] pc{k}_host_req_user_mode, input wire [7:0] pc{k}_host_req_pt_bursts,",
            f"  input wire pc{k}_host_wdata_valid, output wire pc{k}_host_wdata_ready, input wire [255:0] pc{k}_host_wdata,",
            f"  output wire pc{k}_host_rdata_valid, input wire pc{k}_host_rdata_ready, output wire [255:0] pc{k}_host_rdata, output wire pc{k}_host_rdata_last,",
            f"  output wire pc{k}_host_resp_valid, output wire pc{k}_host_resp_wr, output wire [1:0] pc{k}_host_resp_mode, output wire pc{k}_host_resp_mode4k, output wire pc{k}_host_resp_passthrough,",
            f"  output wire pc{k}_host_resp_bypass, output wire [7:0] pc{k}_host_resp_bursts,",
            f"  output wire pc{k}_host_resp_tier_b, output wire pc{k}_host_resp_mtc_hit, output wire pc{k}_host_resp_inplace, output wire [13:0] pc{k}_compact_slab_id{ec}",
        ]
    p_lines += [");", f"  wire [{N_PCS-1}:0] pc_csr_we;", "  assign avfs_alert_any = |avfs_alert_pc;", "  assign compact_req_any = |compact_req_pc;"]

    # BUG-08a + BUG-08b Zero-DCD Symmetric Horizontal INVx13_ASAP7_75t_SL Pair Binary H-Tree (<10ps skew, ~0ps DCD!)
    fc_ht_placements = []
    x_center = die_w / 2.0
    n_fc_trk = max(2, int(math.ceil(x_center / 250.0)))
    if n_fc_trk % 2 == 1:
        n_fc_trk += 1
    p_lines.append(f"  wire [0:{n_fc_trk}] fc_clk_trk; assign fc_clk_trk[0] = clk;")
    for s in range(n_fc_trk):
        p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_ht_trk_{s} (.A(fc_clk_trk[{s}]), .Y(fc_clk_trk[{s+1}]));")
        fc_ht_placements.append((f"u_fc_ht_trk_{s}", round(20.0 + (s + 0.5) * (x_center - 20.0) / n_fc_trk, 3), 8.640))
    def build_fc_btree(src_net, x_src, k_lo, k_hi, tag, y_row):
        if k_lo == k_hi:
            xk_pin = round(margin_x + k_lo * col_w_act + col_w_act * 0.5, 3)
            p_lines.append(f"  wire pc_clk_pre_{k_lo};")
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_ht_leaf_{k_lo}_0 (.A({src_net}), .Y(pc_clk_pre_{k_lo}));")
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_ht_leaf_{k_lo}_1 (.A(pc_clk_pre_{k_lo}), .Y(pc_clk_{k_lo}));")
            fc_ht_placements.append((f"u_fc_ht_leaf_{k_lo}_0", round(xk_pin - 1.080, 3), round(y_row, 3)))
            fc_ht_placements.append((f"u_fc_ht_leaf_{k_lo}_1", round(xk_pin + 1.080, 3), round(y_row, 3)))
            return
        mid = (k_lo + k_hi) // 2
        x_left = round(margin_x + 0.5 * (k_lo + mid + 1) * col_w_act, 3)
        x_right = round(margin_x + 0.5 * (mid + 1 + k_hi + 1) * col_w_act, 3)
        n_hop = max(2, int(math.ceil(max(abs(x_left - x_src), abs(x_right - x_src)) / 250.0)))
        if n_hop % 2 == 1:
            n_hop += 1
        for side, x_tgt, slo, shi in [("L", x_left, k_lo, mid), ("R", x_right, mid + 1, k_hi)]:
            btag = f"{tag}_{side}"
            p_lines.append(f"  wire [0:{n_hop}] fc_clk_{btag}; assign fc_clk_{btag}[0] = {src_net};")
            for s in range(n_hop):
                p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_ht_{btag}_{s} (.A(fc_clk_{btag}[{s}]), .Y(fc_clk_{btag}[{s+1}]));")
                fc_ht_placements.append((f"u_fc_ht_{btag}_{s}", round(x_src + (x_tgt - x_src) * ((s + 0.5) / n_hop), 3), round(y_row, 3)))
            build_fc_btree(f"fc_clk_{btag}[{n_hop}]", x_tgt, slo, shi, btag, y_row + 1.620)
    for k in range(N_PCS):
        p_lines.append(f"  wire pc_clk_{k};")
    build_fc_btree(f"fc_clk_trk[{n_fc_trk}]", x_center, 0, N_PCS - 1, "r", 10.260)
    for k in range(N_PCS):
        p_lines.append(f"  assign pc_csr_we[{k}] = csr_we && (csr_pc_sel == {sel_bits}'d{k});")
        p_lines.append(
            f"  {col_name} u_pc_{k} (.clk(pc_clk_{k}), .rst_n(rst_n), "
            f".hbm_cmd_valid(pc{k}_hbm_cmd_valid), .hbm_cmd_ready(pc{k}_hbm_cmd_ready), .hbm_cmd_wr(pc{k}_hbm_cmd_wr), "
            f".hbm_cmd_addr(pc{k}_hbm_cmd_addr), .hbm_cmd_bursts(pc{k}_hbm_cmd_bursts), "
            f".hbm_wdata_valid(pc{k}_hbm_wdata_valid), .hbm_wdata_ready(pc{k}_hbm_wdata_ready), .hbm_wdata(pc{k}_hbm_wdata), .hbm_wdata_last(pc{k}_hbm_wdata_last), "
            f".hbm_rdata_valid(pc{k}_hbm_rdata_valid), .hbm_rdata_ready(pc{k}_hbm_rdata_ready), .hbm_rdata(pc{k}_hbm_rdata), "
            f".host_req_valid(pc{k}_host_req_valid), .host_req_ready(pc{k}_host_req_ready), .host_req_wr(pc{k}_host_req_wr), "
            f".host_req_blk_addr(pc{k}_host_req_blk_addr), .host_req_user_ovr(pc{k}_host_req_user_ovr), .host_req_user_mode(pc{k}_host_req_user_mode), .host_req_pt_bursts(pc{k}_host_req_pt_bursts), "
            f".host_wdata_valid(pc{k}_host_wdata_valid), .host_wdata_ready(pc{k}_host_wdata_ready), .host_wdata(pc{k}_host_wdata), "
            f".host_rdata_valid(pc{k}_host_rdata_valid), .host_rdata_ready(pc{k}_host_rdata_ready), .host_rdata(pc{k}_host_rdata), .host_rdata_last(pc{k}_host_rdata_last), "
            f".host_resp_valid(pc{k}_host_resp_valid), .host_resp_wr(pc{k}_host_resp_wr), .host_resp_mode(pc{k}_host_resp_mode), .host_resp_mode4k(pc{k}_host_resp_mode4k), .host_resp_passthrough(pc{k}_host_resp_passthrough), "
            f".host_resp_bypass(pc{k}_host_resp_bypass), .host_resp_bursts(pc{k}_host_resp_bursts), "
            f".csr_we(pc_csr_we[{k}]), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask), .csr_mode(csr_mode), .csr_valid(csr_valid), .cfg_passthrough_all(cfg_passthrough_all), .cfg_base_burst(cfg_base_burst), "
            f".avfs_alert(avfs_alert_pc[{k}]), .csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id), "
            f".host_resp_tier_b(pc{k}_host_resp_tier_b), .host_resp_mtc_hit(pc{k}_host_resp_mtc_hit), .host_resp_inplace(pc{k}_host_resp_inplace), "
            f".compact_req(compact_req_pc[{k}]), .compact_slab_id(pc{k}_compact_slab_id));"
        )
    p_lines.append("endmodule\n")
    rtl_v.write_text("\n".join(p_lines))
    eng.yosys_synth_glue(rtl_v, fc_lib_070, top_name, map_v, fcdir / "yosys_fc.log")
    map_v.write_text(re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", map_v.read_text()))

    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    for k in range(N_PCS):
        xk = round(margin_x + k * col_w_act, 3)
        pl_tcl.append(f'set i_o [$blk findInst "u_pc_{k}"]; $i_o setOrient R0; $i_o setLocation [expr {{int(round({xk:.3f}*$dbu))}}] [expr {{int(round({south_sp:.3f}*$dbu))}}]; $i_o setPlacementStatus FIRM')
    pl_tcl.append('set cx0 [[$blk getCoreArea] xMin]; set s_rows_ht [lsort -integer -index 0 [lmap r [$blk getRows] {list [lindex [$r getOrigin] 1] [$r getOrient]}]]; set fc_ht_occ [dict create]')
    # BUG-08 Fix: Sort fc_ht_placements by (y, x) ascending so left-going branches never collide with fc_ht_occ!
    for hname, hx, hy in sorted(fc_ht_placements, key=lambda t: (t[2], t[1])):
        pl_tcl.append(
            f'set ho [$blk findInst "{hname}"]; '
            f'if {{$ho != "NULL"}} {{ '
            f'set ridx [expr {{min([llength $s_rows_ht]-1, max(0, int(round(({hy:.3f} - {cs_y:.3f}) / 0.270))))}}]; '
            f'set rinfo [lindex $s_rows_ht $ridx]; set ry [lindex $rinfo 0]; set cw [[$ho getMaster] getWidth]; '
            f'set rx [expr {{$cx0 + max(0, int(round(({hx:.3f} - {cs_x:.3f}) / 0.054))) * 54}}]; '
            f'if {{[dict exists $fc_ht_occ $ry] && $rx < [dict get $fc_ht_occ $ry]}} {{ set rx [dict get $fc_ht_occ $ry] }}; '
            f'dict set fc_ht_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 540 - $cx0 + 53) / 54)) * 54)}}]; '
            f'$ho setOrient [lindex $rinfo 1]; $ho setLocation $rx $ry; $ho setPlacementStatus FIRM }}'
        )
    vsrc_150 = fcdir / "vsrc_c4_150um.csv"
    n_bumps_150 = eng.make_csv_vsrc(vsrc_150, die_w, die_h, pitch_x=150.0, pitch_y=150.0, margin=12.0)

    fc_tcl = fcdir / f"run_{top_name}.tcl"
    fc_tcl.write_text(f"""
set_thread_count {threads}
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_SL}
read_lef {c_lef}
{read_libs_tcl}
read_liberty {fc_lib_070}
read_verilog {map_v}
link_design {top_name}
{dont_use_tcl}

create_clock -name clk -period 500.0 [get_ports clk]
set_clock_transition 18.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 3000.0 [current_design]

initialize_floorplan -die_area "0 0 {die_w:.3f} {die_h:.3f}" \\
  -core_area "{cs_x:.3f} {cs_y:.3f} {die_w - cs_x:.3f} {die_h - cs_y:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}
{chr(10).join(pl_tcl)}

set dbox [$blk getDieArea]; set die_y_max_um [expr {{double([$dbox yMax]) / double($dbu)}}]
set placed_direct 0; set global_pins {{}}
foreach bt [$blk getBTerms] {{
  set pname [$bt getName]; set net [$bt getNet]; if {{$net == "NULL"}} {{ continue }}
  if {{[regexp {{^pc[0-9]+_(hbm_|host_|compact_slab_id)}} $pname]}} {{
    set placed_this 0
    foreach it [$net getITerms] {{
      set inst [$it getInst]
      if {{[[$inst getMaster] getType] == "BLOCK"}} {{
        set mp_list [[$it getMTerm] getMPins]
        if {{[llength $mp_list] > 0}} {{
          set geom_list [[lindex $mp_list 0] getGeometry]
          if {{[llength $geom_list] > 0}} {{
            set g [lindex $geom_list 0]; set lyr [[$g getTechLayer] getName]
            set ix [lindex [$inst getLocation] 0]
            set gx [expr {{double($ix + ([$g xMin] + [$g xMax]) / 2.0) / double($dbu)}}]
            if {{$lyr != "M5" && $lyr != "M7"}} {{ set lyr "M5" }}
            set pw [expr {{$lyr == "M7" ? 0.032 : 0.024}}]
            if {{[string match "*_hbm_*" $pname]}} {{
              place_pin -pin_name $pname -layer $lyr -location [list $gx 0.240] -pin_size [list $pw 0.480]
            }} else {{
              place_pin -pin_name $pname -layer $lyr -location [list $gx [expr {{$die_y_max_um - 0.240}}]] -pin_size [list $pw 0.480]
            }}
            set placed_this 1; incr placed_direct; break
          }}
        }}
      }}
    }}
    if {{!$placed_this}} {{ lappend global_pins $pname }}
  }} else {{ lappend global_pins $pname }}
}}
set step_y 0.192; set idx_sw 0; set idx_nw 0
foreach gp $global_pins {{
  if {{$gp == "clk" || $gp == "rst_n" || [string match "avfs_*" $gp]}} {{
    set yp [expr {{4.320 + ($idx_sw % 45) * 0.384}}]; set lyr [expr {{($idx_sw / 45) == 0 ? "M4" : "M6"}}]; set pw [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.240 $yp] -pin_size [list 0.480 $pw]; incr idx_sw
  }} else {{
    set yp [expr {{{south_sp + col_h_act + 2.160:.3f} + ($idx_nw % 95) * $step_y}}]; set lyr [expr {{($idx_nw / 95) == 0 ? "M4" : "M6"}}]; set pw [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.240 $yp] -pin_size [list 0.480 $pw]; incr idx_nw
  }}
}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name fc_grid -voltage_domains CORE
add_pdn_ring -grid fc_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.960 0.960}}
add_pdn_stripe -grid fc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid fc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {col_w_act:.3f} -offset 16.656
add_pdn_stripe -grid fc_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_stripe -grid fc_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_connect -grid fc_grid -layers {{M1 M7}}
add_pdn_connect -grid fc_grid -layers {{M7 M8}}
add_pdn_connect -grid fc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name fc_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{col_name}}} -orient {{R0}} -halo {{1.500 1.500}}
add_pdn_connect -grid fc_macro_grid -layers {{M7 M8}}
pdngen

proc snap_stdcells_to_spines {{south_y_um north_y_um init_from_nets}} {{
  set blk [[[ord::get_db] getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]
  set cbox [$blk getCoreArea]; set cx0 [$cbox xMin]
  set xmin_um [expr {{double($cx0)/$dbu + 20.0}}]; set xmax_um [expr {{double([$cbox xMax])/$dbu - 20.0}}]
  set m_mid [expr {{int(round(({south_sp} + {col_h_act}/2.0)*$dbu))}}]
  set s_rows {{}}; set n_rows {{}}
  foreach row [$blk getRows] {{
    set ry [lindex [$row getOrigin] 1]; set rori [$row getOrient]; set ry_um [expr {{double($ry)/$dbu}}]
    if {{$ry_um >= $south_y_um && $ry_um <= $south_y_um + 5.5}} {{ lappend s_rows [list $ry $rori] }}
    if {{$ry_um >= $north_y_um && $ry_um <= $north_y_um + 14.5}} {{ lappend n_rows [list $ry $rori] }}
  }}
  set s_rows [lsort -integer -index 0 $s_rows]; set n_rows [lsort -integer -index 0 $n_rows]
  set s_list {{}}; set n_list {{}}
  foreach inst [$blk getInsts] {{
    if {{[[$inst getMaster] getType] != "BLOCK" && [$inst getPlacementStatus] != "FIRM"}} {{
      if {{$init_from_nets}} {{
        set is_south 0; set sx 0.0; set cx 0
        foreach it [$inst getITerms] {{
          set net [$it getNet]; if {{$net == "NULL" || [$net isSpecial]}} {{ continue }}
          set nn [$net getName]; if {{[string match "*avfs*" $nn] || [string match "*clk*" $nn] || [string match "*rst*" $nn]}} {{ set is_south 1 }}
          foreach bit [$net getITerms] {{
            set bi [$bit getInst]
            if {{[[$bi getMaster] getType] eq "BLOCK"}} {{
              set bb [$bit getBBox]; set sx [expr {{$sx + 0.5*([$bb xMin]+[$bb xMax])}}]; incr cx
              if {{[$bb yMin] < $m_mid}} {{ set is_south 1 }}
            }}
          }}
        }}
        set ix [expr {{$cx > 0 ? int($sx/$cx) : int($xmin_um*$dbu)}}]
        if {{$is_south}} {{ lappend s_list [list $ix $inst] }} else {{ lappend n_list [list $ix $inst] }}
      }} else {{
        set loc [$inst getLocation]; if {{[lindex $loc 1] < $m_mid}} {{ lappend s_list [list [lindex $loc 0] $inst] }} else {{ lappend n_list [list [lindex $loc 0] $inst] }}
      }}
    }}
  }}
  set xmin_d [expr {{int(round($xmin_um*$dbu))}}]; set xmax_d [expr {{int(round($xmax_um*$dbu))}}]
  foreach clist [list $s_list $n_list] rlist [list $s_rows $n_rows] {{
    set sc [lsort -integer -index 0 $clist]; if {{[llength $sc] == 0}} {{ continue }}
    set ur {{}}; for {{set ri 0}} {{$ri < [llength $rlist]}} {{incr ri 2}} {{ lappend ur [lindex $rlist $ri] }}
    if {{[llength $ur]==0}} {{ set ur $rlist }}; set nr [llength $ur]
    set rx_a [lrepeat $nr $xmin_d]; set idx 0
    foreach pair $sc {{
      set ix_w [lindex $pair 0]; set inst [lindex $pair 1]; set cw [[$inst getMaster] getWidth]
      set r [expr {{$idx % $nr}}]; set ri [lindex $ur $r]; set ry [lindex $ri 0]; set rori [lindex $ri 1]
      set raw_x [expr {{min($xmax_d - $cw, max([lindex $rx_a $r], $ix_w))}}]
      set ix_n [expr {{$cx0 + (int(($raw_x - $cx0 + 53)/54)*54)}}]
      $inst setOrient $rori; $inst setLocation $ix_n $ry; $inst setPlacementStatus PLACED
      lset rx_a $r [expr {{$ix_n + $cw + 540}}]; incr idx
    }}
  }}
}}
snap_stdcells_to_spines 18.900 {north_spine_y:.3f} 1
source {eng.ASAP7_RC}
set_wire_rc -signal -layer M9
set_wire_rc -clock -layer M7
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_design -max_wire_length 1500
repair_timing -hold -slack_margin 30.0
snap_stdcells_to_spines 18.900 {north_spine_y:.3f} 0

set_routing_layers -signal M2-M7 -clock M2-M7
pin_access -bottom_routing_layer M1 -top_routing_layer M7

proc write_fc_spine_guides {{guide_path}} {{
  set blk [[[ord::get_db] getChip] getBlock]; set dbox [$blk getDieArea]
  set dx0 [$dbox xMin]; set dy0 [$dbox yMin]; set dx1 [$dbox xMax]; set dy1 [$dbox yMax]
  set gg [$blk getGCellGrid]; if {{$gg == "NULL"}} {{ set gg [odb::dbGCellGrid_create $blk] }}
  $gg resetGrid
  $gg addGridPatternX 0 [expr {{int(ceil($dx1 / 1080.0)) + 1}}] 1080
  set y_s_end [expr {{int(ceil(({south_sp} + 2.160) * 1000.0 / 1080.0)) * 1080}}]
  set y_n_beg [expr {{int(floor(({south_sp} + {col_h_act} - 2.160) * 1000.0 / 1080.0)) * 1080}}]
  set n_s [expr {{$y_s_end / 1080}}]; set n_n [expr {{int(ceil(($dy1 - $y_n_beg) / 1080.0)) + 1}}]
  set mid_span [expr {{$y_n_beg - $y_s_end}}]; set n_mid 10; set mid_step [expr {{$mid_span / $n_mid}}]; set rem [expr {{$mid_span - $mid_step * $n_mid}}]
  $gg addGridPatternY 0 $n_s 1080
  $gg addGridPatternY $y_s_end $n_mid $mid_step
  if {{$rem > 0}} {{ $gg addGridPatternY [expr {{$y_s_end + $n_mid * $mid_step}}] 1 $rem }}
  $gg addGridPatternY $y_n_beg $n_n 1080
  set mid_y [expr {{($dy0 + $dy1) / 2}}]; set north_base [expr {{int(round(({south_sp} + {col_h_act} + 2.160) * 1000.0))}}]
  set fp [open $guide_path w]; set n_direct 0; set n_spine 0
  foreach net [$blk getNets] {{
    if {{[$net isSpecial]}} {{ continue }}
    set nname [$net getName]; set xmin 2147483647; set ymin 2147483647; set xmax -2147483647; set ymax -2147483647
    set pins {{}}; set has_sc 0; set bt_lyr "M5"
    foreach bt [$net getBTerms] {{
      foreach bp [$bt getBPins] {{
        set bb [$bp getBBox]; set bx0 [$bb xMin]; set by0 [$bb yMin]; set bx1 [$bb xMax]; set by1 [$bb yMax]
        if {{$bx0<$xmin}} {{set xmin $bx0}}; if {{$by0<$ymin}} {{set ymin $by0}}; if {{$bx1>$xmax}} {{set xmax $bx1}}; if {{$by1>$ymax}} {{set ymax $by1}}
        foreach box [$bp getBoxes] {{ set bt_lyr [[$box getTechLayer] getName]; break }}
        lappend pins [list $bx0 $by0 $bx1 $by1 0]
      }}
    }}
    foreach it [$net getITerms] {{
      set inst [$it getInst]; set is_sc [expr {{[[$inst getMaster] getType] ne "BLOCK"}}]; if {{$is_sc}} {{ set has_sc 1 }}
      set bb [$it getBBox]; set bx0 [$bb xMin]; set by0 [$bb yMin]; set bx1 [$bb xMax]; set by1 [$bb yMax]
      if {{$bx0<$xmin}} {{set xmin $bx0}}; if {{$by0<$ymin}} {{set ymin $by0}}; if {{$bx1>$xmax}} {{set xmax $bx1}}; if {{$by1>$ymax}} {{set ymax $by1}}
      lappend pins [list $bx0 $by0 $bx1 $by1 $is_sc]
    }}
    if {{[llength $pins] < 2 || $xmin > $xmax}} {{ continue }}
    puts $fp $nname; puts $fp "("
    if {{!$has_sc && ($xmax - $xmin) <= 1080}} {{
      set x_mid [expr {{($xmin + $xmax) / 2}}]; set gx0 [expr {{max($dx0, int(floor($x_mid / 1080.0)) * 1080)}}]; set gx1 [expr {{min($dx1, $gx0 + 1080)}}]
      set gy0 [expr {{max($dy0, int(floor($ymin / 1080.0)) * 1080)}}]; set gy1 [expr {{min($dy1, max($gy0 + 1080, int(ceil($ymax / 1080.0)) * 1080))}}]
      puts $fp "$gx0 $gy0 $gx1 $gy1 [expr {{$bt_lyr eq "M7" ? "M7" : "M5"}}]"
      incr n_direct
    }} else {{
      set gx0 [expr {{max($dx0, int(floor($xmin / 1080.0)) * 1080)}}]; set gx1 [expr {{min($dx1, max($gx0 + 1080, int(ceil($xmax / 1080.0)) * 1080))}}]
      set y_base [expr {{(($ymin + $ymax) / 2) < $mid_y ? 3240 : $north_base}}]
      set yt [expr {{int(floor(($y_base + ($n_spine % 20) * 1080) / 1080.0)) * 1080}}]; set yt1 [expr {{min($dy1, $yt + 1080)}}]
      puts $fp "$gx0 $yt $gx1 $yt1 [expr {{($n_spine % 2) == 0 ? "M4" : "M6"}}]"
      foreach p $pins {{
        set px_mid [expr {{([lindex $p 0] + [lindex $p 2]) / 2}}]; set py0 [lindex $p 1]; set py1 [lindex $p 3]; set is_sc [lindex $p 4]
        set vx0 [expr {{max($dx0, int(floor($px_mid / 1080.0)) * 1080)}}]; set vx1 [expr {{min($dx1, $vx0 + 1080)}}]
        set vy0 [expr {{max($dy0, int(floor(min($py0, $yt) / 1080.0)) * 1080)}}]; set vy1 [expr {{min($dy1, max($vy0 + 1080, int(ceil(max($py1, $yt1) / 1080.0)) * 1080))}}]
        if {{$is_sc}} {{
          set sy0 [expr {{max($dy0, int(floor($py0 / 1080.0)) * 1080)}}]; set sy1 [expr {{min($dy1, max($sy0 + 1080, int(ceil($py1 / 1080.0)) * 1080))}}]
          foreach l {{M1 M2 M3}} {{ puts $fp "$vx0 $sy0 $vx1 $sy1 $l" }}
        }}
        foreach l {{M4 M5 M6 M7}} {{ puts $fp "$vx0 $vy0 $vx1 $vy1 $l" }}
      }}
      incr n_spine
    }}
    puts $fp ")"
  }}
  close $fp
  puts "WROTE_R2_FC_GUIDES direct=$n_direct spine=$n_spine overflow=0"
}}
write_fc_spine_guides {gd_p}
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 12 -output_drc {drc_p} -verbose 1

write_db {odb_p}
write_def {def_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
puts "=== FC_STA_070V_MAX ==="
report_checks -path_delay max -digits 3
puts "=== FC_STA_070V_MIN ==="
report_checks -path_delay min -digits 3
puts "=== FC_POWER_070V ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== FC_PSM_070V_VDD ==="
set_pdnsim_net_voltage -net VDD -voltage 0.70
set_pdnsim_net_voltage -net VSS -voltage 0.00
catch {{analyze_power_grid -net VDD -vsrc {vsrc_150}}}
puts "=== FC_PSM_070V_VSS ==="
catch {{analyze_power_grid -net VSS -vsrc {vsrc_150}}}
puts "=== STAGE3_R2_COMPLETE ==="
""")
    print(f"=== [STAGE 3 R2 {threads}T] {top_name} ({die_w/1e3:.3f}x{die_h/1e3:.3f} mm = {die_w*die_h/1e6:.2f} mm2, {N_PCS}x{M_WAY}={N_PCS*M_WAY} banks) ===", flush=True)
    rc, out_txt, s3_dt = eng.run_openroad(fc_tcl, fcdir / "openroad_fc.log", fcdir)
    fcm = eng.parse_or_metrics(out_txt, def_p, spef_p, drc_p, rv_p)
    assert rc == 0 and "=== STAGE3_R2_COMPLETE ===" in out_txt and def_p.exists() and spef_p.exists(), (
        f"Stage 3 R2 {top_name} failed rc={rc} DRC={fcm['tritonroute_drc']}"
    )
    res = {
        **col_summary,
        "top_module": top_name,
        "die_w_mm": round(die_w / 1e3, 4), "die_h_mm": round(die_h / 1e3, 4),
        "die_area_mm2": round(die_w * die_h / 1e6, 3),
        "shoreline_mm": round(N_PCS * col_w_act / 1e3, 4),
        "headroom_over_gpu_cr_pct": sp["headroom_pct"],
        "gpu_cr_max": sp["gpu_cr_max"],
        "top_metrics": fcm,
        "psm_070v_vdd": parse_psm_sec(out_txt, "FC_PSM_070V_VDD", "FC_PSM_070V_VSS"),
        "psm_070v_vss": parse_psm_sec(out_txt, "FC_PSM_070V_VSS", "STAGE3_R2_COMPLETE"),
        "power_070v": parse_pwr_sec(out_txt, "FC_POWER_070V", "FC_PSM_070V_VDD"),
        "sta_070v_max": parse_sta_sec(out_txt, "FC_STA_070V_MAX", "FC_STA_070V_MIN"),
        "sta_070v_min": parse_sta_sec(out_txt, "FC_STA_070V_MIN", "FC_POWER_070V"),
        "top_artifacts": {"odb": str(odb_p), "def": str(def_p), "spef": str(spef_p), "routed_v": str(rv_p), "drc": str(drc_p), "col_lef": str(c_lef)},
        "stage3_wall_s": round(time.perf_counter() - t_s3, 2),
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    out_j = WROOT / f"{design_id}_regime2_fullchip_pr_results.json"
    out_j.write_text(json.dumps(res, indent=2) + "\n")
    print(f"=== [REGIME-2 COMPLETE] {top_name}: {res['die_w_mm']}x{res['die_h_mm']} mm ({res['die_area_mm2']} mm2) | {N_PCS*M_WAY} banks | DRC={fcm['tritonroute_drc']} ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=list(R2_SPECS.keys()))
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--stage25-only", action="store_true")
    ap.add_argument("--skip-col", action="store_true")
    args = ap.parse_args()
    run_r2(args.design, args.threads, stage25_only=args.stage25_only, skip_col=args.skip_col)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--host", default="windows-wsl", choices=["windows-wsl", "arch-home"])
    ap.add_argument("--stage25-only", action="store_true")
    ap.add_argument("--skip-col", action="store_true")
    args = ap.parse_args()
    b64 = base64.b64encode(REMOTE_R2_PY.encode()).decode()
    eda_root = "/home/mjtomei/eda" if args.host == "arch-home" else "/home/matt/eda"
    flags = f"--design {args.design} --threads {args.threads}"
    if args.stage25_only: flags += " --stage25-only"
    if args.skip_col: flags += " --skip-col"
    cmd = f"""set -euo pipefail
mkdir -p {eda_root}/fc_signoff/hbm_pareto_fc
cat <<'B64EOF' | base64 -d > {eda_root}/fc_signoff/hbm_pareto_fc/remote_r2_{args.design}.py
{b64}
B64EOF
chmod +x {eda_root}/fc_signoff/hbm_pareto_fc/remote_r2_{args.design}.py
nice -n 10 python3 -u {eda_root}/fc_signoff/hbm_pareto_fc/remote_r2_{args.design}.py {flags}
"""
    ssh_cmd = ["ssh", "-o", "BatchMode=yes", "arch-home", "bash -s"] if args.host == "arch-home" else ["ssh", "-T", "windows-wsl"]
    proc = subprocess.Popen(ssh_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd); proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Regime-2 full-chip failed on {args.host} for {args.design}")
    suffix = "_r2_col_results.json" if args.stage25_only else "_regime2_fullchip_pr_results.json"
    res_p = f"{eda_root}/fc_signoff/hbm_pareto_fc/{args.design}/{args.design}{suffix}"
    if args.host == "arch-home":
        p_cat = subprocess.run(["ssh", "-o", "BatchMode=yes", "arch-home", f"cat {res_p}"], text=True, capture_output=True, check=True)
        out_txt = p_cat.stdout.replace("/home/mjtomei/eda", "/home/matt/eda")
    else:
        p_cat = subprocess.run(["ssh", "-T", "windows-wsl"], input=f"cat {res_p}\n", text=True, capture_output=True, check=True)
        out_txt = p_cat.stdout
    out_local = LOCAL_DIR / f"{args.design}{suffix}"
    out_local.write_text(out_txt)
    print(f"[LOCAL] Saved Regime-2 JSON -> {out_local}", flush=True)


if __name__ == "__main__":
    main()
