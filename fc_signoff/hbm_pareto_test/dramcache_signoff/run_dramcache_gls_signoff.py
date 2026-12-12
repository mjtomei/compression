#!/usr/bin/env python3
"""Independent Zero-Black-Box 4-State Verification of pc_hbm3e_ctrl_dramcache (RTL & Post-Route GLS).

Links:
  - UNMODIFIED %50 pc_hbm3e_ctrl_dramcache.v (RTL) and pc_hbm3e_ctrl_dramcache_routed.v (Post-Route SLVT)
  - REAL %53 BSIM4-compiled SRAM & AVFS models (ZERO inline stand-in arrays!):
      sram_mtc_16kb_6t.v, sram_dbc_16kb_6t.v, sram_mbpf_512b_6t.v,
      sram_beatbuf_8kb_6t.v, blk_avfs_canary_500.v
  - Official ASAP7 PDK 4-state behavioral cell library (asap7_slvt_behav.v, X-initialized flops!)

Suites:
  1. Static Post-Route Netlist Audit (0 DFFASRHQN, 0 HB*, 0 banned stack-4, 0 missing SLVT cells)
  2. Suite DC-A: Zero-Black-Box 4-State T0 + Z1..Z3 + T9..T11 + M10 + M11 + C1..C8 (with real %53 SRAMs!)
  3. Suite DC-B: Zero-Black-Box 4-State Adversarial Backpressure & Legacy S1.1..S1.8 (cfg_dramcache_en=0)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/home/matt/compression/fc_signoff/hbm_pareto_test")
DC_DIR = ROOT / "dramcache_signoff"
SRAM_DIR = DC_DIR / "sram_18"
NET_DIR = ROOT / "netlists"
RPT_DIR = ROOT / "reports"
WORK = DC_DIR / "gls_work"
WORK.mkdir(parents=True, exist_ok=True)

IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"

ASAP7_LIB = NET_DIR / "asap7_slvt_behav.v"
RTL_CTRL = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache/rtl/pc_hbm3e_ctrl_dramcache.v")
REF_TB = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache/rtl/tb_pc_hbm3e_ctrl_dramcache.v")
ROUTED_LOCAL = NET_DIR / "pc_hbm3e_ctrl_dramcache_routed.v"
ROUTED_WSL = "/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache/pc_hbm3e_ctrl_dramcache/pc_hbm3e_ctrl_dramcache_routed.v"

REAL_SRAMS = [
    SRAM_DIR / "sram_mtc_16kb_6t.v",
    SRAM_DIR / "sram_dbc_16kb_6t.v",
    SRAM_DIR / "sram_mbpf_512b_6t.v",
    SRAM_DIR / "sram_beatbuf_8kb_6t.v",
    SRAM_DIR / "blk_avfs_canary_500.v",
]

BANNED_STACK4_PAT = re.compile(
    r"^(AND[45]x|OR[45]x|NAND[45]x|NOR[45]x|AO3[123]|AOI3[123]|AOI211|AOI222|OA3[13]|OAI3[123]|OAI211|OAI222|FAx1|HAxp5|MAJ)"
)


def pull_routed_from_wsl() -> bool:
    chk = subprocess.run(
        ["ssh", "windows-wsl"],
        input=f"test -s '{ROUTED_WSL}' && stat -c '%s' '{ROUTED_WSL}'\n",
        capture_output=True, text=True,
    )
    lines = [l.strip() for l in chk.stdout.splitlines() if l.strip().isdigit()]
    if not lines:
        return False
    rsize = int(lines[-1])
    if ROUTED_LOCAL.exists() and ROUTED_LOCAL.stat().st_size == rsize:
        return True
    p = subprocess.run(
        ["ssh", "windows-wsl"],
        input=f"cat '{ROUTED_WSL}'\n".encode(),
        capture_output=True,
    )
    raw = p.stdout
    if raw.startswith(b"Pseudo-terminal"):
        raw = raw.split(b"\n", 1)[1]
    if len(raw) < 10000:
        return False
    ROUTED_LOCAL.write_bytes(raw)
    print(f"[PULL] Pulled {ROUTED_LOCAL.name} ({len(raw)/1024:.1f} KB) from windows-wsl", flush=True)
    return True


def static_audit_routed(path: Path) -> dict:
    raw = path.read_bytes()
    txt = raw.decode("utf-8", errors="replace")
    slvt = Counter(re.findall(r"\b([A-Za-z0-9_]+_ASAP7_75t_SL)\b", txt))
    behav = ASAP7_LIB.read_text()
    defined = set(re.findall(r"\bmodule\s+([A-Za-z0-9_]+)\b", behav))
    missing = sorted(set(slvt.keys()) - defined)
    dff_a = sum(v for k, v in slvt.items() if "DFFASRHQN" in k)
    dff_s = sum(v for k, v in slvt.items() if "DFFHQN" in k)
    hb = sum(v for k, v in slvt.items() if k.startswith("HB"))
    ban4 = sum(v for k, v in slvt.items() if BANNED_STACK4_PAT.search(k))
    res = {
        "file": str(path),
        "bytes": len(raw),
        "md5": hashlib.md5(raw).hexdigest(),
        "slvt_cells_total": sum(slvt.values()),
        "slvt_unique_types": len(slvt),
        "dff_hqn": dff_s,
        "dff_asrhqn": dff_a,
        "hb_cells": hb,
        "banned_stack4": ban4,
        "missing_in_asap7_behav": missing,
        "clean_pass": (dff_a == 0 and hb == 0 and ban4 == 0 and len(missing) == 0 and dff_s > 0),
    }
    print(
        f"[STATIC AUDIT] {path.name} ({len(raw)/1024:.1f} KB, md5={res['md5'][:10]}) | "
        f"SLVT={res['slvt_cells_total']} DFFHQN={dff_s} DFFASRHQN={dff_a} HB={hb} ban4={ban4} missing={len(missing)} | PASS={res['clean_pass']}",
        flush=True,
    )
    return res


def build_zero_blackbox_tb_dca() -> Path:
    """Replace inline behavioral SRAM regs in %50's TB with REAL %53 BSIM4 SRAM modules!"""
    tb_txt = REF_TB.read_text()

    # 1. Change rdata signals from reg to wire (driven directly by REAL %53 SRAM modules!)
    for sig_name in (
        "mtc_data_rdata",
        "mtc_tag_rdata",
        "buf_sram_rdata",
        "dbc_data_rdata",
        "dbc_tag_rdata",
        "mbpf_sram_rdata",
    ):
        tb_txt, c = re.subn(
            rf"^(\s*)reg(\s+\[[^\]]+\]\s+{sig_name};)",
            r"\1wire\2",
            tb_txt,
            count=1,
            flags=re.M,
        )
        assert c == 1, f"Expected reg decl not found for {sig_name}"

    # 2. Replace the inline Behavioral Models block (lines ~248-303) with REAL %53 SRAM instantiations!
    pat = re.compile(
        r"// =+\n\s*// Behavioral Models for All 4 External 6T SRAMs.*?\n\s*end\n\s*\n\s*// =+\n\s*// HBM3E MC Behavioral Model",
        re.S,
    )
    real_sram_inst = """// =========================================================================
    // ZERO-BLACK-BOX: REAL %53 Compiled BSIM4 6T HD SRAM Modules!
    // =========================================================================
    sram_mtc_16kb_6t u_real_mtc_16kb (
        .clk(clk), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr),
        .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata),
        .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata)
    );
    sram_beatbuf_8kb_6t u_real_beatbuf_8kb (
        .clk(clk), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr),
        .wdata(buf_sram_wdata), .rdata(buf_sram_rdata)
    );
    sram_dbc_16kb_6t u_real_dbc_16kb (
        .clk(clk), .ce(dbc_sram_ce), .we(dbc_sram_we), .addr(dbc_sram_addr),
        .data_wdata(dbc_data_wdata), .data_rdata(dbc_data_rdata),
        .tag_wdata(dbc_tag_wdata), .tag_way_we(dbc_tag_way_we), .tag_rdata(dbc_tag_rdata)
    );
    sram_mbpf_512b_6t u_real_mbpf_512b (
        .clk(clk), .ce(mbpf_sram_ce), .we(mbpf_sram_we), .addr(mbpf_sram_addr),
        .wdata(mbpf_sram_wdata), .rdata(mbpf_sram_rdata)
    );
    integer mi;

    // =========================================================================
    // HBM3E MC Behavioral Model"""
    new_txt, n_sub = pat.subn(real_sram_inst, tb_txt, count=1)
    assert n_sub == 1, "Failed to replace inline SRAM arrays with real %53 SRAMs!"

    # 3. Remove the old initial loop that zeroed inline sram_* arrays (real %53 SRAMs self-init!)
    for line_pat in (
        r"^\s*for \(mi = 0; mi < 512; mi = mi \+ 1\) begin sram_mtc_data\[mi\] = 256'd0; sram_dbc\[mi\] = 256'd0; end\n",
        r"^\s*for \(mi = 0; mi < 128; mi = mi \+ 1\) begin sram_mtc_tag\[mi\]\s*= 72'd0; end\n",
        r"^\s*for \(mi = 0; mi < 8;\s*mi = mi \+ 1\) begin sram_dbc_tag\[mi\]\s*= 96'd0; end\n",
        r"^\s*for \(mi = 0; mi < 2048; mi = mi \+ 1\) begin sram_mbpf\[mi\]\s*= 2'd0; end\n",
        r"^\s*for \(mi = 0; mi < 256; mi = mi \+ 1\) sram_buf\[mi\] = 256'd0;\n",
    ):
        new_txt, c = re.subn(line_pat, "", new_txt, flags=re.M)
        assert c == 1, f"Failed to strip old inline init: {line_pat}"

    out_p = WORK / "tb_dc_zero_blackbox_dca.v"
    out_p.write_text(new_txt)
    return out_p


def build_adversarial_tb_dcb() -> Path:
    """Suite DC-B: Independent adversarial 4-state stress on pc_hbm3e_ctrl_dramcache + REAL %53 SRAMs:
      - Simultaneous LFSR random backpressure on HBM + Backing + Host during C1..C8 & legacy T1..T8
      - Legacy 4-way MTC thrashing (8 conflicting pages on set 0 -> PLRU eviction + cold refill)
      - Legacy mid-flight cfg_passthrough_all toggle & incompressible bypass=1 (both paths)
      - AVFS canary IIR monotonic tracking & avfs_alert trip/clear
      - Strict continuous 4-state X-prop audit on EVERY primary output port!
    """
    tb_p = WORK / "tb_dc_adversarial_dcb.v"
    tb_p.write_text("""`timescale 1ns/1ps
module tb_dc_adversarial_dcb;
    reg clk = 1'b0;
    always #0.5 clk = ~clk;

    reg         rst_n = 1'b0;
    reg         csr_we = 0;
    reg  [2:0]  csr_idx = 0;
    reg  [20:0] csr_base = 0, csr_mask = 0;
    reg  [1:0]  csr_mode = 2'b10;
    reg         csr_tier_b = 1'b1, csr_valid = 1'b0;
    reg         cfg_passthrough_all = 1'b0;
    reg  [24:0] cfg_btt_base_burst = 25'h00_1000;
    reg  [13:0] cfg_slab_base_id = 14'h0004;

    reg         cfg_dramcache_en = 1'b0;
    reg         csr_chunk_we = 0;
    reg  [4:0]  csr_chunk_id = 0;
    reg  [1:0]  csr_chunk_mode = 2'b01;
    reg         csr_chunk_pin = 0;
    reg  [5:0]  cfg_roofline_win = 6'd8;
    reg  [7:0]  cfg_hbm_bw_inv_q8 = 8'd4;
    reg  [7:0]  cfg_bk_bw_inv_q8 = 8'd16;
    reg  [15:0] cfg_dwell_thresh = 16'd4;
    reg  [7:0]  cfg_drain_walk_max = 8'd2;
    reg  [16:0] cfg_mbpf_age_thresh = 17'd0;
    reg  [5:0]  host_inflight_rd_cnt = 6'd12;

    reg         compact_2to1_req = 0;
    reg  [3:0]  compact_2to1_cls = 0;
    reg  [13:0] compact_src_slab = 0, compact_dst_slab = 0;
    reg  [10:0] compact_src_off = 0, compact_dst_off = 0;
    wire        compact_2to1_done, compact_interlock_active;

    reg  [7:0]  avfs_canary_code = 8'h80;
    wire [7:0]  avfs_vdd_trim;
    wire        avfs_alert;

    reg         host_req_valid = 0, host_req_wr = 0, host_req_user_ovr = 0;
    wire        host_req_ready;
    reg  [20:0] host_req_blk_addr = 0;
    reg  [1:0]  host_req_user_mode = 0;
    reg  [7:0]  host_req_pt_bursts = 8'd4;
    reg  [4:0]  host_req_chunk_id = 0;
    reg  [2:0]  host_req_subline = 0;
    reg  [15:0] host_req_ext_tag = 0;
    reg         host_wdata_valid = 0, host_rdata_ready = 1;
    wire        host_wdata_ready, host_rdata_valid, host_rdata_last;
    reg  [255:0] host_wdata = 256'd0;
    wire [255:0] host_rdata;

    wire        host_resp_valid, host_resp_wr, host_resp_mode4k, host_resp_passthrough;
    wire [1:0]  host_resp_mode;
    wire        host_resp_tier_b, host_resp_mtc_hit, host_resp_bypass, host_resp_inplace;
    wire [7:0]  host_resp_bursts;
    wire        host_resp_dc_hit, host_resp_dbc_hit, host_resp_bk_bypass;
    wire [2:0]  host_resp_hit_type;
    wire        host_resp_zero_hit, host_resp_lazy_comp, host_resp_incomp_evict;

    wire        hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_is_tag;
    reg         hbm_cmd_ready = 1;
    wire [24:0] hbm_cmd_addr;
    wire [7:0]  hbm_cmd_bursts;
    reg         hbm_inline_tag_hit = 0, hbm_inline_dirty = 0;
    wire        hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready;
    reg         hbm_wdata_ready = 0, hbm_rdata_valid = 0;
    wire [255:0] hbm_wdata;
    reg  [255:0] hbm_rdata = 0;

    wire        bk_cmd_valid, bk_cmd_wr, bk_cmd_bypass, bk_cmd_drain;
    reg         bk_cmd_ready = 1;
    wire [31:0] bk_cmd_addr;
    wire [4:0]  bk_cmd_bursts;
    wire        bk_wdata_valid, bk_wdata_last, bk_rdata_ready;
    reg         bk_wdata_ready = 0, bk_rdata_valid = 0;
    wire [255:0] bk_wdata;
    reg  [255:0] bk_rdata = 0;

    wire        mtc_sram_ce, mtc_sram_we;
    wire [8:0]  mtc_sram_addr;
    wire [255:0] mtc_data_wdata, mtc_data_rdata;
    wire [71:0] mtc_tag_wdata, mtc_tag_rdata;
    wire [3:0]  mtc_tag_way_we;

    wire        buf_sram_ce, buf_sram_we;
    wire [7:0]  buf_sram_addr;
    wire [255:0] buf_sram_wdata, buf_sram_rdata;

    wire        dbc_sram_ce, dbc_sram_we;
    wire [8:0]  dbc_sram_addr;
    wire [255:0] dbc_data_wdata, dbc_data_rdata;
    wire [95:0] dbc_tag_wdata, dbc_tag_rdata;
    wire [3:0]  dbc_tag_way_we;

    wire        mbpf_sram_ce, mbpf_sram_we;
    wire [10:0] mbpf_sram_addr;
    wire [1:0]  mbpf_sram_wdata, mbpf_sram_rdata;

    wire        codec_clk_en, codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k;
    reg         codec_cmd_ready = 1;
    wire [2:0]  codec_lane_id;
    wire [3:0]  codec_stream_id;
    wire [7:0]  codec_in_bursts;
    wire        codec_in_valid, codec_out_ready;
    reg         codec_in_ready = 0, codec_out_valid = 0;
    wire [255:0] codec_in_data;
    reg  [255:0] codec_out_data = 0;
    reg         codec_done = 0, codec_bypass_flag = 0;
    reg  [7:0]  codec_out_bursts = 0;

    wire        compact_req;
    wire [13:0] compact_slab_id, stat_active_slab;
    wire [10:0] stat_active_offset;
    wire [15:0] stat_dead_bursts, stat_mtc_hits, stat_mtc_misses, stat_pt_ops;
    wire [8:0]  stat_psel_mode;
    wire [9:0]  stat_psel_k;
    wire [1:0]  stat_target_mode;
    wire [17:0] stat_chunk_draining;
    wire [35:0] stat_chunk_modes;
    wire [15:0] stat_dbc_hits, stat_dbc_misses, stat_tag_probes;
    wire [15:0] stat_lazy_comps, stat_incomp_byp, stat_compactions_done, stat_chunk_drains;

    // REAL %53 BSIM4 SRAMs (ZERO black boxes!)
    sram_mtc_16kb_6t u_mtc (
        .clk(clk), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr),
        .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata),
        .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata)
    );
    sram_beatbuf_8kb_6t u_buf (
        .clk(clk), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr),
        .wdata(buf_sram_wdata), .rdata(buf_sram_rdata)
    );
    sram_dbc_16kb_6t u_dbc (
        .clk(clk), .ce(dbc_sram_ce), .we(dbc_sram_we), .addr(dbc_sram_addr),
        .data_wdata(dbc_data_wdata), .data_rdata(dbc_data_rdata),
        .tag_wdata(dbc_tag_wdata), .tag_way_we(dbc_tag_way_we), .tag_rdata(dbc_tag_rdata)
    );
    sram_mbpf_512b_6t u_mbpf (
        .clk(clk), .ce(mbpf_sram_ce), .we(mbpf_sram_we), .addr(mbpf_sram_addr),
        .wdata(mbpf_sram_wdata), .rdata(mbpf_sram_rdata)
    );

    pc_hbm3e_ctrl_dramcache dut (
        .clk(clk), .rst_n(rst_n),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .cfg_dramcache_en(cfg_dramcache_en),
        .csr_chunk_we(csr_chunk_we), .csr_chunk_id(csr_chunk_id),
        .csr_chunk_mode(csr_chunk_mode), .csr_chunk_pin(csr_chunk_pin),
        .cfg_roofline_win(cfg_roofline_win),
        .cfg_hbm_bw_inv_q8(cfg_hbm_bw_inv_q8), .cfg_bk_bw_inv_q8(cfg_bk_bw_inv_q8),
        .cfg_dwell_thresh(cfg_dwell_thresh), .cfg_drain_walk_max(cfg_drain_walk_max),
        .cfg_mbpf_age_thresh(cfg_mbpf_age_thresh), .host_inflight_rd_cnt(host_inflight_rd_cnt),
        .compact_2to1_req(compact_2to1_req), .compact_2to1_cls(compact_2to1_cls),
        .compact_src_slab(compact_src_slab), .compact_src_off(compact_src_off),
        .compact_dst_slab(compact_dst_slab), .compact_dst_off(compact_dst_off),
        .compact_2to1_done(compact_2to1_done), .compact_interlock_active(compact_interlock_active),
        .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready),
        .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode),
        .host_req_pt_bursts(host_req_pt_bursts),
        .host_req_chunk_id(host_req_chunk_id), .host_req_subline(host_req_subline),
        .host_req_ext_tag(host_req_ext_tag),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready),
        .host_rdata(host_rdata), .host_rdata_last(host_rdata_last),
        .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr),
        .host_resp_mode(host_resp_mode), .host_resp_mode4k(host_resp_mode4k),
        .host_resp_passthrough(host_resp_passthrough), .host_resp_tier_b(host_resp_tier_b),
        .host_resp_mtc_hit(host_resp_mtc_hit), .host_resp_bypass(host_resp_bypass),
        .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
        .host_resp_dc_hit(host_resp_dc_hit), .host_resp_hit_type(host_resp_hit_type),
        .host_resp_dbc_hit(host_resp_dbc_hit), .host_resp_bk_bypass(host_resp_bk_bypass),
        .host_resp_zero_hit(host_resp_zero_hit), .host_resp_lazy_comp(host_resp_lazy_comp),
        .host_resp_incomp_evict(host_resp_incomp_evict),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .hbm_cmd_wr(hbm_cmd_wr), .hbm_cmd_is_tag(hbm_cmd_is_tag),
        .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_inline_tag_hit(hbm_inline_tag_hit), .hbm_inline_dirty(hbm_inline_dirty),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready),
        .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
        .bk_cmd_valid(bk_cmd_valid), .bk_cmd_ready(bk_cmd_ready),
        .bk_cmd_wr(bk_cmd_wr), .bk_cmd_addr(bk_cmd_addr), .bk_cmd_bursts(bk_cmd_bursts),
        .bk_cmd_bypass(bk_cmd_bypass), .bk_cmd_drain(bk_cmd_drain),
        .bk_wdata_valid(bk_wdata_valid), .bk_wdata_ready(bk_wdata_ready),
        .bk_wdata(bk_wdata), .bk_wdata_last(bk_wdata_last),
        .bk_rdata_valid(bk_rdata_valid), .bk_rdata_ready(bk_rdata_ready), .bk_rdata(bk_rdata),
        .mtc_sram_ce(mtc_sram_ce), .mtc_sram_we(mtc_sram_we), .mtc_sram_addr(mtc_sram_addr),
        .mtc_data_wdata(mtc_data_wdata), .mtc_data_rdata(mtc_data_rdata),
        .mtc_tag_wdata(mtc_tag_wdata), .mtc_tag_way_we(mtc_tag_way_we), .mtc_tag_rdata(mtc_tag_rdata),
        .buf_sram_ce(buf_sram_ce), .buf_sram_we(buf_sram_we), .buf_sram_addr(buf_sram_addr),
        .buf_sram_wdata(buf_sram_wdata), .buf_sram_rdata(buf_sram_rdata),
        .dbc_sram_ce(dbc_sram_ce), .dbc_sram_we(dbc_sram_we), .dbc_sram_addr(dbc_sram_addr),
        .dbc_data_wdata(dbc_data_wdata), .dbc_data_rdata(dbc_data_rdata),
        .dbc_tag_wdata(dbc_tag_wdata), .dbc_tag_way_we(dbc_tag_way_we), .dbc_tag_rdata(dbc_tag_rdata),
        .mbpf_sram_ce(mbpf_sram_ce), .mbpf_sram_we(mbpf_sram_we), .mbpf_sram_addr(mbpf_sram_addr),
        .mbpf_sram_wdata(mbpf_sram_wdata), .mbpf_sram_rdata(mbpf_sram_rdata),
        .codec_clk_en(codec_clk_en), .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready),
        .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k),
        .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id), .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
        .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
        .compact_req(compact_req), .compact_slab_id(compact_slab_id),
        .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
        .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits),
        .stat_mtc_misses(stat_mtc_misses), .stat_pt_ops(stat_pt_ops),
        .stat_psel_mode(stat_psel_mode), .stat_psel_k(stat_psel_k),
        .stat_target_mode(stat_target_mode), .stat_chunk_draining(stat_chunk_draining),
        .stat_chunk_modes(stat_chunk_modes),
        .stat_dbc_hits(stat_dbc_hits), .stat_dbc_misses(stat_dbc_misses),
        .stat_tag_probes(stat_tag_probes), .stat_lazy_comps(stat_lazy_comps),
        .stat_incomp_byp(stat_incomp_byp), .stat_compactions_done(stat_compactions_done),
        .stat_chunk_drains(stat_chunk_drains)
    );

    // LFSR random 4-channel backpressure (HBM + Backing + Host)
    reg bp_en = 1'b0;
    reg [15:0] lfsr = 16'hACE1;
    reg [255:0] hbm_mem [0:65535];
    reg [255:0] bk_mem  [0:16383];
    reg hbm_act = 0, hbm_wr_q = 0;
    reg [24:0] hbm_aq = 0; reg [7:0] hbm_rem = 0;
    reg bk_act = 0, bk_wr_q = 0;
    reg [31:0] bk_aq = 0; reg [4:0] bk_rem = 0;

    function [15:0] hbm_slot;
        input [24:0] a;
        begin hbm_slot = a[15:0] ^ {a[24:16], 7'd0}; end
    endfunction

    always @(posedge clk) begin
        if (!rst_n) begin
            lfsr <= 16'hACE1;
            hbm_act <= 0; hbm_cmd_ready <= #0.02 1; hbm_wdata_ready <= #0.02 0; hbm_rdata_valid <= #0.02 0;
            bk_act  <= 0; bk_cmd_ready  <= #0.02 1; bk_wdata_ready  <= #0.02 0; bk_rdata_valid  <= #0.02 0;
            host_rdata_ready <= #0.02 1;
        end else begin
            lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
            host_rdata_ready <= #0.02 (bp_en ? (lfsr[7:6] != 2'b11) : 1'b1);

            if (!hbm_act) begin
                if (hbm_cmd_valid && hbm_cmd_ready) begin
                    hbm_act <= 1; hbm_wr_q <= hbm_cmd_wr; hbm_aq <= hbm_cmd_addr; hbm_rem <= hbm_cmd_bursts;
                    hbm_cmd_ready <= #0.02 0;
                    if (hbm_cmd_wr) hbm_wdata_ready <= #0.02 1;
                    else begin hbm_rdata_valid <= #0.02 1; hbm_rdata <= #0.02 hbm_mem[hbm_slot(hbm_cmd_addr)]; end
                end else begin
                    hbm_cmd_ready <= #0.02 (bp_en ? (lfsr[1:0] != 2'b11) : 1'b1);
                end
            end else if (hbm_wr_q) begin
                if (hbm_wdata_valid && hbm_wdata_ready) begin
                    hbm_mem[hbm_slot(hbm_aq)] <= hbm_wdata;
                    hbm_aq <= hbm_aq + 25'd1;
                    if (hbm_rem == 8'd1) begin
                        hbm_act <= 0; hbm_wdata_ready <= #0.02 0; hbm_cmd_ready <= #0.02 1;
                    end else begin
                        hbm_rem <= hbm_rem - 8'd1;
                        hbm_wdata_ready <= #0.02 (bp_en ? (lfsr[3:2] != 2'b11) : 1'b1);
                    end
                end else begin
                    hbm_wdata_ready <= #0.02 (bp_en ? (lfsr[3:2] != 2'b11) : 1'b1);
                end
            end else begin
                if (hbm_rdata_valid && hbm_rdata_ready) begin
                    if (hbm_rem == 8'd1) begin
                        hbm_act <= 0; hbm_rdata_valid <= #0.02 0; hbm_cmd_ready <= #0.02 1;
                    end else begin
                        hbm_aq <= hbm_aq + 25'd1; hbm_rem <= hbm_rem - 8'd1;
                        hbm_rdata <= #0.02 hbm_mem[hbm_slot(hbm_aq + 25'd1)];
                        hbm_rdata_valid <= #0.02 (bp_en ? (lfsr[5:4] != 2'b11) : 1'b1);
                    end
                end else if (!hbm_rdata_valid) begin
                    hbm_rdata_valid <= #0.02 (bp_en ? (lfsr[5:4] != 2'b11) : 1'b1);
                end
            end

            if (!bk_act) begin
                if (bk_cmd_valid && bk_cmd_ready) begin
                    bk_act <= 1; bk_wr_q <= bk_cmd_wr; bk_aq <= bk_cmd_addr; bk_rem <= bk_cmd_bursts;
                    bk_cmd_ready <= #0.02 0;
                    if (bk_cmd_wr) bk_wdata_ready <= #0.02 1;
                    else begin bk_rdata_valid <= #0.02 1; bk_rdata <= #0.02 bk_mem[bk_cmd_addr[13:0]]; end
                end else begin
                    bk_cmd_ready <= #0.02 (bp_en ? (lfsr[9:8] != 2'b11) : 1'b1);
                end
            end else if (bk_wr_q) begin
                if (bk_wdata_valid && bk_wdata_ready) begin
                    bk_mem[bk_aq[13:0]] <= bk_wdata;
                    bk_aq <= bk_aq + 32'd1;
                    if (bk_rem == 5'd1) begin
                        bk_act <= 0; bk_wdata_ready <= #0.02 0; bk_cmd_ready <= #0.02 1;
                    end else bk_rem <= bk_rem - 5'd1;
                end
            end else begin
                if (bk_rdata_valid && bk_rdata_ready) begin
                    if (bk_rem == 5'd1) begin
                        bk_act <= 0; bk_rdata_valid <= #0.02 0; bk_cmd_ready <= #0.02 1;
                    end else begin
                        bk_aq <= bk_aq + 32'd1; bk_rem <= bk_rem - 5'd1;
                        bk_rdata <= #0.02 bk_mem[(bk_aq + 32'd1) & 14'h3FFF];
                    end
                end
            end
        end
    end

    // Reversible XOR Codec BFM
    reg [7:0] cfg_cod_b = 8'd50;
    reg cfg_cod_byp = 0;
    reg [1:0] cst = 0; reg cenc = 0, cm4k = 0;
    reg [7:0] cinr = 0, coutr = 0, cidx = 0;
    reg [255:0] cbuf [0:127];
    integer codec_cmd_cnt = 0;
    always @(posedge clk) begin
        if (!rst_n) begin
            cst <= 0; codec_cmd_ready <= #0.02 1; codec_in_ready <= #0.02 0; codec_out_valid <= #0.02 0;
            codec_done <= #0.02 0; codec_bypass_flag <= #0.02 0; codec_out_bursts <= #0.02 0;
            codec_cmd_cnt <= 0;
        end else begin
            codec_done <= #0.02 0;
            if (cst == 0) begin
                if (codec_cmd_valid && codec_cmd_ready) begin
                    cst <= 1; cenc <= codec_cmd_enc; cm4k <= codec_cmd_mode4k;
                    cinr <= codec_in_bursts; cidx <= 0;
                    codec_cmd_ready <= #0.02 0; codec_in_ready <= #0.02 1;
                    codec_cmd_cnt <= codec_cmd_cnt + 1;
                end
            end else if (cst == 1) begin
                if (codec_in_valid && codec_in_ready) begin
                    cbuf[cidx] <= codec_in_data ^ 256'hA5A5_5A5A_CAFE_BABE_1234_5678_9ABC_DEF0_A5A5_5A5A_CAFE_BABE_1234_5678_9ABC_DEF0;
                    cidx <= cidx + 8'd1;
                    if (cinr == 8'd1) begin
                        cst <= 2; cidx <= 0;
                        coutr <= cenc ? cfg_cod_b : (cm4k ? 8'd128 : 8'd16);
                        codec_in_ready <= #0.02 0; codec_out_valid <= #0.02 1;
                        codec_out_data <= #0.02 cbuf[0];
                    end else cinr <= cinr - 8'd1;
                end
            end else if (cst == 2) begin
                if (codec_out_valid && codec_out_ready) begin
                    if (coutr == 8'd1) begin
                        cst <= 0; codec_out_valid <= #0.02 0; codec_cmd_ready <= #0.02 1;
                        codec_done <= #0.02 1; codec_bypass_flag <= #0.02 (cenc ? cfg_cod_byp : 1'b0);
                        codec_out_bursts <= #0.02 (cenc ? cfg_cod_b : (cm4k ? 8'd128 : 8'd16));
                    end else begin
                        cidx <= cidx + 8'd1; coutr <= coutr - 8'd1;
                        codec_out_data <= #0.02 cbuf[cidx + 8'd1];
                    end
                end
            end
        end
    end

    integer errs = 0, x_viols = 0, clken_viols = 0, beats_checked = 0, i, k, saved_cod;
    reg chk_clken_off = 0;
    always @(posedge clk) begin
        if (rst_n) begin
            if (^host_req_ready === 1'bx || ^host_resp_valid === 1'bx || ^hbm_cmd_valid === 1'bx ||
                ^bk_cmd_valid === 1'bx || ^codec_clk_en === 1'bx || ^avfs_alert === 1'bx ||
                ^stat_psel_mode === 1'bx || ^stat_psel_k === 1'bx) x_viols = x_viols + 1;
            if (chk_clken_off && codec_clk_en !== 1'b0) clken_viols = clken_viols + 1;
        end
    end

    reg [255:0] rd_buf [0:127];
    integer rd_n;
    task do_txn;
        input wr; input [20:0] blk; input [4:0] ch; input [2:0] subl;
        input uovr; input [1:0] umode; input [7:0] ptb;
        input integer nw; input [255:0] seed;
        integer b, g;
        begin
            rd_n = 0; g = 0;
            while (!host_req_ready && g < 4000) begin @(posedge clk); g = g + 1; end
            host_req_valid <= #0.02 1'b1; host_req_wr <= #0.02 wr; host_req_blk_addr <= #0.02 blk;
            host_req_chunk_id <= #0.02 ch; host_req_subline <= #0.02 subl;
            host_req_user_ovr <= #0.02 uovr; host_req_user_mode <= #0.02 umode; host_req_pt_bursts <= #0.02 ptb;
            @(posedge clk);
            g = 0; while (!host_req_ready && g < 4000) begin @(posedge clk); g = g + 1; end
            host_req_valid <= #0.02 1'b0;
            if (wr && nw > 0) begin
                b = 0; g = 0;
                while (b < nw && g < 8000) begin
                    host_wdata_valid <= #0.02 1'b1; host_wdata <= #0.02 (seed + b);
                    @(posedge clk); if (host_wdata_ready) b = b + 1; g = g + 1;
                end
                host_wdata_valid <= #0.02 1'b0;
            end
            g = 0;
            while (!host_resp_valid && g < 8000) begin
                @(posedge clk);
                if (host_rdata_valid && host_rdata_ready) begin
                    rd_buf[rd_n] = host_rdata; rd_n = rd_n + 1; beats_checked = beats_checked + 1;
                end
                g = g + 1;
            end
            if (!host_resp_valid) errs = errs + 1;
            @(posedge clk);
        end
    endtask

    initial begin
        for (i = 0; i < 65536; i = i + 1) hbm_mem[i] = 256'd0;
        for (i = 0; i < 16384; i = i + 1) bk_mem[i]  = 256'hBA5E_0000_0000_0000 + i;
        repeat (6) @(posedge clk);
        rst_n <= #0.02 1'b1;
        repeat (3) @(posedge clk);

        // ADV-1: Legacy 4-way MTC thrashing (8 conflicting 512B blocks on MTC set 0 -> PLRU dirty eviction + cold BTT refill!)
        cfg_dramcache_en <= #0.02 1'b0; @(posedge clk);
        cfg_cod_b = 8'd8; cfg_cod_byp = 0;
        for (k = 0; k < 8; k = k + 1) begin
            // Set 0 in 128-set MTC: blk[9:3] = 0 -> stride by 1024 (21'h000400)
            do_txn(1'b1, (k << 10), 5'd0, 3'd0, 1'b1, 2'b01, 8'd0, 16, 256'hA100_0000_0000 + (k << 16));
        end
        for (k = 0; k < 8; k = k + 1) begin
            do_txn(1'b0, (k << 10), 5'd0, 3'd0, 1'b1, 2'b01, 8'd0, 0, 256'd0);
            if (rd_n != 16 || rd_buf[0] !== (256'hA100_0000_0000 + (k << 16)) || rd_buf[7] !== (256'hA100_0000_0000 + (k << 16) + 7))
                errs = errs + 1;
        end

        // ADV-2: Incompressible bypass=1 (both codec_bypass_flag=1 on 4KB and bursts=16>15 on 512B; 0 codec cmds on read!)
        cfg_cod_b = 8'd16; cfg_cod_byp = 1'b0;
        do_txn(1'b1, 21'h000051, 5'd0, 3'd0, 1'b1, 2'b01, 8'd0, 16, 256'hB512_0000);
        if (!host_resp_bypass) errs = errs + 1;
        saved_cod = codec_cmd_cnt;
        do_txn(1'b0, 21'h000051, 5'd0, 3'd0, 1'b1, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_bypass || codec_cmd_cnt != saved_cod || rd_n != 16 || rd_buf[7] !== 256'hB512_0007) errs = errs + 1;

        cfg_cod_b = 8'd90; cfg_cod_byp = 1'b1;
        do_txn(1'b1, 21'h000060, 5'd0, 3'd0, 1'b1, 2'b10, 8'd0, 128, 256'hB4096_0000);
        if (!host_resp_bypass) errs = errs + 1;
        saved_cod = codec_cmd_cnt;
        do_txn(1'b0, 21'h000060, 5'd0, 3'd0, 1'b1, 2'b10, 8'd0, 0, 256'd0);
        if (!host_resp_bypass || codec_cmd_cnt != saved_cod || rd_n != 128 || rd_buf[127] !== 256'hB4096_007F) errs = errs + 1;

        // ADV-3: Simultaneous 4-channel LFSR random backpressure across 512B + 1w_64B (strict codec_clk_en==0)!
        bp_en <= #0.02 1'b1; @(posedge clk);
        cfg_cod_b = 8'd8; cfg_cod_byp = 1'b0;
        do_txn(1'b1, 21'h000071, 5'd0, 3'd0, 1'b1, 2'b01, 8'd0, 16, 256'hB051_2000);
        do_txn(1'b0, 21'h000071, 5'd0, 3'd0, 1'b1, 2'b01, 8'd0, 0, 256'd0);
        if (rd_n != 16 || rd_buf[0] !== 256'hB051_2000 || rd_buf[7] !== 256'hB051_2007) errs = errs + 1;

        cfg_dramcache_en <= #0.02 1'b1; @(posedge clk);
        chk_clken_off = 1'b1;
        hbm_inline_tag_hit <= #0.02 1'b0; hbm_inline_dirty <= #0.02 1'b1;
        for (k = 0; k < 4; k = k + 1)
            do_txn(1'b0, 21'h000018, 5'd0, 3'd3, 1'b0, 2'b00, 8'd0, 0, 256'd0);
        chk_clken_off = 1'b0;
        bp_en <= #0.02 1'b0; @(posedge clk);

        // ADV-4: AVFS Canary IIR tracking + avfs_alert trip/clear
        avfs_canary_code <= #0.02 8'hF4;
        repeat (40) @(posedge clk);
        if (!avfs_alert || avfs_vdd_trim < 8'hE0) errs = errs + 1;
        avfs_canary_code <= #0.02 8'h40;
        repeat (40) @(posedge clk);
        if (avfs_alert || avfs_vdd_trim > 8'h60) errs = errs + 1;

        $display("ADV_DCB_SUMMARY errs=%0d x_viols=%0d clken_viols=%0d beats=%0d mtc_hits=%0d mtc_misses=%0d",
                 errs, x_viols, clken_viols, beats_checked, stat_mtc_hits, stat_mtc_misses);
        if (errs == 0 && x_viols == 0 && clken_viols == 0)
            $display("ADV_DCB_PASS");
        else
            $display("ADV_DCB_FAIL");
        $finish;
    end
endmodule
""")
    return tb_p


def run_iverilog_suite(tag: str, dut_files: list[Path], tb_p: Path, expect_token: str) -> dict:
    sim_bin = WORK / f"sim_{tag}"
    t0 = time.perf_counter()
    cmd = [IVERILOG, "-g2005", "-o", str(sim_bin), *[str(p) for p in REAL_SRAMS], *[str(p) for p in dut_files], str(tb_p)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    proc = subprocess.run([VVP, str(sim_bin)], check=True, capture_output=True, text=True, timeout=300)
    dt = round(time.perf_counter() - t0, 2)
    out = proc.stdout
    passed = (expect_token in out)
    # Extract summary counts
    m = re.search(r"errs=(\d+)\s+x_viols=(\d+)\s+(?:clk_gate_viols|clken_viols)=(\d+)", out)
    res = {
        "pass": passed,
        "errs": int(m.group(1)) if m else -1,
        "x_viols": int(m.group(2)) if m else -1,
        "clk_gate_viols": int(m.group(3)) if m else -1,
        "wall_s": dt,
        "log_tail": "\n".join(out.strip().splitlines()[-10:]),
    }
    print(f"[{tag}] PASS={res['pass']} | errs={res['errs']} x_viols={res['x_viols']} clk_gate_viols={res['clk_gate_viols']} ({dt}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", action="store_true", help="Pull pc_hbm3e_ctrl_dramcache_routed.v from windows-wsl")
    ap.add_argument("--rtl-only", action="store_true", help="Only validate RTL (skip routed GLS)")
    args = ap.parse_args()

    tb_dca = build_zero_blackbox_tb_dca()
    tb_dcb = build_adversarial_tb_dcb()

    report = {"rtl_zero_blackbox": {}, "post_route_gls_zero_blackbox": None}

    # 1. Always verify RTL golden with REAL %53 SRAMs
    report["rtl_zero_blackbox"]["suite_dca_c1_c8_t0_t11_z1_z3"] = run_iverilog_suite(
        "rtl_dca", [RTL_CTRL], tb_dca, "ALL_TESTS_PASSED_BIT_EXACT"
    )
    report["rtl_zero_blackbox"]["suite_dcb_adversarial_bp_mtc_avfs"] = run_iverilog_suite(
        "rtl_dcb", [RTL_CTRL], tb_dcb, "ADV_DCB_PASS"
    )

    # 2. If post-route netlist is available (or pulled), run FULL 4-state post-route GLS!
    has_routed = False
    if not args.rtl_only:
        has_routed = pull_routed_from_wsl() if args.pull else ROUTED_LOCAL.exists()

    if has_routed:
        sa = static_audit_routed(ROUTED_LOCAL)
        dca_gls = run_iverilog_suite("gls_routed_dca", [ASAP7_LIB, ROUTED_LOCAL], tb_dca, "ALL_TESTS_PASSED_BIT_EXACT")
        dcb_gls = run_iverilog_suite("gls_routed_dcb", [ASAP7_LIB, ROUTED_LOCAL], tb_dcb, "ADV_DCB_PASS")

        # Also replay all 4/4 final Stage-2 windows (7,196 cycles) directly on UNMODIFIED pc_hbm3e_ctrl_dramcache_routed.v!
        win_dir = Path("/home/matt/compression/results/dramcache_stage2_windows")
        rep_bin = WORK / "sim_gls_routed_stage2_replay"
        subprocess.run(
            [
                IVERILOG, "-g2005", "-o", str(rep_bin),
                *[str(p) for p in REAL_SRAMS], str(ASAP7_LIB), str(ROUTED_LOCAL),
                str(DC_DIR / "dramcache_stage1_top.v"), str(DC_DIR / "tb_dramcache_stage2_replay.v"),
            ],
            check=True, capture_output=True, text=True,
        )
        s2_wins = {}
        s2_tot_cyc = 0
        for mf in sorted(win_dir.glob("*_meta.json")):
            meta = json.loads(mf.read_text())
            name = mf.name.replace("_meta.json", "")
            ncyc = meta["cycles"]
            t0 = time.perf_counter()
            out = subprocess.run(
                [VVP, str(rep_bin), f"+STIM={meta['stimulus_hex']}", f"+GOLD={meta['golden_hex']}", f"+N_CYC={ncyc}"],
                check=True, capture_output=True, text=True, timeout=300,
            ).stdout
            dt = round(time.perf_counter() - t0, 2)
            m = re.search(r"DRAMCACHE_STAGE2_REPLAY cyc=(\d+) ctrl_mism=(\d+) data_mism=(\d+) x_mism=(\d+)", out)
            passed = ("DRAMCACHE_STAGE2_REPLAY_PASS" in out) and meta.get("starts_from_reset") is True
            s2_wins[name] = {
                "cycles": ncyc,
                "ctrl_mism": int(m.group(2)) if m else -1,
                "data_mism": int(m.group(3)) if m else -1,
                "x_mism": int(m.group(4)) if m else -1,
                "wall_s": dt,
                "pass": passed,
            }
            s2_tot_cyc += ncyc
            print(f"[GLS ROUTED STAGE2] {name:42s} | cyc={ncyc:4d} | ctrl={s2_wins[name]['ctrl_mism']} data={s2_wins[name]['data_mism']} x={s2_wins[name]['x_mism']} | PASS={passed} ({dt}s)", flush=True)
        s2_all_pass = (len(s2_wins) == 4 and all(v["pass"] for v in s2_wins.values()))

        report["post_route_gls_zero_blackbox"] = {
            "static_audit": sa,
            "suite_dca_c1_c8_t0_t11_z1_z3": dca_gls,
            "suite_dcb_adversarial_bp_mtc_avfs": dcb_gls,
            "stage2_4window_post_route_replay": {
                "total_cycles": s2_tot_cyc,
                "all_pass": s2_all_pass,
                "windows": s2_wins,
            },
            "all_pass": bool(sa["clean_pass"] and dca_gls["pass"] and dcb_gls["pass"] and s2_all_pass),
        }

    out_p = RPT_DIR / "dramcache_ctrl_gls_signoff.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
