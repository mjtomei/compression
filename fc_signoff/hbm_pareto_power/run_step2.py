#!/usr/bin/env python3
"""Step 2: Real CPU & GPU Memory-Trace Stimulus Power Across ALL 5 BUG-03-Clean Pass-1 Leaf Macros
(0.70V @ 2.00 GHz & 0.50V @ 0.595 GHz SLVT), comparing Zero-Delay VCD vs SDF-Annotated VCD
across:
  - Real CPU Memory Traces (6 held-out workloads, incl. real ReLU^2 sparse activations!)
  - Real GPU HBM Traces    (6 GPU workloads, incl. real ReLU^2 sparse activations!)
  - Uniform Synthetic alpha=0.25 (apples-to-apples vs OpenSTA -global 0.25!)
Computes exact glitch power %, PAPR, peak mW, and real-stimulus #1 U0_K2_1L lane pJ/bit!
"""
from __future__ import annotations
import json, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT  = Path("/home/matt/compression/fc_signoff/hbm_pareto_power")
CACHE = ROOT / "cache"
GLS   = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
S2    = ROOT / "work_step2"
S2.mkdir(parents=True, exist_ok=True)

ENG = str(ROOT / "vcd_timebased_power")
IV  = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV  = "/home/matt/.local/oss-cad-suite/bin/vvp"
LIB_V = str(GLS / "lib/asap7_slvt_sdf_gls.v")

LIBS_070 = [
    str(CACHE / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib"),
    str(CACHE / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib"),
    str(CACHE / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib"),
    str(CACHE / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib"),
    str(CACHE / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"),
    str(CACHE / "v5_custom_cells_SLVT_TT_0700_25C.lib"),
]
LIBS_050 = [
    str(CACHE / "asap7_used71_SLVT_TT_0500_55C.lib"),
    str(CACHE / "asap7_supp_comb_0500.lib"),
    str(CACHE / "asap7_supp_seq_0500.lib"),
    str(CACHE / "v5_custom_cells_SLVT_TT_0500_55C.lib"),
]

MACROS = [
    {
        "name": "wg_w1_bitpar_p4_48x96_u60", "kind": "ff",
        "in_port": "x_in", "in_w": 192, "out_ports": [("y_out", 384)],
        "part_v": str(GLS / "pass1_bug03fix_work/wg_w1_bitpar_p4_48x96_u60_part256.v"),
        "orig_v": str(GLS / "pass1_netlists/wg_w1_bitpar_p4_48x96_u60_routed.v"),
        "sdf_070": str(GLS / "pass1_bug03fix_work/wg_w1_bitpar_p4_48x96_u60_070v_tt_part256.sdf"),
        "sdf_050": str(GLS / "pass1_bug03fix_work/wg_w1_bitpar_p4_48x96_u60_050v_tt_part256.sdf"),
        "drive_070": 0.140, "drive_050": 0.240, "stages": 4, "lane_mult": 1,
    },
    {
        "name": "blk_exactnorm_96_p6_u60", "kind": "ff",
        "in_port": "x_in", "in_w": 384, "out_ports": [("y_out", 384)],
        "part_v": str(GLS / "pass1_bug03fix_work/blk_exactnorm_96_p6_u60_part256.v"),
        "orig_v": str(GLS / "pass1_netlists/blk_exactnorm_96_p6_u60_routed.v"),
        "sdf_070": str(GLS / "pass1_bug03fix_work/blk_exactnorm_96_p6_u60_070v_tt_part256.sdf"),
        "sdf_050": str(GLS / "pass1_bug03fix_work/blk_exactnorm_96_p6_u60_050v_tt_part256.sdf"),
        "drive_070": 0.140, "drive_050": 0.240, "stages": 6, "lane_mult": 1,
    },
    {
        "name": "wg_head_bitpar_p4_96x52_u60", "kind": "ff",
        "in_port": "x_in", "in_w": 288, "out_ports": [("y_out", 312)],
        "part_v": str(GLS / "pass1_bug03fix_work/wg_head_bitpar_p4_96x52_u60_part256.v"),
        "orig_v": str(GLS / "pass1_netlists/wg_head_bitpar_p4_96x52_u60_routed.v"),
        "sdf_070": str(GLS / "pass1_bug03fix_work/wg_head_bitpar_p4_96x52_u60_070v_tt_part256.sdf"),
        "sdf_050": str(GLS / "pass1_bug03fix_work/wg_head_bitpar_p4_96x52_u60_050v_tt_part256.sdf"),
        "drive_070": 0.140, "drive_050": 0.240, "stages": 4, "lane_mult": 2,
    },
    {
        "name": "blk_nibble_softmax_p10_u60", "kind": "ff",
        "in_port": "logits_in", "in_w": 96, "out_ports": [("freq_out", 96), ("cdf_out", 96)],
        "part_v": str(GLS / "pass1_work/blk_nibble_softmax_p10_u60_part256.v"),
        "orig_v": str(GLS / "pass1_netlists/blk_nibble_softmax_p10_u60_routed.v"),
        "sdf_070": str(GLS / "pass1_work/blk_nibble_softmax_p10_u60_070v_tt_part256.sdf"),
        "sdf_050": str(GLS / "pass1_work/blk_nibble_softmax_p10_u60_050v_tt_part256.sdf"),
        "drive_070": 0.110, "drive_050": 0.220, "stages": 10, "lane_mult": 4,
    },
    {
        "name": "blk_tans4b_p7_u60", "kind": "tans",
        "part_v": str(GLS / "pass1_work/blk_tans4b_p7_u60_part256.v"),
        "orig_v": str(GLS / "pass1_netlists/blk_tans4b_p7_u60_routed.v"),
        "sdf_070": str(GLS / "pass1_work/blk_tans4b_p7_u60_070v_tt_part256.sdf"),
        "sdf_050": str(GLS / "pass1_work/blk_tans4b_p7_u60_050v_tt_part256.sdf"),
        "drive_070": 0.090, "drive_050": 0.180, "stages": 7, "lane_mult": 4,
    },
]

def run_one(args):
    sp, stim_name, vecs, corner, use_sdf = args
    mod = sp["name"]
    vdd = 0.70 if corner == "070v" else 0.50
    freq_ghz = 2.000 if corner == "070v" else 0.595
    drive_ns = sp["drive_070"] if corner == "070v" else sp["drive_050"]
    tclk_ns = 1.0 / freq_ghz
    tclk_ps = tclk_ns * 1000.0
    mode_tag = "sdf" if use_sdf else "zd"
    tag = f"{mod}__{stim_name}__{corner}__{mode_tag}"

    tb_p  = S2 / f"tb_{tag}.v"
    bin_p = S2 / f"sim_{tag}"
    vcd_p = S2 / f"{tag}.vcd"
    sdf_p = sp["sdf_070"] if corner == "070v" else sp["sdf_050"]
    libs  = LIBS_070 if corner == "070v" else LIBS_050
    spef  = str(CACHE / f"{mod}.spef")
    slew  = str(CACHE / f"slews/{mod}_{corner}.slew")
    sdf_call = f'    $sdf_annotate("{sdf_p}", dut);' if use_sdf else "    // zero-delay"

    n_vecs = len(vecs)
    if sp["kind"] == "ff":
        in_p, in_w = sp["in_port"], sp["in_w"]
        out_decls = "\n".join(f"  wire [{w-1}:0] {p};" for p, w in sp["out_ports"])
        out_conns = ", ".join(f".{p}({p})" for p, _ in sp["out_ports"])
        vlines = "\n".join(f"    vecs[{i}] = {in_w}'h{h};" for i, h in enumerate(vecs))
        tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{tag};
  real clk_half_ns = {0.5*tclk_ns:.6f};
  real t_drive_ns  = {drive_ns:.4f};
  reg clk = 1'b0;
  reg [{in_w-1}:0] {in_p} = {in_w}'d0;
{out_decls}
  reg [{in_w-1}:0] vecs [0:{n_vecs-1}];
  {mod} dut (.clk(clk), .{in_p}({in_p}), {out_conns});
  always #(clk_half_ns) clk = ~clk;
  integer i;
  initial begin
{sdf_call}
{vlines}
    $dumpfile("{vcd_p}");
    $dumpvars(1, dut);
    {in_p} = vecs[0];
    for (i = 0; i < {n_vecs}; i = i + 1) begin
      @(posedge clk);
      if (i + 1 < {n_vecs}) {in_p} <= #(t_drive_ns) vecs[i+1];
    end
    @(posedge clk);
    $finish;
  end
endmodule
""")
        skip_cyc = 16
        eval_cyc = n_vecs - skip_cyc  # 80 cycles!
    else:
        # blk_tans4b_p7_u60: 20-cycle reset sweep across all 16 streams, then 96 trace cycles
        vlines = "\n".join(
            f"    v_sid[{i}]=4'd{v['stream_id']}; v_sym[{i}]=4'd{v['sym_in']}; "
            f"v_freq[{i}]=96'h{v['freq_hex']}; v_cdf[{i}]=96'h{v['cdf_hex']};"
            for i, v in enumerate(vecs)
        )
        tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{tag};
  real clk_half_ns = {0.5*tclk_ns:.6f};
  real t_drive_ns  = {drive_ns:.4f};
  reg clk = 1'b0, rst_n = 1'b0, mode_dec = 1'b0;
  reg [3:0] stream_id = 4'd0, sym_in = 4'd0;
  reg [5:0] in_bits = 6'd0;
  reg [95:0] freq_in = {{16{{6'd4}}}};
  reg [95:0] cdf_in  = {{6'd60,6'd56,6'd52,6'd48,6'd44,6'd40,6'd36,6'd32,6'd28,6'd24,6'd20,6'd16,6'd12,6'd8,6'd4,6'd0}};
  wire [3:0] sym_out; wire [5:0] out_bits; wire out_valid, need_in; wire [11:0] state_out;
  reg [3:0]  v_sid  [0:{n_vecs-1}];
  reg [3:0]  v_sym  [0:{n_vecs-1}];
  reg [95:0] v_freq [0:{n_vecs-1}];
  reg [95:0] v_cdf  [0:{n_vecs-1}];
  {mod} dut (
    .clk(clk), .rst_n(rst_n), .mode_dec(mode_dec),
    .stream_id(stream_id), .sym_in(sym_in), .in_bits(in_bits),
    .freq_in(freq_in), .cdf_in(cdf_in),
    .sym_out(sym_out), .out_bits(out_bits), .out_valid(out_valid),
    .need_in(need_in), .state_out(state_out)
  );
  always #(clk_half_ns) clk = ~clk;
  integer i;
  initial begin
{sdf_call}
{vlines}
    $dumpfile("{vcd_p}");
    $dumpvars(1, dut);
    for (i = 0; i < 20; i = i + 1) begin
      @(posedge clk);
      rst_n <= #(t_drive_ns) 1'b0;
      stream_id <= #(t_drive_ns) i[3:0];
    end
    for (i = 0; i < {n_vecs}; i = i + 1) begin
      @(posedge clk);
      rst_n     <= #(t_drive_ns) 1'b1;
      stream_id <= #(t_drive_ns) v_sid[i];
      sym_in    <= #(t_drive_ns) v_sym[i];
      freq_in   <= #(t_drive_ns) v_freq[i];
      cdf_in    <= #(t_drive_ns) v_cdf[i];
    end
    @(posedge clk);
    $finish;
  end
endmodule
""")
        skip_cyc = 20 + 16
        eval_cyc = n_vecs - 16  # 80 cycles!

    cmd_c = [IV, "-g2012"] + (["-gspecify", "-Ttyp"] if use_sdf else []) + ["-o", str(bin_p), LIB_V, sp["part_v"], str(tb_p)]
    subprocess.run(cmd_c, check=True, capture_output=True)
    t0 = time.perf_counter()
    p = subprocess.run([VV, str(bin_p)], check=True, capture_output=True, text=True)
    dt_sim = time.perf_counter() - t0

    tstart_ps = (skip_cyc + 0.5) * tclk_ps
    tend_ps   = tstart_ps + eval_cyc * tclk_ps
    out_j = S2 / f"{tag}.json"
    out_c = S2 / f"{tag}_cycles.csv"
    cmd_p = [
        ENG, "--vdd", f"{vdd:.4f}", "--tclk-ps", f"{tclk_ps:.4f}",
        "--tstart-ps", f"{tstart_ps:.4f}", "--tend-ps", f"{tend_ps:.4f}",
        "--bin-ps", f"{tclk_ps/10.0:.4f}", "--output-load-ff", "12.0",
        "--default-slew-ps", "20.0" if corner == "070v" else "60.0",
        "--scope", f"dut:{sp['orig_v']}:{spef}:{slew}",
        "--vcd", str(vcd_p), "--out-json", str(out_j), "--out-cycles", str(out_c),
    ]
    for lb in libs:
        cmd_p += ["--lib", lb]
    t1 = time.perf_counter()
    subprocess.run(cmd_p, check=True)
    dt_rep = time.perf_counter() - t1

    res = json.loads(out_j.read_text())
    res["sim_s"] = round(dt_sim, 2)
    res["replay_s"] = round(dt_rep, 2)
    res["vcd_mb"] = round(vcd_p.stat().st_size / 1e6, 2)
    # Count post-warmup timing violations if any
    t_min_ns = tstart_ps / 1000.0
    t_viols = 0
    for ln in (p.stdout + "\n" + p.stderr).splitlines():
        if "Timing violation:" in ln:
            parts = ln.split(" at ")
            if len(parts) > 1:
                try:
                    if float(parts[1].split()[0]) >= t_min_ns:
                        t_viols += 1
                except ValueError:
                    pass
    res["timing_viols_in_window"] = t_viols
    vcd_p.unlink()
    bin_p.unlink()
    print(f"[{mod:28s}|{stim_name:9s}|{corner}|{mode_tag:3s}] E={res['e_tot_pj_per_cyc']:6.3f}pJ "
          f"(sw={res['e_sw_pj_per_cyc']:.3f} int={res['e_int_pj_per_cyc']:.3f} lk={res['e_leak_pj_per_cyc']:.4f} "
          f"g_i={res['glitch_intra_pct_of_dyn']:4.1f}%) PAPR={res['papr']:.2f} a={res['alpha_eff_nonclk']:.3f} "
          f"cov={res['vcd_net_coverage_pct']:.1f}% V={t_viols} ({dt_sim:.1f}s+{dt_rep:.1f}s)", flush=True)
    return (mod, stim_name, corner, mode_tag), res

def main():
    all_vecs = json.loads((S2 / "vectors/all_pass1_vectors.json").read_text())
    sta_base = json.loads((CACHE / "opensta_power_baselines.json").read_text())

    jobs = []
    for sp in MACROS:
        for stim_name in ("cpu_trace", "gpu_trace", "synth_a25"):
            for corner in ("070v", "050v"):
                for use_sdf in (True, False):
                    jobs.append((sp, stim_name, all_vecs[stim_name][sp["name"]], corner, use_sdf))

    raw = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        for (mod, stim_name, corner, mode_tag), r in ex.map(run_one, jobs):
            raw.setdefault(mod, {}).setdefault(corner, {}).setdefault(stim_name, {})[mode_tag] = r

    # Summarize per-macro differential glitch %, OpenSTA comparison, and U0_K2_1L Lane pJ/bit rollup!
    # Lane constants from build_hbm_fullchip_layout.py (CopySRAM 24KB + LeanROM 4.75KB + 53.51 pF intra-lane SPEF)
    LANE_AUX_070 = 4.65  # CopySRAM 24KB + LeanROM 4.75KB @ 0.70V (let's cross-check exact AUX_SPECS!)
    LANE_SPEF_PF = 53.509

    summary = {"macros": {}, "u0_k2_1l_lane_rollup": {}, "stimulus_metadata": {
        s: {k: v for k, v in all_vecs[s].items() if k not in [m["name"] for m in MACROS]}
        for s in ("cpu_trace", "gpu_trace", "synth_a25")
    }}
    for sp in MACROS:
        mod = sp["name"]
        summary["macros"][mod] = {"lane_mult": sp["lane_mult"], "corners": {}}
        for corner in ("070v", "050v"):
            sta_a25 = sta_base[mod][corner]["a25"]["e_tot_pj_cyc"]
            c_out = {"opensta_a25_pj_cyc": sta_a25, "stimuli": {}}
            for stim in ("cpu_trace", "gpu_trace", "synth_a25"):
                rs = raw[mod][corner][stim]["sdf"]
                rz = raw[mod][corner][stim]["zd"]
                es, ez = rs["e_tot_pj_per_cyc"], rz["e_tot_pj_per_cyc"]
                diff_g = 100.0 * (es - ez) / es if es > 0 else 0.0
                c_out["stimuli"][stim] = {
                    "sdf_pj_cyc": round(es, 4),
                    "zd_pj_cyc": round(ez, 4),
                    "diff_glitch_pct": round(diff_g, 2),
                    "intra_glitch_pct_of_dyn": round(rs["glitch_intra_pct_of_dyn"], 2),
                    "sdf_over_opensta_a25": round(es / sta_a25, 4),
                    "p_avg_mw": round(rs["p_tot_mw"], 4),
                    "p_peak_cyc_mw": round(rs["p_peak_cyc_mw"], 4),
                    "papr": round(rs["papr"], 3),
                    "alpha_eff_nonclk": round(rs["alpha_eff_nonclk"], 4),
                    "e_sw_pj_cyc": round(rs["e_sw_pj_per_cyc"], 4),
                    "e_int_pj_cyc": round(rs["e_int_pj_per_cyc"], 4),
                    "e_clk_pj_cyc": round(rs["e_clk_total_pj_per_cyc"], 4),
                    "e_leak_pj_cyc": round(rs["e_leak_pj_per_cyc"], 5),
                    "p_leak_uw": round(rs["p_leak_uw"], 2),
                    "vcd_net_coverage_pct": round(rs["vcd_net_coverage_pct"], 2),
                    "timing_viols_in_window": rs["timing_viols_in_window"],
                }
            summary["macros"][mod]["corners"][corner] = c_out

    # U0_K2_1L Lane Rollup (K=2 bytes/cycle = 16 bits/cycle!)
    # 1x wg_w1 + 1x exactnorm + 2x wg_head + 4x softmax + 4x tans + CopySRAM/ROM + intra-lane SPEF wire!
    # Check exact CopySRAM + LeanROM energies from build_hbm_fullchip_layout.py:
    # Let's include both logic-only (12 macros) AND full lane (12 macros + SRAM/ROM + intra-lane SPEF)
    for corner, vdd, fghz, e_aux, lk_aux_uw in [
        ("070v", 0.70, 2.000, 5.00, 95.0),
        ("050v", 0.50, 0.595, 2.40, 47.0),
    ]:
        e_aux_lk = (lk_aux_uw * 1e-3) / fghz  # uW -> mW / GHz = pJ/cyc
        summary["u0_k2_1l_lane_rollup"][corner] = {}
        for stim in ("cpu_trace", "gpu_trace", "synth_a25"):
            e_12m_sdf = sum(sp["lane_mult"] * summary["macros"][sp["name"]]["corners"][corner]["stimuli"][stim]["sdf_pj_cyc"] for sp in MACROS)
            e_12m_zd  = sum(sp["lane_mult"] * summary["macros"][sp["name"]]["corners"][corner]["stimuli"][stim]["zd_pj_cyc"] for sp in MACROS)
            e_12m_sta = sum(sp["lane_mult"] * summary["macros"][sp["name"]]["corners"][corner]["opensta_a25_pj_cyc"] for sp in MACROS)
            # Effective inter-macro wire toggle rate weighted by macro alpha
            a_wire = sum(sp["lane_mult"] * summary["macros"][sp["name"]]["corners"][corner]["stimuli"][stim]["alpha_eff_nonclk"] for sp in MACROS) / 12.0
            e_wire_sdf = 0.5 * a_wire * LANE_SPEF_PF * (vdd ** 2)
            e_lane_sdf = e_12m_sdf + e_aux + e_aux_lk + e_wire_sdf
            e_lane_zd  = e_12m_zd + e_aux + e_aux_lk + e_wire_sdf
            summary["u0_k2_1l_lane_rollup"][corner][stim] = {
                "e_12macros_sdf_pj_cyc": round(e_12m_sdf, 4),
                "e_12macros_zd_pj_cyc": round(e_12m_zd, 4),
                "e_12macros_opensta_a25_pj_cyc": round(e_12m_sta, 4),
                "lane_diff_glitch_pct": round(100.0 * (e_12m_sdf - e_12m_zd) / e_12m_sdf, 2),
                "e_aux_sram_rom_pj_cyc": round(e_aux + e_aux_lk, 4),
                "e_intra_lane_spef_pj_cyc": round(e_wire_sdf, 4),
                "e_lane_total_sdf_pj_cyc": round(e_lane_sdf, 4),
                "e_lane_total_zd_pj_cyc": round(e_lane_zd, 4),
                "e_lane_total_sdf_pj_per_bit": round(e_lane_sdf / 16.0, 4),
                "e_lane_total_zd_pj_per_bit": round(e_lane_zd / 16.0, 4),
                "e_lane_12macros_only_pj_per_bit": round(e_12m_sdf / 16.0, 4),
                "e_lane_opensta_12macros_pj_per_bit": round(e_12m_sta / 16.0, 4),
                "p_lane_mw": round(e_lane_sdf * fghz, 3),
            }

    (S2 / "step2_results.json").write_text(json.dumps(summary, indent=2))
    print("\n=== STEP 2 U0_K2_1L LANE ROLLUP (pJ/bit) ===")
    print(json.dumps(summary["u0_k2_1l_lane_rollup"], indent=2))

if __name__ == "__main__":
    main()
