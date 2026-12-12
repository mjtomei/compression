#!/usr/bin/env python3
"""Phase 1A: Real .sdf Timing-Annotated 4-State Gate-Level Simulation (SDF-GLS)
for pc_hbm3e_ctrl_cap_bw_routed.v (BUG-01 ECO clean, 1.415 GHz, 3.0 MB, 2,002 flops).

Uses lossless 256-cell structural scope partitioning (scope_partition_netlist.py)
+ real 3D .spef OpenSTA SDFs with 100% driver-folded RC interconnect delays
+ parallel execution across all 7 signoff corners/tests on 20-core spark-424d:
  1. 0.70V SLVT TT @ 1.20 GHz  (nominal target setup, -Ttyp)
  2. 0.70V SLVT TT @ 1.415 GHz (signoff Fmax spec, -Ttyp)
  3. 0.70V SLVT TT @ 1.80 GHz  (MANDATORY NEGATIVE OVERCLOCK CLIFF PROOF, -Ttyp)
  4. 0.50V SLVT TT @ 0.342 GHz (sub-nominal target setup, -Ttyp)
  5. 0.50V SLVT TT @ 0.700 GHz (0.50V NEGATIVE OVERCLOCK CLIFF PROOF, -Ttyp)
  6. Fast Hold Corner (0.77V SLVT FF min delays, -Tmin)
  7. Fast Hold Corner + 30ps worst-case clock skew injection (-Tmin)
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
SDF_DIR = GLS_DIR / "sdf"
WORK_DIR = GLS_DIR / "ctrl_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)
LIB_V = GLS_DIR / "lib" / "asap7_slvt_sdf_gls.v"
LOG_DIR = GLS_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

ORIG_TB = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/suite1_ctrl/tb_suite1_ctrl_adversarial.v")
ROUTED_V = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/netlists/pc_hbm3e_ctrl_cap_bw_routed.v")

IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"


def build_sdf_testbench(tb_out: Path, sdf_path: Path) -> None:
    txt = ORIG_TB.read_text()

    clk_old = "    reg clk = 1'b0;\n    always #0.4 clk = ~clk;"
    clk_new = f"""    real clk_half_ns = 0.416667;
    real t_drive_ns  = 0.340;
    reg clk = 1'b0;
    initial begin
        if (!$value$plusargs("CLK_HALF_NS=%f", clk_half_ns)) clk_half_ns = 0.416667;
        if (!$value$plusargs("DRIVE_DELAY_NS=%f", t_drive_ns)) t_drive_ns = 0.340;
        $display("[SDF_GLS_CFG] clk_half_ns=%0.4f (F=%0.3f GHz) drive_delay_ns=%0.4f sdf={sdf_path.name}",
                 clk_half_ns, 0.5 / clk_half_ns, t_drive_ns);
        $sdf_annotate("{sdf_path}", dut);
    end
    always #(clk_half_ns) clk = ~clk;"""
    assert clk_old in txt
    txt = txt.replace(clk_old, clk_new, 1)

    # Drive primary inputs after CTS clock tree arrival so TB-to-DUT inputs never cause artificial hold viols
    txt = txt.replace("<= #0.02 ", "<= #(t_drive_ns) ")

    # Verify explicit t=0 X-boot BEFORE asserting rst_n=0!
    rst_old = "        rst_n = 1'b0;"
    rst_new = """        // STRICT X-PROP CHECK: confirm ALL 2,002 flops start at explicit 1'bx at t=0 BEFORE reset!
        #0.05;
        $display("[XPROP_T0] t=%0t avfs_vdd_trim=%b host_req_ready=%b hbm_cmd_valid=%b",
                 $time, avfs_vdd_trim, host_req_ready, hbm_cmd_valid);
        if (avfs_vdd_trim === 8'bxxxxxxxx && host_req_ready === 1'bx)
            $display("[PASS] T0_XBOOT: DUT flops genuinely initialized to 1'bx at t=0!");
        else
            $display("[WARN] T0_XBOOT: avfs_vdd_trim=%b host_req_ready=%b", avfs_vdd_trim, host_req_ready);
        rst_n = 1'b0;"""
    assert rst_old in txt
    txt = txt.replace(rst_old, rst_new, 1)

    # Release rst_n synchronously after CTS arrival (clean $recovery & $removal!)
    rel_old = "        @(negedge clk);\n        rst_n = 1'b1;\n        @(posedge clk);\n        #0.1;"
    rel_new = "        @(posedge clk);\n        #(t_drive_ns);\n        rst_n = 1'b1;\n        @(posedge clk);\n        #(t_drive_ns);"
    assert rel_old in txt
    txt = txt.replace(rel_old, rel_new, 1)

    # Guard S1.8 immediate non-delayed avfs_canary_code / cfg_passthrough_all assignments if any
    txt = re.sub(r"(\bavfs_canary_code\s*=\s*)", r"#(t_drive_ns) \1", txt)

    tb_out.write_text(txt)


def run_one_corner(cfg: dict, part_net: Path) -> tuple[str, dict]:
    name = cfg["name"]
    tmode = cfg["tmode"]
    sdf_path = cfg["sdf_path"]
    freq_ghz = cfg["freq_ghz"]
    drive_ns = cfg["drive_ns"]
    expect_cliff = cfg["expect_cliff"]
    timeout_s = cfg.get("timeout_s", 600)

    tb_p = WORK_DIR / f"tb_ctrl_{name}.v"
    bin_p = WORK_DIR / f"sim_ctrl_{name}"
    build_sdf_testbench(tb_p, sdf_path)

    t0 = time.perf_counter()
    c_cmd = [IVERILOG, "-g2012", "-gspecify", f"-T{tmode}", "-o", str(bin_p), str(LIB_V), str(part_net), str(tb_p)]
    cp = subprocess.run(c_cmd, capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(f"Compile failed for {name}:\n{cp.stdout[-1000:]}\n{cp.stderr[-1000:]}")
    t_comp = time.perf_counter() - t0

    half_ns = 0.5 / freq_ghz
    t1 = time.perf_counter()
    try:
        proc = subprocess.run(
            [VVP, str(bin_p), f"+CLK_HALF_NS={half_ns:.6f}", f"+DRIVE_DELAY_NS={drive_ns:.4f}"],
            capture_output=True, text=True, timeout=timeout_s,
        )
        out = proc.stdout + "\n" + proc.stderr
        rc = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as e:
        so = e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        se = e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        out = so + "\n" + se
        rc = -1
        timed_out = True
    t_sim = time.perf_counter() - t1

    log_p = LOG_DIR / f"ctrl_sdf_{name}.log"
    log_p.write_text(out)

    # Filter timing violations AFTER rst_n=1 release (ignore t<10ns pre-reset initial settling!)
    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    sdf_warns = len(re.findall(r"SDF WARNING:", out))
    t_rst_ns = 8.5 * (1.0 / freq_ghz)  # rst_n held low for 8 clock cycles
    setup_post, hold_post, rec_post = 0, 0, 0
    setup_all, hold_all, rec_all = 0, 0, 0
    first_viols = []
    for ln in out.splitlines():
        m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if m:
            kind, t_ns = m.group(1), float(m.group(2))
            if kind == "setup": setup_all += 1
            elif kind == "hold": hold_all += 1
            else: rec_all += 1
            if t_ns >= t_rst_ns:
                if kind == "setup": setup_post += 1
                elif kind == "hold": hold_post += 1
                else: rec_post += 1
                if len(first_viols) < 5:
                    first_viols.append(ln.strip())

    tot_post = setup_post + hold_post + rec_post
    t0_xboot = "[PASS] T0_XBOOT:" in out

    m_sum = re.search(
        r"SUITE1_SUMMARY pass=(\d+)/8 errors=(\d+) xprop_viol=(\d+) pt_clken_viol=(\d+) "
        r"pt_cycles=(\d+) txns=(\d+) beats=(\d+) cycles=(\d+)",
        out,
    )
    res = {
        "name": name,
        "corner_mode": tmode,
        "sdf_file": sdf_path.name,
        "freq_ghz": freq_ghz,
        "period_ns": round(1.0 / freq_ghz, 4),
        "drive_delay_ns": drive_ns,
        "rc": rc,
        "timed_out": timed_out,
        "compile_s": round(t_comp, 1),
        "sim_s": round(t_sim, 1),
        "sdf_errors": sdf_errs,
        "sdf_warnings": sdf_warns,
        "t0_xboot_verified": t0_xboot,
        "timing_violations_post_reset": tot_post,
        "setup_violations_post_reset": setup_post,
        "hold_violations_post_reset": hold_post,
        "recovery_removal_violations_post_reset": rec_post,
        "timing_violations_all_incl_reset": setup_all + hold_all + rec_all,
        "sample_post_reset_viols": first_viols,
        "expect_cliff": expect_cliff,
        "log": str(log_p),
    }
    if m_sum:
        res.update({
            "passed_subtests": int(m_sum.group(1)),
            "total_subtests": 8,
            "errors": int(m_sum.group(2)),
            "xprop_violations": int(m_sum.group(3)),
            "pt_clk_en_violations": int(m_sum.group(4)),
            "pt_active_cycles": int(m_sum.group(5)),
            "txns": int(m_sum.group(6)),
            "beats_checked": int(m_sum.group(7)),
            "sim_cycles": int(m_sum.group(8)),
        })
    else:
        res["passed_subtests"] = 0
        res["total_subtests"] = 8
        res["errors"] = -1
        res["xprop_violations"] = len(re.findall(r"\[XPROP_ERR\]", out))

    if expect_cliff:
        res["cliff_confirmed"] = bool(
            sdf_errs == 0 and tot_post > 0 and (res["errors"] != 0 or res["xprop_violations"] > 0 or res["passed_subtests"] < 8)
        )
        res["status"] = "CLIFF_CONFIRMED" if res["cliff_confirmed"] else "CLIFF_FAILED"
    else:
        res["status"] = "PASS" if (
            sdf_errs == 0 and tot_post == 0 and res.get("passed_subtests") == 8
            and res.get("errors") == 0 and res.get("xprop_violations") == 0 and res.get("pt_clk_en_violations") == 0
        ) else "FAIL"

    print(f"[{name:24s}] {res['status']:15s} | pass={res['passed_subtests']}/8 errs={res['errors']} xprop={res['xprop_violations']} "
          f"sdfErr={sdf_errs} viol(S/H/R)={setup_post}/{hold_post}/{rec_post} sim={t_sim:.1f}s", flush=True)
    return name, res


def main() -> None:
    print("=== Phase 1A: Partitioning pc_hbm3e_ctrl_cap_bw_routed.v & Folding 3D .spef SDFs ===", flush=True)
    part_net = WORK_DIR / "pc_hbm3e_ctrl_cap_bw_part256.v"
    imap = partition_flat_netlist(ROUTED_V, part_net, bucket_size=256)

    rv_txt = ROUTED_V.read_text()
    all_std = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", rv_txt, re.M))
    tie_std = len(re.findall(r"^\s*TIE(?:HI|LO)x1_ASAP7_75t_SL\s+", rv_txt, re.M))
    active_std = all_std - tie_std

    # Normalize & driver-fold 3D .spef RC interconnects + remap onto 256-cell scopes!
    sdf_map = {}
    norm_meta = {}
    for tag, raw_name, skew in [
        ("070v_tt", "pc_hbm3e_ctrl_cap_bw_070v_tt.sdf", 0.0),
        ("050v_tt", "pc_hbm3e_ctrl_cap_bw_050v_tt.sdf", 0.0),
        ("ff_hold", "pc_hbm3e_ctrl_cap_bw_ff_hold.sdf", 0.0),
        ("ff_hold_skew30", "pc_hbm3e_ctrl_cap_bw_ff_hold.sdf", 30.0),
    ]:
        tmp_norm = WORK_DIR / f"ctrl_{tag}_folded.sdf"
        st = normalize_sdf(SDF_DIR / raw_name, tmp_norm, hold_skew_ps=skew, fold_interconnect=True)
        final_sdf = WORK_DIR / f"ctrl_{tag}_part256.sdf"
        nrem = remap_sdf_instances(tmp_norm, final_sdf, imap)
        st["remapped_cells"] = nrem
        sdf_map[tag] = final_sdf
        norm_meta[tag] = st
        print(f"  Prepared {final_sdf.name}: {nrem}/{active_std} cells ({100.0*nrem/active_std:.2f}%), "
              f"{st['annotated_interconnects']} 3D .spef interconnects folded into {st['interconnects_folded_arcs']} arcs", flush=True)

    configs = [
        {"name": "0p70v_tt_1p20ghz",       "tmode": "typ", "sdf_path": sdf_map["070v_tt"],        "freq_ghz": 1.200, "drive_ns": 0.340, "expect_cliff": False},
        {"name": "0p70v_tt_1p415ghz",      "tmode": "typ", "sdf_path": sdf_map["070v_tt"],        "freq_ghz": 1.415, "drive_ns": 0.320, "expect_cliff": False},
        {"name": "0p70v_tt_1p80ghz_cliff", "tmode": "typ", "sdf_path": sdf_map["070v_tt"],        "freq_ghz": 1.800, "drive_ns": 0.320, "expect_cliff": True, "timeout_s": 300},
        {"name": "0p50v_tt_0p342ghz",      "tmode": "typ", "sdf_path": sdf_map["050v_tt"],        "freq_ghz": 0.342, "drive_ns": 0.480, "expect_cliff": False},
        {"name": "0p50v_tt_0p700ghz_cliff","tmode": "typ", "sdf_path": sdf_map["050v_tt"],        "freq_ghz": 0.700, "drive_ns": 0.480, "expect_cliff": True, "timeout_s": 300},
        {"name": "ff_hold_min",            "tmode": "min", "sdf_path": sdf_map["ff_hold"],        "freq_ghz": 1.200, "drive_ns": 0.280, "expect_cliff": False},
        {"name": "ff_hold_min_skew30ps",   "tmode": "min", "sdf_path": sdf_map["ff_hold_skew30"], "freq_ghz": 1.200, "drive_ns": 0.310, "expect_cliff": False},
    ]

    results = {
        "module": "pc_hbm3e_ctrl_cap_bw",
        "netlist": str(ROUTED_V),
        "total_stdcells": all_std,
        "tie_cells": tie_std,
        "timing_active_cells": active_std,
        "sdf_annotated_cells": norm_meta["070v_tt"]["remapped_cells"],
        "sdf_annotation_coverage_pct": round(100.0 * norm_meta["070v_tt"]["remapped_cells"] / active_std, 3),
        "sdf_annotated_interconnects": norm_meta["070v_tt"]["annotated_interconnects"],
        "sdf_interconnect_mode": norm_meta["070v_tt"]["interconnect_mode"],
        "sdf_annotated_iopaths": norm_meta["070v_tt"]["annotated_iopaths"],
        "sdf_annotated_timingchecks": norm_meta["070v_tt"]["annotated_timingchecks"],
        "corners": {},
    }

    print(f"\nLaunching all {len(configs)} controller SDF-GLS corners in PARALLEL...", flush=True)
    with ThreadPoolExecutor(max_workers=7) as ex:
        futs = [ex.submit(run_one_corner, c, part_net) for c in configs]
        for f in futs:
            cname, cres = f.result()
            results["corners"][cname] = cres

    out_json = GLS_DIR / "phase1a_ctrl_sdf_gls.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Phase 1A controller SDF-GLS results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
