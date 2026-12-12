#!/usr/bin/env python3
"""All-37-App (21 CPU + 16 GPU) Real 3D-.spef SDF-VCD Replay Runner on BUG-17-Clean pc_hbm3e_ctrl_rev2!

Reuses the pre-compiled, clk_sram-aligned, BUG-17-clean 164,934-cell Stage-2 Rev-2 SDF-GLS binaries
(sim_s2r2_0p70v_tt_nominal @ 0.580 GHz & sim_s2r2_0p50v_tt_basedie @ 0.275 GHz, 645 per-bucket SDFs,
5x Compact-v2 *_8t SRAMs + blk_avfs_canary_500, IDENTICAL tb_rev2_stage2_replay.dut hierarchy!)
to replay all 37 peak-active app traces (0% windows-wsl load, 100% local spark-424d) and emit
quiescent, atomically renamed SDF-VCDs into:
  /home/matt/compression/results/rev2_stage2_all37/vcd_ctrl/<app>_sdf_{0p70v_tt_nominal,0p50v_tt_basedie}.vcd
with strict verification: 0 SDF errs, 0/0/0 ctrl/data/X mismatches, V=0/0/0 timing violations!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
S2_WK = GLS / "stage2_rev2_sdf_work"
OUT_ROOT = Path("/home/matt/compression/results/rev2_stage2_all37")
VCD_DIR = OUT_ROOT / "vcd_ctrl"
LOG_DIR = GLS / "all37_ctrl_vcd_logs"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

CORNERS = [
    {
        "name": "0p70v_tt_nominal",
        "bin": S2_WK / "sim_s2r2_0p70v_tt_nominal",
        "fq": 0.580,
        "sram_mtc": 0.1494,
        "sram_dbc": 0.1486,
        "sram_mbpf": 0.1071,
        "sram_buf": 0.1397,
    },
    {
        "name": "0p50v_tt_basedie",
        "bin": S2_WK / "sim_s2r2_0p50v_tt_basedie",
        "fq": 0.275,
        "sram_mtc": 0.4648,
        "sram_dbc": 0.4624,
        "sram_mbpf": 0.3434,
        "sram_buf": 0.4384,
    },
]


def discover_traces(dirs: list[Path]) -> list[dict]:
    found: dict[str, dict] = {}
    for d in dirs:
        if not d.exists():
            continue
        rd = d.resolve()
        for mp in sorted(rd.rglob("*_meta.json")):
            m = json.loads(mp.read_text())
            stem = mp.name.removesuffix("_meta.json")
            stim = Path(m.get("stimulus_hex", mp.with_name(f"{stem}_stimulus.hex")))
            gold = Path(m.get("golden_hex", mp.with_name(f"{stem}_golden.hex")))
            if not stim.is_absolute():
                stim = mp.parent / stim
            if not gold.is_absolute():
                gold = mp.parent / gold
            if not (stim.exists() and gold.exists()):
                continue
            domain = m.get("domain") or ("gpu" if int(m.get("cfg_gpu_flat_mode", 0)) == 1 else "cpu")
            app_name = (
                m.get("app_name")
                or m.get("workload")
                or (m.get("cpu21_peak_metadata") or {}).get("workload")
                or (m.get("gpu16_power_meta") or {}).get("kernel_id")
                or (m.get("gpu16_peak_metadata") or {}).get("workload")
                or (m.get("gpu_peak_metadata") or {}).get("workload")
                or stem
            )
            found[app_name] = {
                "app": app_name,
                "stem": stem,
                "domain": domain,
                "stim": stim,
                "gold": gold,
                "cycles": int(m["cycles"]),
                "meta_path": str(mp),
            }
    return [found[k] for k in sorted(found.keys())]


def run_one(tr: dict, c: dict, vcd_dir: Path, skip_existing: bool) -> tuple[str, str, dict]:
    cn = c["name"]
    app = tr["app"]
    vcd_final = vcd_dir / f"{app}_sdf_{cn}.vcd"
    log_p = LOG_DIR / f"{app}_{cn}.log"

    if skip_existing and vcd_final.exists() and vcd_final.stat().st_size > 1_000_000 and log_p.exists():
        prev = log_p.read_text()
        if "REV2_STAGE2_REPLAY_PASS" in prev and "SDF ERROR:" not in prev:
            return app, cn, {
                "status": "PASS",
                "skipped_existing": True,
                "domain": tr["domain"],
                "freq_ghz": c["fq"],
                "cycles": tr["cycles"],
                "vcd_path": str(vcd_final),
                "vcd_mb": round(vcd_final.stat().st_size / (1024 * 1024), 2),
            }

    vcd_tmp = vcd_dir / f".{app}_sdf_{cn}.vcd.tmp"
    if vcd_tmp.exists():
        vcd_tmp.unlink()

    plus = [
        f"+STIM={tr['stim']}",
        f"+GOLD={tr['gold']}",
        f"+N_CYC={tr['cycles']}",
        f"+SRAM_MTC16_DELAY_NS={c['sram_mtc']:.4f}",
        f"+SRAM_DBC16_DELAY_NS={c['sram_dbc']:.4f}",
        f"+SRAM_MBPF_DELAY_NS={c['sram_mbpf']:.4f}",
        f"+SRAM_DELAY_NS={c['sram_buf']:.4f}",
        f"+VCD_OUT={vcd_tmp}",
    ]
    ts = time.perf_counter()
    p = subprocess.run([VV, str(c["bin"]), *plus], capture_output=True, text=True, timeout=1800)
    dt = time.perf_counter() - ts
    out = p.stdout + "\n" + p.stderr
    log_p.write_text(out)

    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_rst = 10.0 * (1.0 / c["fq"])
    sv = hv = rv = 0
    samps = []
    for ln in out.splitlines():
        m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if m and float(m.group(2)) >= t_rst:
            k = m.group(1)
            if k == "setup":
                sv += 1
            elif k == "hold":
                hv += 1
            else:
                rv += 1
            if len(samps) < 6:
                samps.append(ln.strip())
    mr = re.search(r"REV2_STAGE2_REPLAY cyc=(\d+) ctrl_mism=(\d+) data_mism=(\d+) x_mism=(\d+)", out)
    ctrl_m = int(mr.group(2)) if mr else -1
    data_m = int(mr.group(3)) if mr else -1
    x_m = int(mr.group(4)) if mr else -1
    pass_tag = "REV2_STAGE2_REPLAY_PASS" in out
    st = "PASS" if (sdf_errs == 0 and sv + hv + rv == 0 and pass_tag and ctrl_m == 0 and data_m == 0 and x_m == 0 and vcd_tmp.exists() and vcd_tmp.stat().st_size > 0) else "FAIL"

    if st == "PASS":
        os.replace(vcd_tmp, vcd_final)
    elif vcd_tmp.exists():
        # Keep failed tmp under log dir only for debug, never pollute quiescent vcd_dir
        vcd_tmp.unlink()

    vcd_mb = round(vcd_final.stat().st_size / (1024 * 1024), 2) if vcd_final.exists() else 0.0
    r = {
        "status": st,
        "domain": tr["domain"],
        "freq_ghz": c["fq"],
        "cycles": tr["cycles"],
        "sdf_errors": sdf_errs,
        "ctrl_mism": ctrl_m,
        "data_mism": data_m,
        "x_mism": x_m,
        "setup_viols": sv,
        "hold_viols": hv,
        "rec_viols": rv,
        "sample_viols": samps,
        "vcd_path": str(vcd_final) if st == "PASS" else "",
        "vcd_mb": vcd_mb,
        "sim_s": round(dt, 1),
    }
    print(f"  [{tr['domain']:3s}:{app:32s}:{cn:16s}] {st:4s} {ctrl_m}/{data_m}/{x_m} V={sv}/{hv}/{rv} vcd={vcd_mb:5.1f}MB ({dt:.1f}s)", flush=True)
    return app, cn, r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dirs", nargs="+", type=Path, default=[OUT_ROOT / "cpu", OUT_ROOT / "gpu"])
    ap.add_argument("--vcd-dir", type=Path, default=VCD_DIR)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    for c in CORNERS:
        assert c["bin"].exists(), f"Missing pre-compiled binary: {c['bin']}"
    args.vcd_dir.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    traces = discover_traces(args.trace_dirs)
    if args.only:
        traces = [t for t in traces if any(t["app"].startswith(p) or p in t["app"] for p in args.only)]
    print(f"=== ALL-37-APP Rev-2 Controller SDF-VCD Replay: {len(traces)} apps x 2 voltages = {len(traces)*2} VCDs (workers={args.workers}) ===", flush=True)
    if not traces:
        print("No traces found yet under:", [str(d) for d in args.trace_dirs])
        return

    t0 = time.perf_counter()
    manifest_p = OUT_ROOT / "ctrl_vcd_manifest.json"
    prev = json.loads(manifest_p.read_text()).get("apps", {}) if manifest_p.exists() else {}
    apps_res: dict[str, dict] = {**prev}
    for tr in traces:
        apps_res.setdefault(tr["app"], {})

    jobs = [(tr, c) for tr in traces for c in CORNERS]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for app, cn, r in [f.result() for f in [ex.submit(run_one, tr, c, args.vcd_dir, args.skip_existing) for tr, c in jobs]]:
            apps_res[app][cn] = r

    n_ok = sum(1 for cs in apps_res.values() for r in cs.values() if r["status"] == "PASS")
    n_tot = sum(len(cs) for cs in apps_res.values())
    n_cpu = sum(1 for cs in apps_res.values() if any(r.get("domain") == "cpu" for r in cs.values()))
    n_gpu = sum(1 for cs in apps_res.values() if any(r.get("domain") == "gpu" for r in cs.values()))
    summary = {
        "module": "pc_hbm3e_ctrl_rev2",
        "schema": "rev2_stage2_v1",
        "hierarchy": "tb_rev2_stage2_replay.dut / dut.u_ctrl (rev2_stage1_top_sdf + 5x *_8t SRAMs + u_avfs)",
        "vcd_dir": str(args.vcd_dir),
        "n_apps_total": len(apps_res),
        "n_cpu_apps": n_cpu,
        "n_gpu_apps": n_gpu,
        "total_passed": n_ok,
        "total_vcds": n_tot,
        "wall_s": round(time.perf_counter() - t0, 1),
        "apps": apps_res,
    }
    manifest_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE ALL-37 CTRL SDF-VCDs: {n_ok}/{n_tot} PASS ({n_cpu} CPU + {n_gpu} GPU apps) in {summary['wall_s']}s -> {manifest_p}", flush=True)


if __name__ == "__main__":
    main()
