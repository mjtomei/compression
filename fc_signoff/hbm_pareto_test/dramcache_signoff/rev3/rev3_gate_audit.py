#!/usr/bin/env python3
"""
rev3_gate_audit.py

Mandatory Automated Rev-3 Drop Gatekeeper for %54 (compression-test).
Wraps /home/matt/compression/check_rev3_signoff.py (REV3_SIGNOFF_SPEC.json) +
independent structural/cell/macro/wiring/DRC audit on EVERY Rev-3 drop from %50 & %49:
  - Enforces M=1024 + blk_exactnorm_96_repiped + bootclamp + 8T SRAMs + ICGx4
  - Hard-blocks M=64, blk_exactnorm_96_p6_u60, blk_avfs_canary, 6T SRAMs, DFFASRHQN, HB*, >=4-stack
  - Enforces strict VT consistency (timing_vt == power_vt == spec VT)
  - Enforces at-speed STA & 3D-.spef SDF-GLS clocks (>= F_gls_min_ghz — zero underclocked passes!)
  - Enforces 0 TritonRoute DRC, 0 BEOL DRC, 0 LVS shorts, PROVEN_EQUIV LEC, <5% Direct-DEF PDNSim
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/matt/compression")
GATE_SCRIPT = ROOT / "check_rev3_signoff.py"
SPEC_PATH = ROOT / "REV3_SIGNOFF_SPEC.json"


def structural_audit(netlist_path: Path, drc_path: Path | None) -> dict:
    data = netlist_path.read_text(errors="replace")
    sha256 = hashlib.sha256(netlist_path.read_bytes()).hexdigest()

    inst_re = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+([\\A-Za-z_][^\s(;]*)\s*\(", re.M)
    skip = {"module", "endmodule", "input", "output", "inout", "wire", "reg", "assign", "parameter", "localparam", "integer", "tri"}
    counts = Counter()
    for m in inst_re.finditer(data):
        if m.group(1) not in skip:
            counts[m.group(1)] += 1

    macros = {k: v for k, v in counts.items() if "_ASAP7_" not in k and k != "ANT_DIODE_2F_CUST"}
    std_cells = {k: v for k, v in counts.items() if "_ASAP7_75t_" in k and not k.startswith("TAPCELL")}
    lvt_n = sum(v for k, v in std_cells.items() if k.endswith("_L"))
    slvt_n = sum(v for k, v in std_cells.items() if k.endswith("_SL"))
    other_vt_n = sum(v for k, v in std_cells.items() if not (k.endswith("_L") or k.endswith("_SL")))
    std_tot = lvt_n + slvt_n + other_vt_n
    lvt_pct = round(100.0 * lvt_n / std_tot, 2) if std_tot else 0.0
    slvt_pct = round(100.0 * slvt_n / std_tot, 2) if std_tot else 0.0
    icg = {k: v for k, v in counts.items() if "ICG" in k}
    dff = {k: v for k, v in counts.items() if "DFF" in k or "TCFF" in k}
    drc_bytes = drc_path.stat().st_size if (drc_path and drc_path.exists()) else None
    return {
        "netlist": str(netlist_path),
        "bytes": netlist_path.stat().st_size,
        "sha256": sha256,
        "drc_bytes": drc_bytes,
        "total_insts": sum(counts.values()),
        "std_cells_total": std_tot,
        "lvt_cells": lvt_n,
        "slvt_cells": slvt_n,
        "other_vt_cells": other_vt_n,
        "lvt_cell_pct": lvt_pct,
        "slvt_cell_pct": slvt_pct,
        "ant_diode_2f_cust": counts.get("ANT_DIODE_2F_CUST", 0),
        "tapcell": {k: v for k, v in counts.items() if "TAPCELL" in k},
        "icg": icg,
        "dff_total": sum(dff.values()),
        "hard_macros": dict(sorted(macros.items())),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Mandatory %54 Rev-3 Drop Gatekeeper")
    ap.add_argument("--block", required=True, help="Block name in REV3_SIGNOFF_SPEC.json")
    ap.add_argument("--netlist", type=Path, required=True, help="Routed .v netlist path")
    ap.add_argument("--metrics", type=Path, default=None, help="Drop metrics JSON (VT, PDNSim, at-speed GLS)")
    ap.add_argument("--drc", type=Path, default=None, help="Optional .drc file path (must be 0 bytes)")
    ap.add_argument("--out", type=Path, default=None, help="Optional output audit JSON path")
    args = ap.parse_args()

    cmd = [sys.executable, str(GATE_SCRIPT), "--block", args.block, "--netlist", str(args.netlist)]
    if args.metrics:
        cmd += ["--metrics", str(args.metrics)]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    gate_ok = (p.returncode == 0)

    struct = structural_audit(args.netlist, args.drc)
    drc_ok = (struct["drc_bytes"] is None) or (struct["drc_bytes"] == 0)
    vt_xchk_errs: list[str] = []
    if args.metrics and args.metrics.exists():
        m = json.loads(args.metrics.read_text())
        if m.get("timing_vt") == "MIXED_LVT_SLVT" and struct["std_cells_total"] > 0:
            if struct["lvt_cells"] == 0:
                vt_xchk_errs.append("VT_PHYSICAL_FAIL: timing_vt=MIXED_LVT_SLVT but routed netlist has 0 physical _ASAP7_75t_L cells!")
            if m.get("lvt_cell_pct") is not None and abs(float(m["lvt_cell_pct"]) - struct["lvt_cell_pct"]) > 0.5:
                vt_xchk_errs.append(f"VT_PCT_DRIFT: metrics lvt_cell_pct={m['lvt_cell_pct']}% vs physical routed.v={struct['lvt_cell_pct']}%")
            if m.get("slvt_cell_pct") is not None and abs(float(m["slvt_cell_pct"]) - struct["slvt_cell_pct"]) > 0.5:
                vt_xchk_errs.append(f"VT_PCT_DRIFT: metrics slvt_cell_pct={m['slvt_cell_pct']}% vs physical routed.v={struct['slvt_cell_pct']}%")
    all_ok = gate_ok and drc_ok and (len(vt_xchk_errs) == 0)

    rep = {
        "schema": "rev3_gate_audit_v1",
        "block": args.block,
        "ALL_PASS": all_ok,
        "check_rev3_signoff": {"PASS": gate_ok, "rc": p.returncode, "output": p.stdout.strip()},
        "drc_zero_bytes": drc_ok,
        "vt_physical_crosscheck_errs": vt_xchk_errs,
        "structural": struct,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2))

    print(p.stdout.strip())
    for e in vt_xchk_errs:
        print(f"  - {e}")
    print(
        f"[REV3_AUDIT] block={args.block} ALL_PASS={all_ok} sha256={struct['sha256'][:12]} "
        f"insts={struct['total_insts']} LVT={struct['lvt_cell_pct']}% SLVT={struct['slvt_cell_pct']}% "
        f"ant_diode={struct['ant_diode_2f_cust']} macros={sum(struct['hard_macros'].values())} drc_bytes={struct['drc_bytes']}"
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
