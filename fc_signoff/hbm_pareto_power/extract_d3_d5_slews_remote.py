#!/usr/bin/env python3
"""
Parallel OpenSTA 2.3.1 post-SPEF pin-slew & vectorless-power baseline extractor
for Wave 4 (D3: 118 macros) + Wave 5 (D5: 413 macros) = 531 macros x 2 corners
(1,062 OpenSTA runs) on 100%-idle legion-wsl (14 workers, nice -n 5).
"""
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/tmp/power_vcd_stage3")
import extract_stage3_slews_remote as e

BAKED_LEGION = "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked"
EXTRA_ROOT = "/tmp/power_vcd_stage3/extra_baked"
OUT_JSON = "/tmp/power_vcd_stage3/stage3_d3_d5_opensta_baselines.json"


def discover_wave(wave):
    found = {}
    for root in (f"{BAKED_LEGION}/{wave}", f"{EXTRA_ROOT}/{wave}"):
        if not os.path.isdir(root):
            continue
        for sp in sorted(glob.glob(f"{root}/*/*.spef")):
            mn = os.path.basename(sp)[:-5]
            if not mn.startswith(f"{wave}_gpu_"):
                continue
            vp = os.path.join(os.path.dirname(sp), f"{mn}_routed.v")
            if os.path.exists(vp) and mn not in found:
                found[mn] = (vp, sp)
    return found


def main():
    t0 = time.time()
    d3 = discover_wave("d3")
    d5 = discover_wave("d5")
    print(f"[INFO] Discovered on legion-wsl: D3={len(d3)}/118, D5={len(d5)}/412 (total={len(d3)+len(d5)}/530)", flush=True)
    assert len(d3) == 118, f"Missing D3 macros on legion-wsl: {len(d3)}"
    assert len(d5) == 412, f"Missing D5 macros on legion-wsl: {len(d5)}"

    tasks = []
    for wave, dmap in (("d3", d3), ("d5", d5)):
        for mn in sorted(dmap):
            vp, sp = dmap[mn]
            tasks.append((f"baked/{wave}/{mn}@070v_SLVT", vp, sp, "070v_SLVT", 500.0))
            tasks.append((f"baked/{wave}/{mn}@050v_SLVT", vp, sp, "050v_SLVT", 2000.0))

    print(f"[INFO] Launching {len(tasks)} OpenSTA 2.3.1 runs across 14 idle cores on legion-wsl...", flush=True)
    results = {}
    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=14) as ex:
        for key, res in ex.map(e.run_one, tasks):
            results[key] = res
            if res["status"] == "OK":
                ok += 1
            else:
                fail += 1
                print(f"[FAIL] {key}: {res.get('err','')[:200]}", flush=True)
            if (ok + fail) % 100 == 0 or (ok + fail) == len(tasks):
                print(f"  progress: {ok+fail}/{len(tasks)} (ok={ok}, fail={fail}, elapsed={time.time()-t0:.1f}s)", flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump({"total_tasks": len(tasks), "ok": ok, "fail": fail, "wall_s": round(time.time() - t0, 1), "results": results}, f, indent=2)
    print(f"[DONE] {ok}/{len(tasks)} OpenSTA runs succeeded in {time.time()-t0:.1f}s -> {OUT_JSON}", flush=True)
    sys.exit(0 if fail == 0 else 1)


if __name__ == "__main__":
    main()
