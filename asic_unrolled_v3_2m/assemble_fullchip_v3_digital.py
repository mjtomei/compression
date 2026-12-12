#!/usr/bin/env python3
"""Track 1 (Pure Synchronous Digital v3): Full-Chip Hierarchical ASAP7 7 nm OpenROAD P&R!

Assembles all 40 physical macros using our verified (errs=0, ovf=0) Track 1 v3 digital blocks:
  - Matrix fabric (`POP7_3_CORE` + `COMP42_CORE` + Carry-Save Shift-Acc, 0 CPAs in tile!)
  - Non-matmul TDM-4 blocks (`SQ12_CORE` + `BOOTH4_MUL12_CORE` + absorbed 4:1 shared S+C CPAs!)
  - B=8 SRAM + Emb/Bigram Via-ROM
Runs BOTH v3 digital full-chip builds:
  1. `chip_v3_digital_2m`      : EXACT real trained weights (0.000 bpb loss!)
  2. `chip_v3_digital_sp65_2m` : 65% trained structured sparsity
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from assemble_fullchip_v2_asap7 import run_v2_fullchip

ROOT = Path("/home/matt/compression/asic_unrolled_v3_2m")


def main():
    v3_blks = json.loads((ROOT / "asap7_track1_v3_blocks.json").read_text())
    mat_map = {r["macro"]: r for r in v3_blks["matrix_v3_digital"]}
    nm_v3_map = {r["name"]: r for r in v3_blks["nonmatmul_v3_digital"]}
    nm_tdm4_map = {r["name"]: r for r in json.loads((ROOT / "asap7_hardened_nonmatmul_tdm4.json").read_text())}
    nm_base_map = {r["name"]: r for r in json.loads((ROOT / "asap7_hardened_nonmatmul.json").read_text())}

    # Override the 4 upgraded v3 non-matmul blocks cleanly into the TDM-4 map expected by run_v2_fullchip
    merged_nm = dict(nm_tdm4_map)
    merged_nm["blk_row_rescale_32_tdm4"] = nm_v3_map["blk_row_rescale_32_v3"]
    merged_nm["blk_rmsnorm_lane32_tdm4"] = nm_v3_map["blk_rmsnorm_lane32_v3"]
    merged_nm["blk_relu2_lane32_tdm4"] = nm_v3_map["blk_relu2_lane32_v3"]
    merged_nm["blk_conv_mingru_ch16_tdm4"] = nm_v3_map["blk_conv_mingru_ch16_v3"]

    res_real = run_v2_fullchip(
        "chip_v3_digital_2m",
        mat_map["w1_v3_pop7_csa"],
        mat_map["w2_v3_pop7_csa"],
        merged_nm,
        nm_base_map,
        n_streams_sram=8,
    )
    res_sp65 = run_v2_fullchip(
        "chip_v3_digital_sp65_2m",
        mat_map["w1_v3_pop7_csa_sp65"],
        mat_map["w2_v3_pop7_csa_sp65"],
        merged_nm,
        nm_base_map,
        n_streams_sram=8,
    )
    out = {"track1_v3_digital_real_2m": res_real, "track1_v3_digital_sp65_2m": res_sp65}
    (ROOT / "asap7_fullchip_v3_digital_results.json").write_text(json.dumps(out, indent=2))
    print("\nSaved Track 1 Pure-Digital v3 full-chip results -> asap7_fullchip_v3_digital_results.json", flush=True)


if __name__ == "__main__":
    main()
