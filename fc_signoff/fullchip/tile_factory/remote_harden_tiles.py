
import concurrent.futures
import json
import re
import subprocess
import time
from pathlib import Path

BASE = Path("/home/matt/eda/fc_signoff/fullchip")
LIBS = BASE / "libs"
TILES_DIR = BASE / "tiles"
OR_BIN = Path("/home/matt/eda/openroad_env/bin/openroad")
ASAP7_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
ASAP7_TECH = ASAP7_DIR / "lef/asap7_tech_1x_201209.lef"
ASAP7_SC = ASAP7_DIR / "lef/asap7sc7p5t_28_R_1x_220121a.lef"
ASAP7_RC = ASAP7_DIR / "setRC.tcl"
RCX_RULES = ASAP7_DIR / "rcx_patterns.rules"

STD_LIBS = [
    LIBS / "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
    LIBS / "asap7sc7p5t_AO_RVT_TT_nldm_211120.lib",
    LIBS / "asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
    LIBS / "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
    LIBS / "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib",
]
CUST_LEFS = [
    LIBS / "v5_phys_gds_ASAP7.lef",
    LIBS / "v5_phys_latch_ASAP7.lef",
    LIBS / "v5_attn_lags_ASAP7.lef",
    LIBS / "v5_lags_rtz_ASAP7.lef",
]
CUST_LIBS = [
    LIBS / "v5_phys_gds_ASAP7.lib",
    LIBS / "v5_phys_latch_ASAP7.lib",
    LIBS / "v5_attn_lags_ASAP7.lib",
    LIBS / "v5_lags_rtz_ASAP7.lib",
]

SAFE_TRACKS_TCL = """
make_tracks Pad -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M9 -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M8 -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M7 -x_offset 0.080 -x_pitch 0.064 -y_offset 0.080 -y_pitch 0.064
make_tracks M6 -x_offset 0.060 -x_pitch 0.048 -y_offset 0.080 -y_pitch 0.064
make_tracks M5 -x_offset 0.060 -x_pitch 0.048 -y_offset 0.060 -y_pitch 0.048
make_tracks M4 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.060 -y_pitch 0.048
make_tracks M3 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.036
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.081 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.117 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.153 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.189 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.225 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.270 -y_pitch 0.270
make_tracks M1 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.036
"""

SAFE_TRACKS = TILES_DIR / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)


def harden_one(spec: dict) -> dict:
    t0 = time.perf_counter()
    name = spec["name"]
    wdir = TILES_DIR / name
    v_path = wdir / f"{name}.v"
    drc_p = wdir / f"{name}.drc"
    spef_p = wdir / f"{name}.spef"
    def_p = wdir / f"{name}.def"
    lef_p = wdir / f"{name}.lef"

    read_lefs = "\n".join(f"read_lef {p}" for p in [ASAP7_TECH, ASAP7_SC] + CUST_LEFS)
    read_libs = "\n".join(f"read_liberty {p}" for p in STD_LIBS + CUST_LIBS)

    util_used = 48
    out_txt = ""
    for util in (52, 46, 40):
        util_used = util
        for p in (drc_p, spef_p):
            if p.exists():
                p.unlink()
        tcl_p = wdir / f"run_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 4
{read_lefs}
{read_libs}
read_verilog {v_path}
link_design {name}

create_clock -name vclk -period 1500.0 [get_ports req_in]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports req_in]]
set_input_delay 20.0 -clock vclk $non_clk
set_output_delay 20.0 -clock vclk [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density 0.68
detailed_placement
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion
source {ASAP7_RC}
estimate_parasitics -global_routing
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 20 -output_drc {drc_p} -verbose 0

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
write_def {def_p}
write_abstract_lef {lef_p}

puts "=== SPEF_AREA ==="
report_design_area
puts "=== SPEF_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== SPEF_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
""")
        log_p = wdir / f"openroad_u{util}.log"
        with open(log_p, "w") as lf:
            p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], stdout=lf, stderr=subprocess.STDOUT, text=True)
        out_txt = log_p.read_text()
        drc_cnt = len(re.findall(r"violation type:", drc_p.read_text())) if drc_p.exists() else -1
        if p.returncode == 0 and spef_p.exists() and drc_cnt == 0:
            break

    drc_cnt = len(re.findall(r"violation type:", drc_p.read_text())) if drc_p.exists() else -1
    m_da = re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt)
    m_dw = re.search(r"DIE_W_UM=([0-9.]+)", out_txt)
    m_dh = re.search(r"DIE_H_UM=([0-9.]+)", out_txt)
    m_aa = re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt)
    dly = 0.0
    mt = re.search(r"=== SPEF_TIMING ===(.*?)=== SPEF_POWER ===", out_txt, re.S)
    if mt:
        ds = re.findall(r"([0-9]+\.[0-9]+)\s+data arrival time", mt.group(1))
        if ds:
            dly = float(ds[-1])
    tot_w, leak_w = 0.0, 0.0
    mp = re.search(r"=== SPEF_POWER ===(.*)", out_txt, re.S)
    if mp:
        pm = re.search(r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", mp.group(1))
        if pm:
            leak_w = float(pm.group(3))
            tot_w = float(pm.group(4))
    res = {
        **spec,
        "util_used": util_used,
        "tritonroute_drc": drc_cnt,
        "spef_kb": round(spef_p.stat().st_size / 1024.0, 1) if spef_p.exists() else 0.0,
        "die_w_um": round(float(m_dw.group(1)), 2) if m_dw else 0.0,
        "die_h_um": round(float(m_dh.group(1)), 2) if m_dh else 0.0,
        "die_area_um2": round(float(m_da.group(1)), 1) if m_da else 0.0,
        "active_area_um2": round(float(m_aa.group(1)), 1) if m_aa else 0.0,
        "um2_per_mac": round((float(m_da.group(1)) / (spec["M"] * spec["K"])) if m_da else 0.0, 3),
        "spef_delay_ps": round(dly, 1),
        "e_cyc_070v_a25_pj": round(tot_w * 1.5e-9 * 1e12, 4),
        "leakage_070v_uW": round(leak_w * 1e6, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
        "legion_artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p)},
    }
    print(f"[LEGION HARDENED] {name:24s}: u={util_used} DRC={drc_cnt} spef={res['spef_kb']:7.1f}KB "
          f"die={res['die_area_um2']:6.1f}um2 ({res['um2_per_mac']:.3f}/MAC) dly={res['spef_delay_ps']:6.1f}ps "
          f"E={res['e_cyc_070v_a25_pj']:.4f}pJ lk={res['leakage_070v_uW']:.3f}uW ({res['wall_s']}s)", flush=True)
    return res


def main():
    specs = json.loads((TILES_DIR / "tile_batch.json").read_text())
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, len(specs))) as ex:
        futs = [ex.submit(harden_one, sp) for sp in specs]
        for f in futs:
            results.append(f.result())
    out_p = TILES_DIR / "fc_tile_factory_results.json"
    out_p.write_text(json.dumps({"tiles": results}, indent=2) + "\n")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
