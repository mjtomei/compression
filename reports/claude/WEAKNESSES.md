# Weaknesses found while writing and auditing the monograph

Compiled 2026-12-07 from independent audits of each chapter and of the explorer against the primary result files
(`reports/claude/_work/audits/*.md` hold the evidence, finding by finding). The aim is a tape-out-ready codec with
estimated package-level layouts and as few scaled or stand-in numbers as possible, so every item says what would
close it. "In progress" marks items that a hand-off brief written on 6–7 December already targets; I have not checked
the results of that work.

Priority: **P0** blocks the claim "full pre-silicon signoff of every design point". **P1** is a scaled, stand-in or
modelled number in a headline result. **P2** is a comparison or method weakness a reviewer will raise. **P3** is
bookkeeping.

## Status change on 7 December (evening)

I read the reports that landed on 6 and 7 December (weight-baked macros, compiled memories, high-sample Monte Carlo,
bank and top-level timing simulation, NC-1 chip power, Rev-2 controller spec and first co-simulations) and checked the
macro and memory counts against their result files. The items below changed. Everything else in sections A to I stands
as written; where a row below says "closed" or "partly closed" the original row is kept for the record.

| Item | Now | What is left |
|---|---|---|
| A1 weights | **Partly closed.** 584 matrix and head macros carry the trained weights of all five GPU-corpus models, NC-1's second head included; all routed, timed (≥ 2.00 GHz at 0.70 V) and matched against the weights. | No macros for the CPU-corpus models. No slow corner, no logic equivalence. |
| A2 stand-in lanes | **Partly closed.** The baked macros are pin-for-pin replacements. Only the NC-1 bank has been simulated with them in place. | Lanes of NC-2 to NC-5 rebuilt and simulated with their own macros; NC-5 lane still not closed. |
| A3 lane timing simulation | **Closed for NC-1** inside the whole-netlist bank (836,893 cells). | Other design points. |
| A4 NC-1 bank | Passes with pin timing windows and jitter, but only at 0.24–0.34 GHz (whole netlist: 0.26–0.30 GHz at 0.70 V, fails at 0.50 V / 0.30 GHz). Cause found: 3.5–3.7 ns combinational path through the controller plus 500–755 ps repeater hops. | Rev-2 registers at the controller boundaries, in layout; denser repeaters. Target is 1.20 GHz. |
| A5 other banks | NC-2 and NC-3 banks pass timing simulation at 0.06 GHz only. | Same fix; NC-4, NC-5 banks. |
| A6 top level | **Partly closed.** NC-1 top routed, 20.93 mm², 4 router violations + 1 merged-layout violation. Passes at 30 MHz. Fails at 0.342 and 1.20 GHz: one clock branch has 3.9 ns delay, and buffer duty-cycle distortion (+330 ps) kills the clock. Fix shown on a two-bank column only. | Rebuilt clock tree in the top; IR-drop run returned no number; LVS. |
| A10 memories | **Closed at block level.** 15 blocks laid out with a 6T cell drawn for this kit, characterised at four corners. | LVS only on the bit cell; no yield analysis; access at 0.50 V is 431–694 ps, above the 305 ps earlier simulations assumed. |
| B2 replica | Replica monitor is a routed 500-stage delay line. | Boot test, clamp latches and row gating still unbuilt. |
| B3 Monte Carlo | **Closed.** 2,000 samples + 2,000 importance samples on six final blocks, matrix macro included. | See new item B10. |
| C1 power stimulus | NC-1 chip-level energy with baked macros: 4.27 (CPU) / 4.75 (GPU) pJ/bit at 0.70 V; 2.07 / 2.27 at 0.50 V and 0.489 GHz. | Still a sum; 9 of 12 macros per lane on old activity; 0.50 V point is above held-out break-even (1.86) by 11%. |
| D5 allocator | **Closed in layout.** Size-class allocator (32 / 16 classes) in the routed controller, same outline, 1.451 GHz. | System capacities are still the model's; 12 hold violations with 30 ps injected skew. |
| D6 glue | Four glue macros pass timing simulation alone. | A wrapper fault in the two-bank column is reported, not fixed; no interleaved bank placed. |
| D1, D3, D9 controller | Rev-2 controller specified and in RTL: 32 requests per channel, 512 B only (removes D3), block cache, mode policy (addresses D9), registered boundaries, clock gating. | Rev-2 hardening is in progress, no layout result yet. The intermediate DRAM-cache controller is routed (51,306 cells) and passes timing simulation at 1.00 GHz at 0.70 V and 0.342 GHz at 0.50 V; it fails at 1.10 GHz on a combinational read-data path. See new items D11, D12. |
| D2 data check | **Partly closed** (rechecked 7 December, 20:00). (a) All matrix and head macros sampled match the trained weights bit for bit in timing simulation at three corners. (b) Controller data paths are checked exactly: first controller 1,803 beats post-route, plus real 4 KB pages replayed post-route with no data mismatch against RTL; Rev-2 RTL 1,644 beats over nine data paths, no mismatch. (c) The whole-netlist NC-1 bank runs real lanes with trained weights and no stubs. | In (c) only the 16 pass-through beats are compared with what was written. The 48 beats through the neural lanes are checked for unknown values and for an identical checksum across corners, not against the written data, and block sizes are fixed (9 and 67 bursts). The controller tests in (b) drive the codec port from the test bench. Still missing: one block written through real lanes, read back, and compared; and its size compared with the software model's. |

New weaknesses found in those reports:

| # | P | Weakness | What closes it |
|---|---|---|---|
| B10 | P1 | The second Monte Carlo campaign finds the 4.8σ tail heavier than the lognormal fit behind every lane count: +2–3% delay at 0.70 V, +8–20% at 0.50 V without a replica. With a replica at 0.55 V the nominal 4.8σ threshold is met at only 4.1–4.6σ (failure probability 3 to 24 times the target). | Re-derive clocks and lane counts from the importance-sampled tails. |
| B11 | P0 | The 6T cell laid out for all nine read-write memories (one-fin 1:1:1, 0.0292 µm² per bit) is not read-stable. In 200 Monte Carlo trials per corner, the read noise margin was positive in 82.5% of cells at 0.70 V, 77.5% at 0.50 V and 70.5% at 0.50 V and 90 °C; a 50 mV word-line underdrive raised the last to 95.5%. Write margin was met in 97 to 98% of cells at 0.50 V and in all of them with a 50 mV word-line boost. No assist circuit is in the layouts, and a 507 KB array needs a per-cell failure rate many orders of magnitude lower than any of these. | A cell with a stronger pull-down (or the 8T cell for everything read at low voltage), or a separate array supply of 0.55 to 0.60 V with assist circuits laid out; then array-level yield from importance sampling, and the area and energy redone. |
| A13 | P0 | Static timing did not catch either top-level clock fault (pulse-width collapse, unbalanced branch). Pulse-width checks are not part of the flow. | Add minimum-pulse-width and clock-latency checks at bank and top. |
| A14 | P1 | The baked macros' 0.50 V clocks range from 0.89 to 1.97 GHz; lanes need 0.595 GHz, so they pass, but the spread shows density-dependent timing that the single stand-in macro hid. Area and energy roll-ups for NC-2 to NC-5 still use the stand-in's numbers. | Roll-ups from the 584 macros' own area, timing and power (power readiness is staged for all 587). |
| D11 | P1 | Rev-2 RTL and the behavioural model it was specified from disagree by up to 1.8× (CPU, working set fitting HBM: 1.75× RTL against 0.97× model; CXL at 1.0×: 1.41× against 2.51×). | Reconcile before any Rev-2 number is quoted as a headline. |
| D12 | P2 | (Updated 7 December, late.) Rev-2 on GPU: the later RTL run gives a geometric mean of 1.01× over 16 kernels in the capacity regime with none below 0.95×, replacing the earlier 0.98× with two regressions. The gain is small and concentrated: 11 to 12 kernels stay in pass-through, the four LLM kernels gain 1.04–1.05× (capacity regime) and 1.06–1.11× (bandwidth regime), an exponent coder at an assumed 8 ns matches NC-3, closed-loop runs are at 0.98–1.00×, and trace replay differs from closed-loop simulation by 12.6% on average. | Closed-loop runs on all kernels; state the GPU case as capacity, not speed. |
| D13 | P1 | Dropping 4 KB mode in Rev-2 lowers every compression figure the abstract quotes at 4 KB by 0.03–0.11 bpb and removes the configurations behind 1.70×, 1.94× and 2.46×. | Re-run the system results at 512 B on Rev-2 and restate the abstract. |
| D14 | P2 | Rev-2 CPU results are speedups over an uncompressed HBM cache in front of DDR5/CXL, a different system from the one Chapter 5 evaluates (HBM as main memory with CXL spill). Three workloads slow down (worst 0.56×). | One system definition throughout; per-workload regressions bounded by the mode policy. |
| D15 | P1 | The compressed-cache results (Chapter 5, new section) rest on traces of about 4 MB with hand-scaled cache structures, on projections from 32 chunks to 576, and on a reference cache that changed four times. With held-out ratios NC-3 gains 1.06× (DDR5) and 1.16× (CXL) at a working set of 2.0× and every design point is below 1.0× at 3.0×; NC-1 is level with zstd −19 given an assumed 14 ns decode. RTL on all 21 workloads exists for DDR5 at 2.0× only. The number of outstanding requests (8, 16 or 32) differs between studies and moves the result from 1.23× to 1.11×. | Larger traces; RTL on all workloads, both backing stores and all sizes; one setting of outstanding requests; a reference cache fixed in advance. |
| C5 | P2 | The controller clock tree is ungated: 26–30% of controller energy is idle clocking on sparse CPU traffic (41–64% for the DRAM-cache controller). | Rev-2 clock gating, measured after layout. |

## Status change on 7 December (night), from the coordinator's sync

Logged from the coordinator's note of closures the user approved. "Checked" means I opened the report or result file;
the rest is as reported and will be checked in the sweep after all designs close.

| Item | Now | Left, or to carry into the monograph |
|---|---|---|
| B11 SRAM cell | **Closed at block level (checked).** All 12 read-write memories rebuilt on an 8T cell with a decoupled read port (0.0583 µm² per bit, twice the 6T cell) and a laid-out capacitive word-line boost driver. Importance-sampled margins at 0.50 V on one rail: read 9.37σ, 256-row read bit line 10.19σ, write 6.16 to 6.32σ with the boost. Source: `fc_signoff/HBM_PARETO_COMPILED_SRAMS_8T_REPORT.md`. | Memory area doubles (the four Rev-2 bank memories: 0.940 mm² over 32 channels against 0.470). Write margin at 0.70 V and 55 °C is 5.91σ without the boost, 9.06σ with it. Lanes are not yet rebuilt on the 8T memories (in flight). Chapters 3, 7 and 9 and the appendix memory table still describe the 6T cell. |
| B11, compact cell (second sync) | **As reported:** the 8T cell was compacted to 1.30 times the 6T cell (0.0379 µm² per bit) with wide, short lane memories; the 24 KB copy memory is 1.16 times its 6T version (+2.2% on the NC-1 lane), the twelve memories together 1.26 times, the five bank memories 0.804 mm² over 32 channels. Margins at 0.50 V on one rail: read 9.37σ, read bit line 11.77σ, write 6.09 to 6.27σ; active energy 12 to 15% lower. | Supersedes the 2.00× area of the row above. Check against the report in the sweep. |
| **Decision: no adaptive voltage or replica loop** | The user decided to drop the replica and any voltage-control loop from the design and its claims. Results are to be reported for one fixed supply, synchronous, worst case: clocks from direct 4.8σ importance-sampled timing of the re-pipelined normaliser and entropy coder, and built clamp latches on the matrix-macro rows at 3.0σ, with no off-chip regulator loop assumed. | Changes B1, B2, B4, B5, B10 and A8, and every place the monograph describes a replica monitor, a boot-time voltage or frequency setting, or lane counts that rely on them (Chapters 1, 3, 4, 7, 9, appendix, explorer cell and lane pages). Rewrite in the sweep, or earlier on request. |
| D12 GPU Rev-2 | **Closed (checked earlier tonight).** Locked RTL: 1.0124× over 16 kernels, none below 0.95×. | The small size of the gain stands (see D12 row above). |
| A1 weights | **Closed for the GPU corpus (as reported).** 587 of 587 macros routed and matched to the trained weights in timing simulation at three corners. | I have no record of CPU-corpus macros, a slow corner or logic equivalence; confirm in the sweep. |
| A13 pulse-width checks | In flight: minimum-pulse-width, clock-skew and clock-latency gates being added to the bank and top-level flow. | |
| A2 lanes | In flight: NC-1 to NC-4 lanes being rebuilt with the 8T memories and the weight-carrying macros; NC-5 lane and Rev-2 controller layout continuing. | |
| D11, D15 cache results | In flight: one matrix on the locked Rev-2 RTL, all 21 workloads × DDR5 and CXL × four working-set sizes × seen and held-out ratios, against both reference caches, 32 outstanding requests. Expected at `results/cpu_rev2_4561851b_unified_all21_matrix.json` (not present yet). | Replaces the tables of Chapter 5's cache section when it lands. |
| D2 data check | In flight: NC-1 encode then decode through real lanes on a 512 B corpus, compared bit for bit, with coded size against the software model. Expected at `results/u0_d2_neural_roundtrip_proof.json` (not present yet). | Also answers E1 for NC-1 if the size comparison is included. |
| B1, B10, A8 lane counts | In flight: lane counts from the replica alone at 4.8σ with the importance-sampled tails and the normaliser at 1.930 GHz, with no reliance on the unbuilt clamp. | Every roll-up's lane count and area changes when this lands. |

## Status change on 7 December (late night), second closure batch from the coordinator

"Checked" means I opened the file. The rest is as reported, for the sweep.

| Item | Now | Left, or to carry into the monograph |
|---|---|---|
| D2 data check | **Closed for NC-1 (result file checked).** Six held-out 512 B GPU pages encoded and then decoded through a 98,607-cell post-route NC-1 datapath with trained weights, in timing simulation at four corners: 24,576 of 24,576 bits match. Hardware coder against the software arithmetic coder: +0.055 bpb, as reported. | Six pages; NC-1 only; the datapath was assembled for this test (not the lane tile as placed, as far as the result file shows). Chapters 4 and 7 still say no such run exists. |
| E1 hardware coder | **Measured (report checked, 8 December); closed as a measurement, open as a result.** Bit-exact coder model plus integer tables over both full test corpora, 27.7 M blocks round-tripped with no mismatch. The coder as laid out (64ths) costs +0.33 to +0.56 bpb on seen CPU 512 B, +0.25 to +0.41 on seen GPU 512 B, +0.18 to +0.33 held-out. CPU 512 B ratios become 1.97 / 2.11 / 2.38 / 2.57 / 2.70× against 2.17 / 2.36 / 2.77 / 3.10 / 3.33× from the software coder. Integer tables cost at most 0.04 bpb. The +0.055 bpb quoted with D2 is not representative. | **P0 for the sweep:** every published ratio, the abstract's headline figures, and every capacity and bandwidth result derived from them are the software coder's and overstate the laid-out hardware by 7% to 19%. Update 8 December (report seen, not checked in detail): the 1024ths softmax and coder are placed and routed as standalone blocks (2.76 and 2.74 GHz at 0.70 V, 1.44 and 1.32 GHz at 0.50 V, +2,343 µm² per lane, +2.73% on the NC-1 chip, no extra lanes), with a 512-operation round trip in zero-delay simulation; timing-annotated simulation and lanes rebuilt with them are still to come. Restate every ratio at 1024ths once a lane with these blocks closes. Arch sims must use the same ratios. |
| A8, B1 lane clock | **As reported:** normaliser and entropy coder re-pipelined (2.69 and 2.70 GHz at 0.70 V); fixed-voltage 4.8σ timing gives 1.962 and 2.021 GHz, so NC-1 keeps 8 lanes per channel at 0.70 V with no voltage loop. | Other voltages and design points. |
| B2, B6, E7 clamp | **As reported:** an at-speed self-compare clamp is laid out on a matrix macro (+0.62% lane area) and simulated in gates and at transistor level (27,910 transients); clamped-weight loss +0.0047 to 0.0050 bpb. | One macro; lanes not rebuilt with it. |
| A7 signoff steps | **As reported:** formal equivalence on 7 blocks, slow-corner timing on 28, IR drop on 12 including the top (after a power-grid change), LVS on 11, antenna audit, a scan pilot (+14.3% area, +12.2% power). | Which blocks are covered, and scan on the real design. |
| A13 | **As reported:** pulse-width, skew and duty-cycle checks are in the flow and caught both known faults. NC-1 lane on the compact 8T memories: 0.0672 mm², +5.26% over 6T. | |
| D11, D15 cache matrix | **Closed as coverage (clean re-run, report checked); see D16 for what it shows.** 1,008 runs on the final RTL: 21 workloads × DDR5 and CXL × four sizes × seen and held-out, with both reference caches. | See D16: the matrix removes the model-versus-RTL coverage gap and shows that compression is not what produces the gain. |

New weakness from that matrix:

| # | P | Weakness | What closes it |
|---|---|---|---|
| D16 | P0 | **Confirmed on the clean matrix (report checked, 8 December).** On the final Rev-2 RTL with the harness faults repaired, the compressed-cache organisation with its codec off beats the same organisation with NC-3 on DDR5 at every working-set size (1.70 / 1.43 / 1.36 / 1.51× against 1.12 / 1.23 / 1.23 / 1.34× over the direct-mapped cache) and is at or above it on CXL. In the 252 rescaled runs meant to isolate compression (longer traces, decoded-block cache 1.6–1.9% of HBM, pages kept on one controller) NC-3 is 0.87× of codec-off on DDR5 and 0.95× on CXL over 21 workloads, ahead on 4 and 7 of them; the reported 1.034× is CXL only, seen ratios only, on eight workloads selected after the runs (0.987× held-out, 0.90× on DDR5). The mode choice falls to 0.63× / 0.52× of codec-off there. The report's own takeaway that the dense workloads beat codec-off "on both DDR5 and CXL" is not what its table shows. The cycle model has the opposite ordering and is contradicted. Separately, the main matrix's decoded-block caches are about half of the scaled HBM, which also colours every earlier short-trace result. | Find where the codec's cost comes from (decode latency on hits, victim compression traffic, tag pressure) and whether a design change recovers it; traces at realistic scale; report every result against the codec-off organisation; reconcile or retire the cycle model. |

## Status change on 8 December, variation and yield lock from the coordinator

As reported; I confirmed only that the result files exist. For the sweep's rewrite of the variation sections.

| Item | Reported | To carry or question in the monograph |
|---|---|---|
| B2 clamp, fixed clock | One clock for every chip, no voltage loop: periods 274 / 612 / 1,050 ps at 0.70 / 0.55 / 0.50 V. 42,624 transistor-level self-test rows, no undetected escape. Nominal, median and 95th-percentile chips clamp no rows; a 99.95th-percentile die clamps 3 to 4% of rows on average, 8 to 11% in its worst lane. | The compression cost of clamping at those fractions is not in this note (E7 gave about +0.005 bpb for a smaller fraction); needs a number at 8 to 13%. |
| B1, B10 yield | Timing every path at 4.8σ with no clamp does not give 99.95% yield over the matrix rows (failure 0.24 to 2.37%); it does for the normaliser, softmax and coder. A clamp-free design would need 5.19 to 5.82σ. | This replaces the replica and 4.8σ story in chapters 3, 4, 7 and the appendix. |
| Lane counts and area, projected 3 nm, 32 channels | 0.70 V: NC-1 9 lanes, 7.0 mm² (routed 7.74); NC-2 11 lanes, 19.7; NC-3 21 lanes, 53.7; NC-4 and NC-5 22 lanes. 0.50 V: NC-1 37 lanes, 28.4 mm². 7 nm at 0.55 V: NC-1 20 lanes, 49.9 mm². | Lane count for NC-1 at 0.70 V is 9 here and was 8 in the previous note; ask which is locked before the sweep. Area references are base die 65 mm², consistent with the directive to use generic references. |
| Whole bank, cycle simulation | One channel (155,432-cell lane with the 1024ths coder, second controller, compact 8T memories) bit-exact in Verilator. | Zero-delay; not a timing closure. Partly answers A2 and the note that no lane was rebuilt with the 1024ths blocks, at RTL/netlist-function level only. |
| In flight | Second-controller clock-root fix; NC-1 to NC-3 banks on the second controller; held-out training rerun, then ratios with 1024ths coder and clamps, then regenerated architecture results. | The sweep waits on the last of these. |

## Status change on 8 December (later), master closure update from the coordinator

As reported; I confirmed only that the result files exist. Two items were still in flight (NC-1 32-channel top and NC-3 bank on the second controller; timing simulation of the 975k-cell NC-1 bank).

| Item | Reported | To check or carry in the sweep |
|---|---|---|
| Second controller, final layout | 259.2 × 237.6 µm, 15,365 flip-flops, no rule violations. 0.597 GHz at 0.70 V (0.454 GHz at 4.8σ), 0.286 GHz at 0.50 V. Timing simulation 21 of 21 tests and 28 of 28 windows, LVS clean, formal equivalence, IR drop 3.3%. | **Conflicts with published text.** The architecture results were run with the controller at 1.00 GHz, and the monograph gives 1.451 GHz for an earlier version and 155.52 × 69.12 µm for the first controller. The final block is about six times the area and under half the clock; the note says three controllers per channel are needed at 0.70 V. Shoreline fit and every cache result depend on this. |
| Power, all five, 0.50 V, 1 TB/s | 7 nm / projected 3 nm: NC-1 21.6 W (2.64 pJ/bit) / 11.9 W (1.46); NC-2 79 / 44 W; NC-3 247 / 136 W; NC-4 885 / 488 W; NC-5 3,245 / 1,790 W. | NC-1 energy is above the 2.07 to 2.27 pJ/bit now published. NC-3 to NC-5 are far outside any package power; the monograph must say so plainly and the abstract's use of those points needs review. |
| Ratios with 1024ths coder and clamps | 2.0 M blocks round-tripped. Clamping at the 99.95th-percentile die costs +0.008 to +0.032 bpb (CPU) and +0.007 to +0.020 (GPU). | Answers my question from the previous update. These are the ratios to restate with. |
| Regenerated architecture results | CPU 1,344 runs, GPU 608 runs, with those ratios; "98 to 101.8% retention"; CXL NC-4/NC-5 1.94 to 1.96× over the direct-mapped cache. | D16 still applies: the quoted figures are against the direct-mapped cache, not the codec-off organisation. Check which controller clock these runs assume. |
| A7 steps | Equivalence, slow-corner timing, IR drop, LVS, scan pilot reported complete for the listed blocks. | Coverage per block for chapter 7. |

## Status change on 8 December (later still), NC-1 bank timing simulation on the second controller

As reported; not opened. Source: section 15 of `HBM_PARETO_FULLCHIP_SDF_GLS_REPORT.md`, `results/hbm_pareto_fullchip_sdf_gls.json`.

| Item | Reported | To check or carry in the sweep |
|---|---|---|
| A2, D2: whole NC-1 bank, timing-annotated | 975,226 cells with no black boxes (bank, final second controller, eight lanes on 8T memories, 96 leaf macros of which 24 carry trained weights). Five tests pass at six corners with no timing violations and no unknowns; neural CRCs match at all corners. Fails at 1.00 GHz as expected. | Passing clocks are 0.25 GHz at 0.70 V and 0.20 GHz at 0.50 V, about what the first-controller bank reached (0.26 to 0.30 GHz) and far below the lane clock the lane counts assume; say which clock the 1 TB/s roll-ups use. Neural data is checked by CRC agreement across corners; confirm there is also a compare against the software model's bits. The netlist still links a voltage-loop block and runs a test of it, which sits oddly with the decision to drop that loop. Only 24 of 96 leaf macros carry trained weights. |
| Still in flight | NC-1 32-channel top on the second controller; NC-2 bank rule-clean; NC-4 two-lane tile on 8T. | |

## Sweep of 12 December: what the monograph now says, and what the closure reports leave open

Source for all of this: `_work/SWEEP_FACTS.md` (fact sheet from the 8 to 12 December reports, section 12 lists contradictions). Every chapter and the explorer were rewritten against it. The entries dated 7 and 8 December above are history; the table below is the current list of P0 items.

| # | P | Weakness | What closes it |
|---|---|---|---|
| S1 | P0 | The 1024ths coder, the re-pipelined normaliser and the boot-time clamp exist only as standalone blocks. Routed lanes, banks and the NC-1 top hold the 64ths coder and unclamped matrices, so the compression and system numbers describe hardware that is not integrated, and lane areas omit them. | Lanes, a bank and the NC-1 top rebuilt with the three blocks; timing simulation and round trip on that lane. |
| S2 | P0 | Controller clock is stale. Lane counts, areas and all system runs assume 0.4535 / 0.1961 / 0.1419 GHz; the netlist after its last layout change is 7 to 9% slower. | Re-derive the margin clocks from the current netlist; regenerate roll-ups and system runs. |
| S3 | P0 | No block is built with the modelled lane counts (9, 11, 21, 22, 22 at 0.70 V); NC-1 is built with 8 lanes and one controller, modelled with 9 and three. Roll-up lane areas for NC-3 to NC-5 are 11 to 29% below the routed tiles. NC-3 bank and NC-5 lane are wider than two channel pitches. | Roll-up from routed tile areas; a bank at the modelled lane and controller count. |
| S4 | P0 | Timing simulation never reaches the modelled clocks: lanes pass at 1.00 GHz at most (NC-5 0.50 GHz) against 1.43 to 1.75 GHz; banks at 0.025 to 0.25 GHz; NC-2 and NC-3 bank runs use models for matrix macros; NC-3 bank fails hold at 0.50 V; NC-4 and NC-5 lanes are not bit-exact under clock noise; the top run uses behavioural banks. | Lane simulation at the roll-up clock; pipelined bank I/O; the hold fix; real macros in bank runs. |
| S5 | P0 | Cache study against the codec-off organisation. **Corrected 12 December after the author's question:** the regenerated runs on the final controller (0.87× DDR5, 0.91 to 0.92× CXL, all five design points) have every chunk compressed; the mode predictor was not on (`modes: ["Q4_64T"]` in `results/cpu_rev2_e1_m1024_bist_clamped.json`). With the predictor on there is only the 7 December matrix (NC-3, 1.00 GHz, software ratios): 0.70 / 0.86 / 0.88 / 0.81× of codec-off on DDR5 at 0.5 / 1 / 2 / 3×, and 0.80 / 1.00 / 1.01 / 0.94× on CXL; in the rescaled isolation runs 0.63× and 0.52× (unexplained). The predictor chooses between compressed and direct-mapped raw; it cannot choose the 4-way organisation with the codec off, which is the better raw mode on 18 of 21 workloads. | Run the predictor on the final controller with hardware ratios against both references; add the codec-off 4-way organisation as the predictor's raw mode and re-run; explain the isolation-run collapse. |
| S6 | P0 | GPU gain with RTL in the loop is 0.5 to 1.5% over 16 kernels; 13 run in pass-through. System runs use decode constants of 14 to 42 ns where the lane formula gives 164 ns or more for NC-1. | Reconcile the latency; state the GPU case as capacity only. |
| S7 | P0 | Power at 1 TB/s: NC-1 41 W at 0.70 V and 21.6 W at 0.50 V in 7 nm (11.9 W projected at 3 nm); NC-3 to NC-5 136 W to 6.4 kW. It is a roll-up from 2 to 4 sampled macros per design. Energy is a net saving only for NC-1 on CPU data at 0.55 and 0.50 V. | Power on full lanes as sized; decide whether NC-3 to NC-5 remain design points at 1 TB/s. |
| S8 | P0 | The abstract (fixed text) quotes software-coder ratios, 20.35 / 6.35 mm², a 0.45 V point and a replica-based margin that the current evidence does not support. The introduction has a table saying so. | A new abstract from the author. |
| S9 | P1 | Clamp evidence: one pilot macro, transistor-level simulation of one row, the 0.50 V guardband in force (+80 ps) was not the one simulated (+65 ps had an escape), row counts and yield are from a model, clamp maps from 0.55 V reused at all supplies. | Simulate the guardband in force; clamp in a routed lane; per-supply maps. |
| S10 | P1 | Signoff steps are partial: antenna not clean on any block; controller IR drop 3.60% or 4.51% depending on the report; two flip-flops fail hold by 1.8 ps at the fast corner; LVS and IR drop cover the controller, memories and two lane tiles only; no scan. | As listed. |
| S11 | P2 | Monograph leftovers: chapter 2's design-history text still uses the half-PHY sizing target as history; layout tabs in the explorer and two introduction figures draw the first-routed geometry (labelled); `diagrams_intro.py` levels diagram unused and stale; chart generators in `_work/` for chapters 1, 7 and 9 are stale (JSON edited directly). | Redraw from current layout data when exported. |

## A. Physical design and signoff

| # | P | Weakness | What closes it |
|---|---|---|---|
| A1 | P0 | The routed macros carry the weights of the NC-1 model trained on the general file corpus. They agree with the CPU- and GPU-corpus NC-1 models in 49% of entries, which is chance. No macro carries the weights of NC-2 to NC-5 or of NC-1's second head. | Weight-baked macros for all five models (in progress: `WEIGHT_BAKED_ALL5_MACROS_HANDOFF.md`). Then re-time, re-extract and re-measure power on them. |
| A2 | P0 | Lanes of NC-2 to NC-4 are assembled from copies of NC-1's matrix macro as stand-ins; NC-5's lane is not closed; NC-4's first-layer bit-serial macro was never routed. Lane tiles of NC-3 and NC-5 are smaller than the trained models in weights and memory. | Lanes rebuilt from each model's own macros, with a check of placed weight count and memory bits against the trained model. |
| A3 | P0 | No lane has been simulated with timing since the macro clock trees were rebuilt. The one NC-1 lane run was diagnostic: unrepaired macros with their clock-buffer delays zeroed. Runs after the repair annotate only glue cells, with macros as stubs. Before the repair the lanes had 47 to 389 setup and 1,120 to 4,472 hold violations at 0.70 V. | SDF gate-level simulation of each lane with the final macros, at the lane clock of each operating point. |
| A4 | P0 | The NC-1 bank passes timing simulation only at 0.34 to 0.40 GHz and only with the test bench clocked from a node inside the bank (about 1.27 ns of insertion delay, hand-set offsets). Timed from its clock pin it deadlocks. At 0.70 V and 1.20 GHz it passes 1 of 5 tests. Pass-through already fails at 0.70 GHz. | An interface timing budget (input and output delays at the bank pins), hold repair at the bank level, and a pass at the operating-point clock from the pins. |
| A5 | P0 | The NC-2 bank was rebuilt after a clock repair, has no confirmed violation count since, and failed the one simulation that completed. NC-3 bank in routing; NC-4 and NC-5 banks not started. | Close each bank; record DRC count and a pin-referenced timing simulation. |
| A6 | P0 | No routed 32-channel top level for any design point (NC-1 top is placed, 20.9 mm², routing not closed). Nothing downstream of a routed top exists: top-level timing, IR drop, LVS. | Route the top; run the listed checks. |
| A7 | P0 | Missing signoff steps on every block: LVS, antenna, electromigration, IR drop, scan/DFT, ESD, logic equivalence (none recorded for the NC blocks), slow-corner timing. All five bugs found so far were in blocks that had "closed" on zero router violations. | Add LEC and a slow corner to the per-block closing criterion; the rest at bank and top level. |
| A8 | P0 | After its clock repair the normaliser reaches 1.930 GHz at 0.70 V (ideal clock with the flow's uncertainty) or 2.025 GHz (propagated clock, no allowance). The 2.00–2.02 GHz lane clock therefore has no variation margin on that macro, and at 1.93 GHz eight NC-1 lanes fall short of the 31.25 GB/s channel. | Re-pipeline or resize the normaliser, or count 9 lanes per channel at 0.70 V. |
| A9 | P1 | Timing libraries: 8 of 9 static-timing corners are native (SLVT 0.45 V is interpolated); clocks at 0.55 V are scaled, not timed; the controller is native at 0.70 V only. Eight clock-to-Q arcs of three 4-bit flops ran without delay. 76 of 169 stock SLVT cells are marked do-not-use. | Characterise at every supply used; fix the flop arcs. |
| A10 | P1 | Every memory in the lanes and banks (copy tables, ROMs, state memory, metadata cache, beat buffer) is an outline with typed-in area, energy and leakage. The assumed outlines are 4.2 to 6.0 times denser than the 8T banks that were laid out (for an earlier chip). | Compiled or hand-hardened memories at the assumed density, extracted (the Rev-2 spec lists hardened SRAM macros; check that the lanes use them). |
| A11 | P1 | Design rules were checked with an open-source deck on a predictive kit. | Foundry deck on a real kit when one is available; say so plainly until then. |
| A12 | P3 | The NC-1 bank probe at 1.45 GHz has two records that disagree (1 of 5 in the result file, 2 of 5 in the log). | Re-run. |

## B. Circuits and variation

| # | P | Weakness | What closes it |
|---|---|---|---|
| B1 | P0 | The lane clocks of every roll-up (2.02 / 0.88 / 0.60 / 0.35 GHz) use a 3.0σ margin that relies on clamping slow rows. The macros that set the clock, the entropy coder and the normaliser, have no rows to clamp. With the replica alone at 4.8σ they reach 1.914 / 0.824 / 0.556 / 0.308 GHz, which needs 5 to 12% more lanes (9 / 19 / 29 / 51 per channel instead of 8 / 18 / 27 / 48). | Either a failure-absorbing mechanism for those macros or roll-ups at the 4.8σ replica clocks. |
| B2 | P0 | The replica path, the boot-time test, the clamp latches and the row gates are not built in any macro, and their area is in no roll-up. | Build them into the matrix macro and a lane; simulate the boot test. |
| B3 | P1 | Monte Carlo was run before the clock-tree repairs, on four of the five leaf macros and the controller. It never covered the final matrix-vector macro, the only clampable one, which fills every lane. | Monte Carlo on the final macros, the matrix macro included. |
| B4 | P1 | Variation saving, like for like: 19.7% of lanes at 0.70 V to 42.1% at 0.45 V (first macro generation), of which the replica alone gives 13.9% to 33.3%. The "above 2×" lane-count factor holds only on two macros that cannot be clamped (1.86× to 1.94× with the replica alone). The earlier 2.4× figure mixed two macro generations. | Quote the like-for-like range; re-derive on final macros (B3). |
| B5 | P1 | "1.2% and 4.0% of rows expected to fail" are 99.95%-yield quantiles from an earlier chip. Per-row failure with perfect tracking is 0.135% and 0.621%. On NC-1 a 1.2% map clamps 0 to 3 of 96 rows and two of ten maps clamp none. | Derive the clamp fraction from this design's Monte Carlo. |
| B6 | P1 | The transistor-level end-to-end transient did not pass in the sense first written, was not run at four operating points with a slow shift, and its SPICE energy reference is one of 96 output channels (3,350 transistors) scaled to 96. | A larger SPICE slice, or state the scaling wherever the number appears. |
| B7 | P1 | The 0.80 factor applied to timing-tool energy in all system models comes from one pre-repair SPICE comparison (8.22 against 10.26 pJ). On the rebuilt macro, gate-level energy is 1.08 times the timing tool at equal toggle rate; measured NC-1 lane energy is 8 to 31% above the scaled value. Three placement verdicts flip without the factor. | Drop the factor; use replayed-activity energy at every operating point. |
| B8 | P2 | Bit-serial against bit-parallel energy per weight rests on different assumed toggle rates; several circuit comparisons mix macros or supplies (latch/flop spread, 1.4×/1.8× factors, 15:4 counter delay). | Recompute on one basis each. |
| B9 | P2 | The 48 × 96 macro has 1,950 inverters for 2,547 adders (not 1,395 "only where polarities mix"), and stage 2 leaves five bits in the tallest column. The 48-macro stack has −229 ps of hold slack beside its +111 ps of setup slack. | Text corrections; fix hold in the stack. |

## C. Power and energy

| # | P | Weakness | What closes it |
|---|---|---|---|
| C1 | P1 | "Stimulus-based" lane energy (3.96 / 4.46 pJ/bit at 0.70 V) is a sum of 12 separate macro simulations of 80 cycles each, plus an assumed memory term (8.0%) and a wire term. The vectors are a software approximation computed from the general-corpus model: four of eight context bytes are read at the wrong distances, threshold and scale are per matrix, candidate votes are left out. It is not a lane simulation and not a corpus measurement. | Activity from a lane-level gate simulation driven by the bit-exact model on corpus pages, with the weight-baked macros. |
| C2 | P1 | Only NC-1 has replayed-activity energy, at 0.70 and 0.50 V. NC-2 to NC-5 use planning constants (11.2 / 28.5 / 104 / 347 pJ/bit) that assume zero-activation savings and, for NC-3 to NC-5, skipping of all-zero 32-channel groups. No lane contains that gating. The macros placed in those lanes sum to 13.6 / 29.5 / 135 / 447 pJ/bit before memory and wiring. | Implement the gating or remove it from the numbers; measure each design point. |
| C3 | P1 | The lane energy figures are at 2.00 GHz, a clock the repaired normaliser does not meet (A8). | Re-measure at the closed clock. |
| C4 | P2 | Break-even (2.22 pJ/bit) uses NC-1's ratio on workloads seen in training; held out it is 1.86 pJ/bit and the 0.50 V point is 2% above it. The 4.0 pJ/bit HBM interface energy has no cited source, and the condition has no term for the higher toggle rate of compressed data on the pins (20% to 2.2× in the literature). | A vendor figure for interface energy; measure toggle rate of the coded stream. |

## D. Microarchitecture and controller

| # | P | Weakness | What closes it |
|---|---|---|---|
| D1 | P0 | "32 banks carry 1 TB/s" holds for pass-through beats in RTL only. Compressed traffic reaches 570–666 GB/s write and 764–846 GB/s read at 4 KB, and 410–447 / 546–578 GB/s at 512 B, all assuming a 1.20 GHz controller. N-way interleaving does not restore it: 0.50–0.59 TB/s write, 0.67–0.78 read at 4 KB. | Rev-2 controller with concurrency (in progress: `UNIFIED_REV2_CONTROLLER_SPEC.md`, 32 outstanding requests per channel); then re-measure in RTL and in layout. |
| D2 | P0 | No lane or bank simulation compresses and restores data. The codec in controller and bank tests is a stand-in that XORs a mask and emits a fixed number of beats, with size set from the general-corpus mean. Encoder and decoder agreement with the trained model is unchecked in hardware. | Bit-exact encode/decode round trip on corpus pages at lane and bank level. |
| D3 | P0 | The decode-time model assumes a block advances on every clock, and that a 4 KB block is decoded by eight lanes in parallel. The RTL sends a 4 KB block to one lane: 1,031 ns against the model's 144.5 ns. A lone block could take up to 16 times longer. Every system model pairs whole-block 4 KB ratios with the parallel latency (the two differ by 0.03 to 0.11 bpb). | Either implement the eight-way split and score compression with eight 512 B streams, or use single-lane latency. The Rev-2 spec drops 4 KB mode, which removes the question but changes every 4 KB result. |
| D4 | P1 | The system models' controller is three to four times faster than the controller RTL. At RTL rates the capacity-regime bandwidth of 1.04× / 1.01× would be about 0.93× / 0.83× (auditor's arithmetic, not simulated). | Co-simulate the system model with the RTL (in progress: Verilator co-simulation tasks). |
| D5 | P1 | Allocator: the RTL has a threshold and an alert, no relocation engine. The 2.46× CXL result, the GPU thresholds and the "net capacity with the allocator of the RTL" assume a size-class allocator. | Size-class allocator in the controller (in progress: `CTRL_ZSMALLOC_AND_NWAY_GLUE_HANDOFF.md`); atomic relocation is still undesigned. |
| D6 | P1 | A bank with more than one controller, and a channel with two banks (bandwidth regime), are not placed. The glue macros are routed alone. The controller "4.8σ" clocks assume the unbuilt replica; with a conventional margin N would be 3, 4 and 9. | Place the interleaved and stacked banks (listed in `reports/SIGNOFF_SYNC_CHECKLIST.md`). |
| D7 | P1 | Roll-up areas are constants with no recorded formula (18.3 mm² for NC-1 against 20.35 mm² for 32 routed banks and 20.94 mm² for the placed top). For NC-4 and NC-5 the roll-up is at or below the area of the placed lane tiles alone. | Roll-ups computed from layouts, per design point. |
| D8 | P1 | Hash memory costs one write and one read per head per byte (eight heads), not one per byte. State memory of NC-3 to NC-5 omits the convolution delay line. Embedding tables in the hardware plans are smaller than the models' dimensions imply and the two are not reconciled. | Reconcile memory bits against the models. |
| D9 | P2 | Automatic mode selection does not exist; the 1.11× IPC assumes the best mode per workload chosen after the run. | Mode predictor (requested in the architecture session), evaluated without hindsight. |
| D10 | P2 | Metadata-cache hit rate is quoted without the coverage that makes it true; controller rates mix burst counts from two corpora (764/570 GB/s from the general corpus, about 802/614 on the CPU memory corpus). | One corpus throughout. |

## E. ML and compression

| # | P | Weakness | What closes it |
|---|---|---|---|
| E1 | P0 | Compression numbers are software arithmetic-coder sizes with no decode pass. The hardware coder is a division-based range coder with probabilities in 64ths, which bounds NC-1 at about 0.77 bpb per byte; its cost was not measured. NC-3 to NC-5 were scored with a 256-way softmax while their hardware roll-ups assume the nibble softmax and coder laid out for NC-1. Embedding tables are not integer in scoring. | Bit-exact model of the hardware encoder and decoder in the scoring loop, round trip on every test page. |
| E2 | P1 | Held-out results are much weaker than seen ones: CPU 4 KB 1.87–2.19× against zstd −19 at 2.26×, so no point beats zstd −19 on the mean, and wins are 5 to 9 of 20 workloads. GPU held out: NC-3 to NC-5 lead narrowly (1.35–1.37× against 1.33×), NC-1 and NC-2 trail. NC-5 generalises worse than NC-4. Weights are fixed at design time, so an unseen workload gets the held-out ratio. | Broader training corpora from many systems; decide what must stay programmable after fabrication. |
| E3 | P1 | The headline system results (1.70× / 1.94× bandwidth, −25% energy) were simulated only with compressed sizes of seen workloads. Held out, pin amplification is 1.85× (NC-1) and 2.14× (NC-3), against 2.09× for zstd −3 and 2.24× for zstd −19. | Re-run the system models with held-out sizes and report both. |
| E4 | P2 | Baseline framing: zstd is charged 9 bytes per block against 2 or 4 for the design points; with equal headers NC-1's held-out 512 B lead disappears and NC-2 is level or behind. Wins are counted against zstd without a dictionary. LZ4 and zstd-class compressors exist as hardware; a hardware codec at the level of zstd −3 (2.11×) beats NC-1 and NC-2 held out at 4 KB. An exponent Huffman code of the DFloat11 kind matches NC-4 and NC-5 on LLM weights (1.46×) and beats all five on KV cache (1.38×). | Equal framing; a dictionary baseline; a costed hardware LZ baseline. |
| E5 | P2 | Showcase ratios (9× to 56× on a columnar database) hold for seen workloads; held out the same pages give 3.9× to 5.9×, below zstd −3 (6.8×). Trivial pages (29% of the kept workloads) are left to a bypass that exists only in the simulator. | Report held-out showcase numbers; implement the bypass. |
| E6 | P2 | Single training run per model, no seeds on the final ladder. Several ablations are uncontrolled or on a different corpus: MinGRU against GRU (the arm also added a convolution), the top-K attention ablation (all arms keep 12 recent bytes), nibble against 256-way (unequal sizes), the 0.050 bpb cost of two bytes per step (smallest of several, not on the NC-1 family), the 65% sparsity cost (not re-measured on the final models). No ablation removes the hash memory from NC-3 to NC-5 on the memory corpora. | Repeat runs; controlled ablations on the final models and corpora. |
| E7 | P2 | Fault training is not free everywhere: 0.034 bpb worse on the binary suite for one variant and no better at 512 B. Clamp tolerance was measured on software models, not on the laid-out weights. | Re-measure on baked weights. |
| E8 | P3 | Corpus details: two CPU workloads have 39 and 51 test pages; in two LLM workloads the weights are a 256 KB sample repeated; one workload's 3,684 non-trivial pages reduce to 195 unique; the GPU random-number control is partly compressible. | State in the corpus tables. |

## F. System evaluation

| # | P | Weakness | What closes it |
|---|---|---|---|
| F1 | P1 | No 3 nm implementation exists. Every 3 nm result uses two scaling constants (area 0.312) on 7 nm numbers. The abstract's 6.35 mm² and all "projected" system results depend on it. | Keep "projected"; a 3 nm-class kit run of at least the NC-1 lane. |
| F2 | P1 | The codec enters each system model as constants (ratio, latency, energy, area). No full-system simulator was checked on the compressed path against a second simulator. Each simulation point is a single run. | RTL co-simulation (in progress); a second simulator on the compressed path. |
| F3 | P1 | GPU cluster results are threshold crossings in an analytical model, with margins of 2.4 to 59.7 GB against limits of 134 to 1,048 GB. The bandwidth constant 0.6181 is a mean over four of eight synthetic kernels with two shares raised to a floor (0.56 without the floor, 0.50 over all eight). Rows below 0.70 V carry another operating point's speed: −24.4% energy becomes about −16% and 1.28× throughput about 1.21× with simulated gains. | Cluster results reproduced in cycle-level simulation; one measured constant per operating point. |
| F4 | P1 | Baselines also clear the cluster thresholds. Llama-3-70B on one GPU: zstd −3 and DFloat11 fit as well; BPC and HyComp miss by 3.2 GB. Training on 8 GPUs: BPC, HyComp, zstd −3 and both Buddy variants as run (on ratios borrowed from CPU data; with GPU-corpus ratios BPC and zstd −3 return to 16). The "weight-only" software coder is modelled with a compressed KV cache. The 405B claim has no uncompressed 16-GPU run. The abstract's "classical hardware codecs fail to clear multi-GPU capacity cliffs" is not supported as written. | Baselines on GPU-corpus ratios throughout; reword the claim. |
| F5 | P1 | CPU: every fixed mode is below 1.0× with the working set in HBM (0.94×); 1.11× needs hindsight (D9); LZ4 or zstd −3 as the codec gives 1.10× under the same choice. The 2.46× with CXL is a capacity effect with uniform access (1.76× and 2.04× skewed) and zstd −3 with an idealised 300 ns decode gets 1.96×. Without a cache of decompressed blocks a CPU falls to 0.14× (4 KB) or 0.45× (512 B). | The block cache, mode predictor and lazy compression now being simulated (CPU DRAM-cache reports of 7 December); fair baselines with the same cache and finite miss buffers. |
| F6 | P1 | In the only bandwidth sizing that has layout behind it, delivered bandwidth is 1.01–1.04× uncompressed (0.77× at 0.45 V, 0.87–0.88× in the base die). | Bandwidth-regime banks in layout (D6). |
| F7 | P2 | The GPU kernel simulator covers 6 of 132 SMs and 2 of 48 channels with a 256 KB second-level cache; recorded traces disagree with the synthetic kernels on most kernels (NC-1 mean 1.10× recorded against 1.17× synthetic, behind BPC at 1.12×); 80 of the first 200 runs were not repeated with corpus ratios. | Larger slice; recorded traces as the primary set. |
| F8 | P2 | Capacity-normalised energy (−38%) uses the arithmetic-mean capacity gain; with the harmonic mean it is −33%. The −25% belongs to one design point at a projected 3 nm; at 7 nm the same design saves 3.9%. | Quote both; state the node. |
| F9 | P2 | Package floorplans, die-edge densities, the 80 mm² returned to the GPU die and the bandwidth-regime bill of materials are estimates from public figures. No package or interposer was laid out; no thermal simulation was run for the base die (the 20 W limit is assumed). The reference areas (16 mm² PHY, 50–70 mm² base-die logic, chiplet envelope) have no cited source. | Cited or vendor reference areas; a package-level layout; a thermal model of the stack. |
| F10 | P2 | Not designed anywhere: error correction over variable-length bursts, poison propagation, atomic relocation as the host sees it, scheduling of variable-length bursts with refresh, write-to-read data integrity checks in the system simulators. | Design and verify each in RTL. |

## G. Claims in the abstract that the evidence does not yet support as worded

1. "Every design point is taken through a full pre-silicon ASIC signoff flow": the flow was applied to all five and
   closed for none (A1–A7).
2. "beating ... zstd −19" on CPU: true on seen workloads for NC-2 to NC-5 (NC-1 is level at 4 KB); false on held-out
   workloads at 4 KB (E2).
3. "sustains 1.70–1.94× effective bandwidth", "−25% energy": seen sizes, model controller, projected 3 nm (E3, D4, F1).
4. "Classical hardware codecs fail to clear multi-GPU capacity cliffs": several clear them in the same model (F4).
5. "2 → 1 GPU, −24.4%" and "1.28×": analytical model with a borrowed speed (F3).
6. "GPU-bound softmax Transformers": prior neural compressors include recurrent networks and CPU context mixers.
   "Plateau far below 2×": true on this corpus; published figures for some classical schemes are higher on theirs.
7. "20.35 mm² per TB/s routed": 32 copies of one routed bank, which does not yet pass timing simulation at its clock
   (A4); the routed top does not exist (A6).

## H. Stand-in and scaled numbers still in headline results

General-corpus weights in all macros (A1); NC-1 macros standing in for NC-2 to NC-4 (A2); memory outlines (A10);
3 nm scaling constants (F1); 0.80 energy factor (B7); planning-constant energies for NC-2 to NC-5 (C2); roll-up area
constants (D7); stand-in codec in controller tests (D2); 0.6181 bandwidth constant (F3); CPU-data ratios for GPU
baselines (F4); assumed reference areas, interface energy, link latency and energy, thermal limit (C4, F9).

## I. To update in the monograph as blocks close

Kept with the hardware sessions' tracker in `reports/SIGNOFF_SYNC_CHECKLIST.md`. From the monograph's side:
status table in Chapter 1 and ledger in Chapter 7; roll-up tables in Chapters 1 and 4 and the appendix; lane clocks
and lane counts everywhere (B1, A8); energy columns (C1–C3); the controller sections and every 4 KB result if the
Rev-2 controller drops 4 KB mode; CPU results once the block cache and mode predictor are in the RTL co-simulation;
abstract wording (G).

**Agreed plan (7 December).** Once all five design points are closed, do one sweep over every number in the monograph
and explorer against the final reports, and rerun all architecture simulations (CPU, GPU kernel, cluster, energy) on
the closed designs' timing, energy and controller. Until then the system chapters keep the first controller's model
and hand-adjusted figures are marked as arithmetic (for example the cluster energy saving, 24.4% in the abstract,
about 21 to 22% with the second-pass codec energy). The bit-cell read-stability problem (B11) is with the custom
circuits lead; memory area and energy are provisional until it is resolved.
