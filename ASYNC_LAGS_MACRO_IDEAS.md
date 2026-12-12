# Locally Asynchronous (`LAGS`) Macro Ideas — Deferred Future Exploration

> **Status: DEFERRED (Future Optimization — Post-Baseline Design Review)**
> Do **not** complicate the initial synchronous `HashFormerV3` (`W1.58 × A4 + ReLU²`) RTL/macro baseline with asynchronous circuits yet. First finish and verify the clean synchronous baseline end-to-end; then benchmark each idea below individually in SPICE (`ngspice 42`) and P&R (`OpenROAD`) so we only adopt ideas that prove a measurable area, energy, or speed win in simulation.

---

## Core Concept: What Does "Locally Async, Globally Sync (`LAGS`)" Mean?
In a normal (**synchronous**) chip, one global clock ticks every single register on the chip in lockstep. That is easy to design and verify, **but** at low voltage (`0.45 V`):
- The global clock tree burns ~25–35% of total chip power.
- Every block has to run slow enough for the single slowest transistor corner on the entire chip (wasting 2–3× margin).
- Every block runs even when its inputs are zero.

**`LAGS` (Locally Async, Globally Sync)** keeps the **top-level chip 100% synchronous** (so standard tools like OpenROAD still time and route between layers cleanly), while allowing the *inside* of a small self-contained macro to run on its own local "done → start next step" trigger instead of waiting for a global fast clock.

---

## 4 Candidate Locally-Async Macro Ideas (To Benchmark Later)

### 1. Locally Self-Timed Bit-Serial `A4` (`4` Bit-Planes on One `47T` `M4` Macro)
- **Plain-English idea:** Instead of wiring all `4` bits of every `INT4` activation in parallel (`4×` wires and `4×` parallel `M4` macros), send 1 bit at a time (`bit 0 → bit 1 → bit 2 → bit 3`) through **one** 1-bit `47T` `M4` macro, adding each result into a tiny 1-bit shift-and-add (`28T` carry-save) accumulator.
- **Why local async helps:** `M4` StrongARM already outputs a differential pair (`out_p, out_n`) that tells you the *exact picosecond* it finishes (`done = out_p ^ out_n`). That `done` wire triggers the next bit-plane locally — no global `1.6 GHz` clock tree needed!
- **Potential win:** `~3–3.5×` smaller macro area, **`4×` fewer activation wires** (fixes OpenROAD routing congestion), and `~0.9–1.1 ns` per 4-bit token at `0.7 V` (`~1.3–2.8 ns` at `0.45 V`).
- **Risks to verify in SPICE/P&R:** Area/energy of the local 4-step shift-accumulator & handshake latches; verifying `M4` StrongARM noise margin at `0.45 V`.

### 2. Zero-Skip & Leading-Zero Early-Exit on `w2` (`97.5%` Exact `ReLU² == 0`)
- **Plain-English idea:** In `HashFormerV3`, **`96.5–97.8%`** of activations entering FFN `w2` are literally `0`. A tiny local NOR gate checks if all `k` inputs to a macro are `0`; if so, the macro never fires its local precharge/eval pulse (**0 switching energy**). If the biggest number in the group is `1` (`001`) or `2–3` (`01x`), an MSB check stops after `1` or `2` bit-pulses instead of `3–4`.
- **Potential win:** **`~10–30×` lower dynamic energy in `w2`**, with zero global clock-gating skew.
- **Honest caveat:** Cuts **energy** directly, but does *not* speed up worst-case layer latency (because at least one active group in a wide layer will still have a large value needing all 3–4 bits).

### 3. Self-Timed `M4` Precharge-to-Eval Handshake (`0.45 V` PVT Tracking)
- **Plain-English idea:** At near-threshold `0.45 V`, transistor speed shifts `2–3×` with temperature and manufacturing variation. Rather than picking one worst-case slow global clock period for `M4`, let `M4`'s own completion pair (`out_p ^ out_n`) end the evaluate phase and immediately start precharge.
- **Potential win:** Eliminates `2–3×` worst-case PVT timing padding inside the macro and improves `0.45 V` yield.
- **Risks to verify in SPICE:** Corner-case metastability when the differential input voltage is near `0 mV` (must add a tiny timeout/bias guard so a tied input cannot stall the handshake).

### 4. Self-Timed Carry-Completion Adder (CCA) & Dummy-Bitline SRAM Sense Amps
- **Final CSA-to-binary adder (`CCA`):** Standard ripple adders are tiny (`1×` area) but slow (`O(W)` worst-case carry); fast parallel adders (Kogge-Stone) are `3×` larger. A self-timed Carry-Completion Adder keeps `1×` ripple area while finishing in average carry length `O(log₂ W) ≈ 3–4` gates.
- **SRAM sense amps (`Hash SRAM` & `Copy4H`):** Standard industry practice — a dummy bitline column fires the sense amp at the exact moment the bitline voltage swings enough, tracking `0.45 V` PVT corners automatically. In `Copy4H`, a self-timed tag miss (~`57%` on `dickens`) can also abort driving the downstream scatter path immediately.

---

## What Should Stay Strictly Synchronous
- **Global inter-layer boundaries** (`L0 → L1`, `Rec → Par`, `RMSNorm` barriers, and `binary_ac_codec`) — keeps OpenROAD static timing analysis (STA), multi-stream (`B = P`) pipelining, and verification simple.

---

## Verification Gate (Before Adopting Any Idea Above)
Before adopting any of these into the main silicon spec, each candidate must beat the verified **synchronous `F3` (`A4 + UINT3 ReLU²`)** baseline on:
1. **`ngspice 42` corner sweeps (`0.7 V` & `0.45 V`, `±15 mV` offset, zero-input metastability check)** — `err = 0`.
2. **Real `OpenROAD` post-P&R area (`µm²/MAC`), total energy (`fJ/MAC` incl. handshake/glue), and latency (`ps/token`)** driven by real consecutive `HashFormerV3` activations (`HashFormerV3_6.7M_A4_Universal_1.5GB.pt` / `8.5M_IsoArea`).
