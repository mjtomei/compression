# Hardwired Ternary Neural Silicon & Inline HBM Memory Compression

A bottom-up hardware–software co-design program spanning machine learning and custom circuits. We include hardware designs for low-cost-attention transformers closed in ASAP7 with workflows for customizing algorithms given an application set and verifying the impact in architectural simulation. These designs also suggest waferscale metal-mask and via reprogrammable designs which improve energy efficiency by many orders of magnitude relative to existing hardware for LLM inference.

## Papers

| Paper | Result | Outline |
|---|---|---|
| [**1. Inline Ternary Neural Memory Compression for HBM3E, HBM4, and CXL Systems**](https://mjtomei.github.io/compression/reports/HBM_Compressor_Paper_Outline.html) | Application-targeted ternary codecs (NC-1 to NC-5) deliver 2.13×–3.26× CPU / 1.35×–1.56× GPU compression at full line rate (1.0–1.5 TB/s per HBM stack, 128 GB/s over CXL 3.0) in a closed 0-DRC 7 nm ASAP7 design, achieving up to 3.90× CPU / 1.18× GPU speedups and 2× LLM GPU consolidation. | [file](reports/HBM_Compressor_Paper_Outline.html) |
| [**2. Constant-Attention Hardwired Ternary Waferscale Language Models**](https://mjtomei.github.io/compression/reports/Waferscale_LM_Paper_Outline.html) | Extends hardwired ternary waferscale inference to constant-memory, low-cost attention, with preliminary 0.6B results suggesting a projected 70×–150× prefill / 300×–1,000× decode energy advantage over GPUs. | [file](reports/Waferscale_LM_Paper_Outline.html) |
| [**3. Near-Threshold Hardwired Ternary Computing in 7 nm FinFET**](https://mjtomei.github.io/compression/reports/Circuits_Paper_Outline.html) | A 0.50 V 1-fin 7 nm toolkit beating bit-serial by 4.6×–10.2× in area/throughput, with an error-tolerant design achieving 99.95% yield at 15%–25% lower area and 1,818 TOPS/W pre-silicon (FP4-equivalent). | [file](reports/Circuits_Paper_Outline.html) |
| [**4. Zero-Parameter BSIM-Verified Analog CMOS MLPs**](https://mjtomei.github.io/compression/reports/Analog_CMOS_Paper_Outline.html) | Learned transistor-level networks that, in simulation, Pareto-dominate the best published MNIST accelerators (130 nm–10 nm and FPGA) on energy, latency and accuracy: up to 99% in a closed 130 nm design, down to 75.5 pJ / 14.0 ns in a zero-DC design. Code, layouts and SPICE signoff are in [mjtomei/transistor](https://github.com/mjtomei/transistor). | [file](reports/Analog_CMOS_Paper_Outline.html) |

## Repository

- **Map and signoff reports:** [`REPO_MAP.md`](REPO_MAP.md) · [`SIGNOFF_REPORTS.md`](SIGNOFF_REPORTS.md)
- **First principles ethical grounding for AI work:** [Coherence and Machine Minds (PDF)](https://github.com/mjtomei/coherence/blob/main/magazine/Coherence-and-Machine-Minds.pdf) ([`mjtomei/coherence`](https://github.com/mjtomei/coherence))
