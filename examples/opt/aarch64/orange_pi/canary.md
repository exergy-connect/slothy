# Case study: Canary-1B v2 on the Orange Pi 5B

This case study records an end-to-end optimization of Canary-1B v2 on the
RK3588S in the Orange Pi 5B. It uses the Slothy-scheduled Q8_0 matrix tile
developed in the adjacent `micro-root` project to show both where instruction
scheduling helped and what Slothy would need to model to make this workflow
more direct.

The measurements are from 2026-12-19. They are case-study evidence, not a
portable performance promise: board clocks, cooling, memory placement, and
the exact benchmark build affect the results. See the [benchmark
implementation](https://github.com/untool-ai/micro-root/blob/main/src/canary_bench_engine.exergy.zig),
[Orange Pi results and tile comparison](https://github.com/untool-ai/micro-root/blob/main/docs/orange-pi-canary.md),
and [Slothy tile generator](https://github.com/untool-ai/micro-root/blob/main/tools/slothy/q8_tile.py)
for source context.

## Workload and machine

Canary-1B v2 is an encoder-decoder speech model. The benchmark uses the
Q8_0 GGUF checkpoint and fixed 16 kHz LibriSpeech clips. On the Orange Pi 5B,
the RK3588S combines four Cortex-A55 efficiency cores and four Cortex-A76
performance cores. The measured path is native AArch64 CPU inference; this
case does not use the Mali GPU or the RK3588 NPU.

Each clip is warmed up, then timed five times. The benchmark checks the
reference transcript and token hash as well as arithmetic equivalence for
optimized kernels. The principal clip, `reference-en`, contains 4.225 seconds
of audio and produces 21 tokens. `reference-en-3575` contains 3.495 seconds
and produces 18 tokens. Every row below passed both transcript and token-hash
checks. The per-kernel reference checks also preserve the original FP32
arithmetic order, so these speedups do not trade numerical behavior for
throughput.

## Optimization path

The work proceeded from broad parallelism to targeted kernels. For the
`reference-en` clip, the measured medians were:

| Step | ASR total | Audio encoder | Change |
|---|---:|---:|---|
| One A55 | 20.203 s | 13.936 s | Single-core baseline |
| Eight cores | 2.685 s | 2.236 s | Parallelize independent work over all cores |
| Parallel encoder attention | 1.733 s | 1.291 s | Assign attention head/query rows across cores |
| Parallel subsampling | 1.464 s | 1.016 s | Partition convolution output rows |
| Parallel Conformer work | 1.114 s | 0.667 s | Distribute module convolution, SiLU, and layer-norm frames |
| Slothy Q8_0 2×4 tile | 1.044 s | — | Schedule the feed-forward matrix product |
| Parallel log-mel | 0.999 s | 0.614 s | Partition feature extraction by frame (initially Zig tile) |
| Slothy tile with vector scales | **0.958 s** | **0.572 s** | Reduce per-block scale loads and multiplies |

The large initial reduction comes from running on all eight cores, rather than
from instruction scheduling. The later stages make the encoder roughly 3.9×
faster than the single-A55 baseline, while end-to-end latency improves about
21×. By the final measurement the encoder dominates total latency; the
feed-forward matrix products remain its largest individual component.

The table is a staged ladder, not a factorial experiment: each row includes
the preceding changes, so differences should be read as the observed
incremental effect in this sequence. The last tile also speeds up projections
in attention and the Conformer convolution module. In an isolated A76 tile
comparison, the vector-scale schedule reduced feed-forward time from about
368 ms to about 352 ms for `reference-en`; with parallel log-mel enabled the
end-to-end comparison was 998.9 ms for the Zig tile and 957.8 ms for the
vector-scale tile. The final 0.958 s measurement is the best staged result.

## What Slothy contributed

The Q8_0 kernel computes two output rows by four input columns at a time.
The generated assembly replaces repeated per-block address arithmetic with
post-increment loads and lets Slothy reorder the independent loads, integer
dot products, scale conversions, and floating-point accumulation. The
compiler's initial form used 82 instructions in the relevant tile; the
hand-shaped scheduled kernel uses 62. The benchmark selects A55 or A76 code
by core MIDR, since their preferred schedules differ.

On the A76, the measured medians for the `reference-en` feed-forward were
approximately 375 ms for the Zig implementation, 403 ms for plain assembly,
368 ms for Slothy-scheduled assembly, and 370 ms for the software-pipelined
schedule. This is a useful result for Slothy: the instruction order matters
enough to make otherwise equivalent assembly faster than both its plain
assembly form and the compiler-generated baseline. Software pipelining did
not help this kernel; the model estimated 49 cycles per block on A55 and 30
on A76, versus 48 and 28 without pipelining, and the board measurements
confirmed no gain.

The vector-scale variant transposes the four inputs' per-product scale
values. One vector load and two vector-by-element multiplies replace four
scalar loads and eight scalar multiplies. This layout change preserves each
product and its reduction order; Unicorn self-tests and board checks produced
identical results. The schedule model estimated 47 cycles per block on A55
and 25 on A76. Its end-to-end gain is modest because the tile is only one
part of inference, but the improvement repeats across feed-forward and
projection-heavy paths.

## What this case suggests for Slothy

The deployed tile required more than selecting a target and asking Slothy to
schedule a loop. These are concrete opportunities for Slothy enhancements,
ordered by how directly they follow from the experiment:

1. **First-class post-index and paired memory operations.** The useful source
   kernel depends on `ldr`/`ldp` post-increment addressing. Modeling their
   address update, resource use, and core-specific cost directly would avoid
   hand-preparing pointer updates and make load-form alternatives part of the
   scheduler's search.
2. **Vector/scalar transfer and lane-aware arithmetic costs.** The winning
   scale layout combines vector loads, scalar FP32 values, and vector
   multiply-by-element operations. A model that represents lane selection,
   scalar/vector conversion latency, and register pressure together could
   help compare scale layouts instead of requiring a human to provide the
   transposed representation first.
3. **More complete A76 and A55 cost calibration.** The tested A55 and A76
   timings rely on estimated instruction costs. A repeatable calibration
   workflow for load throughput, paired loads, `movi`, `sdot`, scalar
   conversions, and FP multiplies would help the model rank candidates that
   generalize to the actual RK3588 cores.
4. **AArch64 execution and assembler coverage for newer instructions.** The
   workflow needed `dotprod` support in `llvm-mc` and a MAX/Arm-compatible
   Unicorn CPU for self-tests. A documented, automated toolchain capability
   check would make such target-specific scheduling experiments easier to
   reproduce and diagnose.
5. **Measured objectives that include code shape and pipeline options.** The
   shorter 62-instruction tile was useful, but cycle estimates and on-board
   timings—not instruction count alone—decided whether a candidate won.
   Slothy could report schedule length, register pressure, resource use, and
   optional software-pipeline results together, while keeping the cost model
   and measured result clearly distinct.
6. **A repeatable benchmark hand-off.** The useful validation loop includes
   target selection on heterogeneous cores, per-kernel bit checks, fixed
   end-to-end fixtures, transcript hashes, and five-run medians. A small
   interface for exporting a candidate with its target assumptions and
   benchmark metadata would make Slothy optimization results easier to
   reproduce outside its own scheduler tests.

These are proposals, not claims that Slothy already performs these tasks
automatically. The central lesson is that instruction scheduling delivered a
real, measured gain after model-level parallelism exposed the compute-heavy
kernels, while tile layout and trustworthy target costs still required
substantial manual work.

## Reproduction notes

The adjacent project builds the native benchmark with
`zig build --build-file build.engine.zig canary-bench-orange-pi`. Its build
links the generated Q8_0 tile. The board benchmark keeps the roughly 1 GiB
checkpoint resident across payload iterations, warms up each fixture, takes
five timed runs, and reports stage medians plus reference transcript and
token-hash checks. The linked source files above document the exact kernel,
target configuration, and run procedure; this Slothy repository does not
vendor the model weights or the benchmark harness.
