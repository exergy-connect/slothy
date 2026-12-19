# Experimental RK3588S Cortex-A55 memory model

The optional `slothy.targets.aarch64.a55_memory` adapter adds address-aware
costs on top of the standard Cortex-A55 target. It is calibrated for one
Orange Pi 5B (RK3588S), one A55 core and the workloads described below.
It is an experiment, not a general Cortex-A55 model.

## Address and alignment

A `Region` describes a fixed base register, its guaranteed power-of-two
alignment, and byte offset. The adapter parses immediate offsets from supported
NEON load/store forms. Unknown addressing modes retain the underlying target
costs. The base must not move inside the scheduled region. For loops, the
alignment guarantee must hold on every iteration.

Hot LDR Q and LDP Q probes at all 64 byte offsets show a two-cycle throughput
increase when the address is not eight-byte aligned. A split Q pair is charged
once. The measurements and parser are in the Orange Pi project.

## Measured streaming profiles

`StreamProfile` uses the measured delta between a cold profile and its hot
control to distribute extra occupancy across four Q reads per stream. It keys
the calibration by stream count, prefetch distance, footprint and byte phase.
This is a fixed-workload estimate. It does not simulate cache state, requests
in flight, prefetch training or contention.

`RowTraversal` records row length, spacing between two cursors and each
cursor's displacement between calls. For measured row replays, the cost uses
the cold padded decoder block minus the corresponding repeated hot pair.
The adapter distributes this extra cost among four Q reads. Only the two
calibrated row patterns and tested offsets/prefetch distances are supported.
Lookup rejects other measured-profile combinations.

## Load ordering and spacing

Set `Config.constraints.preserve_load_order = True` to preserve the relative
order of recognized loads. The default remains false.

The optional `MemoryTarget` argument `adjacent_loads=(base_a, base_b, offset)`
adds an ordering constraint for exactly one immediate Q load from each base
at that offset. It places every other instruction outside the interval. Empty
issue slots remain possible. This rule is deliberately narrow. It reflects the
first-pair A55 observation for aligned adjacent decoder rows without inferring
general memory-level parallelism or hardware prefetch behavior.

## Limits

The load-spacing result is workload-specific. On the tested aligned adjacent
loop, the generated unconstrained schedule took about 398 cycles per block,
while the original schedule and the constrained result took about 250 and
247. L1D refills rose from about 1.23 to 2.19 per block, and backend stalls
rose from about 184 to 331. The simple pair-order constraint recovered the
measured result. It does not predict these absolute stalls.

Values are medians from a single board with repeated trials. A different
cache state, memory controller load, A55 implementation, compiler schedule
or stream pattern can change the result. Keep the adapter opt-in and validate
generated routines on the target workload.

## Cortex-A76 big cores

`slothy.targets.aarch64.cortex_a76_experimental` models the RK3588S big
cores. It reuses the experimental Neoverse N1 model and overrides the NEON
forms of the projection and weighted-sum kernels with hot-cache probes from
core 7. FMLA (vector and by element) issues on two pipes at 0.5 cycles with
a 2-cycle accumulator chain. FCVTL and FCVTL2 occupy one pipe for 2 cycles.
LDR Q costs 0.5 cycles, LDP Q about 1.4 and LDP S 1.0 across the two load
pipes. Other latencies follow the N1 model. There is no memory adapter.

For the two-row FP16 decoder block, the conversions bound the loop at 32
cycles. Software-pipelined Slothy predicts 32 cycles per block, and the board
measured about 34.5 cycles including loop control. The straight-line schedule
predicts 39 cycles because it includes pipeline fill and drain.

