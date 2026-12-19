# Scheduling a Mali-G610 int8 shader loop

This example uses Slothy on the Valhall instruction subset used by the
micro-root RK3588 Mali-G610 int8 dot shader. The architecture parser covers
the shader's scalar adds, 32-bit loads and store, `IDPADD.v4s8`, and branch
syntax. The loop body is scheduled independently; the runner then restores
the fixed branch and store and recalculates the branch offset before Mesa
encodes all Valhall words.

Run from the Slothy checkout:

```sh
PYTHONPATH=. .venv/bin/python examples/opt/valhall/mali_int8/schedule.py \
  /path/to/mesa/src/panfrost/compiler/valhall
```

The output `int8_shader.zig` is a candidate shader word array. The example's
G610 model gives loads a two-cycle result latency, dot-product accumulate a
four-cycle result latency, one load/store issue slot, and one arithmetic issue
slot. Those per-instruction values remain uncalibrated assumptions.

The Orange Pi 5B ran one warmup and 25 checked samples at 198 MHz. Full-call
latency was 5,110–5,404 24 MHz timer ticks, with a median of 5,229 ticks
(217.875 us) and a median absolute deviation of 42 ticks (1.75 us). The timed
scope includes input staging, cache maintenance, CSF submission, and completion
wait; it does not isolate shader execution. Slothy's dependency self-check
passes, but the architecture has no emulator. See `board_calibration` in
`slothy/targets/valhall/mali_g610.py` for the recorded reference.

Keep this end-to-end measurement separate from instruction latencies. The
measured shader used `LOAD A, ADD pointer A, LOAD B, DEC loop count, ADD
pointer B, IDPADD` in its loop body. The generated schedule may legally move
independent instructions differently; only the recorded order has this board
measurement.

Next, run the same input through 1, 2, 4, 8, 16, and 32 dot-loop repetitions
inside one CSF submission, with one input staging step per sample. Fit
`ticks = fixed call cost + per-repetition cost`. The slope will provide a
useful estimate of GPU work while holding launch and input staging nearly
constant, giving evidence to refine the load and `IDPADD` assumptions.

The loop-body order measured on the board is:

```asm
LOAD.i32.unsigned.slot0 @r8, r0, offset:0
IADD_IMM.i32 r0, r0, #0x4
LOAD.i32.unsigned.slot1.wait01 @r9, r2, offset:0
IADD_IMM.i32 r44, r44, #0xffffffff
IADD_IMM.i32 r2, r2, #0x4
IDPADD.v4s8 r6, r8, r9, r6
```
