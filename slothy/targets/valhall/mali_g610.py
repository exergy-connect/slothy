# SPDX-License-Identifier: MIT
"""Initial issue/latency model for the Mali-G610 shader subset.

Per-instruction values below remain scheduling assumptions, not measured
G610 pipeline data. The board calibration records a complete engine-call
measurement separately; it includes CPU staging, cache maintenance, CSF
submission, and completion wait and must not be used as an instruction cost.
"""

from enum import Enum

issue_rate = 2

# Orange Pi 5B / RK3588S, 2026-12-19. One warmup, 25 correct outputs, Mali
# at 198 MHz. Timer is 24 MHz. These figures are a whole-call reference for
# the 256-element int8 engine benchmark, not shader-only execution time.
board_calibration = {
    "device": "Orange Pi 5B RK3588S Mali-G610",
    "kernel": "signed int8 dot, 256 elements",
    "gpu_mhz": 198,
    "counter_hz": 24_000_000,
    "warmups": 1,
    "samples": 25,
    "median_ticks": 5_229,
    "mad_ticks": 42,
    "minimum_ticks": 5_110,
    "maximum_ticks": 5_404,
    "median_us": 217.875,
    "mad_us": 1.75,
    "timed_scope": "input staging + cache maintenance + submit + completion wait",
    "measured_loop_order": "LOAD A, ADD pointer A, LOAD B, DEC loop count, ADD pointer B, IDPADD",
    "reference_log": "micro-root/server/syslogs/425157444700/2026-12-19/13-40-32.log",
}


class ExecutionUnit(Enum):
    LS = 0
    ARITH = 1


def get_units(inst):
    return [ExecutionUnit.LS if inst.mnemonic in ("LOAD", "STORE") else ExecutionUnit.ARITH]


def get_inverse_throughput(inst):
    _ = inst
    return 1


def get_latency(src, out_idx, dst):
    _ = out_idx, dst
    return {"LOAD": 2, "IDPADD": 4, "IADD_IMM": 1}.get(src.mnemonic, 1)


def add_further_constraints(slothy):
    _ = slothy


def has_min_max_objective(config):
    _ = config
    return False
