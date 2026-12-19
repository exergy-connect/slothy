#
# SPDX-License-Identifier: MIT
#

"""
Experimental Cortex-A76 model for the RK3588S big cores (Orange Pi 5B).

The Neoverse N1 is derived from the Cortex-A76, so this target reuses the
experimental N1 model for its execution units and for every instruction
it does not override. The overrides cover the FP32 and FP16-widening
NEON forms used by the Whisper projection and weighted-sum kernels.

Values marked "measured" come from hot-cache probes on core 7 of one
Orange Pi 5B (MIDR 0x414fd0b0): one dependent chain estimates recurrence
latency, eight independent chains estimate reciprocal throughput.
The measured values are throughput observations. Latencies not marked
"measured" follow the N1 model and the LLVM Neoverse N1 schedule.
"""

from slothy.helper import lookup_multidict
from slothy.targets.exceptions import UnknownInstruction
from slothy.targets.aarch64 import neoverse_n1_experimental as n1
from slothy.targets.aarch64.aarch64_neon import (
    find_class,
    is_neon_instruction,
    Ldr_Q,
    Ldp_Q,
    s_ldr,
    s_ldp_with_inc,
    vfmla_4s,
    vfmla_lane_4s,
    vfcvtl_4s,
    vfcvtl2_4s,
    vsdot_4s,
    vsdot_lane_4s,
    vaddp_4s,
    vmov_h_lane,
    vscvtf_4s,
    fcvt_s_h,
    fmul_s,
    vfmul_lane_4s,
    s_ldr_with_postinc,
    h_ldr_with_postinc,
)

issue_rate = 4
# LLVM's cortex-a76 entry uses an older core's schedule (FMLA latency 10).
llvm_mca_target = "neoverse-n1"

ExecutionUnit = n1.ExecutionUnit


def add_further_constraints(slothy):
    # The N1 model limits NEON instructions to two of four issue slots.
    # Loads into vector registers dispatch to the two load pipes instead,
    # so only NEON data processing is restricted here. Units bound the rest.
    if slothy.config.constraints.functional_only:
        return
    slothy.restrict_slots_for_instructions_by_property(
        lambda t: is_neon_instruction(t) and not t.is_load(), [0, 1]
    )


def has_min_max_objective(config):
    _ = config
    return False


def get_min_max_objective(slothy):
    _ = slothy


fmla = (vfmla_4s, vfmla_lane_4s)
widen = (vfcvtl_4s, vfcvtl2_4s)
# Q8_0 products. Estimates from the Neoverse N1 software optimization guide
# (SDOT on both V pipes, latency 2; conversions on V0, latency 3), not yet
# measured on the RK3588S.
dot = (vsdot_4s, vsdot_lane_4s)
convert = (vscvtf_4s, fcvt_s_h)
scalar_loads = (s_ldr_with_postinc, h_ldr_with_postinc)

execution_units = {
    fmla: ExecutionUnit.V(),
    # Single pipe: a dependent FCVTN/FCVTL pair takes 8 cycles and eight
    # independent pairs take 4 cycles per pair (measured). The two-row
    # decoder block with 16 conversions measured about 34.5 cycles.
    widen: ExecutionUnit.V0(),
    (Ldr_Q, Ldp_Q, s_ldr, s_ldp_with_inc): ExecutionUnit.LSU(),
    dot: ExecutionUnit.V(),
    convert: ExecutionUnit.V0(),
    (fmul_s, vfmul_lane_4s): ExecutionUnit.V(),
    scalar_loads: ExecutionUnit.LSU(),
    # N1 guide: ADDP and INS on either V pipe, latency 2.
    (vaddp_4s, vmov_h_lane): ExecutionUnit.V(),
}

inverse_throughput = {
    fmla: 1,  # 0.503 cycles with eight chains on two pipes (measured)
    widen: 2,  # 4.0 cycles per FCVTN + FCVTL pair (measured)
    Ldr_Q: 1,  # 0.503 cycles, aligned (measured)
    Ldp_Q: 3,  # 1.403 cycles at offsets 0 and 16 (measured, rounded up)
    s_ldp_with_inc: 2,  # 1.003 cycles (measured)
    s_ldr: 1,
    dot: 1,
    convert: 1,
    (fmul_s, vfmul_lane_4s): 1,
    scalar_loads: 1,
    (vaddp_4s, vmov_h_lane): 1,
}

default_latencies = {
    fmla: 4,
    widen: 4,  # half of the measured 8-cycle FCVTN -> FCVTL chain
    (Ldr_Q, Ldp_Q, s_ldr, s_ldp_with_inc): 4,  # relaxed, as in the N1 model
    dot: 2,
    convert: 3,
    (fmul_s, vfmul_lane_4s): 3,
    scalar_loads: 4,
    (vaddp_4s, vmov_h_lane): 2,
}


def _lookup(table, inst):
    try:
        return lookup_multidict(table, inst, find_class(inst))
    except UnknownInstruction:
        return None


def get_latency(src, out_idx, dst):
    # Accumulator chains forward in 2 cycles (measured for vector and
    # by-element FMLA). Multiplicand inputs see the full latency.
    if (
        isinstance(src, fmla)
        and isinstance(dst, fmla)
        and src.args_in_out[0] == dst.args_in_out[0]
    ):
        return 2
    latency = _lookup(default_latencies, src)
    if latency is None:
        return n1.get_latency(src, out_idx, dst)
    return latency


def get_units(src):
    units = _lookup(execution_units, src)
    if units is None:
        return n1.get_units(src)
    return units if isinstance(units, list) else [units]


def get_inverse_throughput(src):
    value = _lookup(inverse_throughput, src)
    if value is None:
        return n1.get_inverse_throughput(src)
    return value
