#
# SPDX-License-Identifier: MIT
#

"""
Experimental RK3588 NPU projection model (Orange Pi 5B), for the rknpu
pseudo-architecture.

Execution units are the six CPU cores that pack and gather (cores 2 to 7 in
micro-root's Whisper room) and the three NPU cores. One Slothy cycle is
``tick_us`` microseconds. Each unit of work occupies its unit for its whole
duration, so latency equals occupancy.

Costs were measured on 2026-12-18 by micro-root's whisper-npu-calibrate engine
(image 38561a99df042d1c) at 1500 frames, FP16 64 x 1024 x 1024 tasks with
the NPU at 594 MHz, as medians of seven trials:

* An NPU task took 236.5 us on one core alone and 257 us per core with all
  three cores busy. The model uses the concurrent figure.
* Packing one 64 x 1024 tile, spread over six cores, cost 162 us of one core's
  time (171 us for the 4096-input projection).
* Gathering one tile and 1024-output block cost 245 us for one chunk and
  947 us for four. Two and three chunks are interpolated.

The CPU figures are aggregates over a mix of A55 and A76 cores, as the
workers share them. Phases were measured separately. When CPU work overlaps NPU
tasks, contention for DRAM bandwidth can slow both. This model does not
represent that effect, so overlapped predictions are optimistic.
"""

from enum import Enum

from slothy.targets.rknpu.rknpu_arch import pack, conv, Gather

issue_rate = 9
llvm_mca_target = None

tick_us = 10

# Microseconds of one unit's time per instruction.
cost_us = {
    pack: 162,
    conv: 257,
    Gather[0]: 245,
    Gather[1]: 479,
    Gather[2]: 713,
    Gather[3]: 947,
}


class ExecutionUnit(Enum):
    """CPU workers and NPU cores of the RK3588 Whisper projection path."""

    CPU0 = 0
    CPU1 = 1
    CPU2 = 2
    CPU3 = 3
    CPU4 = 4
    CPU5 = 5
    NPU0 = 6
    NPU1 = 7
    NPU2 = 8

    def __repr__(self):
        return self.name

    @classmethod
    def CPU(cls):
        return [getattr(cls, f"CPU{i}") for i in range(6)]

    @classmethod
    def NPU(cls):
        return [cls.NPU0, cls.NPU1, cls.NPU2]


# Bytes each instruction moves to or from DRAM. A task reads a 1024 x 1024
# FP16 weight block and a 64 x 1024 FP16 tile and writes 64 x 1024 FP32
# sums. A pack reads 64 x 1024 FP32 rows and writes the FP16 tile. A gather
# reads one 64 x 1024 FP32 block per chunk and writes one.
dram_bytes = {
    pack: 64 * 1024 * (4 + 2),
    conv: 1024 * 1024 * 2 + 64 * 1024 * (2 + 4),
    **{g: 64 * 1024 * 4 * (chunks + 1) for chunks, g in enumerate(Gather, 1)},
}

# Shared DRAM bandwidth in MB/s (None disables the constraint). Each
# instruction demands its bytes over its uncontended duration for its whole
# duration: work waits for bandwidth rather than slowing down. The value is
# what three concurrent tasks move (3 x 9,690 MB/s): the lowest capacity
# that still runs all three NPU cores. Even so, the overlapped 1024 x 1024
# projection is predicted at 3,190 us against 3,506 us measured on
# 2026-12-18 (2,480 us without the constraint). Higher capacities only
# widen the gap: contention slows work down as well as delaying it.
dram_mbps = 29070


def dram_demand(inst):
    """Bandwidth an instruction needs while it runs, in MB/s"""
    return round(dram_bytes[type(inst)] / cost_us[type(inst)])


def add_further_constraints(slothy):
    if dram_mbps is None or slothy.config.constraints.functional_only:
        return
    intervals = []
    demands = []
    for t in slothy._get_nodes():
        d = ticks(t.inst)
        intervals.append(
            slothy._NewIntervalVar(t.cycle_start_var, d, t.cycle_start_var + d)
        )
        demands.append(dram_demand(t.inst))
    slothy._model.cp_model.AddCumulative(intervals, demands, dram_mbps)


def has_min_max_objective(config):
    _ = config
    return False


def get_min_max_objective(slothy):
    _ = slothy


def ticks(inst):
    """Duration of an instruction in Slothy cycles"""
    return max(1, round(cost_us[type(inst)] / tick_us))


def get_units(src):
    # Any one of the listed units.
    return ExecutionUnit.NPU() if isinstance(src, conv) else ExecutionUnit.CPU()


def get_inverse_throughput(src):
    return ticks(src)


def get_latency(src, out_idx, dst):
    _ = out_idx, dst
    return ticks(src)
