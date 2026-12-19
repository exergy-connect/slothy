#
# SPDX-License-Identifier: MIT
#

"""
Experimental whole-system model of the RK3588 (Orange Pi 5B) for graph_arch.

Units: four Cortex-A55 cores (CPU 0-3), four Cortex-A76 cores (CPU 4-7),
three NPU cores and one Mali-G610 command queue. An operation lists a
duration for each kind of unit that can run it. Slothy's own unit model
gives an instruction one duration on every unit, so this target replaces
it. The caller sets ``config.constraints.model_functional_units = False``.
``add_further_constraints`` then adds, per instruction, one optional
interval per allowed unit with that unit's duration and exactly one choice,
no overlap per unit, and consumer start >= producer end for every
dependency. Two cumulative limits apply: total DRAM bandwidth, and the
bandwidth the CPU cluster sustains. Work waits for bandwidth rather than
slowing down. One Slothy cycle is ``tick_us`` microseconds.

Costs (``cost_us``) are medians measured on 2026-12-18 by micro-root's
rk3588-system-calibrate engine (image 336ec9fd356178aa): each operation alone
on core 2 (A55) or core 7 (A76) at 325 and 375 encoder frames, per 64-frame
tile or per attention head. NPU tasks come from whisper-npu-calibrate
(257 us each with three cores busy). Mali attention per head is the
whole-head time of micro-root's mali-bench with Mali alone (no CPU work
alongside) at 700 MHz, the rate set over SCMI on 2026-12-19, including
layout conversion and sync: 4.102 and 5.293 ms, median of three. At the
earlier GPLL / 6 (198 MHz) it was 18.460 and 24.138 ms; at 400 MHz over
SCMI 6.168 and 7.995 ms.
Bandwidth demands are the bytes an operation reads and writes divided by
its uncontended duration on that unit.
"""

from enum import Enum

issue_rate = 64
llvm_mca_target = None

tick_us = 50
frames = 375

# Units the scheduler may use; a generator narrows them, e.g. to the room's
# speech cores 2-7.
available = None

# MB/s. Three NPU tasks move 29,070 MB/s. Six CPU cores packing or gathering
# moved 12.8-14.6 GB/s in the 2026-12-18 calibration. A plain read on the NPU
# and cores 4-7 at once (micro-root npu-matmul, 2026-12-19) reached 31,100
# MB/s (NPU 21,700, cores 9,400; cores alone 27,800). That had no writes, and
# the NPU slows rather than queues, so the limit stays at 29,070.
dram_mbps = 29070
cpu_cluster_mbps = 14500


class ExecutionUnit(Enum):
    """CPU cores, NPU cores and the GPU queue of the RK3588"""

    CPU0 = 0
    CPU1 = 1
    CPU2 = 2
    CPU3 = 3
    CPU4 = 4
    CPU5 = 5
    CPU6 = 6
    CPU7 = 7
    NPU0 = 8
    NPU1 = 9
    NPU2 = 10
    GPU = 11

    def __repr__(self):
        return self.name

    @property
    def kind(self):
        if self.value < 4:
            return "a55"
        if self.value < 8:
            return "a76"
        return "npu" if self.value < 11 else "gpu"


def _per_frames(v325, v375):
    return {325: v325, 375: v375}


cost_us = {
    "norm": {"a55": 985, "a76": 211},
    "add": {"a55": 236, "a76": 40},
    "gelu": {"a55": 22800, "a76": 5500},
    "pack1": {"a55": _per_frames(124, 134), "a76": _per_frames(40, 42)},
    "pack4": {"a55": _per_frames(156, 171), "a76": _per_frames(59, 63)},
    "gather1": {"a55": _per_frames(506, 582), "a76": _per_frames(129, 148)},
    "gather4": {"a55": _per_frames(2373, 2723), "a76": _per_frames(353, 400)},
    "conv": {"npu": 257},
    "attn": {
        "a55": _per_frames(15116, 20673),
        "a76": _per_frames(3242, 4300),
        "gpu": _per_frames(4102, 5293),
    },
}

_tile = 64 * 1024 * 4


def dram_bytes(mnemonic):
    """Bytes one operation reads and writes"""
    return {
        "norm": 2 * _tile,
        "add": 3 * _tile,
        "gelu": 8 * _tile,
        "pack1": _tile * 3 // 2,
        "pack4": _tile * 3 // 2,
        "conv": 1024 * 1024 * 2 + 64 * 1024 * 6,
        "gather1": 2 * _tile,
        "gather4": 5 * _tile,
        # Q, packed K and V, output: frames x 64 floats each.
        "attn": frames * 64 * 4 * 4,
    }[mnemonic]


# Operations split finer than the calibrated unit: attention per head and
# query tile, GELU per tile and 1024-output block. Their cost and traffic is
# that share of the calibrated operation.
shares = {"attn": None, "gelu": 4}

# Multiplies CPU durations: single-core costs measured alone understate time
# with six cores sharing the L3 and memory path. Fitted so the room schedule
# matches the profiled room at 375 frames; 325 frames is the hold-out check.
cpu_load_factor = 1.237


def share(mnemonic):
    if mnemonic not in shares:
        return 1
    return shares[mnemonic] or (frames + 63) // 64


def duration_us(mnemonic, kind):
    c = cost_us[mnemonic][kind]
    c = c[frames] if isinstance(c, dict) else c
    c /= share(mnemonic)
    return c * cpu_load_factor if kind in ("a55", "a76") else c


def placements(inst):
    """(unit, ticks, MB/s) for every unit that can run an instruction"""
    out = []
    for unit in ExecutionUnit:
        if available is not None and unit not in available:
            continue
        if unit.kind not in cost_us[inst.mnemonic]:
            continue
        us = duration_us(inst.mnemonic, unit.kind)
        mbps = round(dram_bytes(inst.mnemonic) / share(inst.mnemonic) / us)
        out.append((unit, max(1, round(us / tick_us)), mbps))
    if not out:
        raise ValueError(f"no available unit runs {inst.mnemonic}")
    return out


# Per solver model: (core, [(instruction, {unit: bool var}, end var)]) for reporting.
models = []


def add_further_constraints(slothy):
    if slothy.config.constraints.functional_only:
        return
    assert (
        not slothy.config.constraints.model_functional_units
    ), "rk3588 system: set config.constraints.model_functional_units = False"
    m = slothy._model
    cp = m.cp_model
    per_unit = {u: [] for u in ExecutionUnit}
    dram, dram_demand, cluster, cluster_demand = [], [], [], []
    chosen = []
    for t in slothy._get_nodes():
        options = placements(t.inst)
        t.system_end = cp.NewIntVar(0, m.cycle_horizon, "")
        picks = {}
        terms = []
        for unit, ticks, mbps in options:
            b = cp.NewBoolVar("")
            picks[unit] = b
            terms.append(ticks * b)
            iv = cp.NewOptionalIntervalVar(
                t.cycle_start_var, ticks, t.cycle_start_var + ticks, b, ""
            )
            per_unit[unit].append(iv)
            dram.append(iv)
            dram_demand.append(mbps)
            if unit.kind in ("a55", "a76"):
                cluster.append(iv)
                cluster_demand.append(mbps)
        cp.AddExactlyOne(picks.values())
        cp.Add(t.system_end == t.cycle_start_var + sum(terms))
        cp.Add(t.system_end <= m.cycle_padded_size)
        chosen.append((t.inst, picks, t.system_end))
    for intervals in per_unit.values():
        if intervals:
            cp.AddNoOverlap(intervals)
    if dram_mbps is not None:
        cp.AddCumulative(dram, dram_demand, dram_mbps)
    if cpu_cluster_mbps is not None:
        cp.AddCumulative(cluster, cluster_demand, cpu_cluster_mbps)
    for t, i, _, _ in slothy._iter_dependencies(with_virt=False):
        cp.Add(t.cycle_start_var >= i.src.system_end)
    models.append((slothy, chosen))


def has_min_max_objective(config):
    _ = config
    return False


def get_min_max_objective(slothy):
    _ = slothy


def get_units(src):
    return [p[0] for p in placements(src)]


def get_inverse_throughput(src):
    _ = src
    return 1


def get_latency(src, out_idx, dst):
    # Producer-to-consumer timing depends on the chosen unit; the
    # constraints above enforce it.
    _ = src, out_idx, dst
    return 0
