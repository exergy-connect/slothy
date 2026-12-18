"""Optional A55 timing for fixed-base, immediate-offset NEON memory operations.

Only describe bases that stay constant throughout the scheduled block. For loops
the declared alignment must hold on every iteration. Unknown offsets and
unsupported addressing forms retain the original target's timing.
"""
from dataclasses import dataclass
from math import isfinite

from . import aarch64_neon as arch, cortex_a55


@dataclass(frozen=True)
class RowTraversal:
    """Two forward cursors. Each advances row_bytes within a call."""

    row_bytes: int
    spacing_bytes: int
    advance_bytes: int

    def __post_init__(self):
        for v in (self.row_bytes, self.spacing_bytes, self.advance_bytes):
            if type(v) is not int or v < 0:
                raise ValueError("row traversal requires nonnegative byte counts")
        if not self.row_bytes or not self.spacing_bytes:
            raise ValueError("empty row or coincident streams")

    @property
    def restart_bytes(self):
        """Displacement from each end cursor to its next starting address."""
        return self.advance_bytes - self.row_bytes

    def calibration_key(self, offset, prefetch):
        # Keep spacing and restart coupled. The board probes do not
        # identify their individual contributions to the measured cost.
        return (self.row_bytes, self.spacing_bytes, self.restart_bytes,
                offset % 64, prefetch)


@dataclass(frozen=True)
class StreamProfile:
    """Measured Q-load group averages for one fixed streaming pattern.

    Use identical traversal and alignment for the hot control. Refill rates
    describe the measured regime. Their cost is already in the cycle delta.
    """

    streams: int
    prefetch_bytes: int
    footprint_kib: int
    cycles: float
    hot_cycles: float
    l1d_refill: float
    l2d_refill: float
    traversal: RowTraversal | None = None
    phase: int | None = None

    @classmethod
    def from_row_replay(cls, traversal, offset, prefetch, footprint_kib, samples):
        """Normalize padded two-row block deltas to individual Q loads.

        Each sample is (cycles, L1D refills, L2D refills) per 128 weight
        bytes. The repeated pair removes resident load and issue costs.
        """
        hot = RowTraversal(traversal.row_bytes, traversal.row_bytes, 0)
        try:
            cycles, l1, l2 = samples[traversal.calibration_key(offset, prefetch)]
            control = samples[hot.calibration_key(offset, prefetch)][0]
        except KeyError as exc:
            raise ValueError(f"unmeasured row traversal {exc}") from exc
        return cls(2, prefetch, footprint_kib, cycles / 8, control / 8,
                   l1 / 8, l2 / 8, traversal, offset % 64)

    def __post_init__(self):
        if self.phase is not None and (type(self.phase) is not int or not 0 <= self.phase < 64):
            raise ValueError("invalid calibration offset")
        if self.traversal is not None and (
            self.streams != 2 or not isinstance(self.traversal, RowTraversal)
        ):
            raise ValueError("row replay requires a two-stream traversal")
        for n in (self.streams, self.footprint_kib, self.prefetch_bytes):
            if type(n) is not int or n < 0:
                raise ValueError("expected nonnegative integer stream parameters")
        if not self.streams or not self.footprint_kib:
            raise ValueError("empty stream profile")
        for v in (self.cycles, self.hot_cycles, self.l1d_refill, self.l2d_refill):
            if not isfinite(v) or v < 0:
                raise ValueError("invalid stream measurement")
        if not self.cycles or not self.hot_cycles:
            raise ValueError("missing cycle measurement")

    @property
    def line_cycles(self):
        return max(0, round(4 * (self.cycles - self.hot_cycles)))

    def occupancy(self, displacement):
        # Spread whole cycles across four consecutive Q loads per line.
        slot = (displacement // 16) % 4
        n = self.line_cycles
        return (slot + 1) * n // 4 - slot * n // 4


@dataclass(frozen=True)
class Region:
    """Register points to an alignment-byte aligned allocation plus offset bytes."""

    alignment: int
    offset: int = 0
    streaming: bool = False
    profile: StreamProfile | None = None

    def __post_init__(self):
        if self.profile is not None and (
            not self.streaming or not isinstance(self.profile, StreamProfile)
        ):
            raise ValueError("a stream profile requires a streaming region")
        if type(self.alignment) is not int or self.alignment <= 0 or (
            self.alignment & (self.alignment - 1)
        ):
            raise ValueError("alignment must be a positive power of two")
        if type(self.offset) is not int or type(self.streaming) is not bool:
            raise ValueError("expected integer offset and boolean streaming flag")
        if self.profile is not None and self.profile.phase is not None:
            if self.alignment < 64 or self.offset % 64 != self.profile.phase:
                raise ValueError("region does not match calibrated cache-line offset")


@dataclass(frozen=True)
class Costs:
    """A split Q load pair pays once. Streaming occupancy is per transfer."""

    split: int = 2
    line_split: int = 2
    stream: int = 1
    stream_latency: int = 1
    fcvtl_split: int = 1

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in vars(self).values()):
            raise ValueError("costs must be nonnegative integer cycles")


# Pair operations transfer two independently aligned elements.
_TRANSFERS = {
    arch.q_ldr: (16, 1),
    arch.q_ldr_with_inc: (16, 1),
    arch.q_ldp_with_inc: (16, 2),
    arch.q_str: (16, 1),
    arch.q_str_with_inc: (16, 1),
    arch.q_stp_with_inc: (16, 2),
    arch.s_ldr: (4, 1),
    arch.s_ldp_with_inc: (4, 2),
}


class MemoryTarget:
    """A per-optimizer target. No changes to the shared Cortex-A55 tables."""

    def __init__(self, regions, costs=Costs(), *, adjacent_loads=None):
        self.regions = dict(regions)
        if not all(isinstance(r, Region) for r in self.regions.values()):
            raise TypeError("expected Region values")
        self.costs = costs
        # Optional (first base, second base, common displacement) for a
        # measured pair of Q loads in a straight-line fixed-register block.
        self.adjacent_loads = adjacent_loads

    def add_further_constraints(self, slothy):
        cortex_a55.add_further_constraints(slothy)
        if self.adjacent_loads is None or slothy.config.constraints.functional_only:
            return
        first, second, offset = self.adjacent_loads
        nodes = list(slothy._get_nodes())

        def position(base):
            matches = []
            for node in nodes:
                inst = node.inst
                if type(inst) not in (arch.q_ldr, arch.q_ldr_with_inc) or inst.addr != base:
                    continue
                if int(str(inst.pre_index or 0), 0) == offset:
                    matches.append(node)
            if len(matches) != 1:
                raise ValueError(f"expected one Q load from {base} at {offset}")
            return matches[0]

        left, right = position(first), position(second)
        a, b = left.program_start_var, right.program_start_var
        slothy._Add(a < b)
        # Model slots include empty cycles. Exclude intervening instructions
        # without forcing the two loads to issue in consecutive slots.
        for node in nodes:
            if node is left or node is right:
                continue
            before = slothy._NewBoolVar("")
            slothy._Add(node.program_start_var < a).OnlyEnforceIf(before)
            slothy._Add(node.program_start_var > b).OnlyEnforceIf(before.Not())

    def __getattr__(self, name):
        return getattr(cortex_a55, name)

    def penalties(self, inst, dst=None):
        """Return additional execution-unit occupancy and load-use latency."""
        shape = _TRANSFERS.get(type(inst))
        if shape is None:
            return 0, 0
        region = self.regions.get(inst.addr)
        if region is None:
            return 0, 0
        try:
            displacement = int(str(inst.pre_index), 0) if inst.pre_index is not None else 0
        except ValueError:
            return 0, 0
        width, count = shape
        address = region.offset + displacement
        # RK3588S A55 hot Q loads have an 8-byte alignment threshold.
        # LDP pays once even when both elements are misaligned. Keep the
        # original per-element estimates for uncalibrated stores and S loads.
        q_load = width == 16 and inst.is_load()
        boundary = 8 if q_load else width
        extra = 0
        if address % min(boundary, region.alignment):
            crosses = region.alignment >= 64 and any(
                (address + i * width) % 64 + width > 64 for i in range(count)
            )
            extra = self.costs.split * (1 if q_load else count)
            if crosses:
                extra += self.costs.line_split - self.costs.split
        latency = extra
        if q_load and count == 1 and isinstance(dst, arch.vfcvtl_4s):
            # Proxy from hot LDR Q -> FCVTL group deltas. No FCVTL2 data.
            if address % min(boundary, region.alignment):
                latency = self.costs.fcvtl_split
        if region.streaming:
            occupancy = count * self.costs.stream
            if region.profile is not None and q_load and count == 1:
                occupancy = region.profile.occupancy(displacement)
            return extra + occupancy, latency + self.costs.stream_latency
        return extra, latency

    def get_inverse_throughput(self, src):
        return cortex_a55.get_inverse_throughput(src) + self.penalties(src)[0]

    def get_latency(self, src, out_idx, dst):
        latency = cortex_a55.get_latency(src, out_idx, dst)
        if src.is_load():
            return latency + self.penalties(src, dst)[1]
        return latency
