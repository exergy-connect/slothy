"""A55 fixed-base memory timing and solver integration."""
import re
import unittest

from slothy import Slothy
from slothy.helper import SourceLine
from slothy.targets.aarch64 import aarch64_neon as arch, cortex_a55
from slothy.targets.aarch64.a55_memory import Costs, MemoryTarget, Region, RowTraversal, StreamProfile


def parse(text):
    (inst,) = arch.Instruction.parser(SourceLine(text))
    return inst


class MemoryTests(unittest.TestCase):
    def test_parameters(self):
        for n in (0, -8, 3):
            with self.assertRaises(ValueError):
                Region(n)
        with self.assertRaises(ValueError):
            Costs(stream=-1)

    def test_offsets(self):
        target = MemoryTarget({"x1": Region(64, 4)}, Costs(line_split=6))
        self.assertEqual(target.penalties(parse("ldr q0, [x1]")), (2, 2))
        self.assertEqual(target.penalties(parse("ldr q0, [x1, #48]")), (6, 6))
        self.assertEqual(target.penalties(parse("ldp q0, q1, [x1, #-32]")), (6, 6))
        self.assertEqual(target.penalties(parse("str q0, [x1, #48]")), (6, 6))
        self.assertEqual(target.penalties(parse("ldp s0, s1, [x1, #-4]")), (0, 0))

    def test_pair_boundary_and_unknown_bits(self):
        pair = parse("ldp q0, q1, [x1, #48]")
        for region in (Region(64), Region(4), Region(64, -16)):
            self.assertEqual(MemoryTarget({"x1": region}).penalties(pair), (0, 0))
        target = MemoryTarget({"x1": Region(16, 4)}, Costs(line_split=6))
        self.assertEqual(target.penalties(pair), (2, 2))
        self.assertEqual(target.penalties(parse("ldr q0, [x2]")), (0, 0))
        self.assertEqual(target.penalties(parse("ldr q0, [x1], #16")), (0, 0))

    def test_hot_q_sweep(self):
        for offset in range(64):
            target = MemoryTarget({"x1": Region(64, offset)})
            for text, base in (("ldr q0, [x1]", 2), ("ldp q0, q1, [x1, #0]", 4)):
                with self.subTest(offset=offset, text=text):
                    self.assertEqual(
                        target.get_inverse_throughput(parse(text)),
                        base + (2 if offset % 8 else 0),
                    )

    def test_fcvtl_gap(self):
        load = parse("ldr q0, [x1]")
        use = parse("fcvtl v1.4s, v0.4h")
        high = parse("fcvtl2 v1.4s, v0.8h")
        for offset in range(64):
            target = MemoryTarget({"x1": Region(64, offset)})
            self.assertEqual(target.get_latency(load, 0, use), 5 if offset % 8 else 4)
            self.assertEqual(target.get_latency(load, 0, high), 6 if offset % 8 else 4)
        target = MemoryTarget({"x1": Region(64, 39)}, Costs(fcvtl_split=3))
        self.assertEqual(target.get_latency(load, 0, use), 7)

    def test_mixed(self):
        target = MemoryTarget(
            {"x1": Region(64, 4, True), "x0": Region(64)}, Costs(stream_latency=5)
        )
        load = parse("ldr q0, [x1]")
        use = parse("fcvtl v1.4s, v0.4h")
        self.assertEqual(target.get_inverse_throughput(load), 5)
        self.assertEqual(target.get_latency(load, 0, use), 10)
        self.assertEqual(target.get_inverse_throughput(parse("ldr q0, [x0]")), 2)
        self.assertEqual(cortex_a55.get_inverse_throughput(load), 2)

    def test_stream_calibration(self):
        profile = StreamProfile(2, 512, 6144, 7.295, 2.691, 0.00149, 0.25003)
        self.assertEqual(profile.line_cycles, 18)
        with self.assertRaises(ValueError):
            Region(64, profile=profile)
        with self.assertRaises(ValueError):
            StreamProfile(0, 0, 6144, 4, 2, 0, 0)
        with self.assertRaises(ValueError):
            StreamProfile(1, 0, 6144, float("nan"), 2, 0, 0)
        target = MemoryTarget({"x1": Region(64, 0, True, profile), "x0": Region(64)})
        for base in (-64, 0, 64):
            self.assertEqual(sum(profile.occupancy(base + i * 16) for i in range(4)), 18)
        loads = [parse(f"ldr q0, [x1, #{i * 16}]") for i in range(4)]
        self.assertEqual(sum(map(target.get_inverse_throughput, loads)), 26)
        self.assertEqual(target.get_inverse_throughput(parse("ldr q0, [x0]")), 2)
        self.assertEqual(target.penalties(loads[0])[1], 1)

    def test_row_traversal(self):
        adjacent = RowTraversal(2048, 2048, 4096)
        far = RowTraversal(2048, 1048576, 2048)
        hot = RowTraversal(2048, 2048, 0)
        samples = {
            adjacent.calibration_key(39, 0): (382, 2, 2),
            far.calibration_key(39, 0): (91, 0.4, 2),
            hot.calibration_key(39, 0): (66, 0, 0),
        }
        for pattern, cost in ((adjacent, 158), (far, 12)):
            profile = StreamProfile.from_row_replay(pattern, 103, 0, 2048, samples)
            with self.assertRaises(ValueError):
                Region(64, 0, True, profile)
            with self.assertRaises(ValueError):
                Region(8, 39, True, profile)
            target = MemoryTarget({"x1": Region(64, 39, True, profile)})
            loads = [parse(f"ldr q0, [x1, #{i * 16}]") for i in range(4)]
            self.assertEqual(sum(map(target.get_inverse_throughput, loads)), 16 + cost)
        with self.assertRaises(ValueError):
            StreamProfile.from_row_replay(RowTraversal(2048, 2048, 2048), 39, 0, 2048, samples)
        with self.assertRaises(ValueError):
            RowTraversal(2048, 0, 4096)

    def test_adjacent_loads_with_stalls(self):
        target = MemoryTarget({"x1": Region(64, 0, True), "x4": Region(64, 0, True)},
                              Costs(stream=6), adjacent_loads=("x1", "x4", 0))
        s = Slothy(arch, target)
        s.config.outputs = ["v2", "v3"]
        s.config.constraints.allow_renaming = False
        s.config.constraints.stalls_first_attempt = 32
        s.load_source_raw("ldr q0, [x1, #0]\nfcvtl v2.4s, v0.4h\n"
                          "ldr q1, [x4, #0]\nfcvtl v3.4s, v1.4h")
        s.optimize()
        ops = [line.split("//")[0].strip() for line in s.get_source_as_string().splitlines()]
        ops = [op for op in ops if op]
        self.assertEqual(ops[:2], ["ldr q0, [x1, #0]", "ldr q1, [x4, #0]"])

    def test_solver(self):
        def cycles(target):
            s = Slothy(arch, target)
            s.config.outputs = ["v1"]
            s.config.constraints.allow_renaming = False
            s.load_source_raw("ldr q0, [x1, #48]\nfcvtl v1.4s, v0.4h")
            s.optimize()
            return int(re.search(r"Expected cycles: (\d+)", s.get_source_as_string())[1])

        baseline = cycles(cortex_a55)
        self.assertEqual(cycles(MemoryTarget({"x1": Region(64)})), baseline)
        self.assertEqual(cycles(MemoryTarget({"x1": Region(64, 4)})), baseline + 1)
