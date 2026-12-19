#
# SPDX-License-Identifier: MIT
#

"""
Experimental task-level pseudo-architecture for a Rockchip RK3588 NPU projection.

The RK3588 NPU runs one register-command list per task. There is no instruction
stream to reorder inside a task, so this model works one level up. An
"instruction" is one unit of a matrix projection as micro-root's Whisper
path executes it (src/llm/acr/whisper/rknpu.exergy.zig):

* ``pack <T>, <A>``: a CPU core converts 64 input rows of one input chunk to
  the NPU's FP16 layout and cleans the cache lines.
* ``conv <S>, <T>, <W>``: one NPU task, 64 rows times one input chunk times
  one output block, writing FP32 partial sums.
* ``gatherN <Y>, <S1>, ..., <SN>``: a CPU core invalidates and sums the N
  chunk partials of one tile and output block and writes the rows.

Registers stand for DRAM buffers: activation chunks (``a``), packed tiles
(``t``), converted weight blocks (``w``), partial sums (``s``) and output
rows (``y``). Data dependencies are buffer dependencies, so Slothy's
scheduling decides how packing, NPU tasks and gathering overlap.
There is nothing to assemble or emulate.
"""

import logging
import re
from enum import Enum
from functools import cache

from slothy.helper import Loop
from slothy.targets.exceptions import ParsingException, FatalParsingException

arch_name = "RK3588_NPU"
llvm_mca_arch = None
llvm_mc_arch = None
llvm_mc_attr = None
unicorn_arch = None
unicorn_mode = None

_buffers_per_type = 512


class RegisterType(Enum):
    """DRAM buffer kinds of an NPU projection."""

    ACT = 1
    TILE = 2
    WEIGHT = 3
    PSUM = 4
    OUT = 5
    HINT = 6

    def __str__(self):
        return self.name

    def __repr__(self):
        return self.name

    @staticmethod
    @cache
    def spillable(reg_type):
        _ = reg_type
        return False

    @staticmethod
    def callee_saved_registers():
        return []

    @staticmethod
    @cache
    def list_registers(
        reg_type, only_extra=False, only_normal=False, with_variants=False
    ):
        """Return the list of all buffers of a given kind"""
        _ = only_extra, only_normal, with_variants
        prefix = {
            RegisterType.ACT: "a",
            RegisterType.TILE: "t",
            RegisterType.WEIGHT: "w",
            RegisterType.PSUM: "s",
            RegisterType.OUT: "y",
        }
        if reg_type == RegisterType.HINT:
            return []
        return [f"{prefix[reg_type]}{i}" for i in range(_buffers_per_type)]

    @staticmethod
    def find_type(r):
        """Find the kind of a buffer"""
        if r.startswith("hint_"):
            return RegisterType.HINT
        for ty in RegisterType:
            if r in RegisterType.list_registers(ty):
                return ty
        return None

    @staticmethod
    def is_renamed(ty):
        """Indicate if a buffer kind is subject to renaming"""
        return ty != RegisterType.HINT

    @staticmethod
    def from_string(string):
        """Find a buffer kind from its name"""
        return {t.name.lower(): t for t in RegisterType}.get(string.lower(), None)

    @staticmethod
    def default_reserved():
        """Return the buffers that should be reserved by default"""
        return set()

    @staticmethod
    def default_aliases():
        """Buffer aliases used by the architecture"""
        return {}


class Branch:
    """Projections are straight-line programs: no branches."""

    @staticmethod
    def if_equal(cnt, val, lbl):
        raise NotImplementedError("rknpu programs have no branches")

    @staticmethod
    def if_greater_equal(cnt, val, lbl):
        raise NotImplementedError("rknpu programs have no branches")

    @staticmethod
    def unconditional(lbl):
        raise NotImplementedError("rknpu programs have no branches")


class Spill:
    """Buffers are never spilled."""

    @staticmethod
    def spill(reg, loc, spill_to_vreg=None):
        raise NotImplementedError("rknpu buffers are not spillable")

    @staticmethod
    def restore(reg, loc, spill_to_vreg=None):
        raise NotImplementedError("rknpu buffers are not spillable")


class NoLoop(Loop):
    """Placeholder: rknpu programs are not loops."""

    def start(self, loop_cnt, **kwargs):
        raise NotImplementedError("rknpu programs have no loops")

    def end(self, other, **kwargs):
        raise NotImplementedError("rknpu programs have no loops")


class Instruction:
    """One unit of work of an NPU projection, with buffers as operands."""

    mnemonic_name = None
    types_out = []
    types_in = []

    def __init__(self):
        self.mnemonic = self.mnemonic_name
        self.arg_types_in = list(self.types_in)
        self.arg_types_out = list(self.types_out)
        self.arg_types_in_out = []
        self.num_in = len(self.arg_types_in)
        self.num_out = len(self.arg_types_out)
        self.num_in_out = 0

        self.args_out_combinations = None
        self.args_in_combinations = None
        self.args_in_out_combinations = None
        self.args_in_out_different = None
        self.args_in_inout_different = None

        self.args_out_restrictions = [None] * self.num_out
        self.args_in_restrictions = [None] * self.num_in
        self.args_in_out_restrictions = []

        self.args_in = []
        self.args_out = []
        self.args_in_out = []

        self.addr = None
        self.increment = None
        self.pre_index = None
        self.offset_adjustable = False
        self.immediate = None

    def extract_read_writes(self):
        """Add 'reads'/'writes' tags of the source line as hint dependencies"""
        tags = self.source_line.tags

        def as_list(v):
            return v if isinstance(v, list) else [v]

        for w in as_list(tags.get("writes", [])):
            self.num_out += 1
            self.args_out_restrictions.append(None)
            self.args_out.append(f"hint_{w}")
            self.arg_types_out.append(RegisterType.HINT)
        for r in as_list(tags.get("reads", [])):
            self.num_in += 1
            self.args_in_restrictions.append(None)
            self.args_in.append(f"hint_{r}")
            self.arg_types_in.append(RegisterType.HINT)
        return self

    def global_parsing_cb(self, a, log=None):
        _ = a, log
        return False

    def global_fusion_cb(self, a, log=None):
        _ = a, log
        return False

    def is_load(self):
        return False

    def is_store(self):
        return False

    def is_load_store_instruction(self):
        return False

    def write(self):
        """Write the instruction"""
        args = [a for a in self.args_out + self.args_in if not a.startswith("hint_")]
        return f"{self.mnemonic} " + ", ".join(args)

    @classmethod
    def make(cls, src):
        """Parse a line as an instance of this instruction"""
        parts = src.split(None, 1)
        if not parts or parts[0] != cls.mnemonic_name:
            raise ParsingException("Mnemonic does not match")
        operands = [x.strip() for x in parts[1].split(",")] if len(parts) > 1 else []
        expected = len(cls.types_out) + len(cls.types_in)
        if len(operands) != expected or not all(
            re.fullmatch(r"\w+", x) for x in operands
        ):
            raise ParsingException(f"{cls.mnemonic_name} takes {expected} buffers")
        obj = cls()
        obj.args_out = operands[: obj.num_out]
        obj.args_in = operands[obj.num_out :]
        for arg, ty in zip(operands, obj.arg_types_out + obj.arg_types_in):
            if RegisterType.find_type(arg) != ty:
                raise FatalParsingException(f"{src}: {arg} is not a {ty} buffer")
        return obj

    @staticmethod
    def parser(src_line):
        """Parse an assembly line into an instance of a subclass of Instruction"""
        src = src_line.text.strip()
        for inst_class in instructions:
            try:
                inst = inst_class.make(src)
            except ParsingException:
                continue
            inst.source_line = src_line
            inst.extract_read_writes()
            return [inst]
        logging.error("Failed to parse rknpu instruction %s", src)
        raise ParsingException(f"Couldn't parse {src}")

    def __repr__(self):
        return self.write()


class pack(Instruction):
    mnemonic_name = "pack"
    types_out = [RegisterType.TILE]
    types_in = [RegisterType.ACT]


class conv(Instruction):
    mnemonic_name = "conv"
    types_out = [RegisterType.PSUM]
    types_in = [RegisterType.TILE, RegisterType.WEIGHT]


def _gather(chunks):
    return type(
        f"gather{chunks}",
        (Instruction,),
        {
            "mnemonic_name": f"gather{chunks}",
            "types_out": [RegisterType.OUT],
            "types_in": [RegisterType.PSUM] * chunks,
        },
    )


gather1 = _gather(1)
gather2 = _gather(2)
gather3 = _gather(3)
gather4 = _gather(4)
Gather = (gather1, gather2, gather3, gather4)

instructions = [pack, conv, *Gather]
Loop = NoLoop
