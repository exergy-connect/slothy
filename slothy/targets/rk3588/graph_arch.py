#
# SPDX-License-Identifier: MIT
#

"""
Experimental compute-graph pseudo-architecture for whole-system RK3588 scheduling.

An instruction is one operation of a model's compute graph, sized so that
the operations can spread across the RK3588's CPU cores, NPU cores and GPU:
``op <out>, <in>, <in>, ...``. Every operand is a DRAM buffer ``b<n>``. The
first is the buffer the operation writes, the others are those it reads.
The mnemonic selects the operation and with it the cost of each placement
(see ``system.py``). Any number of inputs is accepted, so an attention head
can read every Q, K and V tile.

There is nothing to assemble or emulate.
"""

import logging
import re
from enum import Enum
from functools import cache

from slothy.helper import Loop
from slothy.targets.exceptions import ParsingException

arch_name = "RK3588_Graph"
llvm_mca_arch = None
llvm_mc_arch = None
llvm_mc_attr = None
unicorn_arch = None
unicorn_mode = None

_buffers = 4096

# Operations of one Whisper encoder layer as micro-root runs it. Pack and
# gather take the width of the projection input (1 or 4 chunks of 1024).
mnemonics = [
    "norm",
    "add",
    "gelu",
    "pack1",
    "pack4",
    "conv",
    "gather1",
    "gather4",
    "attn",
]


class RegisterType(Enum):
    """DRAM buffers"""

    BUF = 1
    HINT = 2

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
        _ = only_extra, only_normal, with_variants
        if reg_type == RegisterType.BUF:
            return [f"b{i}" for i in range(_buffers)]
        return []

    @staticmethod
    def find_type(r):
        if r.startswith("hint_"):
            return RegisterType.HINT
        if r in RegisterType.list_registers(RegisterType.BUF):
            return RegisterType.BUF
        return None

    @staticmethod
    def is_renamed(ty):
        return ty != RegisterType.HINT

    @staticmethod
    def from_string(string):
        return {t.name.lower(): t for t in RegisterType}.get(string.lower(), None)

    @staticmethod
    def default_reserved():
        return set()

    @staticmethod
    def default_aliases():
        return {}


class Branch:
    """Graphs are straight-line programs: no branches."""

    @staticmethod
    def if_equal(cnt, val, lbl):
        raise NotImplementedError("graph programs have no branches")

    @staticmethod
    def if_greater_equal(cnt, val, lbl):
        raise NotImplementedError("graph programs have no branches")

    @staticmethod
    def unconditional(lbl):
        raise NotImplementedError("graph programs have no branches")


class Spill:
    """Buffers are never spilled."""

    @staticmethod
    def spill(reg, loc, spill_to_vreg=None):
        raise NotImplementedError("buffers are not spillable")

    @staticmethod
    def restore(reg, loc, spill_to_vreg=None):
        raise NotImplementedError("buffers are not spillable")


class NoLoop(Loop):
    """Placeholder: graph programs are not loops."""

    def start(self, loop_cnt, **kwargs):
        raise NotImplementedError("graph programs have no loops")

    def end(self, other, **kwargs):
        raise NotImplementedError("graph programs have no loops")


class Instruction:
    """One graph operation: one output buffer, any number of input buffers."""

    def __init__(self, mnemonic, outputs, inputs):
        self.mnemonic = mnemonic
        self.args_out = list(outputs)
        self.args_in = list(inputs)
        self.args_in_out = []
        self.arg_types_out = [RegisterType.BUF] * len(outputs)
        self.arg_types_in = [RegisterType.BUF] * len(inputs)
        self.arg_types_in_out = []
        self.num_out = len(outputs)
        self.num_in = len(inputs)
        self.num_in_out = 0
        self.args_out_combinations = None
        self.args_in_combinations = None
        self.args_in_out_combinations = None
        self.args_in_out_different = None
        self.args_in_inout_different = None
        self.args_out_restrictions = [None] * self.num_out
        self.args_in_restrictions = [None] * self.num_in
        self.args_in_out_restrictions = []
        self.addr = None
        self.increment = None
        self.pre_index = None
        self.offset_adjustable = False
        self.immediate = None

    def extract_read_writes(self):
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
        args = [a for a in self.args_out + self.args_in if not a.startswith("hint_")]
        return f"{self.mnemonic} " + ", ".join(args)

    @staticmethod
    def parser(src_line):
        src = src_line.text.strip()
        parts = src.split(None, 1)
        if not parts or parts[0] not in mnemonics or len(parts) < 2:
            logging.error("Failed to parse graph operation %s", src)
            raise ParsingException(f"Couldn't parse {src}")
        operands = [x.strip() for x in parts[1].split(",")]
        if len(operands) < 2 or not all(
            re.fullmatch(r"b\d+", x) and int(x[1:]) < _buffers for x in operands
        ):
            raise ParsingException(
                f"{src}: expected an output and inputs b0-b{_buffers - 1}"
            )
        inst = Instruction(parts[0], operands[:1], operands[1:])
        inst.source_line = src_line
        inst.extract_read_writes()
        return [inst]

    def __repr__(self):
        return self.write()


Loop = NoLoop
