# SPDX-License-Identifier: MIT
"""Small Valhall v10 instruction subset for scheduling Mali shaders.

This parser intentionally covers only the scalar setup, global loads/stores,
integer add-immediate, signed int8 dot-product accumulate, and branch used by
the RK3588 int8 shader example. It does not assemble GPU binaries.
"""

import logging
import re
from enum import Enum
from functools import cache

from slothy.helper import Loop
from slothy.targets.exceptions import ParsingException

arch_name = "Valhall_v10_int8_subset"
llvm_mca_arch = llvm_mc_arch = llvm_mc_attr = unicorn_arch = unicorn_mode = None


class RegisterType(Enum):
    REG = 1

    def __str__(self):
        return self.name

    __repr__ = __str__

    @staticmethod
    @cache
    def spillable(_):
        return False

    @staticmethod
    def callee_saved_registers():
        return []

    @staticmethod
    @cache
    def list_registers(reg_type, only_extra=False, only_normal=False, with_variants=False):
        _ = only_extra, only_normal, with_variants
        return [f"r{i}" for i in range(64)] if reg_type == RegisterType.REG else []

    @staticmethod
    def find_type(reg):
        return RegisterType.REG if re.fullmatch(r"r(?:[0-9]|[1-5][0-9]|6[0-3])", reg) else None

    @staticmethod
    def is_renamed(_):
        return False

    @staticmethod
    def from_string(string):
        return RegisterType.REG if string.lower() == "reg" else None

    @staticmethod
    def default_reserved():
        return set()

    @staticmethod
    def default_aliases():
        return {}


class Branch:
    @staticmethod
    def if_equal(*_):
        raise NotImplementedError

    @staticmethod
    def if_greater_equal(*_):
        raise NotImplementedError

    @staticmethod
    def unconditional(*_):
        raise NotImplementedError


class Spill:
    @staticmethod
    def spill(*_):
        raise NotImplementedError

    @staticmethod
    def restore(*_):
        raise NotImplementedError


class NoLoop(Loop):
    def start(self, *_args, **_kwargs):
        raise NotImplementedError

    def end(self, *_args, **_kwargs):
        raise NotImplementedError


class Instruction:
    def __init__(self, mnemonic, text, outputs=(), inputs=(), inouts=()):
        self.mnemonic = mnemonic
        self._text = text
        self.args_out, self.args_in, self.args_in_out = list(outputs), list(inputs), list(inouts)
        self.arg_types_out = [RegisterType.REG] * len(self.args_out)
        self.arg_types_in = [RegisterType.REG] * len(self.args_in)
        self.arg_types_in_out = [RegisterType.REG] * len(self.args_in_out)
        self.num_out, self.num_in, self.num_in_out = len(outputs), len(inputs), len(inouts)
        self.args_out_combinations = self.args_in_combinations = self.args_in_out_combinations = None
        self.args_in_out_different = self.args_in_inout_different = None
        self.args_out_restrictions = [None] * self.num_out
        self.args_in_restrictions = [None] * self.num_in
        self.args_in_out_restrictions = [None] * self.num_in_out
        self.addr = self.increment = self.pre_index = self.immediate = None
        self.offset_adjustable = False

    def extract_read_writes(self):
        return self

    def global_parsing_cb(self, _a, log=None):
        _ = log
        return False

    def global_fusion_cb(self, _a, log=None):
        _ = log
        return False

    def is_load(self):
        return self.mnemonic.startswith("LOAD")

    def is_store(self):
        return self.mnemonic.startswith("STORE")

    def is_load_store_instruction(self):
        return self.is_load() or self.is_store()

    def write(self):
        return self._text.format(*(self.args_out + self.args_in + self.args_in_out))

    def __repr__(self):
        return self.write()

    @staticmethod
    def parser(src_line):
        text = src_line.text.strip()
        m = re.fullmatch(r"IADD_IMM\.i32 (r\d+), (r\d+), #(0x[0-9a-fA-F]+|[0-9]+)", text)
        if m:
            inst = Instruction("IADD_IMM", f"IADD_IMM.i32 {{0}}, {{1}}, #{m[3]}", [m[1]], [m[2]])
        else:
            m = re.fullmatch(r"LOAD\.i32\.unsigned\.slot[01](?:\.wait0?1?)? @?(r\d+), (r\d+), offset:(?:0|16|32|48)", text)
            if m:
                slot = "slot0" if ".slot0" in text else "slot1.wait01"
                inst = Instruction("LOAD", f"LOAD.i32.unsigned.{slot} @{{}}, {{}}, offset:0", [m[1]], [m[2]])
            else:
                m = re.fullmatch(r"IDPADD\.v4s8 (r\d+), (r\d+), (r\d+), (r\d+)", text)
                if m:
                    if m[1] != m[4]:
                        raise ParsingException("IDPADD accumulator must be tied to its destination in this subset")
                    inst = Instruction("IDPADD", "IDPADD.v4s8 {2}, {0}, {1}, {2}", inputs=[m[2], m[3]], inouts=[m[1]])
                else:
                    m = re.fullmatch(r"STORE\.i32\.slot0\.end @(r\d+), (r\d+), offset:0", text)
                    if m:
                        inst = Instruction("STORE", "STORE.i32.slot0.end @{}, {}, offset:0", inputs=[m[1], m[2]])
                    else:
                        m = re.fullmatch(r"BRANCHZ\.reconverge (r\d+), offset:-?\d+", text)
                        if m:
                            inst = Instruction("BRANCHZ", "BRANCHZ.reconverge {}, offset:-1", inputs=[m[1]])
                        else:
                            logging.error("Unsupported Valhall instruction %s", text)
                            raise ParsingException(f"Couldn't parse {text}")
        inst.source_line = src_line
        return [inst]


Loop = NoLoop
