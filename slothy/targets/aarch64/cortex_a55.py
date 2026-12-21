#
# Copyright (c) 2022 Arm Limited
# Copyright (c) 2022 Hanno Becker
# Copyright (c) 2023 Amin Abdulrahman, Matthias Kannwischer
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Author: Hanno Becker <hannobecker@posteo.de>
#

"""
Experimental Cortex-A55 microarchitecture model for SLOTHY

Most data in this model is derived from the Cortex-A55 software optimization guide.
Some latency exceptions were manually identified through microbenchmarks.

.. warning::

    The data in this module is approximate and may contain errors.
"""

# ################################ NOTE ############################################ #
#                                                                                    #
#  WARNING: The data in this module is approximate and may contain errors.           #
#           They are _NOT_ an official software optimization guide for Cortex-A55.   #
#                                                                                    #
# ################################################################################## #

from enum import Enum
from slothy.helper import lookup_multidict
from slothy.targets.aarch64.aarch64_neon import (
    find_class,
    vsdot_4s,
    vsdot_lane_4s,
    vaddp_4s,
    vmov_h_lane,
    vscvtf_4s,
    vfmul_lane_4s,
    vmovi,
    fcvt_s_h,
    fmul_s,
    s_ldr_with_postinc,
    h_ldr_with_postinc,
    AArch64ConditionalCompare,
    Ldp_W,
    Ldp_X,
    q_ldp_with_inc,
    q_ldp_with_postinc,
    s_ldp_with_inc,
    s_ldp,
    vfmla_lane_4s,
    vfmla_4s,
    vfcvtl_4s,
    vfcvtl2_4s,
    Ldr_X,
    Str_X,
    Stp_X,
    Stp_W,
    Ldr_Q,
    Ldr_D,
    s_ldr,
    Str_Q,
    vmov,
    vadd,
    vxtn,
    vshrn,
    vusra,
    vmul,
    Instruction,
    csel,
    csel_xzr_ne,
    fcsel,
    Q_Ld2_Lane_Post_Inc,
    q_ld2_lane_s,
    vmla,
    vmla_lane,
    vmls,
    vmls_lane,
    vmul_lane,
    vqrdmulh,
    vqrdmulh_lane,
    vqdmulh_lane,
    vqdmulh_vector,
    vbic,
    vbic_imm_shifted,
    q_ldr1_stack,
    q_ldr1_post_inc,
    Vmull,
    Vmlal,
    vushr,
    vushl_reg,
    vsshr,
    vuxtl,
    vshl_d,
    vshl,
    VShiftImmediateRounding,
    St4,
    Ld4,
    St3,
    Ld3,
    St2,
    Ld2,
    q_st1_4_with_postinc,
    q_ld1_2,
    sxtb,
    uxtb,
    umov_d,
    mov_d01,
    mov_b00,
    mov_vtov_d,
    VecToGprMov,
    Mov_xtov_d,
    mov_wtov_s,
    d_stp_stack_with_inc,
    d_str_stack_with_inc,
    b_ldr_stack_with_inc,
    d_ldr_stack_with_inc,
    is_qform_form_of,
    is_dform_form_of,
    trn1,
    trn2,
    vzip1,
    vzip2,
    vuzp1,
    vext,
    vuzp2,
    vsub,
    w_stp_with_imm_sp,
    ldr_const,
    ldr_sxtw_wform,
    umull_wform,
    mul_wform,
    umaddl_wform,
    lsr_imm,
    bic,
    bic_reg,
    eor,
    eon,
    ror,
    eor_shifted,
    bic_shifted,
    bfi,
    add,
    add_imm,
    add_sp_imm,
    add2,
    add_shifted,
    adcs_to_zero,
    adcs_zero_r_to_zero,
    adcs_zero2,
    cmn,
    and_imm,
    nop,
    Vins,
    tst_wform,
    movk_imm,
    movk_imm_lsl,
    movz_imm,
    movz_imm_lsl,
    movw_imm,
    mov_imm,
    mov_xform,
    sub,
    sbcs_zero_to_zero,
    cmp_xzr2,
    cmp_imm,
    mov,
    ngc_zero,
    subs_wform,
    asr_wform,
    asr_imm,
    asr,
    and_imm_wform,
    eor_wform,
    eon_wform,
    lsr_wform,
    lsr,
    ASimdCompare,
    and_twoarg,
    and_shifted,
    orr,
    orr_shifted,
    vbif,
    vbit,
    vbsl,
    AArch64ShiftedArithmetic,
    AArch64LogicalShifted,
    VShiftImmediateBasic,
    ubfx,
    AESInstruction,
    AArch64NeonCount,
    AArch64NeonLogical,
    AArch64NeonShiftInsert,
    vtbl,
    vtbl_2,
    sub_imm,
    vuaddlv_sform,
    fmov_s_form,  # from double/single to gen reg
    fmov_d_form,  # from double/single to gen reg (64-bit)
    cmp,
    cmp_xzr,
    vdup_w,
    crc32b,
    crc32h,
    crc32w,
    crc32x,
    crc32cb,
    crc32ch,
    crc32cw,
    crc32cx,
)

issue_rate = 2
llvm_mca_target = "cortex-a55"


class ExecutionUnit(Enum):
    """Enumeration of execution units in Cortex-A55 model"""

    SCALAR_ALU0 = 1
    SCALAR_ALU1 = 2
    SCALAR_MAC = 3
    SCALAR_LOAD = 4
    SCALAR_STORE = 5
    VEC0 = 6
    VEC1 = 7

    def __repr__(self):
        return self.name

    @classmethod
    def SCALAR(cls):
        """All scalar execution units"""
        return [ExecutionUnit.SCALAR_ALU0, ExecutionUnit.SCALAR_ALU1]

    @classmethod
    def SCALAR_MUL(cls):
        """All multiply-capable scalar execution units"""
        return [ExecutionUnit.SCALAR_MAC]


# Opaque function called by SLOTHY to add further microarchitecture-
# specific constraints which are not encapsulated by the general framework.
def add_further_constraints(slothy):
    if slothy.config.constraints.functional_only:
        return
    add_slot_constraints(slothy)
    add_st_hazard(slothy)


def add_slot_constraints(slothy):
    # Q-Form vector instructions are on slot 0 only
    slothy.restrict_slots_for_instructions_by_property(
        Instruction.is_q_form_vector_instruction, [0]
    )
    # fcsel and vld2 on slot 0 only
    slothy.restrict_slots_for_instructions_by_class([fcsel, Q_Ld2_Lane_Post_Inc], [0])


def add_st_hazard(slothy):
    def is_vec_st_st_pair(inst_a, inst_b):
        return inst_a.inst.is_vector_store() and inst_b.inst.is_vector_store()

    for t0, t1 in slothy.get_inst_pairs(cond=is_vec_st_st_pair):
        if t0.is_locked and t1.is_locked:
            continue
        slothy._Add(t0.cycle_start_var != t1.cycle_start_var + 1)


# Opaque function called by SLOTHY to add further microarchitecture-
# specific objectives.
def has_min_max_objective(config):
    """Adds Cortex-"""
    _ = config
    return False


def get_min_max_objective(slothy):
    _ = slothy
    return


execution_units = {
    # q-form vector instructions
    (
        vsdot_4s,
    vsdot_lane_4s,
    vaddp_4s,
    vmov_h_lane,
        vscvtf_4s,
        vfmul_lane_4s,
        vmovi,
        vmla_lane,
        vfmla_lane_4s,
        vfmla_4s,
        vfcvtl_4s,
        vfcvtl2_4s,
        vmls_lane,
        vmul,
        vmul_lane,
        vqrdmulh,
        vqrdmulh_lane,
        vqdmulh_lane,
        vqdmulh_vector,
        Ldr_Q,
        Str_Q,
        q_ldr1_stack,
        q_ldr1_post_inc,
        Q_Ld2_Lane_Post_Inc,
        q_ld2_lane_s,
        Vmull,
        Vmlal,
        vusra,
        vshrn,
        vxtn,
        vtbl,
        vtbl_2,
        VShiftImmediateRounding,
        AArch64NeonLogical,
        vbif,
        vbit,
        vbsl,
        vuaddlv_sform,
    ): [
        [ExecutionUnit.VEC0, ExecutionUnit.VEC1]
    ],  # these instructions use both VEC0 and VEC1
    St4: [
        [
            ExecutionUnit.VEC0,
            ExecutionUnit.VEC1,
            ExecutionUnit.SCALAR_LOAD,
            ExecutionUnit.SCALAR_STORE,
        ]
        + ExecutionUnit.SCALAR()
    ],
    Ld4: [
        [ExecutionUnit.VEC0, ExecutionUnit.VEC1, ExecutionUnit.SCALAR_LOAD]
        + ExecutionUnit.SCALAR()
    ],
    St3: [
        [
            ExecutionUnit.VEC0,
            ExecutionUnit.VEC1,
            ExecutionUnit.SCALAR_LOAD,
            ExecutionUnit.SCALAR_STORE,
        ]
        + ExecutionUnit.SCALAR()
    ],
    Ld3: [
        [ExecutionUnit.VEC0, ExecutionUnit.VEC1, ExecutionUnit.SCALAR_LOAD]
        + ExecutionUnit.SCALAR()
    ],
    St2: [
        [
            ExecutionUnit.VEC0,
            ExecutionUnit.VEC1,
            ExecutionUnit.SCALAR_LOAD,
            ExecutionUnit.SCALAR_STORE,
        ]
        + ExecutionUnit.SCALAR()
    ],
    q_st1_4_with_postinc: [
        [
            ExecutionUnit.VEC0,
            ExecutionUnit.VEC1,
            ExecutionUnit.SCALAR_LOAD,
            ExecutionUnit.SCALAR_STORE,
        ]
        + ExecutionUnit.SCALAR()
    ],
    Ld2: [
        [ExecutionUnit.VEC0, ExecutionUnit.VEC1, ExecutionUnit.SCALAR_LOAD]
        + ExecutionUnit.SCALAR()
    ],
    q_ld1_2: [
        [ExecutionUnit.VEC0, ExecutionUnit.VEC1, ExecutionUnit.SCALAR_LOAD]
        + ExecutionUnit.SCALAR()
    ],
    # non-q-form vector instructions
    (
        Ldr_D,
        s_ldr,
        s_ldr_with_postinc,
        h_ldr_with_postinc,
        fcvt_s_h,
        fmul_s,
        umov_d,
        mov_d01,
        mov_b00,
        mov_vtov_d,
        fcsel,
        VecToGprMov,
        Mov_xtov_d,
        mov_wtov_s,
        d_stp_stack_with_inc,
        d_str_stack_with_inc,
        b_ldr_stack_with_inc,
        d_ldr_stack_with_inc,
        fmov_s_form,  # from double/single to gen reg
        fmov_d_form,  # from double/single to gen reg (64-bit)
        vdup_w,
    ): [
        ExecutionUnit.VEC0,
        ExecutionUnit.VEC1,
    ],  # these instructions use VEC0 or VEC1
    is_qform_form_of(vmov): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vmov): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(trn1): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(trn1): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(trn2): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(trn2): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(ASimdCompare): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(ASimdCompare): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vzip1): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_qform_form_of(AArch64NeonCount): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(AArch64NeonCount): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_dform_form_of(vzip1): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vzip2): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vzip2): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vext): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vext): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vuzp1): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vuzp1): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vuzp2): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vuzp2): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vsub): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vsub): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vadd): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vadd): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vshl): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vshl): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vshrn): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vshrn): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vushr): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vushr): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vushl_reg): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_qform_form_of(vsshr): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vsshr): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vmla): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vmla): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    is_qform_form_of(vmls): [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_dform_form_of(vmls): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    vshl_d: [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    vuxtl: [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    is_qform_form_of(AArch64NeonShiftInsert): [
        [ExecutionUnit.VEC0, ExecutionUnit.VEC1]
    ],
    is_dform_form_of(AArch64NeonShiftInsert): [ExecutionUnit.VEC0, ExecutionUnit.VEC1],
    (Stp_X, Stp_W, w_stp_with_imm_sp, Str_X): ExecutionUnit.SCALAR_STORE,
    (
        ldr_const,
        ldr_sxtw_wform,
        Ldr_X,
        Ldp_W,
        s_ldp_with_inc,
        s_ldp,
    ): ExecutionUnit.SCALAR_LOAD,
    # A multi-cycle LDP holds the in-order issue until it is done: nothing
    # issues beside it. Measured on the Orange Pi 5B's A55 (r2p0) with the
    # PMU cycle counter, in cycles per pattern: LDP Q 4.04 and LDP X 2.04
    # alone, LDP Q + 4 Q-form ops 8.24, LDP Q + 8 ALU ops 8.43, LDP X + 2
    # Q-form ops 4.13, LDP X + 4 ALU ops 4.24. Stores do not block (STR X +
    # a Q-form op 1.13). Single-cycle loads are not measured and keep the
    # load unit alone.
    (Ldp_X, q_ldp_with_inc, q_ldp_with_postinc): [list(ExecutionUnit)],
    (umull_wform, mul_wform, umaddl_wform): ExecutionUnit.SCALAR_MUL(),
    (
        lsr_imm,
        bic,
        bic_reg,
        bfi,
        ubfx,
        add,
        mov_imm,
        mov_xform,
        movw_imm,
        cmp_imm,
        eor,
        eon,
        eor_shifted,
        bic_shifted,
        and_twoarg,
        and_shifted,
        orr,
        orr_shifted,
        ror,
        add_imm,
        add_sp_imm,
        add2,
        add_shifted,
        adcs_to_zero,
        adcs_zero_r_to_zero,
        adcs_zero2,
        cmn,
        and_imm,
        nop,
        Vins,
        tst_wform,
        movk_imm,
        movk_imm_lsl,
        movz_imm,
        movz_imm_lsl,
        sub,
        sub_imm,
        cmp,
        cmp_xzr,
        sbcs_zero_to_zero,
        cmp_xzr2,
        mov,
        ngc_zero,
        subs_wform,
        asr_wform,
        asr_imm,
        asr,
        and_imm_wform,
        lsr_wform,
        lsr,
        eor_wform,
        eon_wform,
        sxtb,
        uxtb,
    ): ExecutionUnit.SCALAR(),
    AArch64ConditionalCompare: ExecutionUnit.SCALAR(),
    # NOTE: AESE/AESMC and AESD/AESIMC pairs can be dual-issued on A55 but this
    # is not modeled
    AESInstruction: [[ExecutionUnit.VEC0, ExecutionUnit.VEC1]],
    (csel, csel_xzr_ne): ExecutionUnit.SCALAR(),
    (
        crc32b,
        crc32h,
        crc32w,
        crc32x,
        crc32cb,
        crc32ch,
        crc32cw,
        crc32cx,
    ): ExecutionUnit.SCALAR(),
}

inverse_throughput = {
    (
        vadd,
        vsub,
        vmov,
        vmul,
        vmul_lane,
        vqrdmulh,
        vqrdmulh_lane,
        vqdmulh_lane,
        vqdmulh_vector,
        Vmull,
        Vmlal,
        umov_d,
        vuaddlv_sform,
    ): 1,
    (sub_imm, cmp, cmp_xzr): 1,
    (
        vmla,
        vmla_lane,
        vfmla_lane_4s,
        vfmla_4s,
        vfcvtl_4s,
        vfcvtl2_4s,
        vmls,
        vmls_lane,
    ): 1,
    (vshl, vshl_d, vsshr, vushr, vushl_reg, vuxtl): 1,
    (trn2, trn1, ASimdCompare): 1,
    (Ldr_D, s_ldr, s_ldr_with_postinc, h_ldr_with_postinc): 1,
    # Estimates from the Cortex-A55 optimization guide, not yet measured
    # on the RK3588S: Q-form SDOT and SCVTF one per cycle, scalar FCVT and
    # FMUL on either 64-bit lane.
    (vsdot_4s, vsdot_lane_4s, vscvtf_4s, fcvt_s_h, fmul_s, vmovi, vfmul_lane_4s): 1,
    # Q-form ADDP at half rate; INS by element on either lane.
    vaddp_4s: 2,
    vmov_h_lane: 1,
    (Ldr_Q): 2,
    (AArch64NeonCount): 1,
    (Str_Q): 1,
    (tst_wform): 1,
    (nop, Vins, Ldr_X, Str_X): 1,
    Ldp_X: 2,
    Ldp_W: 1,
    St4: 5,
    St3: 3,
    St2: 2,
    q_st1_4_with_postinc: 4,
    Ld4: 9,
    Ld3: 6,
    Ld2: 4,
    q_ld1_2: 4,
    s_ldp_with_inc: 1,
    s_ldp: 1,
    q_ldp_with_inc: 4,
    q_ldp_with_postinc: 4,
    vxtn: 1,
    vshrn: 2,
    vtbl: 1,  # N cycles (N = number of registers in the table)
    vtbl_2: 2,
    (fcsel): 1,
    (csel, csel_xzr_ne): 1,
    (VecToGprMov, Mov_xtov_d, mov_wtov_s): 1,
    (
        movk_imm,
        movk_imm_lsl,
        movz_imm,
        movz_imm_lsl,
        mov,
        mov_imm,
        mov_xform,
        movw_imm,
    ): 1,
    (d_stp_stack_with_inc, d_str_stack_with_inc): 1,
    (Stp_X, Stp_W, w_stp_with_imm_sp): 1,
    (ldr_const): 1,
    (ldr_sxtw_wform): 3,
    (lsr_imm, ror): 1,
    (lsr, lsr_wform): 2,
    (umull_wform, mul_wform, umaddl_wform): 1,
    (and_twoarg, and_imm, and_imm_wform): 1,
    (
        add,
        add_imm,
        add2,
        add_shifted,
        add_sp_imm,
        adcs_to_zero,
        adcs_zero2,
        adcs_zero_r_to_zero,
        cmn,
    ): 1,
    (
        cmp_xzr2,
        cmp_imm,
        sub,
        subs_wform,
        asr_wform,
        asr_imm,
        sbcs_zero_to_zero,
        ngc_zero,
    ): 1,
    asr: 2,
    (bfi, ubfx): 1,
    VShiftImmediateRounding: 1,
    AArch64NeonShiftInsert: 1,
    (vusra): 1,
    (AArch64NeonLogical, vbif, vbit, vbsl): 1,
    vext: 1,
    (vuzp1, vuzp2): 1,
    (q_ldr1_stack, Q_Ld2_Lane_Post_Inc, q_ldr1_post_inc, q_ld2_lane_s): 1,
    (b_ldr_stack_with_inc, d_ldr_stack_with_inc): 1,
    (mov_d01, mov_b00, mov_vtov_d): 1,
    (vzip1, vzip2): 1,
    (eor_wform, eon_wform): 1,
    (eon, eor, bic, bic_reg, eor_shifted, bic_shifted, and_shifted, orr, orr_shifted): 1,
    AArch64ConditionalCompare: 1,
    AESInstruction: 1,
    fmov_s_form: 1,  # from double/single to gen reg
    fmov_d_form: 1,  # from double/single to gen reg (64-bit)
    vdup_w: 1,
    (sxtb, uxtb): 1,
    (crc32b, crc32h, crc32w, crc32x, crc32cb, crc32ch, crc32cw, crc32cx): 1,
}

default_latencies = {
    vdup_w: 3,
    vmov: 2,
    # Measured on the Orange Pi 5B's A55 (r2p0) with the PMU cycle counter,
    # each dependent pair against the same pair on independent registers:
    # Q-form ADD to a logical op 3.09 against 2.09 cycles per pair.
    is_qform_form_of(vadd): 2,
    is_qform_form_of(vsub): 3,
    is_dform_form_of([vadd, vsub]): 2,
    (trn1, trn2, ASimdCompare): 2,
    (
        vmul,
        vmul_lane,
        vqrdmulh,
        vqrdmulh_lane,
        vqdmulh_lane,
        vqdmulh_vector,
        Vmull,
        Vmlal,
    ): 4,
    (
        vmla,
        vmla_lane,
        vfmla_lane_4s,
        vfmla_4s,
        vfcvtl_4s,
        vfcvtl2_4s,
        vmls,
        vmls_lane,
    ): 4,
    (Ldr_D, s_ldr, s_ldr_with_postinc, h_ldr_with_postinc): 3,
    (vsdot_4s, vsdot_lane_4s, vscvtf_4s, fcvt_s_h, fmul_s, vfmul_lane_4s): 4,
    (vaddp_4s, vmov_h_lane): 2,
    vmovi: 2,
    (Ldr_Q, Str_Q): 4,
    (sub_imm, cmp, cmp_xzr): 2,
    AArch64NeonCount: 2,
    St4: 5,
    St3: 3,
    St2: 2,
    q_st1_4_with_postinc: 4,
    # TODO: Add distinction between Q/D and B/H vs. D/S
    q_ld1_2: 6,
    Ld2: 6,
    Ld3: 8,
    Ld4: 11,
    vxtn: 2,
    vshrn: 2,
    vtbl: 2,  # 2+N-1 cycles (N = number of registers in the table)
    vtbl_2: 3,
    (vuxtl): 2,
    (Str_X, Ldr_X): 4,
    # LDP X to an ALU op 3.09 against 2.09 (4 into a shifted operand, see
    # get_latency).
    Ldp_X: 3,
    Ldp_W: 3,
    s_ldp_with_inc: 4,
    s_ldp: 4,
    q_ldp_with_inc: 6,
    # LDP Q (post-index) to a Q-form op: no stall beyond the LDP's own 4
    # issue cycles (5.09 dependent and independent).
    q_ldp_with_postinc: 4,
    (Vins, umov_d): 2,
    (tst_wform): 1,
    (fcsel): 2,
    (csel, csel_xzr_ne): 1,
    (VecToGprMov, Mov_xtov_d, mov_wtov_s): 2,
    (
        movk_imm,
        movk_imm_lsl,
        movz_imm,
        movz_imm_lsl,
        mov,
        mov_imm,
        mov_xform,
        movw_imm,
    ): 1,
    (d_stp_stack_with_inc, d_str_stack_with_inc): 1,
    (Stp_X, Stp_W, w_stp_with_imm_sp): 1,
    (ldr_const): 3,
    (ldr_sxtw_wform): 5,
    (lsr, lsr_wform): 1,
    lsr_imm: 2,
    (umull_wform, mul_wform, umaddl_wform): 3,
    (vuaddlv_sform): 3,
    (and_imm, and_imm_wform): 1,
    (add2, add_shifted, add_sp_imm): 2,
    (
        add,
        add_imm,
        adcs_to_zero,
        adcs_zero_r_to_zero,
        adcs_zero2,
        cmn,
        sub,
        subs_wform,
        asr,
        sbcs_zero_to_zero,
        cmp_xzr2,
        ngc_zero,
        cmp_imm,
    ): 1,
    (asr_wform, asr_imm): 2,
    (bfi, ubfx): 2,
    vushl_reg: 2,
    VShiftImmediateRounding: 3,
    # SHL and USHR #imm to a logical op 2.09, like the logical ops; a Q-form
    # result into a shift's source costs 2 (see get_latency).
    (vshl, vushr): 1,
    (vshl_d, vsshr): 2,
    AArch64NeonShiftInsert: 2,
    # USRA to STR Q 3.09 against 2.09.
    (vusra): 2,
    (AArch64NeonLogical, vbif, vbit, vbsl): 1,
    vext: 2,
    (vuzp1, vuzp2): 2,
    (q_ldr1_stack, Q_Ld2_Lane_Post_Inc, q_ldr1_post_inc): 3,
    q_ld2_lane_s: 3,
    (b_ldr_stack_with_inc, d_ldr_stack_with_inc): 3,
    (mov_d01, mov_b00, mov_vtov_d): 2,
    (vzip1, vzip2): 2,
    (eor_wform, eon_wform): 1,
    # According to SWOG, this is 2 cycles, byt if the output is used as a
    # _non-shifted_ input to the next instruction, the effective latency
    # seems to be 1 cycle. See https://eprint.iacr.org/2022/1243.pdf
    (eor_shifted, bic_shifted, and_shifted, orr_shifted): 1,
    (eon, ror, eor, bic, bic_reg, and_twoarg, orr): 1,
    AArch64ConditionalCompare: 1,
    # NOTE: AESE/AESMC and AESD/AESIMC pairs can be dual-issued on A55 but this
    # is not modeled
    AESInstruction: 2,
    fmov_s_form: 1,  # from double/single to gen reg
    fmov_d_form: 1,  # from double/single to gen reg (64-bit)
    (sxtb, uxtb): 1,
    (crc32b, crc32h, crc32x, crc32cb, crc32ch, crc32cx): 2,
    (crc32w, crc32cw): 1,
}


_SHIFTED = (AArch64ShiftedArithmetic, AArch64LogicalShifted)
_Q_SIMPLE = (AArch64NeonLogical, vbif, vbit, vbsl, vshl, vushr)
_SELECT = (vbif, vbit, vbsl)


def _produced(src, out_idx):
    """The register `src` writes as its output `out_idx`. Slothy does not say
    whether the index counts outputs or in/out operands; this is used only
    for instructions that have one kind."""
    regs = src.args_out or src.args_in_out
    return regs[out_idx] if out_idx < len(regs) else None


def _board_latency(src, out_idx, dst, latency):
    """Forwarding measured on the Orange Pi 5B's A55 (r2p0), dependent pairs
    against independent ones, in cycles per pair:
    - into the shifted operand of an ALU op: LDP X 4 (ldx>xsh 4.09 against
      ldx>x 3.09), a shifted ALU op 2 (xsh>xsh 2.09 against xsh>x 1.09);
    - a Q-form logical op, BIF/BIT/BSL, SHL or USHR into the source of SHL,
      USHR or USRA: 2 (vq>shl, bsl>shl, vq>usra 3.09 against 2.09);
    - the same into the operand BIF/BIT/BSL overwrites: 2 (vq>bsl on the
      mask, bsl>bsl, ushr>bif 3.09), but 1 into the others (2.09)."""
    if isinstance(dst, _SHIFTED) and _produced(src, out_idx) == dst.args_in[1]:
        if isinstance(src, Ldp_X):
            return latency + 1
        if isinstance(src, _SHIFTED):
            return max(latency, 2)
    if isinstance(src, _Q_SIMPLE):
        if isinstance(dst, (vshl, vushr, vusra)):
            return max(latency, 2)
        if isinstance(dst, _SELECT) and _produced(src, out_idx) == dst.args_in_out[0]:
            return max(latency, 2)
    return latency


def get_latency(src, out_idx, dst):
    instclass_src = find_class(src)
    instclass_dst = find_class(dst)

    latency = lookup_multidict(default_latencies, src, instclass_src)
    latency = _board_latency(src, out_idx, dst, latency)

    if instclass_dst in [trn1, trn2, vzip1, vzip2, vuzp1, vuzp2, fcsel] and latency < 3:
        latency += 1

    if [instclass_src, instclass_dst] in [
        [lsr_imm, mul_wform],
        [lsr_imm, umaddl_wform],
        # BIC into USRA is 2 on the board (vbic>usra 3.09): _board_latency
        # covers it and the other Q-form logical ops.
    ]:
        latency += 1

    if (
        isinstance(src, Vmlal)
        and isinstance(dst, Vmlal)
        and src.args_in_out[0] == dst.args_in_out[0]
    ):
        return (
            4,
            lambda t_src, t_dst: t_dst.program_start_var == t_src.program_start_var + 2,
        )

    if (
        instclass_src == umaddl_wform
        and instclass_dst == umaddl_wform
        and src.args_out[0] == dst.args_out[0]
    ):
        return (
            3,
            lambda t_src, t_dst: t_dst.program_start_var == t_src.program_start_var + 1,
        )

    return latency


def get_units(src):
    instclass_src = find_class(src)
    units = lookup_multidict(execution_units, src, instclass_src)
    if isinstance(units, list):
        return units
    return [units]


def get_inverse_throughput(src):
    instclass_src = find_class(src)
    return lookup_multidict(inverse_throughput, src, instclass_src)
