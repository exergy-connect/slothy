// One iteration of the 64 x IDPADD.v4s8 loop. Slothy schedules this block;
// the branch and final store remain fixed around it in schedule.py.
LOAD.i32.unsigned.slot0 @r8, r0, offset:0
LOAD.i32.unsigned.slot1.wait01 @r9, r2, offset:0
IDPADD.v4s8 r6, r8, r9, r6
IADD_IMM.i32 r0, r0, #0x4
IADD_IMM.i32 r2, r2, #0x4
IADD_IMM.i32 r44, r44, #0xffffffff
