// The call trees of calls.py. A root is .globl; the other functions are its callees. Written by hand for the test.
//
// site_<root> is a patched site: with the patch on, its instruction is replaced by what PATCH in calls.py says. The code
// after mod_end is outside the lifted module: the replacements, and host_fn, which stands for a function of the runtime.
    .text

// The function saves D8, writes lane 0 only and returns the whole register: the upper half is the caller's.
    .globl ins_s_low
ins_s_low:
    stp d8, d9, [sp, #-16]!
    mov v8.s[0], w0
    mov v0.16b, v8.16b
    ldp d8, d9, [sp], #16
    ret

    .globl ins_d_low
ins_d_low:
    stp d8, d9, [sp, #-16]!
    mov v9.d[0], x1
    mov v0.16b, v9.16b
    ldp d8, d9, [sp], #16
    ret

    .globl fmov_top
fmov_top:
    str d10, [sp, #-16]!
    fmov v10.d[1], x0
    mov v0.16b, v10.16b
    ldr d10, [sp], #16
    ret

    .globl ld1_lane
ld1_lane:
    str d11, [sp, #-16]!
    ld1 {v11.h}[0], [x2]
    mov v0.16b, v11.16b
    ldr d11, [sp], #16
    ret

    .globl ins_elem
ins_elem:
    str d12, [sp, #-16]!
    mov v12.s[0], v1.s[3]
    mov v0.16b, v12.16b
    ldr d12, [sp], #16
    ret

// A scalar load clears the upper half: not a read of the old value.
    .globl ldr_s_clears
ldr_s_clears:
    str d8, [sp, #-16]!
    ldr s8, [x2]
    mov v0.16b, v8.16b
    ldr d8, [sp], #16
    ret

// The low lane is written on one path only.
    .globl one_path
one_path:
    str d8, [sp, #-16]!
    cbz w0, 1f
    mov v8.s[0], w1
1:
    mov v0.16b, v8.16b
    ldr d8, [sp], #16
    ret

// A callee writes one lane of the caller's register and gives it back.
    .globl through
through:
    stp x29, x30, [sp, #-32]!
    stp d8, d9, [sp, #16]
    mov v8.16b, v1.16b
    bl 2f
    mov v2.16b, v0.16b
    fmov x1, d8
    ldp d8, d9, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
through_b:
2:
    stp d8, d9, [sp, #-16]!
    mov v8.s[0], w0
    mov v0.16b, v8.16b
    ldp d8, d9, [sp], #16
    ret

// Saved and given back in halves: not the whole register, so the caller sees a changed one.
    .globl narrow_call
narrow_call:
    stp x29, x30, [sp, #-32]!
    str d8, [sp, #16]
    fmov d8, x0
    bl 3f
    fmov x1, d8
    ldr d8, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
narrow_call_b:
3:
    str s8, [sp, #-16]!
    fmov d8, x1
    mov v0.16b, v8.16b
    ldr s8, [sp], #16
    ret

    .globl narrow_call_w
narrow_call_w:
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    mov x19, x0
    bl 5f
    add x1, x19, #1
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
narrow_call_w_b:
5:
    str w19, [sp, #-16]!
    mov x19, x1
    add x0, x19, #1
    ldr w19, [sp], #16
    ret

// The same with general registers: a part written keeps the rest.
    .globl movk_saved
movk_saved:
    stp x19, x20, [sp, #-16]!
    movk x19, #0x1234, lsl #16
    bfi x20, x0, #4, #8
    eor x0, x19, x20
    ldp x19, x20, [sp], #16
    ret

// A fragment shared by the compiler goes on with values in registers no convention names.
    .globl shared_part
shared_part:
    stp x29, x30, [sp, #-16]!
    mov x9, x1
    mov x10, x0
    mov v20.16b, v2.16b
    bl 6f
    eor x0, x9, x10
    mov v0.16b, v20.16b
    ldp x29, x30, [sp], #16
    ret
shared_part_b:
6:
    movk x9, #0x77, lsl #32
    bfi x10, x9, #8, #16
    fmov v20.d[1], x10
    mov v20.b[0], w9
    ret

// A part of a register the convention gives up, written by the callee and read whole by the caller.
    .globl ins_v16
ins_v16:
    stp x29, x30, [sp, #-16]!
    mov v16.16b, v3.16b
    mov v17.16b, v4.16b
    bl 4f
    mov v0.16b, v16.16b
    mov v1.16b, v17.16b
    ldp x29, x30, [sp], #16
    ret
ins_v16_b:
4:
    mov v16.s[0], w0
    mov v17.h[7], w1
    ret

    .globl narrow_xtn2
narrow_xtn2:
    str d13, [sp, #-16]!
    xtn2 v13.4s, v2.2d
    mov v0.16b, v13.16b
    ldr d13, [sp], #16
    ret

    .globl bif_saved
bif_saved:
    str d14, [sp, #-16]!
    bif v14.16b, v2.16b, v3.16b
    mla v14.4s, v2.4s, v3.4s
    mov v0.16b, v14.16b
    ldr d14, [sp], #16
    ret

// A patched site with a call: values the locals alone hold, then a callee whose frame must not lie on this one's.
    .globl p_call
p_call:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str d8, [sp, #32]
    add x15, x1, #7
    str x15, [sp, #88]
    mov x19, x0
    mov x20, x1
    mov v8.16b, v1.16b
    add x9, x1, #3
site_p_call:
    stp xzr, xzr, [sp, #64]
    add x0, x19, x20
    mov x1, x9
    bl 7f
    ldr x15, [sp, #88]
    eor x0, x0, x15
    add x1, x20, x19
    fmov x2, d8
    eor x1, x1, x2
    ldr d8, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    ret
p_call_b:
7:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    mov x19, #0
    mov x20, #0
    stp x19, x20, [sp, #32]
    add x0, x0, x1
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// Another instruction instead.
    .globl p_alt
p_alt:
    mov x9, x1
    add x10, x0, #1
site_p_alt:
    add x9, x9, #7
    eor x0, x9, x10
    mov x1, x9
    ret

// A code cave with a call that jumps back.
    .globl p_cave
p_cave:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str d8, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov w12, #9
site_p_cave:
    add x19, x19, #1
back_p_cave:
    bl 8f
    add x0, x0, x19
    eor x1, x20, x12
    ldr d8, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    ret
p_cave_b:
8:
    stp x29, x30, [sp, #-16]!
    mov x0, #11
    mov x12, #12
    ldp x29, x30, [sp], #16
    ret

// The entry replaced by a jump to a host function.
    .globl p_entry
p_entry:
site_p_entry:
    add x0, x0, #2
    mov x1, x0
    ret

// A patched site in a loop.
    .globl p_loop
p_loop:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str d8, [sp, #32]
    mov x19, #0
    and x20, x1, #7
    mov x11, x0
1:
    add x11, x11, #5
site_p_loop:
    add x19, x19, x11
    str x11, [sp, #72]
    sub x20, x20, #1
    ldr x11, [sp, #72]
    tbz x20, #63, 1b
    mov x0, x19
    mov x1, x11
    ldr d8, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    ret

// One branch jumps, the other writes a register that is stored where the paths meet.
    .globl p_goto
p_goto:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str d8, [sp, #32]
    mov x19, x0
    mov x20, x1
    tbz w0, #0, 2f
    mov x0, x1
    bl 9f
site_p_goto:
    mov x0, x19
    b 3f
2:
    mov x0, x20
    bl 9f
3:
back_p_goto:
    bl 9f
    mov x1, x19
    ldr d8, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    ret
p_goto_b:
9:
    add x0, x0, #0x11
    eor x0, x0, x0, lsl #3
    ret

// A conditional jump out of the function: what it stores for its target is not stored on the way on.
    .globl cond_tail
cond_tail:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str d8, [sp, #32]
    mov x19, x0
    mov x20, x1
    add x2, x0, #9
    eor x3, x1, x0
    mov v2.16b, v1.16b
    bl cond_tail_c
    eor x0, x0, x19
    mov x1, x20
    ldr d8, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    ret
cond_tail_c:
    add x2, x0, #33
    add x3, x1, #44
    fmov d2, x2
    tbnz w0, #1, cond_tail_t
    eor x2, x2, x1
    b cond_tail_u
cond_tail_t:
    eor x0, x2, x3
    fmov x1, d2
    ret
cond_tail_u:
    stp x29, x30, [sp, #-16]!
    bl cond_tail_t
    add x0, x0, x3
    ldp x29, x30, [sp], #16
    ret

    .globl cond_tail2
cond_tail2:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str d8, [sp, #32]
    mov x19, x0
    mov x20, x1
    bl cond_tail2_c
    eor x0, x0, x19
    ldr d8, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #96
    ret
cond_tail2_c:
    stp x29, x30, [sp, #-32]!
    add x3, x1, #44
    fmov d2, x3
    add x2, x0, #5
    tbnz w0, #1, 4f
    mov x0, x2
    bl cond_tail2_t
4:
    ldp x29, x30, [sp], #32
    add x2, x2, x3
    tbz w1, #0, cond_tail2_t
    add x0, x0, #1
    b cond_tail2_t
cond_tail2_t:
    eor x0, x2, x3
    fmov x1, d2
    ret

// One function cut into pieces that jump into each other: the last piece gives the saved registers back. Its own values
// of X23 and X24 went to the Cpu for the second piece, so what the last one loads has to go there too, whoever called.
    .globl split
split:
    stp x29, x30, [sp, #-32]!
    stp x23, x24, [sp, #16]
    mov x23, x0
    add x24, x1, #5
    b split_mid
split_mid:
    eor x0, x23, x24
    add x1, x23, x24
    b split_end
split_end:
    ldp x23, x24, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

// An indirect call whose usual target the lifter was told (LIKELY in calls.py): here it is that one, below another.
    .globl usual_hit
usual_hit:
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    mov x19, x0
    adr x9, usual_a
call_usual_hit:
    blr x9
    add x0, x0, x19
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

    .globl usual_miss
usual_miss:
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    mov x19, x0
    adr x9, usual_b
call_usual_miss:
    blr x9
    add x0, x0, x19
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

usual_a:
    add x0, x0, #3
    eor x1, x1, x0
    mov v0.d[0], x0
    ret

usual_b:
    stp x19, x30, [sp, #-16]!
    mov x19, #77
    mul x0, x0, x19
    mov x1, x19
    mov v0.d[0], x19
    ldp x19, x30, [sp], #16
    ret

// A call and a jump through a stub whose function the runtime decides (rt_imports): host_fn.
    .globl import_call
import_call:
    stp x20, x30, [sp, #-16]!
    mov x20, x1
    bl import_stub
    add x1, x1, x20
    ldp x20, x30, [sp], #16
    ret

    .globl import_jump
import_jump:
    add x0, x0, #9
    b import_stub

import_stub:
    b host_fn

mod_end:
    nop
alt_p_alt:
    mov x9, #5
cave_p_cave:
    mov x0, x19
    mov x1, x20
    bl host_fn
    mov x19, x0
    add x20, x20, x1
    b back_p_cave
cave_end:
    nop
host_fn:
    add x0, x0, x0, lsl #1
    eor x1, x1, x0
    mov x8, #136
    mov x9, #137
    mov x10, #138
    mov x11, #139
    mov x12, #140
    mov x13, #141
    mov x14, #142
    mov x15, #143
    mov x16, #144
    mov x17, #145
    mov v0.d[0], x0
    mov v0.d[1], x1
    mov v16.16b, v0.16b
    ret
