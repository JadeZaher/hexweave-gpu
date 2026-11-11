//! PTX source (`sm_75`/`sm_89`) for RTX 4060 batched tile matrix-vector and outer-product reduction.

pub(super) const PTX_SOURCE: &[u8] = b"\
.version 7.5
.target sm_75
.address_size 64

.visible .entry batched_matvec_f32(
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u64 y_ptr,
    .param .u32 rows,
    .param .u32 cols,
    .param .u32 batch,
    .param .f32 scale
) {
    .reg .pred %p<3>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [x_ptr];
    ld.param.u64 %rd3, [y_ptr];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [cols];
    ld.param.u32 %r3, [batch];
    ld.param.f32 %f1, [scale];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    mul.lo.u32 %r8, %r3, %r1;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra DONE_MV;

    div.u32 %r9, %r7, %r1;
    rem.u32 %r10, %r7, %r1;
    mul.lo.u32 %r11, %r10, %r2;
    mul.lo.u32 %r12, %r9, %r2;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r13, 0;

LOOP_MV:
    setp.ge.u32 %p2, %r13, %r2;
    @%p2 bra END_MV;
    add.u32 %r4, %r11, %r13;
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f3, [%rd5];
    add.u32 %r5, %r12, %r13;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f4, [%rd7];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r13, %r13, 1;
    bra LOOP_MV;

END_MV:
    mul.f32 %f5, %f2, %f1;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f5;

DONE_MV:
    ret;
}

.visible .entry batched_outer_f32(
    .param .u64 dw_ptr,
    .param .u64 left_ptr,
    .param .u64 right_ptr,
    .param .u32 rows,
    .param .u32 cols,
    .param .u32 batch,
    .param .f32 scale
) {
    .reg .pred %p<3>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<7>;

    ld.param.u64 %rd1, [dw_ptr];
    ld.param.u64 %rd2, [left_ptr];
    ld.param.u64 %rd3, [right_ptr];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [cols];
    ld.param.u32 %r3, [batch];
    ld.param.f32 %f1, [scale];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    mul.lo.u32 %r8, %r1, %r2;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra DONE_OUT;

    div.u32 %r9, %r7, %r2;
    rem.u32 %r10, %r7, %r2;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r13, 0;

LOOP_OUT:
    setp.ge.u32 %p2, %r13, %r3;
    @%p2 bra END_OUT;
    mad.lo.u32 %r4, %r13, %r1, %r9;
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f3, [%rd5];
    mad.lo.u32 %r5, %r13, %r2, %r10;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd3, %rd6;
    ld.global.f32 %f4, [%rd7];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r13, %r13, 1;
    bra LOOP_OUT;

END_OUT:
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd1, %rd8;
    mul.f32 %f6, %f2, %f1;
    st.global.f32 [%rd9], %f6;

DONE_OUT:
    ret;
}
\0";
