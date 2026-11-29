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

.visible .entry attn_weighted_sum_f32(
    .param .u64 mem_ptr,
    .param .u64 prob_ptr,
    .param .u64 out_ptr,
    .param .u32 length,
    .param .u32 width,
    .param .u32 heads,
    .param .f32 scale
) {
    .reg .pred %p<3>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [mem_ptr];
    ld.param.u64 %rd2, [prob_ptr];
    ld.param.u64 %rd3, [out_ptr];
    ld.param.u32 %r1, [length];
    ld.param.u32 %r2, [width];
    ld.param.u32 %r3, [heads];
    ld.param.f32 %f1, [scale];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    mul.lo.u32 %r8, %r3, %r2;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra DONE_WS;

    div.u32 %r9, %r7, %r2;
    rem.u32 %r10, %r7, %r2;
    mul.lo.u32 %r11, %r9, %r1;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r13, 0;

LOOP_WS:
    setp.ge.u32 %p2, %r13, %r1;
    @%p2 bra END_WS;
    add.u32 %r4, %r11, %r13;
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f3, [%rd5];
    mad.lo.u32 %r5, %r13, %r2, %r10;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f4, [%rd7];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r13, %r13, 1;
    bra LOOP_WS;

END_WS:
    mul.f32 %f5, %f2, %f1;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f5;

DONE_WS:
    ret;
}

.visible .entry batched_matvec_mxfp4_f32(
    .param .u64 packed_ptr,
    .param .u64 exp_ptr,
    .param .u64 x_ptr,
    .param .u64 y_ptr,
    .param .u32 rows,
    .param .u32 cols,
    .param .u32 batch,
    .param .f32 scale
) {
    .reg .pred %p<6>;
    .reg .b32 %r<22>;
    .reg .b64 %rd<13>;
    .reg .f32 %f<7>;

    ld.param.u64 %rd1, [packed_ptr];
    ld.param.u64 %rd2, [exp_ptr];
    ld.param.u64 %rd3, [x_ptr];
    ld.param.u64 %rd4, [y_ptr];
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
    @%p1 bra DONE_MX;

    div.u32 %r9, %r7, %r1;
    rem.u32 %r10, %r7, %r1;
    mul.lo.u32 %r11, %r10, %r2;
    mul.lo.u32 %r12, %r9, %r2;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r13, 0;

LOOP_MX:
    setp.ge.u32 %p2, %r13, %r2;
    @%p2 bra END_MX;
    add.u32 %r14, %r11, %r13;
    shr.u32 %r15, %r14, 1;
    cvt.u64.u32 %rd5, %r15;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.u8 %r16, [%rd6];
    and.b32 %r17, %r14, 1;
    setp.ne.u32 %p3, %r17, 0;
    @%p3 shr.u32 %r16, %r16, 4;
    and.b32 %r16, %r16, 15;
    shr.u32 %r18, %r16, 3;
    and.b32 %r19, %r16, 7;

    mov.f32 %f3, 0f00000000;
    setp.eq.u32 %p4, %r19, 1;
    @%p4 mov.f32 %f3, 0f3F000000;
    setp.eq.u32 %p4, %r19, 2;
    @%p4 mov.f32 %f3, 0f3F800000;
    setp.eq.u32 %p4, %r19, 3;
    @%p4 mov.f32 %f3, 0f3FC00000;
    setp.eq.u32 %p4, %r19, 4;
    @%p4 mov.f32 %f3, 0f40000000;
    setp.eq.u32 %p4, %r19, 5;
    @%p4 mov.f32 %f3, 0f40400000;
    setp.eq.u32 %p4, %r19, 6;
    @%p4 mov.f32 %f3, 0f40800000;
    setp.eq.u32 %p4, %r19, 7;
    @%p4 mov.f32 %f3, 0f40C00000;
    setp.ne.u32 %p4, %r18, 0;
    @%p4 neg.f32 %f3, %f3;

    shr.u32 %r20, %r14, 5;
    cvt.u64.u32 %rd7, %r20;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.s8 %r21, [%rd8];
    setp.eq.s32 %p5, %r21, -128;
    add.s32 %r21, %r21, 127;
    shl.b32 %r21, %r21, 23;
    mov.b32 %f4, %r21;
    @%p5 mov.f32 %f4, 0f00000000;
    mul.f32 %f3, %f3, %f4;

    add.u32 %r5, %r12, %r13;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f5, [%rd10];
    fma.rn.f32 %f2, %f3, %f5, %f2;
    add.u32 %r13, %r13, 1;
    bra LOOP_MX;

END_MX:
    mul.f32 %f6, %f2, %f1;
    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd12, %rd4, %rd11;
    st.global.f32 [%rd12], %f6;

DONE_MX:
    ret;
}
\0";
