	.file	"<string>"
	.text
	.globl	crc32_blocks.thread
	.p2align	4
	.type	crc32_blocks.thread,@function
crc32_blocks.thread:
.Lfunc_begin0:
	.file	1 "/home/pedro/tiles-products" "/home/pedro/tiles-products/crc_keep.py"
	.loc	1 19 0
	.cfi_sections .debug_frame
	.cfi_startproc
	str	x23, [sp, #-48]!
	stp	x22, x21, [sp, #16]
	stp	x20, x19, [sp, #32]
	.cfi_def_cfa_offset 48
	.cfi_offset w19, -8
	.cfi_offset w20, -16
	.cfi_offset w21, -24
	.cfi_offset w22, -32
	.cfi_offset w23, -48
.Ltmp0:
	.loc	1 20 13 prologue_end
	cmn	x5, #1
	mov	x11, #-9223372036854775808
	ldrsw	x12, [sp, #88]
	ldr	w2, [sp, #64]
	ldr	w6, [sp, #72]
	ccmp	x1, x11, #0, eq
	ldrsw	x10, [sp, #80]
	ldr	w8, [sp, #56]
	ldrsw	x14, [sp, #136]
	ccmp	x5, #0, #4, ne
	ldr	w16, [sp, #104]
	ldr	w17, [sp, #112]
	ldr	w18, [sp, #128]
	csinc	x13, x5, xzr, ne
	ldr	w9, [sp, #96]
	ldr	w15, [sp, #120]
	sdiv	x11, x1, x13
	.loc	1 21 14
	madd	w2, w12, w6, w2
	madd	w16, w18, w17, w16
	madd	w8, w2, w10, w8
	smull	x10, w10, w12
	madd	w9, w16, w15, w9
	mul	x10, x10, x14
	sbfiz	x15, x8, #8, #32
	add	x15, x15, w9, sxtw
	lsl	x10, x10, #8
	.loc	1 21 5 is_stmt 0
	add	x12, x5, x10
	sub	x12, x12, #1
	.loc	1 20 13 is_stmt 1
	msub	x19, x11, x13, x1
	eor	x13, x19, x13
	cmp	x19, #0
	ccmp	x13, #0, #0, ne
	cset	w13, mi
	.loc	1 21 5
	cmp	x10, #1
	csinc	x10, x10, xzr, hi
	sdiv	x14, x12, x10
	msub	x12, x14, x10, x12
	eor	x10, x12, x10
	cmp	x12, #0
	ccmp	x10, #0, #0, ne
	cset	w10, mi
	sub	x12, x14, x10
	mul	x10, x12, x15
	add	x12, x10, x12
	cmp	x12, x5
	csel	x12, x12, x5, lt
	cmp	x10, x12
	b.ge	.LBB0_9
	.loc	1 0 5 is_stmt 0
	sub	x13, x11, x13
	ldr	x11, [sp, #48]
	mov	w14, #33568
	add	x15, x0, x3
	add	x17, x4, x7, lsl #2
	mov	w18, #50201
	mov	w0, #34866
	mov	w2, #4196
	mov	w3, #8392
	mov	w4, #16784
	movk	w14, #60856, lsl #16
	movk	w18, #1901, lsl #16
	movk	w0, #3803, lsl #16
	movk	w2, #7607, lsl #16
	movk	w3, #15214, lsl #16
	movk	w4, #30428, lsl #16
.LBB0_2:
	.loc	1 22 42 is_stmt 1
	add	x5, x10, #1
	.loc	1 22 30 is_stmt 0
	mul	x16, x10, x13
	.loc	1 22 41
	mul	x6, x5, x13
	.file	2 "/home/pedro/tiles-noslp/src/krn/hashlib" "/home/pedro/tiles-noslp/src/krn/hashlib/bytewise.py"
	.loc	2 28 5 is_stmt 1
	cmp	x16, x6
	b.ge	.LBB0_8
	.loc	2 0 5 is_stmt 0
	mov	w7, #-1
	mov	x6, x13
	.p2align	5, , 16
.LBB0_4:
	.loc	2 29 25 is_stmt 1
	tbnz	x16, #63, .LBB0_10
	cmp	x16, x1
	b.ge	.LBB0_10
	ldrb	w19, [x15, x16]
	.loc	2 32 9
	add	x16, x16, #1
	.loc	2 28 11
	subs	x6, x6, #1
	.loc	2 29 17
	eor	w7, w7, w19
	.loc	2 31 56
	sbfx	w19, w7, #0, #1
	.loc	2 31 37 is_stmt 0
	lsl	w20, w7, #30
	lsl	w22, w7, #28
	lsl	w23, w7, #27
	lsl	w21, w7, #29
	and	w19, w19, w14
	and	w20, w14, w20, asr #31
	and	w22, w0, w22, asr #31
	and	w23, w2, w23, asr #31
	and	w21, w18, w21, asr #31
	.loc	2 31 21
	eor	w19, w19, w7, lsr #1
	.loc	2 31 37
	lsl	w7, w7, #26
	.loc	2 31 21
	eor	w22, w23, w22
	eor	w20, w20, w19, lsr #1
	.loc	2 31 37
	and	w7, w3, w7, asr #31
	lsl	w19, w19, #26
	.loc	2 31 21
	eor	w21, w21, w20, lsr #6
	eor	w7, w7, w22
	.loc	2 31 37
	and	w19, w4, w19, asr #31
	.loc	2 31 21
	eor	w7, w7, w21
	eor	w7, w19, w7
	.loc	2 31 37
	lsl	w19, w20, #26
	and	w19, w14, w19, asr #31
	.loc	2 31 21
	eor	w7, w19, w7
	.loc	2 28 5 is_stmt 1
	b.ne	.LBB0_4
	.loc	2 33 12
	mvn	w16, w7
	.loc	1 21 5
	cmp	x5, x12
	.loc	1 22 9
	str	w16, [x17, x10, lsl #2]
	mov	x10, x5
	.loc	1 21 5
	b.ne	.LBB0_2
	b	.LBB0_9
	.loc	1 0 5 is_stmt 0
.Ltmp1:
	.p2align	5, , 16
.LBB0_8:
	.loc	1 21 5 is_stmt 1
	cmp	x5, x12
	.loc	1 22 9
	str	wzr, [x17, x10, lsl #2]
	mov	x10, x5
	.loc	1 21 5
	b.ne	.LBB0_2
.LBB0_9:
	.loc	1 19 1 epilogue_begin
	ldp	x20, x19, [sp, #32]
	ldp	x22, x21, [sp, #16]
	ldr	x23, [sp], #48
	ret
.LBB0_10:
	.loc	1 0 1 is_stmt 0
	mov	w13, #1
	.loc	1 19 1 is_stmt 1
	ldadd	w13, w12, [x11]
	cmn	w12, #1
	b.eq	.LBB0_12
	ldr	w13, [x11, #8]
	cmp	w12, w13
	b.hs	.LBB0_9
	b	.LBB0_13
.LBB0_12:
	add	x14, x11, #4
	ldset	w13, w13, [x14]
	ldr	w13, [x11, #8]
	cmp	w12, w13
	b.hs	.LBB0_9
.LBB0_13:
	mov	w13, #96
	movi	v0.2d, #0000000000000000
	umaddl	x11, w12, w13, x11
	mov	w13, #514
	movk	w13, #1, lsl #16
	str	w13, [x11, #16]
	mov	w13, #18
	stp	w12, w8, [x11, #28]
	str	w9, [x11, #36]
	stp	x10, x16, [x11, #40]
	str	x1, [x11, #56]
	stp	q0, q0, [x11, #64]
	str	q0, [x11, #96]
	stur	x13, [x11, #20]
	.loc	1 19 1 epilogue_begin is_stmt 0
	ldp	x20, x19, [sp, #32]
	ldp	x22, x21, [sp, #16]
	ldr	x23, [sp], #48
	ret
.Ltmp2:
.Lfunc_end0:
	.size	crc32_blocks.thread, .Lfunc_end0-crc32_blocks.thread
	.cfi_endproc

	.globl	crc32_blocks.grid
	.p2align	4
	.type	crc32_blocks.grid,@function
crc32_blocks.grid:
.Lfunc_begin1:
	.cfi_startproc
	sub	sp, sp, #160
	stp	x29, x30, [sp, #64]
	stp	x28, x27, [sp, #80]
	stp	x26, x25, [sp, #96]
	stp	x24, x23, [sp, #112]
	stp	x22, x21, [sp, #128]
	stp	x20, x19, [sp, #144]
	.cfi_def_cfa_offset 160
	.cfi_offset w19, -8
	.cfi_offset w20, -16
	.cfi_offset w21, -24
	.cfi_offset w22, -32
	.cfi_offset w23, -40
	.cfi_offset w24, -48
	.cfi_offset w25, -56
	.cfi_offset w26, -64
	.cfi_offset w27, -72
	.cfi_offset w28, -80
	.cfi_offset w30, -88
	.cfi_offset w29, -96
	ldr	w10, [sp, #200]
	ldr	w11, [sp, #192]
	ldr	w8, [sp, #208]
	umull	x14, w10, w11
	ldp	x12, x9, [sp, #216]
	cmp	x12, x9
	str	x9, [sp, #24]
	mul	x8, x14, x8
	str	x14, [sp, #56]
	ccmp	x8, #0, #4, lo
	b.ne	.LBB1_2
.LBB1_1:
	ldp	x20, x19, [sp, #144]
	ldp	x22, x21, [sp, #128]
	ldp	x24, x23, [sp, #112]
	ldp	x26, x25, [sp, #96]
	ldp	x28, x27, [sp, #80]
	ldp	x29, x30, [sp, #64]
	add	sp, sp, #160
	ret
.LBB1_2:
	ldr	w9, [sp, #176]
	ldr	w14, [sp, #168]
	mov	x13, x8
	ldr	w8, [sp, #184]
	add	x18, x0, x3
	add	x0, x4, x7, lsl #2
	mov	w3, #33568
	mov	w23, #50201
	mov	w24, #34866
	mov	w25, #4196
	ldr	x16, [sp, #160]
	mov	w26, #8392
	mov	w27, #16784
	movk	w3, #60856, lsl #16
	movk	w23, #1901, lsl #16
	movk	w24, #3803, lsl #16
	movk	w25, #7607, lsl #16
	movk	w26, #15214, lsl #16
	movk	w27, #30428, lsl #16
	movi	v0.2d, #0000000000000000
	umull	x15, w9, w14
	sxtw	x8, w8
	str	x9, [sp, #16]
	stp	x15, x14, [sp]
	smull	x14, w14, w9
	mov	x15, #-9223372036854775808
	mul	x8, x14, x8
	lsl	x8, x8, #8
	cmp	x8, #1
	csinc	x14, x8, xzr, hi
	cmn	x5, #1
	add	x8, x5, x8
	ccmp	x1, x15, #0, eq
	sub	x8, x8, #1
	ccmp	x5, #0, #4, ne
	csinc	x15, x5, xzr, ne
	sdiv	x17, x1, x15
	msub	x2, x17, x15, x1
	eor	x15, x2, x15
	cmp	x2, #0
	ccmp	x15, #0, #0, ne
	cset	w15, mi
	sub	x4, x17, x15
	sdiv	x15, x8, x14
	msub	x8, x15, x14, x8
	eor	x14, x8, x14
	cmp	x8, #0
	ccmp	x14, #0, #0, ne
	cset	w8, mi
	sub	x6, x15, x8
	mul	x8, x6, x4
	str	x8, [sp, #48]
	b	.LBB1_4
	.p2align	5, , 16
.LBB1_3:
	ldp	x8, x12, [sp, #24]
	add	x12, x12, #1
	cmp	x12, x8
	b.eq	.LBB1_1
.LBB1_4:
	ldp	x17, x9, [sp, #8]
	mov	x28, xzr
	udiv	x8, x12, x17
	msub	w14, w8, w17, w12
	udiv	x15, x8, x9
	msub	w8, w15, w9, w8
	ldr	x15, [sp]
	udiv	x15, x12, x15
	madd	w8, w9, w15, w8
	madd	w8, w8, w17, w14
	sbfiz	x30, x8, #8, #32
	stp	x12, x8, [sp, #32]
	b	.LBB1_6
	.p2align	5, , 16
.LBB1_5:
	add	x28, x28, #1
	cmp	x28, x13
	b.eq	.LBB1_3
.LBB1_6:
	udiv	x8, x28, x11
	ldr	x9, [sp, #56]
	msub	w14, w8, w11, w28
	udiv	x15, x8, x10
	msub	w8, w15, w10, w8
	udiv	x15, x28, x9
	madd	w8, w10, w15, w8
	madd	w17, w8, w11, w14
	add	x15, x30, w17, sxtw
	mul	x8, x6, x15
	add	x14, x8, x6
	cmp	x14, x5
	csel	x14, x14, x5, lt
	cmp	x8, x14
	b.ge	.LBB1_5
	ldr	x9, [sp, #48]
	madd	x15, x9, x15, x4
.LBB1_8:
	add	x20, x8, #1
	mul	x2, x8, x4
	mul	x21, x20, x4
	cmp	x2, x21
	b.ge	.LBB1_14
	mov	w21, #-1
	.p2align	5, , 16
.LBB1_10:
	tbnz	x2, #63, .LBB1_15
	cmp	x2, x1
	b.ge	.LBB1_15
	ldrb	w22, [x18, x2]
	add	x2, x2, #1
	cmp	x2, x15
	eor	w21, w21, w22
	sbfx	w22, w21, #0, #1
	lsl	w9, w21, #30
	lsl	w19, w21, #29
	lsl	w29, w21, #28
	lsl	w7, w21, #27
	and	w22, w22, w3
	and	w19, w23, w19, asr #31
	and	w29, w24, w29, asr #31
	and	w7, w25, w7, asr #31
	and	w9, w3, w9, asr #31
	eor	w22, w22, w21, lsr #1
	lsl	w21, w21, #26
	eor	w19, w29, w19
	and	w21, w26, w21, asr #31
	eor	w9, w9, w22, lsr #1
	lsl	w22, w22, #26
	eor	w7, w7, w21
	and	w22, w27, w22, asr #31
	lsl	w12, w9, #26
	eor	w7, w19, w7
	and	w12, w3, w12, asr #31
	eor	w9, w7, w9, lsr #6
	eor	w9, w9, w22
	eor	w21, w9, w12
	b.ne	.LBB1_10
	mvn	w2, w21
	add	x15, x15, x4
	cmp	x20, x14
	str	w2, [x0, x8, lsl #2]
	mov	x8, x20
	b.ne	.LBB1_8
	b	.LBB1_5
	.p2align	5, , 16
.LBB1_14:
	add	x15, x15, x4
	cmp	x20, x14
	str	wzr, [x0, x8, lsl #2]
	mov	x8, x20
	b.ne	.LBB1_8
	b	.LBB1_5
	.p2align	5, , 16
.LBB1_15:
	mov	w9, #1
	ldadd	w9, w14, [x16]
	cmn	w14, #1
	b.eq	.LBB1_17
	ldr	w9, [x16, #8]
	cmp	w14, w9
	b.hs	.LBB1_5
	b	.LBB1_18
.LBB1_17:
	add	x9, x16, #4
	mov	w12, #1
	ldset	w12, w9, [x9]
	ldr	w9, [x16, #8]
	cmp	w14, w9
	b.hs	.LBB1_5
.LBB1_18:
	add	x9, x16, #16
	mov	w12, #96
	umaddl	x9, w14, w12, x9
	mov	w12, #514
	movk	w12, #1, lsl #16
	str	w12, [x9]
	mov	w12, #18
	str	w17, [x9, #20]
	stp	x8, x2, [x9, #24]
	str	x1, [x9, #40]
	stp	q0, q0, [x9, #48]
	str	q0, [x9, #80]
	stur	x12, [x9, #4]
	ldr	x12, [sp, #40]
	stp	w14, w12, [x9, #12]
	b	.LBB1_5
.Lfunc_end1:
	.size	crc32_blocks.grid, .Lfunc_end1-crc32_blocks.grid
	.cfi_endproc

	.globl	crc32_blocks.chunk
	.p2align	4
	.type	crc32_blocks.chunk,@function
crc32_blocks.chunk:
.Lfunc_begin2:
	.cfi_startproc
	sub	sp, sp, #96
	str	x30, [sp, #80]
	.cfi_def_cfa_offset 96
	.cfi_offset w30, -16
	ldp	x17, x18, [x0, #120]
	ldp	x8, x9, [x0]
	ldp	x3, x4, [x0, #24]
	ldr	x5, [x0, #40]
	ldp	x7, x10, [x0, #56]
	ldr	w11, [x0, #72]
	ldr	w12, [x0, #80]
	ldr	w13, [x0, #88]
	ldr	w14, [x0, #96]
	ldr	w15, [x0, #104]
	ldr	w16, [x0, #112]
	mul	x0, x17, x1
	str	w16, [sp, #48]
	str	w15, [sp, #40]
	str	w14, [sp, #32]
	str	w13, [sp, #24]
	str	w12, [sp, #16]
	str	w11, [sp, #8]
	str	x10, [sp]
	mov	x1, x9
	add	x17, x0, x17
	cmp	x17, x18
	csel	x17, x17, x18, lo
	stp	x0, x17, [sp, #56]
	mov	x0, x8
	bl	crc32_blocks.grid
	ldr	x30, [sp, #80]
	add	sp, sp, #96
	ret
.Lfunc_end2:
	.size	crc32_blocks.chunk, .Lfunc_end2-crc32_blocks.chunk
	.cfi_endproc

	.section	".note.GNU-stack","",@progbits
