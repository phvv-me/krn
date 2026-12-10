	.file	"<string>"
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI0_0:
	.byte	2
	.byte	2
	.byte	1
	.byte	0
	.zero	1
	.zero	1
	.zero	1
	.zero	1
.LCPI0_1:
	.hword	18
	.hword	0
	.hword	0
	.hword	0
	.text
	.globl	crc32_blocks.thread
	.p2align	4
	.type	crc32_blocks.thread,@function
crc32_blocks.thread:
.Lfunc_begin0:
	.file	1 "/home/pedro/tiles-products" "/home/pedro/tiles-products/crc_keep.py"
	.loc	1 21 0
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
	.loc	1 22 13 prologue_end
	cmn	x5, #1
	mov	x11, #-9223372036854775808
	ldrsw	x13, [sp, #88]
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
	csinc	x12, x5, xzr, ne
	ldr	w9, [sp, #96]
	ldr	w15, [sp, #120]
	sdiv	x11, x1, x12
	.loc	1 23 14
	madd	w2, w13, w6, w2
	madd	w16, w18, w17, w16
	madd	w8, w2, w10, w8
	smull	x10, w10, w13
	madd	w9, w16, w15, w9
	mul	x10, x10, x14
	sbfiz	x15, x8, #8, #32
	add	x15, x15, w9, sxtw
	lsl	x10, x10, #8
	.loc	1 23 5 is_stmt 0
	add	x13, x5, x10
	sub	x13, x13, #1
	.loc	1 22 13 is_stmt 1
	msub	x19, x11, x12, x1
	eor	x12, x19, x12
	cmp	x19, #0
	ccmp	x12, #0, #0, ne
	cset	w12, mi
	.loc	1 23 5
	cmp	x10, #1
	csinc	x10, x10, xzr, hi
	sdiv	x14, x13, x10
	msub	x13, x14, x10, x13
	eor	x10, x13, x10
	cmp	x13, #0
	ccmp	x10, #0, #0, ne
	cset	w10, mi
	sub	x13, x14, x10
	mul	x10, x13, x15
	add	x13, x10, x13
	cmp	x13, x5
	csel	x13, x13, x5, lt
	cmp	x10, x13
	b.ge	.LBB0_9
	.loc	1 0 5 is_stmt 0
	sub	x14, x11, x12
	ldr	x11, [sp, #48]
	mov	w15, #33568
	add	x16, x0, x3
	add	x17, x4, x7, lsl #2
	mov	w18, #50201
	mov	w0, #34866
	mov	w2, #4196
	mov	w3, #8392
	mov	w4, #16784
	movk	w15, #60856, lsl #16
	movk	w18, #1901, lsl #16
	movk	w0, #3803, lsl #16
	movk	w2, #7607, lsl #16
	movk	w3, #15214, lsl #16
	movk	w4, #30428, lsl #16
.LBB0_2:
	.loc	1 24 42 is_stmt 1
	add	x5, x10, #1
	.loc	1 24 30 is_stmt 0
	mul	x12, x10, x14
	.loc	1 24 41
	mul	x6, x5, x14
	.file	2 "/home/pedro/tiles-a/src/krn/hashlib" "/home/pedro/tiles-a/src/krn/hashlib/bytewise.py"
	.loc	2 28 5 is_stmt 1
	cmp	x12, x6
	b.ge	.LBB0_8
	.loc	2 0 5 is_stmt 0
	mov	w7, #-1
	mov	x6, x14
	.p2align	5, , 16
.LBB0_4:
	.loc	2 29 25 is_stmt 1
	tbnz	x12, #63, .LBB0_10
	cmp	x12, x1
	b.ge	.LBB0_10
	ldrb	w19, [x16, x12]
	.loc	2 32 9
	add	x12, x12, #1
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
	and	w19, w19, w15
	and	w20, w15, w20, asr #31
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
	and	w19, w15, w19, asr #31
	.loc	2 31 21
	eor	w7, w19, w7
	.loc	2 28 5 is_stmt 1
	b.ne	.LBB0_4
	.loc	2 33 12
	mvn	w12, w7
	.loc	1 23 5
	cmp	x5, x13
	.loc	1 24 9
	str	w12, [x17, x10, lsl #2]
	mov	x10, x5
	.loc	1 23 5
	b.ne	.LBB0_2
	b	.LBB0_9
	.loc	1 0 5 is_stmt 0
.Ltmp1:
	.p2align	5, , 16
.LBB0_8:
	.loc	1 23 5 is_stmt 1
	cmp	x5, x13
	.loc	1 24 9
	str	wzr, [x17, x10, lsl #2]
	mov	x10, x5
	.loc	1 23 5
	b.ne	.LBB0_2
.LBB0_9:
	.loc	1 21 1 epilogue_begin
	ldp	x20, x19, [sp, #32]
	ldp	x22, x21, [sp, #16]
	ldr	x23, [sp], #48
	ret
.LBB0_10:
	.loc	1 0 1 is_stmt 0
	mov	w14, #1
	.loc	1 21 1 is_stmt 1
	ldadd	w14, w13, [x11]
	cmn	w13, #1
	b.eq	.LBB0_12
	ldr	w14, [x11, #8]
	cmp	w13, w14
	b.hs	.LBB0_9
	b	.LBB0_13
.LBB0_12:
	add	x15, x11, #4
	ldset	w14, w14, [x15]
	ldr	w14, [x11, #8]
	cmp	w13, w14
	b.hs	.LBB0_9
.LBB0_13:
	.loc	1 0 1 is_stmt 0
	movz	x15, #:abs_g0_nc:.LCPI0_0
	.loc	1 21 1
	mov	w14, #96
	movk	x15, #:abs_g1_nc:.LCPI0_0
	umaddl	x11, w13, w14, x11
	movz	x14, #:abs_g0_nc:.LCPI0_1
	movk	x15, #:abs_g2_nc:.LCPI0_0
	movk	x14, #:abs_g1_nc:.LCPI0_1
	movk	x15, #:abs_g3:.LCPI0_0
	movk	x14, #:abs_g2_nc:.LCPI0_1
	ldr	d0, [x15]
	movk	x14, #:abs_g3:.LCPI0_1
	stp	w13, w8, [x11, #28]
	str	w9, [x11, #36]
	stp	x10, x12, [x11, #40]
	str	x1, [x11, #56]
	str	s0, [x11, #16]
	ldr	d0, [x14]
	stur	d0, [x11, #20]
	movi	v0.2d, #0000000000000000
	stp	q0, q0, [x11, #64]
	str	q0, [x11, #96]
	.loc	1 21 1 epilogue_begin
	ldp	x20, x19, [sp, #32]
	ldp	x22, x21, [sp, #16]
	ldr	x23, [sp], #48
	ret
.Ltmp2:
.Lfunc_end0:
	.size	crc32_blocks.thread, .Lfunc_end0-crc32_blocks.thread
	.cfi_endproc

	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI1_0:
	.byte	2
	.byte	2
	.byte	1
	.byte	0
	.zero	1
	.zero	1
	.zero	1
	.zero	1
.LCPI1_1:
	.hword	18
	.hword	0
	.hword	0
	.hword	0
	.text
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
	mov	w21, #50201
	mov	w22, #34866
	mov	w23, #4196
	ldr	x16, [sp, #160]
	mov	w24, #8392
	mov	w25, #16784
	movk	w3, #60856, lsl #16
	movk	w21, #1901, lsl #16
	movk	w22, #3803, lsl #16
	movk	w23, #7607, lsl #16
	movk	w24, #15214, lsl #16
	movk	w25, #30428, lsl #16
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
	mov	x26, xzr
	udiv	x8, x12, x17
	msub	w14, w8, w17, w12
	udiv	x15, x8, x9
	msub	w8, w15, w9, w8
	ldr	x15, [sp]
	udiv	x15, x12, x15
	madd	w8, w9, w15, w8
	madd	w8, w8, w17, w14
	sbfiz	x28, x8, #8, #32
	stp	x12, x8, [sp, #32]
	b	.LBB1_6
	.p2align	5, , 16
.LBB1_5:
	add	x26, x26, #1
	cmp	x26, x13
	b.eq	.LBB1_3
.LBB1_6:
	udiv	x8, x26, x11
	ldr	x9, [sp, #56]
	msub	w14, w8, w11, w26
	udiv	x15, x8, x10
	msub	w8, w15, w10, w8
	udiv	x15, x26, x9
	madd	w8, w10, w15, w8
	madd	w29, w8, w11, w14
	add	x14, x28, w29, sxtw
	mul	x30, x6, x14
	add	x8, x30, x6
	cmp	x8, x5
	csel	x8, x8, x5, lt
	cmp	x30, x8
	b.ge	.LBB1_5
	ldr	x9, [sp, #48]
	madd	x14, x9, x14, x4
.LBB1_8:
	add	x15, x30, #1
	mul	x17, x30, x4
	mul	x2, x15, x4
	cmp	x17, x2
	b.ge	.LBB1_14
	mov	w2, #-1
	.p2align	5, , 16
.LBB1_10:
	tbnz	x17, #63, .LBB1_15
	cmp	x17, x1
	b.ge	.LBB1_15
	ldrb	w20, [x18, x17]
	add	x17, x17, #1
	cmp	x17, x14
	eor	w2, w2, w20
	sbfx	w20, w2, #0, #1
	lsl	w9, w2, #30
	lsl	w19, w2, #29
	lsl	w27, w2, #28
	lsl	w7, w2, #27
	and	w20, w20, w3
	and	w19, w21, w19, asr #31
	and	w27, w22, w27, asr #31
	and	w7, w23, w7, asr #31
	and	w9, w3, w9, asr #31
	eor	w20, w20, w2, lsr #1
	lsl	w2, w2, #26
	eor	w19, w27, w19
	and	w2, w24, w2, asr #31
	eor	w9, w9, w20, lsr #1
	lsl	w20, w20, #26
	eor	w2, w7, w2
	and	w20, w25, w20, asr #31
	lsl	w12, w9, #26
	eor	w2, w19, w2
	and	w12, w3, w12, asr #31
	eor	w9, w2, w9, lsr #6
	eor	w9, w9, w20
	eor	w2, w9, w12
	b.ne	.LBB1_10
	mvn	w17, w2
	add	x14, x14, x4
	cmp	x15, x8
	str	w17, [x0, x30, lsl #2]
	mov	x30, x15
	b.ne	.LBB1_8
	b	.LBB1_5
	.p2align	5, , 16
.LBB1_14:
	add	x14, x14, x4
	cmp	x15, x8
	str	wzr, [x0, x30, lsl #2]
	mov	x30, x15
	b.ne	.LBB1_8
	b	.LBB1_5
	.p2align	5, , 16
.LBB1_15:
	mov	w8, #1
	ldadd	w8, w8, [x16]
	cmn	w8, #1
	b.eq	.LBB1_17
	ldr	w9, [x16, #8]
	cmp	w8, w9
	b.hs	.LBB1_5
	b	.LBB1_18
.LBB1_17:
	add	x9, x16, #4
	mov	w12, #1
	ldset	w12, w9, [x9]
	ldr	w9, [x16, #8]
	cmp	w8, w9
	b.hs	.LBB1_5
.LBB1_18:
	movz	x9, #:abs_g0_nc:.LCPI1_0
	movz	x12, #:abs_g0_nc:.LCPI1_1
	add	x14, x16, #16
	mov	w15, #96
	movk	x9, #:abs_g1_nc:.LCPI1_0
	movk	x12, #:abs_g1_nc:.LCPI1_1
	umaddl	x14, w8, w15, x14
	movk	x9, #:abs_g2_nc:.LCPI1_0
	movk	x12, #:abs_g2_nc:.LCPI1_1
	movk	x9, #:abs_g3:.LCPI1_0
	movk	x12, #:abs_g3:.LCPI1_1
	str	w8, [x14, #12]
	ldr	x8, [sp, #40]
	stp	x30, x17, [x14, #24]
	str	x1, [x14, #40]
	str	q0, [x14, #80]
	stp	q0, q0, [x14, #48]
	ldr	d1, [x9]
	stp	w8, w29, [x14, #16]
	str	s1, [x14]
	ldr	d1, [x12]
	stur	d1, [x14, #4]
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
