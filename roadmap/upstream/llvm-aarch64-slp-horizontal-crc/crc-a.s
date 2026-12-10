	.file	"<string>"
	.section	.rodata.cst16,"aM",@progbits,16
	.p2align	4, 0x0
.LCPI0_0:
	.word	4
	.word	8
	.word	16
	.word	32
.LCPI0_1:
	.word	124634137
	.word	249268274
	.word	498536548
	.word	997073096
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI0_2:
	.byte	2
	.byte	2
	.byte	1
	.byte	0
	.zero	1
	.zero	1
	.zero	1
	.zero	1
.LCPI0_3:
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
	.loc	1 19 0
	.cfi_sections .debug_frame
	.cfi_startproc
	str	x19, [sp, #-16]!
	.cfi_def_cfa_offset 16
	.cfi_offset w19, -16
.Ltmp0:
	.loc	1 20 13 prologue_end
	cmn	x5, #1
	mov	x12, #-9223372036854775808
	ldrsw	x11, [sp, #56]
	ldr	w2, [sp, #32]
	ldr	w6, [sp, #40]
	ccmp	x1, x12, #0, eq
	ldrsw	x10, [sp, #48]
	ldr	w8, [sp, #24]
	ldrsw	x13, [sp, #104]
	ccmp	x5, #0, #4, ne
	ldr	w16, [sp, #72]
	ldr	w17, [sp, #80]
	ldr	w18, [sp, #96]
	csinc	x14, x5, xzr, ne
	ldr	w9, [sp, #64]
	ldr	w15, [sp, #88]
	sdiv	x12, x1, x14
	.loc	1 21 14
	madd	w2, w11, w6, w2
	madd	w16, w18, w17, w16
	madd	w8, w2, w10, w8
	smull	x10, w10, w11
	madd	w9, w16, w15, w9
	mul	x10, x10, x13
	sbfiz	x15, x8, #8, #32
	add	x15, x15, w9, sxtw
	lsl	x10, x10, #8
	.loc	1 21 5 is_stmt 0
	add	x11, x5, x10
	sub	x11, x11, #1
	.loc	1 20 13 is_stmt 1
	msub	x19, x12, x14, x1
	eor	x14, x19, x14
	cmp	x19, #0
	ccmp	x14, #0, #0, ne
	cset	w14, mi
	.loc	1 21 5
	cmp	x10, #1
	csinc	x10, x10, xzr, hi
	sdiv	x13, x11, x10
	msub	x11, x13, x10, x11
	eor	x10, x11, x10
	cmp	x11, #0
	ccmp	x10, #0, #0, ne
	cset	w10, mi
	sub	x11, x13, x10
	mul	x10, x11, x15
	add	x11, x10, x11
	cmp	x11, x5
	csel	x13, x11, x5, lt
	cmp	x10, x13
	b.ge	.LBB0_9
	.loc	1 0 5 is_stmt 0
	ldr	x11, [sp, #16]
	mov	w15, #33568
	mov	w18, #16784
	sub	x14, x12, x14
	add	x16, x0, x3
	add	x17, x4, x7, lsl #2
	movk	w15, #60856, lsl #16
	movk	w18, #30428, lsl #16
.LBB0_2:
	.loc	1 22 42 is_stmt 1
	add	x0, x10, #1
	.loc	1 22 30 is_stmt 0
	mul	x12, x10, x14
	.loc	1 22 41
	mul	x2, x0, x14
	.file	2 "/home/pedro/tiles-a/src/krn/hashlib" "/home/pedro/tiles-a/src/krn/hashlib/bytewise.py"
	.loc	2 28 5 is_stmt 1
	cmp	x12, x2
	b.ge	.LBB0_8
	.loc	2 0 5 is_stmt 0
	mov	w3, #-1
	mov	x2, x14
	.p2align	5, , 16
.LBB0_4:
	.loc	2 29 25 is_stmt 1
	tbnz	x12, #63, .LBB0_10
	cmp	x12, x1
	b.ge	.LBB0_10
	ldrb	w4, [x16, x12]
	.loc	2 32 9
	add	x12, x12, #1
	.loc	2 28 11
	subs	x2, x2, #1
	.loc	2 29 17
	eor	w3, w3, w4
	.loc	2 31 56
	sbfx	w4, w3, #0, #1
	.loc	2 31 37 is_stmt 0
	lsl	w5, w3, #30
	dup	v0.4s, w3
	and	w4, w4, w15
	and	w5, w15, w5, asr #31
	.loc	2 31 21
	eor	w4, w4, w3, lsr #1
	movz	x3, #:abs_g0_nc:.LCPI0_0
	movk	x3, #:abs_g1_nc:.LCPI0_0
	eor	w5, w5, w4, lsr #1
	movk	x3, #:abs_g2_nc:.LCPI0_0
	movk	x3, #:abs_g3:.LCPI0_0
	.loc	2 31 37
	ldr	q1, [x3]
	movz	x3, #:abs_g0_nc:.LCPI0_1
	movk	x3, #:abs_g1_nc:.LCPI0_1
	movk	x3, #:abs_g2_nc:.LCPI0_1
	movk	x3, #:abs_g3:.LCPI0_1
	and	v0.16b, v0.16b, v1.16b
	ldr	q1, [x3]
	lsl	w3, w4, #26
	lsl	w4, w5, #26
	and	w3, w18, w3, asr #31
	and	w4, w15, w4, asr #31
	cmeq	v0.4s, v0.4s, #0
	.loc	2 31 21
	eor	w4, w4, w5, lsr #6
	.loc	2 31 37
	bic	v0.16b, v1.16b, v0.16b
	.loc	2 31 21
	ext	v1.16b, v0.16b, v0.16b, #8
	eor	v0.8b, v0.8b, v1.8b
	fmov	x6, d0
	lsr	x7, x6, #32
	eor	w3, w6, w3
	eor	w3, w3, w7
	eor	w3, w3, w4
	.loc	2 28 5 is_stmt 1
	b.ne	.LBB0_4
	.loc	2 33 12
	mvn	w12, w3
	.loc	1 21 5
	cmp	x0, x13
	.loc	1 22 9
	str	w12, [x17, x10, lsl #2]
	mov	x10, x0
	.loc	1 21 5
	b.ne	.LBB0_2
	b	.LBB0_9
	.loc	1 0 5 is_stmt 0
.Ltmp1:
	.p2align	5, , 16
.LBB0_8:
	.loc	1 21 5 is_stmt 1
	cmp	x0, x13
	.loc	1 22 9
	str	wzr, [x17, x10, lsl #2]
	mov	x10, x0
	.loc	1 21 5
	b.ne	.LBB0_2
.LBB0_9:
	.loc	1 19 1 epilogue_begin
	ldr	x19, [sp], #16
	ret
.LBB0_10:
	.loc	1 0 1 is_stmt 0
	mov	w14, #1
	.loc	1 19 1 is_stmt 1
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
	movz	x15, #:abs_g0_nc:.LCPI0_2
	.loc	1 19 1
	mov	w14, #96
	movk	x15, #:abs_g1_nc:.LCPI0_2
	umaddl	x11, w13, w14, x11
	movz	x14, #:abs_g0_nc:.LCPI0_3
	movk	x15, #:abs_g2_nc:.LCPI0_2
	movk	x14, #:abs_g1_nc:.LCPI0_3
	movk	x15, #:abs_g3:.LCPI0_2
	movk	x14, #:abs_g2_nc:.LCPI0_3
	ldr	d0, [x15]
	movk	x14, #:abs_g3:.LCPI0_3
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
	.loc	1 19 1 epilogue_begin
	ldr	x19, [sp], #16
	ret
.Ltmp2:
.Lfunc_end0:
	.size	crc32_blocks.thread, .Lfunc_end0-crc32_blocks.thread
	.cfi_endproc

	.section	.rodata.cst16,"aM",@progbits,16
	.p2align	4, 0x0
.LCPI1_0:
	.word	8
	.word	4
	.word	16
	.word	32
.LCPI1_1:
	.word	249268274
	.word	124634137
	.word	498536548
	.word	997073096
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI1_2:
	.byte	2
	.byte	2
	.byte	1
	.byte	0
	.zero	1
	.zero	1
	.zero	1
	.zero	1
.LCPI1_3:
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
	sub	sp, sp, #128
	stp	x29, x30, [sp, #32]
	stp	x28, x27, [sp, #48]
	stp	x26, x25, [sp, #64]
	stp	x24, x23, [sp, #80]
	stp	x22, x21, [sp, #96]
	stp	x20, x19, [sp, #112]
	.cfi_def_cfa_offset 128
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
	ldr	w10, [sp, #168]
	ldr	w11, [sp, #160]
	ldr	w13, [sp, #176]
	umull	x12, w10, w11
	ldp	x9, x8, [sp, #184]
	cmp	x9, x8
	str	x8, [sp, #24]
	mul	x13, x12, x13
	ccmp	x13, #0, #4, lo
	b.ne	.LBB1_2
.LBB1_1:
	ldp	x20, x19, [sp, #112]
	ldp	x22, x21, [sp, #96]
	ldp	x24, x23, [sp, #80]
	ldp	x26, x25, [sp, #64]
	ldp	x28, x27, [sp, #48]
	ldp	x29, x30, [sp, #32]
	add	sp, sp, #128
	ret
.LBB1_2:
	ldr	w8, [sp, #144]
	ldr	w14, [sp, #136]
	ldr	w17, [sp, #152]
	add	x18, x0, x3
	add	x0, x4, x7, lsl #2
	mov	w3, #33568
	mov	w21, #16784
	mov	w20, #96
	movi	v0.2d, #0000000000000000
	movk	w3, #60856, lsl #16
	ldr	x16, [sp, #128]
	movk	w21, #30428, lsl #16
	smull	x4, w14, w8
	sxtw	x17, w17
	umull	x15, w8, w14
	str	x8, [sp, #16]
	mul	x17, x4, x17
	mov	x4, #-9223372036854775808
	lsl	x17, x17, #8
	stp	x15, x14, [sp]
	cmp	x17, #1
	csinc	x6, x17, xzr, hi
	cmn	x5, #1
	add	x17, x5, x17
	ccmp	x1, x4, #0, eq
	sub	x17, x17, #1
	ccmp	x5, #0, #4, ne
	csinc	x4, x5, xzr, ne
	sdiv	x7, x1, x4
	msub	x19, x7, x4, x1
	eor	x4, x19, x4
	cmp	x19, #0
	mov	w19, #1
	ccmp	x4, #0, #0, ne
	cset	w4, mi
	sub	x4, x7, x4
	sdiv	x7, x17, x6
	msub	x17, x7, x6, x17
	eor	x6, x17, x6
	cmp	x17, #0
	ccmp	x6, #0, #0, ne
	cset	w17, mi
	sub	x6, x7, x17
	mul	x7, x6, x4
	b	.LBB1_4
	.p2align	5, , 16
.LBB1_3:
	ldr	x8, [sp, #24]
	add	x9, x9, #1
	cmp	x9, x8
	b.eq	.LBB1_1
.LBB1_4:
	ldp	x14, x8, [sp, #8]
	ldr	x15, [sp]
	mov	x22, xzr
	udiv	x17, x9, x14
	msub	w23, w17, w14, w9
	udiv	x24, x17, x8
	msub	w17, w24, w8, w17
	udiv	x24, x9, x15
	madd	w17, w8, w24, w17
	madd	w23, w17, w14, w23
	sbfiz	x24, x23, #8, #32
	b	.LBB1_6
	.p2align	5, , 16
.LBB1_5:
	add	x22, x22, #1
	cmp	x22, x13
	b.eq	.LBB1_3
.LBB1_6:
	udiv	x17, x22, x11
	msub	w25, w17, w11, w22
	udiv	x26, x17, x10
	msub	w17, w26, w10, w17
	udiv	x26, x22, x12
	madd	w17, w10, w26, w17
	madd	w25, w17, w11, w25
	add	x17, x24, w25, sxtw
	mul	x26, x6, x17
	add	x27, x26, x6
	cmp	x27, x5
	csel	x28, x27, x5, lt
	cmp	x26, x28
	b.ge	.LBB1_5
	madd	x29, x7, x17, x4
.LBB1_8:
	add	x30, x26, #1
	mul	x27, x26, x4
	mul	x17, x30, x4
	cmp	x27, x17
	b.ge	.LBB1_14
	mov	w17, #-1
	.p2align	5, , 16
.LBB1_10:
	tbnz	x27, #63, .LBB1_15
	cmp	x27, x1
	b.ge	.LBB1_15
	ldrb	w8, [x18, x27]
	add	x27, x27, #1
	cmp	x27, x29
	eor	w8, w17, w8
	sbfx	w17, w8, #0, #1
	lsl	w14, w8, #30
	dup	v1.4s, w8
	and	w17, w17, w3
	and	w14, w3, w14, asr #31
	eor	w17, w17, w8, lsr #1
	movz	x8, #:abs_g0_nc:.LCPI1_0
	movk	x8, #:abs_g1_nc:.LCPI1_0
	eor	w14, w14, w17, lsr #1
	movk	x8, #:abs_g2_nc:.LCPI1_0
	movk	x8, #:abs_g3:.LCPI1_0
	ldr	q2, [x8]
	movz	x8, #:abs_g0_nc:.LCPI1_1
	movk	x8, #:abs_g1_nc:.LCPI1_1
	movk	x8, #:abs_g2_nc:.LCPI1_1
	movk	x8, #:abs_g3:.LCPI1_1
	and	v1.16b, v1.16b, v2.16b
	ldr	q2, [x8]
	lsl	w8, w17, #26
	lsl	w17, w14, #26
	and	w8, w21, w8, asr #31
	and	w17, w3, w17, asr #31
	cmeq	v1.4s, v1.4s, #0
	eor	w14, w17, w14, lsr #6
	bic	v1.16b, v2.16b, v1.16b
	ext	v2.16b, v1.16b, v1.16b, #8
	eor	v1.8b, v1.8b, v2.8b
	fmov	x15, d1
	lsr	x2, x15, #32
	eor	w8, w15, w8
	eor	w8, w8, w2
	eor	w17, w8, w14
	b.ne	.LBB1_10
	mvn	w17, w17
	add	x29, x29, x4
	cmp	x30, x28
	str	w17, [x0, x26, lsl #2]
	mov	x26, x30
	b.ne	.LBB1_8
	b	.LBB1_5
	.p2align	5, , 16
.LBB1_14:
	add	x29, x29, x4
	cmp	x30, x28
	str	wzr, [x0, x26, lsl #2]
	mov	x26, x30
	b.ne	.LBB1_8
	b	.LBB1_5
	.p2align	5, , 16
.LBB1_15:
	ldadd	w19, w28, [x16]
	cmn	w28, #1
	b.eq	.LBB1_17
	ldr	w8, [x16, #8]
	cmp	w28, w8
	b.hs	.LBB1_5
	b	.LBB1_18
.LBB1_17:
	add	x8, x16, #4
	ldset	w19, w8, [x8]
	ldr	w8, [x16, #8]
	cmp	w28, w8
	b.hs	.LBB1_5
.LBB1_18:
	movz	x8, #:abs_g0_nc:.LCPI1_2
	movz	x14, #:abs_g0_nc:.LCPI1_3
	add	x15, x16, #16
	movk	x8, #:abs_g1_nc:.LCPI1_2
	movk	x14, #:abs_g1_nc:.LCPI1_3
	umaddl	x15, w28, w20, x15
	movk	x8, #:abs_g2_nc:.LCPI1_2
	movk	x14, #:abs_g2_nc:.LCPI1_3
	movk	x8, #:abs_g3:.LCPI1_2
	movk	x14, #:abs_g3:.LCPI1_3
	stp	w28, w23, [x15, #12]
	str	w25, [x15, #20]
	stp	x26, x27, [x15, #24]
	str	x1, [x15, #40]
	str	q0, [x15, #80]
	stp	q0, q0, [x15, #48]
	ldr	d1, [x8]
	str	s1, [x15]
	ldr	d1, [x14]
	stur	d1, [x15, #4]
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
