	.file	"<string>"
	.section	.rodata.cst16,"aM",@progbits,16
	.p2align	4, 0x0
.LCPI0_0:
	.word	8
	.word	16
	.word	32
	.word	4
.LCPI0_1:
	.word	997073096
	.word	1994146192
	.word	3988292384
	.word	498536548
	.text
	.globl	crc32
	.p2align	4
	.type	crc32,@function
crc32:
	cbz	x1, .LBB0_4
	movz	x10, #:abs_g0_nc:.LCPI0_0
	mov	w8, #50201
	mov	w9, #34866
	mov	w11, #33568
	mov	w12, #-1
	movk	x10, #:abs_g1_nc:.LCPI0_0
	movk	w8, #1901, lsl #16
	movk	w9, #3803, lsl #16
	movk	w11, #60856, lsl #16
	movk	x10, #:abs_g2_nc:.LCPI0_0
	movk	x10, #:abs_g3:.LCPI0_0
	ldr	q0, [x10]
	movz	x10, #:abs_g0_nc:.LCPI0_1
	movk	x10, #:abs_g1_nc:.LCPI0_1
	movk	x10, #:abs_g2_nc:.LCPI0_1
	movk	x10, #:abs_g3:.LCPI0_1
	ldr	q1, [x10]
	mov	w10, #16784
	movk	w10, #30428, lsl #16
	.p2align	5, , 16
.LBB0_2:
	ldrb	w13, [x0], #1
	subs	x1, x1, #1
	eor	w12, w12, w13
	dup	v2.4s, w12
	lsl	w14, w12, #30
	sbfx	w13, w12, #0, #1
	and	w14, w9, w14, asr #31
	and	w13, w13, w8
	eor	w14, w14, w12, lsr #6
	and	v2.16b, v2.16b, v0.16b
	eor	w13, w14, w13
	cmeq	v2.4s, v2.4s, #0
	bic	v2.16b, v1.16b, v2.16b
	ext	v3.16b, v2.16b, v2.16b, #8
	eor	v2.8b, v2.8b, v3.8b
	fmov	x12, d2
	lsr	x15, x12, #32
	eor	w12, w12, w13
	sbfx	w13, w13, #0, #1
	eor	w12, w12, w15
	and	w13, w13, w10
	eor	w12, w13, w12, lsr #2
	lsl	w13, w14, #30
	and	w13, w11, w13, asr #31
	eor	w12, w12, w13
	b.ne	.LBB0_2
	mvn	w0, w12
	ret
.LBB0_4:
	mov	w0, wzr
	ret
.Lfunc_end0:
	.size	crc32, .Lfunc_end0-crc32

	.section	".note.GNU-stack","",@progbits
