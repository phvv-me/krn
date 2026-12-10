	.file	"<string>"
	.text
	.globl	crc32
	.p2align	4
	.type	crc32,@function
crc32:
	cbz	x1, .LBB0_4
	mov	w8, #33568
	mov	w9, #16784
	mov	w10, #50201
	mov	w11, #34866
	mov	w12, #4196
	mov	w13, #8392
	mov	w14, #-1
	movk	w8, #60856, lsl #16
	movk	w9, #30428, lsl #16
	movk	w10, #1901, lsl #16
	movk	w11, #3803, lsl #16
	movk	w12, #7607, lsl #16
	movk	w13, #15214, lsl #16
	.p2align	5, , 16
.LBB0_2:
	ldrb	w15, [x0], #1
	subs	x1, x1, #1
	eor	w14, w14, w15
	lsl	w16, w14, #30
	sbfx	w15, w14, #0, #1
	lsl	w18, w14, #28
	lsl	w2, w14, #27
	lsl	w17, w14, #29
	and	w16, w11, w16, asr #31
	and	w15, w15, w10
	and	w18, w13, w18, asr #31
	and	w2, w9, w2, asr #31
	and	w17, w12, w17, asr #31
	eor	w16, w16, w14, lsr #6
	lsl	w14, w14, #26
	eor	w18, w18, w2
	eor	w15, w16, w15
	and	w14, w8, w14, asr #31
	eor	w17, w15, w17
	eor	w14, w18, w14
	sbfx	w15, w15, #0, #1
	eor	w14, w14, w17
	and	w15, w15, w9
	eor	w14, w15, w14, lsr #2
	lsl	w15, w16, #30
	and	w15, w8, w15, asr #31
	eor	w14, w14, w15
	b.ne	.LBB0_2
	mvn	w0, w14
	ret
.LBB0_4:
	mov	w0, wzr
	ret
.Lfunc_end0:
	.size	crc32, .Lfunc_end0-crc32

	.section	".note.GNU-stack","",@progbits
