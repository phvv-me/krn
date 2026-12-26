; A bitwise CRC-32 (zlib's), one byte a step and eight shifts a byte, with no table.
define i32 @crc32(ptr %data, i64 %n) {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %exit, label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %crc = phi i32 [ -1, %entry ], [ %c8, %loop ]
  %at = getelementptr inbounds i8, ptr %data, i64 %i
  %byte = load i8, ptr %at
  %wide = zext i8 %byte to i32
  %c0 = xor i32 %crc, %wide
  %b1 = and i32 %c0, 1
  %m1 = sub i32 0, %b1
  %p1 = and i32 %m1, -306674912
  %s1 = lshr i32 %c0, 1
  %c1 = xor i32 %s1, %p1
  %b2 = and i32 %c1, 1
  %m2 = sub i32 0, %b2
  %p2 = and i32 %m2, -306674912
  %s2 = lshr i32 %c1, 1
  %c2 = xor i32 %s2, %p2
  %b3 = and i32 %c2, 1
  %m3 = sub i32 0, %b3
  %p3 = and i32 %m3, -306674912
  %s3 = lshr i32 %c2, 1
  %c3 = xor i32 %s3, %p3
  %b4 = and i32 %c3, 1
  %m4 = sub i32 0, %b4
  %p4 = and i32 %m4, -306674912
  %s4 = lshr i32 %c3, 1
  %c4 = xor i32 %s4, %p4
  %b5 = and i32 %c4, 1
  %m5 = sub i32 0, %b5
  %p5 = and i32 %m5, -306674912
  %s5 = lshr i32 %c4, 1
  %c5 = xor i32 %s5, %p5
  %b6 = and i32 %c5, 1
  %m6 = sub i32 0, %b6
  %p6 = and i32 %m6, -306674912
  %s6 = lshr i32 %c5, 1
  %c6 = xor i32 %s6, %p6
  %b7 = and i32 %c6, 1
  %m7 = sub i32 0, %b7
  %p7 = and i32 %m7, -306674912
  %s7 = lshr i32 %c6, 1
  %c7 = xor i32 %s7, %p7
  %b8 = and i32 %c7, 1
  %m8 = sub i32 0, %b8
  %p8 = and i32 %m8, -306674912
  %s8 = lshr i32 %c7, 1
  %c8 = xor i32 %s8, %p8
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  %last = phi i32 [ -1, %entry ], [ %c8, %loop ]
  %result = xor i32 %last, -1
  ret i32 %result
}
