target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64v1.5-unknown-unknown"
@shared.slots_i32 = internal addrspace(3) global [16 x i32] undef, align 16
@shared.slots_f32 = internal addrspace(3) global [16 x float] undef, align 16
declare i64 @llvm.spv.thread.id.in.group.i64(i32)
declare i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32)
declare i64 @llvm.spv.group.id.i64(i32)
declare i32 @_Z40__spirv_BuiltInSubgroupLocalInvocationIdv()
declare i32 @_Z30__spirv_GroupNonUniformShuffleijj(i32, i32, i32)
declare void @_Z22__spirv_ControlBarrieriii(i32, i32, i32) convergent nounwind

define spir_kernel void @mean_halves(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_s0, i64 %x_s1, i64 %x_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_n1, i64 %out_s0, i64 %out_s1, i64 %out_off) !intel_reqd_sub_group_size !{i32 16} {
krn.entry:
  %local.105.local = getelementptr i8, ptr null, i64 0
  br label %for.head.26
for.head.26:
  %t.31 = add i1 0, 0
  br i1 %t.31, label %for.body.27, label %for.end.28
for.body.27:
  br label %for.head.35
for.head.35:
  %t.41 = add i1 0, 0
  br i1 %t.41, label %for.body.36, label %for.end.37
for.body.36:
  br label %for.head.35
for.end.37:
  %t.161 = add i1 0, 0
  br i1 %t.161, label %if.then.162, label %if.else.163
if.then.162:
  br label %if.end.164
if.else.163:
  br label %if.end.164
if.end.164:
  br label %for.head.169
for.head.169:
  %t.175 = add i1 0, 0
  br i1 %t.175, label %for.body.170, label %for.end.171
for.body.170:
  br label %for.head.169
for.end.171:
  br label %for.head.26
for.end.28:
  br label %for.head.197
for.head.197:
  %t.202 = add i1 0, 0
  br i1 %t.202, label %for.body.198, label %for.end.199
for.body.198:
  br label %for.head.206
for.head.206:
  %t.211 = add i1 0, 0
  br i1 %t.211, label %for.body.207, label %for.end.208
for.body.207:
  %t.224 = add i1 0, 0
  %t.228 = add i1 0, 0
  %t.231 = and i1 %t.224, %t.228
  br i1 %t.231, label %if.then.232, label %if.else.233
if.then.232:
  br label %if.end.234
if.else.233:
  br label %if.end.234
if.end.234:
  br label %for.head.206
for.end.208:
  %t.243 = fadd float 0.0, 0.0
  %t.245 = fadd float 0.0, 0.0
  %t.246 = fadd float %t.243, %t.245
  %t.262 = fadd float 0.0, 0.0
  %t.263 = fadd float %t.246, %t.262
  %t.279 = fadd float 0.0, 0.0
  %t.280 = fadd float %t.263, %t.279
  %t.296 = fadd float 0.0, 0.0
  %t.297 = fadd float %t.280, %t.296
  %t.313 = fadd float 0.0, 0.0
  %t.314 = fadd float %t.297, %t.313
  %t.316 = add i32 0, 0
  %t.318 = add i32 0, 0
  %t.320 = add i32 0, 0
  %t.322 = add i32 0, 0
  %t.323 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 1)
  %t.324 = trunc i64 %t.323 to i32
  %t.325 = mul i32 %t.318, %t.322
  %t.326 = mul i32 %t.320, %t.322
  %t.327 = mul i32 %t.326, %t.324
  %t.328 = add i32 %t.316, %t.325
  %t.329 = add i32 %t.328, %t.327
  %t.330 = udiv i32 %t.329, 16
  %t.331 = call i64 @llvm.spv.thread.id.in.group.i64(i32 0)
  %t.332 = trunc i64 %t.331 to i32
  %t.334 = add i32 0, 0
  %t.336 = add i32 0, 0
  %t.338 = add i32 0, 0
  %t.340 = add i32 0, 0
  %t.341 = mul i32 %t.334, %t.338
  %t.342 = mul i32 %t.336, %t.338
  %t.343 = mul i32 %t.342, %t.340
  %t.344 = add i32 %t.332, %t.341
  %t.345 = add i32 %t.344, %t.343
  %t.346 = urem i32 %t.345, 16
  %t.347 = icmp eq i32 %t.346, 0
  br i1 %t.347, label %if.then.348, label %if.else.349
if.then.348:
  %t.351 = sext i32 %t.330 to i64
  %t.352 = getelementptr float, ptr addrspace(3) @shared.slots_f32, i64 %t.351
  store float %t.314, ptr addrspace(3) %t.352, align 4
  br label %if.end.350
if.else.349:
  br label %if.end.350
if.end.350:
  call void @_Z22__spirv_ControlBarrieriii(i32 2, i32 2, i32 776)
  br label %for.head.355
for.head.355:
  %t.359 = phi i64 [ 1, %if.end.350 ], [ %t.367, %for.body.356 ]
  %t.360 = fadd float 0.0, 0.0
  %t.361 = add i1 0, 0
  br i1 %t.361, label %for.body.356, label %for.end.357
for.body.356:
  %t.367 = add i64 %t.359, 1
  br label %for.head.355
for.end.357:
  %t.368 = add i64 0, 0
  %t.369 = getelementptr float, ptr %local.105.local, i64 %t.368
  store float %t.360, ptr %t.369, align 4
  br label %for.head.197
for.end.199:
  br label %for.head.383
for.head.383:
  %t.388 = add i1 0, 0
  br i1 %t.388, label %for.body.384, label %for.end.385
for.body.384:
  %t.400 = add i1 0, 0
  %t.407 = add i1 0, 0
  %t.410 = and i1 %t.400, %t.407
  %t.414 = add i1 0, 0
  %t.418 = add i1 0, 0
  %t.421 = add i1 0, 0
  %t.422 = and i1 %t.421, %t.410
  %t.423 = and i1 %t.422, %t.414
  %t.424 = and i1 %t.423, %t.418
  br i1 %t.424, label %if.then.425, label %if.else.426
if.then.425:
  br label %if.end.427
if.else.426:
  br label %if.end.427
if.end.427:
  br label %for.head.383
for.end.385:
  ret void
}
