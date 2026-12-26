target triple = "aarch64-unknown-linux-gnu"

define void @sum_pairs(ptr addrspace(1) %src, ptr addrspace(1) %dst) #0 {
  %wide = load <vscale x 8 x i32>, ptr addrspace(1) %src, align 4
  %pair = call { <vscale x 4 x i32>, <vscale x 4 x i32> } @llvm.vector.deinterleave2.nxv8i32(<vscale x 8 x i32> %wide)
  %even = extractvalue { <vscale x 4 x i32>, <vscale x 4 x i32> } %pair, 0
  %odd = extractvalue { <vscale x 4 x i32>, <vscale x 4 x i32> } %pair, 1
  %sum = add <vscale x 4 x i32> %even, %odd
  store <vscale x 4 x i32> %sum, ptr addrspace(1) %dst, align 4
  ret void
}

declare { <vscale x 4 x i32>, <vscale x 4 x i32> } @llvm.vector.deinterleave2.nxv8i32(<vscale x 8 x i32>)

attributes #0 = { "target-features"="+sve" }
