Title: MPSGraph's scaled dot-product attention kernel returns wrong values above 128 features and aborts on one wide key

Area: Developer Technologies & SDKs > Metal Performance Shaders Graph

A graph of `matrixMultiplication(softMax(matrixMultiplication(Q * scale, transpose(K))), V)` over
(1, stack, row, width) float32 tensors is run by `MPSNDArrayScaledDotProductAttention`. That kernel has 3 faults
where Q, K and V share a width of more than 128, the same on an M4 Pro and an M5 Ultra:

1. Its result is wrong, by 1.2 to 1.8 where the values are of order 1, when the width is not a multiple of 4: 129,
   130 and 131 fail, 132 is right, and so on through 2,049. Every key count from 2 to 1,000 fails with 1 to 7 query
   rows, and most of them with more rows. No error is reported.
2. Its result is wrong, by 0.3 to 1.4, when K has 97 to 112 rows and Q has 8 rows or more. 96 and 113 keys are right
   to 2e-6, as are 7 query rows and fewer. The stack count does not matter (1, 2, 64 and 1,024 fail alike). No error
   is reported.
3. With one key of 4,095 values or more it ends the process: "failed assertion `available threadgroup memory
   exceeded, please reduce the feature length (dims per head) of Q,K,V'" at
   `MPSNDArrayScaledDotProductAttention.mm:1591`. One key of 4,032 values, and 2 keys of 4,096, run.

Each stage alone is right at the failing sizes (the scores, their softmax, the softmax of fed scores, fed weights
times V), and so is the whole graph with an `identity` between the softmax and V, which is 1.3 to 5 times slower
where the kernel is right. A softmax spelled as `exp` over its sum, the scale applied to the scores, and a
reshape of the weights and back all still fail.

Steps (1 attached file, PyObjC 13.1 with the Metal, MetalPerformanceShaders and MetalPerformanceShadersGraph
frameworks, NumPy 2.5):

    python repro.py widths   # output-widths-*.txt: wrong at 129 to 131, 133 to 135 and 137 to 139 values as written
    python repro.py          # output.txt: wrong at 97 to 112 keys as written, right with the identity
    python repro.py abort    # output-abort.txt: the assertion

Expected: the errors of the first column of both outputs stay near 2e-6 for every width and key count, and one key
of 4,096 values either runs or fails with an error the caller can handle.

Apple M4 Pro, macOS 27.2.1 (26B131), and Apple M5 Ultra, macOS 27.3.1 (26C91), Metal 4.
