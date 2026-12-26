# Examples

Every example is one file that runs by itself. `working/` holds the ones that run on an NVIDIA card or the Apple GPU today, and each one that a target refuses says so by name; `planned/` holds the ones that wait on a missing feature, each saying what it waits on, and the design sketches.

Files are numbered `NNN_<group>_<what_it_does>`. The hundreds digit is the group, in learning order, and numbers are shared by both folders, so a planned example keeps its place in the sequence.

## Run one

From the Mainboard workspace, run one script on a device with the krn environment.

    mb run --timeout 90 --env krn python krn/krn.py/examples/working/100_language_write_saxpy_in_the_simt_style.py

Start with 100 for thread control, 293 for functions as arguments and 600 for tiles.
See [the benchmark families](../tests/bench/families.toml) for performance work. An
example tests behavior. Only a replicated campaign establishes performance.

## Historical index

The following tables are a historical example index. Device counts date from November 8.
Use the current files and fresh receipts to determine support.

### 0xx baseline

Install, devices, targets and settings: the first kernels

| Example | What it shows | RTX 3090 | RTX 4090 | RTX 5080 |
| --- | --- | --- | --- | --- |
| [`000_baseline_hash_integers_on_a_device.py`](working/000_baseline_hash_integers_on_a_device.py) | Hash integers on a device: a NumPy array goes in, a device tensor comes out, then both arguments live on the device | not re-run since it returned its array | not re-run since it returned its array | not re-run since it returned its array |
| [`005_baseline_run_a_hash_and_a_float_kernel_on_every_device.py`](working/005_baseline_run_a_hash_and_a_float_kernel_on_every_device.py) | Run a hash and a float kernel on every NVIDIA device of the session and compare each device with NumPy | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`010_baseline_discover_targets_in_four_levels.py`](working/010_baseline_discover_targets_in_four_levels.py) | Survey the NVIDIA, AMD and Apple targets in four levels: library, hardware, emitted source and execution | pass, 1 GPU kernel | pass, 1 GPU kernel | pass, 1 GPU kernel |
| [`015_baseline_read_and_change_settings.py`](working/015_baseline_read_and_change_settings.py) | Settings and devices: read what the machine is, change a settings group for one block, and pin a card for one block | pass, 1 GPU kernel | pass, 1 GPU kernel | pass, 1 GPU kernel |

### 1xx language

The kernel language: SIMT and tile styles, stores, fluent chains, Python control flow, helpers, device exceptions

| Example | What it shows | RTX 3090 | RTX 4090 | RTX 5080 |
| --- | --- | --- | --- | --- |
| [`100_language_write_saxpy_in_the_simt_style.py`](working/100_language_write_saxpy_in_the_simt_style.py) | SAXPY in the SIMT style, and what strict arithmetic asks of the code you write | not re-run since it returned its array | not re-run since it returned its array | not re-run since it returned its array |
| [`105_language_write_elementwise_array_kernels.py`](working/105_language_write_elementwise_array_kernels.py) | Elementwise array kernels: `x + y` and `x.sqrt()` return new arrays with the inputs unchanged, and a literal length refuses a length-4 array by name | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`169_language_return_whole_array_expressions.py`](working/169_language_return_whole_array_expressions.py) | Whole-array expressions return new arrays: `x + y`, `2 * x - y.relu()` and `(x * x).sqrt()` are one loop, a longer operand is refused at launch by name, and two element types are refused at capture | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`110_language_write_gelu_with_a_bias_in_tile_style.py`](working/110_language_write_gelu_with_a_bias_in_tile_style.py) | GELU with a bias in the tile style: a slice read is a load, a slice write a store | pass, 1 GPU kernel | pass, 1 GPU kernel | pass, 1 GPU kernel |
| [`115_language_chain_tile_methods_and_update_in_place.ipynb`](planned/115_language_chain_tile_methods_and_update_in_place.ipynb) | Torch-style tile methods: chain them, and update in place with a trailing underscore | pass, 3 GPU kernels | pass, 3 GPU kernels | pass, 3 GPU kernels |
| [`120_language_mutate_arrays_and_tiles_with_stores.py`](working/120_language_mutate_arrays_and_tiles_with_stores.py) | Array and tile mutation: a separate output leaves x unchanged, and only an explicit tile store changes x | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`125_language_view_a_transpose_without_copying.py`](working/125_language_view_a_transpose_without_copying.py) | Transpose views: a kernel reads `x.T` through its strides with no copy, checked against NumPy's `.T`, and a write through `base.T` reaches the base | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`130_language_chain_a_fluent_expression.py`](working/130_language_chain_a_fluent_expression.py) | Fluent chains: one expression per element, `explain` names each step and region, and a temporary is refused | pass, 4 GPU kernels | pass, 4 GPU kernels | pass, 4 GPU kernels |
| [`135_language_fold_and_zip_with_python_vocabulary.py`](working/135_language_fold_and_zip_with_python_vocabulary.py) | Python's vocabulary inside a kernel: folds, zip, reversed ranges, enumerate and comprehensions, checked against NumPy | pass, 4 GPU kernels | pass, 4 GPU kernels | pass, 4 GPU kernels |
| [`140_language_match_break_and_guards_in_kernels.py`](working/140_language_match_break_and_guards_in_kernels.py) | Control flow in kernels: match on runtime values, types and the target, break with else, guards and a running maximum | pass, 8 GPU kernels | pass, 8 GPU kernels | pass, 8 GPU kernels |
| [`145_language_factor_kernels_into_helper_functions.py`](working/145_language_factor_kernels_into_helper_functions.py) | Helper functions in kernels: itertools and generators over each matrix row, and closures that see their scope | pass, 5 GPU kernels | pass, 5 GPU kernels | pass, 5 GPU kernels |
| [`155_language_name_a_specialization.py`](working/155_language_name_a_specialization.py) | Named specialization: a kernel argument picks the code (`fn=square`), and a partial binds constants, each its own specialization, checked against NumPy | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`160_language_recover_lanes_with_device_exceptions.py`](planned/160_language_recover_lanes_with_device_exceptions.py) | Exceptions in kernels: handlers recover lanes, uncaught errors reach the host, and `finally` runs on every lane | pass, 5 GPU kernels | pass, 5 GPU kernels | pass, 5 GPU kernels |

### 2xx numerics

Numbers: bit tricks, the versions of a math function, accumulators, reproducible sums

| Example | What it shows | RTX 3090 | RTX 4090 | RTX 5080 |
| --- | --- | --- | --- | --- |
| [`200_numerics_count_bits_and_use_scalar_math.py`](working/200_numerics_count_bits_and_use_scalar_math.py) | Integer bit tricks, scalar math and the integer and fused-multiply-add contracts a kernel relies on | pass, 6 GPU kernels | pass, 6 GPU kernels | pass, 6 GPU kernels |
| [`205_numerics_measure_math_against_error_contracts.py`](working/205_numerics_measure_math_against_error_contracts.py) | The versions of a math function, approximate and precise, measured on every device against the error each states | not run yet | not run yet | not run yet |
| [`210_numerics_sum_rows_with_explicit_accumulators.py`](working/210_numerics_sum_rows_with_explicit_accumulators.py) | Row sums and means with explicit accumulators: `Acc=` and `D=` choose the accumulator and the result apart | pass, 8 GPU kernels | pass, 8 GPU kernels | pass, 8 GPU kernels |
| [`215_numerics_request_reproducible_sums.py`](working/215_numerics_request_reproducible_sums.py) | One cancellation-heavy sum under native, repeatable and portable requests, and the four refusals that bound them | pass, 5 GPU kernels | pass, 5 GPU kernels | pass, 5 GPU kernels |
| [`220_numerics_total_into_a_one_element_vector.py`](working/220_numerics_total_into_a_one_element_vector.py) | Totals into a one-element vector: `full` starts it at 0, atomics add each item into it, and `.item()` reads it | not run yet | not run yet | not run yet |
| [`224_numerics_add_four_byte_products_with_dp4a.py`](working/224_numerics_add_four_byte_products_with_dp4a.py) | Four signed byte products added to a word by `math.dp4a`, the step of an int8 matrix product, with the same bits on every device | not run yet | not run yet | not run yet |
| [`298_numerics_record_and_replay_a_receipt.py`](working/298_numerics_record_and_replay_a_receipt.py) | Record what decided the bits of a row sum and a layer normalization (each reduction's tree, digests, no values), save the receipt, and replay it: on the same device, one launch alone, and on every other device, where a kernel folds each reduction in the recorded tree | not run yet | not run yet | not run yet |

### 3xx diagnostics

Mistakes and their messages: failures, compile errors, the lowering

| Example | What it shows | RTX 3090 | RTX 4090 | RTX 5080 |
| --- | --- | --- | --- | --- |
| [`300_diagnostics_render_a_useful_failure.py`](working/300_diagnostics_render_a_useful_failure.py) | Failures a caller can read: a missing target feature and a refused launch, rendered plainly | pass, 1 GPU kernel | pass, 1 GPU kernel | pass, 1 GPU kernel |
| [`305_diagnostics_read_compile_errors.py`](working/305_diagnostics_read_compile_errors.py) | Compile-time errors that name the missing feature, its line and the targets that would work, before any launch | pass, capture only | pass, capture only | pass, capture only |
| [`310_diagnostics_inspect_the_lowering.py`](working/310_diagnostics_inspect_the_lowering.py) | Inspectable lowering: the typed IR of a kernel as text, and the NVVM text the card compiles, from one inspection | pass, 1 GPU kernel | pass, 1 GPU kernel | pass, 1 GPU kernel |
| [`315_diagnostics_render_errors_with_rich.py`](working/315_diagnostics_render_errors_with_rich.py) | Three real failures, rendered by Rich the way an application shows them: a refused setting, a target refusal and a capture refusal | not run on the cards yet | not run on the cards yet | not run on the cards yet |

### 4xx threads

Threads working together: atomics, hashing, hash tables, block and warp reductions, SIMD lanes, scans

| Example | What it shows | RTX 3090 | RTX 4090 | RTX 5080 |
| --- | --- | --- | --- | --- |
| [`400_threads_update_memory_with_atomics.py`](working/400_threads_update_memory_with_atomics.py) | Atomic updates on the card: histograms, a running maximum, a wrapping ticket counter and a lock | pass, 6 GPU kernels | pass, 6 GPU kernels | pass, 6 GPU kernels |
| [`405_threads_find_a_bin_outside_the_array_with_the_sanitizer.py`](working/405_threads_find_a_bin_outside_the_array_with_the_sanitizer.py) | Find a bin outside the array with the sanitizer: an unchecked histogram update past the end runs, and the sanitizer names it (on an Apple GPU through its store, since the validation layer does not check atomics) | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`410_threads_hash_keys_with_hashlib.py`](working/410_threads_hash_keys_with_hashlib.py) | Hashes on the card: a 64-bit mixer checked against Python integers, an ordered chain, and SHA-256, SHA-512 and MD5 | rerun pending: digests added 2026-12-01 | rerun pending | rerun pending |
| [`420_threads_reduce_a_block_through_shared_memory.py`](working/420_threads_reduce_a_block_through_shared_memory.py) | A block-wide sum and vote through shared memory and barriers, run on the card, thread by thread | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`425_threads_exchange_values_between_warp_lanes.py`](working/425_threads_exchange_values_between_warp_lanes.py) | Warp collectives on the card: a butterfly sum, an inclusive scan, a ballot and a vote, checked per warp against NumPy | pass, 3 GPU kernels | pass, 3 GPU kernels | pass, 3 GPU kernels |
| [`430_threads_reduce_and_scan_with_cooperative_groups.py`](planned/430_threads_reduce_and_scan_with_cooperative_groups.py) | Cooperative groups on the card: tile sums and a block scan with the collectives of a group, over ragged input | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`435_threads_add_saturating_simd_lanes.py`](working/435_threads_add_saturating_simd_lanes.py) | One NVIDIA SIMD instruction on the card, `vaddss4`: signed 8-bit lanes added with saturation, checked lane by lane | pass, 1 GPU kernel | pass, 1 GPU kernel | pass, 1 GPU kernel |
| [`440_threads_scan_and_compact_tile_block_and_array.py`](planned/440_threads_scan_and_compact_tile_block_and_array.py) | Scan and compaction on the card: prefix sums over a tile, a block and an array, then a stable compaction | pass, 9 GPU kernels | pass, 9 GPU kernels | pass, 9 GPU kernels |

### 5xx tiles

Tiles: block templates, convolution, long-row softmax, shared memory, top-k

| Example | What it shows | RTX 3090 | RTX 4090 | RTX 5080 |
| --- | --- | --- | --- | --- |
| [`445_threads_find_an_unguarded_read_past_the_end_with_the_sanitizer.py`](working/445_threads_find_an_unguarded_read_past_the_end_with_the_sanitizer.py) | Find an unguarded read past the end with the sanitizer: a copy reading x[i] for every lane runs, and the sanitizer names each read past the end | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`500_tiles_pool_blocks_with_max_and_mean.py`](working/500_tiles_pool_blocks_with_max_and_mean.py) | Pool blocks with `x[...].max[2, 2]()`, `.mean[0.5, 0.5]()` and a rank-3 window, one launched block per input tile | pass, 6 GPU kernels | pass, 6 GPU kernels | pass, 6 GPU kernels |
| [`505_tiles_keep_the_block_shape.py`](working/505_tiles_keep_the_block_shape.py) | Keep the block shape: `softmax[1, 8]` normalizes each run of 8 columns, and `max` clamps a tile in place | pass, 4 GPU kernels | pass, 4 GPU kernels | pass, 4 GPU kernels |
| [`510_tiles_convolve_with_pad_and_conv.py`](working/510_tiles_convolve_with_pad_and_conv.py) | A same-size 3 by 3 convolution with `x[...].pad[1, 1](0.0).conv[3, 3](w)`: a weighted sum over every window | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`515_tiles_write_a_row_softmax.py`](working/515_tiles_write_a_row_softmax.py) | Row softmax: one block takes a row as a tile of eight columns, shifted by its maximum, with the invalid lane of a seven-column row ignored | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`520_tiles_softmax_rows_longer_than_a_tile.py`](planned/520_tiles_softmax_rows_longer_than_a_tile.py) | Softmax for rows longer than a tile, with no padding value and no mask | not re-run since it returned its array | not re-run since it returned its array | not re-run since it returned its array |
| [`525_tiles_normalize_a_layer.py`](working/525_tiles_normalize_a_layer.py) | Layer normalization: each row is centered, scaled by its population standard deviation and weighted, with a ragged eight-column tile | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`550_tiles_transpose_through_shared_memory.py`](working/550_tiles_transpose_through_shared_memory.py) | Shared transpose at two row strides: each block stages an 8 by 8 tile in shared memory, then writes it transposed | pass, 4 GPU kernels | pass, 4 GPU kernels | pass, 4 GPU kernels |
| [`555_tiles_transpose_and_choose_a_layout.py`](working/555_tiles_transpose_and_choose_a_layout.py) | Transpose into a new layout: `x.T` stays a view and `.copy()` makes the transposed layout dense, and a kernel over each agrees with NumPy | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`560_tiles_multiply_ragged_matrices_in_shared_tiles.py`](working/560_tiles_multiply_ragged_matrices_in_shared_tiles.py) | Ragged matmul: C = A @ B through block-shared 8 by 8 tiles, unpadded, since the packed 8-word stride is conflict free | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`570_tiles_keep_the_top_k_of_each_row.py`](planned/570_tiles_keep_the_top_k_of_each_row.py) | Top-k on fragments: keep the k largest of each row of an 8 by 32 tile, exactly k with ties to the lowest column, and zero the rest | not re-run since the tie rule changed | not re-run since the tie rule changed | not re-run since the tie rule changed |

### 6xx dense

Dense linear algebra and attention: GEMMs, factorizations, precision, flash and online attention

| Example | What it shows | RTX 3090 | RTX 4090 | RTX 5080 |
| --- | --- | --- | --- | --- |
| [`600_dense_write_a_tiled_gemm.py`](working/600_dense_write_a_tiled_gemm.py) | Write a tiled GEMM, C = A @ B with float16 inputs and float32 accumulation, and check a ragged shape | not re-run since it returned its array | not re-run since it returned its array | not re-run since it returned its array |
| [`610_dense_write_one_gemm_as_a_template.py`](working/610_dense_write_one_gemm_as_a_template.py) | A GEMM written once as a template: configuration in brackets, data in parentheses, float type by the target | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`620_dense_call_the_vendor_matmul_when_faster.py`](working/620_dense_call_the_vendor_matmul_when_faster.py) | One `lib.matmul` call picks a vendor library or our kernel, `explain_matmul` names the choice, and a bias-GELU feed-forward block is checked against NumPy | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`625_dense_halve_the_lower_triangle_of_a_tile.py`](working/625_dense_halve_the_lower_triangle_of_a_tile.py) | The Phi operator of the Cholesky adjoint: `tril_half_diagonal` keeps the lower triangle of a tile and halves its diagonal, checked exactly against NumPy at four sizes | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`630_dense_resolve_the_precision_ladder.py`](working/630_dense_resolve_the_precision_ladder.py) | Resolve the precision ladder per target, store weights in the rung the machine keeps natively, and refuse a pin outside the ladder | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`635_dense_update_in_scaled_low_precision.py`](working/635_dense_update_in_scaled_low_precision.py) | A scaled low precision update, C - (U V^T) times the scales, from e4m3 operands with float32 accumulation, checked exactly | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`645_dense_pipeline_gemm_with_async_copies.py`](working/645_dense_pipeline_gemm_with_async_copies.py) | A pipelined GEMM at two stage depths, one deeper than the K tiles, and an explicit WarpSpecialized schedule refused by name before launch | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`646_dense_multiply_fp8_as_stored.py`](working/646_dense_multiply_fp8_as_stored.py) | A tiled product of fp8, fp6 and fp4 tiles in four pairings multiplies the stored bytes where the matrix unit has the instruction (`explain()` names it), exact against NumPy | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`647_dense_multiply_block_scaled_mxfp8.py`](working/647_dense_multiply_block_scaled_mxfp8.py) | A block-scaled product, `a.scaled(sa) @ w.scaled(sw).transpose()`, with an e8m0 scale for each 32 of k in one `kind::mxf8f6f4` instruction, exact; a device without it refuses by name | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`648_dense_split_a_product_between_the_gpu_and_the_neural_engine.py`](working/648_dense_split_a_product_between_the_gpu_and_the_neural_engine.py) | A float16 product on the library's route at three sizes, the same product pinned to the Neural Engine beside the GPU, and a float32 one refused by name | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`649_dense_build_a_graph_once_and_run_it_on_the_fastest_body.py`](working/649_dense_build_a_graph_once_and_run_it_on_the_fastest_body.py) | A feed-forward block written once as a graph, compiled, and run on whichever body of the device is fastest (krn's own operations, an MPSGraph executable, a Neural Engine program), checked against NumPy under each pin | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`650_dense_compute_flash_attention.py`](planned/650_dense_compute_flash_attention.py) | Flash attention 1, forward: softmax(Q K^T / sqrt(d)) V in one pass over the keys and values | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`651_dense_run_a_whole_graph_on_the_neural_engine.py`](working/651_dense_run_a_whole_graph_on_the_neural_engine.py) | A residual block and a softmax of scores, each one program on the Neural Engine, and the refusals by name for a reduction and for a device with no engine | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`652_dense_ask_for_a_matrix_engine_by_name.py`](working/652_dense_ask_for_a_matrix_engine_by_name.py) | The matrix engines of a device listed from its target's facts, a product multiplied on each by name, the instruction behind it, and the refusals | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`653_dense_multiply_in_tensor_memory.py`](working/653_dense_multiply_in_tensor_memory.py) | A bfloat16 product by hand on the fifth tensor cores: `tcgen05.alloc`, one `tcgen05.mma` over shared tiles, a commit to an mbarrier and the lanes' loads, exact on a Jetson Thor (sm_110a); a card without tensor memory refuses by name | not run on the cards yet | not run on the cards yet | pass, refused by name |
| [`654_dense_multiply_scaled_fp8_in_tensor_memory.py`](working/654_dense_multiply_scaled_fp8_in_tensor_memory.py) | The same product block-scaled by hand, e4m3 codes with an e8m0 scale for each 32 of k in tensor memory (`kind::mxf8f6f4`), exact on a Jetson Thor | not run on the cards yet | not run on the cards yet | pass, refused by name |
| [`656_dense_multiply_nvfp4_in_tensor_memory.py`](working/656_dense_multiply_nvfp4_in_tensor_memory.py) | NVFP4 by hand in tensor memory: e2m1 codes packed two a byte and four e4m3 scales a row (`kind::mxf4nvf4`, `scale_vec::4X`), exact on a Jetson Thor | not run on the cards yet | not run on the cards yet | pass, refused by name |
| [`657_dense_multiply_block_scaled_nvfp4.py`](working/657_dense_multiply_block_scaled_nvfp4.py) | An NVFP4 product written once, `a.scaled(sa) @ w.scaled(sw).transpose()` with an e4m3 scale for each 16 of k: `tcgen05.mma` into tensor memory the compiler manages on a Jetson Thor, `mma.sync` on an RTX 5080, exact on both, refused by name elsewhere | not run on the cards yet | not run on the cards yet | pass |
| [`658_dense_place_an_accumulator_in_tensor_memory.py`](working/658_dense_place_an_accumulator_in_tensor_memory.py) | `zeros(T.f32, bm, bn, space="tensor_memory")` places a float16 or bfloat16 product's accumulator in tensor memory (`tcgen05.mma kind::f16`), exact on a Jetson Thor; a card without tensor memory refuses the placement by name | not run on the cards yet | not run on the cards yet | pass, refused by name |
| [`655_dense_stream_attention_online.py`](planned/655_dense_stream_attention_online.py) | Online attention: a running maximum, sum and product per query row, streamed over key tiles, with a ragged tail | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`660_dense_customize_attention_scores.py`](working/660_dense_customize_attention_scores.py) | Compose document and causal masks with score transforms in online attention. Check against float64 NumPy | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`665_dense_split_decoding_states.py`](working/665_dense_split_decoding_states.py) | Split decoding states: two partial attention outputs merge through their log-sum-exp into the attention over all their keys | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`670_dense_attend_over_jagged_sequences.py`](working/670_dense_attend_over_jagged_sequences.py) | Jagged attention: each document attends over its own rows from runtime offsets, and an empty document writes nothing | not run on the cards yet | not run on the cards yet | not run on the cards yet |

### 7xx workloads

Workloads: sparse formats, gathers and scatters, 2:4 sparsity, text spans

| Example | What it shows | RTX 3090 | RTX 4090 | RTX 5080 |
| --- | --- | --- | --- | --- |
| [`700_workloads_multiply_sparse_formats.py`](working/700_workloads_multiply_sparse_formats.py) | Sparse matrices in four layouts multiplied by `lib.spmv`, `lib.spmm`, a warp-per-row kernel and a sampled product | pass, 20 GPU kernels | pass, 20 GPU kernels | pass, 20 GPU kernels |
| [`705_workloads_gather_scatter_sparse_vectors.py`](working/705_workloads_gather_scatter_sparse_vectors.py) | Sparse vectors as kernels of a few lines: gather, scatter, axpy and a dot product into one cell | pass, 5 GPU kernels | pass, 5 GPU kernels | pass, 5 GPU kernels |
| [`710_workloads_prune_to_2_4_sparsity.py`](working/710_workloads_prune_to_2_4_sparsity.py) | 2:4 structured sparsity: keep the two largest of every four weights, record where they were, and multiply with them | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`715_workloads_cut_text_spans_into_tiles.py`](working/715_workloads_cut_text_spans_into_tiles.py) | Cut text spans into tiles: a thread counts each span's tiles, a warp cuts each span, a thread places the slots | pass, 3 GPU kernels | pass, 3 GPU kernels | pass, 3 GPU kernels |
| [`720_workloads_integrate_with_callable_quadrature.py`](working/720_workloads_integrate_with_callable_quadrature.py) | Callable quadrature: a fixed Gauss-Legendre rule integrates the function a kernel argument names, checked against closed forms and float64 | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [725_workloads_gather_offloaded_embeddings.py](working/725_workloads_gather_offloaded_embeddings.py) | Stage distinct host embedding rows and recover the requested order on the device. Verified on Grace, a Hopper MIG slice and the M4 Pro CPU and GPU. | pending | pending | pending |

### 8xx launch

Getting work to the device: streams and asyncio, graphs, launch cost, profiler notices

| Example | What it shows | RTX 3090 | RTX 4090 | RTX 5080 |
| --- | --- | --- | --- | --- |
| [`800_launch_overlap_device_and_python_work.py`](working/800_launch_overlap_device_and_python_work.py) | Overlapping device work and Python work with async/await: six batches of a GEMM and its GELU, one stream per task | pass, 12 GPU kernels | pass, 12 GPU kernels | pass, 12 GPU kernels |
| [`801_launch_await_a_launch_from_asyncio.py`](working/801_launch_await_a_launch_from_asyncio.py) | Await a launch from asyncio: `await device.record()` suspends the task until the work queued on the device has run | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`805_launch_replay_launches_as_a_graph.py`](working/805_launch_replay_launches_as_a_graph.py) | Record a GEMM and its bias with GELU once as a device graph, then replay it with one call | pass, 3 graph replays | pass, 3 graph replays | pass, 3 graph replays |
| [`810_launch_time_a_launch_with_benchmark.ipynb`](working/810_launch_time_a_launch_with_benchmark.ipynb) | Timing a launch with `benchmark`: warm-up calls, one sample per timed run, and a synchronized end for each sample | pass, 7 GPU kernels | pass, 7 GPU kernels | pass, 7 GPU kernels |
| [`815_launch_keep_python_out_of_the_launch_loop.py`](working/815_launch_keep_python_out_of_the_launch_loop.py) | Keeping the Python in the loop out of the way: three paths for one saxpy, each timed with benchmark samples | pass, 26 GPU kernels | pass, 26 GPU kernels | pass, 26 GPU kernels |
| [`820_launch_read_profiler_notices_and_device_readings.py`](working/820_launch_read_profiler_notices_and_device_readings.py) | Profiler notices and device readings: a feature the machine refuses is a notice, a reading it lacks is an error | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |

### 9xx debugging

Debugging on the device: printf and assert, line info and artifacts, compute-sanitizer

| Example | What it shows | RTX 3090 | RTX 4090 | RTX 5080 |
| --- | --- | --- | --- | --- |
| [`900_debugging_print_and_assert_on_the_device.ipynb`](planned/900_debugging_print_and_assert_on_the_device.ipynb) | print and assert inside a kernel on the device: device printf, an assert that fails one lane, and the lines written at the next sync | pass, 2 GPU kernels | pass, 2 GPU kernels | pass, 2 GPU kernels |
| [`905_debugging_read_line_info_and_saved_artifacts.py`](working/905_debugging_read_line_info_and_saved_artifacts.py) | Line information and saved artifacts of a device build: the NVVM text, the PTX and the SASS each name the Python line | pass, compiles and saves artifacts, no launch | pass, compiles and saves artifacts, no launch | pass, compiles and saves artifacts, no launch |
| [`910_debugging_stop_in_a_kernel_with_breakpoint.py`](planned/910_debugging_stop_in_a_kernel_with_breakpoint.py) | breakpoint() inside a kernel: the NVIDIA device trap in its full debug build, and on an Apple GPU the breakpoint refused by name; the values run with `PYTHONBREAKPOINT=0` | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`920_debugging_run_compute_sanitizer_on_a_launch.py`](working/920_debugging_run_compute_sanitizer_on_a_launch.py) | Run compute-sanitizer on a real launch: memcheck finds the read past the end of a tensor the device does not check | pass, launches under compute-sanitizer | pass, launches under compute-sanitizer | pass, launches under compute-sanitizer |
| [`925_debugging_detect_a_barrier_deadlock.py`](working/925_debugging_detect_a_barrier_deadlock.py) | Two paths of a block at two different barriers: a deadlock that krn refuses before launch, read with `explain`, and the fixed kernel run on the card | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`930_debugging_attach_to_a_running_process.py`](working/930_debugging_attach_to_a_running_process.py) | Attach to a running process: on macOS the attach is refused by name without the task-port entitlement, and the child's stack dump on SIGUSR1 and the in-process snapshot are shown | not run on the cards yet | not run on the cards yet | not run on the cards yet |
| [`935_debugging_follow_a_python_method.py`](working/935_debugging_follow_a_python_method.py) | Follow a bound method from Python monitoring to sparse dispatch and replay | passed | passed | passed |

## Planned

| Example | What it will show | Waits on |
| --- | --- | --- |
| [`150_language_launch_kernels_as_bound_methods.md`](planned/150_language_launch_kernels_as_bound_methods.md) | Kernel methods | kernel values as host arguments, refused at `runtime/launcher.py:180` (#callable-binding); the receiver binds now, and a kernel that returns a value waits on #return-contract |
| [`530_tiles_map_and_register_block_templates.md`](planned/530_tiles_map_and_register_block_templates.md) | A function of your own on each block of a tile: `map_[2, 2]` in place and `@block_op` as a template | an operation of the compiler's one form for a function of a block |
| [`627_dense_factor_and_solve_a_tile.md`](planned/627_dense_factor_and_solve_a_tile.md) | Cholesky factor and triangular solve of one tile, as masked sweeps with a named refusal for a non-positive pivot or a zero diagonal | the refusal: no tile operation raises by name yet (#linalg-tile-factor, #tile-refusal) |
| [`640_dense_multiply_block_scaled_nvfp4.md`](planned/640_dense_multiply_block_scaled_nvfp4.md) | Block scaled matrix multiplication | the block-scaled tile product, its `dequantize` and the `Matrix[NVFP4]` tile read (#quant-products, #quant-block), none built: the tile methods were removed until they lower; the NVFP4 codecs `quantize_nvfp4` and `dequantize_nvfp4` exist on whole tensors |
| [`915_debugging_dump_locals_for_an_agent.py`](planned/915_debugging_dump_locals_for_an_agent.py) | Breakpoints an agent can use: a hook that writes the locals to a file and carries on | the agentic stop records of #debug-gdb: a `breakpoint()` in a device kernel stops only under cuda-gdb, and no Python hook runs at that stop, so no `breakpoint-N.json` is written |

## Example contract

Every example, existing or planned, states its case before it is built (C1 to C6), asserts it when it runs (A1 to A6) and reports the levels it reached when it finishes. A2, A5 and A6 are enforced by `tests/examples/contract.py`, which runs in `krn-test`; A4 is enforced by the example harness; the rest is review.

Case record, one row per case:

- **C1 Input.** The tiny visible input as literals, plus the larger family as generator, shape, value range and seed.
- **C2 Types and levels.** Input, accumulator and output dtypes; the levels it claims (`inspect`, `capture`, `device`) and, for `device`, the architectures.
- **C3 Oracle.** A computation independent of krn's own code path: NumPy, Python `int`, `fractions`, `decimal`, `mpmath` or a hand-derived constant, held in at least twice the precision of the output or exact. Another krn backend is an agreement check, labeled as such, never the oracle of a numeric claim.
- **C4 Metric and threshold.** `==` for integers, text, indices and booleans; otherwise one named metric (max absolute, max relative, ULP, normalized residual) and a threshold written as a formula in the dtype's epsilon, the accumulation length and the magnitudes, for example `4 * eps(f16) * sqrt(K) * max|a| * max|b|`, fixed before the first run. A threshold changed after a failure cites the failure.
- **C5 Conditioning.** What makes the error large (cancellation, magnitude range, operator condition number, near ties, subnormals) and the inputs chosen to hit it, or the reason the input is well conditioned.
- **C6 Failures.** Each expected failure as `trigger -> error class + message fragment`, raised before device work, and at least one boundary: empty or zero extent, ragged tail, extreme index or value, dtype limit, or an unavailable target.

Script rules:

- **A1 Visible first.** It logs the tiny input and its checked output before any generated or large input.
- **A2 Assert, then report.** Every comparison is an `assert` or `numpy.testing.assert_*` executed before the line that logs success; a comparison whose value is only logged (`bool(np.allclose(...))`, `matches: %s`) is a defect, so a false comparison fails the script instead of printing `False`. The assertion reads a kernel output or a produced artifact: `isinstance(device, ...)` and a kernel's own `static_assert` do not count, and `inspect` and `capture` examples assert the facts they print, not that they ran.
- **A3 Failures asserted.** `try: ... except ErrorClass as error: assert fragment in str(error)` with `else: raise AssertionError("expected ErrorClass")`; the exact class, never `Exception`.
- **A4 Levels.** Every report line starts with the level that produced it, `[inspect]`, `[capture]` or `[device sm_120a]`, and the highest level named is the highest that executed. A level that cannot run here logs `[device] skipped: <reason>` and does not count as run. A target name in generated code is `capture`, not `device`.
- **A5 Visible and observed.** Logging is configured under `__main__`, or by `testing.on_each_device`, so the report prints. Timings, seeds, metric values and thresholds are logged as observations (`max abs error 3.1e-4 <= 4.0e-3`), the seed always, and never compared with a frozen transcript.
- **A6 Exit status.** A failed check or an unexpected exception ends the script non-zero; there is no bare `except` and no `except Exception`. An `AssertionError` is caught only to assert that a kernel's own `assert` fired.

Levels and the evidence each one supports:

| Level | What ran | Evidence for a target |
| --- | --- | --- |
| `inspect` | reads metadata only: targets, flags, catalog, settings, command lines | declared |
| `capture` | kernel captured or emitted to IR or source, vendor compiler named when it ran | compile-tested |
| `device` | launched on a GPU; the report names vendor, arch and device from the device object | device-tested on that arch |

Worked record, `working/baseline/installation/01_installed_kernel.py`: C1 `arange(n)` for n = 1 and 17 (17 is the ragged length); C2 f32 to f32, level `device`; C3 NumPy `source + 2`; C4 `==`, because integers below 2^24 add exactly; C5 well conditioned by construction; C6 the ragged length is the boundary, and it has no failure case yet. It asserts before it logs (A2).

Raw runs go to the Mainboard lake; the docs keep small sanitized outputs, plots or aggregate receipts.

## Planned array API

```python
@kernel
def square_root(x: Vector[T.f32]) -> Vector[T.f32]:
    return x.sqrt()  # planned new-array allocation


x.sqrt_()  # in a kernel, updates the storage of a whole array parameter; `return x.sqrt()` stays planned
x.sum(D=T.f64, Acc=T.f32)  # planned f32 accumulation followed by f64 output
```

Current tile methods require explicit stores. Tile `sqrt_()` updates a tile value; it does not itself mutate array storage.

The planned topic catalogue adds scan/compaction, layout, normalization, special functions, sampled integration, text units, document offsets, sparse duplicates, solver breakdowns, refinement, eigenspaces and search failures. Give each new lesson a small input, expected outcome, failure case and primary reference.
