# Examples

One short example a feature. Each file in `working/` runs by itself on the devices of this machine, checks its result
against NumPy, Python or a closed form, and refuses by name what a target lacks.

    mb run --timeout 90 --env krn python krn/krn.py/examples/working/100_language_write_saxpy_in_the_simt_style.py

Read 100 for threads, 175 and 195 for loops over arrays, 293 for functions as arguments, 600 for tiles and 900 when a
kernel misbehaves. A file is named `NNN_<group>_<what_it_does>`, the hundreds digit is its group, and `Needs:` in its header names
what to read first. The [leaderboard](../tests/bench/families.toml) holds the workloads and their speed.

## Devices and settings

- [000](working/000_baseline_hash_integers_on_a_device.py) Hash integers on a device: a NumPy array goes in, a device tensor comes out, and the kernel names no output argument
- [013](working/013_baseline_choose_the_device_a_launch_runs_on.py) Choose the executing device by the resident inputs, then the scope, then the startup default
- [015](working/015_baseline_read_and_change_settings.py) Settings and devices: read what the machine is, change a settings group for one block, and pin a card for one block

## The kernel language

- [100](working/100_language_write_saxpy_in_the_simt_style.py) SAXPY in the SIMT style, and what strict arithmetic asks of the code you write
- [101](working/101_language_return_broadcast_and_row_reductions.py) Returned arrays from a broadcast and from a row reduction are right on every device, for a ragged row length
- [105](working/105_language_write_elementwise_array_kernels.py) Elementwise array kernels: `add` and `square_root` return new arrays, and the inputs keep their storage
- [110](working/110_language_write_gelu_with_a_bias_in_tile_style.py) GELU with a bias in the tile style: a slice read is a load, a slice write a store
- [120](working/120_language_mutate_arrays_and_tiles_with_stores.py) Array and tile mutation: a separate output leaves x unchanged, and only an explicit tile store changes x
- [125](working/125_language_view_a_transpose_without_copying.py) Transpose views: `x.T` moves no bytes, a kernel reads it through its strides, and a write through it reaches the base
- [127](working/127_language_promote_literals_and_refuse_mixed_types.py) A Python literal adopts the tensor's dtype, an integer meeting a float converts as in C, and two types combine implicitly only where one holds the other
- [135](working/135_language_fold_and_zip_with_python_vocabulary.py) Python's vocabulary inside a kernel: folds, zip, reversed ranges, enumerate and comprehensions, checked against NumPy
- [145](working/145_language_factor_kernels_into_helper_functions.py) Helper functions in kernels: itertools and generators over each matrix row, and closures that see their scope
- [155](working/155_language_name_a_specialization.py) Named specialization: a kernel argument picks the code, and a partial binds its constants
- [163](working/163_language_return_a_tuple_and_a_view.py) A kernel returns a tuple of arrays, each with its own storage, and a returned view is a new array
- [165](working/165_language_u1_masks_select_and_count.py) Masks are u1: a comparison returns the one-bit type, not a bool
- [171](working/171_language_assert_payloads_and_debug_notes.py) A kernel `assert` and a `raise` with device values are delivered to the host with the notes that locate them
- [195](working/195_language_loop_over_a_tensor.py) Loop over a tensor: `items(x)` counts each axis of `x`, so `for i, j in items(x)` visits every element of a matrix

## Numbers

- [202](working/202_numerics_read_type_limits_with_info.py) Read the limits of a type with `T.info`, the numbers numpy.finfo and numpy.iinfo give
- [206](working/206_numerics_checked_arithmetic_and_ceiling_division.py) Ceiling division, checked multiplication and an f16 sum that leaves its type's range, each checked against Python
- [210](working/210_numerics_sum_rows_with_explicit_accumulators.py) Row sums and means with explicit accumulators: `Acc=` and `D=` choose the accumulator and the result apart
- [212](working/212_numerics_compute_with_complex_values.py) A complex tensor takes the operators and the functions of krn.math, and c128 is refused where a target has no f64
- [218](working/218_numerics_compute_in_floats_of_8_bits_or_fewer.py) A float of 8 bits or fewer computes by a table of every code, or through float32 once
- [293](working/293_numerics_soften_a_softmax_general_over_its_functions.py) `soften` is the softmax general over its 2 functions: one mapped over the values, one over the normalized result

## Errors and what the compiler did

- [300](working/300_diagnostics_render_a_useful_failure.py) Failures a caller can read: a missing target feature and a refused launch, rendered plainly
- [310](working/310_diagnostics_inspect_the_lowering.py) Inspectable lowering: the typed IR of a kernel as text, and the device text the card compiles, from one inspection

## Threads, atomics and warps

- [400](working/400_threads_update_memory_with_atomics.py) Atomic updates on the card: histograms, a running maximum, a wrapping ticket counter and a lock
- [420](working/420_threads_reduce_a_block_through_shared_memory.py) A block-wide sum and vote through shared memory and barriers, run on the card, thread by thread
- [425](working/425_threads_exchange_values_between_warp_lanes.py) Warp collectives on the card: a butterfly sum, an inclusive scan, a ballot and a vote, checked per warp against NumPy
- [455](working/455_threads_draw_counter_based_random_numbers.py) Philox-4x32-10 random numbers on the card: the published Random123 vectors, then 2000 seeded blocks, bit for bit

## Tiles

- [515](working/515_tiles_write_a_row_softmax.py) Row softmax: each block takes one row as a tile, shifts it by its maximum, exponentiates it and divides by its sum
- [525](working/525_tiles_normalize_a_layer.py) Layer normalization: each row is centered on its mean, scaled by its population standard deviation, then weighted

## Products and attention

- [600](working/600_dense_write_a_tiled_gemm.py) Write a tiled GEMM, C = A @ B with float16 inputs and float32 accumulation, and check a ragged shape
- [645](working/645_dense_pipeline_gemm_with_async_copies.py) Pipelined matrix multiplication: loads run `stages` tiles ahead, and warp specialization is refused by name
- [647](working/647_dense_multiply_block_scaled_mxfp8.py) Multiply block-scaled operands in one instruction: codes with an e8m0 scale for each 32 of k
- [657](working/657_dense_multiply_block_scaled_nvfp4.py) Multiply NVFP4 operands in one instruction on two generations of matrix unit: e2m1 codes, an e4m3 scale for each 16
- [660](working/660_dense_customize_attention_scores.py) Compose document masks and score callbacks inside online attention

## Sparse matrices

- [700](working/700_workloads_multiply_sparse_formats.py) Sparse matrices in four layouts multiplied by `la.spmv`, `la.spmm`, a warp-per-row kernel and a sampled product
- [710](working/710_workloads_prune_to_2_4_sparsity.py) 2:4 structured sparsity: keep the two largest of every four weights, record where they were, and multiply with them

## Launches, graphs and other libraries' arrays

- [805](working/805_launch_replay_launches_as_a_graph.py) Record a GEMM and its bias with GELU once as a device graph, then replay it with one call
- [823](working/823_launch_import_buffers_and_modern_dlpack.py) Import buffers and modern DLPack producers: `krn.tensor` reads the buffer protocol and the NumPy array protocol, and asks a DLPack producer for the newest version it reads, with the device and the copy it wants
- [825](working/825_launch_create_tensors_like_torch.py) Create tensors like torch: `krn.tensor` reads any object that implements an interop protocol, and the factories take `dtype=` and `device=` as keywords

## Debugging and tracing

- [900](working/900_debugging_print_from_a_kernel.py) Print and assert inside a kernel: Python's own statements keep their meaning on the device
- [905](working/905_debugging_read_line_info_and_saved_artifacts.py) Line information and saved artifacts of a device build: the device text names the Python line of each statement
- [910](working/910_debugging_stop_at_a_breakpoint.py) Stop inside a kernel: write `breakpoint()` where you want to look

## Adding one

Show one feature with a tiny input, compare the output with a computation that does not go through krn, log only after
the comparison, and start each report line with `[device <arch>]`. An expected refusal names its exact error class.
`tests/examples` runs every file. A bug becomes a case of a leaderboard folder or a line of an existing example.
