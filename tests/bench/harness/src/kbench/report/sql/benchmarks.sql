-- Every kernelbench record the bench plugin wrote, one row per version, example and size class, from each machine file the
-- glob names (the report writes it in for __RECORDS__), and every token row the census wrote (status `tokens`, no run).
-- Paths resolve from the workspace root, where the lake keeps them, and a row counts only when lake.evidence holds its file.
-- `stem` is the machine file's name without .json, its run number (`-026`) and the `-<UTC time>-<session id>` a bench run
-- gives its file, so one machine's runs share one stem; the report names a machine by its device and reads the stem only
-- when two hosts report one device. `measured_at` is null in a row written before it existed, so that row loses any tie.
-- `kind` is null in a row written before it existed; the report reads that kind from the language registry.
-- A token count is a property of the source, so a row that did not count (a card has no tokenizers) takes the count of
-- any row with the same source_sha256 and language that has one, a census row included. tokens_unavailable keeps the row's
-- own reason, so the row still says it was not counted where it ran. `ran_on` is null in a row written before placements
-- existed, and the report reads that as unknown; `cpu` and `gpu` are the machine's facts that `device` names.
-- These pages hold float32 rows only, a row written before number types existed among them, since their cells carry no
-- number type; every type ranks in the BEST leaderboard (`kbench.report best`).
WITH counted AS (
  SELECT j.*,
         max(j.tokens_kernel) OVER same_source AS source_tokens_kernel,
         max(j.tokens_implementation) OVER same_source AS source_tokens_implementation,
         max(j.tokens_zstd) OVER same_source AS source_tokens_zstd
  FROM read_json(
      ['__RECORDS__'],
      format = 'array',
      columns = {
          'example': 'VARCHAR', 'dtype': 'VARCHAR', 'kernelbench_level': 'INTEGER', 'kernelbench_id': 'INTEGER', 'language': 'VARCHAR',
          'kind': 'VARCHAR', 'machine': 'VARCHAR', 'vendor': 'VARCHAR', 'arch': 'VARCHAR', 'size_class': 'VARCHAR',
          'cpu': 'VARCHAR', 'gpu': 'VARCHAR', 'ran_on': 'VARCHAR', 'device': 'VARCHAR', 'status': 'VARCHAR',
          'error': 'VARCHAR', 'max_error': 'DOUBLE', 'max_ulp': 'DOUBLE', 'measured_at': 'VARCHAR', 'median_ns': 'DOUBLE', 'p10_ns': 'DOUBLE',
          'p90_ns': 'DOUBLE',
          'profile_achieved_gb_s': 'DOUBLE', 'profile_achieved_tflop_s': 'DOUBLE', 'profile_bound': 'VARCHAR',
          'profile_gap': 'DOUBLE', 'profile_gpu_ms': 'DOUBLE', 'profile_kernels': 'INTEGER',
          'profile_occupancy': 'DOUBLE', 'profile_regs': 'INTEGER', 'profile_top_kernel': 'VARCHAR',
          'profile_top_ms': 'DOUBLE', 'profile_unavailable': 'VARCHAR', 'profile_wall_ms': 'DOUBLE',
          'rcv': 'DOUBLE', 'drift': 'DOUBLE', 'stable': 'BOOLEAN', 'bytes': 'DOUBLE', 'flop': 'DOUBLE',
          'achieved_gb_s': 'DOUBLE', 'achieved_tflop_s': 'DOUBLE', 'clock': 'VARCHAR', 'device_index': 'INTEGER',
          'rejected': 'BOOLEAN', 'conditions': 'JSON', 'tokens_kernel': 'DOUBLE',
          'tokens_implementation': 'DOUBLE', 'tokens_zstd': 'INTEGER', 'tokens_lexical': 'INTEGER',
          'tokens_unavailable': 'VARCHAR', 'source_sha256': 'VARCHAR',
          'tokens_deepseek_implementation': 'DOUBLE', 'tokens_deepseek_kernel': 'DOUBLE',
          'tokens_kimi_implementation': 'DOUBLE', 'tokens_kimi_kernel': 'DOUBLE',
          'lines_implementation': 'INTEGER', 'lines_kernel': 'INTEGER'
      },
      filename = true
  ) AS j
  WHERE EXISTS (SELECT 1 FROM lake.evidence AS e WHERE e.path = j.filename)
        AND COALESCE(NULLIF(j.dtype, ''), 'float32') = 'float32'
  WINDOW same_source AS (PARTITION BY j.source_sha256, j.language)
)
SELECT regexp_replace(regexp_replace(regexp_extract(j.filename, '([^/]+)[.]json$', 1),
           '-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}(-[0-9]+)?$', ''), '-[0-9]{3}$', '') AS stem,
       j.filename, j.example, j.kernelbench_level, j.kernelbench_id, j.machine, j.vendor, j.arch, j.cpu, j.gpu, j.ran_on,
       j.device,
       j.language, j.kind, j.size_class,
       j.status, j.error, j.max_error, j.max_ulp, j.measured_at, j.median_ns, j.p10_ns, j.p90_ns, j.rcv, j.drift, j.stable, j.bytes,
       j.flop,
       j.achieved_gb_s, j.achieved_tflop_s, j.clock, j.device_index, j.rejected, j.conditions::VARCHAR AS conditions,
       j.profile_achieved_gb_s, j.profile_achieved_tflop_s, j.profile_bound, j.profile_gap, j.profile_gpu_ms,
       j.profile_kernels, j.profile_occupancy, j.profile_regs, j.profile_top_kernel, j.profile_top_ms,
       j.profile_unavailable, j.profile_wall_ms,
       coalesce(j.tokens_kernel, j.source_tokens_kernel) AS tokens_kernel,
       coalesce(j.tokens_implementation, j.source_tokens_implementation) AS tokens_implementation,
       coalesce(j.tokens_zstd, j.source_tokens_zstd) AS tokens_zstd,
       j.tokens_lexical, j.tokens_unavailable, j.source_sha256,
       j.tokens_deepseek_implementation, j.tokens_deepseek_kernel, j.tokens_kimi_implementation, j.tokens_kimi_kernel,
       j.lines_implementation, j.lines_kernel
FROM counted AS j
ORDER BY stem, j.example, j.size_class, j.language, j.filename
