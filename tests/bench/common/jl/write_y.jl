write_outputs(job::Job, work) = write(joinpath(work, "out", "y.bin"), Array(job.y))

