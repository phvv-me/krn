## [ ] Optimize loop {#optimize-loop}

After benchmark v1 (CONTRIBUTING rule 26): profile and optimize across all systems at once, keeping the API simple. The fix ladder comes from the launch profile (AIZK "krn launch profile"). Depends: #bench-v1.

1. [ ] Read the tracer only when a breakpoint exists.
2. [ ] A persistent per-device mailbox replaces the per-launch FailureBuffer.
3. [ ] A prebuilt argument packer.
4. [ ] Reuse streams and LaunchConfig.
5. [ ] A plan-keyed fast path.
6. [ ] Lazy events.
7. [ ] No copy-in for write-only outputs.
8. [ ] A disk cache for Metal libraries.
