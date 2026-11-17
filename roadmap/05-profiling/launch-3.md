## [ ] Launch diagnostics {#launch-3}

### [ ] Explain placement {#launch-device-report}
Depends: #launch-placement #launch-binding-cache
Refs: 480, 483

Report the input owners, precedence winner, stream, backend, cache hit or compilation cause and unsupported-selection reason without launching the kernel.

- Case: Explain x on GPU2 while startup default is GPU1 and show input-driven GPU2 choice; explain explicit wrong-device refusal without allocating or submitting.

### [ ] Iteration cost {#launch-iteration-benchmark}
Depends: #launch-result-readiness #bench-qualified-envelope
Refs: 477, 488, 175

Measure import, first allocation, cold compile, cached compile, enqueue, completion and tiny-edit-to-valid-result separately for old and simplified launch paths.

- Case: Compare one vector add on equal semantics and hardware, report code bytes and semantically equivalent host-call lines separately from measured time; include callback edit and schedule-only edit cache invalidation.
