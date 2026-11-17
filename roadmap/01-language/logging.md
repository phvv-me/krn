## [x] krn.log {#logging}

### [x] Public logging {#log-surface .research}
Refs: 7, 8

Use standard Python logging with structured kernel, launch and target context and choose the public krn.log facade without exposing private runtime objects.

### [x] Bounded diagnostics {#log-bounds}
Depends: #log-surface
Refs: 7, 8

Bound diagnostic buffers and deduplicate repeated messages while retaining severity, overflow counts and the original exception.

### [x] Safe context {#log-redaction}
Depends: #log-surface
Refs: 7, 8

Exclude input tensor contents, tokens and paths not needed for diagnosis by default and allow explicit local debug context.
