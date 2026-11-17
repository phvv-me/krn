# [~] Neural layers and media {#m-neural-media}

**From Neural layers.** Qualify reusable normalization, activation, embedding, loss, expert and linear-head operators with explicit forward and selected backward scopes; attention and media have separate milestones. **Research:** Can reusable fused layers and streamed heads save memory and launches without changing framework semantics?

**From Media kernels.** Qualify tensor transforms separately from optional codec and optical-flow engines; every engine claim requires actual capability and completion evidence.

## Features

1. [Inference operators](serving-operators.md)
2. [krn.nn layers](neural-fusions.md)
3. [krn.nn heads](nn-heads.md)
4. [Expert kernels](serving-experts.md)
5. [Streaming linear heads](linear-selection.md)
6. [Async head blocks](streamed-heads.md)
7. [Media operations](media-operations.md)
8. [Examples](examples-neural-layers.md)
9. [Milestone review](review-m-neural-media.md)
