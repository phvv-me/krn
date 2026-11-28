# Acceptance of M0 and M1 to 98 per cent

The owner, 2026-11-21: "Let's try to achieve 98% acceptance of the first two milestones." This page is the plan and
its state. The manager writes it; item files change only when a verdict is applied.

**Paused the same evening.** The owner put the examples and the benchmarks first ("Forget about the milestones
for a second"), said the lake is away until next week, and put Python 3.15 and 3.16 off. Step 1 below, the sweep,
is the same work and goes on; the rest waits.

## Where it stands

Counted from the item headings on 2026-11-21 (retired items left out).

| Milestone | Live items | Accepted | Built, not accepted | Open | Blocked | Needed for 98 per cent |
|---|---|---|---|---|---|---|
| 0 Baseline | 81 | 34 | 38 | 4 | 5 | 80 accepted: 46 more, at most 1 left |
| 1 Language | 292 | 104 | 160 | 24 | 4 | 286 accepted: 182 more, at most 6 left |

So 98 per cent is not reached by reviewing what is built alone: every blocked item and nearly every open one has to
be built, decided, retired or moved to a later milestone.

## The rule of acceptance

Owner, 2026-11-13: an item is accepted when 2 or 3 working examples use it and pass, asserting the result or the
expected refusal. An item about tooling or a release takes its own named evidence. Before a glyph moves, a reader who
did not build the item checks that the examples reach the feature (the route taken, not the pass count). In the
first campaign reviewers rejected 30 of 34 first proofs, so a rejected proof is the expected case.

## Steps

1. **Ground truth.** Every script of `examples/working` (215) run once on the Mac's 2 devices and on a card, since
   the defaults of exp and log changed and the last sweep is of 2026-11-15. Running on 2026-11-21:
   `/tmp/krn/accept/sweep-mac.jsonl`, and `/tmp/krn-adhoc/sweep-4090.jsonl` on pedro-cvlab. What fails is fixed
   first.
2. **Map.** Each built item to 2 or 3 passing examples with their lines, or to "no example", by feature file, the
   largest first: `language.md` 41, `numerics.md` 40, `errors.md` 24, `evidence.md` 17, then the rest.
3. **Read.** A reader that did not build the item checks each map against the item's contract and the code.
4. **Apply.** The manager writes the verdict line and the glyph, or sends the item back with what failed. An item
   with one example gets a second one written.
5. **Open items.** Each is built, retired or moved, by the table below.
6. **Blocked items.** Each needs what blocks it, or a decision that changes its scope.
7. **The 2 milestone reviews** are the owner's: run the examples, accept or send back.

## The open and blocked items

| Where | Items | What they are | Proposed |
|---|---|---|---|
| M0 `examples-0.md` | 4 blocked: clean install, source identity, evidence handoff, guide and replay | they need the lake and the hosts | the owner reseats the drive, or their evidence is re-scoped to local records |
| M0 `evidence.md` | 1 blocked: reconcile existing reports | the same | the same |
| M0 `dev-tooling.md`, `benchmark-examples.md` | 3 open: library opportunities, a gate for the whole tree, one example per feature | upkeep | build; one example per feature is step 4 of this plan |
| M1 `object-model.md` | 6 open | a research feature with nothing built | move to a later milestone |
| M1 `mixed-inputs.md`, `python-3-15-16-and-typing-tools.md` | 2 open | plans with nothing built | move to a later milestone |
| M1 `math-surface.md` | 8 open: S3, S5 to S10 and the feature | the surface of `krn.math`; `method=` did part of it | triage against the versions work, then build S5 (names) and S7 (no environment variables) |
| M1 `number-tower.md` | 2 open: T7 and the feature | host numbers on NumPy | build T7, then the feature closes |
| M1 others | 6 open: type parameters, escape hatch, kernels across notebook cells, fast forms of composed functions, the math coverage decisions, and 4 blocked: capacity default, reserved modules, the tensor-core GEMM case, partial reductions | mixed | decide each with the owner |

## What stands between today and 98 per cent

1. **The lake drive.** 5 of M0's 81 items wait on it, and M0 can leave 1 item out.
2. **Scope.** 8 items of M1 belong to features with nothing built. Moved to a later milestone, M1 has 284 live
   items and 98 per cent is 279; kept, they have to be built.
3. **Readers.** 198 built items to map and read, with rework expected.
4. **A green sweep.** No item can be accepted on an example that does not pass today.
