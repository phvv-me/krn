## [ ] Runner expansion {#runners}

### [ ] Use hosted CI selectively {#runner-hosted}
Refs: 15, 19

After M4, admit GitHub x86 and Arm lanes and evaluate GPU runners by actual exposed device APIs, cost and measured access rather than assuming hosted macOS supplies usable Metal GPUs.

#### [ ] GitHub candidates {#runner-github}
Refs: 15, 19

Use standard Linux/macOS for CPU/package checks. Evaluate Linux T4 GPU and advertised Apple-silicon larger-runner acceleration with the admission probe; do not infer support for newer instructions.

#### [ ] CircleCI candidates {#runner-circle}
Refs: 15, 19

Deferred alternative. Start with GitHub and owned runners; reconsider another CI provider only for a demonstrated capability, queue or cost gap.

#### [ ] Pin the environment {#runner-labels}
Refs: 15, 19

Use explicit OS images and compiler/driver locks for comparison baselines. Test newer stacks in a separate canary lane before replacing the baseline.

#### [ ] T4 is a baseline {#runner-t4}
Refs: 15, 19

GitHub's GPU runner is a Tesla T4; it cannot validate newer tensor-memory/cluster features. Larger Apple-silicon runners explicitly offer GPU acceleration; not every macOS VM does.

### [ ] Credit-backed GPU campaigns {#runner-cloud}
Refs: 68, 69

Retain Vast.ai and HPC-AI credits for separately approved capped campaigns after M4; verify price, architecture, software and interruption behavior before each rental, treating the quoted B200 $3.75/GPU-hour as an unverified offer rather than a budget.

#### [ ] Verify credits and billing {#runner-credits}
Refs: 68, 69

Check usable balance, expiry, eligible instances, minimum allocation and billing units before each campaign.

#### [ ] B200 spot {#runner-b200}
Refs: 68, 69

Owner quote: $3.75/GPU-hour, 8×B200, 180GB/GPU, 8×400Gb/s InfiniBand. Eight billed GPUs imply $30/server-hour. Public site confirms full-server rental, not this spot quote; verify before booking.

#### [ ] Vast.ai {#runner-vast}
Refs: 68, 69

Select architecture, memory, isolation and bandwidth; record compute/storage/traffic charges. Stopped instances may still bill storage.

#### [ ] Resume interruption {#runner-resume}
Refs: 68, 69

Checkpoint test shards and completed work; fetch artifacts before teardown. Distinguish preemption from incorrect results and exclude interrupted timing from steady benchmarks.

#### [ ] Cap and settle {#runner-cap}
Refs: 68, 69

Block paid compute until a campaign has an owner-approved duration, allocation and total spend cap, including credits. On interruption, recover only from durable checkpoints and verify billed resources are terminated.

#### [ ] Rental accounting {#runner-pricing}
Refs: 68, 69

Owner B200 quote is $3.75/GPU-hour; eight billed GPUs imply $30/server-hour. Recheck quote, credits, allocation, storage and transfers. Credits are a payment source, not a spend cap.

### [ ] Workstation requirements {#runner-build}
Refs: 79, 103, 121

Before admitting additional hardware after M4, verify PCIe resources, power, cooling, driver coexistence and required memory capabilities.
