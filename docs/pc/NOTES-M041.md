# M041 · Overlap the routed down projection with the CPU lane

`MAYA_DS4_DOWN_EARLY=1` enables the change. Unset or `0` keeps the original launch order.
The target is one-row async GGUF decode with one GPU per layer, including the 20/20 split.

## What changed

The router already publishes the request before the shared expert and routed gate/up work.
The single-token path then waited for the CPU before quantizing the GPU activations and
running the down projections. Only the combine reads the host answer.

With the switch on, the same stream finishes any PCIe fetch and its gate/up, then runs
the original quantization and down kernels into the existing per-stream scratch. The
same `wait_seq` and system fence still precede `mx_combine_kernel`. The plan, per-pick
order, optional CPU contribution and final shared addition are unchanged. Both halves
keep their dynamic CUDA graph annotations. No extra VRAM, stream, host sync or compute
launch is needed. Prompt, multi-row, tensor-parallel, host-free, mixed-helper lead and
zero-copy no-wait paths retain their scheduling. `MAYA_DS4_MOE_LATE_PART` requires a
tensor-parallel group and has no effect at `--tp 1`.

The potential saving per eligible layer is at most the smaller of the remaining CPU
wait and the GPU quantization plus down time. Expect little gain if PCIe reads dominate
or the CPU usually finishes first. This leaves routing, expert placement and skip
rules alone. Timing-driven placement can still differ between independent runs.

## The apparent 10 ms gap

`prof_line` adds stages 1, 8, 9 and 10 for attention. `prof_collect` previously kept
only stages 0 through 5 per GPU, so the GPU lines showed just the output projections.
The omitted HC entry/Engram, input projections and attention core explain the roughly
14.6 − 2.2 − 2.2 = 10.2 ms discrepancy. The GPU lines now include those stages.
The first receiving GPU mark follows the hand-off, so these numbers cannot measure
the transfer itself. I left the Windows submission flush in place because a peer can
spin waiting for a queued flag writer.

On both settings, the gate/up bucket now includes PCIe fetch and streamed gate/up.
The old CPU-wait figure included both. Early down time goes into down + post via
an additional event only when profiling. Compare both settings on this build.

## Verify on the PC

In PowerShell, set `$exe` and `$pack` to the built maya-ds4 executable and Strata
pack directory. Use a valid comma-separated prompt in `prompt.ids` with at least
64 tokens so the first checked step can use graphs. Start with other skip rules off.

```powershell
$run = @('--pack', $pack, '--ids', '@prompt.ids', '--gpus', '0,1', '--tp', '1',
         '--threads', 'on', '--dspark', 'none', '--suffix-draft', '0',
         '--ssd-cache', 'auto', '--ssd-policy', 'lfu', '--reserve-mib', '1024',
         '--max-context', '262144')
$env:MAYA_DS4_HC_FUSE = '1'
$env:MAYA_DS4_ROUTE_FUSE = '1'
$env:MAYA_DS4_MOE_LATE_PART = '1'
$env:MAYA_DS4_RAM_SKIP_W = '0'
$env:MAYA_DS4_DOWN_EARLY = '1'
$env:DS4_PROF = '0'
$env:MAYA_DS4_GRAPHS = '0'
$env:DS4_STREAM_FORCE = $null
& $exe @run --down-early-check 128

$env:DS4_COPY_IDLE = '0'
$env:MAYA_DS4_GRAPHS = '1'
& $exe @run --down-early-check 128
$env:DS4_STREAM = '1'
$env:DS4_STREAM_FORCE = '001111111'
& $exe @run --down-early-check 128
$env:DS4_STREAM_FORCE = $null
$env:DS4_STREAM = $null
```

The check saves one prompt state, decodes greedily with graphs and early down off,
restores the slot, then feeds the same tokens with early down on and graphs as configured.
It disables expert cache swaps and adaptive streaming for the check only. The last run
forces one streamed pick when at least two picks would otherwise go to the CPU.
Look for exit code 0 and `DOWN_EARLY IDENTICAL 128 logit rows`. A byte mismatch
reports the first position. No CPU work or no early projection fails the check.
Require a positive graph launch count for graph coverage and a positive streamed
count for PCIe coverage. The threaded graph gate in this branch requires the literal
`DS4_COPY_IDLE=0`. A zero launch count proves only eager parity.

## Measure steady decode

Repeat with `MAYA_DS4_RAM_SKIP_W=0.10` to test the PC's existing quality setting.
Keep that value and the graph settings fixed within each comparison. With the check
flags removed, the normal adaptive cache and streaming policy run again.

```powershell
$env:DS4_BENCH_REPEAT = '4'
foreach ($v in '0','1','1','0') {
    $env:MAYA_DS4_DOWN_EARLY = $v
    & $exe @run --n 256
}
```

Compare warmed passes 2–4 by median decode tok/s and check the CPU and streamed
expert counts. For a separate timing breakdown use `DS4_PROF=1` and
`MAYA_DS4_GRAPHS=0`. Profiling adds overhead.

## Local verification

Passed `git diff --check` and the PCIe, cache swap and lane wave host tests. Temporary
C++ harnesses checked CLI syntax with CUDA declarations stubbed, launch ordering
for MXFP4 and IQ including streamed picks and fallback paths, and the logit checker's
success and failure cases including a signed-zero bit change. CUDA compilation,
actual model parity, graph replay and throughput remain unverified here.

## Round 2

**Try `MAYA_DS4_STORE_ROUTE=1` with DOWN_EARLY still on.** It defaults off.
The round-1 PC runs confirmed eager parity for 128 rows and suggested a roughly
6% gain. Neither run exercised graphs. At 34.7 tok/s a token takes 28.82 ms.
Reaching 45 tok/s requires saving another 6.60 ms. I expect a smaller gain from
routing alone. No post-DOWN_EARLY stage measurements or round-2 PC runs are available yet.

### Earlier publication

The service thread can already start before the shared expert. In `layer`, the GPU
publishes the request, runs shared gate/up and down, runs resident and any streamed
gate/up, and with DOWN_EARLY completes routed down before waiting for the reply.
X_EARLY moves the input copy into the gate launch. It still waits for the guesses.

With the RAM store active and STORE_AHEAD off, `ahead_ask` records predictions
for covered layers but issues no reads for them. The fused router still computes
the next gate and its top picks. STORE_ROUTE drops that work for eligible one-row
decode steps, copies x beside the current gate dots using the X_EARLY blocks, and
publishes directly from the current routing block. The request has both guess
counts zero, so the service thread also skips the prediction bookkeeping and the
next layer's rank scan. Lookahead counters will fall. The mailbox slot is dynamic
on graph replay. The system fence before the sequence store remains in place.

This saves up to **38 next-gate products, 38 prediction blocks and 38 standalone
publish launches per token** on a contiguous 20/20 split with ROUTE_FUSE=1 and
PUB_FOLD off. The last layer on each device has no next gate on that device.
The current gate uses the same dot products, top-k, weights and plan. No expert
is removed by the switch. Requests with all picks in VRAM can pay for an unused
x copy. Uncovered destinations, store prefetch, helpers, TP groups, prompts and
multi-row windows keep the original path.

### What the wait measures

Use `DS4_PROF=1` with graphs off. The new MoE line splits stage 11 (FFN entry
through router publication) from 2 (shared), 3 (resident gate/up) from 6 (PCIe
fetch, including its own waits, plus streamed gate/up), and 7 (early down) from
5 (remaining MoE and post). The six summary columns fold these back together.
Stage 4 on the target path is the remaining response wait including the wait
kernel and fence. The TP late wait now has marks around the actual wait as well.
Multi-row kernels can still contain an internal wait counted in stage 5.

The CPU line counts mailbox requests and how many needed CPU work. It times
service from observing the request to just before publishing the response.
The expert portion includes store lookup, demand reads and CPU computation.
Other service includes filtering, lookahead, PCIe planning and the weighted sum.
Store read wait is a separate overlapping counter. Do not add host and GPU times.
Compare stage 11 and total time even if stage 4 stays flat. Moving publication
earlier also moves the following GPU work earlier.

Workers already spin 20 ms by default and check the clock every 256 spins.
The service thread spins for 2 ms before short sleeps. The average layer at
34.7 tok/s takes about 0.72 ms, so routine wakeups are unlikely, though long
gaps can still sleep. RAM_SKIP_W alone uses weights, with no working-set query.
DISK_SKIP_W can test residency. PCIe planning also samples mapped pages on a
store miss, while a store hit bypasses those probes and the CPU matrix prefetch.
I kept those decisions and the spin policy unchanged.

### CUDA graphs on Windows

The listed turbo environment runs eager. With two GPUs and threads on, the
default copy-idle events exclude graphs even at TP1 and even with expert swaps
disabled for the check. Set the literal `DS4_COPY_IDLE=0` to remove those events.
This changes cache copy scheduling, so benchmark it separately. The old log
doesn't establish whether a run with that override failed later in capture.

I found another obstacle on Windows. The hand-off's `xfer_put` called
`cudaStreamQuery` during capture and also during the launch-suppressed fill.
The query now runs after each real multi-GPU graph launch. Eager hand-offs
still flush. A journal mismatch now lets every peer instantiate before any
capture runs. Threaded runs also respect the usual exclusions, including
profiling, X_EARLY and window streaming. STORE_ROUTE handles its own dynamic
input destination and does not require setting X_EARLY.

Look for `first CUDA graph replay` and check for any later disarm. The debug
log shows journal entry counts by member. A successful two-GPU window normally
takes two graph launches. First launches count toward launches only. The two
logit checks now require at least one reused window and no disarm when graphs
are requested on CUDA. A zero-launch run can still verify eager parity by
setting GRAPHS to 0 explicitly.

### PC checks and timing

Use the PowerShell `$run` array above with a prompt of at least 64 tokens.
Keep HC_FUSE, ROUTE_FUSE and DOWN_EARLY at 1. Start with other quality switches
off. The check freezes VRAM placement and turns off adaptive streaming just for
that process. It restores one prompt state, feeds the same tokens, and compares
the complete logit rows with STORE_ROUTE off and then on. It fails on an unused
path or no CPU experts.

```powershell
$env:MAYA_DS4_RAM_SKIP_W = '0'
$env:MAYA_DS4_STORE_AHEAD = '0'
$env:MAYA_DS4_STORE_ROUTE = '1'
$env:MAYA_DS4_X_EARLY = '0'
$env:DS4_STREAM_FORCE = $null
$env:DS4_PROF = '0'
$env:MAYA_DS4_GRAPHS = '0'
& $exe @run --store-route-check 128

$env:DS4_COPY_IDLE = '0'
$env:MAYA_DS4_GRAPHS = '1'
& $exe @run --store-route-check 128
$env:MAYA_DS4_RAM_SKIP_W = '0.10'
& $exe @run --store-route-check 128
```

Require exit 0 and `STORE_ROUTE IDENTICAL 128 logit rows`. For a refusal use
`MAYA_DS4_GRAPHS_DEBUG=1` on a short check. For fixed PCIe coverage repeat
with `DS4_STREAM=1` and `DS4_STREAM_FORCE=001111111` and require streamed picks.
Remove both overrides and debug before timing.

First compare STORE_ROUTE 0/1 with GRAPHS off and COPY_IDLE unset. Then compare
GRAPHS 0/1 with COPY_IDLE fixed at 0. Keep RAM_SKIP_W at 0.10 and DOWN_EARLY on.
Use the same two warm-ups and five stories, alternating settings and comparing
medians of the last three across pairs. Track CPU experts, streamed picks, store
misses and free VRAM. Profile separately because the events perturb these timings.

### Local verification

The host store, PCIe, lane wave, cache swap and pool tests passed. Temporary C++17
harnesses checked CLI syntax with CUDA declarations stubbed, one-gate grid and
input-copy bounds, publication and stale count clearing, graph exclusions and
Windows submission order, stage totals, and logit comparison failures including
signed zero and missing replay. These simulations do not validate device memory
ordering. CUDA compilation, model parity, WDDM replay and throughput need the PC.

## Round 3

**Byte 44 was uninitialized padding.** In the 104-byte x64 `Finish`, `quant`
occupies bytes 40–43 and `dst` starts at 48. There is a second four-byte gap
at 68–71 between `dst_f16` and `pdst`. The kernel reads neither gap.
`graphs::detail::stage` copies the whole argument, so different stack contents
can trip `graphs_audit` even when every field agrees.

`finish()` already sets `graphs::Dyn`. The audit compares two traversals of
the **same** window. On later windows `graphs_refill` updates the node with
the new position and destinations. Both checks and updates stay in place.

I replaced the gaps with zero-initialized integers in `Finish` and did the
same for the other padded dynamic arguments on this decode path (`Rows`,
`AttnRows`, `RoutePair`, `Xfer`, `MxArgs` and `iq::Args`). Only `Finish` was
reported on the PC. This keeps all original offsets and kernel arithmetic.
Graphs remain opt-in with `MAYA_DS4_GRAPHS=1`.

### Origin and local checks

A temporary C++17 host test used the staging, journal, finish wrapper and
audit code from `9bc50cec`, before DOWN_EARLY and STORE_ROUTE. Constructing
`Finish` in storage prefilled with `00` and `f7` reproduced the exact argument
3, byte 44 mismatch. The gap at 68 differed too. The bug predates both
switches and can surface without Windows, a layer split or multiple threads.

With the fix, the same test passed at GCC `-O0`, `-O2` and `-O3`. A deliberate
`pos` change still failed the audit at byte 16. The stubbed graph update
received the new position for both packed and unpacked finishes. Host layout
checks confirmed unchanged sizes, alignments and every original field offset
for all seven structs. PCIe, lane wave, cache swap and `git diff --check` passed.
CUDA compilation, WDDM replay and model parity remain unverified here.

### Verify on the PC

Rebuild and use the two-GPU `$run` above with at least 64 prompt tokens,
HC_FUSE and ROUTE_FUSE on, RAM_SKIP_W and DS4_PROF at 0. Check the original
failure first, then isolate graphs with both optimizations off.

```powershell
$env:DS4_COPY_IDLE = '0'
$env:MAYA_DS4_GRAPHS = '1'
$env:MAYA_DS4_DOWN_EARLY = '1'
$env:MAYA_DS4_STORE_ROUTE = '1'
& $exe @run --down-early-check 128
& $exe @run --store-route-check 128

$env:MAYA_DS4_DOWN_EARLY = '0'
$env:MAYA_DS4_STORE_ROUTE = '0'
& $exe @run --graphs-check 128 --n 0
```

Require exit 0, `first CUDA graph replay` and no disarm in each run. The first
two must report positive replayed windows and `IDENTICAL 128 logit rows`.
The last compares greedy tokens only (`GC IDENTICAL 128 128` for a full run,
fewer if the model reaches EOS early).
