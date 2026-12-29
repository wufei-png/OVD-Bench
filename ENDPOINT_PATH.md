# Exact B=1 endpoint critical path

Phase 1 approved December 29, 2026, with a 1,440 s allocation cap.
No candidate selected. Implementation and confirmation require a later decision.
Base 60eb3c767a49a487cf597e016d454475328876df. Freeze this protocol, tools,
input seals and analysis before acquisition. Freeze one subsequent implementation
and comparison manifest before confirmation. Keep discovery logs and decisions
even on a null result.

## Population and controls

Use [endpoint01](V1_17_ENDPOINTS.md) revision 10cb6545d4efb105943897353a1a3429dc64c3ac,
[inputs](results/endpoints/inputs.sha256), [archive identity](results/endpoints/provenance.json)
and [placement](results/endpoints/placement.json). Check the private complete.json
against provenance and each used quality NPZ against complete.json. Mount read-only.
Use manifest blocks 0,1 (first 80) for all discovery, 2–124 (4,920) exclusively
for confirmation timing. Never use historical timings to rank paths. Preserve both
native rejections. No threshold, cap, graph, text, precision or policy search.

Reserve one full exclusive L4, driver 570.133.07, frozen container, ORT 1.20.2
CUDA HEURISTIC, TF32 disabled in environment and provider, intra-op 4, FP32
B=1 1280², original 80 ordered prompts and each model's own text. Pin the same
four physical CPU cores, set BLAS/OMP threads to one. Record CPU topology,
affinity, NUMA, power limits, clock policy, available disk and RAM, UUID,
allocation and restart counters before and after. Seal sources including imported
helpers, binaries, placement, input inventory, environment, tool versions and
commands externally with STUDY_SEAL. Verify original file digests against the
frozen checkout. Use distinct empty run directories and STUDY_UUID.
Monitor externally at 1 Hz with monotonic timestamps, processes, CPU load,
RSS, GPU memory, utilization, clocks, temperature, throttling and bus activity.
Keep monitor off benchmark cores. Invalidate on a gap >2 s, restart, device
change, throttling, competing CPU/GPU/bus work, artifact or placement drift,
missing calls, nonfinite or invalid output, or <10 GiB free. Preserve first
failure. No cherry-picking calls or retries after seeing latency.

## Two nested clocks

One synchronous caller, no queue. Start at local JPEG request admission.
Include PIL preprocessing, contiguous tensor, bind on a warm identical-text cache
hit, synchronized upload, host-ready final and val_score.restored through clipped
original-image boxes and category IDs. Exclude guards, hashes, logging and scoring.
Endpoint clock uses perf_counter_ns immediately after backends.upload returns
through Runtime.final(workspace) at inclusive FP32 .15. No extra fence. Record
caller wall and process CPU separately. This caller workload reprocesses each
JPEG, unlike endpoint01's staged block. Compare only within the new run.
Log and validate every warm-up and measured return against archive bytes,
candidate count and restoration outside both clocks before workspace reuse.

## Discovery

Use the [sealed identities](results/path/inputs.json). Select the four least
busy distinct physical cores on the assigned NUMA node using a three-second
preflight, counting sibling activity. Pin the external monitor elsewhere.
Require 100 scheduler units, one UUID with a single owner, no foreign device
process, matching image digest and zero restarts. Check per-second CPU ticks
including siblings, benchmark process ticks and scheduling delays, NVML PCIe
throughput, thermal and power flags. Review any sustained foreign load or
unexplained traffic before interpretation. Sampling cannot exclude short bursts.
The watchdog ends the pod by 1,320 s with release margin. Include probe,
collection, A/A analysis and release in the allocation budget.

Use the frozen staged environment with model, model/native and tools on
PYTHONPATH. Build the CUDA 12.1 activity library before staging. Run each
command as a fresh process. Stop immediately on failure. The gate returns
2 for insufficient precision. Both trace commands independently recheck
the A/A receipt, data, stability, device and seal. Run offline trace checks
after releasing the device.

```sh
g++ -shared -fPIC -std=c++17 -O2 -Wall -Werror -I/usr/local/cuda/include tools/endpoint_activity.cpp -L/usr/local/cuda/lib64 -lcupti -o activity.so
python tools/endpoint_trace.py
python tools/endpoint_discovery.py aa aa01 archive
python tools/endpoint_path.py aa01
python tools/endpoint_discovery.py trace host01 archive --aa aa01
python tools/endpoint_discovery.py trace gpu01 archive --aa aa01 --gpu-trace
```

Before A/A, verify CUPTI activity capture using a synthetic v8s scan and
4-byte count read, with a real stream, correlated API calls and ordered device
timestamps inside the host interval. Use CLOCK_MONOTONIC for CUPTI and Python.
Bracket a device sync at both boundaries of each capture outside the workload.
Require matching API records inside both brackets. Abort on dropped records.
Record per-stage thread CPU timestamps in trace passes for scheduling context.
Trace evidence must establish which device work actually overlaps a host wait.

- A/A uses identical objects, no internal probes. Three fixed cycles per model,
  each two rounds of 2 blocks × 2 labels × (3 warm-ups + 40 calls).
  Reverse AB/BA across blocks and rounds and rotate initial model and label by
  cycle. Warm on slots 0–2. Exclude warm-ups. Publish all per-round P95s,
  cycle pooled A−A′ P95 gaps and round shifts pooled over labels.
  Flag insufficient precision if at least two of three absolute cycle gaps
  exceed 0.20 ms or at least two absolute round shifts exceed 0.20 ms
  for either model. Report isolated excursions. No repeat-until-stable,
  subtraction of A/A noise, pilot significance test or use as a speed estimate.
- Both trace passes use two repeats per model, 80 requests each plus three
  warm-ups per block. Trace mirrors production calls with host timestamps.
  Keep placement profiles separate. Align start_ns to tracer monotonic time
  using paired host markers at capture boundaries. Match thread, context,
  stream, correlation ID and call order. Verify actual ORT and filter stream
  identities in the trace before recording CUDA events on those streams in a
  separate diagnostic replay if supported. Query events after host readiness.
  Never substitute default-stream events or switch ORT providers to expose a
  stream. Record unavailable event/counter coverage. Require independent
  kernel/API trace evidence for GPU attribution. If an unknown dependency
  could change selection, stop as unresolved.
- For v8s follow run_with_iobinding, synchronize_outputs, run_open mode 6,
  scan into mapped host rows, blocking count copy, original-index sort and
  stable class-aware .45 CPU NMS. For 26s follow both CUDA TopK operations,
  synchronization, output.numpy(), full 300-row validation and conversion.
  Use CPU stacks or separate scoped probes to split allocation, validation,
  sort and conversion when needed. Compare trace and host-only distributions
  by repeat, block, count and tail request. Record actual PCIe counters with
  scope if available. Label 4+28C and 7,200 bytes as useful payload estimates.
- Reconstruct dependencies backwards from host readiness. For a blocking
  call charge outstanding compute once, then exposed transfer and residual
  idle wait. Count launch gaps only with runnable work and an idle dependent
  stream. Treat mapped writes inside scan as part of scan unless independently
  isolated. Exclude overlap, descheduling and required compute from removable
  slices. Maintain a reviewable ledger of producer, consumer, stream, timestamps,
  evidence and reason per slice. Host envelopes alone cannot establish removability.
  Bind each exclusive.json to calls.jsonl SHA256 in field sha256. Supply requests
  in log order excluding warm-ups, each with key from endpoint_path.calls and
  spans of [start_ns,end_ns,mechanism] relative to endpoint start. Use an empty
  list for a verified zero. Reject missing evidence, out-of-window or overlapping
  slices. Retain the source ledger and independent trace review with the file.

## Decision after both models

Freeze mechanism names before inspecting traces (dispatch gaps, exposed excess
sync, mapped scan/return, host location sort, NMS, ranked readback, ranked
validation/conversion). Split mixed envelopes before attribution. For each
mechanism and repeat compute H = P95(T) − P95(T − s), linear percentiles,
where s is the sum of its exclusive removable slices on that same call.
Keep zero-cost calls. Report both repeats, including tail membership changes.
Never add stage percentiles or subtract trace durations from unrelated A/A calls.

1. Invalid runs stop. A/A instability, material probe perturbation (both
   traced repeats shift endpoint P95 by >0.20 ms from corresponding host-only
   repeats), ambiguous dependencies or inconsistent ranking stop as
   **insufficient resolution**. Request a new measurement design before more
   GPU work. This outcome leaves optimization potential open.
2. With complete stable attribution, if even the larger repeat H for every
   feasible mechanism is ≤0.20 ms, close as **insufficient observed headroom**
   on these blocks. Record compute dominance or lack of an exact feasible
   change separately. H is an optimistic pilot estimate, not a population bound.
3. Require the same unique largest feasible model/mechanism in both repeats,
   H >0.20 ms each time and a documented conservative allowance for new work
   leaving >0.20 ms each time. Recompute with per-call charges for launches,
   copies, validation, waits and fallback. Unknown charges or a threshold
   straddle are inconclusive. Select at most this one change. No runner-up.
   A compact 26s return qualifies only for exposed readback, with ordered
   prefix, count, overflow flag, all-tail validation and full original buffer
   fallback before reuse. Freeze capacity and fallback before testing.
   The disclosed historical .15 counts are 31 rows maximum on discovery,
   155/5,000 above 32 and 16/5,000 above 64. Zero pilot overflows cannot
   justify zero cost. Use synthetic forced overflow with full-buffer reuse
   and conservatively charge the worst incremental fallback on every pilot
   request for screening. Unknown cost is inconclusive. No capacity tuning,
   timing, row-level inspection or resampling of the 123 confirmation blocks
   for this decision. Include observed full fallback costs at confirmation.

## Conditional confirmation

Exercise empty, sparse, crowded, FP32 .15 and adjacent values, ties, invalid
tails, exact capacity, overflow and repeated alternating buffer reuse. Compare
error behavior as well as success. Before timing run both arms on all 5,000
images including discovery. Check archive and each other for ordered FP32
bytes, shape, scores, labels, location/rank and boxes. Audit v8s winner values,
lowest-label ties, index order and suppression parents or 26s all 300 ranked
rows, multi-label order and retained prefix. Replay restored rows, per-class
maxDets 100 trimming, crowd/ignore flags, matched GT IDs and unmatched
detections at .50/.75 with the frozen evaluator. Require exact agreement.
Save first discrepancy and stop. Guard every subsequent output including
warm-ups and fallbacks. Include all fallback costs in both clocks.

Use endpoint_path.paired_groups(range(2,125)), A reference, B change, two
rounds, same image order, first three warm-ups per arm/block. Across rounds
123 first positions each, 123 AB and 123 BA within-block transitions.
No probes. Publish per-round and pooled P50/P95, request-wise paired
difference P50/P95 and mean, serial throughput (calls/summed seconds per
clock), fallback rate, CPU time, peak sampled GPU memory and RSS.
Use endpoint_path.paired_interval on signed int64 ns [arm,round,block,slot]
for each clock. Resample 123 paired blocks with replacement 10,000 times
(NumPy 1.26.4 default_rng seed 12901), keeping both rounds and arms together.
Report marginal percentile 2.5/97.5 bounds.

Pass only with exact parity, lower bound of pooled endpoint P95(A) − P95(B)
strictly above 0.20 ms, positive endpoint saving in each round, caller saving
lower bound ≥−0.20 ms and each round caller regression ≤0.20 ms. Approved
resource limits are ≤256 MiB additional peak GPU memory and ≤512 MiB
additional peak RSS versus reference in matched isolated single-arm resource
replays of the two pilot blocks (same session count, warm-ups and sampling).
No absolute 20 ms claim. On any failed or inconclusive gate retain reference
and end comparison. Report a CI crossing the floor as inconclusive for useful
speedup. No tuning or extension on confirmation images.

## Cost and offline reproduction

Planning ranges assume staged inputs, 32 GiB available host RAM, one reserved
L4, no queue, transfers, development or retries. Reforecast from pilot RSS,
scratch and actual elapsed time before confirmation. Historical scale was
0.56 L4 h for 31,500 calls including checks. Per-call JPEG work and tracing
increase that baseline.

| Phase | Calls | L4 wall h | CPU analysis h | Extra GiB |
|---|---|---:|---:|---:|
| Discovery | 2,064 A/A + 344 host + 344 GPU + 6 placement, allow one 344-call event replay | 0.15–0.40 | 0.5–1.5 | 2–6 |
| Conditional | 10,000 parity + 19,680 timed + 1,476 warm + 172 resource, plus fixtures and placement | 0.75–1.75 | 0.5–1.5 | 3–8 |

CPU-only checks from repository root with NumPy 1.26.4

```sh
python tools/endpoint_path.py
PYTHONPATH=model:model/native:tools python -m unittest test_endpoint_path test_endpoint_results
```

[Historical rows](results/endpoints/times.csv) reproduce 18.6810465 and
21.73442815 ms pooled P95. Pair adjacent nonoverlapping blocks starting at 0,
omit the last unpaired block only for this check. Absolute round P95 gaps
exceeded 0.20 ms in 23/62 v8s and 17/62 26s windows (medians 0.1724 and
0.1273 ms, first window 0.2236 and 0.3796 ms). These are historical round
comparisons under the cross-model schedule. New A/A uses the same implementation
in both positions. Offline tests use mock device calls and real CPU decoders.
Private archive, placement, tracer, stream events and isolation require the
authorized hardware run.
