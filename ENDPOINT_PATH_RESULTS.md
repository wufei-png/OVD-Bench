# B=1 discovery path01 · stopped during A/A

**Retain both reference paths.** On December 29, 2026, the L4 monitor observed
an active software power cap during the first A/A group. The [frozen invalidation
rule](ENDPOINT_PATH.md#population-and-controls) stopped acquisition. No complete
A/A pair, stability verdict, production trace or removable-cost estimate exists.
The 0.20 ms question remains open for both models. No candidate was selected.

## Evidence and scope

- Protocol and tools at `a0e1e2e`. [Final inputs](results/path/inputs.json)
  at `bd223f4` include the standalone Python 3.10.20 files checked against
  endpoint01. The private staging seal covered 8,249 files and verified again
  after release. Only discovery images and their archive records were staged.
- One full L4 (23,034 MiB), driver 570.133.07, one scheduler owner, four pinned
  physical cores on the local NUMA node, separate monitor cores. ORT 1.20.2
  CUDA, HEURISTIC, TF32 disabled, FP32 B=1, 1280², 80 prompts, inclusive .15.
  Independent profile replay matched [original placement](results/endpoints/placement.json),
  including 64 and 102 CUDA convolutions and both 26s TopK operations.
- [Monitor](results/path/monitor.csv) samples 0–10 recorded at most one compute
  process, checked against the owning pod. Maximum completed sample gap
  1.000073 s. The next GPU reading reported SW Power Cap active, 1,965 MHz,
  45 °C and 46.24 W, with hardware slowdown, software thermal slowdown and
  hardware brake inactive. The default and current configured limits were
  72 W. The event flag triggered invalidation. A single power reading cannot
  establish the event duration or its effect on latency.
- The monitor raised before recording that sample's timestamp or collecting
  its PIDs. Those cells are blank. Its shared `overlap` sentinel also trips
  the generic device-isolation guard on a power event. No foreign PID was
  observed in completed samples. Monitoring ended before final restart and
  ownership checks. Post-release checks found the pod absent, no allocation
  for the UUID and 0 MiB used.
- The collector checks isolation at group boundaries. It wrote 3 warm-ups
  and 40 v8s A returns from cycle 0, round 0, block 0. Each passed inline
  input hash, ordered FP32 byte, count and restoration checks. Offline replay
  verified schedule, candidate counts and final sizes and independently
  decoded both frozen references on all 80 images. There was no B group
  or 26s A/A call. The log lacks a completion receipt. All 43 calls are
  excluded from latency analysis. The A/A stability gate, Host Trace and
  GPU Trace for production endpoints were never reached.

## Tracer preflight

The [synthetic trace](results/path/smoke.json) uses a single accepted location,
the existing GPU filter and a 4-byte count read. Both bracketing sync records
land inside their host markers. The scan and read share a CUDA stream and
each links to its own host API by correlation ID. Times are ns relative to
the first marker. Device identifiers and kernel symbol details are omitted.

| Measurement | µs |
|---|---:|
| Host cudaMemcpy interval | 21.212 |
| Scan kernel inside that interval | 1.085 |
| D2H count copy | 0.960 |

These intervals overlap. Time outside the kernel and copy includes unresolved
API and scheduling costs. None of this synthetic interval is credited toward
endpoint savings. The production dispatch, readback, sort, validation and NMS
hypotheses remain unranked. The historical overflow caveat for compact returns
in the [decision rule](ENDPOINT_PATH.md#decision-after-both-models) still applies.

## Allocation ledger

[Receipt and evidence hashes](results/path/receipt.json). Elapsed from each
scheduler request through confirmed deletion, including setup failures.

| Attempt | Seconds | Outcome |
|---|---:|---|
| Preflight 1 | 5.807 | Image lacked a system Python. Staged and sealed the original interpreter. |
| Preflight 2 | 13.996 | Probe could not create its output directory. Corrected staging ownership. |
| Preflight 3 | 8.216 | Insufficient idle CPU cores. Released before the probe. |
| path01 | 21.740 | Synthetic probe passed. Power event invalidated the first A/A group. |
| Total | 49.759 | 0.01382 L4 h of 0.40 h. |

No retry followed the first acquisition. A future run requires a new approved
measurement plan. Preserve the original stop and record the triggering sample
before aborting, including its monotonic time and process attribution.
