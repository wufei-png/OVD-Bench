# Path03 · stopped on sustained CPU competition

Retain path01 and path02 verdicts. Path03 passed CPU availability preflight,
allocated an exclusive L4, and passed the synthetic CUPTI probe. During A/A,
three consecutive intervals exceeded the frozen residual CPU occupancy
threshold. The run stopped, released the device, and produced no full A/A
gate or production trace. No candidate was selected.

## Evidence

Protocol and tools froze at dfd8ce0 with private seal
65165d5336e02aa71170510f3c145d50664a239fec80cd799aa33746929695b0.
The remote file seal passed both before collection and after release.
The scheduler assigned one 23,034 MiB L4 with 100 units and zero restarts.
GPU PCI NUMA was 1. After the three-second stabilization and fixed three
two-second observation windows, the selected logical CPUs were 34, 53,
63 and 61 with physical sibling groups (34,98), (53,117), (63,127),
(61,125). No reselection occurred.

The collector recorded 731 returns, including 51 group warm-ups.
Both models completed cycle 0, and 26s completed the first group of
cycle 1. Each logged call passed inline reference bytes, counts, restoration
and input checks. Offline replay checked ordering, final byte counts and
both reference decoders over all 80 discovery images. There is no completion
receipt. All partial A/A timing is excluded from the stability decision.
The original three-cycle gate was never reached.

The synthetic trace contained nine CUPTI records and passed timestamp
alignment checks. [Monitor](results/path03/monitor.csv) has 60 samples,
49 same-process CPU interference intervals, maximum sample gap 1.000053 s,
and 49 sampled active SW Power Cap flags. These flags did not cause rejection.
The NVIDIA performance query did not expose cumulative SW Power Cap time.

## CPU stop

The host busy-tick and owning-cgroup per-CPU accounting were recomputed
offline from the raw monitor. The last three intervals on physical group
(34,98) showed residual occupancy 40.50%, 52.50%, and 50.00% of its two
logical CPUs, all above the frozen 20% threshold. Corresponding maximum
thread runnable wait fractions were 0.00215%, 0.00153%, and 0.00246%.
No throttle increment occurred in these intervals. The trigger sample
preserved monotonic time, GPU process and scheduler ownership, and the
specific reason before activating the stop guard. All sampled compute
processes belonged to the assigned pod. Residual CPU accounting is an
occupancy estimate and does not identify an outside process or establish
its causal effect on endpoint P95.

The revised perturbation analysis passed offline tests, including exact
0.20 ms boundary, identity mismatch and unstable A/A rejection. It could
not run on this incomplete acquisition. Host/GPU Trace and candidate
selection remain unresolved. Confirmation inputs were not accessed.

## Allocation

Request 9.090 s, confirmed release 85.902 s on the runner clock,
for 76.812 seconds of the 1,320-second limit. Exit UID and allocation
matched, with no restarts or remaining GPU compute process. Post-release
scheduler snapshot had no owner of the device and memory usage was 0 MiB.
Private logs are retained locally. [Receipt](results/path03/receipt.json).

No repeat attempt. Retain the reference implementations. The run provides
a concrete CPU availability failure during actual endpoint workload, despite
passing initial selection. Neither measurement precision under stable
conditions nor possible savings can be determined from the partial A/A.
