# Path03 discovery amendment

One allocation attempt, maximum 1,320 seconds from request through release.
Retain path01 and path02 verdicts. Apply PATH02_PROTOCOL.md and ENDPOINT_PATH.md
except for this CPU availability amendment and stricter paired analysis.
Runner work deadline 1,190 seconds from process start; pod deadline 1,240 s.
No repeated selection windows or allocation attempts.

Before requesting a GPU collect three consecutive two-second CPU occupancy
windows with physical-core and SMT topology from sysfs. After allocation
check PCI NUMA node, actual container affinity and topology; wait exactly
three seconds then sample three two-second windows. Eligible groups contain
every online sibling in the allowed CPU set and exclude monitor/system
cores 0,1,2,64,65,66. Rank by maximum busy fraction, then sum, then CPU ID.
Reject a core group if majority capacity (>=50%) is busy in at least two
windows. Select four distinct local groups, pin one logical CPU per group
for every process. Record all windows, including raw historical busy-tick
equivalent; no <15 tick rejection. No reselection. This availability rule
uses majority occupancy, independently of the previous 16–19 tick readings.

During inference sample the selected physical cores (both siblings), subtract
the owning cgroup's per-CPU usage from host busy ticks, and record thread
schedstat wait and CPU quota throttle counters including ancestors. Stop
on >=20% residual physical-core occupancy or >=5% wall-time thread runnable
wait in three consecutive same-process one-second intervals, or any increase
in CPU throttled time in a same-process interval. These are conservative
interference screening rules, not estimates of latency cost. Record transition
intervals as uncovered; if active workload lacks sufficient same-process
coverage (less than three intervals per phase), or residual contention could
affect selection, stop as insufficient evidence. No subtraction from endpoint
latency. Preserve raw samples; check exit ownership even on failure. No automatic
stop for software power cap. All other path02 environment guards stand.

Run the original A/A gate immediately, followed by traces only on pass.
Validate receipt mode, GPU trace flag, same device, seal and placement, log digest,
schedule, monotonic phase order, and request identities/counts. Compare Host
to each A/A cycle and label using exact model, repeat, block, image and slot
keys; report P05/P50/P95 and mean paired differences, and signed P95 shifts.
Compare GPU to Host identically. Original two-repeat 0.20 ms perturbation
gate applies to median cycle pooled P95 shifts and GPU vs Host shifts.
Any ambiguity sufficient to change selection stops. Report power/clock
coverage and chronological changes before evaluating headroom. Retain all
evidence. Do not implement a candidate or access confirmation images.
