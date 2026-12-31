# Path02 discovery amendment

Approved December 30, 2026. Preserve path01 invalidation and its evidence.
Apply ENDPOINT_PATH.md except for the following prospective amendments.
One allocation attempt, at most 1,380 seconds from request through deletion;
work deadline 1,260 seconds from runner start and pod deadline 1,300 seconds.
Use the same artifacts, first 80 images, schedule, three warm-ups per group,
fresh processes and parity guards. Warm-ups remain excluded from analysis.
No clock or power control changes. Measure at default and current 72 W.

Record software power cap as workload state without excluding any requests.
Stop for hardware or thermal slowdown, configuration drift, restart, foreign
GPU process, monitoring gap over two seconds or loss of allocation. Record
monotonic sample time, process ownership and reasons before setting the guard.
Check ownership every sample and on exit, and confirm deletion on failure too.
Collect one-second GPU state, CPU and PCIe samples, and boundary performance,
power and clock snapshots. Report cumulative power-cap duration if exposed
by the driver; otherwise report sampled flags and the unsupported counter.
Sampling does not establish per-request power state or exclude transient load.

Immediately apply the original A/A gate unchanged. For each model, repeat
and input compare Host Trace endpoint P95 to each of the three A/A cycles
(each cycle pools both labels in that repeat), and GPU Trace to Host Trace.
Report signed P95 shifts and paired request differences. Both trace processes
use the same schedule and boundary, with CUPTI as the only added probe.
Do not subtract those shifts as removable cost. A systematic shift exceeding
0.20 ms in both repeats for either comparison (Host versus median cycle P95,
GPU versus Host), or uncertainty sufficient to change selection, stops
at insufficient evidence. Compare chronological block P95, active sample
clock, power, power-cap fraction and CPU contention across phases and repeats.
A systematic clock shift over 5% among active samples, unexplained systematic
latency shift, or ambiguous attribution that could affect the decision stops
selection. Sparse monitoring coverage limits interpretation. No power-based
sample filtering. Original headroom and overflow rules and formal acceptance
parameters stand. No candidate implementation or confirmation in this run.
