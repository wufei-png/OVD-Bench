# Path02 · CPU preflight stop

December 30, 2026. Path01 remains invalid. Path02 stopped before the
synthetic probe because the assigned GPU's local NUMA node failed the
inherited CPU-idleness preflight. No endpoint measurement is available.

The [amended protocol](PATH02_PROTOCOL.md) and input identities were committed
at fed48d9 before the single allocation attempt. Remote SHA256 checks passed
before allocation and after release. Twelve existing offline tests passed.
The revised monitor and two-level perturbation analysis have no new live
execution evidence because acquisition stopped at CPU preflight.

Before allocation, the four lowest three-second physical-core busy tick sums
(including SMT siblings) were 9, 9, 10, 10 on NUMA 0 and 10, 10, 13, 13 on
NUMA 1. After allocation, the selected GPU was local to NUMA 1 and the
four lowest sums were 16, 17, 19, 19. The inherited runner requires each
sum to be strictly below 15. This is a conservative preflight threshold
chosen in path01, with no measured relationship to the 0.20 ms A/A gate.
It does not establish actual interference during endpoint inference.

The scheduler assigned one full L4, 23,034 MiB and 100 units with the
expected image identity. The preflight rejected CPU availability before
starting the monitor or sample collector. No probe, A/A, Host Trace or
GPU Trace was executed. The default power behavior, stability and critical
path remain unresolved. The driver performance query on the host did not
expose a cumulative SW Power Cap reason counter. No run-specific power
time series exists.

Request through confirmed deletion took 8.908 seconds (0.002474 L4 h),
within the additional 1,380-second cap. Exit allocation matched the
original UID and device allocation, had zero restarts and no GPU compute
processes. The post-release scheduler snapshot contained no owner of the
assigned device, and device memory use was 0 MiB. The private logs and
allocation evidence are retained locally. See [receipt](results/path02/receipt.json).

No retry was made. No model or mechanism is selected. The historical
overflow caveat and confirmation-set independence stand. A future
diagnosis would need a suitable CPU window or a prospectively revised
CPU availability criterion based on measured interference.
