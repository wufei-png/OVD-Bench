# OVD-Bench roadmap

**January 1, 2027.** Keep both reference endpoints. Pursue single-request attribution and B=1 service goodput independently. Close the current vocabulary screen. This is a plan only. Freeze each new protocol, artifacts, analysis, budget and stopping rules before collection.

[Experiment index](EXPERIMENTS.md) · [Deployment guide](DECISIONS.md) · [Archive replay](REPRODUCE.md#frozen-archive-replay) · [Previous plan](https://github.com/wufei-png/OVD-Bench/blob/60eb3c767a49a487cf597e016d454475328876df/ROADMAP.md)

## Completed evidence

| Study | Decision | Revisit only if |
|---|---|---|
| [v1.16 paired](PAIRED.md) · [review](V1_16_REVIEW.md) | One unused zero fill changed 96 GT decisions at .15 / .50 with K=1. All three TensorRT batch sizes preserved final records within each tested plan. | A proposed optimization changes an input, plan or decision, or a workload makes a different batch size useful. |
| [v1.17 native comparison](V1_17_PROTOCOL.md) | [v8s D64](V1_17_D64.md) and the [26s deployment holdout](V1_17_HOLDOUT.md) rejected interchangeability. The [drift](V1_17_DRIFT_RESULTS.md) and [score diagnostics](V1_17_SCORE_TRACE.md) explain selected failures. | A new implementation has a new frozen test on independent inputs. Preserve both verdicts. |
| [v1.17 independent endpoints](V1_17_RESULTS.md) · [FP/TP budgets](V1_17_BUDGET.md) | 26s gained AP and raised P95 on L4. Matching pooled FP by five-fold threshold selection lost 3,146 old hits. | A different policy can meet a stated continuity and resource target. |
| [v1.18 padding](INVARIANCE.md) · [Empty](EMPTY.md) · [D64](BLANK.md) · [four masks](BLANK_FULL.md) · [review](V1_18_REVIEW.md) | Repeat and unnormalized mean matched all active FP32 bytes in the fixed-width K=5 test. Excluding the blank at 12 recovered 5,271/5,273 primary losses and 483 exact winners. | A prespecified boundary, implementation, domain or additional coupling challenges this result. |
| [Joint review](REVIEW.md) · [oracle](results/retention/summary.csv) | At .50, even separately optimized class cutoffs preserve at most 87.63% of v8s hits with 26s and 84.59% of Mask hits with Empty at the respective FP limits. | A different decision rule, candidate set or budget changes the feasible region. |
| [World transfer](BOUNDARY_RESULTS.md) · [freeze](BOUNDARY_PROTOCOL.md) | H1–H3 passed on s and m. The 1,024 upper sides changed maxima and preserved GT assignments. H4 failed the joint risk comparison. | A meaningful new class can change fusion and win the output. |
| [Calibration](UPGRADE.md) · [returned rows](CANDIDATES.md) · [dense attribution](ATTRIBUTION.md) | No joint quality pass. At .10 and .15 increasing capacity adds zero pairs. At .001 appending recovers 25/480 persistent losses. | A new head, external workload or different task changes the question. Close cutoff, cap and NMS searches on these outputs. |
| [World person](EXPANSION_RESULTS.md) · [prefix](EXPANSION_PREFIX.md) · [screen](EXPANSION_SCREEN_RESULTS.md) | Freeze 3a26fdb. No predicted losses among 266 reference hits at .50, three actual losses. Exact agreement refuted, direction inconclusive. Freeze 6d50216. Best development support 2/512 below 35, stop at F=0. | No more positive screening. [Post hoc Join and Free](EXPANSION_GROUPS.md) show why exact old rows preserve errors and can also exclude gains. |
| [Single request](PATH_REVIEW.md) | path01 invalid, path02 stopped at CPU preflight, path03 stopped during A/A. No stability verdict or production trace. | Separate mechanism diagnosis from formal selection and confirmation. |

## Next two studies

1. **Single request.** [Feasibility and attribution](PATH_REVIEW.md). First verify a reservation, effective CPU isolation and profiling support. Neither checked L4 host establishes isolation. Rehearse request joins, missing events and overlapping wait accounting offline. If approved, collect a small exploratory production-path trace on the discovery inputs. Stop on broken attribution. No new kernel, candidate selection or confirmation access from this evidence.
2. **Service in parallel.** [Open-loop B=1](GOODPUT.md). Obtain arrivals including rejected demand, prompt churn, deadlines and service limits. Exercise the fake-clock fixture first. Synthetic schedules can expose overload, but only the contracted workload supports a production claim. Do not wait for the endpoint experiment.

## Later milestones

Consider one bounded batching rule only with evidence of unmet goodput and compatible overlap. Reopen research only for a real shared capacity or alert budget with protected categories, owner-valued tradeoffs and independent data. Require higher useful recall at fixed cost or fewer false alerts with bounded loss and positive net utility. No evidence here supports changing deployment.

## Planning costs

| Step | Proposed cap or estimate | Stop |
|---|---|---|
| Offline access and trace audit | 1 CPU h, no GPU | Record missing permissions, artifacts or isolation. |
| Conditional exploratory diagnosis | 0.30 GPU h, 1 CPU h analysis, 6 GiB | One attempt, both models, discovery only. No benefit claims. |
| Service input and fake-clock audit | 1–2 CPU h, 1 GiB | Block real claims without trace and contract. |
| Conditional synthetic service pilot | 0.30 GPU h per endpoint, 2 GiB logs | Stop at schedule limit, lag or parity failure. |
| Separate formal work | [Original planning basis](ENDPOINT_PATH.md#cost-and-offline-reproduction) of 0.15–0.40 L4 h discovery and 0.75–1.75 conditional confirmation | New reservation and freeze required. Preserve all stops and the strict 0.20 ms floor. |

## Ready-to-assign offline tasks

* **Attribution** — Reproduce path03 accounting, audit reserved L4 or exclusive workstation evidence read-only, then specify trace correlation and perturbation fixtures for both endpoints. Separate blocked, spinning and transfer time. Return feasibility and stop reasons within one CPU hour. Do not allocate hardware or open confirmation inputs.
* **Service** — Inventory authorized arrival and deadline data. Implement and test the B=1 open-loop fake server and accounting fixture in GOODPUT.md within two CPU hours. Deliver a hashed schedule schema and list missing owner inputs. Keep synthetic results separate. No GPU or batching.
* **Research** — With a supplied service contract only, price the Join, Free and 01 tradeoffs and prespecify a protected-hit and false-alert test on independent data. Reject the study if no meaningful gain can be specified. No screening or new inference.
