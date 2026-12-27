# Separate v1.17 deployment comparison · prospective rules

**Not an amendment to D64. Not permission to collect.** The question is whether
these two specific ORT deployments preserve their respective native detector
decisions on an independent check, not whether the dense tensors are
interchangeable. Never relabel a failure of the [original gate](V1_17_PROTOCOL.md)
as a pass. The original collector must continue to reject it.

## Before execution

Lock this document before inspecting the holdout. Use exactly zero-based
manifest [64,128), excluding the entire original D64, no replacements. These
images are held out of this diagnosis, not new to COCO or necessarily to other
studies. Do not run the holdout or paired collection until approved. First
implement a separate entry point, test on synthetic fixtures and already seen
inputs, and seal code, inputs, software, environment and decision rules by
digest before opening the holdout. Do not pick providers or kernels by outcome.
Use the same pinned models, prompts, dynamic graphs, preprocessing, CPU reference,
L4 provider settings, isolation and monitoring as the original protocol.
No static vocabulary fusion.

## One holdout, no retries on disagreement

Run the original six conditions per model and image, including inverse mapping,
prompt edit, restore, diagnostic rank checks, placement and exact K80 bound
replay. Preserve all original checks except for the scope of the box limit as
specified below. Publish both dense and deployment verdicts independently.
Retain the first counterexample per failure type. Stop on missing coverage,
invalid data, isolation loss or any deployment failure. Do not redraw or tune.

* Inspect every dense value for shape, finiteness, valid geometry and score
  range. Require absolute probability error <= 1e-4 on **all** planes. Report
  full box maxima, offending coordinates and locations even below the floors.
* For each inclusive floor (0.001, 0.15) form the union of locations whose
  maximum active score clears the floor on either side, **before** NMS or
  either Top-K stage. Require every box coordinate there within 0.05 padded
  px (v8s center xywh, 26s xyxy), no relative tolerance. Empty unions have
  no maximum. Require identical v8s candidate location/class sets; for 26s
  require identical above-floor location/class pairs before ranking. Maintain
  the original boundary audit, including sub-floor swaps. No tolerance for
  swaps changing retained identities. No second NMS for 26s.
* Require identical final location/class sets at both floors and matched
  center xywh and score within the same absolute limits. Log order changes
  separately. Compare by original dense identity, not by rank. For each
  model, K80 and floor, require the same nonignored GT to match the same
  location/class and identical FP identities per image at .50 and .75,
  COCOeval all-area maxDets=100 after restoration. Use sorted COCO category
  IDs. Exact ordered bound replay against its own graph remains mandatory.
  These checks cannot prove full-dataset AP invariance or order stability.

## Conditional endpoint study

Only after the independent check passes and the seal revalidates, apply the
original paired quality and timing schedule unchanged on all 5,000 images
(including diagnostic and holdout images). Label this a deployment comparison,
not native accuracy, tensor parity, a matched-decoder experiment or a new
independent test set. Report both caps and both floors, with no uncapped
interpretation of truncated results. Report the two generations' complete
configurations, not architectural causality.
