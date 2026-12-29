# Frozen L4 experiment · YOLOE-26s candidate attribution

**Approved for 752 unique images.** The CPU [returned-row study](CANDIDATES.md) closes
calibration. This study concerns production and diagnostic outputs of
the same one-to-one head. No endpoint timing, new learned policy or one-to-many head is in scope.

## Estimands and frozen images

Use the original v1.17 5,000-image order, prompts and v8s .15 old-hit set.
Reference production 26s at inclusive .15, .10 and .001, primary GT IoU .50,
secondary .75. Count distinct nonignored (image, COCO category, GT) keys.

The primary engineering contrast is the paired change in retained old hits
per image on the 512-image probability sample at the v8s FP50 budget.
Within the production 300 keep only the first returned pair per true
position (archived tie order), without refill. Then apply historical
class-aware .45 NMS and rematch. Compare with the production global rule.
Apply the identical procedure grouping by padded xyxy for the proxy check.
All other decoder contrasts serve mechanism attribution only. Lock these
choices before acquisition. No winner selection from the sweep.

1. **Capacity mechanism.** Census all 224 persistent .50 misses on all
   213 filled images. Primary count is recovered GT after extending only
   the global pair list at .001, preserving the original 300 as a prefix
   and maxDets 100. Report denominator 224, affected images / 213, and
   the subset with room / 213 GT. Keep all 11 saturated cases as negative
   controls. Also measure changes to every other GT and FP on those images.
   The 256 persistent misses on unfilled images have zero append opportunity
   at this cutoff. A complete census therefore also determines the number
   of these 480 recovered by this precise intervention. Other costs and
   benefits on the full image set require representative data.
2. **Average effect.** Independently of outcomes, NumPy 1.26.4 PCG64
   11901 permutes the manifest once. Use entries [0,512) as a simple
   random sample without replacement for all population summaries, including
   empty and unfilled images. Estimate paired per-image changes and ratios
   of totals. These 512 contain 236 filled images, 1,805 old hits, 263
   losses at .15, 66 persistent losses and 35 filled persistent losses.
   The sample estimates this finite benchmark. All images have previous
   evaluation history. Report person (670 old hits) and dining table (18)
   separately and retain uncertainty even for adverse outcomes.
3. **Parity.** Use entries [512,576), disjoint from the 512. Run these 64
   first. Five also belong to the diagnostic census. After passing, finish
   the other 208 target images, then 480 remaining population images.
   Reuse exact validated records for the 32 census/population overlaps.
   Keep roles and denominators separate. Image 211674 occurs by chance
   at index 497. Include it once in population totals and report the bus
   fixture separately. Zero substitutions, redraws or extra weighting.

[Sample manifest](results/candidates/sample.csv) SHA-256
`178f0ab2ab516c98cc67c028303e2dda282dd596c41893cad346b321fffa1af8`.
The file records zero-based manifest position, image, parity and population
flags, permutation index (−1 outside both draws), target GT multiplicity
and bus flag. Require 752 distinct images. Join target GT keys to the
[loss trace](results/candidates/loss_trace.csv) using filled=1 and
status_001 other than matched.

### Precision

At n=512 the worst normal 95% half-width for an image proportion is about
4.1 percentage points including the finite population correction. At 1,024
it would be 2.7 points. If just 10 of 5,000 images have a phenomenon, the
chance of observing none in 512 is 33.9% by the hypergeometric law. Zero
events excludes 28 or more affected images at one-sided 5% for this fixed
binary event. This motivates the separate census. For an illustrative
paired SD of 0.52 old hits/image (returned combined versus global control),
a two-sided 5%, 80% normal planning calculation gives about 0.061 hit/image
or 305 hits per 5,000. Actual dense-arm variance is unknown. Treat small
effects, class tails and a zero lower bound as unresolved. No adaptive
expansion of this draw.

## Acquisition and parity gate

- At execution verify the scheduler allocation,
  dedicated full L4 UUID, process list, clock, available memory, storage,
  container, driver, provider and restart status. Record an external monitor
  from startup to final seal. Reject overlap, device change, restart, fallback,
  nonfinite output, incomplete inputs or a broken seal. Keep operational IDs,
  binaries and tensors private. Stage originals read-only, outputs in a new
  run directory. No readiness assumption about that host.
- Pin collection 10cb654 and replay 2b18e31. Check the [original digests](results/endpoints/inputs.sha256)
  and [endpoint seals](results/endpoints/provenance.json), image bytes and
  preprocessed tensor digests, exact ordered text rows and label map.
  Before launch seal source, graph and probe diffs, weights, text, sample,
  environment, evaluator, decoder and this protocol. Use ORT 1.20.2 CUDA,
  HEURISTIC, TF32 off in provider and environment, FP32, B=1, 1280, K=80,
  identical preprocessing, binding and device feeds. Profile placement
  outside collection. Verify both production TopK nodes and detector
  convolutions execute on CUDA.
- Keep the production ONNX graph intact. The diagnostic graph exposes the
  decoded dense input to its existing selection path (padded xyxy and 80
  class probabilities, shape 1 × 84 × 33,600), first-stage position
  indices, second-stage pair indices and the original 1 × 300 × 6 result.
  Preserve all selection operations. Log tap names, dimensions, strides
  and ONNX axis semantics. Compare all shared initializers and upstream
  operations. Use historical ranked_rows, restored and check_generations
  checks, plus exact gather via exposed indices. Tap indices disambiguate
  equal geometry. Preserve ambiguous cases as failures if identity cannot
  be established.
- On each of the 64 run production and probe twice. Require deterministic
  bytes per output, production equality to endpoint01 and exact probe
  equality to production in all six columns at every rank, including ties.
  Check full shape, ranges, valid corners, label indices, descending scores,
  unique position/class pairs, exact coordinate and score gathers, both
  TopK memberships and all ties. Require identical thresholded arrays,
  clipped rows, trims, ignored ranks and GT assignments at .50 and .75
  across all three floors. Recreate missing .10 records from the archive.
  Repeat paired parity on every later image, one production/probe pair each.
  A single discrepancy stops expansion and invalidates the affected study.
  Preserve first failure inputs, outputs and node evidence. No substitutions
  or relaxed tolerances.
- Replay the [bus fixture](results/endpoints/case.csv) on the captured
  image. Require .001 pair count 427, position 32662 at best-score rank
  270, bus global rank 393, category rank 19, GT 166500 recovered at .60
  with ΔTP +1 and ΔFP +94. At .50 it already has a match. Report drift
  explicitly and stop interpretation if the fixture fails.

## Counterfactual ledger on identical tensors

For every old hit, log available GT geometry, best restored IoU over all
positions, best correct-class score among qualifying boxes, its position,
feature level, winning class, score gap, label rank, position rank by best
score, global and category pair ranks, multiplicities at both boundaries,
suppressor, clipped geometry, within-class rank, competing GT and final
assignment. Store a missing sentinel and a reason when undefined.
Report all eligibility flags and the first stage eliminating the last
feasible pair along each path. Also follow the best individual pair.
A loss of that pair alone need not remove all opportunities.

| Check | Controlled comparison |
|---|---|
| Generation and localization | Inspect all 33,600 decoded positions before score filtering. Count invalid/empty boxes and possible overlap before and after unpadding and clipping. Bin best valid IoU as zero, (0,.10), [.10,.50), [.50,.75), ≥.75. Report center and size mismatch of the closest valid box. This measures decoded coverage. Internal causes upstream of the tapped head remain unidentified. |
| Class support | At every geometrically eligible position inspect true-label scores regardless of argmax. Separate all scores below floor, rival above floor only, and true label above floor. Record joint flags and within-position gaps. A rival alone cannot veto a pair in the multi-label rule. |
| Position selection | Cross top 300 positions by maximum class score with all positions. For each, retain either the top 300 pairs or all eligible pairs. Compare both capped paths to direct global pair ranking. At strict boundaries, excluded positions have at least 300 dominating maxima. An unequal strict result fails the implementation check. |
| Competition | Repeat the four cells with one winning label per position before pair ranking. Break experimental class ties by lowest label index. Refill from the same eligible pool. Also test deleting losing classes after the production cap without refill. Contrast the true position rule with the archived equal-box proxy. |
| Capacity | Primary append contrast keeps the production prefix exactly and appends all remaining pairs from all positions in descending score order. Separately uncap only stage two within the selected positions. Report gains restricted by the first stage and interactions. Tied changes to the prefix belong to a separate tie diagnostic. |
| Suppression | Run each decoder with and without stable class-aware .45 NMS after its capacity choice, before clipping, on the historical FP32 xywh path. Log suppressor IDs. Never refill after NMS. |
| Evaluator and assignment | Apply stable score order, restoration, clipping, maxDets 100 per image/category and historical COCO crowd/ignore matching afresh. As diagnostics remove the evaluator cap up to the number of valid rows and track rank displacement, duplicate matches and conflicts separately. Keep standard maxDets for AP and advancement. |

Evaluate .15 and .10 fixed-floor append controls before attributing any
engineering effect to capacity. Freeze label indices 0–79, feature levels
[0,25600), [25600,32000), [32000,33600), and the assignment key above.
Report correct-label support by cutoff across all well-localized positions
and how often they survive position ranking, pair capacity, winning-class
selection and matching. Stratify the persistent targets and all old hits.
For the uncapped evaluator diagnostic compute greedy assignment on all valid
rows. Other metrics retain maxDets 100.

For uncapped ties preserve production order on retained pairs, then increasing
position and label among extra pairs. For direct ranking also compute canonical
position/label tie order throughout. Compare boundary sets and rank order,
classify differences caused by ties and publish both outcomes. Verify zero
append changes at .10/.15 on every image and at .001 on unfilled images.
With an unchanged prefix and greedy matching, any reverse loss in the
append-only contrast requires investigation. Do not add overlapping stage
counts or attribute location identities across v8s and 26s.

## Scoring and decision

- Compare each intervention to production and to its immediate parent,
  on the same images. At each fixed cutoff publish TP, FP, common, recovered
  old GT, reverse old losses, all GT gains/losses, newly false and removed
  false pair IDs, net FP, duplicates, ignored and trimmed counts, switches,
  AP, AP50/AP75, alert volume and category/fold counts. Use identical
  category support. Retain rank traces even for null and adverse contrasts.
- On the 512 only, use original manifest position mod five. For each
  decoder choose a single global threshold on the other four folds at
  the training v8s .15 FP50 cap, with .001 minimum, inclusive whole ties
  and the lowest feasible observed score. Reject all if infeasible.
  Report any held-out overspend. Also show hindsight common versus FP
  curves and the locked P0 class rule on these images as a descriptive
  comparator. No policy fitting on target-only images. Preserve original
  ordering and scores for evaluation. A budget-fit change combines a
  decoder intervention with changing the cutoff.
- Use the .001 append contrast for capacity attribution. Use the prespecified
  engineering contrast above for quality decisions. Report realized FP
  alongside the paired change, including any held-out deficit or excess.
  Additionally match pooled global FP in hindsight. Report Micro as the
  ratio of total common to total old hits, Macro as the unweighted mean of
  per-category ratios over categories with old support. Macro and sparse
  categories in the random sample are descriptive. Keep the prior priority
  checks and P0 verdict. The separate 5,000-image budget decomposition
  conditions on frozen out-of-fold decisions. Publish paired
  95% marginal intervals resampling images within the five folds 2,000
  times (PCG64 11903), keeping copies together and refitting FP cutoffs.
  Report sample counts and per-image changes before any 5,000-image scaling.
  Use finite-population standard errors for fixed paired image means.
  No simultaneous claims from searching decoder cells.
- Accept mechanism evidence with full parity, coverage, trace accounting
  and verified positive or null results. For a larger quality study require
  a reproducible gain at the actual operating budget, a positive lower
  paired common-gain bound versus production global, and no reversal versus
  the locked class reference. Require FP50 and FP75 within the corresponding
  sample v8s caps, TP50 at least v8s, common75 at least production .15,
  the same fold protections and matched-FP person/table checks as [P0](UPGRADE_PROTOCOL.md).
  Preserve 90% as a stress test. A sparse or inconclusive priority class
  blocks deployment claims. Any candidate selected on these data needs
  independent confirmation. A mechanism-only gain at .001 cannot justify
  GPU filtering, a larger deployed cap or a latency claim.

## Planning envelope

752 unique images give 1,632 ordinary collection calls including parity
repeats (64 × 4 + 688 × 2), plus setup and untimed placement checks.
One retained FP32 dense tensor is 11,289,600 bytes per image, 7.91 GiB
total. Compare repeats in memory and keep hashes. Allow 12–18 GiB scratch
in addition to staged inputs and dependencies, plus 10 GiB free reserve.
Stream decoded variants and ledgers by image. Keep complete first failures
and stop on overflow. Plan 0.25–0.75 full L4 hour including staging checks,
1–4 CPU hours for sparse decoder sweeps, rematching and threshold refits.
These are planning allowances based on the [roadmap](ROADMAP.md#planning-costs).
Record pilot peak VRAM, disk, eligible-pair tails and CPU time before
expansion. Pause for review if the allowance is insufficient. Queue time,
transfer, implementation and any later performance trial are separate.
