# Proposed next study: competition exposure and restricted fusion

December 30, 2026. Design only, pending approval. [Person01](EXPANSION_RESULTS.md) and [prefix analysis](EXPANSION_PREFIX.md) supply prior evidence. The proposed experiment keeps World-s and six old labels fixed, then appends exactly one real class. The primary question is whether competition predicts the identities of lost old hits in a population with measurable opportunity, and whether restricting the new prompt's fusion can preserve old hits while retaining useful new-class output.

## Independent development

[Annotation-only candidate audit](results/expansion/next_dev.csv) locks the next 512 VOC test images in the previous hash order after excluding both prior VOC samples and exact JPEG/RGB duplicates against all COCO val2017 and the selected prefix. The old vocabulary is unchanged. Three candidate words were chosen for visual overlap and VOC/COCO mapping (motorcycle→motorbike, train→train, sheep→sheep). The actual physical text rows are COCO words in the pinned bank. There are 209 images with eligible old annotations.

| Candidate | Eligible images | Difficult only | Absent | Both old and new eligible |
|---|---:|---:|---:|---:|
| motorcycle | 25 | 3 | 484 | 3 |
| train | 27 | 0 | 485 | 1 |
| sheep | 8 | 0 | 504 | 0 |

These annotation counts suggest sparse support even here. Co-occurrence is neither required nor sufficient for score competition. No candidate inference has been executed. The development CSV uses official Main test flags; before inference, audit XML mappings, difficult flags and tensor hashes as in person01. Positive-forecast and actual-loss support are unknown. The independent development stage is a feasibility gate, not a validation set.

Screen F=0 on these three additions, one at a time, with all seven score planes and full competition replay. Per image record whether any old threshold candidate is taken, any same-class original survivor is taken, any reference match is in the affected suffix (including the first deleted survivor), and any reference match is directly taken. Define E as an image with at least one reference match at or after the first taken same-class original survivor. By the prefix proof a predicted loss implies E. Let P denote at least one predicted GT loss and A at least one actual GT loss. Count distinct images for E, P, A, FP/FN, and their intersection, plus the actual per-GT denominators. A can occur outside E, as person01 demonstrates.

Choose one candidate by greatest P image count, break ties by E image count and then listed word order. Require at least 20 E images and 10 P images in 512 to run that candidate's admitted states. Otherwise stop before F=1. Use full admission and a single restricted admission with row 7 masked at block 12 and admitted at 15/18/21. Decode both with C=0 and C=1 from the same dense outputs. Reuse the independent-mask graph transform, with explicit per-block boolean masks of six or seven active rows. Slots 8–80 stay excluded in every arm. The old block_masks helper admits all 80 at a selected block, so it needs a row-7-specific feed for this study. Compare all-off/all-on ordinary outputs with the shared-mask graph for every image, with identical text. Check ordinary/probe linkage and existing six-old-plane Mask parity. No search across subsets.

After development measure A and discordant image support and project formal support using binomial Wilson lower bounds on image event probabilities within the proposed F=0 selection strata. As an example, 10/512 P gives a Wilson lower rate near 1.06%, only about 5 expected events on 512 natural images. Even 20/512 gives a lower rate of 2.54%, about 13 events on 512. A denominator of 50 independent positive images has worst-case Wilson half-width about 13.4 pp. Target at least 50 P and 50 A images for a descriptive precision/recall test, and retain the original 20-discordant-image and interval-excludes-zero gate for directional claims. Use conservative projected support for the natural and enriched designs separately. Actual event counts must be reported at completion. If neither planned population can support both positive denominators, close this design as infeasible. Development estimates cannot stand in for formal outcomes.

## Proposed formal protocol

After development, freeze one word, three fusion arms, fixed old/new decoder settings as in person01, manifests, statistical code and stopping criteria. Exclude the development set by ID and both hashes, plus the previous exclusions. Use the next 512 eligible hash-ordered images as a natural stratum. An optional disjoint screening pool contains at most 1,024 further images. Run F=0 only before selection. If enrichment is needed, take up to 512 pool images with E=1 in hash order. This includes exposed suffixes where replay predicts survival. If insufficient, retain the actual support and stop before admitted evaluation if feasibility fails. All formal selection and per-GT predictions are sealed with an independent receipt before any formal F=1 or restricted arm executes. F=0 GT annotations are allowed for this annotated audit. A, losses under admission and restricted-arm results are never used to select formal images.

Report the natural sample and E-conditioned sample separately. Use complete fixed reference sets within each stratum, including TNs and fusion-only losses outside E in the natural sample. Report denominators on the screening pool, unselected image counts and reasons, without pooling enriched results into a population incidence estimate. Pair 10,000 image bootstrap draws within each evaluation stratum. Zero denominators remain undefined. Report exact agreement, precision, recall, both directional error counts, disagreement, conditional fusion effects and interaction as in person01. The prefix theorem additionally identifies guaranteed-surviving GT under competition alone, and its coverage. Do not apply this guarantee to changing fusion.

For restricted fusion, compare its C=1 outputs with full C=1 on the same images and fixed 00 hits. Report paired old losses, gains, switches, new-class eligible recall, old/new FP per image and three difficult-status strata. Proposed decision margins for review before approval are a strictly positive lower 95% bound for old retention improvement, a lower bound on restricted minus full new recall of at least −2 pp, and an upper bound on total FP/image increase of at most .02. All three must hold on the natural sample for a policy recommendation. The enriched sample provides mechanism estimates. Use both no-fusion and full-fusion references to determine whether the partial arm contributes a useful operating point. If event support or margins fail, report inconclusive or failed policy evidence without adding masks or words.

## Cost and stopping

The following maximums include the independent mask parity control calls. Per F=0 image use four calls (historical six-row Mask, same text shared-mask F=0, independent ordinary and probe). Per fully evaluated image use five additional calls (shared full, independent full ordinary/probe, restricted ordinary/probe). The earlier person01 averaged 0.198 s/call wall including persistence and analysis. This planning proxy is hardware-specific.

| Stage | Maximum model calls | Proxy wall time | Proposed hard GPU budget |
|---|---:|---:|---:|
| Development F=0 screening | 3 × 512 × 4 = 6,144 | 20.3 min | included below |
| Development selected full + restricted | 512 × 5 = 2,560 | 8.4 min | included below |
| Development total | 8,704 | 28.7 min | 1 h |
| Formal F=0 natural + optional pool | 1,536 × 4 = 6,144 | 20.3 min | included below |
| Formal full + restricted natural + enriched | 1,024 × 5 = 5,120 | 16.9 min | included below |
| Formal total | 11,264 | 37.2 min | 1.5 h |

Stage separately, reserve 32 GiB host RAM and 15 GiB scratch per stage, stream taps and retain seven dense planes plus boxes. Reproject after eight images and pause on projected overruns, input or graph drift, parity/matching failure, invalid seal/receipt, or competing GPU work. If no optional enrichment is needed the formal natural-only design uses 4,608 calls (~15.2 min). Stop at the declared caps even if support or policy margins remain insufficient. Separate approval after development can freeze formal sample size and margins; this is a suggested staged authorization because formal size and selection depend on measured feasibility.

## Novelty and limits

The earlier [review](EXPANSION_CPU.md#independent-assessment-of-the-contribution) already identifies fixed-conditioning methods, score interference and factorial interventions in the literature. The deletion prefix result is a direct consequence of greedy NMS and sequential matching, with limited theoretical novelty by itself. The opportunity is to use its exact domain to measure coverage, select prospective competition-exposed examples without admission outcomes, test the remaining prediction errors, and quantify an actually deployed restricted-fusion/new-output tradeoff against both endpoints. A single partial mask with no repeatable benefit would leave a bounded empirical negative result. Wider generalization or claims of a new method require new evidence. No current GPU experiment is authorized by this proposal.

## Compact development screen outcome

The approved [compact screen](EXPANSION_SCREEN.md) superseded the larger proposed development stage. [Results](EXPANSION_SCREEN_RESULTS.md) show two train P images and zero for the other words. The 35-image gate failed, closing this design before admitted fusion or formal evaluation.
