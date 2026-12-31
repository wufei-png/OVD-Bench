# Competition replay missed a car on a reused CPU image

**December 29, 2026 · development only.** World-s, six old labels plus person, first 64 images of the historical VOC transfer set. The held-out [512-image protocol](EXPANSION_PROTOCOL.md) awaits confirmation for T4 collection.

## Independent assessment of the contribution

* Chen Zhang et al. already separate conditioning from reporting. Their site intervention holds World boxes fixed, and their NoM evaluation on World reports 30 recovered and 29 lost queried GT with nominated names excluded from argmax. They also study score-change prediction. An explanation based solely on splitting text paths, showing a changed score, or counting lost objects duplicates much of this evidence. [The Cost of Omission, §§3.2–3.4, Appendices D and L](https://arxiv.org/html/2611.38083v1)
* Ruis et al. trace background false positives to early fusion. The person-absent images here provide a comparable cost diagnostic. Munim et al. use a fixed bank to stabilize scores as the vocabulary grows. Even perfectly stable old scores on F=0 permit a person win and a different suppression chain. [Tractor-Dogs](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ae50a5245a775b10c621b0f5b28eb460-Abstract-Conference.html) · [Calibrate Once](https://arxiv.org/abs/2611.20715)
* Xizhe Zhang et al. already trace unchanged-class misses to competitive caps after template updates, including a capacity factorial, budget interactions and FP costs. Their mechanism involves filtering across labels. Here the intervention admits one actual class at four maxima and at first argmax, with class-aware NMS and per-category evaluation caps. [Cross-Class Interference, Appendices E–F](https://arxiv.org/html/2612.40868v1)
* The [earlier World study](BOUNDARY_RESULTS.md) measured padding, sampled first changes and image risk. It kept the extra rows output-ineligible. A perfect endpoint forecast is particularly easy with the identical seventh row evaluated on both sides of a deterministic mask. A constant 12 already saturated the prior endpoint comparison.

**Assessment.** The incremental contribution is narrow. Freeze a per-object prediction from competition alone, then test it on the same graph with moving boxes, full suppression and fresh assignment while actually reporting person. The four cells identify the additional loss at each competition setting and their interaction. One counterexample can locate a failure of exact replay. Estimating practical precision and recall needs enough predicted and actual losses. Sparse data, a single label and a single checkpoint limit publication claims to this case. The pilot supports proceeding as a bounded falsification and measurement study. It already motivates treating an apparent zero-loss predictor cautiously.

## Development evidence

[Inputs](results/expansion/cpu_inputs.json) · [Collection evidence](results/expansion/cpu/evidence.json) · [Per-GT forecasts and outcomes](results/expansion/cpu/gt.jsonl) · [All estimates](results/expansion/cpu/metrics.csv) · [Error traces](results/expansion/cpu/errors.jsonl)

The CPU run used ORT 1.20.2 CPUExecutionProvider, four intra-op threads and sequential B=1 calls. Placement counted 383/383 ordinary/probe nodes. The 64 historical Mask controls matched the boxes and old six score planes of 00. All 128 paired calls agreed across the 84 output planes. The local read-only forecast ledger SHA-256 was `43aa01ac49a4857c7e4cd1b49bd52528fa1f13e401347816101dd1f07929ae2c` before the first admitted call. This development seal establishes local order only. Replay checked every decision at both IoUs and cross-checked VOC matching with COCOeval.

| IoU | 00 hits / old eligible | Predicted / actual losses | TP / FP / FN / TN | Precision | Recall | Disagreement and 95% interval |
|---|---:|---:|---:|---|---|---|
| .50 | 33 / 40 | 0 / 1 | 0 / 0 / 1 / 32 | undefined | 0/1 | 3.03% [0, 7.89] |
| .75 | 9 / 40 | 0 / 1 | 0 / 0 / 1 / 8 | undefined | 0/1 | 11.11% [0, 20.00] |

Of 10,000 paired image draws, 0 support precision and 6,290 support recall at each IoU. The recall interval [0,0] conditions on resampling the single loss image. Disagreement has 10,000 and 9,978 valid draws respectively. At .50 forecast FP count is 0 [0,0] and FN count is 1 [0,3]. All 33 reference hits come from 22 images. The predictor coincides with always predicting survival. The single discordant image falls short of the directional gate.

| Cell | .50 old TP / FP | Old loss / gain / switch vs 00 | Person TP / FP | Combined FP/image |
|---|---:|---:|---:|---:|
| 00 | 33 / 44 | 0 / 0 / 0 | 0 / 0 | .6875 |
| 01 | 33 / 42 | 0 / 0 / 0 | 43 / 30 | 1.1250 |
| 10 | 32 / 45 | 1 / 0 / 2 | 0 / 0 | .7031 |
| 11 | 32 / 44 | 1 / 0 / 2 | 43 / 30 | 1.1563 |

At .50 both conditional fusion effects are +3.03 pp [0,7.89]. The interaction is 0 pp [0,0]. Net additional loss is one. Patterns (D01,D10,D11) are 32 × 000 and 1 × 011. Ordered old records changed on 2 images in 01 and 36 in each admitted cell. Compared with 01, 11 gained and lost zero person hits but switched 14 locations. Both recalled 43/47 (91.49% [81.08,98.25]), with precision 43/73 and 30/64 person FP per image. Each produced three person FP on the 38 absent images. The 11−01 person FP difference is 0 [−3,3], combined FP/image +.03125 [−.03125,.09375]. At .75 both detected 33/47 with 41 person FP.

**Car counterexample.** Image 006358 has eight eligible cars, five difficult cars and zero annotated people. GT 69 matched location 29147 in 00 and 01 at both IoUs. In 10 and 11 it was missed. Car still won locally with .14081737 versus .15389198 before fusion, crossing below the inclusive .15 floor. Person scored .00009066 in 01 and .00006303 in 11 there. Swapping all scores alone reproduced the loss, swapping boxes alone preserved the hit. Transferring just that car score from 11 to 01 removed the hit, and the reverse transfer rescued it. This isolates a sufficient decoder change. Many attention sites changed upstream.

**Localization.** On that image the reference ray minimum was .06365208 at (18,1,37,4). At t=1 the first block was 12 with 1,154 strict sites. Across 64 images all ray minimizers lay at 18 (42) or 21 (22). All endpoint first blocks were 12. All strict sets at that first block agreed. There were two reference and seven observed equalities summed over all four layers, zero abstentions. Accuracy 1, improvement over constant 12 zero [0,0], balanced accuracy undefined. The continuous path has only an analytic surrogate here. [Per-image predictions](results/expansion/cpu/endpoints.csv) · [Localization intervals](results/expansion/cpu/blocks.json)

**Synthetic failures.** In the three-box fixture A suppresses B and C survives. Person takes A, freeing B to suppress C despite C retaining its own winning label. Another fixture exchanges the lost GT between 01 and 11. Net zero hides FP=FN=1 on three reference hits, disagreement 2/3 and interaction −1/3. Tests also cover a rescued runner-up, tie order, equality at threshold, difficult-only images, zero denominators, upstream drift, receipt rejection and seal changes. [Fixtures](test_expansion.py)

## Reproduction

The 320 CPU calls took 246.11 s wall including checks and writing, peak RSS 1.52 GiB. Control, ordinary F=0, probe F=0, ordinary F=1 and probe F=1 summed to 42.79, 43.32, 43.82, 42.16 and 43.85 s respectively. Timing fields make raw ledger hashes run-specific. Use the [study environment](REPRODUCE.md#padding-and-batch-study-environment) with the previous staged graphs, prompts, tokens and original archives mounted read-only. Run from the project root. CPU preparation and formal preparation have distinct input digests.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:tools:model:model/native OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -shared -fPIC -O3 -ffp-contract=off -std=c++17 model/native/val_nms.cpp -o val_nms.so
python -m unittest test_expansion test_boundary test_boundary_transfer
python tools/expansion_inputs.py "$COCO" "$VOC_ZIP" "$PREVIOUS_STAGE" "$WORLD_NPY" "$DEV" --cpu
cmp "$DEV/inputs.json" results/expansion/cpu_inputs.json
python tools/expansion_collect.py "$DEV" "$NEW_RUN" --cpu
python tools/expansion_report.py "$DEV" "$NEW_RUN" "$NEW_REPORT"
diff -qr --exclude=evidence.json "$NEW_REPORT" results/expansion/cpu
python tools/expansion_inputs.py "$COCO" "$VOC_ZIP" "$PREVIOUS_STAGE" "$WORLD_NPY" "$HOLDOUT"
cmp "$HOLDOUT/inputs.json" results/expansion/inputs.json
cmp "$HOLDOUT/sample.csv" results/expansion/sample.csv
```

For an approved formal run use a fresh T4 environment and output path, pass the held-out directory to the collector with the default CUDA mode, and follow the [independent receipt procedure](EXPANSION_PROTOCOL.md#execution-and-seal). Keep the run, inputs and digests together for replay with the same report command.
