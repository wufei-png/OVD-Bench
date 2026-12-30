# Three-word development screen closed at the F=0 gate

December 30, 2026. [Frozen protocol](EXPANSION_SCREEN.md) at 6d50216. All 512 development images, all three declared words, and exactly 2,048 ordinary shared-mask forwards completed. No admitted fusion calls. The design stops because the maximum predicted-loss image count is two, below the frozen minimum of 35.

## Support at .50

The independent development set contains 295 eligible old GT. Each word has the same 244 reference hits on 184 images. All three sets of old boxes and scores agree bytewise with the six-class controls. The table entries are distinct images / GT.

| Word | E (affected suffix) | Directly taken reference matches | Replaced direct matches | Indirect loss | P (predicted loss) |
|---|---:|---:|---:|---:|---:|
| motorcycle | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| train | 2 / 2 | 2 / 2 | 0 / 0 | 0 / 0 | 2 / 2 |
| sheep | 1 / 2 | 1 / 1 | 1 / 1 | 0 / 0 | 0 / 0 |

The per-GT inclusion P subset E is verified on every word/image. Train ranks first by P then E, followed by sheep then motorcycle. No word passes admission.

* Train 007156, bus GT 2 at location 32749, old score .321774 vs train .553162, predicted loss. The other original bus hit at 32719 remains.
* Train 001953, bus GT 1 at location 32651, old score .170094 vs train .366076, predicted loss.
* Sheep 001037, dog GT 4 at location 32925, old score .770824 vs sheep .819694. Location 32927 (dog .708501 vs sheep .597704) takes over the GT match. Both exposed GT remain matched.

All three images lack annotated instances of the respective new word. These are predictions under the fixed F=0 output, with no actual full-fusion loss labels.

Train has P=2/512 (0.3906% of images). A simple point-rate projection gives four P images in 1,024 screened images, and the two-sided 95% Wilson lower bound multiplied by 1,024 is 1.098. Motorcycle and sheep have zero lower bounds. At 34 and 35 development images the same planning calculation gives 49.057 and 50.750, respectively. Even selecting only exposed images from the proposed pool cannot generate additional P images beyond those present in that pool. The point-rate projection and Wilson calculation are descriptive planning quantities after screening three candidates. Neither confers a post-selection confidence guarantee.

The original exact-alignment counterexamples and prefix guarantee remain applicable. Here the maximum natural competition support is too small for the proposed prediction study. The gate closes the design before A, prediction confusion against full fusion, or E-conditioned actual-loss rates can be measured. No new words, new sample or restricted fusion arms were executed. Any future study would require a genuinely different, separately approved development design.

## Evidence and replay

* 512 historical control outputs, 1,536 seven-class F=0 outputs. All 1,536 comparisons passed on the old ten planes. Ordinary graph placement 249 CUDA nodes, ORT 1.20.2, driver 570.133.07. Dedicated T4 was empty before allocation and empty after release.
* 193.922 s collector time and 222.974 s controller wall time including GPU preflight and pod release (0.06194 h). Zero restarts, exit 0, pod deleted. This is within the 1,800 s and 3,072 forward limits. Node timestamps and controller timestamps come from different clocks.
* 2,048 dense arrays retained privately (2,959,212,544 bytes). The three-word forecast ledger has SHA-256 `4c4a150612e8beb7036d16cbc53fee8c71e2a6414c7cdb9d015aceba3c543576`. Decision and collected evidence are independently hashed. Since the gate fails, no admission receipt or observed ledger is needed.
* CPU replay reads all arrays, verifies hashes and byte parity, reconstructs both C cells and compares full decoded records and GT matches against the collection. Native/NumPy NMS and COCOeval checks at both IoUs passed. A separate rank-key and GT-transition computation independently reproduced all 1,536 support rows. The full test run passed 135 tests.

[Evidence](results/expansion/screen01/evidence.json) · [Per-image and per-GT support ledger](results/expansion/screen01/summary.json) · [Frozen input manifest](results/expansion/screen_inputs.json) · [XML and text mapping manifest](results/expansion/screen_dev.json)

Private archive verification from the repository root:

```bash
export PYTHONPATH=.:tools:model:model/native OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python tools/expansion_screen.py verify "$INPUTS" "$RUN" "$NEW_SUMMARY"
cmp "$NEW_SUMMARY" results/expansion/screen01/summary.json
python -m unittest test_expansion_screen test_expansion test_expansion_prefix
```

The additional single-deletion audit is recorded in [EXPANSION_PREFIX.md](EXPANSION_PREFIX.md#additional-50-deletion-audit). It remains mechanism evidence from the prior archive.
