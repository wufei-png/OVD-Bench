# Why did padding change a person detection?

I gave YOLOv8s-worldv2 one CLIP embedding for `person`. Then I kept that embedding, appended 79 zero rows and told the decoder to ignore the extra channels. On COCO image 42, NMS chose location 32934 instead of 32895. Both runs kept one box. Their IoU was 0.885.

[In the discussion, @pderrenger](https://github.com/orgs/ultralytics/discussions/27781#discussioncomment-20469558) pointed to the biased text projection and the maximum over prompts in [MaxSigmoidAttnBlock](https://github.com/ultralytics/ultralytics/blob/v8.4.23/ultralytics/nn/modules/block.py#L570-L617). I tested that explanation by changing what could win the maximum, leaving the detector weights and decoder alone.

With zero padding, 26 of 128 images had different location and class IDs after NMS. **Excluding the 79 padding rows from the four attention maxima restored the reference IDs on all 128 images.** Repeating the active embedding worked just as well. Setting the inactive attention logits to zero made things worse.

| Input or intervention | Images with changed candidate IDs | Images with changed IDs after NMS |
|---|---:|---:|
| Zero embeddings | 39 | 26 |
| Mask only block 12 | 19 | 9 |
| Mask only block 15 | 39 | 26 |
| Mask only block 18 | 42 | 27 |
| Mask only block 21 | 33 | 22 |
| Mask all four | 0 | 0 |
| Repeat the active embedding | 0 | 0 |
| Set inactive attention logits to zero | 74 | 74 |

For both repeat and mask-all, the largest absolute differences from the single-row reference were 0.00000736 in person score and 0.00330 pixels in box coordinates. These maxima cover all 33,600 locations per image, including low-confidence predictions. The earlier T4 report measured score changes on shared candidates only.

For a fixed 80-row deployment I would repeat an active embedding and discard the extra score rows before selecting the winning class. That requires no graph edits. For a graph that accepts the true vocabulary length, I would pass just the active rows.

![Strict wins by attention block and post-NMS ID changes by intervention](results/attention/attention.png)

See [the attention grids and four-way detection panels](SPATIAL.md) for images 42 and 165.

## How many boxes changed?

The original dynamic graph produced 226 person detections with one row and 223 with zero padding. I visited the zero-padded detections in descending confidence order and paired each to the unused reference box with the highest IoU, requiring at least 0.50. I used the padded input coordinates throughout.

There were 221 matches, five reference boxes with no match and two extra boxes. Of the 26 images with changed IDs, 20 still had a match for every box. The other six changed detection counts. Image 165 went from three boxes to four, and image 257 went from 15 to 13. These are differences relative to the one-row run. Evaluating which predictions were correct would require ground truth.

The sets of images affected by zero padding matched the earlier T4 study both before and after NMS. This checks which images changed within each experiment. It does not imply identical CPU and GPU predictions.

## How a zero row competes with the real prompt

For one head at one pixel, write the visual vector as `v` and the text projection as `Wt + b`. The block takes the largest dot product across text rows before scaling and applying a sigmoid. A zero text row contributes `v · b`. It beats the person prompt whenever `v · Wt_person < 0`, since the bias is common to both rows. Even a projection with no bias would let zero beat a negative score.

I traced the projected text, the dot products, the sigmoid gates and the gated image features at blocks 12, 15, 18 and 21. On image 42, the projected padding rows equaled each block's learned projection bias exactly. At block 12 they strictly beat the active row at 16,113 of 25,600 head and pixel combinations. The gate increased at 16,112 of those sites relative to the one-row run. The largest absolute gate change was 0.01214. Masking just this first block restored the winning location on image 42, though its confidence still differed (0.2698 versus 0.2614).

| Block | Padded row strictly won | Peak absolute gate change | Peak absolute feature change | Images restored by masking only this block | Newly changed images |
|---|---:|---:|---:|---:|---:|
| 12 | 63.20% | 0.0475 | 0.579 | 17 | 0 |
| 15 | 0.06% | 0.0974 | 0.846 | 0 | 0 |
| 18 | 33.58% | 0.5652 | 3.836 | 0 | 1 |
| 21 | 73.30% | 0.4359 | 3.221 | 4 | 0 |

Block 21 had the highest fraction of padding wins. Masking block 12 alone restored more post-NMS ID sets. Masking block 18 alone changed one previously matching image.

The counts above use the zero-padded run before intervention. Later blocks also receive changed visual features from earlier blocks. The fraction of sites won by padding alone cannot tell us which block mattered most to NMS.

## What I changed

I used the same dynamic ONNX graph at one and 80 rows, with FP32 CPU execution. The only active class was person. Each run used all 128 COCO128 images at 1280 × 1280, batch one. I read only the first score channel before applying the 0.15 threshold and stable class-aware NMS at IoU 0.45.

- **Repeat** fills all spare slots with the active embedding. A duplicate cannot introduce a larger maximum in exact arithmetic.
- **Mask** keeps zero embeddings and replaces their attention logits with negative infinity immediately before the chosen `ReduceMax` nodes. The classification head still sees 80 rows.
- **Zero logits** replaces those same logits with 0 in all four blocks. This isolates whether a zero score is a safe substitute for excluding a row.

I also ran exact and zero-padded inputs through the original graph without probes. I checked each image's ID differences and largest score and coordinate differences against the instrumented run. On image 42 I checked the entire detector output for exact, zero and repeat, and compared the active outputs of repeat and mask-all directly.

The [earlier T4 run](RUNTIME.md#a-fixed-shape-can-change-the-answer) compared dynamic K to a separate static graph. Here the CPU experiment isolates one prompt and one checkpoint. The [T4 follow-up](PADDING.md) tests all four maxima together across precisions and includes a separate YOLOE padding control.

## Reproduce

Use the v1.12.0 checkout and [the open workflow](OPEN.md) to generate the public assets. From the repository root, run the probe in a Python 3.10 environment with NumPy, Pillow, ONNX, ONNX Runtime and Matplotlib. The probe runs on the CPU. The initial `make open-padding` uses the existing GPU workflow and can be skipped if its files are already present.

```sh
make open-padding
python3.10 -m venv .work/attention-env
. .work/attention-env/bin/activate
python -m pip install numpy==1.24.4 pillow==11.3.0 onnx==1.16.0 onnxruntime==1.17.1 matplotlib==3.8.3
bash tools/run_attention.sh
```

The script reads `.work/open/world.onnx`, `.work/open/world.npy` and `.work/80/images`. It writes under `.work/open/attention`. I used the existing export and public COCO128 files, running the Python programs directly in two disjoint image ranges for the nine-case sweep. The capture used ONNX 1.16.0, ONNX Runtime 1.17.1, NumPy 1.24.4, Pillow 11.3.0 and three intra-op threads per process on an Intel i7-8700. The probe checks the node names and reduction axes for this specific export. Other graph optimizers or runtime versions may change floating-point details.

To check the saved measurements and regenerate the plot without downloading a model, run `python3 tools/attention_report.py results/attention`.

[Per-image traces](results/attention/attention.csv) · [Independent box comparison](results/attention/boxes.csv) · [Image 42](results/attention/control.json) · [Summary](results/attention/summary.json) · [Probe source](model/native/attention.py)
