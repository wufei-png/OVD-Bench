# From a slow copy to a different box

I started with a deployment question. Could I keep CPU non-maximum suppression (NMS) and stop sending every score across PCIe? A later test found that the way I filled unused score slots could change which boxes the detector produced. The distinction is where the change takes place. Reading fewer rows after inference saves transfer work. Changing the text before inference can change the visual features.

[Experiment records](EXPERIMENTS.md) · [Deployment choices](DECISIONS.md) · [Reproduction](REPRODUCE.md)

```mermaid
flowchart TD
    A["Full readback dominated a narrow link"] --> B["Path B returns qualifying rows"]
    B --> C["Can a standard ONNX graph do it?"]
    C --> D["Profile revealed CPU ArgMax"]
    D --> E["Resolve ties on device and tune reductions"]
    B --> F["Reuse buffers and test mapped writes"]
    E --> G["Compare complete paths on T4"]
    F --> G
    G --> H["Tune convolutions, precision and JPEG scheduling"]
    G --> I["Vary active rows and survivor density"]
    I --> J["Challenge the CPU baseline with a smaller copy"]
    I --> K["Change the actual vocabulary and compare YOLOE"]
    K --> L["Trace padding through four attention maxima"]
    L --> M["Repeat the intervention in mixed precision"]
    H --> N["Batch images in one detector call"]
```

## 1. How much of the CPU path was actually scanning?

The original 72-prompt exploration compared a redundant host copy, strided and contiguous CPU scans and GPU selection. The public replay uses the official checkpoint and public inputs. Its measurements start after upload. I kept the original 80-slot tensor layout and the first 72 scores. A single 1280² image produces 33,600 locations. Four coordinates and 80 FP32 scores per location cost 11,289,600 bytes.

On the [GTX 1060 at Gen3 ×1](GTX1060.md), copying alone took 13.724 ms at the median. Copying and scanning took 14.410 ms. Even eliminating the entire scan would leave the copy. Path B runs one CUDA thread per location, selects the highest active score and returns qualifying records. Atomic appends can arrive out of order. Sorting by location restores the reference order before stable NMS. With 12 survivors the logical transfer was 340 bytes including the count. Path B took 0.085 ms and matched the ordered records in 1,280 pairs. The detector was outside this timer.

## 2. Could the graph do the same job?

An ONNX graph promised a simpler integration. The output was small, yet the [provider trace](results/history/prototype.csv) showed a host copy of 72 × 33,600 scores immediately before CPU ArgMax. The [revised trace](results/history/priority.csv) shows all 22 executed operators on CUDA. The graph gathers qualifying columns and assigns higher priority to earlier classes on ties. On that link the prototype and v1.0 filter medians were 13.898 and 0.914 ms.

Replacing a batch Gather with Squeeze and reducing across classes with MaxPool helped on CUDA. In the [v1.1 comparison](model/results/README.md) the filter fell from 0.907 to 0.447 ms while detector plus filter went from 67.508 to 66.989 ms. Those experiments used different text features. On CPU the pooling variant took 7.240 ms against 2.222 ms for the baseline. The CPU export kept ReduceMax.

## 3. Did native CUDA still justify its complexity on a wider link?

I repeated the comparison on a [Gen3 ×16 T4](HISTORY.md) with checkpoint embeddings. Removing the extra host copy and scanning contiguous rows moved the detector median from 58.286 to 52.962 ms. The native mapped path reached 50.758 ms and combined ONNX 50.158 ms. In a four-round repeat native led 50.593 to 50.816 ms. The order flipped, so integration cost became a better tie-breaker.

In isolation, retaining CUDA candidate buffers cut 0.160 to 0.100 ms. Writing directly to mapped host memory reached 0.084 ms. A second pass to recover class IDs took 0.103 ms. Four independent maxima took 0.090 or 0.118 ms depending on block size. I kept the simple kernel. Later, in the [80-class run](FIXED.md), reuse beat mapped on median filter time (108.0 vs 128.8 µs). Mapped remained useful for its small workspace and direct host output.

## 4. What was left after filtering?

The detector dominated. In the [four-way trial](model/native/runtime4.csv) switching cuDNN search from DEFAULT to HEURISTIC took 51.635 to 43.343 ms. Graph replay brought that to 42.889 ms. Tiny score differences survived the change in convolution algorithm. The [repeat](model/native/final2.csv) also showed an order effect. Each variant ran first once per image.

Then I paired FP32, mixed ONNX and TensorRT on the same images. The [72-class study](HISTORY.md) showed a large latency gain and real candidate changes. Of 138 TensorRT candidate additions and losses, 102 were near the cutoff. The [per-image data](results/history/precision72.csv) are now available. JPEG decoding and CPU NMS became worth overlapping with inference. Worker count helped TensorRT more consistently than FP32.

## 5. Could someone else reproduce the results?

I switched the public default to all 80 COCO classes. COCO128 had 126 usable label files, 929 boxes in 71 categories, versus 857 in 64 categories for the first 72. I kept a separate [72-class regression](VERIFICATION.md). The v1.4 and v1.5 TensorRT medians in that rerun were 10.37 and 10.44 ms. A fresh build can change predictions. The [80-class results](FIXED.md) came from their own run, with FP32 retained as the comparison point.

## 6. How much does a prompt cost?

The first sweep scanned prefixes of the same 80-score output. It measured decoder cost. Real prefixes also change how many locations qualify, so I generated tensors with controlled survivor counts. Dense outputs put pressure on record writes and CPU sorting. This raised two separate questions about the CPU baseline and the detector itself.

[The smaller-copy question](https://github.com/orgs/ultralytics/discussions/27773#discussioncomment-20455652) exposed an avoidable penalty. I reran the detector through identical CPU NMS in every path order. At K=1 a pinned prefix saved 1.010 ms over full readback. Mapped filtering saved another 0.137 ms in the [paired analysis](ROWS.md). With synthetic inputs, the first CPU lead at K=1 shifted from 16,800–33,600 to 1,024–2,048 survivors. The busiest real image had 115. I would try the small copy first in an existing single-class CPU application.

## 7. What if K changes inside the detector?

I exported [runtime text inputs](RUNTIME.md) for YOLO-World and YOLOE. Dynamic and exact static shapes produced identical ordered candidates in the FP32 comparison. Freezing and folding a stable vocabulary saved 6–9% in the tested cases. A separate-block slowdown at K=40 prompted caution about comparisons across time. Alternating both models on shared inputs gave YOLOE 958 wins in 960 timings. The [dataset comparison](EVALUATION.md) favored World on COCO and YOLOE on the selected LVIS overlap.

Keeping the person embedding fixed while adding 79 labels changed final person IDs on 61 images for World and one for YOLOE. Reordering five labels changed none after remapping. The prompt set itself belongs in a reproducible evaluation.

## 8. Why did ignoring unused channels fail?

On 26 images, even adding zeros changed the final person IDs. Repeating the active embedding preserved the IDs. [The community explanation](https://github.com/orgs/ultralytics/discussions/27781#discussioncomment-20469558) suggested testing the maximum over text cues. With all 79 zero rows still present I excluded their logits from four attention reductions. That restored the one-row IDs on every image. Setting logits to zero changed 74 images because zero can beat a negative score.

The [CPU ablation](ATTENTION.md) reproduced the same affected images as the T4 comparison. Only six changed the number of boxes. The [spatial study](SPATIAL.md) follows a score crossing the threshold and a pair of locations exchanging rank. This is why I check both ordered records and geometric agreement before drawing conclusions about deployment.

## 9. Do the conclusions survive a shape change?

Changing the number of rows can break a tie even when the added rows duplicate an active cue. The [mixed precision study](PADDING.md) found an example on image 294. It also exposed a limitation of testing a fix with a second engine. The two TensorRT plans differed even with all 80 rows active.

Changing the number of images introduces another shape choice. The [batch comparison](BATCH_INFERENCE.md) keeps 80 text rows and varies the image count in one detector invocation. It pairs synchronized timings with the candidate and box differences for each size.

## 10. Can the same graph give different detections after a rebuild?

The [18-plan study](REBUILDS.md) replayed the original TensorRT plans and then built fresh ones from the same inputs. At K=80, two World opt5 builds both returned 831 boxes but disagreed on the final IDs of 31 images. The three YOLOE opt80 builds agreed on every candidate despite differences in the named tactics. Keeping the exact validated plan makes the comparison reproducible on the tested device.
