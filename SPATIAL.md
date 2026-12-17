# Two ways a person detection changed

The [128-image ablation](ATTENTION.md) found 26 images where zero padding changed the location IDs after NMS. On 20, every box still matched a reference box at IoU ≥ 0.50. The other six changed the number of detections. I chose one example from each group to trace the scores.

## Image 165 · a score crossed the cutoff

The thin box at the left edge of the upper-right panel survived only with zero padding. The score at location 33120 rose from 0.14169 to 0.15139. That cleared the 0.15 threshold and the box survived NMS. Location 33016 also overtook 33015. Three of the four detections matched the three one-row boxes at IoU ≥ 0.50. This comparison says nothing about whether the extra box is correct.

![Image 165 in the four configurations. Zero padding adds a narrow fourth box at the left edge.](results/spatial/boxes-165.png)

[USACE division visit to Europe District coincides with German Fasching celebrations](https://www.flickr.com/photos/europedistrict/6886413159/) by U.S. Army Corps of Engineers Europe District, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Resized, padded, annotated and arranged in four panels. [Scores and boxes](results/spatial/case-165.json)

![Four block grids for image 165 with strict wins, absolute gate differences and absolute feature differences](results/spatial/maps-165.png)

### How to read the maps

Each column is one attention block. The dashed outline shows the image inside the same square input as the panels above. For image 165 the 1280 × 1072 content starts at y = 104. The first row counts the fraction of heads at each grid cell where a padded row strictly beat the person row in the zero-padded run. Ties do not count. A cell can have different winners across heads.

The second row shows the largest absolute sigmoid gate change across heads at each cell. The third shows the largest absolute change across channels in the gated image features. Both compare zero padding with one row. Colors share a linear scale within each row of a figure. Each grid is enlarged with nearest-neighbor sampling. A dark cell can still have a small change.

The grid resolutions differ, and later blocks receive features affected by earlier blocks. The grids show approximate spatial alignment with the input. They do not map a bright cell to a particular detection or identify its cause. The numbered locations below the detection panels are flattened detector indices. The [single-block interventions](ATTENTION.md) test how the final IDs respond to changing each maximum.

## Image 42 · two locations exchanged rank

Both scores stayed above threshold. The one-row run kept 32895 and the padded run kept 32934. The two surviving boxes had IoU 0.885. The gray bars mark the letterbox area. This public panel shows the actual predicted coordinates on a blank canvas. Use the local option below to see the photograph.

| Person score | One row | Zero padding | Repeat | Mask all four |
|---|---:|---:|---:|---:|
| 32895 | 0.26141 | 0.24400 | 0.26141 | 0.26141 |
| 32934 | 0.24737 | 0.26314 | 0.24737 | 0.24737 |

![Image 42 detection geometry with one surviving box in each condition](results/spatial/boxes-42.png)

![Image 42 attention grids with padding wins and absolute differences](results/spatial/maps-42.png)

At block 12 the padded rows won 16,113 of 25,600 comparisons. Excluding them only at that block brought back location 32895, with a score of 0.2698. [Four-case measurements](results/spatial/case-42.json) · [Original nine-case control](results/attention/control.json)

## Regenerate

Use the v1.12.0 checkout. Follow [the setup for the CPU probe](ATTENTION.md#reproduce) through package installation. The full sweep is optional. From the repository root with the CPU environment active, run

```sh
PYTHONPATH=model:model/native python model/native/spatial.py
```

Outputs go to `.work/open/spatial`. Pass `--local-photo` for private inspection of image 42 with its background. The script also accepts `--base`, `--images` and `--out`. JSON lists each retained record as location, class, score, center x, center y, width and height in padded input coordinates.

The original experiment ran 128 images × 9 conditions (1,152 calls), 256 additional calls on the original graph for the box comparison and a separate [image 42 check](model/native/attention_control.py). These figures use two images × four conditions in a fresh CPU FP32 pass with the same graph, embeddings, runtime and preprocessing. This is a selected illustration of the original experiment. It adds no independent test images or performance measurements.
