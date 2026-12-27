# v1.17 · Text-prompted YOLOE on one L4

Frozen acceptance and collection protocol. Keep run outcomes in a separate report.
Use the v1.16 manifest in its original order, B=1, 1280 square, FP32, exact active width.

## Detector contract

Ultralytics 8.4.23 `YOLOEModel.predict` calls `get_tpe` on the supplied encoder rows.
Feed pre-RepRTA rows once, checked against `get_text_pe(..., without_reprta=True)`
within absolute `1e-6`. Use MobileCLIP BLT for v8s and MobileCLIP2 B for 26s.
Keep tokenizer, ordered COCO names and preprocessing common. Never share embeddings.

* v8s `YOLOESegment` emits dense center xywh and sigmoid planes. Use one winner
  per location, inclusive score cutoff and class-aware greedy NMS at IoU 0.45.
* 26s `YOLOESegment26` uses the one-to-one branch, `reg_max=1`, strides 8/16/32,
  class-aware ranking and `max_det=300`. First select 300 locations by maximum
  class score, then 300 location/class pairs across those locations. One box
  may appear with several classes. Keep all active classes and no spare rows.
  Use the upstream selector. Remove mask heads and prototypes. The production
  tensor is `[1,300,6]` in padded xyxy, score, zero-based class order. Apply only
  the inclusive cutoff and convert to center xywh. `Runtime.final` skips dense
  selection and NMS. Column zero in the resulting records is rank for 26s.
* The diagnostic graph adds `[1,4+K,33600]` **xyxy** and sigmoid planes before
  ranking. Never pass these through the v8s winner decoder. Frozen image-only
  graphs and `head.fuse(tpe)` require separate static validation and labeling.

## CPU reproduction

Use the repository's Python 3.10 dependencies and CLIP tokenizer dependencies.
In a private scratch directory provide `manifest.json` and `val2017/` from v1.16.
Use a fresh embedding cache. Run from the repository root.

```bash
export PYTHONPATH="$PWD/model:$PWD/model/native" YOLO_OFFLINE=true CUDA_VISIBLE_DEVICES=''
python -m unittest test_generations
cd .work
export PYTHONPATH="$PWD:$PYTHONPATH"
python -c 'from open_setup import prepare; prepare("yoloe"); prepare("yoloe26")'
python ../model/native/vocab_export.py yoloe26 yoloe26-probe yoloe
python ../model/native/check_generations.py
```

On image 41488, six calls per model passed on CPU. Across the six, maximum
absolute box/score deltas were 0.004944 px / 8.57e-7 for 26s and 0.043824 px /
1.52e-6 for v8s (rounded up). Reversing and remapping gave zero dense drift.
At K=5 the 26s native pair (7127, 0) yielded to (19788, 0) in ORT at the cap
near 8.3e-6. The exported boundary had three equal scores. The same swap
recurred on reverse and restore. Both evaluation cutoffs excluded it.
Changing person to bus moved the ORT first plane by up to 0.0045075 for 26s
and 0.146968 for v8s. On a disposable native 26s after the last smoke call,
fusion preserved original scores within 7.69e-9 and the edit produced zero change.

SHA-256 values for this smoke are below. Checkpoint, encoder and tokenizer
digests are enforced in `open_setup.py` and `prompts.py`. Rehash all inputs,
source files, emitted graphs and environment for each run.

```text
fe2a971b1a138bea4995f1c610486da18c05ce87056b23576201c54659062316  manifest.json
c092316743055f02adc84589d843588631ffe705fb0777178e0362d81471f4bc  ultralytics/nn/modules/head.py
25fe4100198480dc7d3fa89e103aff249c5022f762aeaae342201d34ead36b8f  ultralytics/nn/tasks.py
d081a7293fa90349d21dfbba1149347b96353248495646e598ee3e3feaa18088  ultralytics/nn/text_model.py
a820457cb4eded87cab3c72474840723fbed677ccb118f4a82199aa264154305  vocab_export.py
6918d57803c3a324e833f5c56f551806dba6f6efc6c151b11f59f1a1c55bb331  open_runtime.py
27725d976f509737156a17691ef8435913fc8badfeed8ebb6f9673733de3950b  check_generations.py
4b99536915acdc539976aedac32596889418804f7299249f185b895f7ae9dbe0  yoloe26.onnx
661403eb59dd8a78e8bfe5d27a2a6c6359bff01d85d939a37ca6eac2b31209a9  yoloe26-probe.onnx
f4d0d713382ab9946caba389178305ff6347fc27442f9d366d5241008e763d81  yoloe.onnx
a45ccb4c4aaf61bbee0f09e5893cb85a9720c5096faa1301e8afe2fd420e45a1  yoloe26-80.npy
3b1f82a2d976d251e8269fc4ac0790e8de52e0dec5b930958fd39d52e1f4a344  yoloe-80.npy
```

## D64 gate after approval

Reserve one full L4 via the scheduler. Require one visible UUID, full device
allocation and no foreign compute processes. Check allocation, UUID, memory,
clocks, temperature, process list and restarts throughout. Stop on overlap.
Validate the CUDA 12 / cuDNN 9 libraries and ORT 1.20.2 provider in the actual
container. Set `NVIDIA_TF32_OVERRIDE=0` before startup, verify `use_tf32=0`
and HEURISTIC convolution search on both sessions. Trace device placement
outside timing, including both TopK nodes and host copies. Reject detector
CPU fallback. Keep native PyTorch 2.10.0 on CPU as the independent reference.

Run `python model/native/generation_run.py RUN_DIRECTORY` in that environment, with the
reserved GPU visible. Require 768 unique image/model/case records, 768 native
forwards, 768 production ORT forwards and 384 diagnostic ORT forwards.
Hash each input tensor. In one session per graph run person, first five,
reversed five, replace person with bus, original five, all 80. Require
first-plane change above 1e-6 per edit with identical other planes and boxes,
exact restoration, inverse class mapping and exact production/probe ranks.
Fail on missing text or stale edits. Preserve the first failure before scaling.

* Freeze absolute limits of 0.05 padded pixel and 1e-4 probability, no relative
  tolerance. Check every active dense value, shape, range and finiteness.
* Verify ranked scores and gather pairs against each graph's own dense values.
  Require unique location/class pairs, valid first-stage membership and exact
  IDs away from ties. Record boundary multiplicity, scores and lost/gained pairs.
  Allow membership swaps only within twice the observed max score delta of the
  cap. Require identical retained location/class sets at 0.15 and 0.001 after
  each decoder, including inverse permutations. Investigate any failure without
  widening limits in the same run.
* Before formal timing, repeat D64 K=80 through the actual bound `Runtime.final`
  and require exact host rows versus replay of the same graph. Verify v8s CUDA
  selection against CPU winners and 26s against the ranked output. Reject any
  additional suppression. These 128 calls are separate from the session checks.

Use a new directory per attempt. Set `STUDY_UUID` from the full-card allocation,
watch the allocation and processes externally and signal violations with `overlap`.
Seal the protocol, model code, weights, embeddings, graphs, filter, manifest and
runtime dependencies in `freeze.sha256` before launch. Verify it again before
collection. Check each K=80 bound tensor hash against the ordinary ORT call.
Complete D64 diagnostics even on numeric rejection. Compare decisions independently
at both cutoffs, save the first native and exported arrays per failure type and
model, then stop before quality or timing if any gate fails. Invalid inputs,
execution failures and isolation violations stop immediately. Diagnose numeric
drift separately from selection changes. No threshold adjustment or automatic retry
of a rejected treatment.

## Paired study conditional on parity

Run 5,000 manifest images once per model at K=80. Save v8s winners and 26s
ranked rows. Map contiguous channels through sorted COCO category IDs, restore
and clip to source coordinates. Report per-GT loss/gain and FP at IoU 0.50/0.75
and COCO AP at 0.15 and 0.001. Label 0.001 as capped wherever rank 300 clears
the floor. Report cap frequency at both cutoffs. Match final boxes across models
by same-class geometry, one-to-one in descending IoU at 0.50 and 0.75, with
stable index tie breaks. Avoid comparing ranks with anchors.

Time 125 paired blocks of 40 images, two rounds, AB/BA by block parity and
reverse order on round two. Three warm-ups per model per block per round.
Start with v8s on block zero. Warm up on the first three block images.
Require every timed and warm-up final array to reproduce the quality hash.
Exclude preprocessing, encoding, binding and synchronized upload. Include
execution through synchronized host-ready detections at 0.15 via `Runtime.final`.
Report P50/P95, paired differences and 95% intervals resampling whole blocks
with both rounds together. Separate logical output bytes (11,289,600 v8s,
7,200 26s) from measured transfers. Attribute results to complete configurations.

Plan for 10,000 quality, 20,000 timed and 1,500 warm-up calls after the pilot.
At the historical T4 mean of 40.26 ms, 31,500 calls alone take 21.1 minutes.
Provision 0.5–1.25 device hours for the formal pass, plus 0.25–0.75 hours
for parity and setup on the reserved host, and 0.25–1 separate CPU hours.
These are planning allowances. Reforecast from D64, including CPU reference
time. Reserve 10–16 GiB scratch plus staged dependencies and input files.
Stream diagnostics, retain exceptions, and keep at least 10 GiB filesystem
headroom. Queueing, new image builds, transfers and retries are extra.
