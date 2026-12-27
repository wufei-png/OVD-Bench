# v1.17 · v8s drift diagnostic design

Diagnostic only. Do not change D64, select a provider, collect timings or
estimate population accuracy. Use the original single-L4 isolation, CPU threads,
FP32, TF32 off, production graph and CUDA settings. Reuse the archived K=1
41488 image, text and both outputs. At K=80 use all 21 rejected images and
the first five passing images in D64 order (508917, 12062, 138550, 516318,
134034). Do not run any other image. Require original CUDA hashes and native
vs CUDA maxima. Keep K=1 separate, person GT only.

Compare native CPU, mask-free CPU, PyTorch eval Conv/BN folding, the same
Torch model with actual exported Conv parameters, CPU ORT without graph
optimizations on **both** a separate unfolded export and the production
graph, default optimized ORT CPU and production CUDA. Audit every Conv
against the corresponding unfolded initializer and BN edge, including
cv3 to cv4. No vocabulary fusion. The unfolded export is a control, not a
reconstruction from folded weights. Cross-framework differences include
operator implementation; contrasts need not add or identify a single cause.

For each predefined pair report maximum absolute error across all dense
xywh and probabilities and original limit violations. At each inclusive
cutoff compare the union of winner locations (all class planes there),
candidate membership, labels, stable class-aware NMS identities and order,
and matched final xywh/winner scores. Empty maxima are undefined. Restore
boxes and use COCOeval all-area maxDets=100, sorted categories and nonignored
GT at .50/.75. Check losses, gains, matched anchor changes and FP identities.
No diagnostic outcome changes acceptance. Reserve manifest indices [64,128)
for a separate, prospective protocol subject to approval.
