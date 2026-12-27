# Deployment collection and transport accounting

Apply [the sealed holdout rules](V1_17_DEPLOYMENT.md) and the original
[execution and timing schedule](V1_17_PROTOCOL.md). Use a new run directory.
Set STUDY_UUID and STUDY_SEAL (SHA-256 of freeze.sha256) externally. Include
all code, protocols, dependencies, assets, allocation and monitoring scripts
in the seal. Keep private environment and device identifiers out of releases.

    python model/native/deployment_run.py RUN

Require 768 unique cases, required inverse/GT checks, 128 bound checks and
a second seal check. Dense and deployment failure counters are separate.
No deployment failure permits collection. For completed runs only:

    python model/native/deployment_quality.py RUN
    python model/native/deployment_timing.py RUN

Match restored, clipped nonempty boxes by same class and descending IoU;
break ties by v8 then 26 row order. Report changes from v8 to 26. Bootstrap
2,000 times (seed 117), resampling 125 paired blocks with both rounds together.
Use percentile 95% intervals. Delta is 26 minus v8 at the same image and
round; report quantiles of differences separately from endpoint quantiles.

## Return paths at the timed 0.15 cutoff

* Logical FP32 model output on device: v8 84 × 33,600 × 4 = 11,289,600 B;
  26 300 × 6 × 4 = 7,200 B. The extra diagnostic output is never timed.
* Estimate useful endpoint GPU-to-host payload from actual row counts,
  not a bus counter. In filter.cu, run_open selects mode 6: the GPU writes
  C seven-float rows directly into mapped pinned host memory; only the
  four-byte count uses explicit D2H cudaMemcpy. Estimate 4 + 28C bytes
  before host NMS. For 26 the whole 7,200-byte ranked tensor reaches the
  host via output.numpy() before thresholding. Break-even C=257.
* host_bytes is measured final array nbytes, 28F for either model; the
  conversion can even make it larger than the ranked tensor. Never add
  these bytes to the transfer estimate. Quality/validation-only diagnostic
  readbacks, input uploads and internal shape/control traffic are excluded.
* Physical PCIe traffic is **not measured**. Mapped writes, packet overhead,
  transaction sizes and runtime copies prevent inferring it from array sizes.

Read the filter count after the clock stops. Use the returned thresholded
row count for 26 (not an estimate of uncapped candidates). Check repeatability.
Relate each endpoint's counts to its own two-round mean ms per image using
Pearson correlation and fixed count bins 0, 1–9, 10–49, 50–99, 100–256, 257,
258+. Also compare paired payloads per image. These are descriptive, not
causal or transfer timings. Exclude warm-ups. If rejected, provide only
untimed bound payload estimates and no latency analysis.
