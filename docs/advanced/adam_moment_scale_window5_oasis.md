# Capped Adam moments with CC window 5: OASIS validation

Follow-up to [window 15](adam_moment_scale_oasis.md), using the same `feat/adam-moment-scale` implementation built on merged PR #124 compact tiled CC and PR #125 fused smoothing. No optimizer or kernel implementation changes were made for this experiment. Benchmark source commit: `4830350`.

## Method

All **19 official OASIS validation pairs**, native 192 × 224 × 160, FP32 images/displacement, compositive Greedy registration, Adam. Scales 4/2/1, iterations 200/100/50, LR .25, beta1 .1, beta2 .99, compose_n 1, scaledown enabled, gradient sigma 1, warp sigma .25, regularizers 1e-5, Gaussian CC sigma 1.5. The experiment changes **only CC window size from 15 to 5**. Metadata verifies identical executable source hashes, compiled-extension hash, dataset manifest and all other model settings between the two experiments.

Each moment cap has 76 registrations: 19 pairs × rectangular/Gaussian × ANTs/filtered gradients. **228 registrations** total. Comparisons use the same physical RTX 6000 Ada GPU (`GPU-b9927643-e14b-fcdb-e176-8934940a4b80`), PyTorch 2.11.0+cu128, TF32 disabled, CPU/SimpleITK threads capped at two. Cap order rotates between pairs. All backends and shapes are warmed outside measurement.

Times are synchronized mean wall-clock durations of `registration.optimize()` only. Peak is maximum allocated GPU memory during optimization. Segmentation labels remain on CPU until this peak is captured and are freed from the GPU after each evaluation. Image loading and evaluation are excluded from timing/memory. Small timing differences can vary across runs.

## Window-5 results

| `adam_moment_scale` | Mean Dice | Paired Dice change from cap 1 | Optimization time | Optimization peak | Both moments |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.788161 | +0.000000 | 0.382 s | 480.65 MiB | 157.50 MiB |
| 2 | 0.787120 | -0.001041 | 0.343 s | 342.83 MiB | 19.69 MiB |
| 4 | 0.780037 | -0.008124 | 0.337 s | 326.13 MiB | 2.46 MiB |

## Window 5 versus window 15

Each entry compares the same moment cap and the same 76 pair/mode configurations. The two window experiments ran separately on the same GPU; this is not an interleaved window-size timing experiment.

| Moment cap | Window-15 Dice | Window-5 Dice | Dice change | Window-15 time | Window-5 time | Time reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.791112 | 0.788161 | -0.002952 | 0.494 s | 0.382 s | 22.8% |
| 2 | 0.789774 | 0.787120 | -0.002654 | 0.455 s | 0.343 s | 24.6% |
| 4 | 0.781483 | 0.780037 | -0.001447 | 0.447 s | 0.337 s | 24.6% |

Peak memory is unchanged from the window-15 run at each moment cap: gradient smoothing/composition, rather than CC filtering, still determine the overall peak.

## Per-configuration window-5 results

Each entry averages all 19 pairs.

| CC configuration | Cap 1 Dice | Cap 2 Dice | Cap 4 Dice | Cap 1 time | Cap 2 time | Cap 4 time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rectangular / filtered | 0.792569 | 0.791244 | 0.783963 | 0.394 s | 0.357 s | 0.350 s |
| rectangular / ANTs | 0.784746 | 0.783733 | 0.776969 | 0.368 s | 0.329 s | 0.322 s |
| gaussian / filtered | 0.791620 | 0.790588 | 0.783009 | 0.393 s | 0.357 s | 0.352 s |
| gaussian / ANTs | 0.783708 | 0.782916 | 0.776206 | 0.371 s | 0.330 s | 0.325 s |

At window 5, cap 2 reduces memory **28.7%** and optimization time **10.1%**, with a mean Dice change of **-0.001041** versus cap 1. Cap 4 reduces memory **32.1%** and time **11.7%**, with a Dice change of **-0.008124**. Worst individual pair/mode changes are **-0.004243** and **-0.016905**, respectively. Defaults remain unchanged.

## Reproduction

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.benchmark_adam_moment_scale \
    --dataset /path/to/OASIS --kernel-size 5 --moment-scales 4 2 1 \
    --output /tmp/adam-moment-scale-window5.jsonl
```

[Machine-readable results](adam_moment_scale_window5_oasis.json) include per-configuration metrics and source/extension hashes. The unchanged implementation previously passed 887 focused/regression tests; this experiment adds all-19-pair end-to-end validation at width 5. No patient images or labels are included in the report.
