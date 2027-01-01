# Capped Adam moments: OASIS validation

Implemented on `feat/adam-moment-scale`, branched from **latest main `4e59608`**, including merged PR #124 compact tiled CC and PR #125 fused Gaussian smoothing. The benchmark implementation commit is `9345cd0`. The public option is **`optimizer_params={"adam_moment_scale": value}`**, default **1**. Any nondefault value must occur in the registration scales list. See [the feature documentation](adam_moment_scale.md).

## Method

All **19 official OASIS validation pairs**, native 192 × 224 × 160, FP32 scalar images and displacement, compositive Greedy registration with Adam. Scales 4/2/1, iterations 200/100/50, LR .25, beta1 .1, beta2 .99, compose_n 1, scaledown enabled, gradient sigma 1, warp sigma .25. Compact tiled CC window 15, rectangular/Gaussian × ANTs/filtered gradients, regularizers 1e-5, Gaussian CC sigma 1.5. No optimizer settings besides the moment cap change between rows. The existing default bias-correction step reset at optimization level changes is preserved.

Each cap has **76 registrations** (19 pairs × four CC configurations); **228 registrations** total. All comparisons were serialized on the same physical RTX 6000 Ada GPU (`GPU-b9927643-e14b-fcdb-e176-8934940a4b80`), PyTorch 2.11.0+cu128, TF32 disabled. Moment-cap order rotates between pairs. CPU/SimpleITK threads are capped at two, and shapes/backends are warmed outside measurement.

Time is synchronized wall-clock time around `registration.optimize()` only. Peak is maximum **allocated**, not reserved, GPU memory during optimization. Image loading and segmentation evaluation are excluded. Labels remain on CPU until the optimization peak is captured and GPU label copies are freed after every evaluation. These are measured timing means from this workstation; small differences can vary across runs.

## Overall comparison

Dice and time are means over the 76 registrations per cap. Peak is the maximum across those registrations.

| `adam_moment_scale` | Mean Dice | Paired Dice change | Optimization time | Optimization peak | Both moment tensors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.791112 | +0.000000 | 0.494 s | 480.65 MiB | 157.50 MiB |
| 2 | 0.789774 | -0.001338 | 0.455 s | 342.83 MiB | 19.69 MiB |
| 4 | 0.781483 | -0.009629 | 0.447 s | 326.13 MiB | 2.46 MiB |

- **Scale 2:** peak allocation falls **28.7%**, time falls **8.0%**, and mean Dice falls **0.001338** (about 0.134 Dice percentage points).
- **Scale 4:** peak allocation falls **32.1%**, time falls **9.5%**, and mean Dice falls **0.009629** (about 0.963 Dice percentage points).
- Relative to cap 2, cap 4 saves only **16.71 MiB** more peak memory and **0.008 s** more time, with a further **0.008291** mean Dice loss. Cap **2** is the better measured tradeoff here; default **1** retains the original accuracy and behavior.

The worst individual pair/mode Dice change was **-0.005832** for cap 2 and **-0.023438** for cap 4. Coarse-grid updates can lose spatial detail even though the displacement remains full resolution. The optimizer proposal is implemented directly: the full gradient is restricted first, and the second moment uses the **square of the restricted gradient**, not the restriction of its square. No accuracy-preserving residual update or alternate optimizer was substituted.

## Per-configuration results

Each entry averages all 19 validation pairs. Memory peaks are constant within each cap in this run.

| CC configuration | Cap 1 Dice | Cap 2 Dice | Cap 4 Dice | Cap 1 time | Cap 2 time | Cap 4 time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rectangular / filtered | 0.793133 | 0.791342 | 0.783308 | 0.541 s | 0.504 s | 0.496 s |
| rectangular / ANTs | 0.794199 | 0.792893 | 0.782955 | 0.447 s | 0.403 s | 0.395 s |
| gaussian / filtered | 0.793360 | 0.792191 | 0.783660 | 0.540 s | 0.507 s | 0.500 s |
| gaussian / ANTs | 0.783757 | 0.782670 | 0.776011 | 0.449 s | 0.405 s | 0.397 s |

## Memory and numerical behavior

At scale 1, cap 1 stores moments at 192 × 224 × 160; cap 2 stores them at 96 × 112 × 80; cap 4 stores them at 48 × 56 × 40. Both FP32 moment tensors therefore occupy 157.50, 19.69 and 2.46 MiB. Actual tensor shapes and byte counts were checked and recorded after every registration.

When grids differ, one temporary coarse field holds the restricted gradient and then the Adam update. Native PyTorch output-aware bilinear/trilinear resampling writes the projected update directly into the existing displacement-gradient storage. The coarse temporary is released before composition, and no full-resolution moment/master copies or cached identity grids are created. A focused CUDA allocation test verifies no full-volume upsampling temporary.

Overall memory does not scale solely with moment storage: full-resolution images, displacement, gradients, compact CC state and composition buffers remain. Diminishing peak-memory returns between caps 2 and 4 reflect these remaining allocations. The cap-1 peak of 480.65 MiB differs from the earlier 481.40 MiB report by allocator block slack/warmup behavior; all rows above were measured together under the same benchmark conditions.

The default result **matches the previous merged-main Dice exactly in all 76 pair/mode comparisons**. Independent checks against the original `4e59608` optimizer also passed **288 bitwise tensor comparisons**, covering 2D/3D, FP32/BF16, scales 4/2/1, omitted/default-explicit settings, moments, gradients and displacement values. The default path was checked to avoid update resampling entirely.

## Tests

**887 focused/regression tests passed**, retaining existing numerical tolerances. New tests cover schedule validation, default acceptance when 1 is absent from the schedule, moment shape/storage ownership and carry-over, reset/reset_step semantics when moment shapes stay fixed, dtype preservation, independent projected-Adam reference updates, weight decay ordering, odd sizes and strided resampling, Greedy/SyN optimizer_params integration without mutating user dictionaries, full-displacement-resolution normalization, output-buffer memory behavior and CPU moment offload. Existing CC, fused smoothing, autograd, masks, routing and reference-cycle tests pass.

The feature applies to compositive `WarpAdam`; PyTorch's separate geodesic optimizer and spatially sharded fields are explicitly rejected for this option rather than silently applying incorrect grid semantics. Existing configurations that do not pass the option retain their behavior. The OASIS analysis is FP32; BF16 numerical tests do not establish BF16 OASIS accuracy.

## Reproduction

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.benchmark_adam_moment_scale \
  --dataset /path/to/OASIS --moment-scales 4 2 1 \
  --output /tmp/adam-moment-scale-oasis.jsonl

python -m pytest tests/test_adam_moment_scale.py tests/test_field_smoothing.py \
  tests/test_tiled_fusedcc.py tests/test_arbitrary_tiled_fusedcc.py \
  tests/test_compact_fusedcc_state.py tests/test_fusedcc_backend_selection.py \
  tests/test_fusedops_crosscorrelation.py::test_fused_cc_correctness \
  tests/test_fusedops_crosscorrelation_2d.py::test_fused_cc2d_correctness \
  tests/test_masked_greedy_fidelity.py tests/test_masked_greedy_fidelity_3d.py \
  tests/test_optimizer_no_reference_cycle.py tests/test_adam_reset_default.py -q -x
```

Use the compiled extension from merged PR #124/#125; this feature requires no extension changes. The benchmark validates source/extension/dataset metadata before resuming. [Machine-readable aggregate results](adam_moment_scale_oasis.json) include source hashes, actual moment shapes/storage, per-configuration metrics and paired Dice-delta bootstrap intervals. The bootstrap resamples the 19 pairs as clusters, keeping the four modes together; it does not treat the 76 registrations as independent subjects. No image volumes or segmentation labels are included in the committed report.

See also [the window-5 OASIS comparison](adam_moment_scale_window5_oasis.md) for
all-19-pair results with the smaller CC window.
