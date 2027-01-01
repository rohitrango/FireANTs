# Three-way CC comparison with fused Gaussian smoothing

The previous multi-pass tiled implementation is restored on `feat/arbitrary-tiled-fusedcc` (PR #124). Compact tiled CC is preserved separately on `feat/compact-tiled-fusedcc`. Both branches include exactly the same fused field-smoothing kernel and integration. `fusedcc` selects the corresponding branch's tiled implementation; `untiled_fusedcc` retains the original CC implementation. No new loss mode is introduced.

## Total optimization time, peak allocation, and Dice

All 19 official OASIS validation pairs at native 192 × 224 × 160 resolution. Each row averages 76 registrations: rectangular/Gaussian × ANTs/filtered gradients × 19 pairs. Window width 15, FP32 Adam, scales 4/2/1, iterations 200/100/50, LR 0.25, beta1 0.1, beta2 0.99, compose_n 1, scaledown enabled, gradient sigma 1.0, warp sigma 0.25, regularizers 1e-5, Gaussian CC sigma 1.5. TF32 disabled; CPU/SimpleITK threads capped at two.

All primary measurements use the **same physical RTX 6000 Ada GPU** (`GPU-b9927643-e14b-fcdb-e176-8934940a4b80`), PyTorch 2.11.0+cu128. Runs on that GPU were serialized. Timing is synchronized wall-clock time around `registration.optimize()`; image loading and segmentation evaluation are excluded. Peak is the maximum allocated GPU memory during optimization across the row's cases. Labels stay on CPU until the optimization peak has been captured, and GPU labels are freed after evaluation. These are observed timing means, not fixed-clock performance guarantees.

| Smoothing | CC implementation | Optimization (s) | Optimization peak (MiB) | Mean Dice |
| --- | --- | ---: | ---: | ---: |
| convolution | untiled | 1.370 | 638.9 | 0.791112 |
| convolution | previous tiled | 1.058 | 638.9 | 0.791112 |
| convolution | compact tiled | 1.079 | 638.9 | 0.791112 |
| fused | untiled | 0.785 | 606.8 | 0.791112 |
| fused | previous tiled | 0.489 | 607.0 | 0.791112 |
| fused | compact tiled | 0.505 | 481.4 | 0.791112 |

Every individual Dice result is identical across all six configurations; agreement is not limited to the rounded pooled means. Secondary all-19-pair runs on the other workstation GPU also have identical Dice, but their timings are excluded from the primary comparison.

Fused smoothing reduces previous-tiled optimization time by **53.8%** and compact-tiled time by **53.2%** relative to their own convolution-smoothing baselines. With fused smoothing, previous tiled is the fastest measured pooled configuration. Compact tiled takes **3.2% more time**, while using **20.7% less peak memory** than previous tiled.

The previous tiled branch remains the default for the requested runtime priority. Compact tiling is now a useful memory alternative: overall peak is **24.7% lower** than its original baseline. Runtime differences vary by CC gradient mode, as the detailed table shows.

## Per-configuration results

Each timing is a mean over 19 pairs on the same primary GPU. All implementations and both smoothers have the Dice shown in the second column.

| Window / gradient | Dice | Untiled, convolution (s) | Previous, convolution (s) | Compact, convolution (s) | Untiled, fused (s) | Previous, fused (s) | Compact, fused (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rectangular / filtered | 0.793133 | 1.433 | 1.136 | 1.136 | 0.843 | 0.561 | 0.554 |
| rectangular / ANTs | 0.794199 | 1.247 | 0.976 | 1.019 | 0.669 | 0.417 | 0.453 |
| gaussian / filtered | 0.793360 | 1.492 | 1.138 | 1.134 | 0.905 | 0.564 | 0.558 |
| gaussian / ANTs | 0.783757 | 1.307 | 0.984 | 1.027 | 0.724 | 0.416 | 0.455 |

The same metrics, including per-configuration optimization peaks, are available in [machine-readable aggregate results](gaussian_smoothing_results.json). Raw volumes and labels are not included.

## What changed

The fused smoother reads channels-last fields directly, including strided layouts. One CUDA tile computes slow → middle → fast filtering, with zero padding and rounding to the field dtype after each axis. Gaussian weights retain their existing construction. The kernel uses shared memory rather than full-volume intermediate buffers. FP32/BF16/FP16 and 2D/3D are supported, including anisotropic odd kernels through width 63 where shared memory and device limits permit. Unsupported cases retain convolution filtering.

Autograd saves only the small kernel vectors, not field-sized intermediates. Its backward reverses the axis order and taps, matching the transpose of the original filtering operation; higher derivatives are supported. Greedy/SyN forward smoothing and gradient smoothing hooks use the helper. The single-device SGD/Adam update writes the final smoothed composed field directly into the existing warp buffer, after the old warp has been consumed by composition. Input and output storage are distinct, avoiding in-place stencil races. Distributed optimizer smoothing retains its halo-aware convolution implementation.

Before this change, Adam warp smoothing overlapped three additional 78.75 MiB field buffers and set the overall ~639 MiB peak. Removing them exposes CC as the previous-tiled branch's memory bottleneck (~607 MiB). Compact CC now reduces the overall peak to ~481 MiB, so its lower loss memory finally affects end-to-end optimization memory.

The previous tiled CUDA kernel and Python autograd wrapper are identical to commit `7adb4b4`. The compact tiled kernel/wrapper are identical to `f58bd9e`. The original untiled CC Python implementation and `CrossCorrelation.cu` remain unchanged on both branches.

## Validation and reproduction

- **832 tests pass** on previous tiled; **852 tests pass** on compact tiled, including its compact-state regressions.
- New smoother tests cover forward/backward against convolution in 2D/3D and FP32/BF16/FP16; strided inputs/outputs; partial tiles; widths 1/3/5/7 and anisotropic/asymmetric taps; higher derivatives; CUDA streams; preallocated-output validation; CPU/FP64 and trainable-kernel fallback; no field-sized saved tensors; bounded scratch; and repeated SGD/Adam updates against independent convolution smoothing.
- Existing numerical tolerances are unchanged. Tests also cover CC modes, masks, registration routes, retained graphs, fallback, and optimizer reference-cycle regressions, including SyN.
- Native OASIS registration Dice above covers FP32. Reduced-precision correctness is tested with synthetic inputs; no BF16 OASIS accuracy result is claimed here.

Use the normal extension build (`MAX_JOBS=2`; node-local build/cache/output directories) on each branch. Baseline measurements use commits `099899b` (previous) and `f58bd9e` (compact), before fused smoothing. Updated benchmark metadata records the compiled extension hash, smoothing capability, CC state version, and relevant source/dataset hashes so incompatible output files cannot be resumed accidentally.

```sh
# On each branch, select that branch's matching compiled extension in PYTHONPATH.
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.benchmark_tiled_registration \
  --dataset /path/to/OASIS --kernels 15 --output /tmp/branch-specific-results.jsonl

python -m pytest tests/test_field_smoothing.py tests/test_tiled_fusedcc.py \
  tests/test_arbitrary_tiled_fusedcc.py tests/test_fusedcc_backend_selection.py \
  tests/test_fusedops_crosscorrelation.py::test_fused_cc_correctness \
  tests/test_fusedops_crosscorrelation_2d.py::test_fused_cc2d_correctness \
  tests/test_masked_greedy_fidelity.py tests/test_masked_greedy_fidelity_3d.py \
  tests/test_optimizer_no_reference_cycle.py tests/test_adam_reset_default.py -q -x
# Also include tests/test_compact_fusedcc_state.py on the compact branch.
```
