# Arbitrary odd-window tiled fusedcc

Branch: `feat/arbitrary-tiled-fusedcc`, created independently from `origin/main` (`b50bad3`) with the reviewed small-window implementation copied as a baseline. PR #123 remains at `28037d7` and is unchanged.

## Implementation

Any positive odd width is accepted at runtime for rectangular and Gaussian windows, including width 1. Existing single-block kernels remain the fast path for 3/5/7/9 when supported. Other windows use weighted separable axis tiles with chunks of up to 32 taps. The shared-memory allocation is bounded at 24.4 KiB per block, independent of width; work grows linearly with window width rather than cubically. Both 2D and 3D, all reductions/masks, either or both input gradients, ANTs and filtered backward, and FP32/BF16/FP16 are supported. Dispatch remains automatic.

The general forward needs one temporary five-plane volume in addition to five saved statistics. Backward creates coefficients during the first axis pass. A nonretained 3D backward reuses dead statistics after the first pass; a retained graph uses a separate buffer so repeated backward stays valid. Gaussian taps use explicit coordinates of exactly the requested width, preserving sigma and input-dtype rounding. The existing loss/backward formulas and axis order are unchanged.

## Native-volume loss benchmark

RTX 6000 Ada, PyTorch 2.11.0+cu128, existing OASIS validation pair, 192 × 224 × 160, FP32, TF32 disabled. Three warmups and ten repetitions, median forward + backward CUDA-event time. Only the prediction requires a gradient in this table. The legacy reference is forced independently by disabling capability detection.

| Window | Rectangular filtered (ms) | Gaussian filtered (ms) | Rectangular ANTs (ms) | Gaussian ANTs (ms) |
| --- | --- | --- | --- | --- |
| 11 | 4.845 → 2.651 (1.83×) | 5.153 → 2.675 (1.93×) | 2.935 → 1.217 (2.41×) | 3.223 → 1.190 (2.71×) |
| 15 | 6.215 → 3.267 (1.90×) | 6.033 → 3.256 (1.85×) | 3.360 → 1.193 (2.82×) | 3.711 → 1.240 (2.99×) |
| 21 | 7.640 → 4.239 (1.80×) | 7.633 → 4.185 (1.82×) | 4.170 → 1.313 (3.18×) | 4.430 → 1.430 (3.10×) |
| 31 | 10.800 → 5.890 (1.83×) | 10.427 → 5.770 (1.81×) | 5.891 → 1.852 (3.18×) | 6.596 → 1.794 (3.68×) |
| 63 | 18.974 → 11.058 (1.72×) | 18.706 → 10.783 (1.73×) | 11.631 → 3.131 (3.71×) | 11.697 → 3.201 (3.65×) |

The prediction gradients matched exactly for every measured window and mode. Both input gradients also matched exactly in a separate benchmark at widths 11/15/31/63. Maximum loss difference was 1.79e-07. These are single-workstation measurements.

| Loss peak above live-input baseline | Legacy | General tiled |
| --- | ---: | ---: |
| One input gradient | 264.0 MiB | 264.2 MiB |
| Both gradients, filtered | 448.5 MiB | 316.5 MiB |
| Both gradients, ANTs | 264.0 MiB | 264.2 MiB |

For these general-window kernels, one-input loss peak is essentially unchanged; the per-line reduction buffer adds about 0.16 MiB. Filtered backward with both image gradients saves about 29.4%. Retaining the autograd graph requires another coefficient buffer. These general-window memory figures differ from PR #123's single-block small-window path.

## OASIS validation, width 15

All 19 official validation pairs, both window types and gradient modes, tiled/legacy: 152 registrations. FP32, Adam, scales 4/2/1, iterations 200/100/50, LR 0.25, beta1 0.1, beta2 0.99, gradient smoothing 1.0, warp smoothing 0.25, default regularizers 1e-5 and Gaussian sigma 1.5. Labels remain on CPU during optimization; GPU label copies are created only after the optimization peak is captured and are freed after each evaluation.

| Window / gradient | Legacy Dice | Tiled Dice | Legacy seconds | Tiled seconds |
| --- | ---: | ---: | ---: | ---: |
| rectangular / filtered | 0.793133 | 0.793133 | 1.457 | 1.147 |
| rectangular / ANTs | 0.794199 | 0.794199 | 1.257 | 0.994 |
| gaussian / filtered | 0.793360 | 0.793360 | 1.517 | 1.154 |
| gaussian / ANTs | 0.783757 | 0.783757 | 1.329 | 0.998 |

Every paired Dice result was identical. End-to-end optimization was about 21–25% faster. Optimization peak allocation was 638.9 MiB for both paths; it excludes evaluation tensors.

## Test status

All **310 new arbitrary-window tests pass**. They cover widths 1/11/13/15/21/31/33/65/129, a 1025-tap BF16 Gaussian with nondefault sigma, partial/multiple tiles, FP32/BF16/FP16, rectangular/Gaussian, both gradient modes, either/both image gradients, mean/sum/none, masks, NaNs, uppercase reductions, CUDA streams, retained graphs, invalid widths, and large-window FP64 fallback.

Existing unit-test files were left unchanged. The combined focused suite has 710 passes and 12 failures in the old assertions that widths 11/13 must use the legacy path. Those assertions describe PR #123's deliberately limited dispatch, whereas this branch deliberately tiles these widths. No numerical or registration comparison failed. Updating those dispatch expectations is required for a green combined suite on this branch.

The system Compute Sanitizer previously could not instrument this Python/CUDA environment; no sanitizer validation is claimed. Reduced-precision LNCC retains the existing numerical limitations in low-variance images; native OASIS accuracy above covers FP32.
