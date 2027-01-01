# Default fusedcc and explicit untiled_fusedcc

The CC-only measurements below use the original convolution smoother. See [the three-way OASIS smoothing comparison](gaussian_smoothing_results.md) for current end-to-end results with fused smoothing and separately preserved previous/compact tiled branches.


This implementation supersedes PR #123. `loss_type="fusedcc"` selects automatic tiled filtering for any positive odd width; `loss_type="untiled_fusedcc"` explicitly selects the original convolution implementation. Masked variants are `masked_fusedcc` and `masked_untiled_fusedcc`. The Python classes are `FusedLocalNormalizedCrossCorrelationLoss` in `fireants.losses.fusedcc` and `UntiledLocalNormalizedCrossCorrelationLoss` in `fireants.losses.untiled_fusedcc`.

## Implementation

The single-block kernels remain the fast path for widths 3/5/7/9 when supported. Other widths use separable axis tiles with chunks of up to 32 taps and shared memory bounded at 24.4 KiB per block, independent of width. Both rectangular and Gaussian kernels, 2D/3D, FP32/BF16/FP16, masks, all reductions, either/both input gradients, and ANTs/filtered backward are supported. No new mode flag is required. Unsupported extension/device/dtype configurations retain the untiled fallback.

The default wrapper shares configuration, masks, and scale handling with the untiled loss. All four original autograd implementations are structurally unchanged, and their original CUDA source is unchanged. The untiled class never queries or launches tiled kernels. Registration honors `cc_kernel_type` for both names, with an explicit `loss_params["kernel_type"]` retaining precedence.

The general forward keeps five statistics and one temporary five-plane buffer. The first backward axis creates coefficients; a nonretained 3D backward reuses dead saved statistics after that pass. Retained graphs use a separate buffer so repeated backward remains valid. Gaussian taps use exactly the requested width and preserve sigma and dtype-rounding boundaries.

## Native-volume public-class benchmark

RTX 6000 Ada, PyTorch 2.11.0+cu128, existing OASIS pair, 192 × 224 × 160, FP32, TF32 disabled. Three warmups and ten repetitions; median forward + backward CUDA-event times. The table uses one input gradient. Comparisons directly instantiate the two public classes; no capability patching or mocks are used.

| Window | Rectangular filtered (ms) | Gaussian filtered (ms) | Rectangular ANTs (ms) | Gaussian ANTs (ms) |
| --- | --- | --- | --- | --- |
| 7 | 4.036 → 1.661 (2.43×) | 4.257 → 1.635 (2.60×) | 2.547 → 0.818 (3.11×) | 2.778 → 0.817 (3.40×) |
| 11 | 5.041 → 2.660 (1.89×) | 5.039 → 2.660 (1.89×) | 3.039 → 1.193 (2.55×) | 3.313 → 1.191 (2.78×) |
| 15 | 6.108 → 3.298 (1.85×) | 5.985 → 3.206 (1.87×) | 3.648 → 1.274 (2.86×) | 3.741 → 1.242 (3.01×) |
| 31 | 10.538 → 5.926 (1.78×) | 10.686 → 5.801 (1.84×) | 6.278 → 1.868 (3.36×) | 6.197 → 1.805 (3.43×) |
| 63 | 18.907 → 11.063 (1.71×) | 18.361 → 10.805 (1.70×) | 10.695 → 3.100 (3.45×) | 11.608 → 3.042 (3.82×) |

Each entry is `untiled_fusedcc → fusedcc`. Prediction gradients matched exactly at every measured width/mode. Both input gradients also matched exactly in a separate public-class benchmark at widths 7/11/15/63. Maximum loss difference was 1.79e-07. These are measurements on this workstation.

| Loss peak above live-input baseline | untiled_fusedcc | fusedcc, width 7 | fusedcc, general widths 11/15/31/63 |
| --- | ---: | ---: | ---: |
| One input gradient | 264.0 MiB | 158.3 MiB | 264.2 MiB |
| Both gradients, filtered | 448.5 MiB | 184.5 MiB | 316.5 MiB |
| Both gradients, ANTs | 264.0 MiB | 184.5 MiB | 264.2 MiB |

The general path saves about 29.4% for filtered backward with both gradients. One-input general-window peak is essentially unchanged; its per-line reduction buffer adds about 0.16 MiB. Retaining a graph requires an extra coefficient buffer.

## OASIS validation through registration loss_type, width 15

All 19 official validation pairs, both window types and gradient modes, both public loss names: 152 registrations. FP32, Adam, scales 4/2/1, iterations 200/100/50, LR 0.25, beta1 0.1, beta2 0.99, gradient smoothing 1.0, warp smoothing 0.25, regularizers 1e-5, Gaussian sigma 1.5. The benchmark selects the loss through `GreedyRegistration(loss_type=...)`, checks the selected kernel/gradient mode, and records the actual backend. Labels stay on CPU until after the optimization peak is captured, and GPU label copies are freed after each evaluation.

| Window / gradient | untiled_fusedcc Dice | fusedcc Dice | untiled_fusedcc seconds | fusedcc seconds |
| --- | ---: | ---: | ---: | ---: |
| rectangular / filtered | 0.793133 | 0.793133 | 1.442 | 1.139 |
| rectangular / ANTs | 0.794199 | 0.794199 | 1.247 | 0.987 |
| gaussian / filtered | 0.793360 | 0.793360 | 1.501 | 1.150 |
| gaussian / ANTs | 0.783757 | 0.783757 | 1.317 | 0.994 |

Every paired Dice result was identical and also matches the prior prototype exactly. End-to-end optimization was about 21–25% faster. Peak optimization allocation was 638.9 MiB for both paths, excluding evaluation.

## Tests

**753 focused and existing regression tests pass**, with no skipped numerical cases in this run. This includes arbitrary widths 1/11/13/15/21/31/33/65/129, a 1025-tap BF16 Gaussian with nondefault sigma, chunk boundaries, partial/multiple tiles, FP32/BF16/FP16, both kernel/gradient types, either/both image gradients, all reductions, masks, NaNs, uppercase reductions, streams, retained graphs, invalid widths, and large-window FP64 fallback.

The 12 former window-11/13 fallback assertions now verify tiled dispatch and numerical agreement against the explicit untiled class. Numerical tolerances were retained. New routing tests exercise the four named/masked registration paths in 2D/3D with rectangular/Gaussian kernels, prove that untiled never queries or launches tiled kernels, and verify optional-extension fallback and explicit kernel overrides.

The system Compute Sanitizer previously could not instrument this Python/CUDA environment, so no sanitizer validation is claimed. Reduced-precision LNCC retains its existing low-variance numerical limitations; native OASIS accuracy above covers FP32.
