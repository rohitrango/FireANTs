# Tiled fusedcc validation

Tested on NVIDIA RTX 6000 Ada, PyTorch 2.11.0+cu128, with the rebuilt CUDA extension. FP32 images/losses/fields; TF32 disabled. These are measurements on this workstation, not hardware-independent guarantees.

## Native-volume loss benchmark

One existing OASIS validation pair, 192 × 224 × 160, batch/channel size 1. Five warmups and 20 timed repetitions; median forward + backward CUDA-event time. Only the prediction requires a gradient in this table. Both-input-gradient results were also checked for all four window sizes.

| Window | Rectangular filtered (ms) | Gaussian filtered (ms) | Rectangular ANTs (ms) | Gaussian ANTs (ms) |
| --- | --- | --- | --- | --- |
| 3 | 3.301 → 0.688 (4.80×) | 3.556 → 0.699 (5.09×) | 2.129 → 0.550 (3.87×) | 2.351 → 0.555 (4.24×) |
| 5 | 3.661 → 1.010 (3.63×) | 3.870 → 1.008 (3.84×) | 2.357 → 0.621 (3.80×) | 2.544 → 0.622 (4.09×) |
| 7 | 4.100 → 1.672 (2.45×) | 4.318 → 1.643 (2.63×) | 2.499 → 0.827 (3.02×) | 2.773 → 0.812 (3.42×) |
| 9 | 4.564 → 3.142 (1.45×) | 4.676 → 3.131 (1.49×) | 2.790 → 1.327 (2.10×) | 3.009 → 1.286 (2.34×) |

Maximum loss difference versus the existing path: 1.19e-07. Prediction gradients matched exactly in this measurement, including the window-11 fallback. Both input gradients also matched exactly in the separate native-volume benchmark for windows 3/5/7/9.

Loss forward/backward peak allocation above the live-input baseline was about **158.3 MiB tiled vs 264.0 MiB existing (40.1% lower)** for one input gradient. With both gradients, this was **184.5 MiB vs 448.5 MiB (58.9% lower)** in filtered mode and **184.5 MiB vs 264.0 MiB (30.1% lower)** in ANTs mode. The benchmark baseline includes original inputs and the measured cloned leaves. Windows 11 and larger dispatch to the same existing implementation; timing differences in fallback comparisons reflect run variation.

## Registration accuracy and optimization

All 19 official OASIS `registration_val` pairs, window 7. Each pair runs both paths for rectangular/Gaussian windows and filtered/ANTs gradients (152 registrations). Adam: scales 4/2/1, iterations 200/100/50, LR 0.25, beta1 0.1, beta2 0.99, gradient smoothing 1.0, warp smoothing 0.25, compose_n 1, scaledown enabled. Both paths use the existing default smooth_nr=smooth_dr=1e-5 and Gaussian sigma 1.5. Labels are evaluated only after optimization with FP32 coordinates and nearest-neighbor interpolation; Dice is averaged over foreground labels 1–35 and then over pairs.

| Window / gradient | Existing Dice | Tiled Dice | Existing seconds | Tiled seconds | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| rectangular / filtered | 0.793832 | 0.793832 | 1.281 | 1.024 | 1.25× |
| rectangular / ANTs | 0.787306 | 0.787306 | 1.149 | 0.956 | 1.20× |
| gaussian / filtered | 0.793383 | 0.793383 | 1.342 | 1.036 | 1.30× |
| gaussian / ANTs | 0.784257 | 0.784257 | 1.217 | 0.959 | 1.27× |

Every paired Dice result was identical in these runs. Peak allocated memory is reset immediately before `optimize()` and read before label evaluation. Overall registration peak was essentially unchanged: about **691.4 MiB**, with one existing-path first-run peak of 692.1 MiB. The optimizer determines this peak, so the loss-kernel memory reduction does not translate to the same end-to-end reduction.

## Correctness coverage

412 focused and existing regression tests passed: windows 3/5/7/9, 2D/3D, rectangular/Gaussian, filtered/ANTs, one/either/both input gradients, mean/sum/none, nonuniform upstream gradients, masks and mask gradients, FP32/BF16/FP16, nondefault Gaussian sigma, noncontiguous inputs, multiscale windows, CUDA streams, and fallback for larger windows, FP64, and older extensions. Automatic dispatch is also checked for every small window and the larger-window fallback. The existing 2D/3D fusedcc correctness and masked greedy registration tests also passed.

Native OASIS accuracy above covers FP32 at window 7. Reduced-precision correctness is checked against the existing path on synthetic inputs; this does not establish stability of BF16/FP16 LNCC in low-variance MRI regions. The existing backward formula and ANTs approximation are preserved.

The system Compute Sanitizer (2022.4.1) could not instrument the Python/CUDA process
(it exited before the first instrumented API call), so no sanitizer validation is claimed.
