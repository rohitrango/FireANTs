# Tiled fusedcc validation

Historical measurements for superseded PR #123. See the [current default/untiled report](arbitrary_tiled_fusedcc_results.md) for the replacement implementation.

Tested on NVIDIA RTX 6000 Ada, PyTorch 2.11.0+cu128, with the rebuilt CUDA extension. FP32 images/losses/fields; TF32 disabled. These are measurements on this workstation, not hardware-independent guarantees.

## Native-volume loss benchmark

One existing OASIS validation pair, 192 × 224 × 160, batch/channel size 1. Five warmups and 20 timed repetitions; median forward + backward CUDA-event time. Only the prediction requires a gradient in this table. Both-input-gradient results were also checked for all four window sizes.

| Window | Rectangular filtered (ms) | Gaussian filtered (ms) | Rectangular ANTs (ms) | Gaussian ANTs (ms) |
| --- | --- | --- | --- | --- |
| 3 | 3.405 → 0.698 (4.88×) | 3.576 → 0.710 (5.04×) | 2.145 → 0.556 (3.86×) | 2.354 → 0.554 (4.25×) |
| 5 | 3.774 → 1.022 (3.69×) | 3.985 → 1.042 (3.82×) | 2.338 → 0.627 (3.73×) | 2.625 → 0.627 (4.19×) |
| 7 | 4.304 → 1.789 (2.41×) | 4.421 → 1.735 (2.55×) | 2.708 → 0.821 (3.30×) | 2.869 → 0.823 (3.49×) |
| 9 | 4.944 → 3.198 (1.55×) | 4.970 → 3.175 (1.57×) | 2.846 → 1.397 (2.04×) | 3.102 → 1.304 (2.38×) |

Maximum loss difference versus the existing path: 1.19e-07. Prediction gradients matched exactly in this measurement, including the window-11 fallback. Both input gradients also matched exactly in the separate native-volume benchmark for windows 3/5/7/9.

Loss forward/backward peak allocation above the live-input baseline was about **158.3 MiB tiled vs 264.0 MiB existing (40.1% lower)** for one input gradient. With both gradients, this was **184.5 MiB vs 448.5 MiB (58.9% lower)** in filtered mode and **184.5 MiB vs 264.0 MiB (30.1% lower)** in ANTs mode. The benchmark baseline includes original inputs and the measured cloned leaves. Windows 11 and larger dispatch to the same existing implementation; timing differences in fallback comparisons reflect run variation.

## Registration accuracy and optimization

All 19 official OASIS `registration_val` pairs, window 7. Each pair runs both paths for rectangular/Gaussian windows and filtered/ANTs gradients (152 registrations). Adam: scales 4/2/1, iterations 200/100/50, LR 0.25, beta1 0.1, beta2 0.99, gradient smoothing 1.0, warp smoothing 0.25, compose_n 1, scaledown enabled. Both paths use the existing default smooth_nr=smooth_dr=1e-5 and Gaussian sigma 1.5. Labels are evaluated only after optimization with FP32 coordinates and nearest-neighbor interpolation; Dice is averaged over foreground labels 1–35 and then over pairs.

| Window / gradient | Existing Dice | Tiled Dice | Existing seconds | Tiled seconds | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| rectangular / filtered | 0.793832 | 0.793832 | 1.337 | 1.063 | 1.26× |
| rectangular / ANTs | 0.787306 | 0.787306 | 1.193 | 0.999 | 1.19× |
| gaussian / filtered | 0.793383 | 0.793383 | 1.392 | 1.077 | 1.29× |
| gaussian / ANTs | 0.784257 | 0.784257 | 1.258 | 0.993 | 1.27× |

Every paired Dice result was identical in these fresh runs and also matched the previous 152 results exactly. Peak allocated memory is reset immediately before `optimize()` and read before evaluation. Both label volumes stay on CPU during optimization; GPU label copies are freed after each evaluation. Overall registration peak is **638.9 MiB for both paths**, determined by optimizer allocations. The earlier 691.4 MiB figure included 52.5 MiB of evaluation-only labels and is superseded by this measurement. The loss-kernel memory reduction does not translate to the same end-to-end reduction.

## Correctness coverage

412 focused and existing regression tests passed: windows 3/5/7/9, 2D/3D, rectangular/Gaussian, filtered/ANTs, one/either/both input gradients, mean/sum/none, nonuniform upstream gradients, masks and mask gradients, FP32/BF16/FP16, nondefault Gaussian sigma, noncontiguous inputs, multiscale windows, CUDA streams, and fallback for larger windows, FP64, and older extensions. Automatic dispatch is also checked for every small window and the larger-window fallback. The existing 2D/3D fusedcc correctness and masked greedy registration tests also passed.

Native OASIS accuracy above covers FP32 at window 7. Reduced-precision correctness is checked against the existing path on synthetic inputs; this does not establish stability of BF16/FP16 LNCC in low-variance MRI regions. The existing backward formula and ANTs approximation are preserved.

The system Compute Sanitizer (2022.4.1) could not instrument the Python/CUDA process
(it exited before the first instrumented API call), so no sanitizer validation is claimed.

## Review fixes and verification

The tiled forward now preserves NaNs through the same comparison-based clamp as the existing kernel, and reduction names retain case-insensitive compatibility. Shared launch geometry validates all three device grid limits, duplicated moment accumulation uses one inline helper, unused declarations are removed, and dynamic shared-memory opt-in is requested only when needed.

The benchmark reference uses a plain function instead of a Mock, avoiding retention of per-iteration image tensors and their graphs. Both benchmarks record the actual selected backend. Registration resumes validate dataset/configuration and source hashes before accepting existing results or writing metadata.

All **412 existing focused/regression tests passed without changing any unit-test files**. In separate temporary checks, 48 parity cases covered mixed/uppercase reductions, rectangular/Gaussian windows, 2D/3D, both gradient modes, and NaN propagation in forward and backward. The single-NaN 3D case now produces 27 NaN outputs on both paths. Metadata rejection checks preserve existing files, and a weak-reference check confirms that the benchmark does not retain image/graph arguments.

The existing test suite's capability assertions remain unchanged, per request; tiled-only cases still assume a test GPU with sufficient shared memory. Production dispatch retains its resource-aware fallback.
