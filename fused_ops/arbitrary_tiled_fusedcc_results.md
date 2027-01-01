# Default fusedcc and explicit untiled_fusedcc

The CC-only measurements below use the original convolution smoother. See [the three-way OASIS smoothing comparison](gaussian_smoothing_results.md) for current end-to-end results with fused smoothing and separately preserved previous/compact tiled branches.


This implementation supersedes PR #123. `loss_type="fusedcc"` selects automatic tiled filtering for any positive odd width; `loss_type="untiled_fusedcc"` explicitly selects the original convolution implementation. Masked variants are `masked_fusedcc` and `masked_untiled_fusedcc`. The Python classes are `FusedLocalNormalizedCrossCorrelationLoss` in `fireants.losses.fusedcc` and `UntiledLocalNormalizedCrossCorrelationLoss` in `fireants.losses.untiled_fusedcc`.

## Implementation

The single-block kernels remain the fast path for widths 3/5/7/9 when supported. Other widths stream Z → Y → X filtering inside one persistent tile kernel. Both rectangular and Gaussian kernels, 2D/3D, FP32/BF16/FP16, masks, all reductions, either/both input gradients, and ANTs/filtered backward are supported. No new mode flag is required. Unsupported extension/device/dtype configurations retain the untiled fallback.

The five local moments are consumed inside the kernel. Autograd saves three FP32 backward fields for a single image gradient, or five for both. FP32 inputs cache reduction-scaled adjoints to preserve the original arithmetic for the usual scalar backward; reduced-precision inputs cache factors and apply upstream scaling in backward. The original fusedcc normalization, regularization, ANTs approximation, and intermediate dtype-rounding boundaries are preserved. This uses the compact-state approach of lite_lncc without adopting its different mathematics.

General-window kernels use output strips of width 64, source chunks up to 128 × 8, and 256 threads. Scratch is reused across output tiles and normally capped at 16 MiB; exceptionally wide windows can require a single strip larger than that cap. An atomic work queue assigns tiles; gradients have unique output ownership, and loss partials retain deterministic tile reduction order. Backward never modifies cached state, so retained graphs need no full-volume copy. No full five-statistic image or full-volume filtering temporary is materialized.

The default wrapper shares configuration, masks, and scale handling with the untiled loss. The original autograd implementations and `CrossCorrelation.cu` are unchanged. The untiled class never queries or launches tiled kernels. Registration honors `cc_kernel_type` for both names, with an explicit `loss_params["kernel_type"]` retaining precedence.

## Total optimization time and OASIS accuracy

All **19 official OASIS validation pairs**, width 15, both public registration names, rectangular/Gaussian windows, ANTs/filtered gradients: 152 registrations. FP32 Adam, scales 4/2/1, iterations 200/100/50, LR 0.25, beta1 0.1, beta2 0.99, gradient smoothing 1.0, warp smoothing 0.25, regularizers 1e-5, Gaussian sigma 1.5. RTX 6000 Ada, PyTorch 2.11.0+cu128; TF32 disabled. Times are means of wall-clock time around synchronized `registration.optimize()`, excluding evaluation. Labels remain on CPU until optimization peak memory is captured; GPU labels are freed after each evaluation.

| Window / gradient | untiled Dice | tiled Dice | untiled optimization (s) | tiled optimization (s) | Time reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| rectangular / filtered | 0.793133 | 0.793133 | 1.447 | 1.140 | 21.2% |
| rectangular / ANTs | 0.794199 | 0.794199 | 1.255 | 1.023 | 18.4% |
| gaussian / filtered | 0.793360 | 0.793360 | 1.503 | 1.146 | 23.7% |
| gaussian / ANTs | 0.783757 | 0.783757 | 1.318 | 1.022 | 22.4% |

Every paired Dice result is identical to untiled. Total optimization is **18–24% faster than untiled** in this experiment. Peak allocated memory during optimization is **638.9 MiB for both paths**. The compact loss state reduces loss memory, but another optimization stage still sets the overall peak.

The previous multi-pass tiled implementation measured 1.139/0.987/1.150/0.994 seconds in the same row order in an earlier run. These are historical measurements, not an interleaved comparison: compact state preserves approximately the same end-to-end runtime here, and its memory reduction should not be interpreted as an additional speedup over that earlier tiled implementation. The priority metric is total optimization time; no universal speedup is claimed for all window sizes or configurations.

## Native-volume loss benchmark

Existing OASIS pair, 192 × 224 × 160, FP32, three warmups and ten repetitions. Median CUDA-event forward + backward, one image gradient, directly using the public loss classes. Each entry is `untiled_fusedcc → fusedcc (speedup)`.

| Window | Rectangular filtered (ms) | Gaussian filtered (ms) | Rectangular ANTs (ms) | Gaussian ANTs (ms) |
| --- | --- | --- | --- | --- |
| 7 | 4.075 → 1.578 (2.58×) | 4.351 → 1.590 (2.74×) | 2.555 → 0.772 (3.31×) | 2.826 → 0.793 (3.57×) |
| 11 | 5.656 → 3.267 (1.73×) | 5.380 → 3.193 (1.68×) | 3.068 → 1.936 (1.58×) | 3.281 → 1.748 (1.88×) |
| 15 | 6.242 → 4.047 (1.54×) | 6.417 → 4.050 (1.58×) | 3.643 → 2.255 (1.62×) | 3.822 → 2.232 (1.71×) |
| 31 | 11.906 → 7.915 (1.50×) | 11.919 → 7.834 (1.52×) | 6.927 → 4.564 (1.52×) | 6.818 → 4.571 (1.49×) |
| 63 | 20.934 → 18.155 (1.15×) | 20.400 → 17.626 (1.16×) | 12.678 → 8.018 (1.58×) | 12.758 → 7.970 (1.60×) |

Prediction gradients match exactly throughout both native sweeps with the default scalar backward. Maximum target-gradient relative L2 error when both images need gradients: 1.31e-06. Maximum absolute loss difference: 1.19e-07. Arbitrary upstream gradients are covered by the numerical regression suite.

| Loss peak above live-input baseline | untiled | tiled width 7 | tiled general windows |
| --- | ---: | ---: | ---: |
| One image gradient, filtered | 264.0 MiB | 105.0 MiB | 115.0–121.0 MiB |
| One image gradient, ANTs | 264.0 MiB | 105.0 MiB | 105.0 MiB |
| Both image gradients, filtered | 448.5 MiB | 184.5 MiB | 200.4–200.5 MiB |
| Both image gradients, ANTs | 264.0 MiB | 184.5 MiB | 184.5 MiB |

The general-window compact path trades repeated halo computation for smaller memory use. It is slower than the earlier multi-pass tiled loss kernels at larger widths. With **both filtered gradients at width 63**, it is also **4–5% slower than untiled** in the latest sweep (25.1–25.3 ms versus 24.0–24.3 ms). OASIS registration differentiates only the moving image; its measured end-to-end speedup above is for width 15.

For FP32 with N image elements, persistent backward state falls from 20N bytes (five moments) to 12N bytes for one image gradient; both gradients use 20N bytes. General filtering no longer allocates full-volume intermediate planes. For BF16/FP16, three FP32 fields occupy 12N bytes versus 10N bytes for five reduced-precision moments, so persistent-state savings are not universal across input dtypes. Native-volume timings and Dice above cover FP32.

## Tests and reproduction

**773 focused and existing regression tests pass**, with existing numerical tolerances retained. This includes arbitrary widths through 129 and a 1025-tap BF16 Gaussian, chunk boundaries, partial/multiple tiles, FP32/BF16/FP16, both kernel/gradient types, either/both image gradients, all reductions, masks, NaNs, uppercase reductions, streams, retained graphs, invalid widths, FP64 fallback, and registration routes. New compact-state tests verify exactly 3/5 saved FP32 fields and that general forward avoids full-volume scratch. The original untiled Python implementation and CUDA source remain byte-for-byte unchanged by this compact-state change.

```sh
python -m pytest tests/test_tiled_fusedcc.py tests/test_arbitrary_tiled_fusedcc.py \
  tests/test_compact_fusedcc_state.py tests/test_fusedcc_backend_selection.py \
  tests/test_fusedops_crosscorrelation.py::test_fused_cc_correctness \
  tests/test_fusedops_crosscorrelation_2d.py::test_fused_cc2d_correctness \
  tests/test_masked_greedy_fidelity.py tests/test_masked_greedy_fidelity_3d.py -q -x
python -m scripts.benchmark_tiled_fusedcc --dataset /path/to/OASIS \
  --kernels 7 11 15 31 63 --warmup 3 --repeats 10 --output /tmp/native.json
python -m scripts.benchmark_tiled_fusedcc --dataset /path/to/OASIS \
  --kernels 7 11 15 63 --both-gradients --warmup 3 --repeats 10 --output /tmp/native-both.json
python -m scripts.benchmark_tiled_registration --dataset /path/to/OASIS \
  --kernels 15 --output /tmp/registration.jsonl
```

Benchmarks record the selected backend; the native benchmark also records the compiled compact-state version (2). The registration benchmark validates source/dataset metadata before resuming. Reduced-precision LNCC retains its existing low-variance numerical limitations. Compute Sanitizer could not instrument this Python/CUDA environment; no sanitizer validation is claimed.
