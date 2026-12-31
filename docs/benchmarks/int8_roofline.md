# Level-0 roofline and memory scaling: INT8 versus BF16 displacement

Only `save_memory_level=0` and `1` are shipped. This analysis concerns level 0: FP32 optimizer updates, BF16 retained displacement gradients and stored Adam moments, BF16 images, and FP32 loss/geometry. INT8 displacement uses `amax=0.25`. Let **N = B × D × H × W**, the number of 3D voxels across the batch, not the number of displacement components. There are **3N components**.

**The fused BF16 path already avoids a cached identity grid.** Both formats could also avoid prior-scale buffer retention; the current BF16 multiscale loop still retained a previous field/gradient in our profile. Those are backend/lifetime artifacts, not inherent BF16 storage costs. We measured both the original fused-ops backend and the standalone fallback and distinguish them below. INT8 uses its direct fused composer in both configurations.

![Analytical roofline and memory savings versus voxels](int8_roofline.png)

The left panel uses modeled useful FP32 work and ideal source-field reuse; it is not a hardware-counter roofline. The right panel plots exact field-format savings and the structural allocation model for the measured fallback/scale configuration, not a universal total-memory forecast.

## Memory savings as a function of N

Ignoring small scalar metadata and allocator rounding:

| Buffer | INT8 displacement | BF16 displacement | BF16 minus INT8 |
|---|---:|---:|---:|
| Stored 3-component displacement | 3N bytes | 6N bytes | **3N bytes** |
| Retained current BF16 gradient | 6N | 6N | 0 |
| Stored BF16 Adam m/v combined | 12N | 12N | 0 |
| SGD momentum, disabled in this benchmark | 0 | 0 | 0 |
| Cached FP32 identity grid | 0 | **0 with fused backend**; 12N in standalone fallback | 0 or 12N |
| Prior-scale BF16 field and gradient retained at the measured native loss peak | 0 | 12N_prev | 12N_prev |

The intrinsic field-format saving is therefore

$$\Delta M_{\mathrm{field}}(N)=3N\ \mathrm{bytes},$$

exactly 50% of displacement storage, with no reduction in the gradient or Adam moment buffers. More generally, a d-component field saves dN bytes when changing BF16 to INT8.

For the current implementations and observed ownership lifetimes, let G(N) be the BF16 cached-grid term: zero with the original fused backend, 12N in the standalone fallback. Then

$$\Delta M_{\mathrm{structural}}(N,N_{\mathrm{prev}})=3N+G(N)+12N_{\mathrm{prev}}.$$

With scales 4/2/1 and the retained previous scale downsampled by two in each spatial dimension, N_prev = N/8:

$$\boxed{\Delta M_{\mathrm{fused,observed}}(N)\approx4.5N\ \mathrm{bytes}},\qquad \Delta M_{\mathrm{fallback,observed}}(N)\approx16.5N\ \mathrm{bytes}.$$

**Only 3N is intrinsic compression.** The fused comparison has no grid saving; its extra 1.5N is the currently observed prior-scale field/gradient retention. Eliminating that retention in BF16 would remove the extra term. The standalone fallback adds another 12N for a cached identity grid, yielding 16.5N. These terms must not be attributed to the INT8 format or claimed for a BF16 implementation that already avoids them.

| N: voxels | Field-only saved (MiB) | Fused + current prior retention (MiB) | Standalone fallback model (MiB) |
|---:|---:|---:|---:|
| 1,000,000 | 2.86 | 4.29 | 15.74 |
| 5,000,000 | 14.31 | 21.46 | 78.68 |
| 6,881,280: native OASIS | 19.69 | 29.53 | 108.28 |
| 10,000,000 | 28.61 | 42.92 | 157.36 |
| 20,000,000 | 57.22 | 85.83 | 314.71 |

MiB = 2^20 bytes. These savings apply to both SGD without momentum and Adam with the same BF16 moment storage; Adam has a larger common baseline.

### Total optimization peak, with phase lifetimes respected

The measured peaks occur during native-resolution LNCC forward, before the current retained gradient exists. Let I(N) denote resident benchmark inputs and W_I(N)/W_B(N) the remaining live workspaces at that peak. For this benchmark, I(N)=20N bytes: two BF16 images plus four FP32 image/label arrays retained by the harness. These input allocations are benchmark-specific.

$$
\begin{aligned}
M_{\mathrm{SGD,INT8}} &= I(N)+3N+W_I(N),\\
M_{\mathrm{SGD,BF16}} &= I(N)+7.5N+G(N)+W_B(N),\\
M_{\mathrm{Adam,INT8}} &= I(N)+15N+W_I(N),\\
M_{\mathrm{Adam,BF16}} &= I(N)+19.5N+G(N)+W_B(N).
\end{aligned}
$$

These describe the observed phase and N_prev=N/8, rather than summing unrelated temporary maxima. Separate first-pair profiles measured:

| Backend | Optimizer | INT8 peak (MiB) | BF16 peak (MiB) | Measured saving (MiB) | BF16 cached grid (MiB) | BF16 prior field/grad (MiB) |
|---|---|---:|---:|---:|---:|---:|
| **Original fused backend enabled** | SGD | 777.716 | 807.246 | **29.530** | **0** | 9.844 |
| **Original fused backend enabled** | Adam | 856.466 | 886.105 | **29.639** | **0** | 9.844 |
| Standalone fallback | SGD | 777.716 | 886.996 | 109.280 | 78.750 | 9.844 |
| Standalone fallback | Adam | 856.466 | 964.855 | 108.389 | 78.750 | 9.844 |

The fused structural model predicts 4.5N = **29.531 MiB**, of which only **19.688 MiB** is field storage. The fallback model predicts 108.281 MiB. Small deviations arise from workspace differences. All peaks cover **`optimize()` only**, excluding evaluation, reconstruction and label propagation; they include resident inputs/state and exclude unused allocator cache/CUDA context memory. The fused comparison was profiled on the first pair; the earlier 19-pair Dice table used the standalone backend and is not a fresh 19-pair fused-backend result.

The remaining INT8 workspaces measured about 626.779 MiB, or 95.509N bytes at this shape. A common-workspace approximation gives total-peak slopes of 118.509N/123.009N bytes for INT8/BF16 SGD with the fused backend, and 130.509N/135.009N for Adam. Add 12N to the BF16 estimates for the standalone fallback. **These are one-shape-calibrated estimates, not general memory laws:** channels, convolution algorithms/workspaces, image shape, scale ratios and buffer lifetimes can change them.

After backward, the retained gradient adds 6N bytes in either path. During Adam's step, two temporary FP32 working-moment buffers total 24N bytes (157.5 MiB at native OASIS size) in either path. Those buffers do not coexist with the observed loss-forward peak and must not be added to the peak table above. A different workload could peak in a different phase.

## Roofline ceilings

CUDA device properties report 142 SMs, a nominal maximum 2.505 GHz SM clock, a 384-bit memory bus and 10.001 GHz reported memory clock. With 128 FP32 lanes/SM and two FLOPs per FMA, the nominal ceilings are approximately **91.06 FP32 TFLOP/s** and **960.10 GB/s**, consistent with [NVIDIA's RTX 6000 Ada specifications](https://www.nvidia.com/en-us/design-visualization/rtx-6000/) (91.1 TFLOP/s, 960 GB/s). These are nominal ceilings, not sustained measured compute throughput.

A 256 MiB copy, counting both read and write (512 MiB), measured a median **0.671024 ms**, or **800.08 GB/s**, across 20 CUDA-event samples after five warmups.

For arithmetic intensity A in FP32 FLOP/byte, the analytical roofline is

$$P(A)\le\min(P_{\max},\ B A).$$

The nominal ridge is about 94.85 FLOP/byte; using the copy-calibrated bandwidth with the nominal FP32 ceiling moves it to about 113.82 FLOP/byte. These custom interpolation kernels use FP32 coordinate/interpolation arithmetic, not INT8 matrix arithmetic or Tensor Cores, so INT8 Tensor Core TOPS is not the applicable compute ceiling.

### Composition traffic and measured timings

For direct 3D composition with FP32 update/output, source-level traffic per output voxel is:

| Model | INT8 field | BF16 field, same fused kernel |
|---|---:|---:|
| Each source-field element fetched once through spatial reuse | 3 + 12 + 12 = **27 bytes** | 6 + 12 + 12 = **30 bytes** |
| Eight neighbor payloads counted independently | 24 + 12 + 12 = **48 bytes** | 48 + 12 + 12 = **72 bytes** |

The 12-byte update and 12-byte output are common. Eight-neighbor counts are logical requests, not measured DRAM transfers; reuse in cache can substantially reduce traffic. Conversely, transactions, imperfect coalescing and cache conflicts can increase physical traffic. The one-read model is an ideal streaming/reuse model, not a guarantee about repeated warm-cache invocations.

A source-level estimate of roughly 110–150 useful FP32 FLOPs per voxel covers coordinates, weights, interpolation and addition. The plot uses 135, counting FMA as two FLOPs. It omits integer indexing, conversions, bounds checks and special-operation latency; stochastic encoding is a separate stage. With ideal field reuse, modeled intensity is about **5.0 FLOP/byte for INT8** and **4.5 for BF16**; with independent-neighbor payloads, about 2.81 and 1.88. All are well below the nominal ridge.

Native synthetic smooth fields and small constant updates measured:

| Composition operation, before final field storage/smoothing | Standalone-backend run (ms) | Original-fused-backend run (ms) |
|---|---:|---:|
| Direct INT8 composer, FP32 update/output | **0.234496** | **0.236528** |
| Same direct composer with BF16 field, FP32 update/output | **0.266160** | **0.266240** |
| Actual level-0 BF16 backend: promote + compose + add | **1.064384** | **0.928624** |

The direct composers bypass backend dispatch and are repeated in both runs as controls. The first BF16 backend column materializes a grid; the second uses the original fused composer and does not cache/materialize that identity grid.

The matched direct-composer comparison is about **1.13–1.14×**, rather than 2×, because most bytes are the common FP32 update/output. The ideal one-read traffic ratio predicts 30/27 ≈ 1.11×. The corresponding modeled useful-throughput values are about 3.96 and 3.49 TFLOP/s; the one-read logical bandwidths are 792 and 776 GB/s. This is consistent with a bandwidth-sensitive composition stage under this local-access pattern, not proof of a universal DRAM bottleneck.

The **3.93×** gap against the actual original-fused BF16 backend still includes field promotion, separate addition and intermediate buffers. The standalone fallback gap is **4.54×** and also includes grid materialization. Neither gap is a pure field-format speedup. The backend comparison uses functional addition to keep inputs identical between repetitions; it follows the same arithmetic/materialization path but is not a complete optimizer-step benchmark. Same-format direct/backend outputs agreed exactly in the original-fused run and within 6.76e-9 maximum absolute error in the standalone run on this synthetic input. INT8/BF16 outputs need not match exactly because field storage is quantized.

Counting logical tensor payloads including final storage, but excluding common smoothing, gives approximately:

| Composition plus storage stage | Logical bytes / voxel, independent-neighbor model |
|---|---:|
| INT8 direct composition + FP32-to-INT8 encoding | 48 + 15 = **63** |
| Matched direct BF16 composition + FP32-to-BF16 storage | 72 + 18 = **90** |
| Current BF16 level-0 original fused backend + storage | 18 promotion + 120 sampler + 36 add + 18 store = **192** |
| BF16 standalone fallback + storage | 18 promotion + 36 grid + 120 sampler + 36 add + 18 store = **228** |

These are traffic counts, not resident allocation sizes. With ideal source reuse, the direct composition-plus-storage models become 42N/48N bytes, rather than 63N/90N. Extra integer/RNG work in stochastic quantization, nonlinear access patterns, and common smoothing/loss operations also limit realized speedup. A single composition microbenchmark must not be presented as an end-to-end registration speedup or a global optimization roofline.

### Image sampling

Both field formats use the same standalone image sampler for BF16 images and FP32 geometry in these configurations; the floating BF16 mixed-geometry case dispatches there even when the original composition backend is enabled. For one image channel and eight valid neighbors, forward logical payload is 21N versus 24N bytes for INT8/BF16 fields; field-gradient-only backward is 27N versus 30N. Retained gradients are BF16 in both cases. Thus the direct format change saves about 6N logical bytes per forward/backward pair before cache effects. Image/LNCC/smoothing buffers remain common and dominate the measured allocation peak.

## Measurement limits and reproduction

Nsight Compute was available, but a bounded two-kernel counter attempt failed with **`ERR_NVGPUCTRPERM`**. No privileged retry was made. Consequently the roofline uses CUDA-event timings, measured copy bandwidth and explicitly modeled traffic/FLOPs; it does not report measured physical DRAM bytes or executed instruction counts. Logical eight-neighbor bandwidths exceed nominal DRAM bandwidth because they count reused data, and are not physical-bandwidth measurements.

The microbenchmarks use no MRI data, native OASIS-shaped synthetic fields, separate runs with original fused ops disabled/enabled, five warmups and 20 samples. Setup/JIT/input creation and evaluation are outside timing. It separately compares identical fused kernels to isolate storage format and the actual fallback structure to expose backend differences. Times and memory profiles are separate experiments; the microbenchmark makes no optimization-peak claim.

```bash
TORCH_EXTENSIONS_DIR=/tmp/fireants-roofline python -m scripts.benchmark_int8_roofline --backend standalone --output /tmp/roofline-standalone.json
# Requires the original fused extension to be installed/importable:
TORCH_EXTENSIONS_DIR=/tmp/fireants-roofline python -m scripts.benchmark_int8_roofline --backend fused --output /tmp/roofline-fused.json
```

The script records device properties, source hashes, sample times and traffic assumptions. The retained implementation passed all 398 focused tests after restoring only levels 0/1. The [rejected 8-bit Adam moment experiment](int8_adam8_oasis.md) records why modes 2/3 were removed; those parameter values are not supported by the final API.
