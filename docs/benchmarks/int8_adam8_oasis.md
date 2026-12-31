# Rejected experiment: blockwise 8-bit Adam moments on OASIS

**The shipped API accepts only `save_memory_level=0` and `1`. Experimental modes 2/3 were removed after this comparison because they substantially reduced Dice.** The names 2/3 below identify rejected experimental configurations, not supported parameter values.

All 19 official Learn2Reg OASIS validation pairs (20 native MRI scans), 76 registrations. Every row uses INT8 displacement with `amax=0.25`, BF16 images and retained displacement gradients, and the same FP32 LNCC loss and spatial geometry. This is a fresh matched sweep of all four levels, not a mixture of results from previous sweeps.

## Result

Adaptive blockwise 8-bit moments save about 38–39 MiB of total optimization peak memory, but cause a large Dice reduction under these settings. Experimental modes 2/3 were not accuracy-equivalent replacements for levels 0/1 and are not shipped. Default level 0 is unchanged.

| Historical mode | Stored moments | Update computation | Mean Dice | Folding after BF16 (%) | Peak allocated (MiB) | Optimize (s) |
|---:|---|---|---:|---:|---:|---:|
| 0 | BF16 m/v | FP32 | 0.788096 | 0.000861 | 856.466 | 2.306 |
| 1 | BF16 m/v | BF16 | 0.763226 | 0.000027 | 856.466 | 1.888 |
| 2 | INT8 m / UINT8 v + block scales | FP32 | 0.701870 | 0.000137 | 817.707 | 2.239 |
| 3 | INT8 m / UINT8 v + block scales | BF16 | 0.649694 | 0.000007 | 818.636 | 1.898 |

**Peak memory covers `optimize()` only.** Counters are reset immediately before optimization and captured before reconstruction, label propagation or Jacobian evaluation. The table reports the worst absolute PyTorch allocated peak across pairs, including live benchmark inputs and optimizer state. It excludes evaluation, unused allocator cache and CUDA context memory. Dice averages 35 foreground labels using a common FP32 nearest-neighbor reference sampler. Folding averages the negative-Jacobian percentage inside fixed brain labels after BF16 reconstruction, excluding two boundary voxels. Fields are already native resolution; no spatial upsampling is performed.

Level 2 loses 8.62 Dice percentage points relative to level 0. Level 3 loses 11.35 points relative to level 1 and 13.84 points relative to level 0. Small folding percentages do not imply accurate alignment. Each pair/configuration has one CUDA run; small differences from earlier tables are not repeated-run statistics. No parameters were tuned using labels or changed after observing these results.

## Storage and zero second moments

| Level | Moment arrays (MiB) | Scale buffers (MiB) | Total moment state (MiB) | Zero second-moment codes/values (%) |
|---:|---:|---:|---:|---:|
| 0 | 78.750000 | 0.000000 | 78.750000 | 32.6568 |
| 1 | 78.750000 | 0.000000 | 78.750000 | 32.7132 |
| 2 | 39.375000 | 0.615234 | 39.990234 | 59.3664 |
| 3 | 39.375000 | 0.615234 | 39.990234 | 58.5959 |

The zero fraction covers every second-moment element at native resolution, including background, and is averaged across pairs. It rises from roughly 33% to 59% with 8-bit storage. This is consistent with the concern that linear quantization loses small `v` values, but this experiment changes both moments together and does not isolate the causal contribution of either moment or normalization.

## Implementation

Levels 0/1 retain BF16 moment tensors. Level 0 temporarily promotes them to FP32; level 1 performs BF16 tensor arithmetic. Levels 2/3 instead store signed INT8 first moments and unsigned UINT8 second moments with separate FP32 `amax` values for each flattened block of 256 elements of each tensor. Scales refresh to updated block maxima every step and are independent of the displacement bound. Moment rounding is stochastic, seed 29, with distinct streams for m/v and an independent counter from displacement rounding (seed 17).

The fused CUDA kernel decodes moments into registers, computes the EMA and bias-corrected Adam direction, refreshes block scales and requantizes. It uses updated register values for the direction before storage quantization. Level 3 explicitly rounds the BF16 operation boundaries used by the tensor reference; CUDA internal arithmetic can still accumulate in FP32. No full floating moment master or promotion buffers exist on this path. Multiscale resizing decodes neighbors and interpolates in registers before reblocking, without a full floating moment intermediate.

The experiment used 256-element blocks and stochastic moment rounding with seed 29. It tested CUDA-only compressed moments and disallowed CPU offload and grid parallelism. The experimental parameters and kernels are not part of the final API. Displacement/image autograd was unchanged.

## Measured memory breakdown

A separate first-pair instrumented run attributed all four peaks to native-resolution loss forward. The following are allocations coexisting at those measured peaks; temporary maxima from different phases are not added together.

| Allocation at peak (MiB) | Level 0 | Level 1 | Level 2 | Level 3 |
|---|---:|---:|---:|---:|
| Benchmark inputs | 131.250 | 131.250 | 131.250 | 131.250 |
| INT8 displacement | 19.688 | 19.688 | 19.688 | 19.688 |
| Cached identity grid | 0.000 | 0.000 | 0.000 | 0.000 |
| Moment arrays | 78.750 | 78.750 | 39.375 | 39.375 |
| Moment scale buffers | 0.000 | 0.000 | 0.615 | 0.615 |
| Prior-scale field/gradient retained | 0.000 | 0.000 | 0.000 | 0.000 |
| Other live workspaces | 626.779 | 626.779 | 626.779 | 627.708 |
| Total profile peak | 856.466 | 856.466 | 817.707 | 818.636 |

Moment state shrinks by 38.759766 MiB. The level-2 total peak falls by the same amount (4.53%); level 3 has approximately 0.93 MiB more measured live workspace and saves 37.83 MiB (4.42%) versus level 1. Current retained displacement gradients are 39.375 MiB at every level, but are allocated after these loss-forward peaks. FP32 LNCC workspaces dominate the remaining memory.

## Experiment settings

Native array shape 192×224×160; compositive Greedy; scales 4/2/1; iterations 200/100/50; rectangular LNCC window 7; LR 0.25; gradient sigma 1.0; warp sigma 0.25; compose_n=1; scaledown=True; Adam beta1=0.1/beta2=0.99; stochastic displacement seed 17; stochastic moment seed 29; block size 256. Labels are used only for evaluation. Both GPUs were RTX 6000 Ada; the sweep used the standalone extension with the original fused-ops backend disabled. Timing is the CUDA-synchronized optimization-only mean, one run per pair/configuration, and is not a repeated throughput study. The normal extension build ran concurrently on the CPU during part of this sweep.

The experimental implementation and raw aggregate logs were archived before restoring the two supported modes. Measured source hashes were verified against that experimental implementation; modes 2/3 cannot be reproduced by passing those values to the final API. Dataset images and private raw reports are not included in the PR. For the retained implementation, see the [level-0/1 API](../int8_displacements.md) and [roofline analysis](int8_roofline.md).

## Validation

The experimental implementation passed all 452 focused tests with the JIT standalone backend and again with the normal installed extension plus the existing fused-ops backend. This includes independent multistep FP32/BF16 moment references across all supported block sizes, nearest/stochastic quantization bounds, zero/tiny moments, unbiased independent stochastic streams, tail blocks, resize/reset, current CUDA stream, no-full-floating-buffer allocation checks, and actual forward/backward/update preset integration. The tests caught a BF16 second-moment multiplication-association rounding mismatch; the kernel was fixed and an explicit halfway-rounding regression was added without loosening bounds. Existing sampler/composition, reset/cycle/scale, optional Jacobian and SVF regressions also passed.

All 76 dataset records passed completeness, iteration schedule, gradient/moment/update dtype and native code/scale byte-count checks. Measured source hashes were verified against the final implementation.

After removing the experimental kernels and restoring the level-0/1 implementation, all 398 retained focused tests passed.
