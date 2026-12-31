# INT8 displacement validation on OASIS

All 19 official Learn2Reg OASIS validation pairs (20 native-resolution T1 MRI scans), 114 registrations. BF16 images, native array shape 192×224×160, FP32 coordinates/LNCC/optimizer arithmetic, compositive Greedy, scales 4/2/1 and 200/100/50 iterations. LNCC window 7, LR 0.25, gradient sigma 1.0, warp sigma 0.25, compose_n=1, scaledown=True; Adam beta1=0.1/beta2=0.99. INT8 stochastic-rounding seed 17. Labels are used only for evaluation.

Dice is averaged across 35 foreground labels and then across pairs, using nearest-neighbor label propagation with a common FP32 reference sampler. Folding is the mean negative-Jacobian percentage inside brain labels after decoding/storing the native-resolution field as BF16 and differentiating in FP32 (two boundary voxels excluded). There is no additional spatial upsampling.

Peak memory is the **worst absolute PyTorch peak allocated during optimization** across the 19 pairs. The counter is reset immediately before `optimize()` and captured before conversion, label warping or Jacobian evaluation. It includes resident benchmark inputs and optimizer state; unused allocator cache, CUDA context and evaluation allocations are excluded. Times are mean CUDA-synchronized optimization times, excluding setup, I/O, JIT and evaluation.

| Optimizer | Field | Mean Dice | Folding after BF16 (%) | Peak allocated (MiB) | Time (s) |
|---|---|---:|---:|---:|---:|
| SGD | BF16 | 0.7863 | 0.05765 | 887.0 | 2.279 |
| SGD | INT8, amax=0.25 | 0.7866 | 1.10392 | 777.7 | 2.227 |
| SGD | INT8, amax=0.5 | 0.7797 | 3.19996 | 777.7 | 2.237 |
| Adam | BF16 | 0.7875 | 0.00000 | 1044.3 | 2.387 |
| Adam | INT8, amax=0.25 | 0.7885 | 0.00092 | 935.2 | 2.323 |
| Adam | INT8, amax=0.5 | 0.7825 | 0.03110 | 935.2 | 2.336 |

At amax=0.25, Dice is comparable to BF16 in this experiment. Amax=0.5 loses accuracy and increases folding, particularly for SGD. INT8 gradients in this table are FP32; the independent BF16 gradient option is evaluated separately below. Each pair/configuration has one run; CUDA operations are not forced deterministic and timings are not a repeated throughput study.

## Memory attribution

The normal original fused extension was absent in the measured environment (PyTorch 2.11.0+cu128, standalone INT8/mixed sampler, CUDA 12.0 compiler, RTX 6000 Ada 48 GB). The BF16 optimizer therefore used the PyTorch composition fallback, which caches a full FP32 identity grid. The INT8 composer generates those coordinates in registers. **Most of the measured saving is grid elimination, not the INT8 dtype change alone.** Installed original fused backends already avoid that grid, so this exact saving must not be extrapolated to that configuration.

A separate first-pair profile tracks resident allocations at the actual optimization peak. It also tracks weak references to prior-scale fields, since a floating parameter and its gradient can remain alive through the first next-scale loss forward pass. The INT8 owner reuses its scalar autograd trigger and does not retain a prior-scale dense parameter. The residual row is all other live allocations at that peak, rather than a sum of unrelated temporary maxima.

| Allocation at peak (MiB) | SGD BF16 | SGD INT8 | Adam BF16 | Adam INT8 |
|---|---:|---:|---:|---:|
| Benchmark inputs | 131.25 | 131.25 | 131.25 | 131.25 |
| Stored displacement | 39.38 | 19.69 | 39.38 | 19.69 |
| Cached FP32 identity grid | 78.75 | 0.00 | 78.75 | 0.00 |
| Adam moments / SGD momentum | 0.00 | 0.00 | 157.50 | 157.50 |
| Previous-scale field + gradient still live | 9.84 | 0.00 | 9.84 | 0.00 |
| Other live loss/sampling workspaces | 627.78 | 626.78 | 627.58 | 626.78 |
| **Total optimization peak** | **887.00** | **777.72** | **1044.30** | **935.22** |

This profile accounts for approximately **109.3 MiB (SGD)** and **109.1 MiB (Adam)** saved: 19.69 MiB less field storage, 78.75 MiB less cached grid, 9.84 MiB less prior-scale field/gradient retention, and about 1 MiB less remaining workspace. Adam moments stay FP32 (157.50 MiB); the tested SGD configuration has no momentum.

The peak occurs in the native-resolution **loss forward** pass, before the current retained field gradient exists. After backward, that buffer is 39.375 MiB for a BF16 field, 78.75 MiB for INT8 with FP32 gradients, or 39.375 MiB for INT8 with BF16 gradients. These after-backward capacities must not be added to the earlier loss-forward peak.

The new BF16 gradient option halves the retained INT8 gradient buffer by **39.375 MiB**. On this workload the overall peaks stay 777.72 MiB for SGD and 935.22 MiB for Adam, because LNCC forward remains the limiting phase. Optimizer computation and Adam moments remain FP32.

## BF16 retained displacement gradients

A second complete 19-pair sweep uses `displacement_grad_dtype=torch.bfloat16` for INT8 fields, with otherwise identical declared settings. The BF16-field rows remain the native BF16-parameter baseline. These are separate single-seed runs; small CUDA run-to-run differences are expected.

| Optimizer | Field | Mean Dice | Folding after BF16 (%) | Worst optimization peak (MiB) |
|---|---|---:|---:|---:|
| SGD | BF16 | 0.7868 | 0.05885 | 887.0 |
| SGD | INT8, amax=0.25 | 0.7856 | 1.10171 | 777.7 |
| SGD | INT8, amax=0.5 | 0.7799 | 3.21151 | 777.7 |
| Adam | BF16 | 0.7876 | 0.00000 | 1044.3 |
| Adam | INT8, amax=0.25 | 0.7885 | 0.00073 | 935.2 |
| Adam | INT8, amax=0.5 | 0.7822 | 0.03351 | 935.2 |

At amax=0.25, the BF16 gradient option retains comparable Dice while halving the stored gradient. It does not reduce the loss-forward peak.

## Installed original fused backend

The full extension build was also tested, and the same first-pair memory profile was repeated with the original fused backend enabled. That baseline already has no cached identity grid:

| Optimizer | BF16 field peak (MiB) | INT8 field peak (MiB) | Saved (MiB) |
|---|---:|---:|---:|
| SGD | 807.25 | 777.72 | 29.53 |
| Adam | 964.75 | 935.22 | 29.53 |

The remaining saving is exactly 19.6875 MiB from field storage plus 9.84375 MiB from prior-scale field/gradient lifetime. FP32 and BF16 retained INT8 gradients have the same measured overall peak in both backend configurations. This is a first-pair memory profile, not an additional full-validation Dice sweep with the original backend.

## Validation

- 324 focused and regression checks passed with the standalone extension.
- The same 324 checks passed with both the original and new compiled extensions installed.
- The normal two-extension `fused_ops/setup.py build_ext` build completed successfully.
- Two complete OASIS sweeps covered 228 registrations across FP32/BF16 INT8-gradient storage.

## BF16 gradients and BF16 Adam moments

A further sweep covers both INT8 amax settings over all 19 pairs (38 runs), with
both retained gradients and Adam `m`/`v` stored as BF16. Every raw record verifies
both moment dtypes as BF16 and their combined native storage as 78.75 MiB. Update
arithmetic remains FP32, using temporary promoted moments during the optimizer
step. The full 200/100/50 schedule was verified for every run.

| Amax | Mean Dice ± SD | Folding after BF16 (%) | Worst optimization peak (MiB) | Mean optimize (s) |
|---:|---:|---:|---:|---:|
| 0.25 | 0.7882 ± 0.0380 | 0.00097 | 856.5 | 2.256 |
| 0.5 | 0.7822 ± 0.0381 | 0.03283 | 856.5 | 2.253 |

At amax=0.25, mean Dice is close to the 0.7885 measured with BF16 gradients and
FP32 moments. Halving moment storage from 157.50 to 78.75 MiB saves another
78.75 MiB at the optimization peak (935.22 → 856.47 MiB, about 8.4%). This is a
separate single-seed sweep, so the small Dice difference is not a significance
claim. Evaluation is excluded from all peak measurements.

```python
registration = GreedyRegistration(
    ...,
    optimizer="Adam",
    optimizer_params={"state_dtype": torch.bfloat16},
    displacement_dtype=torch.int8,
    displacement_grad_dtype=torch.bfloat16,
    displacement_amax=0.25,
    dtype=torch.float32,
)
```

The expanded 324-test suite passes with both the standalone and installed fused
backends, including a rounded-moment numerical reference and moment dtype
preservation across multiscale reset/resize.

## Reproduce

```bash
python -m pytest tests/test_int8_sampler.py tests/test_int8_composer.py tests/test_int8_registration.py tests/test_int8_ownership_edges.py tests/test_int8_syn.py tests/test_int8_oasis_metrics.py -q
python -m scripts.benchmark_int8_oasis --dataset /path/to/OASIS --output /tmp/oasis-int8
python -m scripts.benchmark_int8_oasis --dataset /path/to/OASIS --displacement-grad-dtype bfloat16 --output /tmp/oasis-int8-bf16-grad
python -m scripts.profile_int8_memory --dataset /path/to/OASIS --output /tmp/int8-memory.json
```

For validation sharding, use separate GPUs and `--part 0 --parts 2` / `--part 1 --parts 2`. The dataset must already be available under its applicable OASIS/Learn2Reg access terms. This report contains numerical summaries; the scripts read images from the supplied dataset path.
