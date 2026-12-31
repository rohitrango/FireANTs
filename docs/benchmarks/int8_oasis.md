# OASIS validation: displacement dtype and memory presets

The API supports memory levels 0/1 only. Blockwise 8-bit Adam moments were
evaluated as experimental modes 2/3 and removed because of substantial Dice
degradation; see the [rejected experiment](int8_adam8_oasis.md).
The tables below preserve the 12-configuration level-0/1 sweep. See also the
[level-0 roofline and memory-scaling analysis](int8_roofline.md).

The 19-pair tables below used the standalone backend. Their large level-0 memory
gap includes a fallback identity grid; the original fused BF16 path avoids that
grid. The newer fused-backend profile saves about 29.5 MiB, of which only 19.69 MiB
is intrinsic displacement compression. See the roofline analysis for the distinction.

All 19 official Learn2Reg OASIS validation pairs (20 brains), 228 registrations. Only INT8 `amax=0.25` was tested in this sweep; 0.25 is now the API default and remains user configurable. These results supersede the earlier tables for the current precision presets.

## Precision presets

`save_memory_level=0` (default) reproduces the earlier mixed-precision optimizer: BF16 stored Adam moments and INT8 gradients, with FP32 gradient smoothing, working moments, normalization, update tensors and composition output. `save_memory_level=1` uses BF16 tensors for these optimizer operations and composition output. Both levels default to BF16 stored Adam moments. Explicit dtype options override preset defaults.

Images stay BF16 for every row. Spatial coordinates/interpolation register arithmetic and the common LNCC loss use FP32 at both levels. Floating fields retain gradients in their own dtype, so FP32 fields keep FP32 gradient buffers even at level 1 and convert them to BF16 for optimizer operations. At level 1, their BF16 composition output is copied into FP32 field storage. The FP32-field rows are field-storage comparisons, not fully FP32 optimizers; set `state_dtype=torch.float32` explicitly for fully FP32 Adam at level 0.

See [the API and dtype table](../int8_displacements.md#memory-presets) for every tensor dtype.

## Dice and peak memory

Dice is macro Dice over 35 foreground labels and then pairs, evaluated using the learned displacement field and a common FP32 nearest-neighbor reference sampler. Peak is the worst absolute PyTorch allocated peak **during `optimize()` only** across the 19 pairs. Counters are reset immediately before optimization and captured before reconstruction, label propagation or Jacobian evaluation. Resident benchmark inputs and optimizer state are included; evaluation, unused allocator cache and CUDA context memory are excluded.

| Optimizer | Field | Level 0 Dice | Level 0 peak (MiB) | Level 1 Dice | Level 1 peak (MiB) |
|---|---|---:|---:|---:|---:|
| SGD | INT8, amax=0.25 | 0.786198 | 777.72 | 0.789979 | 777.72 |
| SGD | BF16 | 0.787878 | 887.00 | 0.791717 | 807.25 |
| SGD | FP32 | 0.787853 | 935.61 | 0.790826 | 856.46 |
| Adam | INT8, amax=0.25 | 0.788141 | 856.47 | 0.763300 | 856.47 |
| Adam | BF16 | 0.787025 | 964.86 | 0.781567 | 886.11 |
| Adam | FP32 | 0.790194 | 1014.36 | 0.781405 | 935.32 |

Level-0 INT8 Adam is comparable to the BF16-field baseline under these settings (0.7881 versus 0.7870). Level-1 INT8 Adam drops to 0.7633 versus 0.7816 for BF16 fields, a 1.83 Dice-percentage-point difference. INT8 peak memory is unchanged between the levels for both optimizers because their overall peaks occur during loss evaluation inside optimization. For these settings, level 1 therefore provides no measured INT8 peak-memory benefit and reduces Adam accuracy. There is no blanket accuracy-parity claim for level 1.

Level-0 SGD INT8 is 0.7862 versus 0.7879 for BF16; level-1 SGD INT8 is 0.7900 versus 0.7917. Each pair/configuration has one CUDA run, with no deterministic-algorithm guarantee or label-based tuning. Small differences from earlier runs should not be treated as repeated-run statistics.

## Folding after BF16 reconstruction

Fields are already at native resolution, so reconstruction converts values to BF16 without spatial upsampling. Folding is the negative-Jacobian percentage within the fixed brain foreground, excluding two boundary voxels. Coordinates and finite differences are evaluated in FP32 after BF16 rounding. Dice above uses the learned field before this optional evaluation conversion.

| Optimizer | Field | Level 0 folding (%) | Level 1 folding (%) |
|---|---|---:|---:|
| SGD | INT8, amax=0.25 | 1.104337 | 0.567969 |
| SGD | BF16 | 0.058825 | 0.122186 |
| SGD | FP32 | 0.023083 | 0.124540 |
| Adam | INT8, amax=0.25 | 0.000827 | 0.000052 |
| Adam | BF16 | 0.000000 | 0.000000 |
| Adam | FP32 | 0.000000 | 0.000000 |

## Memory breakdown

A separate instrumented first-pair run measured allocations coexisting at each actual loss-forward peak. These are first-pair profile totals, not the worst-over-19 peaks above; instrumentation/allocation order can produce small workspace differences. Every row includes 131.25 MiB of resident benchmark inputs. The residual records other live workspaces at the same peak, rather than adding temporary maxima from different phases.

| Optimizer | Field | Level | Field MiB | Identity grid MiB | Moments MiB | Prior-scale field/grad MiB | Other workspaces MiB | Total peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SGD | BF16 | 0 | 39.38 | 78.75 | 0.00 | 9.84 | 627.78 | 887.00 |
| SGD | FP32 | 0 | 78.75 | 78.75 | 0.00 | 19.69 | 627.58 | 936.02 |
| SGD | INT8 | 0 | 19.69 | 0.00 | 0.00 | 0.00 | 626.78 | 777.72 |
| SGD | BF16 | 1 | 39.38 | 0.00 | 0.00 | 9.84 | 626.78 | 807.25 |
| SGD | FP32 | 1 | 78.75 | 0.00 | 0.00 | 19.69 | 626.78 | 856.46 |
| SGD | INT8 | 1 | 19.69 | 0.00 | 0.00 | 0.00 | 626.78 | 777.72 |
| Adam | BF16 | 0 | 39.38 | 78.75 | 78.75 | 9.84 | 626.89 | 964.86 |
| Adam | FP32 | 0 | 78.75 | 78.75 | 78.75 | 19.69 | 627.58 | 1014.77 |
| Adam | INT8 | 0 | 19.69 | 0.00 | 78.75 | 0.00 | 626.78 | 856.47 |
| Adam | BF16 | 1 | 39.38 | 0.00 | 78.75 | 9.84 | 626.89 | 886.11 |
| Adam | FP32 | 1 | 78.75 | 0.00 | 78.75 | 19.69 | 626.89 | 935.32 |
| Adam | INT8 | 1 | 19.69 | 0.00 | 78.75 | 0.00 | 626.78 | 856.47 |

- At level 0, INT8 saves 19.69 MiB of field storage relative to BF16, 78.75 MiB of cached identity-grid storage, and 9.84 MiB of prior-scale field/gradient retention, plus small workspace differences. Both SGD and Adam show this pattern. Relative to FP32 fields, the corresponding field and prior-scale savings are 59.06 and 19.69 MiB.
- At level 1, both paths use the same fused composition implementation without a cached identity grid. INT8 versus BF16 therefore saves approximately 19.69 + 9.84 = 29.53 MiB, with small workspace differences. INT8 versus FP32 saves approximately 59.06 + 19.69 = 78.75 MiB.
- Switching levels removes FP32 update/moment promotion buffers during optimizer steps, but those temporaries do not determine the global peak here. BF16/FP32 floating paths also stop retaining an identity grid at level 1; INT8 already avoids that grid at level 0.
- Current retained gradients are 39.375 MiB for INT8/BF16 fields and 78.75 MiB for FP32 fields. They are allocated after the measured loss-forward peaks. Stored Adam moments total 78.75 MiB at both levels and all field dtypes; SGD uses no momentum in this benchmark. FP32 LNCC workspaces dominate the residual.

## Settings and reproduction

Native array shape 192×224×160; compositive Greedy; scales 4/2/1; iterations 200/100/50; rectangular LNCC window 7; LR 0.25; gradient sigma 1.0; warp sigma 0.25; compose_n=1; scaledown=True; Adam beta1=0.1/beta2=0.99; INT8 stochastic seed 17. Labels are used only for evaluation. Both GPUs were RTX 6000 Ada; this sweep used the standalone extension with the original fused-ops backend disabled.

```python
registration = GreedyRegistration(
    ...,
    optimizer="Adam",
    save_memory_level=0,  # default; use 1 for BF16 optimizer tensors
    dtype=torch.float32,  # geometry
    displacement_dtype=torch.int8,  # or torch.bfloat16 / torch.float32
    displacement_amax=0.25,  # default; user configurable
)
```

```bash
python -m scripts.benchmark_int8_oasis --dataset /path/to/OASIS --no-slices --output /tmp/oasis-memory-levels
python -m scripts.report_int8_oasis /tmp/oasis-memory-levels
python -m scripts.profile_int8_memory --dataset /path/to/OASIS --output /tmp/memory-levels-profile.json
```

Use different GPUs with `--part 0 --parts 2` and `--part 1 --parts 2` to shard validation. Metadata/source hashes prevent mixing configurations; JSONL checkpoints permit resume. Reporting verifies all 228 configurations/pairs, full iteration schedules and the actual retained gradient, moment and update dtypes. The dataset must already be available under the applicable OASIS/Learn2Reg access terms. No dataset images or private raw reports are published in the PR.

## Validation

All 398 focused tests passed with the standalone extension and again with the installed extension backend. These include forward/backward dtype combinations, BF16 tensor-reference Adam, no-full-field-FP32 allocation assertions in BF16 optimizer steps, preset equivalence to explicit dtype settings across all three field types and both optimizers, Greedy/SyN forwarding, default bounds, explicit overrides, resize/reset/cycle handling and upstream SVF regressions.
