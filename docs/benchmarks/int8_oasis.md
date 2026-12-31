# Matched BF16 optimizer comparison on OASIS

**This is a BF16 optimizer-tensor comparison.** Displacement gradients, Adam first/second moments, gradient smoothing, normalization and update intermediates use BF16 on both sides. There are no full-field FP32 gradient or moment promotion buffers in the tested optimizer step. INT8 changes displacement storage, not optimizer precision.

Images remain BF16. The same FP32 LNCC loss and FP32 spatial-coordinate/interpolation arithmetic are used on both sides. BF16 tensor operations can use higher-precision register accumulations inside CUDA kernels; the precision claim concerns optimizer tensors and their rounding, not every machine instruction.

The earlier BF16-storage/FP32-update experiments were mixed-precision experiments and are not the BF16-optimizer baseline below. In particular, their Adam parity result must not be carried over to BF16 update arithmetic.

All 19 official Learn2Reg OASIS validation pairs (20 native T1 MRI scans), 114 registrations. Native array shape 192×224×160; compositive Greedy; scales 4/2/1; iterations 200/100/50; rectangular LNCC window 7; LR 0.25; gradient sigma 1.0; warp sigma 0.25; compose_n=1; scaledown=True; Adam beta1=0.1/beta2=0.99; INT8 stochastic seed 17. Labels are used only for evaluation.

Dice is the mean over 35 foreground labels and then pairs using a common FP32 nearest-neighbor reference sampler. Folding is the mean negative-Jacobian percentage inside fixed brain labels after reconstructing the field in BF16, excluding two boundary voxels. Fields are already native resolution: no extra spatial upsampling is performed.

**Peak memory is the worst absolute PyTorch allocated peak during `optimize()` across pairs.** The counter is reset immediately before optimization and captured before BF16 reconstruction, label propagation or Jacobian evaluation. Resident benchmark inputs and optimizer state are included; evaluation, unused allocator cache and CUDA context memory are excluded. Times are synchronized optimization-only means.

| Optimizer | Displacement | Mean Dice | Folding after BF16 (%) | Peak allocated (MiB) | Optimize (s) |
|---|---|---:|---:|---:|---:|
| SGD | BF16 | 0.7914 | 0.125169 | 807.9 | 1.851 |
| SGD | INT8, amax=0.25 | 0.7917 | 0.566987 | 777.7 | 1.845 |
| SGD | INT8, amax=0.5 | 0.7864 | 1.736974 | 777.7 | 1.856 |
| Adam | BF16 | 0.7811 | 0.000000 | 887.4 | 1.905 |
| Adam | INT8, amax=0.25 | 0.7638 | 0.000022 | 857.7 | 1.903 |
| Adam | INT8, amax=0.5 | 0.7561 | 0.001185 | 857.7 | 1.912 |

**SGD at amax=0.25 remains comparable to BF16 fields. Adam does not:** INT8 loses 1.73 Dice percentage points at amax=0.25 and 2.50 points at amax=0.5 relative to the matched BF16-field baseline. A general accuracy-parity claim is therefore not supported for BF16 Adam updates under these settings. Each pair/configuration has one CUDA run, with no deterministic-algorithm guarantee or label-based tuning.

Every raw record was checked for BF16 retained gradients, BF16 update dtype, BF16 Adam m/v, native moment storage of 78.75 MiB for both vectors combined, and the complete 200/100/50 schedule.

## Memory breakdown

A first-pair profile measured the components coexisting at the actual native-resolution loss-forward peak. It tracks prior-scale field/gradient lifetimes through weak references. The residual is the remaining live allocation total at that peak, not a sum of temporary maxima from different phases.

| Allocation at peak (MiB) | SGD BF16 | SGD INT8 | Adam BF16 | Adam INT8 |
|---|---:|---:|---:|---:|
| Benchmark inputs | 131.25 | 131.25 | 131.25 | 131.25 |
| Stored displacement | 39.38 | 19.69 | 39.38 | 19.69 |
| Cached identity grid | 0.00 | 0.00 | 0.00 | 0.00 |
| Adam moments / SGD momentum | 0.00 | 0.00 | 78.75 | 78.75 |
| Prior-scale field and gradient still live | 9.84 | 0.00 | 9.84 | 0.00 |
| Other live loss/sampling workspaces | 626.78 | 626.78 | 628.14 | 628.03 |
| **Total first-pair peak** | **807.25** | **777.72** | **887.36** | **857.72** |

Both paths use the same fused composition implementation and generate coordinates in registers, so neither caches a full identity grid. The saving is approximately 19.69 MiB from displacement storage plus 9.84 MiB from avoiding a retained prior-scale dense field/gradient, with small workspace differences. The earlier approximately 109 MiB saving included eliminating a grid from a different BF16 fallback path and is not the matched BF16-update saving.

Current retained gradients are 39.375 MiB in both paths; Adam moments total 78.75 MiB in both. Those after-backward gradient buffers do not coexist with the measured loss-forward peak. The FP32 LNCC workspaces dominate total allocation.

## Configuration and reproduction

```python
registration = GreedyRegistration(
    ...,
    optimizer="Adam",
    optimizer_params={"update_dtype": torch.bfloat16, "state_dtype": torch.bfloat16},
    dtype=torch.float32,  # spatial geometry
    displacement_dtype=torch.int8,  # use torch.bfloat16 for the matched baseline
    displacement_grad_dtype=torch.bfloat16,
    displacement_amax=0.25,
)
```

```bash
python -m scripts.benchmark_int8_oasis --dataset /path/to/OASIS --displacement-grad-dtype bfloat16 --adam-state-dtype bfloat16 --optimizer-update-dtype bfloat16 --output /tmp/oasis-matched-bf16-updates
python -m scripts.report_int8_oasis /tmp/oasis-matched-bf16-updates
python -m scripts.profile_int8_memory --dataset /path/to/OASIS --optimizer-update-dtype bfloat16 --adam-state-dtype bfloat16 --output /tmp/bf16-update-memory.json
```

Use different GPUs with `--part 0 --parts 2` and `--part 1 --parts 2` to shard validation. Metadata/source hashes prevent mixing configurations; JSONL checkpoints permit resume. The dataset must already be available under the applicable OASIS/Learn2Reg access terms.

## Implementation checks

The focused suite passed all 364 tests with both the standalone extension and the installed extension backend.

- Composition reads BF16 increments and INT8/BF16/FP32 fields directly; its output has the update dtype.
- INT8 encoding reads the BF16 composition result directly, without a full FP32 input copy.
- BF16 optimizer steps are checked with TorchDispatch allocation assertions that reject full-field FP32 outputs, plus a BF16-tensor numerical Adam reference.
- Geometry, spatial interpolation and common LNCC loss precision remain explicitly separate from optimizer tensor precision.
