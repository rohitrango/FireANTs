# INT8 displacement storage

Compositive Greedy and SyN registration support displacement storage independently
of image storage. Images can remain BF16 or FP32; coordinate calculations,
interpolation weights, smoothing and optimizer arithmetic use FP32 in the INT8
path. Affine matrices remain floating point.

```python
registration = GreedyRegistration(
    scales=[4, 2, 1], iterations=[200, 100, 50],
    fixed_images=fixed, moving_images=moving,
    optimizer="Adam",                         # state_dtype below is Adam-specific
    optimizer_params={"state_dtype": torch.bfloat16},  # optional Adam m/v storage
    dtype=torch.float32,
    displacement_dtype=torch.int8,
    displacement_amax=0.25,                    # default: 0.5
    displacement_grad_dtype=torch.bfloat16,    # default for INT8: torch.float32
    displacement_rounding="stochastic",       # default; "nearest" is also available
    displacement_seed=17,
)
registration.optimize()
displacement = registration.warp.get_warp()     # decoded differentiable FP32 tensor
```

Choose image storage when constructing `Image(..., dtype=...)` or with
`BatchedImages.to(...)`. Explicit `displacement_dtype=torch.bfloat16` and
`torch.float32` also work. Omitting the new options preserves the existing dtype
selection.

## Representation and updates

Signed symmetric quantization uses `u = q * (amax / 127)` with codes `-127..127`.
`amax` is finite and positive, measured per component in normalized displacement
coordinates, before affine transformation. It bounds component magnitude rather
than vector norm or final sample coordinates. Quantization saturates at the
bound. Identity coordinates and affine transforms are never stored as INT8.

The owner stores an INT8 buffer and scalar metadata, with no full floating master
field or residual. Sampling decodes values in registers. Composition computes
`v(x) + u(x + v(x))` in FP32, reading quantized neighbors directly, and writes a
separate floating temporary. Quantization follows optional warp smoothing;
multiscale resizing interpolates decoded values before encoding once.

Stochastic rounding preserves sub-bin changes in expectation. Nearest rounding
can erase small SGD/Adam updates. Backward supplies a straight-through surrogate
`dL/du`, in normalized displacement units, rather than differentiating integer
rounding or multiplying the optimizer gradient by the quantization scale.

Quantization scale, rounding mode, seed, step counter and gradient-storage dtype
are included in the owner's state dict. Existing state dicts without a gradient
dtype load with FP32 gradients.

## Gradient storage

For INT8 fields, `displacement_grad_dtype` selects FP32 or BF16 storage. The
sampler accumulates each gradient component in FP32 across image channels. For
unshared fields, it can store the result directly as BF16 without allocating a
full FP32 output buffer. Broadcast/shared fields first reduce in an FP32 scratch
buffer and convert once. Composition backward also uses FP32 scatter accumulation
before storing the requested gradient dtype. Image gradients retain image dtype.

Gradient smoothing and update arithmetic use FP32. Adam moment storage defaults
to the registration compute dtype (normally FP32); set
`optimizer_params={"state_dtype": torch.bfloat16}` to store both `m` and `v` in
BF16 too. Moments are promoted temporarily for the FP32 moment/update calculation,
then rounded back to their storage dtype; no persistent FP32 moment master is
kept. A BF16 stored gradient is promoted when those calculations need it. Floating trainable displacement
parameters follow PyTorch's requirement that their gradients have the same dtype
as the parameter; the independent gradient option is intended for INT8 ownership.

A native OASIS three-component gradient uses 78.75 MiB in FP32 or 39.375 MiB in
BF16. This does not imply the same reduction in overall peak memory: the measured
benchmark peaks occur during the LNCC forward pass, before the retained gradient
exists. See the [OASIS results and memory breakdown](benchmarks/int8_oasis.md).
BF16 moment storage halves `m`/`v` from 157.50 to 78.75 MiB at the same resolution
and reduces the measured INT8 Adam optimization peak from 935.22 to 856.47 MiB.

## Supported operations and limits

The standalone CUDA module supports 2D/3D sampling, linear/nearest interpolation,
zeros/border/reflection image padding, both `align_corners` conventions, batch
broadcasting, and FP32 affine transforms. Composition uses zero padding, matching
the existing optimizers. CPU references decode and sample in FP32.

Compressed sampling takes an owner, since a bare INT8 tensor lacks scale metadata.
Absolute grids, custom output bounds/buffers, `grid_affine` gradients and second
derivatives are unsupported in this path. Stationary-velocity and distributed
registration are not wired to compressed ownership. Quantization and clipping
can introduce folding; no topology-preserving rejection is applied.

## Build and validation

The normal `fused_ops/setup.py` build includes `fireants_quantized_ops` alongside
the original extension. To build only the new module:

```bash
cd fused_ops
python setup_quantized.py build_ext --inplace
```

Make that output directory importable or install the built extension. From a
source checkout, the Python wrapper can instead compile the three small sources
lazily, using PyTorch's extension loader and `ninja`. Builds default to two
workers and a node-local temporary cache. Override `TORCH_EXTENSIONS_DIR` with an
appropriate node-local path when needed. Compatible existing fused-sampler
calls keep their installed backend.

```bash
python -m pytest tests/test_int8_sampler.py tests/test_int8_composer.py tests/test_int8_registration.py tests/test_int8_ownership_edges.py tests/test_int8_syn.py tests/test_int8_oasis_metrics.py -q
python -m scripts.benchmark_int8_oasis --dataset /path/to/OASIS --output /tmp/oasis-int8
python -m scripts.benchmark_int8_oasis --dataset /path/to/OASIS --displacement-grad-dtype bfloat16 --output /tmp/oasis-int8-bf16-grad
python -m scripts.benchmark_int8_oasis --dataset /path/to/OASIS --displacement-grad-dtype bfloat16 --adam-state-dtype bfloat16 --config adam-int8-025 adam-int8-050 --output /tmp/oasis-int8-bf16-grad-moments
python -m scripts.profile_int8_memory --dataset /path/to/OASIS --output /tmp/int8-memory.json
```

The native OASIS benchmark reads the official `registration_val` manifest, resumes
completed JSONL records, and verifies source/configuration metadata before resume.
Its measurements reset the peak counter immediately before `optimize()` and
capture it before BF16 reconstruction, label warping or Jacobian evaluation.
