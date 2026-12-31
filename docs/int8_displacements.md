# INT8 displacement storage

Compositive Greedy and SyN registration support displacement storage independently
of image storage. Images can remain BF16 or FP32. Geometry/interpolation uses
FP32 coordinates and register accumulations; optimizer tensors can separately
use BF16 or FP32 updates. Affine matrices remain floating point.

```python
registration = GreedyRegistration(
    scales=[4, 2, 1], iterations=[200, 100, 50],
    fixed_images=fixed, moving_images=moving,
    optimizer="Adam",                         # state_dtype below is Adam-specific
    optimizer_params={"update_dtype": torch.bfloat16, "state_dtype": torch.bfloat16},
    dtype=torch.float32,                       # geometry precision
    displacement_dtype=torch.int8,
    displacement_amax=0.25,                    # default: 0.5
    displacement_grad_dtype=torch.bfloat16,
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
`v(x) + u(x + v(x))` with FP32 coordinate/interpolation register math, reading
quantized or floating neighbors directly. It reads BF16 increments and writes a
BF16 composition result in BF16-update mode, without promoting full-field update
tensors. Quantization reads that BF16 result directly. It follows warp smoothing;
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

`optimizer_params={"update_dtype": torch.bfloat16}` selects BF16 optimizer tensor
arithmetic: gradient smoothing, moment updates, bias-correction intermediates,
normalization and increment tensors remain BF16. Adam moment storage defaults to
that update dtype; `state_dtype=torch.bfloat16` can also be supplied explicitly.
No FP32 gradient or moment promotion buffers are created in the matched BF16
mode. SGD momentum follows the selected update dtype too.

Selecting only `state_dtype=torch.bfloat16` while retaining FP32 updates is a
different, mixed-precision mode: BF16 moments are temporarily promoted for FP32
updates. Results for that mode must not be described as BF16 optimizer arithmetic.
Without an explicit update dtype, the legacy registration dtype selects update
precision. INT8 gradient storage defaults to the selected update precision.
Floating trainable displacement parameters follow PyTorch's requirement that
their gradients match parameter dtype; choose BF16 field storage or INT8 with
BF16 gradients for the matched BF16 comparison.

The OASIS benchmark keeps the same FP32 LNCC loss and FP32 spatial-coordinate
arithmetic on both sides. Its BF16 label refers specifically to optimizer update,
gradient and moment tensors. Kernel-internal accumulations and spatial backward
scatter scratch can use FP32; retained displacement gradients remain BF16.

A native OASIS three-component gradient uses 78.75 MiB in FP32 or 39.375 MiB in
BF16. This does not imply the same reduction in overall peak memory: the measured
benchmark peaks occur during the LNCC forward pass, before the retained gradient
exists. See the [OASIS results and memory breakdown](benchmarks/int8_oasis.md).
BF16 moment storage halves `m`/`v` from 157.50 to 78.75 MiB at the same resolution.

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
python -m scripts.benchmark_int8_oasis --dataset /path/to/OASIS --displacement-grad-dtype bfloat16 --adam-state-dtype bfloat16 --optimizer-update-dtype bfloat16 --output /tmp/oasis-matched-bf16-updates
python -m scripts.profile_int8_memory --dataset /path/to/OASIS --output /tmp/int8-memory.json
```

The native OASIS benchmark reads the official `registration_val` manifest, resumes
completed JSONL records, and verifies source/configuration metadata before resume.
Its measurements reset the peak counter immediately before `optimize()` and
capture it before BF16 reconstruction, label warping or Jacobian evaluation.
