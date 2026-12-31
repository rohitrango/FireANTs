# INT8 displacement storage

Compositive Greedy and SyN registration support displacement storage independently
of image storage. Images can remain BF16 or FP32. Geometry/interpolation uses
FP32 coordinates and register accumulations; optimizer tensors can separately
use BF16 or FP32 updates. Affine matrices remain floating point.

```python
registration = GreedyRegistration(
    scales=[4, 2, 1], iterations=[200, 100, 50],
    fixed_images=fixed, moving_images=moving,
    optimizer="Adam",
    save_memory_level=0,                       # default: FP32 updates; 1: BF16 updates
    dtype=torch.float32,                       # geometry precision
    displacement_dtype=torch.int8,
    displacement_amax=0.25,                    # default; user configurable
    displacement_grad_dtype=torch.bfloat16,
    displacement_rounding="stochastic",       # default; "nearest" is also available
    displacement_seed=17,
)
registration.optimize()
displacement = registration.warp.get_warp()     # decoded differentiable FP32 tensor
```

Choose image storage when constructing `Image(..., dtype=...)` or with
`BatchedImages.to(...)`. Explicit `displacement_dtype=torch.bfloat16` and
`torch.float32` also work. Omitting `displacement_dtype` preserves the existing
field dtype selection. The precision presets below select optimizer defaults.

## Memory presets

`save_memory_level` is available on `GreedyRegistration`, `SyNRegistration` and
`CompositiveWarp` for compositive SGD/Adam with INT8, BF16 or FP32 fields:

- **0 (default)** reproduces the earlier mixed-precision optimizer: BF16 stored
  Adam moments and INT8-field gradients, promoted to FP32 for smoothing, moment
  updates, normalization and composition output.
- **1** uses BF16 smoothing, moment arithmetic, normalization, update tensors and
  composition output. Stored Adam moments and INT8-field gradients remain BF16.

Explicit `optimizer_params["update_dtype"]`, `optimizer_params["state_dtype"]`
and `displacement_grad_dtype` override their preset defaults independently. The
input `optimizer_params` dictionary is not modified. `state_dtype` is Adam-only;
SGD momentum, when enabled, uses the update dtype.

| Level | Stored field | Retained gradient | Stored Adam m/v | Working m/v | Update / composition output |
|---|---|---|---|---|---|
| 0 | INT8 | BF16 | BF16 | FP32 | FP32, then INT8 encoding |
| 0 | BF16 | BF16 | BF16 | FP32 | FP32, then BF16 storage |
| 0 | FP32 | FP32 | BF16 | FP32 | FP32 |
| 1 | INT8 | BF16 | BF16 | BF16 | BF16, then INT8 encoding |
| 1 | BF16 | BF16 | BF16 | BF16 | BF16 |
| 1 | FP32 | FP32 | BF16 | BF16 | BF16, then FP32 storage |

Floating parameters retain gradients in their own dtype as required by PyTorch.
In particular, level 1 with an FP32 field retains an FP32 gradient buffer, then
converts it to BF16 for gradient smoothing and optimizer operations. Its BF16
composition result is copied into FP32 field storage. Level 0's FP32-field row
still stores Adam moments in BF16; a fully FP32 optimizer can be selected with
`optimizer_params={"state_dtype": torch.float32}` at level 0.

Both levels keep FP32 loss/geometry in the benchmark and FP32 spatial
interpolation register arithmetic. Higher-precision internal accumulations are
separate from full-field tensor storage. Level 1 does not guarantee a lower
overall peak: the dominant loss workspace and retained field/gradient lifetimes
also matter. See the [OASIS benchmark](benchmarks/int8_oasis.md).

Level 1 is unsupported for geodesic deformation and other optimizers; level 0
leaves those existing modes unchanged.

Only levels 0/1 are supported. Experimental 8-bit Adam moment modes 2/3 were
removed after substantial OASIS Dice degradation; the retained implementation
supports BF16 or FP32 moment storage. See the [rejected experiment](benchmarks/int8_adam8_oasis.md)
and [level-0 roofline and memory-scaling analysis](benchmarks/int8_roofline.md).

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
normalization and increment tensors remain BF16. The compositive precision presets
default Adam moment storage to BF16; `state_dtype` can override it explicitly.
No FP32 gradient or moment promotion buffers are created in the matched BF16
mode. SGD momentum follows the selected update dtype too.

Selecting only `state_dtype=torch.bfloat16` while retaining FP32 updates is a
different, mixed-precision mode: BF16 moments are temporarily promoted for FP32
updates. Results for that mode must not be described as BF16 optimizer arithmetic.
Without explicit overrides, `save_memory_level` selects update precision and
INT8 gradient storage defaults to BF16 at both levels.
Floating trainable displacement parameters follow PyTorch's requirement that
their gradients match parameter dtype; choose BF16 field storage or INT8 with
BF16 gradients for the matched BF16 comparison.

The OASIS benchmark keeps the same FP32 LNCC loss and FP32 spatial-coordinate
arithmetic across levels. Its BF16 update label refers to optimizer update and
moment tensors, with the FP32 retained-gradient exception for FP32 fields noted
above. Kernel-internal accumulations and spatial backward scatter scratch can
use FP32.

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
python -m pytest tests/test_save_memory_level.py tests/test_int8_sampler.py tests/test_int8_composer.py tests/test_int8_registration.py tests/test_int8_ownership_edges.py tests/test_int8_syn.py tests/test_int8_oasis_metrics.py -q
python -m scripts.benchmark_int8_oasis --dataset /path/to/OASIS --no-slices --output /tmp/oasis-memory-levels
python -m scripts.report_int8_oasis /tmp/oasis-memory-levels
python -m scripts.profile_int8_memory --dataset /path/to/OASIS --output /tmp/int8-memory.json
```

The native OASIS benchmark reads the official `registration_val` manifest, resumes
completed JSONL records, and verifies source/configuration metadata before resume.
Its measurements reset the peak counter immediately before `optimize()` and
capture it before BF16 reconstruction, label warping or Jacobian evaluation.
