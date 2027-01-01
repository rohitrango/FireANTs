# Capped-resolution Adam moments

`adam_moment_scale` is an option of the compositive Adam optimizer, passed through
`optimizer_params`. Its default is **1**, which preserves the existing optimizer
path. Any other value must be a finite positive value present in the registration
`scales` list. The option is supported by Greedy and SyN compositive registration.

```python
registration = GreedyRegistration(
    scales=[4, 2, 1], iterations=[200, 100, 50],
    fixed_images=fixed, moving_images=moving,
    optimizer="Adam", optimizer_lr=0.25,
    optimizer_params={"adam_moment_scale": 2},
)
```

With `adam_moment_scale=2`, moments follow optimization at scales 4 and 2, then
remain on the scale-2 grid when the displacement advances to scale 1. The grid
shape is computed from the original fixed-image dimensions using the existing
minimum image size of 32 per dimension, and never exceeds the current field size.
No full-resolution master moments are retained.

At a mismatched resolution, the optimizer first applies its existing full-field
gradient preprocessing (including weight decay/Jacobian handling when configured),
then restricts the gradient with bilinear/trilinear interpolation and
`align_corners=True`. It updates both moments from that restricted gradient,
including its square for the second moment, and computes the bias-corrected Adam
update on the moment grid. The update is interpolated directly into the existing
full-resolution gradient storage. A single temporary coarse field is reused for
the restricted gradient and the Adam update, then released before composition.

The native PyTorch output-aware interpolation operators avoid an additional
full-resolution update allocation and any cached identity grid. Moment dtypes,
full-field normalization/voxel-step limits, learning rate, composition and fused
Gaussian smoothing retain their existing behavior. `reset_step` still controls
bias-correction reset at optimization level changes, including when the capped
moment shape does not change. With `reset=True`, moments are zeroed at a new
field resolution even when their capped shape is unchanged. CPU offload retains
the capped moment shape. Spatially sharded fields are rejected for a nondefault
cap; independent data-parallel fields are not spatially sharded.

This changes the optimizer: fine-resolution displacements receive updates
interpolated from a coarser grid, so fine spatial detail can be lost. It does not
only compress stored moments. Measure registration accuracy for the intended
images and settings.

For native OASIS resolution 192 × 224 × 160 with FP32 three-component moments:

| `adam_moment_scale` | Finest moment shape | Both moments |
| --- | --- | ---: |
| 1 | 192 × 224 × 160 | 157.50 MiB |
| 2 | 96 × 112 × 80 | 19.69 MiB |
| 4 | 48 × 56 × 40 | 2.46 MiB |

For scale c in 3D without minimum-size clamping, both moment tensors occupy
approximately `24*N/c**3` bytes, where N is the full-resolution voxel count. The
additional gradient/update scratch occupies `12*N/c**3` bytes during the Adam
step. Overall peak allocation also depends on CC, gradient smoothing, composition,
and tensor lifetimes; it must be measured rather than inferred from state size.

Run the official validation comparison with:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.benchmark_adam_moment_scale \
    --dataset /path/to/OASIS --moment-scales 4 2 1 \
    --output /tmp/adam-moment-scale-oasis.jsonl
```

The benchmark evaluates all validation pairs, rectangular/Gaussian CC and
ANTs/filtered gradients at window 15. It records Dice, synchronized optimization
time, optimization-only peak allocated memory and actual moment storage/shape.
Segmentation labels remain on CPU until optimization peak memory is recorded.

See [the all-19-pair OASIS results](adam_moment_scale_oasis.md) for
measured Dice, optimization-only memory, timing, and the accuracy tradeoff.

See also [the window-5 OASIS comparison](adam_moment_scale_window5_oasis.md) for
all-19-pair results with the smaller CC window.
