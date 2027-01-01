# Fused CUDA kernels for ultra-efficient registration

To make registration faster and _really_ memory efficient for deep learning and optimization-based methods (including FireANTs), we implement a set of fused CUDA kernels that implement

- Affine and Deformable Interpolation
- Warp Composition
- Cross Correlation
- Mutual Information

The performance benefits are staggering - the interpolation, warp composition, and mutual information now become $O(1)$ operations that scale much better with image size. Training deep learning models with our fused operations can reduce training time by upto 80% and memory usage by upto 20%. More details in the [paper](https://arxiv.org/abs/2509.25044).

## Installation
Make sure that `fireants` and `fireants_fused_ops` are installed. See the [README.md](../README.md) for more details.

## Basic Usage

> [!NOTE] 
> All the examples below are for 3D images but work for 2D images as well.

> [!TIP] 
> For all the examples below, make sure that all inputs are contiguous.

### Interpolation
First, import the package:
```python
from fireants.interpolator import fireants_interpolator as fi
```

To sample from an image
```python
image = torch.randn(1, 1, 128, 128, 128).cuda()
displacement = torch.randn(1, 192, 160, 224, 3).cuda()  # displacement field u(x)
interpolated_image = fi(image, grid=displacement)   # computes I(x + u(x))
```
Note that in PyTorch convention, vector fields are stored in channel-last format, but images are stored in channel-first format (except batch dimension).

If an affine transformation is provided, you can use the `affine` flag to specify:
```python
interpolated_image = fi(image, affine=affine)   # computes I(Ax)
```

If the target shape is different from the input shape, you can specify the `out_shape` parameter:
```python
interpolated_image = fi(image, affine=affine, out_shape=(192, 160, 224))   # spatial dims are provided as a tuple
interpolated_image = fi(image, affine=affine, out_shape=(1, 1, 192, 160, 224))   # also works
```

To compute a composite warp field (affine + displacement), you can specify both the `affine` and `grid` parameters:
```python
interpolated_image = fi(image, affine=affine, grid=displacement)   # computes I(Ax + u(x))
```

If the warp field is _not_ a displacement field (i.e. it is a full warp field), you can use the `is_displacement` flag to specify:
```python
interpolated_image = fi(image, grid=displacement, is_displacement=False)   # computes I(x + v(x))
```

If you specify `is_displacement=False`, then the `affine` parameter is ignored.

### Warp Composition
A similar implementation is used for warp composition. 

Warp composition can be used to perform diffeomorphic updates or computing scaling-or-squaring (examples below). In FireANTs, we implement a generic warp composition of the form $u \circ (Ax + v)$ where $u, v$ are displacement fields, $A$ is an affine transformation. 

```python
u = torch.randn(1, 192, 160, 224, 3).cuda()
v = torch.randn(1, 192, 160, 224, 3).cuda()
affine = torch.randn(1, 3, 4).cuda()
composed_warp = fi.warp_composer(u, affine=affine, v=v)   # computes u \circ (Ax + v)
```

If `affine` is not provided, it is assumed to be the identity grid. 

Implementing scaling-and-squaring is easy:
```python
# 'v' is the velocity field v(x)
def scaling_and_squaring(v: torch.Tensor, n: int = 6):
  u = v / 2**n
  for i in range(n):
    u = fi.warp_composer(u, affine=None, v=u)
  return u
```

> [!WARNING] 
> $v$ cannot be a warp field, it must be a displacement field. If you have a warp field, subtract the identity grid from it to get a displacement field.

### Mutual Information

```python
from fireants.losses.fusedmi import FusedGlobalMutualInformationLoss as FusedMI
pred = torch.randn(1, 1, 192, 160, 224).cuda().requires_grad_(True)
target = torch.randn(1, 1, 192, 160, 224).cuda()
loss_module = FusedMI(num_bins=32, )
loss = loss_module(pred, target)
loss.backward()
```
This loss also works for multi-channel images, where it calculates the mutual information for each channel independently and averages across the channels.

### Cross Correlation

```python
from fireants.losses.fusedcc import FusedLocalNormalizedCrossCorrelationLoss as FusedLNCC
pred = torch.randn(1, 1, 192, 160, 224).cuda().requires_grad_(True)
target = torch.randn(1, 1, 192, 160, 224).cuda()
loss_module = FusedLNCC(kernel_size=7)
loss = loss_module(pred, target)
loss.backward()
```

For networks like TransMorph on Pytorch >= 1.9.1, the LNCC loss with box kernel (default) [does not work well](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/issues/55). In that case, use the gaussian kernel instead.

```python
loss_module = FusedLNCC(kernel_size=7, kernel_type='gaussian')
```

## Citation

If you use the fused CUDA kernels in your research, please cite the paper
```
@article{jena2025scalable,
  title={A Scalable Distributed Framework for Multimodal GigaVoxel Image Registration},
  author={Jena, Rohit and Zope, Vedant and Chaudhari, Pratik and Gee, James C},
  journal={arXiv preprint arXiv:2509.25044},
  year={2025}
}
```

### Tiled local cross correlation

`FusedLocalNormalizedCrossCorrelationLoss` automatically uses tiled CUDA filtering
for **any positive odd window size**, including rectangular and Gaussian windows.
The existing single-block implementation remains the fast path for sizes 3/5/7/9
when device resources permit. Other windows stream separable filtering inside a
fused tile kernel, using bounded strip workspace rather than full-volume
intermediates. Window size and Gaussian sigma retain their existing meanings.

```python
from fireants.losses.fusedcc import FusedLocalNormalizedCrossCorrelationLoss

loss = FusedLocalNormalizedCrossCorrelationLoss(
    spatial_dims=3, kernel_size=21, kernel_type="gaussian",
    sigma=1.5, use_ants_gradient=True,
)
value = loss(prediction, target)
value.backward()
```

The registration names are explicit:

```python
# Default: automatically selected tiled kernels.
registration = GreedyRegistration(..., loss_type="fusedcc", cc_kernel_size=21,
                                  cc_kernel_type="gaussian")
# Original convolution implementation, explicitly selected.
registration = GreedyRegistration(..., loss_type="untiled_fusedcc", cc_kernel_size=21,
                                  cc_kernel_type="gaussian")
```

The corresponding masked names are `masked_fusedcc` and `masked_untiled_fusedcc`.
For direct use, import `FusedLocalNormalizedCrossCorrelationLoss` from
`fireants.losses.fusedcc`, or `UntiledLocalNormalizedCrossCorrelationLoss` from
`fireants.losses.untiled_fusedcc`. Both accept the same configuration. Registration
honors `cc_kernel_type` for either name; an explicit `loss_params['kernel_type']`
continues to take precedence.

Both paths support 2D/3D, FP32/BF16/FP16 inputs, gradients for either or both images,
all reductions, masked losses, the existing ANTs approximation (`True`), and
filtered backward (`False`). Backend selection is automatic; there is no separate
mode or constructor option. FP64, older compiled extensions without suitable
kernels, or unsupported device/indexing resources retain the existing path.
Rebuild `fireants_fused_ops` to enable the new kernels.

Axis filtering preserves the existing slow-to-fast order, zero padding, moment
products, intermediate dtype rounding, normalization, regularization, and backward
formulas. Gaussian taps are constructed directly at the requested odd width,
including width one, without changing sigma with window size. FP32 loss inputs
remain recommended in low-variance images; reduced-precision inputs retain the
existing fusedcc numerical limitations.

The five local moments are consumed inside the forward kernel. Autograd saves
three FP32 backward fields for one differentiated image, or five for both images,
instead of saving the five moment volumes. FP32 inputs cache reduction-scaled
adjoints; BF16/FP16 inputs cache factors so upstream scaling retains its original
rounding. General-window filtering uses bounded strip workspace (normally at most
16 MiB; a single strip can exceed this for exceptionally wide windows), reused
across tiles. Backward reads the cached fields without modifying them, including
with `retain_graph=True`; ANTs backward is pointwise. This compact-state design
reduces FP32 loss memory but does not guarantee smaller saved state for BF16/FP16.
Total optimization timing, measured separately from evaluation, is reported below.

```sh
python -m pytest tests/test_arbitrary_tiled_fusedcc.py -q
python -m scripts.benchmark_tiled_fusedcc \
    --kernels 3 7 11 15 21 31 63 --output /tmp/arbitrary-fusedcc.json
python -m scripts.benchmark_tiled_registration \
    --dataset /path/to/OASIS --kernels 15 \
    --output /tmp/arbitrary-registration.jsonl
```

Benchmarks record the actual selected backend. The registration benchmark
validates saved metadata before resuming, keeps segmentation labels on CPU during
optimization, and captures peak allocation before evaluation.

This implementation supersedes PR #123. Current default/untiled comparisons and
test status are in the [validation report](arbitrary_tiled_fusedcc_results.md).
The earlier [small-window results](tiled_fusedcc_results.md) are retained as history.

### Fused Gaussian field smoothing

Warp and gradient smoothing automatically use a fused CUDA tile kernel for
supported channels-last vector fields. Both Greedy and SyN forward smoothing
use the same helper, as do gradient hooks and single-device SGD/Adam updates.
The optimizer writes the smoothed composed update directly into the existing
warp storage; input and output storage must be distinct. Distributed optimizer
smoothing retains its existing halo-aware convolution path.

The helper supports 2D/3D, FP32/BF16/FP16, strided inputs and dense strided output,
and per-axis odd kernels through width 63 when shared-memory/device limits permit.
Other configurations and older extensions keep the convolution fallback. It
preserves zero padding, axis order and intermediate dtype rounding. Autograd
saves only the kernel vectors; backward applies reversed taps in reverse axis
order, and higher derivatives are supported. No full-volume filtering scratch or
layout-copy buffers are allocated by the CUDA kernel.

```python
from fireants.utils.field_smoothing import smooth_field

smoothed = smooth_field(field, kernels)  # [B, H, W, (D), C], supports autograd
# In no-grad updates, out may reuse an existing distinct dense field buffer.
smooth_field(composed_update, kernels, out=warp)
```

See [the OASIS smoothing comparison](gaussian_smoothing_results.md) for baseline
and fused-smoothing optimization timing, peak allocation, and Dice across untiled,
previous tiled, and compact tiled CC. All optimization measurements exclude evaluation.
