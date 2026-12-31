// Copyright (c) 2026 Rohit Jena. All rights reserved.
// Distributed under the FireANTs License version 1.0; see LICENSE.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/GridSampler.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <cmath>

namespace {
using at::native::detail::GridSamplerPadding;

struct Shape {
  int64_t batch, channels, in[3], out[3], ni, no;
  int64_t image_batch, grid_batch, affine_batch, pre_batch;
};

template <int D, typename scalar_t, typename field_t, bool Backward>
__global__ void sample_kernel(
    const scalar_t* image, const field_t* q, const scalar_t* gout,
    const float* affine, const float* pre, scalar_t* output,
    float* gimage, float* gu, at::BFloat16* gu_bf16, float* gaffine,
    Shape shape, float scale, int padding, int interpolation, bool align) {
  for (int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       p < shape.batch * shape.no; p += int64_t(blockDim.x) * gridDim.x) {
    const int64_t n = p / shape.no, pos = p % shape.no;
    const int64_t qo = ((shape.grid_batch == 1 ? 0 : n) * shape.no + pos) * D;
    const int64_t io = (shape.image_batch == 1 ? 0 : n) * shape.channels * shape.ni;
    const float* a = affine ? affine + (shape.affine_batch == 1 ? 0 : n) * D * (D + 1) : nullptr;
    const float* a_pre = pre ? pre + (shape.pre_batch == 1 ? 0 : n) * D * D : nullptr;
    float identity[D], displacement[D], coord[D], source[D], multiplier[D];
    int64_t remain = pos;
    #pragma unroll
    for (int k = 0; k < D; ++k) {
      const int64_t i = remain % shape.out[k];
      remain /= shape.out[k];
      identity[k] = align ? (shape.out[k] > 1 ? 2.f * i / (shape.out[k] - 1) - 1.f : 0.f)
                          : (2.f * (i + .5f) / shape.out[k] - 1.f);
      displacement[k] = float(q[qo + k]) * scale;
    }
    #pragma unroll
    for (int k = 0; k < D; ++k) {
      coord[k] = a ? a[k * (D + 1) + D] : identity[k];
      #pragma unroll
      for (int j = 0; j < D; ++j) {
        if (a) coord[k] += a[k * (D + 1) + j] * identity[j];
        if (a_pre) coord[k] += a_pre[k * D + j] * displacement[j];
      }
      if (!a_pre) coord[k] += displacement[k];
      if (Backward) {
        source[k] = at::native::grid_sampler_compute_source_index_set_grad(
            coord[k], int(shape.in[k]), static_cast<GridSamplerPadding>(padding), align, &multiplier[k]);
      } else {
        source[k] = at::native::grid_sampler_compute_source_index(
            coord[k], int(shape.in[k]), static_cast<GridSamplerPadding>(padding), align);
      }
    }
    int64_t low[D];
    float fraction[D];
    #pragma unroll
    for (int k = 0; k < D; ++k) {
      low[k] = interpolation == 1 ? int64_t(nearbyintf(source[k])) : int64_t(floorf(source[k]));
      fraction[k] = source[k] - low[k];
    }
    float gcoord[D] = {};
    for (int64_t c = 0; c < shape.channels; ++c) {
      float result = 0.f;
      const float go = Backward ? float(gout[(n * shape.channels + c) * shape.no + pos]) : 0.f;
      const int corners = interpolation == 1 ? 1 : (1 << D);
      for (int corner = 0; corner < corners; ++corner) {
        float weight = 1.f, factors[D];
        int64_t offset = 0, stride = 1;
        bool valid = true;
        #pragma unroll
        for (int k = 0; k < D; ++k) {
          const int upper = (corner >> k) & 1;
          const int64_t index = low[k] + upper;
          valid &= index >= 0 && index < shape.in[k];
          offset += index * stride;
          stride *= shape.in[k];
          factors[k] = interpolation == 1 ? 1.f : (upper ? fraction[k] : 1.f - fraction[k]);
          weight *= factors[k];
        }
        if (!valid) continue;
        const int64_t address = io + c * shape.ni + offset;
        if (Backward) {
          if (gimage) atomicAdd(gimage + address, go * weight);
          if (interpolation == 0) {
            const float value = float(image[address]);
            #pragma unroll
            for (int k = 0; k < D; ++k) {
              float derivative = ((corner >> k) & 1) ? 1.f : -1.f;
              #pragma unroll
              for (int j = 0; j < D; ++j) if (j != k) derivative *= factors[j];
              gcoord[k] += go * value * derivative;
            }
          }
        } else {
          result += float(image[address]) * weight;
        }
      }
      if (!Backward) output[(n * shape.channels + c) * shape.no + pos] = scalar_t(result);
    }
    if (Backward) {
      #pragma unroll
      for (int k = 0; k < D; ++k) gcoord[k] *= multiplier[k];
      #pragma unroll
      for (int k = 0; k < D; ++k) {
        float value = a_pre ? 0.f : gcoord[k];
        if (a_pre) {
          #pragma unroll
          for (int j = 0; j < D; ++j) value += a_pre[j * D + k] * gcoord[j];
        }
        // Every component is accumulated in FP32 across image channels. With
        // an unshared grid, one thread owns the final component and can round
        // directly to BF16 without allocating a full FP32 gradient buffer.
        if (gu_bf16) gu_bf16[qo + k] = at::BFloat16(value);
        else if (shape.grid_batch == 1 && shape.batch > 1) atomicAdd(gu + qo + k, value);
        else gu[qo + k] = value;
        if (gaffine) {
          const int64_t ao = (shape.affine_batch == 1 ? 0 : n) * D * (D + 1) + k * (D + 1);
          #pragma unroll
          for (int j = 0; j < D; ++j) atomicAdd(gaffine + ao + j, gcoord[k] * identity[j]);
          atomicAdd(gaffine + ao + D, gcoord[k]);
        }
      }
    }
  }
}

Shape check_inputs(const torch::Tensor& image, const torch::Tensor& q, double amax,
                   const torch::Tensor& affine, const torch::Tensor& pre,
                   int64_t padding, int64_t interpolation) {
  TORCH_CHECK(image.is_cuda() && q.is_cuda(), "image and displacement must be CUDA tensors");
  TORCH_CHECK(image.device() == q.device(), "image and displacement must be on the same device");
  TORCH_CHECK(image.scalar_type() == at::kFloat || image.scalar_type() == at::kBFloat16,
              "image must be FP32 or BF16");
  TORCH_CHECK(q.scalar_type() == at::kChar || q.scalar_type() == at::kFloat || q.scalar_type() == at::kBFloat16,
              "displacement storage must be INT8, FP32, or BF16");
  TORCH_CHECK(image.is_contiguous() && q.is_contiguous(), "image and displacement must be contiguous");
  TORCH_CHECK(std::isfinite(amax) && amax > 0, "amax must be finite and positive");
  TORCH_CHECK(padding >= 0 && padding <= 2, "padding mode must be zeros, border, or reflection");
  TORCH_CHECK(interpolation == 0 || interpolation == 1, "interpolation must be linear or nearest");
  const int64_t dim = image.dim() - 2;
  TORCH_CHECK((dim == 2 || dim == 3) && q.dim() == dim + 2 && q.size(-1) == dim,
              "expected image [B,C,*spatial] and displacement [B,*spatial,dim] in 2D or 3D");
  Shape shape{};
  shape.batch = std::max(image.size(0), q.size(0));
  for (const auto& matrix : {affine, pre}) {
    if (matrix.numel()) {
      TORCH_CHECK(matrix.dim() == 3, "affine matrices must be batched");
      shape.batch = std::max(shape.batch, matrix.size(0));
    }
  }
  shape.channels = image.size(1);
  shape.image_batch = image.size(0);
  shape.grid_batch = q.size(0);
  TORCH_CHECK(shape.channels > 0 && shape.image_batch > 0 && shape.grid_batch > 0,
              "batch and channel dimensions must be nonempty");
  TORCH_CHECK((shape.image_batch == 1 || shape.image_batch == shape.batch) &&
              (shape.grid_batch == 1 || shape.grid_batch == shape.batch), "incompatible image/grid batches");
  shape.ni = shape.no = 1;
  for (int k = 0; k < dim; ++k) {
    shape.in[k] = image.size(dim + 1 - k);
    shape.out[k] = q.size(dim - k);
    TORCH_CHECK(shape.in[k] > 0 && shape.out[k] > 0, "spatial dimensions must be nonempty");
    shape.ni *= shape.in[k];
    shape.no *= shape.out[k];
  }
  for (int index = 0; index < 2; ++index) {
    const auto& matrix = index == 0 ? affine : pre;
    if (!matrix.numel()) continue;
    TORCH_CHECK(matrix.device() == image.device() && matrix.scalar_type() == at::kFloat && matrix.is_contiguous(),
                "affine matrices must be contiguous FP32 on the image device");
    TORCH_CHECK(matrix.size(1) == dim && matrix.size(2) == dim + (index == 0 ? 1 : 0), "invalid affine shape");
    TORCH_CHECK(matrix.size(0) == 1 || matrix.size(0) == shape.batch, "incompatible affine batch");
  }
  shape.affine_batch = affine.numel() ? affine.size(0) : 0;
  shape.pre_batch = pre.numel() ? pre.size(0) : 0;
  return shape;
}

template <bool Backward>
void launch(const torch::Tensor& image, const torch::Tensor& q, double amax,
            const torch::Tensor& affine, const torch::Tensor& pre,
            int64_t padding, int64_t interpolation, bool align, Shape shape,
            torch::Tensor& output, const torch::Tensor& gout,
            torch::Tensor& gimage, torch::Tensor& gu, torch::Tensor& gaffine) {
  const int blocks = int(std::min<int64_t>((shape.batch * shape.no + 255) / 256, 65535));
  const float* a = affine.numel() ? affine.data_ptr<float>() : nullptr;
  const float* ap = pre.numel() ? pre.data_ptr<float>() : nullptr;
  float* gi = gimage.numel() ? gimage.data_ptr<float>() : nullptr;
  float* gd = gu.numel() && gu.scalar_type() == at::kFloat ? gu.data_ptr<float>() : nullptr;
  at::BFloat16* gd_bf16 = gu.numel() && gu.scalar_type() == at::kBFloat16
      ? gu.data_ptr<at::BFloat16>() : nullptr;
  float* ga = gaffine.numel() ? gaffine.data_ptr<float>() : nullptr;
  const float scale = q.scalar_type() == at::kChar ? float(amax / 127.) : 1.f;
  AT_DISPATCH_FLOATING_TYPES_AND(at::ScalarType::BFloat16, image.scalar_type(), "int8_sample", [&] {
    using image_t = scalar_t;
    const image_t* go = Backward ? gout.data_ptr<image_t>() : nullptr;
    image_t* out = Backward ? nullptr : output.data_ptr<image_t>();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Char,
        q.scalar_type(), "int8_sample_field", [&] {
      using field_t = scalar_t;
      if (image.dim() == 4) {
        sample_kernel<2, image_t, field_t, Backward><<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            image.data_ptr<image_t>(), q.data_ptr<field_t>(), go, a, ap, out, gi, gd, gd_bf16, ga,
            shape, scale, int(padding), int(interpolation), align);
      } else {
        sample_kernel<3, image_t, field_t, Backward><<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            image.data_ptr<image_t>(), q.data_ptr<field_t>(), go, a, ap, out, gi, gd, gd_bf16, ga,
            shape, scale, int(padding), int(interpolation), align);
      }
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

torch::Tensor int8_sample_forward(torch::Tensor image, torch::Tensor q, double amax,
    torch::Tensor affine, torch::Tensor grid_affine, int64_t padding_mode,
    int64_t interpolation_mode, bool align_corners) {
  const auto shape = check_inputs(image, q, amax, affine, grid_affine, padding_mode, interpolation_mode);
  const c10::cuda::CUDAGuard guard(image.device());
  std::vector<int64_t> sizes{shape.batch, shape.channels};
  for (int k = image.dim() - 3; k >= 0; --k) sizes.push_back(shape.out[k]);
  auto output = torch::empty(sizes, image.options());
  auto empty = torch::empty({0}, image.options().dtype(at::kFloat));
  launch<false>(image, q, amax, affine, grid_affine, padding_mode, interpolation_mode,
                align_corners, shape, output, empty, empty, empty, empty);
  return output;
}

std::vector<torch::Tensor> int8_sample_backward(torch::Tensor grad_output,
    torch::Tensor image, torch::Tensor q, double amax, torch::Tensor affine,
    torch::Tensor grid_affine, int64_t padding_mode, int64_t interpolation_mode,
    bool align_corners, bool need_image_grad, bool need_affine_grad,
    bool bf16_gradient) {
  const auto shape = check_inputs(image, q, amax, affine, grid_affine, padding_mode, interpolation_mode);
  const c10::cuda::CUDAGuard guard(image.device());
  TORCH_CHECK(grad_output.device() == image.device() && grad_output.scalar_type() == image.scalar_type() &&
              grad_output.is_contiguous(), "grad_output must be contiguous with the image device/dtype");
  TORCH_CHECK(grad_output.dim() == image.dim() && grad_output.size(0) == shape.batch &&
              grad_output.size(1) == shape.channels, "invalid grad_output dimensions");
  for (int k = 0; k < image.dim() - 2; ++k)
    TORCH_CHECK(grad_output.size(image.dim() - 1 - k) == shape.out[k], "invalid grad_output spatial shape");
  auto options = image.options().dtype(at::kFloat);
  auto gi = need_image_grad ? torch::zeros(image.sizes(), options) : torch::empty({0}, options);
  const bool shared_grid = shape.grid_batch == 1 && shape.batch > 1;
  // Broadcast grids reduce across output batches with FP32 atomics before a
  // single BF16 conversion; per-atomic BF16 rounding would lose small terms.
  auto gu = shared_grid ? torch::zeros(q.sizes(), options)
                       : torch::empty(q.sizes(), options.dtype(bf16_gradient ? at::kBFloat16 : at::kFloat));
  auto ga = need_affine_grad && affine.numel() ? torch::zeros(affine.sizes(), options) : torch::empty({0}, options);
  auto empty = torch::empty({0}, options);
  launch<true>(image, q, amax, affine, grid_affine, padding_mode, interpolation_mode,
               align_corners, shape, empty, grad_output, gi, gu, ga);
  if (bf16_gradient && shared_grid) gu = gu.to(at::kBFloat16);
  return {gi, gu, ga};
}
