// Copyright (c) 2026 Rohit Jena. All rights reserved.
// Distributed under the FireANTs License version 1.0; see LICENSE.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/GridSampler.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
constexpr int kThreads = 256;

float checked_scale(double amax) {
  const float scale = static_cast<float>(amax / 127.0);
  TORCH_CHECK(std::isfinite(amax) && amax > 0 && std::isfinite(scale) && scale > 0,
              "amax must be finite, positive and representable as an FP32 scale");
  return scale;
}

void check_field(const torch::Tensor& field, at::ScalarType dtype) {
  TORCH_CHECK(field.is_cuda() && field.is_contiguous(), "field must be contiguous CUDA");
  TORCH_CHECK(field.scalar_type() == dtype, "unexpected field dtype");
  TORCH_CHECK((field.dim() == 4 && field.size(-1) == 2) ||
              (field.dim() == 5 && field.size(-1) == 3),
              "field must have shape [B,H,W,2] or [B,D,H,W,3]");
  for (int d = 0; d < field.dim(); ++d)
    TORCH_CHECK(field.size(d) > 0, "field dimensions must be nonempty");
}

__device__ inline uint64_t mix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

template<typename input_t>
__global__ void quantize_kernel(const input_t* input, int8_t* output, int64_t count,
                                float scale, bool stochastic,
                                uint64_t seed, uint64_t step) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    // Clamp before rounding so out-of-range fields cannot overflow an integer.
    float value = fminf(127.f, fmaxf(-127.f, static_cast<float>(input[i]) / scale));
    float rounded;
    if (stochastic) {
      const uint64_t bits = mix64(static_cast<uint64_t>(i) ^ mix64(seed) ^
                                  mix64(step + 0x9e3779b97f4a7c15ULL));
      const float uniform = static_cast<float>(bits >> 40) * (1.f / 16777216.f);
      const float lower = floorf(value);
      rounded = lower + (uniform < value - lower ? 1.f : 0.f);
    } else {
      rounded = nearbyintf(value);
    }
    output[i] = static_cast<int8_t>(rounded);
  }
}

template<int Dim, bool Backward, typename field_t, typename update_t>
__global__ void compose_kernel(
    const field_t* q, const update_t* update, const float* grad_output,
    update_t* output, float* grad_u, float* grad_update,
    int64_t count, int64_t depth, int64_t height, int64_t width,
    float scale, bool align_corners) {
  using at::native::detail::GridSamplerPadding;
  const int64_t spatial_count = depth * height * width;
  const int64_t sizes[3] = {width, height, depth};
  for (int64_t index = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       index < count; index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / spatial_count;
    const int64_t spatial = index % spatial_count;
    const int64_t location[3] = {spatial % width, (spatial / width) % height,
                                spatial / (width * height)};
    const int64_t offset = index * Dim;
    float coord[Dim], fraction[Dim], unnormalize[Dim];
    int64_t lower[Dim];
    for (int axis = 0; axis < Dim; ++axis) {
      const float identity = align_corners
          ? (sizes[axis] > 1 ? 2.f * location[axis] / (sizes[axis] - 1) - 1.f : 0.f)
          : (2.f * location[axis] + 1.f) / sizes[axis] - 1.f;
      coord[axis] = at::native::grid_sampler_compute_source_index(
          identity + static_cast<float>(update[offset + axis]), static_cast<int>(sizes[axis]),
          GridSamplerPadding::Zeros, align_corners);
      lower[axis] = static_cast<int64_t>(floorf(coord[axis]));
      fraction[axis] = coord[axis] - lower[axis];
      unnormalize[axis] = align_corners ? (sizes[axis] - 1) * .5f : sizes[axis] * .5f;
    }
    float sampled[Dim] = {};
    float coord_gradient[Dim] = {};
    for (int corner = 0; corner < (1 << Dim); ++corner) {
      int64_t neighbor[3] = {0, 0, 0};
      float factors[Dim], weight = 1.f;
      bool valid = true;
      for (int axis = 0; axis < Dim; ++axis) {
        const bool upper = (corner >> axis) & 1;
        neighbor[axis] = lower[axis] + upper;
        valid &= neighbor[axis] >= 0 && neighbor[axis] < sizes[axis];
        factors[axis] = upper ? fraction[axis] : 1.f - fraction[axis];
        weight *= factors[axis];
      }
      if (!valid) continue;
      const int64_t neighbor_offset = Dim *
          (batch * spatial_count + neighbor[0] + width * (neighbor[1] + height * neighbor[2]));
      for (int component = 0; component < Dim; ++component) {
        const float value = static_cast<float>(q[neighbor_offset + component]) * scale;
        if constexpr (!Backward) {
          sampled[component] += value * weight;
        } else {
          const float go = grad_output[offset + component];
          atomicAdd(grad_u + neighbor_offset + component, go * weight);
          for (int axis = 0; axis < Dim; ++axis) {
            float derivative = ((corner >> axis) & 1) ? 1.f : -1.f;
            for (int other = 0; other < Dim; ++other)
              if (other != axis) derivative *= factors[other];
            coord_gradient[axis] += go * value * derivative;
          }
        }
      }
    }
    for (int axis = 0; axis < Dim; ++axis) {
      if constexpr (Backward)
        grad_update[offset + axis] = grad_output[offset + axis] +
                                    coord_gradient[axis] * unnormalize[axis];
      else
        output[offset + axis] = static_cast<update_t>(static_cast<float>(update[offset + axis]) + sampled[axis]);
    }
  }
}

void check_composition(const torch::Tensor& q, const torch::Tensor& update) {
  TORCH_CHECK(q.scalar_type() == at::kChar || q.scalar_type() == at::kBFloat16 ||
              q.scalar_type() == at::kFloat, "field dtype must be INT8, BF16 or FP32");
  TORCH_CHECK(update.scalar_type() == at::kBFloat16 || update.scalar_type() == at::kFloat,
              "update dtype must be BF16 or FP32");
  check_field(q, q.scalar_type());
  check_field(update, update.scalar_type());
  TORCH_CHECK(q.device() == update.device(), "q and update must be on the same CUDA device");
  TORCH_CHECK(q.sizes() == update.sizes(), "q and update must have identical shapes");
}

int blocks_for(int64_t count) {
  return static_cast<int>(std::min<int64_t>((count + kThreads - 1) / kThreads, 65535));
}

template<bool Backward, typename field_t, typename update_t>
void launch_composition(const torch::Tensor& field, const torch::Tensor& update,
                        const torch::Tensor& grad_output, torch::Tensor& output,
                        torch::Tensor& grad_u, torch::Tensor& grad_update,
                        float scale, bool align_corners) {
  const int dim = field.size(-1);
  const int64_t width = field.size(-2), height = field.size(-3);
  const int64_t depth = dim == 3 ? field.size(-4) : 1;
  const int64_t count = field.numel() / dim;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const float* go = Backward ? grad_output.data_ptr<float>() : nullptr;
  update_t* out = Backward ? nullptr : output.data_ptr<update_t>();
  float* gu = Backward ? grad_u.data_ptr<float>() : nullptr;
  float* gv = Backward ? grad_update.data_ptr<float>() : nullptr;
  if (dim == 3)
    compose_kernel<3, Backward, field_t, update_t><<<blocks_for(count), kThreads, 0, stream>>>(
        field.data_ptr<field_t>(), update.data_ptr<update_t>(), go, out, gu, gv,
        count, depth, height, width, scale, align_corners);
  else
    compose_kernel<2, Backward, field_t, update_t><<<blocks_for(count), kThreads, 0, stream>>>(
        field.data_ptr<field_t>(), update.data_ptr<update_t>(), go, out, gu, gv,
        count, depth, height, width, scale, align_corners);
}

template<bool Backward>
void dispatch_composition(const torch::Tensor& field, const torch::Tensor& update,
                          const torch::Tensor& grad_output, torch::Tensor& output,
                          torch::Tensor& grad_u, torch::Tensor& grad_update,
                          float scale, bool align_corners) {
  auto launch = [&](auto field_tag, auto update_tag) {
    launch_composition<Backward, decltype(field_tag), decltype(update_tag)>(
        field, update, grad_output, output, grad_u, grad_update, scale, align_corners);
  };
  if (update.scalar_type() == at::kBFloat16) {
    if (field.scalar_type() == at::kChar) launch(int8_t{}, at::BFloat16{});
    else if (field.scalar_type() == at::kBFloat16) launch(at::BFloat16{}, at::BFloat16{});
    else launch(float{}, at::BFloat16{});
  } else {
    if (field.scalar_type() == at::kChar) launch(int8_t{}, float{});
    else if (field.scalar_type() == at::kBFloat16) launch(at::BFloat16{}, float{});
    else launch(float{}, float{});
  }
}
} // namespace

torch::Tensor int8_quantize(torch::Tensor field, double amax, bool stochastic,
                            int64_t seed, int64_t step) {
  const float scale = checked_scale(amax);
  TORCH_CHECK(field.scalar_type() == at::kFloat || field.scalar_type() == at::kBFloat16,
              "quantize input dtype must be BF16 or FP32");
  check_field(field, field.scalar_type());
  const c10::cuda::CUDAGuard guard(field.device());
  auto output = torch::empty_like(field, field.options().dtype(at::kChar));
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (field.scalar_type() == at::kBFloat16)
    quantize_kernel<at::BFloat16><<<blocks_for(field.numel()), kThreads, 0, stream>>>(
        field.data_ptr<at::BFloat16>(), output.data_ptr<int8_t>(), field.numel(), scale,
        stochastic, static_cast<uint64_t>(seed), static_cast<uint64_t>(step));
  else
    quantize_kernel<float><<<blocks_for(field.numel()), kThreads, 0, stream>>>(
        field.data_ptr<float>(), output.data_ptr<int8_t>(), field.numel(), scale,
        stochastic, static_cast<uint64_t>(seed), static_cast<uint64_t>(step));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor int8_dequantize(torch::Tensor q, double amax) {
  const float scale = checked_scale(amax);
  check_field(q, at::kChar);
  const c10::cuda::CUDAGuard guard(q.device());
  return q.to(at::kFloat) * scale;
}

torch::Tensor int8_compose_forward(torch::Tensor q, torch::Tensor update,
                                   double amax, bool align_corners) {
  const float scale = q.scalar_type() == at::kChar ? checked_scale(amax) : 1.f;
  check_composition(q, update);
  const c10::cuda::CUDAGuard guard(q.device());
  auto output = torch::empty_like(update);
  torch::Tensor empty;
  dispatch_composition<false>(q, update, empty, output, empty, empty, scale, align_corners);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

std::vector<torch::Tensor> int8_compose_backward(
    torch::Tensor grad_output, torch::Tensor q, torch::Tensor update,
    double amax, bool align_corners) {
  const float scale = q.scalar_type() == at::kChar ? checked_scale(amax) : 1.f;
  check_composition(q, update);
  TORCH_CHECK(grad_output.is_cuda() && grad_output.device() == q.device() &&
              grad_output.scalar_type() == at::kFloat && grad_output.is_contiguous() &&
              grad_output.sizes() == update.sizes(),
              "grad_output must be contiguous FP32 on the field device with matching shape");
  const c10::cuda::CUDAGuard guard(q.device());
  auto grad_u = torch::zeros_like(update, update.options().dtype(at::kFloat));
  auto grad_update = torch::empty_like(update, update.options().dtype(at::kFloat));
  torch::Tensor empty;
  dispatch_composition<true>(q, update, grad_output, empty, grad_u, grad_update, scale, align_corners);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {grad_u, grad_update};
}
