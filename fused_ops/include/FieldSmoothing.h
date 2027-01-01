// Copyright (c) 2026 Rohit Jena. All rights reserved.
// Distributed under the FireANTs License version 1.0; see LICENSE.
#pragma once
#include <torch/extension.h>

bool field_smoothing_supported(torch::Tensor input, std::vector<torch::Tensor> kernels);
void smooth_field_cuda(torch::Tensor input, std::vector<torch::Tensor> kernels,
                       torch::Tensor output, bool transpose);
