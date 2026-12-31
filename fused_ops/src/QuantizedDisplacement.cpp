// Copyright (c) 2026 Rohit Jena. All rights reserved.
// Distributed under the FireANTs License version 1.0; see LICENSE.
#include <torch/extension.h>

torch::Tensor int8_sample_forward(torch::Tensor, torch::Tensor, double,
                                  torch::Tensor, torch::Tensor, int64_t, int64_t, bool);
std::vector<torch::Tensor> int8_sample_backward(
    torch::Tensor, torch::Tensor, torch::Tensor, double, torch::Tensor,
    torch::Tensor, int64_t, int64_t, bool, bool, bool, bool = false);
torch::Tensor int8_compose_forward(torch::Tensor, torch::Tensor, double, bool);
std::vector<torch::Tensor> int8_compose_backward(
    torch::Tensor, torch::Tensor, torch::Tensor, double, bool);
torch::Tensor int8_quantize(torch::Tensor, double, bool, int64_t, int64_t);
torch::Tensor int8_dequantize(torch::Tensor, double);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  m.def("sample_forward", &int8_sample_forward,
        py::arg("image"), py::arg("q"), py::arg("amax"), py::arg("affine"),
        py::arg("grid_affine"), py::arg("padding_mode") = 0,
        py::arg("interpolation_mode") = 0, py::arg("align_corners") = true);
  m.def("sample_backward", &int8_sample_backward,
        py::arg("grad_output"), py::arg("image"), py::arg("q"), py::arg("amax"),
        py::arg("affine"), py::arg("grid_affine"), py::arg("padding_mode") = 0,
        py::arg("interpolation_mode") = 0, py::arg("align_corners") = true,
        py::arg("need_image_grad") = true, py::arg("need_affine_grad") = true,
        py::arg("bf16_gradient") = false);
  m.def("compose_forward", &int8_compose_forward,
        py::arg("q"), py::arg("update"), py::arg("amax"), py::arg("align_corners") = true);
  m.def("compose_backward", &int8_compose_backward,
        py::arg("grad_output"), py::arg("q"), py::arg("update"),
        py::arg("amax"), py::arg("align_corners") = true);
  m.def("quantize", &int8_quantize, py::arg("field"), py::arg("amax"),
        py::arg("stochastic") = false, py::arg("seed") = 0, py::arg("step") = 0);
  m.def("dequantize", &int8_dequantize, py::arg("q"), py::arg("amax"));
}
