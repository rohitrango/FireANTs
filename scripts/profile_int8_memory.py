#!/usr/bin/env python3
"""Attribute optimization-only peaks to resident buffers and remaining workspaces.

Profiles one OASIS pair with the same settings as benchmark_int8_oasis.py.
Resident field, identity grid and optimizer moments coexist throughout a native
forward/backward/step phase. Gradients are reported separately because their
lifetimes need not overlap the global peak. Remaining allocations are measured
as the residual, rather than adding noncoincident temporary maxima.
"""
import argparse
import gc
import json
from pathlib import Path
import weakref

import torch
import SimpleITK as sitk

from scripts.benchmark_int8_oasis import CONFIGS, FloatLNCC, load_pair, warmup
from fireants.registration.greedy import GreedyRegistration
from fireants.interpolator import fireants_interpolator


def storage_bytes(tensors):
    storages = {}
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def profile(config, args, images, arrays):
    gc.collect()
    torch.manual_seed(args.seed)
    loss = FloatLNCC(7)
    options = {"scaledown": True, "compose_n": 1,
               "update_dtype": getattr(torch, args.optimizer_update_dtype)}
    if config["optimizer"] == "Adam":
        options.update(beta1=0.1, beta2=0.99, state_dtype=getattr(torch, args.adam_state_dtype))
    registration = GreedyRegistration(
        [4, 2, 1], [200, 100, 50], images["fixed"], images["moving"],
        loss_type="custom", custom_loss=loss, optimizer=config["optimizer"],
        optimizer_lr=0.25, optimizer_params=options, dtype=torch.float32,
        displacement_dtype=getattr(torch, config["displacement_dtype"]),
        displacement_amax=config["amax"] or 0.5,
        displacement_rounding="stochastic", displacement_seed=args.seed,
        displacement_grad_dtype=(getattr(torch, config["gradient_dtype"])
                                 if config["displacement_dtype"] == "int8" else None),
        smooth_grad_sigma=1.0, smooth_warp_sigma=0.25,
        progress_bar=False, max_tolerance_iters=201,
    )
    optimizer = registration.warp.optimizer
    input_bytes = storage_bytes([*arrays.values(), images["fixed"](), images["moving"]()])
    best = {"peak_bytes": 0}
    backward_buffers = {}
    previous_fields = []

    def resident():
        field = registration.warp.warp
        values = field if isinstance(field, torch.Tensor) else field.values
        return {
            "benchmark_inputs_bytes": input_bytes,
            "field_bytes": storage_bytes([values]),
            "identity_grid_bytes": storage_bytes([optimizer.grid]),
            "optimizer_moments_or_momentum_bytes": storage_bytes([
                getattr(optimizer, name, None) for name in ("exp_avg", "exp_avg_sq", "velocity")]),
            "previous_scale_field_and_gradient_bytes": storage_bytes([
                tensor for reference in previous_fields if reference() is not None
                for tensor in (reference(), reference().grad if isinstance(reference(), torch.nn.Parameter) else None)
                if tensor is not values]),
        }

    def observe(phase):
        peak = torch.cuda.max_memory_allocated()
        if peak > best["peak_bytes"]:
            buffers = resident()
            best.clear()
            best.update(peak_bytes=peak, phase=phase,
                        shape=list(registration.warp.warp.shape), resident=buffers,
                        scale_iteration=loss.scale_stats[-1]["iterations"],
                        gradients_and_other_workspaces_bytes=peak-sum(buffers.values()))

    original_forward = loss.forward
    original_backward = torch.Tensor.backward
    original_step = registration.warp.step
    original_resize = registration.warp.set_size

    def forward(*positional, **keyword):
        observe("sampling_or_scale_setup")
        output = original_forward(*positional, **keyword)
        observe("loss_forward")
        return output

    def backward(tensor, *positional, **keyword):
        output = original_backward(tensor, *positional, **keyword)
        observe("backward")
        if tuple(registration.warp.warp.shape[1:-1]) == tuple(arrays["fixed"].shape[2:]):
            backward_buffers.update(resident())
            backward_buffers["retained_gradient_bytes"] = storage_bytes([registration.warp.warp.grad])
        return output

    def step(*positional, **keyword):
        output = original_step(*positional, **keyword)
        observe("optimizer_and_warp_smoothing")
        return output

    def resize(size):
        field = registration.warp.warp
        values = field if isinstance(field, torch.Tensor) else field.values
        if tuple(values.shape[1:-1]) != tuple(size):
            previous_fields.append(weakref.ref(values))
        return original_resize(size)

    loss.forward = forward
    registration.warp.step = step
    registration.warp.set_size = resize
    torch.Tensor.backward = backward
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        registration.optimize()
        torch.cuda.synchronize()
        observe("end")
    finally:
        torch.Tensor.backward = original_backward
    if best["shape"][1:-1] != list(arrays["fixed"].shape[2:]):
        raise RuntimeError("Peak occurred below native resolution; resident decomposition needs a finer trace")
    if best["phase"] == "sampling_or_scale_setup":
        raise RuntimeError("Peak overlaps scale resizing; resident decomposition needs a finer trace")
    return {"config": config["name"], "peak": best, "after_native_backward": backward_buffers,
            "scale_results": loss.summaries()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--adam-state-dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--optimizer-update-dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(args.device)
    manifest = json.loads((args.dataset / "OASIS_dataset.json").read_text())
    images, arrays, _, _ = load_pair(args.dataset, manifest["registration_val"][0], torch.bfloat16, args.device)
    warmup(args.device, torch.bfloat16)
    report = {"pair": manifest["registration_val"][0], "image_dtype": "bfloat16",
              "adam_state_dtype": args.adam_state_dtype,
              "optimizer_update_dtype": args.optimizer_update_dtype,
              "original_fused_ops_enabled": fireants_interpolator.use_ffo,
              "window": "optimize only; no evaluation", "results": []}
    for config in CONFIGS:
        if config["amax"] == 0.5:
            continue
        gradient_dtypes = (("float32", "bfloat16")
                           if config["displacement_dtype"] == "int8" and args.optimizer_update_dtype != "bfloat16"
                           else ("bfloat16",))
        for gradient_dtype in gradient_dtypes:
            selected = dict(config, gradient_dtype=gradient_dtype)
            if config["displacement_dtype"] == "int8":
                selected["name"] += "-grad-" + gradient_dtype
            result = profile(selected, args, images, arrays)
            result["gradient_dtype"] = gradient_dtype
            report["results"].append(result)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(result), flush=True)
    gc.collect()


if __name__ == "__main__":
    main()
