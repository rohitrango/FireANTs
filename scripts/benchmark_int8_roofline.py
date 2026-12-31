#!/usr/bin/env python3
"""CUDA-event composition microbenchmarks for retained save_memory_level=0.

No MRI data or privileged profiler access is needed. These event timings and
logical traffic models are not hardware-counter measurements of DRAM traffic,
and are not whole-registration runtime or optimization-peak memory results.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import torch
from torch.nn import functional as F

from fireants.interpolator import fireants_interpolator
from fireants.interpolator.quantized import _ops, compose
from fireants.registration.deformation.quantized import QuantizedDisplacement


def event_measure(operation, warmup, repeats):
    with torch.no_grad():
        for _ in range(warmup):
            result = operation()
            del result
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        samples = []
        for start, end in zip(starts, ends):
            start.record()
            result = operation()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
            del result
    return {"median_cuda_ms": statistics.median(samples),
            "min_cuda_ms": min(samples), "max_cuda_ms": max(samples),
            "samples_cuda_ms": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--copy-mib", type=int, default=256)
    parser.add_argument('--backend', choices=('standalone', 'fused'), default='standalone',
                        help='backend for the actual level-0 BF16 composition path')
    parser.add_argument("--profile-only", action="store_true",
                        help="launch INT8 and BF16 fused composition once each for an external profiler")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1 or args.copy_mib < 1:
        parser.error("warmup, repeats and copy size must be positive")
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fireants_interpolator.use_ffo = args.backend == 'fused'
    extension = _ops()  # Import/JIT before allocating and timing benchmark data.
    props = torch.cuda.get_device_properties(0)
    repository = Path(__import__("fireants").__file__).resolve().parents[1]
    source_names = ["fused_ops/src/QuantizedField.cu", "fireants/interpolator/quantized.py",
                    "fireants/interpolator/grid_sample.py", "fireants/registration/optimizers/adam.py",
                    "fireants/registration/optimizers/sgd.py"]
    git_head = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    clocks = {name: getattr(props, name, None)
              for name in ("clock_rate", "memory_clock_rate", "memory_bus_width", "multi_processor_count")}
    nominal_bandwidth = (2 * clocks["memory_clock_rate"] * 1000 * clocks["memory_bus_width"] / 8
                         if clocks["memory_clock_rate"] and clocks["memory_bus_width"] else None)
    nominal_fp32 = (clocks["multi_processor_count"] * 128 * 2 * clocks["clock_rate"] * 1000
                    if clocks["clock_rate"] else None)
    profiler = shutil.which("ncu")
    profiler_version = (subprocess.run([profiler, "--version"], capture_output=True, text=True).stdout.strip()
                        if profiler else None)

    shape = (1, 192, 224, 160, 3)
    voxels = math.prod(shape[:-1])
    components = math.prod(shape)
    with torch.no_grad():
        z = torch.linspace(-1, 1, shape[1], device="cuda")[:, None, None]
        y = torch.linspace(-1, 1, shape[2], device="cuda")[None, :, None]
        x = torch.linspace(-1, 1, shape[3], device="cuda")[None, None, :]
        field32 = torch.empty(shape, device="cuda")
        field32[0, ..., 0] = .01 * torch.sin(math.pi * x) + .001 * y
        field32[0, ..., 1] = .01 * torch.sin(math.pi * y) + .001 * z
        field32[0, ..., 2] = .01 * torch.sin(math.pi * z) + .001 * x
        bf16_field = field32.bfloat16()
        int8_field = QuantizedDisplacement(shape, "cuda", amax=.25, rounding="nearest",
                                           gradient_dtype=torch.bfloat16)
        int8_field.encode_(field32)
        update = torch.empty_like(field32)
        update[..., 0] = .0003
        update[..., 1] = -.0002
        update[..., 2] = .0001
        update_before = update.clone()
        affine = torch.eye(3, 4, device="cuda")[None]
        identity_grid = (None if fireants_interpolator.use_ffo else
                         F.affine_grid(affine, (1, 1, *shape[1:-1]), align_corners=True))
        if args.profile_only:
            torch.cuda.synchronize()
            int8_output = compose(int8_field, update)
            bf16_output = compose(bf16_field, update)
            torch.cuda.synchronize()
            print(json.dumps({"profile_only": True, "kernels": 2, "shape": list(shape),
                              "output_dtypes": [str(int8_output.dtype), str(bf16_output.dtype)]}))
            return
        copy_bytes = args.copy_mib * 2 ** 20
        copy_source = torch.full((copy_bytes,), 17, device="cuda", dtype=torch.uint8)
        copy_destination = torch.empty_like(copy_source)
        del x, y, z
    torch.cuda.synchronize()

    composer_name = ('actual_level0_bf16_fused_backend' if fireants_interpolator.use_ffo else
                     'actual_level0_bf16_fallback')
    operations = {
        "uint8_copy": lambda: copy_destination.copy_(copy_source),
        "fused_int8_field_fp32_update": lambda: compose(int8_field, update),
        "fused_bf16_field_fp32_update": lambda: compose(bf16_field, update),
        # Exact level-0 floating fallback structure: promote stored field,
        # materialize grid+update in warp_composer, then add update functionally.
        composer_name: lambda: update + fireants_interpolator.warp_composer(
            bf16_field.float(), affine=affine, v=update, grid=identity_grid, align_corners=True),
    }
    measurements = {name: event_measure(operation, args.warmup, args.repeats)
                    for name, operation in operations.items()}
    copy_traffic = 2 * copy_bytes  # Logical read plus logical write.
    measured_bandwidth = copy_traffic / (measurements["uint8_copy"]["median_cuda_ms"] / 1000)
    measurements["uint8_copy"].update(
        logical_read_plus_write_bytes=copy_traffic,
        logical_stream_bandwidth_GBps=measured_bandwidth / 1e9,
        logical_stream_bandwidth_min_time_GBps=copy_traffic / (
            measurements["uint8_copy"]["min_cuda_ms"] / 1000) / 1e9)
    # A lower compulsory-stream model assumes each stored field element is read
    # once. The no-reuse neighbor model counts eight trilinear field neighbors.
    # Neither is a measurement of actual DRAM/cacheline traffic.
    for name, field_bytes in (("fused_int8_field_fp32_update", 1),
                               ("fused_bf16_field_fp32_update", 2)):
        result = measurements[name]
        compulsory = components * (field_bytes + 4 + 4)
        neighbor = components * (8 * field_bytes + 4 + 4)
        result.update(logical_compulsory_bytes=compulsory,
                      logical_eight_neighbor_bytes=neighbor,
                      logical_compulsory_bandwidth_GBps=compulsory / (result["median_cuda_ms"] / 1000) / 1e9,
                      logical_eight_neighbor_bandwidth_GBps=neighbor / (result["median_cuda_ms"] / 1000) / 1e9,
                      compulsory_memory_lower_bound_ms=1000 * compulsory / measured_bandwidth,
                      eight_neighbor_memory_bound_ms=1000 * neighbor / measured_bandwidth)
    with torch.no_grad():
        assert torch.equal(update, update_before), "timed operations mutated the update"
        assert torch.equal(copy_source, copy_destination), "copy benchmark failed"
        int8_output = operations["fused_int8_field_fp32_update"]()
        bf16_output = operations["fused_bf16_field_fp32_update"]()
        fallback_output = operations[composer_name]()
        correctness = {
            "update_unchanged": True,
            "same_format_fused_vs_fallback_max_abs": (bf16_output - fallback_output).abs().max().item(),
            "int8_vs_bf16_max_abs": (int8_output - bf16_output).abs().max().item(),
        }
    result = {
        "created_unix_seconds": time.time(), "git_head": git_head,
        "source_sha256": {name: hashlib.sha256((repository / name).read_bytes()).hexdigest()
                          for name in source_names},
        "gpu_name": props.name, "gpu_uuid": str(props.uuid), "gpu_total_memory_bytes": props.total_memory,
        "device_properties": clocks, "nominal_memory_bandwidth_GBps": nominal_bandwidth / 1e9 if nominal_bandwidth else None,
        "nominal_fp32_TFLOPps": nominal_fp32 / 1e12 if nominal_fp32 else None,
        "nominal_fp32_assumption": "128 FP32 lanes/SM, 2 FLOPs/FMA, reported maximum SM clock; not measured sustained throughput",
        "memory_bandwidth_formula": "2 DDR transfers * reported memory_clock_rate_kHz * 1000 * memory_bus_width_bits / 8",
        "torch_version": torch.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "original_fused_ops_enabled": fireants_interpolator.use_ffo,
        "quantized_extension_path": getattr(extension, "__file__", None),
        "ncu_path": profiler, "ncu_version": profiler_version,
        "hardware_counters_collected": False,
        "shape": list(shape), "native_voxels_N": voxels, "displacement_components": components,
        "displacement_amax": .25, "warmup": args.warmup, "repeats": args.repeats,
        "measurements": measurements, "correctness": correctness,
        "caveats": [
            "CUDA-event microbenchmarks of selected composition operations, not whole optimization.",
            "Setup/JIT/input creation/evaluation are outside timing; no optimization-peak memory claim is made.",
            "Logical stream bandwidth and analytical byte bounds do not measure physical DRAM or cache traffic.",
            "FP32 throughput is a nominal hardware estimate, not sustained instruction throughput.",
            "Fused INT8/BF16 compares storage format; the actual BF16 level-0 fallback also changes execution structure.",
            "Constant small updates and smooth synthetic fields model a mostly interior, spatially local composition.",
            "The profiler executable was queried for its version only; no profiling or privileged access was attempted.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "native_voxels_N": voxels,
                      "nominal_memory_bandwidth_GBps": result["nominal_memory_bandwidth_GBps"],
                      "nominal_fp32_TFLOPps": result["nominal_fp32_TFLOPps"],
                      "measurements": measurements}, indent=2))


if __name__ == "__main__":
    main()
