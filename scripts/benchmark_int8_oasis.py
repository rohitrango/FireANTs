#!/usr/bin/env python3
"""Resumable INT8/BF16/FP32 memory-level comparison on OASIS registration_val.

Uses an existing authorized Learn2Reg/OASIS dataset; its data use agreement and
citation requirements remain applicable. Labels are used only after registration.
Each shard writes its own JSONL, summary, and failure log on node-local storage.
"""

import argparse
from collections import defaultdict
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
import traceback

import numpy as np
import SimpleITK as sitk
import torch
from torch import nn
from torch.nn import functional as F

from fireants.io.image import Image, BatchedImages
from fireants.losses.cc import LocalNormalizedCrossCorrelationLoss
from fireants.registration.greedy import GreedyRegistration


CONFIGS = [
    {"name": f"{optimizer.lower()}-level{level}-{suffix}", "optimizer": optimizer,
     "save_memory_level": level, "displacement_dtype": dtype, "amax": amax}
    for optimizer in ("SGD", "Adam")
    for level in (0, 1)
    for suffix, dtype, amax in (
        ("bf16", "bfloat16", None),
        ("fp32", "float32", None),
        ("int8-025", "int8", 0.25),
    )
]


class FloatLNCC(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.loss = LocalNormalizedCrossCorrelationLoss(
            spatial_dims=3, kernel_size=kernel_size, kernel_type="rectangular", reduction="mean",
        )
        self.scale_stats = []

    def set_scales(self, scales):
        self.loss.set_scales(scales)

    def set_iterations(self, iterations):
        self.loss.set_iterations(iterations)

    def set_current_scale_and_iterations(self, scale, iterations):
        self.loss.set_current_scale_and_iterations(scale, iterations)
        self.scale_stats.append({"scale": scale, "requested_iterations": iterations, "iterations": 0})

    def get_image_padding(self):
        return self.loss.get_image_padding()

    def forward(self, prediction, target):
        loss = self.loss(prediction.float(), target.float())
        if self.scale_stats:
            state = self.scale_stats[-1]
            state["iterations"] += 1
            state.setdefault("first_loss", loss.detach())
            state["last_loss"] = loss.detach()
        return loss

    def summaries(self):
        return [{key: value.item() if isinstance(value, torch.Tensor) else value
                 for key, value in state.items()} for state in self.scale_stats]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dice_scores(fixed, moving):
    fixed = fixed.to(torch.int64)
    moving = moving.to(torch.int64)
    counts = torch.bincount((fixed * 36 + moving).flatten(), minlength=36 * 36).reshape(36, 36)
    denominator = counts.sum(0) + counts.sum(1)
    if not torch.all(denominator[1:] > 0):
        raise ValueError("foreground labels 1..35 must be present for macro Dice")
    values = (2.0 * counts.diag()[1:] / denominator[1:]).cpu().tolist()
    return {"macro_dice": statistics.mean(values), "per_label_dice": values}


def jacobian_metrics(displacement, affine, foreground):
    # Components are x/y/z; tensor spatial axes are z/y/x. Differentiate in
    # normalized coordinates and include the affine part of the full mapping.
    shape = displacement.shape[1:-1]
    rows = []
    for component in range(3):
        dz, dy, dx = torch.gradient(
            displacement[..., component],
            spacing=tuple(2.0 / (length - 1) for length in shape), dim=(1, 2, 3),
        )
        rows.append([derivative + affine[0, component, axis]
                     for axis, derivative in enumerate((dx, dy, dz))])
    a, b, c = rows[0]
    d, e, f = rows[1]
    g, h, i = rows[2]
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    interior = (slice(None), slice(2, -2), slice(2, -2), slice(2, -2))
    result = {}
    values = determinant[interior]
    masks = {"interior": torch.ones_like(values, dtype=torch.bool),
             "foreground": foreground[interior]}
    for name, mask in masks.items():
        selected = values[mask]
        if selected.numel() == 0:
            raise ValueError(f"empty Jacobian evaluation mask: {name}")
        result[f"jacobian_min_{name}"] = selected.min().item()
        result[f"jacobian_negative_fraction_{name}"] = (selected < 0).float().mean().item()
        result[f"jacobian_nonpositive_fraction_{name}"] = (selected <= 0).float().mean().item()
    return result


def load_pair(root, pair, image_dtype, device):
    paths = {name: root / pair[name] for name in ("fixed", "moving")}
    paths.update({name + "_label": root / "labelsTr" / paths[name].name
                  for name in ("fixed", "moving")})
    itk = {name: sitk.ReadImage(str(path)) for name, path in paths.items()}
    images = {name: BatchedImages([Image(itk[name], dtype=image_dtype, device=device)])
              for name in ("fixed", "moving")}
    arrays = {name: torch.as_tensor(
        sitk.GetArrayFromImage(value).astype(np.float32, copy=False), device=device,
    )[None, None] for name, value in itk.items()}
    if arrays["fixed"].shape != arrays["moving"].shape:
        raise ValueError("native fixed and moving shapes differ")
    for name in ("fixed_label", "moving_label"):
        labels = arrays[name]
        if labels.shape != arrays["fixed"].shape:
            raise ValueError(f"label shape differs for {name}")
        if not torch.equal(torch.unique(labels).long(), torch.arange(36, device=device)):
            raise ValueError(f"expected label IDs 0..35 in {name}")
    initial = dice_scores(arrays["fixed_label"], arrays["moving_label"])
    return images, arrays, initial, {name: str(path) for name, path in paths.items()}


def warmup(device, image_dtype):
    # JIT and first sampler/composer launches must precede every timed run.
    from fireants.interpolator.quantized import _ops
    extension = _ops()
    shape = (1, 32, 32, 32, 3)
    field = torch.zeros(shape, device=device)
    q = extension.quantize(field, 0.25, False, 17, 0)
    image = torch.rand((1, 1, *shape[1:-1]), device=device, dtype=image_dtype)
    affine = torch.eye(3, 4, device=device)[None]
    empty = torch.empty(0, device=device)
    for stored_field in (q, field.bfloat16(), field):
        output = extension.sample_forward(image, stored_field, 0.25, affine, empty, 0, 0, True)
        extension.sample_backward(torch.ones_like(output), image, stored_field,
                                  0.25, affine, empty, 0, 0, True, False, False)
    extension.compose_forward(q, field, 0.25, True)
    extension.compose_backward(torch.ones_like(field), q, field, 0.25, True)
    prediction = image.float().requires_grad_()
    FloatLNCC()(prediction, image.float()).backward()
    torch.cuda.synchronize(device)


def run_configuration(images, arrays, initial, config, pair_index, args):
    gc.collect()
    torch.manual_seed(args.seed)
    loss = FloatLNCC(args.cc_kernel_size)
    options = {"scaledown": True, "compose_n": 1}
    if args.optimizer_update_dtype is not None:
        options["update_dtype"] = getattr(torch, args.optimizer_update_dtype)
    if config["optimizer"] == "Adam":
        options.update(beta1=0.1, beta2=0.99)
        if args.adam_state_dtype is not None:
            options["state_dtype"] = getattr(torch, args.adam_state_dtype)
    baseline_memory = torch.cuda.memory_allocated()
    registration = GreedyRegistration(
        args.scales, args.iterations, images["fixed"], images["moving"],
        loss_type="custom", custom_loss=loss, optimizer=config["optimizer"],
        optimizer_lr=args.lr, optimizer_params=options,
        dtype=torch.float32, displacement_dtype=getattr(torch, config["displacement_dtype"]),
        displacement_amax=config["amax"] if config["amax"] is not None else 0.25,
        save_memory_level=config["save_memory_level"],
        displacement_rounding="stochastic", displacement_seed=args.seed,
        displacement_grad_dtype=(getattr(torch, args.displacement_grad_dtype)
                                 if config["displacement_dtype"] == "int8" and args.displacement_grad_dtype else None),
        smooth_grad_sigma=args.smooth_grad_sigma, smooth_warp_sigma=args.smooth_warp_sigma,
        progress_bar=False, blur=True,
        # Run the complete predeclared schedule for an equal iteration budget.
        max_tolerance_iters=max(args.iterations) + 1,
    )
    torch.cuda.synchronize(args.device)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    registration.optimize()
    torch.cuda.synchronize(args.device)
    seconds = time.perf_counter() - start
    peak_memory = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    with torch.no_grad():
        params = registration.get_warp_parameters(images["fixed"], images["moving"])
        displacement = params["grid"].detach().float()
        affine = params["affine"].detach().float()
        grid = F.affine_grid(affine, arrays["fixed"].shape, align_corners=True) + displacement
        moved_labels = F.grid_sample(arrays["moving_label"], grid, mode="nearest",
                                     padding_mode="zeros", align_corners=True)
        scores = dice_scores(arrays["fixed_label"], moved_labels)
        # The learned field already has the native image's spatial resolution.
        # Reconstruct it as BF16 before measuring conversion effects; keep
        # coordinates and finite-difference Jacobian arithmetic in FP32.
        reconstructed = displacement.to(torch.bfloat16).float()
        reconstruction_grid = F.affine_grid(affine, arrays["fixed"].shape, align_corners=True) + reconstructed
        reconstructed_labels = F.grid_sample(arrays["moving_label"], reconstruction_grid, mode="nearest",
                                             padding_mode="zeros", align_corners=True)
        reconstructed_scores = dice_scores(arrays["fixed_label"], reconstructed_labels)
        moved = F.grid_sample(arrays["moving"], grid, mode="bilinear",
                              padding_mode="zeros", align_corners=True)
        foreground = arrays["fixed_label"][:, 0] > 0
        result = {
            "pair_index": pair_index, "config": config["name"],
            "initial_macro_dice": initial["macro_dice"],
            "initial_per_label_dice": initial["per_label_dice"],
            **scores,
            "displacement_field_macro_dice": scores["macro_dice"],
            "bf16_reconstructed_macro_dice": reconstructed_scores["macro_dice"],
            "bf16_reconstructed_per_label_dice": reconstructed_scores["per_label_dice"],
            "bf16_reconstruction_spatial_size": list(reconstructed.shape[1:-1]),
            "bf16_reconstruction_spatial_interpolation": False,
            "dice_improvement": scores["macro_dice"] - initial["macro_dice"],
            "initial_image_mse": (arrays["moving"] - arrays["fixed"]).square().mean().item(),
            "image_mse": (moved - arrays["fixed"]).square().mean().item(),
            "image_mse_foreground": (moved - arrays["fixed"]).square()[:, 0][foreground].mean().item(),
            "max_abs_displacement": displacement.abs().max().item(),
            "component_saturation_fraction": (
                registration.warp.warp.values.abs() == 127
            ).float().mean().item() if config["displacement_dtype"] == "int8" else None,
            "optimize_seconds": seconds,
            "peak_allocated_bytes": peak_memory,
            "peak_reserved_bytes": peak_reserved,
            "peak_allocated_increment_bytes": peak_memory - baseline_memory,
            "field_storage_bytes": registration.warp.warp.values.untyped_storage().nbytes()
                                   if config["displacement_dtype"] == "int8"
                                   else registration.warp.warp.untyped_storage().nbytes(),
            "save_memory_level": registration.warp.save_memory_level,
            "displacement_dtype": str(registration.warp.warp.dtype),
            "displacement_amax": registration.warp.warp.amax if config["displacement_dtype"] == "int8" else None,
            "adam_moment_dtypes": [str(getattr(registration.warp.optimizer, name).dtype)
                                   for name in ("exp_avg", "exp_avg_sq")]
                                  if config["optimizer"] == "Adam" else None,
            "adam_moment_storage_bytes": sum(getattr(registration.warp.optimizer, name).untyped_storage().nbytes()
                                             for name in ("exp_avg", "exp_avg_sq"))
                                            if config["optimizer"] == "Adam" else 0,
            "displacement_gradient_dtype": str(registration.warp.warp.grad.dtype),
            "optimizer_update_dtype": str(registration.warp.optimizer.update_dtype),
            "shape": list(arrays["fixed"].shape),
            "scale_results": loss.summaries(),
            **jacobian_metrics(displacement, affine, foreground),
            **{"bf16_reconstructed_" + key: value
               for key, value in jacobian_metrics(reconstructed, affine, foreground).items()},
        }
        if pair_index == 0 and not args.no_slices:
            folder = args.output / "slices"
            folder.mkdir(exist_ok=True)
            z = arrays["fixed"].shape[2] // 2
            np.savez_compressed(
                folder / f"pair000_{config['name']}.npz",
                fixed=arrays["fixed"][0, 0, z].cpu().numpy(),
                moving=arrays["moving"][0, 0, z].cpu().numpy(),
                warped=moved[0, 0, z].cpu().numpy(),
                fixed_label=arrays["fixed_label"][0, 0, z].short().cpu().numpy(),
                warped_label=moved_labels[0, 0, z].short().cpu().numpy(),
                slice_axis=0, slice_index=z,
            )
    return result


def metadata_for(args, manifest_path, manifest, pairs):
    from fireants.interpolator import fireants_interpolator
    repository = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/benchmark_int8_oasis.py", "fused_ops/src/QuantizedSampler.cu",
        "fused_ops/src/QuantizedField.cu", "fused_ops/src/QuantizedDisplacement.cpp",
        "fireants/interpolator/quantized.py", "fireants/registration/deformation/quantized.py",
        "fireants/registration/deformation/compositive.py", "fireants/registration/greedy.py",
        "fireants/registration/optimizers/sgd.py", "fireants/registration/optimizers/adam.py",
        "fireants/losses/cc.py",
    )
    return {
        "benchmark": "oasis-native-field-dtypes-memory-levels-v3",
        "manifest_path": str(manifest_path), "manifest_sha256": sha256(manifest_path),
        "dataset_name": manifest.get("name"), "dataset_release": manifest.get("release"),
        "dataset_description": manifest.get("description"), "dataset_license": manifest.get("licence"),
        "data_root": str(args.dataset), "split": "registration_val", "pairs": pairs,
        "source_sha256": {name: sha256(repository / name) for name in sources},
        "torch_version": torch.__version__, "image_dtype": args.image_dtype,
        "coordinate_and_loss_dtype": "float32", "tf32": False,
        "original_fused_ops_enabled": fireants_interpolator.use_ffo,
        "int8_displacement_grad_dtype": args.displacement_grad_dtype,
        "adam_state_dtype": args.adam_state_dtype,
        "optimizer_update_dtype": args.optimizer_update_dtype,
        "seed": args.seed, "rounding": "stochastic", "scales": args.scales,
        "iterations": args.iterations, "lr": args.lr,
        "smooth_grad_sigma": args.smooth_grad_sigma, "smooth_warp_sigma": args.smooth_warp_sigma,
        "cc_kernel_size": args.cc_kernel_size, "loss": "FP32 rectangular LNCC",
        "optimizer_params": {"scaledown": True, "compose_n": 1, "Adam_beta1": 0.1, "Adam_beta2": 0.99},
        "affine": "identity physical transform; no affine optimization",
        "configs": CONFIGS, "evaluation_labels": list(range(1, 36)),
        "timing": "CUDA-synchronized optimize only, excludes I/O, setup, JIT warmup, metrics",
        "memory": "absolute peak allocated/reserved during optimize, including live benchmark inputs; evaluation excluded",
        "bf16_reconstruction": "native-resolution displacement converted to BF16; FP32 sampling and Jacobian arithmetic; no spatial interpolation",
        "notes": [
            "Native full-resolution images; labels used only for evaluation, never optimization or tuning.",
            "Macro Dice over labels1..35 with nearest-neighbor FP32 reference sampling; background excluded.",
            "Jacobian metrics exclude a two-voxel boundary; foreground also requires fixed label>0.",
            "BF16/FP32 fields are unbounded; INT8 fields saturate at amax=0.25.",
            "Level 0 defaults to FP32 update tensors; level 1 to BF16. Both default to BF16 Adam moment storage and INT8 gradients.",
            "Floating parameter gradients retain their field dtype, including FP32 gradients with level-1 FP32 fields.",
            "One run per pair/configuration; timings are validation measurements, not repeated throughput estimates.",
        ],
    }


def save_metadata(path, metadata):
    text = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    temporary = path.with_name(f".metadata.{os.getpid()}.tmp")
    temporary.write_text(text)
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            if json.loads(path.read_text()) != metadata:
                raise ValueError("Output metadata differs: use a new output directory for different code/data/configuration")
    finally:
        temporary.unlink()


def read_records(folder):
    records = {}
    for path in sorted(folder.glob("results.part*.jsonl")):
        for line in path.read_text().splitlines(keepends=True):
            # Another shard may be in the middle of its final append. A crash
            # can likewise leave a partial trailing record; only full lines count.
            if not line.endswith("\n"):
                continue
            record = json.loads(line)
            uid = record["uid"]
            if uid in records:
                raise ValueError(f"duplicate completed result UID: {uid}")
            records[uid] = record
    return records


def save_summary(path, records, metadata):
    grouped = defaultdict(list)
    for result in records.values():
        grouped[result["config"]].append(result)
    metrics = ("macro_dice", "bf16_reconstructed_macro_dice", "initial_macro_dice", "dice_improvement", "image_mse",
               "optimize_seconds", "peak_allocated_increment_bytes", "field_storage_bytes",
               "peak_allocated_bytes", "peak_reserved_bytes",
               "jacobian_negative_fraction_interior", "jacobian_negative_fraction_foreground",
               "bf16_reconstructed_jacobian_negative_fraction_foreground",
               "jacobian_min_interior", "component_saturation_fraction")
    summary = {"metadata": "metadata.json", "completed_runs": len(records),
               "expected_full_validation_runs": len(metadata["pairs"]) * len(CONFIGS), "configs": {}}
    for name, runs in grouped.items():
        values = {"pairs": len(runs), "pair_indices": sorted(run["pair_index"] for run in runs)}
        for metric in metrics:
            data = [run[metric] for run in runs if run.get(metric) is not None]
            if data:
                values[metric] = {"mean": statistics.mean(data),
                                  "std": statistics.pstdev(data), "min": min(data), "max": max(data)}
        summary["configs"][name] = values
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="existing Learn2Reg OASIS directory containing OASIS_dataset.json")
    parser.add_argument("--output", type=Path, default=Path("/tmp/fireants-int8/oasis"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--displacement-grad-dtype", choices=("float32", "bfloat16"), default=None,
                        help="override the INT8 gradient preset (BF16 at both levels)")
    parser.add_argument("--adam-state-dtype", choices=("float32", "bfloat16"), default=None,
                        help="override the Adam moment-storage preset (BF16 at both levels)")
    parser.add_argument("--optimizer-update-dtype", choices=("float32", "bfloat16"), default=None,
                        help="override level 0 FP32 / level 1 BF16 optimizer updates")
    parser.add_argument("--config", nargs="+", choices=[config["name"] for config in CONFIGS])
    parser.add_argument("--pair-start", type=int, default=0)
    parser.add_argument("--pair-stop", type=int)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--scales", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--iterations", type=int, nargs="+", default=[200, 100, 50])
    parser.add_argument("--lr", type=float, default=0.25)
    parser.add_argument("--smooth-grad-sigma", type=float, default=1.0)
    parser.add_argument("--smooth-warp-sigma", type=float, default=0.25)
    parser.add_argument("--cc-kernel-size", type=int, default=7)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-slices", action="store_true")
    args = parser.parse_args()
    if args.parts < 1 or not 0 <= args.part < args.parts:
        parser.error("require --parts>=1 and 0<=--part<--parts")
    if len(args.scales) != len(args.iterations) or min(args.iterations) < 1:
        parser.error("--scales and positive --iterations must have equal lengths")
    if args.threads < 1 or args.pair_start < 0 or (args.max_pairs is not None and args.max_pairs < 1):
        parser.error("invalid thread count or pair range")
    args.dataset = args.dataset.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest_path = args.dataset / "OASIS_dataset.json"
    manifest = json.loads(manifest_path.read_text())
    pairs = manifest["registration_val"]
    metadata = metadata_for(args, manifest_path, manifest, pairs)
    save_metadata(args.output / "metadata.json", metadata)
    shard = f"part{args.part}-of{args.parts}"
    # Prevent two processes from appending the same shard's records.
    lock = (args.output / f".{shard}.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    records = read_records(args.output)
    stop = len(pairs) if args.pair_stop is None else min(args.pair_stop, len(pairs))
    selected = [index for index in range(args.pair_start, stop) if index % args.parts == args.part]
    if args.max_pairs is not None:
        selected = selected[:args.max_pairs]
    if not selected:
        parser.error("no pairs selected")
    configs = [config for config in CONFIGS if args.config is None or config["name"] in args.config]
    dtype = getattr(torch, args.image_dtype)
    warmup(args.device, dtype)
    device_info = {"gpu": torch.cuda.get_device_name(), "device": args.device,
                   "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "shard": shard}
    results_path = args.output / f"results.{shard}.jsonl"
    # Remove a crash-truncated tail before the next append, preserving every
    # complete checkpoint record. Other shards own different files.
    if results_path.exists():
        raw = results_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            results_path.write_bytes(raw[:raw.rfind(b"\n") + 1])
    for pair_index in selected:
        pending = [config for config in configs if f"{pair_index:03d}:{config['name']}" not in records]
        if not pending:
            continue
        pair = pairs[pair_index]
        images, arrays, initial, paths = load_pair(args.dataset, pair, dtype, args.device)
        for config in pending:
            uid = f"{pair_index:03d}:{config['name']}"
            print(json.dumps({"event": "start", "uid": uid, "pair": pair, **device_info}), flush=True)
            try:
                result = run_configuration(images, arrays, initial, config, pair_index, args)
                result.update(uid=uid, paths=paths, **device_info)
                with results_path.open("a") as output:
                    output.write(json.dumps(result, allow_nan=False) + "\n")
                    output.flush()
                    os.fsync(output.fileno())
                records[uid] = result
                save_summary(args.output / f"summary.{shard}.json", records, metadata)
                print(json.dumps({"event": "done", "uid": uid, "macro_dice": result["macro_dice"],
                                  "optimize_seconds": result["optimize_seconds"]}), flush=True)
            except Exception:
                failure = {"uid": uid, "paths": paths, "traceback": traceback.format_exc(), **device_info}
                with (args.output / f"failures.{shard}.jsonl").open("a") as output:
                    output.write(json.dumps(failure) + "\n")
                raise
            gc.collect()
        del images, arrays
        gc.collect()
    records = read_records(args.output)
    save_summary(args.output / f"summary.{shard}.json", records, metadata)


if __name__ == "__main__":
    main()
