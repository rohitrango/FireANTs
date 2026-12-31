#!/usr/bin/env python3
"""Verify completeness and summarize the native OASIS displacement comparison."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    metadata = json.loads((folder / "metadata.json").read_text())
    configs = {config["name"]: config for config in metadata["configs"]}
    memory_levels = any("save_memory_level" in config for config in configs.values())
    records = {}
    for path in sorted(folder.glob("results.part*.jsonl")):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record["uid"] in records:
                raise ValueError(f"Duplicate result: {record['uid']}")
            records[record["uid"]] = record
    expected = {f"{pair:03d}:{config['name']}" for pair in range(len(metadata["pairs"]))
                for config in metadata["configs"]}
    if set(records) != expected:
        raise ValueError(f"Incomplete/extra results: missing={expected-set(records)}, extra={set(records)-expected}")
    for record in records.values():
        config = configs[record["config"]]
        if record["uid"] != f"{record['pair_index']:03d}:{record['config']}":
            raise ValueError(f"Result UID/pair mismatch: {record['uid']}")
        if "save_memory_level" in config:
            level = config["save_memory_level"]
            expected_update = metadata.get("optimizer_update_dtype") or ("float32" if level == 0 else "bfloat16")
            expected_gradient = (metadata.get("int8_displacement_grad_dtype") or "bfloat16"
                                 if config["displacement_dtype"] == "int8" else config["displacement_dtype"])
            if record.get("save_memory_level") != level:
                raise ValueError(f"Incorrect save_memory_level: {record['uid']}")
            if record["optimizer_update_dtype"] != f"torch.{expected_update}":
                raise ValueError(f"Incorrect optimizer update dtype: {record['uid']}")
            if record["displacement_gradient_dtype"] != f"torch.{expected_gradient}":
                raise ValueError(f"Incorrect retained gradient dtype: {record['uid']}")
            if config["optimizer"].lower() == "adam":
                state = metadata.get("adam_state_dtype") or "bfloat16"
                if record["adam_moment_dtypes"] != [f"torch.{state}"] * 2:
                    raise ValueError(f"Incorrect Adam moment dtypes: {record['uid']}")
        if [scale["iterations"] for scale in record["scale_results"]] != metadata["iterations"]:
            raise ValueError(f"Incomplete iteration schedule: {record['uid']}")
        if record["peak_allocated_bytes"] < record["peak_allocated_increment_bytes"]:
            raise ValueError(f"Invalid absolute/incremental memory accounting: {record['uid']}")
        if "bf16_reconstructed_macro_dice" in record:
            if (record["bf16_reconstruction_spatial_interpolation"] or
                    record["bf16_reconstruction_spatial_size"] != record["shape"][2:]):
                raise ValueError(f"Unexpected reconstruction resolution: {record['uid']}")
            if config["displacement_dtype"] == "bfloat16":
                for before, after in (("macro_dice", "bf16_reconstructed_macro_dice"),
                                      ("jacobian_negative_fraction_foreground", "bf16_reconstructed_jacobian_negative_fraction_foreground")):
                    if record[before] != record[after]:
                        raise ValueError(f"BF16 control changed after BF16 reconstruction: {record['uid']}")
    grouped = defaultdict(dict)
    for record in records.values():
        grouped[record["config"]][record["pair_index"]] = record
    summary = {"completed_runs": len(records), "validation_pairs": len(metadata["pairs"]),
               "initial_dice_mean": statistics.mean(r["initial_macro_dice"] for r in grouped[next(iter(configs))].values()),
               "configs": {}}
    metrics = ("macro_dice", "bf16_reconstructed_macro_dice", "optimize_seconds", "peak_allocated_increment_bytes",
               "peak_allocated_bytes", "peak_reserved_bytes", "field_storage_bytes",
               "jacobian_negative_fraction_foreground", "bf16_reconstructed_jacobian_negative_fraction_foreground",
               "component_saturation_fraction", "image_mse")
    for config in metadata["configs"]:
        name = config["name"]
        runs = grouped[name]
        aggregate = {"pairs": len(runs), **config}
        for metric in metrics:
            values = [r[metric] for r in runs.values() if r.get(metric) is not None]
            if values:
                aggregate[metric] = {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                                     "min": min(values), "max": max(values)}
        baseline_configs = [candidate for candidate in configs.values()
                            if candidate["optimizer"] == config["optimizer"]
                            and candidate.get("save_memory_level") == config.get("save_memory_level")
                            and candidate["displacement_dtype"] == "bfloat16"]
        if len(baseline_configs) != 1:
            raise ValueError(f"Expected one matching BF16 baseline for {name}")
        baseline = grouped[baseline_configs[0]["name"]]
        differences = [runs[i]["macro_dice"] - baseline[i]["macro_dice"] for i in sorted(runs)]
        aggregate["paired_dice_delta"] = {"mean": statistics.mean(differences), "min": min(differences),
                                          "max": max(differences), "per_pair": differences}
        summary["configs"][name] = aggregate
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, optimizer in zip(axes, ("sgd", "adam")):
        int8_configs = [config for config in configs.values()
                        if config["optimizer"].lower() == optimizer and config["displacement_dtype"] == "int8"]
        data = [100 * np.array(summary["configs"][config["name"]]["paired_dice_delta"]["per_pair"])
                for config in int8_configs]
        labels = [f"L{config['save_memory_level']}, amax={config['amax']}" if memory_levels
                  else f"amax={config['amax']}" for config in int8_configs]
        axis.boxplot(data, tick_labels=labels, showfliers=False)
        for position, values in enumerate(data, 1):
            axis.scatter(position + np.linspace(-.12, .12, len(values)), values, s=15, alpha=.7)
        axis.axhline(0, color="gray", linestyle="--", linewidth=1)
        axis.set_title(optimizer.upper() if optimizer == "sgd" else "Adam")
        axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("INT8 − BF16 Dice (percentage points)")
    fig.suptitle("All 19 official OASIS validation pairs; BF16 image storage")
    fig.tight_layout()
    fig.savefig(folder / "paired-dice.png", dpi=180)
    plt.close(fig)

    legacy_snapshots = [folder / "slices" / f"pair000_{optimizer}-{suffix}.npz"
                        for optimizer in ("sgd", "adam") for suffix in ("bf16", "int8-025", "int8-050")]
    has_mri_plot = not memory_levels and all(path.is_file() for path in legacy_snapshots)
    if has_mri_plot:
        fig, axes = plt.subplots(2, 5, figsize=(14, 7))
        for row, optimizer in enumerate(("sgd", "adam")):
            snapshots = [np.load(folder / "slices" / f"pair000_{optimizer}-{suffix}.npz")
                         for suffix in ("bf16", "int8-025", "int8-050")]
            images = [snapshots[0]["fixed"], snapshots[0]["moving"]] + [s["warped"] for s in snapshots]
            titles = ["Fixed: OASIS_0395", "Moving: OASIS_0396"]
            for suffix, label in (("bf16", "BF16 field"), ("int8-025", "INT8, amax=0.25"), ("int8-050", "INT8, amax=0.5")):
                titles.append(f"{label}\nDice={records[f'000:{optimizer}-{suffix}']['macro_dice']:.4f}")
            for axis, image, title in zip(axes[row], images, titles):
                axis.imshow(np.rot90(image), cmap="gray", vmin=0, vmax=.5)
                axis.set_title(title, fontsize=10)
                axis.set_xticks([])
                axis.set_yticks([])
            axes[row, 0].set_ylabel(optimizer.upper() if optimizer == "sgd" else "Adam", fontsize=12)
            for snapshot in snapshots:
                snapshot.close()
        fig.suptitle("Actual OASIS MRI: native axial slice z=96; Dice is measured over the full volume")
        fig.tight_layout()
        fig.savefig(folder / "mri-comparison.png", dpi=180)
        plt.close(fig)

    precision_settings = (
        "save_memory_level=0 uses FP32 optimizer updates and temporarily promotes BF16 Adam moments; "
        "save_memory_level=1 uses BF16 optimizer updates and BF16 moment arithmetic. "
        "Both presets retain BF16 Adam moments and INT8 gradients; floating fields retain gradients in field dtype. "
        "The FP32-field rows therefore still retain an FP32 gradient buffer at level 1. "
        f"Explicit overrides (None means preset): updates={metadata.get('optimizer_update_dtype')}, "
        f"Adam state={metadata.get('adam_state_dtype')}, INT8 gradients={metadata.get('int8_displacement_grad_dtype')}. "
        if memory_levels else
        f"{metadata.get('optimizer_update_dtype', 'float32')} optimizer-update tensors, "
        f"{metadata.get('adam_state_dtype', 'float32')} Adam moments, "
        f"{metadata.get('int8_displacement_grad_dtype', 'float32')} INT8 displacement gradients, "
    )
    lines = ["# Native-resolution OASIS displacement validation", "",
             f"Completed **{len(records)} registrations over all {len(metadata['pairs'])} official validation pairs** "
             "(20 brains, OASIS_0395 through OASIS_0414). No pairs or failed runs were excluded.", "",
             "These are actual affinely aligned 3D T1 brain MRIs from the workstation's existing Learn2Reg/OASIS dataset, "
             "not the earlier camera image or a synthetic volume. Dataset provenance and manifest/source hashes are in `metadata.json`.", "",
             "Settings: native 192×224×160 voxels, BF16 images, FP32 coordinates/loss, "
             + precision_settings +
             "compositive Greedy registration, scales 4/2/1, iterations 200/100/50, rectangular LNCC window 7, "
             "LR 0.25, gradient sigma 1.0, warp sigma 0.25, compose_n=1, scaledown=True, "
             "Adam beta1=0.1/beta2=0.99. No affine optimization or label-based tuning. "
             "INT8 stochastic-rounding seed is 17. Both GPUs were RTX 6000 Ada cards.", "",
             "Evaluation: nearest-neighbor label propagation using the same FP32 PyTorch reference sampler, "
             "macro Dice over labels 1–35 (background excluded), one run per pair/configuration. "
             "Reported ± values are sample standard deviations across pairs. Full native-resolution schedules were verified for every run.", "",
             f"Mean initial Dice: **{summary['initial_dice_mean']:.4f}**.", "",
             "| Optimizer | save_memory_level | Field | Mean Dice ± SD | Paired ΔDice (pp) | Negative Jacobian, brain (%) | Optimize (s) | Peak increment (MiB) |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for config in metadata["configs"]:
        stats = summary["configs"][config["name"]]
        field = {"bfloat16": "BF16", "float32": "FP32", "int8": f"INT8, amax={config['amax']}"}[config["displacement_dtype"]]
        lines.append(f"| {config['optimizer']} | {config.get('save_memory_level', '—')} | {field} | {stats['macro_dice']['mean']:.4f} ± {stats['macro_dice']['std']:.4f} | "
                     f"{100*stats['paired_dice_delta']['mean']:+.3f} | {100*stats['jacobian_negative_fraction_foreground']['mean']:.4f} | "
                     f"{stats['optimize_seconds']['mean']:.3f} | {stats['peak_allocated_increment_bytes']['mean']/2**20:.1f} |")
    if all("bf16_reconstructed_macro_dice" in s for s in summary["configs"].values()):
        lines += ["", "## Displacement Dice, BF16-reconstructed folding, and absolute peak memory", "",
                  "Every learned field already has the native image resolution. INT8 is dequantized and stored as BF16; "
                  "there is no additional spatial upsampling. Sampling coordinates and Jacobian finite differences are "
                  "computed in FP32 after that BF16 rounding, so the table measures representation effects rather than "
                  "BF16 derivative-arithmetic artifacts. Folding is the negative-Jacobian percentage within fixed brain labels, "
                  "excluding two boundary voxels.", "",
                  "Memory is the absolute PyTorch peak allocated only during `optimize()`, including live benchmark inputs and "
                  "optimizer state. It is not the incremental memory column above, and it excludes evaluation/conversion, "
                  "unused allocator cache, CUDA context and driver memory. Mean and worst peaks across the 19 pairs are shown.", "",
                  "| Optimizer | save_memory_level | Field | Dice with displacement field | Dice after BF16 reconstruction | Folding after BF16 (%) | Peak allocated mean / worst (MiB) |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for config in metadata["configs"]:
            stats = summary["configs"][config["name"]]
            field = {"bfloat16": "BF16", "float32": "FP32", "int8": f"INT8, amax={config['amax']}"}[config["displacement_dtype"]]
            lines.append(f"| {config['optimizer']} | {config.get('save_memory_level', '—')} | {field} | {stats['macro_dice']['mean']:.4f} | "
                         f"{stats['bf16_reconstructed_macro_dice']['mean']:.4f} | "
                         f"{100*stats['bf16_reconstructed_jacobian_negative_fraction_foreground']['mean']:.5f} | "
                         f"{stats['peak_allocated_bytes']['mean']/2**20:.1f} / {stats['peak_allocated_bytes']['max']/2**20:.1f} |")
    lines += ["", "![Paired Dice differences](paired-dice.png)"]
    if has_mri_plot:
        lines += ["", "![Representative actual MRI slices](mri-comparison.png)"]
    lines += ["",
              "## Interpretation and limits", "",
              "- INT8 field storage is 19.6875 MiB versus BF16's 39.375 MiB and FP32's 78.75 MiB at this resolution, without a floating master field. "
              "Peak memory includes floating gradients, moments, loss and smoothing/composition temporaries.",
              "- Folding is the fraction of negative central-finite-difference Jacobians within fixed foreground labels, excluding two boundary voxels. "
              "It describes the reconstructed field; quantization and clipping do not preserve diffeomorphism.",
              "- BF16 and FP32 fields have no displacement bound; INT8 fields saturate at their configured amax. "
              "Per-pair saturation and minimum Jacobians are retained in the raw JSONL files.",
              "- This is a field-representation comparison with fixed settings, rather than optimizer hyperparameter tuning. "
              "Image storage was held at BF16. FP32 images remain supported and were covered by the earlier kernel/integration tests.",
              "- Timing covers CUDA-synchronized optimize calls, excludes I/O/setup/JIT/metrics, and is one trial per pair/configuration. "
              "It should not be treated as a repeated throughput study.", "",
              "## Reproduce", "", "```bash",
              "python -m scripts.benchmark_int8_oasis --dataset /path/to/OASIS --output /tmp/oasis-int8",
              "python -m scripts.report_int8_oasis /tmp/oasis-int8", "```", "",
              "For two GPUs, run benchmark shards `--part 0 --parts 2` and `--part 1 --parts 2` with separate CUDA_VISIBLE_DEVICES values. "
              "Metadata/source hashes prevent accidental mixing of configurations. JSONL checkpoints permit resume. "
              "The dataset remains in its existing authorized location; it is not bundled with these results.", ""]
    (folder / "README.md").write_text("\n".join(lines))
    print(json.dumps({"completed_runs": len(records), "summary": str(folder / "summary.json"),
                      "report": str(folder / "README.md")}, indent=2))


if __name__ == "__main__":
    main()
