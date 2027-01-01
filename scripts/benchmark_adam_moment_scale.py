"""Compare capped Adam moment grids on official OASIS validation pairs.

Timing and peak allocation cover optimize() only. Labels stay on CPU until
optimization ends. All moment-scale settings for a pair use the same GPU.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
import fireants_fused_ops as ffo
from fireants.io.image import Image, BatchedImages
from fireants.registration.greedy import GreedyRegistration
from scripts.benchmark_tiled_registration import dice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--moment-scales', type=float, nargs='+', default=[4, 2, 1])
    parser.add_argument('--kernel-size', type=int, default=15)
    parser.add_argument('--limit-pairs', type=int, help='optional pilot run; default uses every validation pair')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    assert getattr(ffo, 'cc_tiled_state_version', 0) == 2
    assert hasattr(ffo, 'smooth_field'), 'requires merged compact CC + fused smoothing extension'
    manifest = args.dataset/'OASIS_dataset.json'
    pairs = json.loads(manifest.read_text())['registration_val']
    if args.limit_pairs is not None:
        pairs = pairs[:args.limit_pairs]
    source_root = Path(__file__).resolve().parents[1]
    source_files = (
        'fireants/registration/optimizers/adam.py', 'fireants/registration/greedy.py',
        'fireants/registration/syn.py', 'fireants/registration/deformation/compositive.py',
        'fireants/losses/fusedcc.py', 'fireants/losses/untiled_fusedcc.py',
        'fireants/utils/field_smoothing.py', 'fireants/utils/util.py',
        'fused_ops/src/TiledCrossCorrelation.cu', 'fused_ops/src/FieldSmoothing.cu',
        'scripts/benchmark_tiled_registration.py', 'scripts/benchmark_adam_moment_scale.py')
    metadata = dict(schema_version=1, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                    dataset=str(args.dataset.resolve()), seed=17,
                    dtype='float32', scales=[4, 2, 1], iterations=[200, 100, 50],
                    adam_moment_scales=args.moment_scales, kernel_size=args.kernel_size,
                    pair_count=len(pairs), optimizer='Adam', lr=.25, beta1=.1, beta2=.99,
                    compose_n=1, scaledown=True, smooth_grad_sigma=1., smooth_warp_sigma=.25,
                    smooth_nr=1e-5, smooth_dr=1e-5, sigma=1.5,
                    loss_type='fusedcc', cc_state_version=ffo.cc_tiled_state_version,
                    fused_smoothing=True, memory='peak allocated during optimize only; labels on CPU',
                    extension_sha256=hashlib.sha256(Path(ffo.__file__).read_bytes()).hexdigest(),
                    manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    source_sha256={p: hashlib.sha256((source_root/p).read_bytes()).hexdigest() for p in source_files},
                    git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source_root, text=True).strip())
    metadata_path = args.output.with_suffix('.metadata.json')
    if metadata_path.exists():
        if json.loads(metadata_path.read_text()) != metadata:
            raise ValueError('benchmark metadata changed; choose a new output path')
    elif args.output.exists() and args.output.stat().st_size:
        raise ValueError('existing results lack metadata; choose a new output path')
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2)+'\n')
    completed = {json.loads(s)['uid'] for s in args.output.read_text().splitlines()} if args.output.exists() else set()

    def registration(images, cap, kind, ants, warmup=False):
        return GreedyRegistration([4, 2, 1], [1, 1, 1] if warmup else [200, 100, 50],
            images['fixed'], images['moving'], loss_type='fusedcc', cc_kernel_size=args.kernel_size,
            cc_kernel_type=kind, loss_params={'use_ants_gradient': ants}, optimizer='Adam',
            optimizer_lr=.25, optimizer_params=dict(beta1=.1, beta2=.99, scaledown=True,
                                                    compose_n=1, adam_moment_scale=cap),
            smooth_grad_sigma=1., smooth_warp_sigma=.25, progress_bar=False,
            blur=True, max_tolerance_iters=201, dtype=torch.float32)

    for index, pair in enumerate(pairs):
        images = {key: BatchedImages([Image(sitk.ReadImage(str(args.dataset/pair[key])),
                                            device='cuda', dtype=torch.float32)])
                  for key in ('fixed', 'moving')}
        labels_cpu = {key: torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(
            str(args.dataset/'labelsTr'/Path(pair[key]).name))).astype(np.float32))[None, None]
            for key in ('fixed', 'moving')}
        if index == 0:
            # Warm every backend and state/resampling shape outside measurement.
            for kind in ('rectangular', 'gaussian'):
                for ants in (False, True):
                    for cap in args.moment_scales:
                        warm = registration(images, cap, kind, ants, warmup=True)
                        warm.optimize()
                        del warm
            torch.cuda.synchronize()
            gc.collect()
        shift = index % len(args.moment_scales)
        order = args.moment_scales[shift:]+args.moment_scales[:shift]
        for kind in ('rectangular', 'gaussian'):
            for ants in (False, True):
                for cap in order:
                    uid = f'{index}:{kind}:{ants}:{cap:g}'
                    if uid in completed:
                        continue
                    gc.collect()
                    torch.manual_seed(17)
                    reg = registration(images, cap, kind, ants)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    reg.optimize()
                    torch.cuda.synchronize()
                    seconds = time.perf_counter()-start
                    peak = torch.cuda.max_memory_allocated()
                    opt = reg.warp.optimizer
                    moment_shape = list(opt.exp_avg.shape)
                    moment_bytes = opt.exp_avg.numel()*opt.exp_avg.element_size()+opt.exp_avg_sq.numel()*opt.exp_avg_sq.element_size()
                    expected = [min(s, max(int(full/cap), 32)) for s, full in zip(reg.warp.warp.shape[1:-1], images['fixed'].shape[2:])] if cap != 1 else list(reg.warp.warp.shape[1:-1])
                    assert moment_shape[1:-1] == expected
                    with torch.no_grad():
                        labels = {key: value.cuda() for key, value in labels_cpu.items()}
                        params = reg.get_warp_parameters(images['fixed'], images['moving'])
                        grid = F.affine_grid(params['affine'], labels['fixed'].shape, align_corners=True)+params['grid']
                        moved = F.grid_sample(labels['moving'], grid, mode='nearest', align_corners=True)
                        score = dice(labels['fixed'], moved)
                    row = dict(uid=uid, pair_index=index, kernel_size=args.kernel_size, kind=kind,
                               ants_gradient=ants, adam_moment_scale=cap, dice=score,
                               optimize_seconds=seconds, peak_allocated_bytes=peak,
                               moment_shape=moment_shape, moment_storage_bytes=moment_bytes)
                    with args.output.open('a') as stream:
                        stream.write(json.dumps(row, allow_nan=False)+'\n')
                    print(json.dumps(row), flush=True)
                    del reg, opt, labels, params, grid, moved
        del images, labels_cpu


if __name__ == '__main__':
    main()
