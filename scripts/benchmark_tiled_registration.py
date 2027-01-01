"""Compare tiled/legacy fusedcc registration on an existing OASIS validation set.

Labels are used only for evaluation, after optimization peak memory is captured.
Run separate --part shards with separate CUDA_VISIBLE_DEVICES and output paths.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import SimpleITK as sitk
import torch
import fireants_fused_ops as ffo
from torch.nn import functional as F

from fireants.io.image import Image, BatchedImages
from fireants.registration.greedy import GreedyRegistration
from scripts.benchmark_tiled_fusedcc import make_loss, selected_backend


def dice(fixed, moved):
    counts = torch.bincount((fixed.long()*36+moved.long()).flatten(),
                            minlength=36*36).reshape(36, 36)
    denominator = counts.sum(0)+counts.sum(1)
    assert torch.all(denominator[1:] > 0), 'expected foreground labels 1..35'
    return (2*counts.diag()[1:]/denominator[1:]).mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--part', type=int, default=0)
    parser.add_argument('--parts', type=int, default=1)
    parser.add_argument('--kernels', type=int, nargs='+', default=[7])
    args = parser.parse_args()
    assert 0 <= args.part < args.parts
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    manifest = args.dataset/'OASIS_dataset.json'
    pairs = json.loads(manifest.read_text())['registration_val']
    source_root = Path(__file__).resolve().parents[1]
    metadata = dict(schema_version=3,
                    cc_state_version=getattr(ffo, 'cc_tiled_state_version', 1),
                    fused_smoothing=hasattr(ffo, 'smooth_field'),
                    extension_sha256=hashlib.sha256(Path(ffo.__file__).read_bytes()).hexdigest(), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                    dataset=str(args.dataset.resolve()), part=args.part, parts=args.parts, seed=17,
                    compose_n=1, scaledown=True,
                    dtype='float32', scales=[4, 2, 1], iterations=[200, 100, 50],
                    lr=.25, beta1=.1, beta2=.99, kernel_sizes=args.kernels,
                    smooth_grad_sigma=1., smooth_warp_sigma=.25,
                    smooth_nr=1e-5, smooth_dr=1e-5, sigma=1.5,
                    memory='peak allocated during optimize only; evaluation labels stay on CPU',
                    manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    implementation_sha256=hashlib.sha256(b''.join(
                        (source_root/path).read_bytes() for path in (
                            'fireants/losses/fusedcc.py', 'fireants/losses/untiled_fusedcc.py',
                            'fireants/registration/abstract.py', 'fused_ops/src/TiledCrossCorrelation.cu',
                            'scripts/benchmark_tiled_fusedcc.py', 'fireants/utils/field_smoothing.py',
                            'fireants/utils/util.py', 'fireants/registration/greedy.py',
                            'fireants/registration/optimizers/adam.py',
                            'fireants/registration/optimizers/sgd.py',
                            'fused_ops/src/FieldSmoothing.cu'))).hexdigest())
    metadata_path = args.output.with_suffix('.metadata.json')
    if metadata_path.exists():
        if json.loads(metadata_path.read_text()) != metadata:
            raise ValueError('Saved benchmark metadata differs; use a new output path')
    elif args.output.exists() and args.output.stat().st_size:
        raise ValueError('Existing results have no metadata; use a new output path')
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2)+'\n')
    completed = {json.loads(line)['uid'] for line in args.output.read_text().splitlines()} if args.output.exists() else set()
    # Warm losses and cuDNN shapes before recording optimization times.
    for k in args.kernels:
        for kind in ('rectangular', 'gaussian'):
            for ants in (False, True):
                for tiled in (False, True):
                    for scale in (4, 2, 1):
                        p = torch.rand(1, 1, 192//scale, 224//scale, 160//scale, device='cuda', requires_grad=True)
                        t = torch.rand_like(p)
                        loss = make_loss(tiled, 3, kernel_size=k, kernel_type=kind,
                                         use_ants_gradient=ants)(p, t)
                        loss.backward()
                        del p, t, loss
    for index, pair in enumerate(pairs):
        if index % args.parts != args.part:
            continue
        itk = {key: sitk.ReadImage(str(args.dataset/pair[key])) for key in ('fixed', 'moving')}
        images = {key: BatchedImages([Image(value, device='cuda', dtype=torch.float32)]) for key, value in itk.items()}
        labels_cpu = {key: torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(
            str(args.dataset/'labelsTr'/Path(pair[key]).name))).astype(np.float32))[None, None]
            for key in ('fixed', 'moving')}
        for k in args.kernels:
            for kind in ('rectangular', 'gaussian'):
                for ants in (False, True):
                    for tiled in (False, True):
                        uid = f'{index}:{k}:{kind}:{ants}:{tiled}'
                        if uid in completed:
                            continue
                        gc.collect()
                        torch.manual_seed(17)
                        method = 'fusedcc' if tiled else 'untiled_fusedcc'
                        registration = GreedyRegistration([4, 2, 1], [200, 100, 50],
                            images['fixed'], images['moving'], loss_type=method,
                            cc_kernel_size=k, cc_kernel_type=kind,
                            loss_params={'use_ants_gradient': ants},
                            optimizer='Adam', optimizer_lr=.25,
                            optimizer_params=dict(beta1=.1, beta2=.99, scaledown=True, compose_n=1),
                            smooth_grad_sigma=1., smooth_warp_sigma=.25, progress_bar=False,
                            blur=True, max_tolerance_iters=201, dtype=torch.float32)
                        assert registration.loss_fn.kernel_type == kind
                        assert registration.loss_fn.use_ants_gradient == ants
                        backend = selected_backend(images['fixed'](), k, False, ants) if tiled else 'untiled_fusedcc'
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        registration.optimize()
                        torch.cuda.synchronize()
                        seconds = time.perf_counter()-start
                        peak = torch.cuda.max_memory_allocated()
                        with torch.no_grad():
                            labels = {key: value.cuda() for key, value in labels_cpu.items()}
                            params = registration.get_warp_parameters(images['fixed'], images['moving'])
                            grid = F.affine_grid(params['affine'], labels['fixed'].shape, align_corners=True)+params['grid']
                            moved = F.grid_sample(labels['moving'], grid, mode='nearest', align_corners=True)
                            score = dice(labels['fixed'], moved)
                        row = dict(uid=uid, pair_index=index, kernel_size=k, kind=kind,
                                   ants_gradient=ants, tiled=tiled, method=method,
                                   backend=backend, dice=score,
                                   optimize_seconds=seconds, peak_allocated_bytes=peak)
                        with args.output.open('a') as stream:
                            stream.write(json.dumps(row, allow_nan=False)+'\n')
                        print(json.dumps(row), flush=True)
                        del registration, params, grid, moved, labels
        del images, labels_cpu, itk


if __name__ == '__main__':
    main()
