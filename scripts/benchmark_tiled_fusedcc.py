"""Compare fusedcc and untiled_fusedcc loss time/memory without changing their math."""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
import fireants_fused_ops as ffo
import torch.nn.functional as F

from fireants.losses.fusedcc import FusedLocalNormalizedCrossCorrelationLoss
from fireants.losses.untiled_fusedcc import UntiledLocalNormalizedCrossCorrelationLoss


def make_loss(tiled, *args, **kwargs):
    loss_class = FusedLocalNormalizedCrossCorrelationLoss if tiled else UntiledLocalNormalizedCrossCorrelationLoss
    return loss_class(*args, **kwargs)


def selected_backend(p, k, both, ants):
    supported = getattr(ffo, 'cc_tiled_supported', None)
    return 'fusedcc' if supported and supported(p, k, both, ants) else 'untiled_fusedcc'


def evaluate(p, t, tiled, kind, k, ants, both):
    p = p.detach().clone().requires_grad_()
    t = t.detach().clone().requires_grad_(both)
    loss = make_loss(tiled,
        3, kernel_size=k, kernel_type=kind, use_ants_gradient=ants)
    value = loss(p, t)
    value.backward()
    return float(value.detach()), p.grad.float().cpu(), t.grad.float().cpu() if both else None

def measure(p, t, tiled, kind, k, ants, both, warmup, repeats):
    loss = make_loss(tiled,
        3, kernel_size=k, kernel_type=kind, use_ants_gradient=ants)
    p = p.detach().clone().requires_grad_()
    t = t.detach().clone().requires_grad_(both)
    backend = selected_backend(p, k, both, ants) if tiled else 'untiled_fusedcc'
    for _ in range(warmup):
        p.grad = t.grad = None
        value = loss(p, t)
        value.backward()
        del value
    p.grad = t.grad = None
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    samples = []
    for _ in range(repeats):
        p.grad = t.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        wall = time.perf_counter()
        a.record()
        value = loss(p, t)
        b.record()
        value.backward()
        c.record()
        c.synchronize()
        samples.append(dict(forward_ms=a.elapsed_time(b), backward_ms=b.elapsed_time(c),
                            total_ms=a.elapsed_time(c), wall_ms=1000*(time.perf_counter()-wall),
                            peak_bytes=torch.cuda.max_memory_allocated(),
                            peak_increment_bytes=torch.cuda.max_memory_allocated()-base))
        del value
    p.grad = t.grad = None
    return dict(backend=backend, **{
        key: {'median': statistics.median(s[key] for s in samples),
              'max': max(s[key] for s in samples)} for key in samples[0]})

def gradient_metrics(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return dict(relative_l2=float((a-b).norm()/b.norm().clamp_min(1e-30)),
                cosine=float(F.cosine_similarity(a[None], b[None], eps=1e-30)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, help='existing OASIS directory; otherwise synthetic inputs')
    parser.add_argument('--shape', type=int, nargs=3, default=[192, 224, 160])
    parser.add_argument('--kernels', type=int, nargs='+', default=[3, 5, 7, 9, 11])
    parser.add_argument('--both-gradients', action='store_true')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=20)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.dataset:
        import numpy as np
        import SimpleITK as sitk
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
        pair = json.loads((args.dataset/'OASIS_dataset.json').read_text())['registration_val'][0]
        p, t = [torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(str(args.dataset/pair[key]))).astype(np.float32))[None, None].cuda()
                for key in ('moving', 'fixed')]
    else:
        torch.manual_seed(83)
        p = torch.randn(1, 1, *args.shape, device='cuda')
        t = .7*p + .3*torch.randn_like(p)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, shape=list(p.shape),
                  dtype='float32', both_gradients=args.both_gradients,
                  state_version=getattr(ffo, 'cc_tiled_state_version', 1),
                  warmup=args.warmup, repeats=args.repeats, results=[])
    for kind in ('rectangular', 'gaussian'):
        for ants in (False, True):
            for k in args.kernels:
                gc.collect()
                old = measure(p, t, False, kind, k, ants, args.both_gradients, args.warmup, args.repeats)
                new = measure(p, t, True, kind, k, ants, args.both_gradients, args.warmup, args.repeats)
                a, ga, ta = evaluate(p, t, True, kind, k, ants, args.both_gradients)
                b, gb, tb = evaluate(p, t, False, kind, k, ants, args.both_gradients)
                row = dict(kind=kind, ants_gradient=ants, kernel_size=k, fusedcc=new, untiled_fusedcc=old,
                           loss_abs_difference=abs(a-b), pred_gradient=gradient_metrics(ga, gb),
                           speedup=old['total_ms']['median']/new['total_ms']['median'])
                if args.both_gradients:
                    row['target_gradient'] = gradient_metrics(ta, tb)
                report['results'].append(row)
                args.output.write_text(json.dumps(report, indent=2)+'\n')
                print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
