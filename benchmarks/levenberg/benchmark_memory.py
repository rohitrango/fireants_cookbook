'''
Benchmark: Adam vs Levenberg optimizer memory and runtime comparison.

Creates random N^3 volumes (N in 64..512) and runs GreedyRegistration with each optimizer.
Measures peak GPU memory and wall-clock time. Results saved to CSV.
'''
import gc
import os
import time
import csv
import argparse

import numpy as np
import torch
import SimpleITK as sitk

from fireants.io.image import Image, BatchedImages
from fireants.registration.greedy import GreedyRegistration


SCALES     = [4, 2, 1]
ITERATIONS = [100, 50, 25]
MAX_TOL    = 200
LR         = 0.75

ADAM_PARAMS = {
    'reset_step': True,
}
LEVENBERG_PARAMS = {
    'tile_size': 1,
}


def make_batched_images(N: int, device: str = 'cuda') -> BatchedImages:
    '''Create a BatchedImages from a random N^3 volume.'''
    arr = np.random.rand(N, N, N).astype(np.float32)
    itk_img = sitk.GetImageFromArray(arr)
    img = Image(itk_img, device=device)
    return BatchedImages([img])


def run_one(N: int, optimizer: str, device: str = 'cuda'):
    '''
    Run GreedyRegistration for a single (N, optimizer) configuration.
    Returns (peak_memory_MB, elapsed_sec) or (None, None) on OOM.
    '''
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(device)
    print(f'Peak memory after reset: {torch.cuda.max_memory_allocated(device) / (1024 ** 2)} MB')

    try:
        fixed  = make_batched_images(N, device)
        moving = make_batched_images(N, device)

        opt_params = ADAM_PARAMS if optimizer == 'adam' else LEVENBERG_PARAMS

        reg = GreedyRegistration(
            scales=SCALES,
            iterations=ITERATIONS,
            fixed_images=fixed,
            moving_images=moving,
            optimizer=optimizer,
            optimizer_lr=LR,
            optimizer_params=opt_params,
            loss_type='fusedcc',
            max_tolerance_iters=MAX_TOL,
        )

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        reg.optimize()
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        peak_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 2)  # MB
        elapsed  = t1 - t0

        del reg, fixed, moving
        torch.cuda.empty_cache()
        gc.collect()

        return peak_mem, elapsed

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gc.collect()
        return None, None


def main(args):
    device = args.device
    sizes = list(range(args.n_min, args.n_max + 1, args.n_step))
    optimizers = ['adam', 'levenberg']

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    rows = []
    header = ['N', 'optimizer', 'peak_memory_MB', 'elapsed_sec']

    for N in sizes:
        for opt in optimizers:
            print(f'[N={N:4d}  opt={opt:10s}] ', end='', flush=True)
            mem, elapsed = run_one(N, opt, device)
            time.sleep(2)
            if mem is None:
                print('OOM')
            else:
                print(f'mem={mem:.1f} MB   time={elapsed:.2f}s')
            rows.append({'N': N, 'optimizer': opt,
                         'peak_memory_MB': mem, 'elapsed_sec': elapsed})

    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    print(f'\nResults saved to {args.output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Adam vs Levenberg memory/runtime benchmark')
    parser.add_argument('--n-min',  type=int, default=64,   help='Smallest cube side length')
    parser.add_argument('--n-max',  type=int, default=512,  help='Largest cube side length')
    parser.add_argument('--n-step', type=int, default=64,   help='Step between sizes')
    parser.add_argument('--output', type=str,
                        default=os.path.join(os.path.dirname(__file__), 'results', 'benchmark.csv'))
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    main(args)
