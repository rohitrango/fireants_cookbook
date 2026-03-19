'''
Grid search over loss_tolerance_ratio and lambda_max for the rejection mechanism on LUMIR.

Base config (Exp 3/4 tuned): lambda_init=0.01, lambda_increase_factor=1.5,
  lambda_decrease_factor=0.975, tile_size=1
Condition: rejection=True across all grid configs.

Grid:
  loss_tolerance_ratio : [0.25, 0.5, 1.0, 2.0, 5.0]
  lambda_max           : [0.1, 0.5, 1.0, 2.0, None (no cap)]

Each config runs on --n_pairs pairs (default 10, proxy subset for speed).
Results saved to --output_dir as a CSV summary and per-config .npy dice files.
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import csv
import gc
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import LUMIRDataset, lumir_collate_fn
from fireants.registration.greedy import GreedyRegistration


def dice_scores(moved_seg, fixed_seg, n_labels, eps=1e-5):
    dices = []
    for lab in range(1, n_labels + 1):
        pred = (moved_seg == lab)
        gt   = (fixed_seg == lab)
        intersection = (pred & gt).sum().float()
        union = pred.sum().float() + gt.sum().float()
        dices.append((2.0 * intersection + eps) / (union + eps))
    return torch.stack(dices)


def evaluate_config(dataloader, n_pairs, scales, iterations, lr, cc_kernel_size,
                    lm_params):
    all_dice = []
    count = 0
    for batch in dataloader:
        if count >= n_pairs:
            break
        fixed_img  = batch['fixed_img']
        moving_img = batch['moving_img']
        fixed_seg  = batch['fixed_seg']
        moving_seg = batch['moving_seg']

        deform = GreedyRegistration(
            scales=scales,
            iterations=iterations,
            fixed_images=fixed_img,
            moving_images=moving_img,
            loss_type='fusedcc',
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
            cc_kernel_size=cc_kernel_size,
            optimizer='levenberg',
            optimizer_lr=lr,
            optimizer_params=lm_params,
            max_tolerance_iters=10,
        )
        deform.optimize()

        moved_seg        = deform.evaluate(fixed_img, moving_seg).detach()
        fixed_seg_tensor = fixed_seg().detach()
        dice = dice_scores(moved_seg, fixed_seg_tensor, n_labels=35)
        all_dice.append(dice.cpu().numpy())
        count += 1

        del deform, moved_seg, fixed_seg_tensor
        torch.cuda.empty_cache()
        gc.collect()

    return np.stack(all_dice, axis=0)   # [n_pairs, 35]


def main(args):
    dataset    = LUMIRDataset(data_root=args.data_root, split=args.split)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=lumir_collate_fn)
    print(f"Dataset: {len(dataset)} pairs  (using first {args.n_pairs})")

    scales     = list(map(int, args.deformable_scales.split(',')))
    iterations = list(map(int, args.deformable_iterations.split(',')))

    # Build grid
    tol_values = [0.25, 0.5, 1.0, 2.0, 5.0]
    cap_values = [0.1, 0.5, 1.0, 2.0, None]   # None = no cap

    os.makedirs(args.output_dir, exist_ok=True)

    results = []   # list of dicts for CSV

    configs = list(itertools.product(tol_values, cap_values))
    print(f"Running {len(configs)} configs × {args.n_pairs} pairs each\n")

    for tol, cap in configs:
        cap_str = str(cap) if cap is not None else 'inf'
        tag = f'tol{tol}_cap{cap_str}'
        print(f'--- {tag} ---')

        lm_params = {
            'lambda_init':            args.lm_lambda_init,
            'lambda_increase_factor': args.lm_lambda_increase,
            'lambda_decrease_factor': args.lm_lambda_decrease,
            'tile_size':              args.lm_tile_size,
            'rejection':              True,
            'loss_tolerance_ratio':   tol,
            'lambda_max':             cap,
        }

        all_dice = evaluate_config(
            dataloader, args.n_pairs, scales, iterations,
            args.deformable_lr, args.cc_kernel_size, lm_params,
        )

        npy_path = os.path.join(args.output_dir, f'{tag}_dice.npy')
        np.save(npy_path, all_dice)

        mean_dice = all_dice.mean()
        std_dice  = all_dice.mean(axis=1).std()
        min_dice  = all_dice.mean(axis=1).min()
        max_dice  = all_dice.mean(axis=1).max()
        print(f'  mean={mean_dice:.4f}  std={std_dice:.4f}  '
              f'min={min_dice:.4f}  max={max_dice:.4f}')

        results.append({
            'loss_tolerance_ratio': tol,
            'lambda_max':           cap_str,
            'mean_dice':            round(mean_dice, 4),
            'std_dice':             round(std_dice, 4),
            'min_dice':             round(min_dice, 4),
            'max_dice':             round(max_dice, 4),
        })

    # Write CSV summary
    csv_path = os.path.join(args.output_dir, 'grid_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f'\nSaved CSV summary to {csv_path}')

    # Print sorted summary table
    results_sorted = sorted(results, key=lambda r: r['mean_dice'], reverse=True)
    print('\n=== Top 10 configs by mean Dice ===')
    print(f"{'tol':>6}  {'cap':>6}  {'mean':>7}  {'std':>7}  {'min':>7}  {'max':>7}")
    print('-' * 50)
    for r in results_sorted[:10]:
        print(f"{r['loss_tolerance_ratio']:>6}  {r['lambda_max']:>6}  "
              f"{r['mean_dice']:>7.4f}  {r['std_dice']:>7.4f}  "
              f"{r['min_dice']:>7.4f}  {r['max_dice']:>7.4f}")

    # Also save JSON for easy postprocessing
    json_path = os.path.join(args.output_dir, 'grid_results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Saved JSON summary to {json_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='LUMIR: grid search over rejection hyperparameters'
    )
    parser.add_argument('--data_root',    type=str, default='/mnt/rohit_data2/LUMIR-L2R2024')
    parser.add_argument('--split',        type=str, default='val')
    parser.add_argument('--output_dir',   type=str, required=True)
    parser.add_argument('--n_pairs',      type=int, default=10,
                        help='Number of pairs to evaluate per config (proxy subset)')
    # registration
    parser.add_argument('--deformable_scales',     type=str,   default='8,4,2,1')
    parser.add_argument('--deformable_iterations', type=str,   default='200,150,100,50')
    parser.add_argument('--deformable_lr',         type=float, default=0.75)
    parser.add_argument('--cc_kernel_size',        type=int,   default=7)
    # base LM hyper-params (tuned defaults from Exp 3/4)
    parser.add_argument('--lm_lambda_init',     type=float, default=0.01)
    parser.add_argument('--lm_lambda_increase', type=float, default=1.5)
    parser.add_argument('--lm_lambda_decrease', type=float, default=0.975)
    parser.add_argument('--lm_tile_size',       type=int,   default=1)

    args = parser.parse_args()
    main(args)
