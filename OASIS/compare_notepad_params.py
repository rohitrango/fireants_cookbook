'''
Optimizer comparison using notepad-style registration parameters on OASIS.

Runs three conditions back-to-back on the full test set:
  1. Adam (reset_step=True)
  2. Levenberg — default lambda params (from WarpLevenbergMarquardt.__init__)
  3. Levenberg — tuned lambda params (best config from Exp 3 / tune_levenberg_tile1)

Registration settings taken from notepad/levenberg/run_levenberg_oasis.py:
  scales=[4,2,1], iterations=[200,100,100], cc_kernel_size=11,
  smooth_warp_sigma=0.25, smooth_grad_sigma=0.5

All other settings kept from cookbook/OASIS (GreedyRegistration, fusedcc loss,
  lr=0.75, max_tolerance_iters=10, tile_size=1).

Usage:
  python compare_notepad_params.py --output_dir outputs/compare_notepad_params
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import gc
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import OASISDataset, oasis_collate_fn
from fireants.registration.greedy import GreedyRegistration


# ---------------------------------------------------------------------------
# Levenberg configs
# ---------------------------------------------------------------------------
LEVENBERG_DEFAULT = {
    'lambda_init':            1e-2,
    'lambda_increase_factor': 1.5,
    'lambda_decrease_factor': 0.975,
    'tile_size':              1,
}

LEVENBERG_TUNED = {
    'lambda_init':            0.00101,
    'lambda_increase_factor': 1.455,
    'lambda_decrease_factor': 0.997,
    'tile_size':              1,
}

CONDITIONS = [
    ('adam',              {'reset_step': True},   'Adam (reset_step=True)'),
    ('levenberg',         LEVENBERG_DEFAULT,       'Levenberg (default)'),
    ('levenberg',         LEVENBERG_TUNED,         'Levenberg (tuned, Exp3)'),
]


def dice_scores(moved_seg, fixed_seg, n_labels, eps=1e-5):
    dices = []
    for lab in range(1, n_labels + 1):
        pred = (moved_seg == lab)
        gt   = (fixed_seg == lab)
        intersection = (pred & gt).sum().float()
        union = pred.sum().float() + gt.sum().float()
        dices.append((2.0 * intersection + eps) / (union + eps))
    return torch.stack(dices)


def run_condition(dataloader, optimizer_name, optimizer_params, reg_kwargs, n_labels):
    all_dice = []
    running_sum = 0.0

    for idx, batch in enumerate(tqdm(dataloader, desc=optimizer_name)):
        fixed_img  = batch['fixed_img']
        moving_img = batch['moving_img']
        fixed_seg  = batch['fixed_seg']
        moving_seg = batch['moving_seg']

        deform = GreedyRegistration(
            fixed_images=fixed_img,
            moving_images=moving_img,
            optimizer=optimizer_name,
            optimizer_params=optimizer_params,
            **reg_kwargs,
        )
        deform.optimize()

        moved_seg        = deform.evaluate(fixed_img, moving_seg).detach()
        fixed_seg_tensor = fixed_seg().detach()

        dice = dice_scores(moved_seg, fixed_seg_tensor, n_labels)
        mean_dice = dice.mean().item()
        all_dice.append(mean_dice)
        running_sum += mean_dice
        print(f"  Pair {idx+1}: Dice={mean_dice:.4f}  running avg={running_sum/(idx+1):.4f}")

        del deform, moved_seg, fixed_seg_tensor
        torch.cuda.empty_cache()
        gc.collect()

    return np.array(all_dice)


def main():
    parser = argparse.ArgumentParser(description='OASIS optimizer comparison with notepad-style params')
    parser.add_argument('--csv_path',   type=str, default='/mnt/rohit_data2/neurite-OASIS/test_subjects.csv')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--num_samples', type=int, default=None,
                        help='Limit number of pairs (for quick testing)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Registration params: notepad scales/iters/kernel/smoothing, cookbook loss/lr
    reg_kwargs = dict(
        scales=[4, 2, 1],
        iterations=[200, 100, 100],
        loss_type='fusedcc',
        loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
        cc_kernel_size=11,
        optimizer_lr=0.75,
        smooth_warp_sigma=0.25,
        smooth_grad_sigma=0.5,
        max_tolerance_iters=10,
    )

    dataset    = OASISDataset(csv_path=args.csv_path)
    n_labels   = OASISDataset.N_LABELS
    results    = {}

    for optimizer_name, optimizer_params, label in CONDITIONS:
        print(f'\n{"="*60}')
        print(f'Condition: {label}')
        print(f'  optimizer_params: {optimizer_params}')
        print(f'{"="*60}')

        dataset    = OASISDataset(csv_path=args.csv_path)
        dataloader = DataLoader(dataset, batch_size=1, collate_fn=oasis_collate_fn)
        if args.num_samples is not None:
            from itertools import islice
            dataloader = list(islice(dataloader, args.num_samples))

        dice_arr = run_condition(dataloader, optimizer_name, optimizer_params, reg_kwargs, n_labels)

        tag = label.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '').replace(',', '')
        np.save(os.path.join(args.output_dir, f'{tag}_dice.npy'), dice_arr)
        results[label] = dice_arr
        print(f'  Mean={dice_arr.mean():.4f}  Std={dice_arr.std():.4f}  '
              f'Min={dice_arr.min():.4f}  Max={dice_arr.max():.4f}')

    # Summary table
    print(f'\n{"="*60}')
    print('SUMMARY')
    print(f'{"="*60}')
    print(f'{"Condition":<35} {"Mean":>7} {"Std":>7} {"Min":>7} {"Max":>7}')
    print('-' * 65)
    for label, dice_arr in results.items():
        print(f'{label:<35} {dice_arr.mean():>7.4f} {dice_arr.std():>7.4f} '
              f'{dice_arr.min():>7.4f} {dice_arr.max():>7.4f}')

    # Save summary JSON
    summary = {label: {'mean': float(d.mean()), 'std': float(d.std()),
                        'min': float(d.min()), 'max': float(d.max()),
                        'per_pair': d.tolist()}
               for label, d in results.items()}
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nSaved summary to {args.output_dir}/summary.json')


if __name__ == '__main__':
    main()
