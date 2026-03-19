'''
Ablation: Levenberg-Marquardt tile size sweep on LUMIR.

Sweeps tile_size from 1 to 10 (integer), all other hyperparameters fixed
to the tuned defaults:
  lambda_init=0.006, lambda_increase_factor=1.5, lambda_decrease_factor=0.975

Usage:
  python ablation_tilesize.py --tile_size 1 --output_dir outputs/tilesize_ablation
  # or via run script that loops over 1..10
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from dataset import LUMIRDataset, lumir_collate_fn
from fireants.registration.greedy import GreedyRegistration
import argparse
from time import sleep

import torch
import gc
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np


def dice_scores(moved_seg, fixed_seg, n_labels, eps=1e-5):
    dices = []
    for lab in range(1, n_labels + 1):
        pred = (moved_seg == lab)
        gt   = (fixed_seg == lab)
        intersection = (pred & gt).sum().float()
        union = pred.sum().float() + gt.sum().float()
        dices.append((2.0 * intersection + eps) / (union + eps))
    return torch.stack(dices)


def main(args):
    dataset = LUMIRDataset(data_root=args.data_root, split=args.split)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=lumir_collate_fn)
    print(f"Number of pairs: {len(dataloader)}")
    if len(dataloader) == 0:
        raise ValueError("No pairs found")

    optimizer_params = {
        'lambda_init':            args.lm_lambda_init,
        'lambda_increase_factor': args.lm_lambda_increase,
        'lambda_decrease_factor': args.lm_lambda_decrease,
        'tile_size':              args.tile_size,
    }
    print(f"tile_size: {args.tile_size}")
    print(f"Optimizer params: {optimizer_params}")
    sleep(1)

    all_dice = []
    avg_dice = 0.0
    avg_count = 0

    for batch in tqdm(dataloader):
        if args.num_samples is not None and avg_count >= args.num_samples:
            break

        fixed_img  = batch['fixed_img']
        moving_img = batch['moving_img']
        fixed_seg  = batch['fixed_seg']
        moving_seg = batch['moving_seg']
        pair_id    = batch['pair_id'][0]

        print(f"Pair ID: {pair_id}")

        deform = GreedyRegistration(
            scales=args.deformable_scales,
            iterations=args.deformable_iterations,
            fixed_images=fixed_img,
            moving_images=moving_img,
            loss_type='fusedcc',
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
            cc_kernel_size=args.cc_kernel_size,
            optimizer='levenberg',
            optimizer_lr=args.deformable_lr,
            optimizer_params=optimizer_params,
            max_tolerance_iters=10,
        )
        deform.optimize()

        moved_seg = deform.evaluate(fixed_img, moving_seg).detach()
        fixed_seg_tensor = fixed_seg().detach()
        n_labels = 35

        dice = dice_scores(moved_seg, fixed_seg_tensor, n_labels)
        init_moved = moving_seg().detach()
        init_dice  = dice_scores(init_moved, fixed_seg_tensor, n_labels)

        avg_dice += dice.mean().item()
        avg_count += 1
        print(f"Init Dice: {init_dice.mean().item():.4f}  ->  Dice: {dice.mean().item():.4f}  "
              f"(running avg: {avg_dice / avg_count:.4f})")
        all_dice.append(dice.cpu().numpy())

        del deform, moved_seg, fixed_seg_tensor, init_moved
        torch.cuda.empty_cache()
        gc.collect()

    all_dice = np.stack(all_dice, axis=0)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"tilesize_{args.tile_size}_dice_scores.npy")
    np.save(out_path, all_dice)
    print(f"\nSaved dice scores to {out_path}")
    print(f"Mean Dice over {avg_count} pairs: {all_dice.mean():.4f}")
    print(f"Std:  {all_dice.mean(axis=1).std():.4f}")
    print(f"Min:  {all_dice.mean(axis=1).min():.4f}")
    print(f"Max:  {all_dice.mean(axis=1).max():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LUMIR ablation: Levenberg tile size sweep"
    )
    # data
    parser.add_argument("--data_root", type=str, default="/mnt/rohit_data2/LUMIR-L2R2024")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output_dir", type=str, required=True)
    # registration
    parser.add_argument("--deformable_scales", type=str, default="8,4,2,1")
    parser.add_argument("--deformable_iterations", type=str, default="200,150,100,50")
    parser.add_argument("--deformable_lr", type=float, default=0.75)
    parser.add_argument("--cc_kernel_size", type=int, default=7)
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Limit number of pairs for quick testing")
    # tile size
    parser.add_argument("--tile_size", type=int, required=True,
                        help="Tile size for LM Hessian approximation (1=pointwise)")
    # shared LM hyper-params (tuned defaults)
    parser.add_argument("--lm_lambda_init",     type=float, default=0.006)
    parser.add_argument("--lm_lambda_increase", type=float, default=1.5)
    parser.add_argument("--lm_lambda_decrease", type=float, default=0.975)

    args = parser.parse_args()
    args.deformable_scales     = list(map(int, args.deformable_scales.split(",")))
    args.deformable_iterations = list(map(int, args.deformable_iterations.split(",")))
    main(args)
