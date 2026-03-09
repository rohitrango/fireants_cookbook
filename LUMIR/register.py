'''
LUMIR registration script with ablation on reset_step.
Uses FireANTs generic-label interpolation for nearest-neighbor label warping.
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from dataset import LUMIRDataset, lumir_collate_fn
from fireants.registration.greedy import GreedyRegistration
from fireants.registration.syn import SyNRegistration
import argparse
from time import sleep

import torch
import gc
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np


def dice_scores(moved_seg, fixed_seg, n_labels, eps=1e-5):
    '''
    Compute per-label Dice between two integer-label maps.
    moved_seg, fixed_seg: [B, 1, ...] integer tensors
    Returns tensor of shape [n_labels] (labels 1..n_labels).
    '''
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

    print(f"Setting step to {args.reset_step}")
    sleep(2)

    DeformableRegistration = GreedyRegistration if args.greedy else SyNRegistration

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
        print(f"Registering {batch['fixed_img_path']} -> {batch['moving_img_path']}")
        print(f"Fixed image shape: {fixed_img.shape}, Moving image shape: {moving_img.shape}")

        deform = DeformableRegistration(
            scales=args.deformable_scales,
            iterations=args.deformable_iterations,
            fixed_images=fixed_img,
            moving_images=moving_img,
            loss_type='fusedcc',
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
            cc_kernel_size=args.cc_kernel_size,
            optimizer_lr=args.deformable_lr,
            optimizer_params={'reset_step': args.reset_step},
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

        if args.save_dir is not None:
            os.makedirs(args.save_dir, exist_ok=True)
            save_path = os.path.join(args.save_dir, f"disp_{pair_id}.nii.gz")
            deform.save_as_scipy_transforms(save_path)
            print(f"Saved displacement field to {save_path}")

        del deform, moved_seg, fixed_seg_tensor, init_moved
        torch.cuda.empty_cache()
        gc.collect()

    all_dice = np.stack(all_dice, axis=0)
    os.makedirs(args.output_dir, exist_ok=True)
    tag = f"{'greedy' if args.greedy else 'syn'}_reset_step_{args.reset_step}"
    out_path = os.path.join(args.output_dir, f"{tag}_dice_scores.npy")
    np.save(out_path, all_dice)
    print(f"\nSaved dice scores to {out_path}")
    print(f"Mean Dice over {avg_count} pairs: {all_dice.mean():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LUMIR registration with reset_step ablation")
    parser.add_argument("--data_root", type=str, default="/mnt/rohit_data2/LUMIR-L2R2024")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--deformable_scales", type=str, default="8,4,2,1")
    parser.add_argument("--deformable_iterations", type=str, default="200,150,100,50")
    parser.add_argument("--deformable_lr", type=float, default=0.75)
    parser.add_argument("--cc_kernel_size", type=int, default=7)
    parser.add_argument("--no-greedy", dest="greedy", action="store_false")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Limit number of pairs (for quick testing)")
    # ablation flag
    parser.add_argument("--reset_step", dest="reset_step", action="store_true", default=True,
                        help="Reset Adam step counter when scale changes (default: True)")
    parser.add_argument("--no-reset_step", dest="reset_step", action="store_false",
                        help="Do NOT reset Adam step counter when scale changes")
    parser.add_argument("--save-dir", dest="save_dir", type=str, default=None,
                        help="If set, save displacement fields as disp_<pair_id>.nii.gz for L2R submission")
    args = parser.parse_args()
    args.deformable_scales     = list(map(int, args.deformable_scales.split(",")))
    args.deformable_iterations = list(map(int, args.deformable_iterations.split(",")))
    main(args)
