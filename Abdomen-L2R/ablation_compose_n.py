'''
Ablation: Adam or SGD optimizer with varying compose_n (1..N) on Abdomen-L2R.

Pipeline per pair:
  1. MomentsRegistration  (mask-based, scale=2, moments=1)
  2. AffineRegistration   (mask-based, FusedCC, scales=[4,2,1])
  3. GreedyRegistration   (FusedMI on raw normalised images, scales=[6,4,2,1])
     → compose_n is applied only in the deformable step.

Note: Anatomix feature extraction is skipped (TF/NumPy incompatibility in current env).
FusedMI (mutual information) is used instead — appropriate for cross-modal MR↔CT.

Evaluation split: "cross" (48 pairs — canonical eval, matches LOGBOOK Exp 1/3).
Metric: Mean Dice (4 labels: spleen, R-kidney, L-kidney, liver), higher is better.
n=1 recovers the standard single-step update.
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import gc

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import AbdomenMRCTDataset, collate_fn
from fireants.registration.moments import MomentsRegistration
from fireants.registration.affine import AffineRegistration
from fireants.registration.greedy import GreedyRegistration


LABELS = [1, 2, 3, 4]   # spleen, right kidney, left kidney, liver


def dice_scores(moved_seg, fixed_seg, labels, eps=1e-5):
    dices = []
    for lab in labels:
        pred = (moved_seg == lab)
        gt   = (fixed_seg == lab)
        intersection = (pred & gt).sum().float()
        union = pred.sum().float() + gt.sum().float()
        dices.append((2.0 * intersection + eps) / (union + eps))
    return torch.stack(dices)


def main(args):
    dataset    = AbdomenMRCTDataset(args.dataroot, split=args.split)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)
    print(f"Number of pairs: {len(dataloader)}")
    if len(dataloader) == 0:
        raise ValueError("No pairs found")

    effective_lr = args.deformable_lr / args.compose_n if args.scale_lr else args.deformable_lr
    if args.optimizer == 'adam':
        optimizer_params = {'reset_step': True, 'compose_n': args.compose_n}
    else:  # sgd
        optimizer_params = {'compose_n': args.compose_n}
    print(f"optimizer={args.optimizer}  compose_n={args.compose_n}  "
          f"effective_lr={effective_lr:.6f}  optimizer_params={optimizer_params}")

    all_dice  = []
    avg_dice  = 0.0
    avg_count = 0

    for batch in tqdm(dataloader):
        if args.num_samples is not None and avg_count >= args.num_samples:
            break

        fixed_img  = batch['fixed_img']
        moving_img = batch['moving_img']
        fixed_seg  = batch['fixed_seg']
        moving_seg = batch['moving_seg']

        print(f"\nRegistering {batch['fixed_img_path']} -> {batch['moving_img_path']}")

        # --- Step 1: Moments (mask-based) ---
        moments = MomentsRegistration(
            scale=2,
            fixed_images=batch['fixed_mask'],
            moving_images=batch['moving_mask'],
            moments=1,
        )
        moments.optimize()

        # --- Step 2: Affine (mask-based, FusedCC) ---
        affine = AffineRegistration(
            scales=args.affine_scales,
            iterations=args.affine_iterations,
            fixed_images=batch['fixed_mask'],
            moving_images=batch['moving_mask'],
            loss_type='fusedcc',
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
            cc_kernel_size=9,
            optimizer_lr=3e-2,
            max_tolerance_iters=20,
            init_rigid=moments.get_affine_init(),
        )
        affine.optimize()

        # --- Step 3: Deformable (raw normalised images, FusedMI, chosen optimizer + compose_n) ---
        fac = 2
        deform = GreedyRegistration(
            scales=args.deformable_scales,
            iterations=args.deformable_iterations,
            fixed_images=fixed_img,
            moving_images=moving_img,
            loss_type='fusedmi',
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
            init_affine=affine.get_affine_matrix(),
            cc_kernel_size=args.cc_kernel_size,
            optimizer=args.optimizer,
            optimizer_lr=effective_lr,
            optimizer_params=optimizer_params,
            max_tolerance_iters=20,
            smooth_grad_sigma=1.0 * fac,
            smooth_warp_sigma=0.5 * fac,
        )
        deform.optimize()

        # --- Evaluate ---
        moved_seg        = deform.evaluate(fixed_img, moving_seg).detach()
        fixed_seg_tensor = fixed_seg().detach()
        init_moved       = moving_seg().detach()

        init_dice = dice_scores(init_moved,  fixed_seg_tensor, LABELS)
        dice      = dice_scores(moved_seg,   fixed_seg_tensor, LABELS)

        avg_dice  += dice.mean().item()
        avg_count += 1
        print(f"Init Dice: {init_dice.mean().item():.4f}  ->  Dice: {dice.mean().item():.4f}  "
              f"(running avg: {avg_dice / avg_count:.4f})")
        all_dice.append(dice.cpu().numpy())

        del deform, moved_seg, fixed_seg_tensor, init_moved, moments, affine
        torch.cuda.empty_cache()
        gc.collect()

    all_dice = np.stack(all_dice, axis=0)   # [N, 4]
    os.makedirs(args.output_dir, exist_ok=True)
    tag = args.tag if args.tag else \
        f"{args.optimizer}_compose_n{args.compose_n}{'_scalelr' if args.scale_lr else ''}"
    out_path = os.path.join(args.output_dir, f"{tag}_dice_scores.npy")
    np.save(out_path, all_dice)
    print(f"\nSaved dice scores to {out_path}")
    print(f"Mean Dice over {avg_count} pairs: {all_dice.mean():.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Abdomen-L2R ablation: Adam/SGD compose_n (1..N)"
    )
    # data
    parser.add_argument('--dataroot',   type=str, default='/mnt/rohit_data2/Abdomen-L2R')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--split',      type=str, default='cross',
                        choices=['val', 'train', 'all', 'cross'],
                        help='Dataset split (default: cross = 48 pairs, canonical eval)')
    parser.add_argument('--num_samples', type=int, default=None)
    # affine pre-alignment
    parser.add_argument('--affine_scales',     type=str, default='4,2,1')
    parser.add_argument('--affine_iterations', type=str, default='200,100,30')
    # deformable — defaults match LOGBOOK Exp 1 best config
    parser.add_argument('--deformable_scales',     type=str,   default='6,4,2,1')
    parser.add_argument('--deformable_iterations', type=str,   default='200,200,100,20')
    parser.add_argument('--deformable_lr',         type=float, default=0.5)
    parser.add_argument('--cc_kernel_size',        type=int,   default=11)
    # optimizer / compose_n
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'],
                        help='Optimizer to use (adam or sgd)')
    parser.add_argument('--compose_n', type=int, default=1,
                        help='Number of self-compositions of the update step (1 = standard)')
    parser.add_argument('--scale_lr', action='store_true', default=False,
                        help='Divide lr by compose_n to keep effective step size constant')
    parser.add_argument('--tag', type=str, default=None,
                        help='Output file tag (default: {optimizer}_compose_n{N}[_scalelr])')

    args = parser.parse_args()
    args.affine_scales         = list(map(int, args.affine_scales.split(',')))
    args.affine_iterations     = list(map(int, args.affine_iterations.split(',')))
    args.deformable_scales     = list(map(int, args.deformable_scales.split(',')))
    args.deformable_iterations = list(map(int, args.deformable_iterations.split(',')))
    main(args)
