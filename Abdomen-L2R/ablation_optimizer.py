'''
Ablation: Adam-with-reset vs Levenberg-Marquardt on Abdomen-L2R using Anatomix features.

Pipeline per pair:
  1. MomentsRegistration  (mask-based, scale=2, moments=1)
  2. AffineRegistration   (mask-based, FusedCC, scales=[4,2,1])
  3. GreedyRegistration   (anatomix features, FusedCC, scales=args.deformable_scales)

The only variable between Adam and Levenberg conditions is the deformable optimizer.
All other hyper-parameters (scales, iterations, lr, cc_kernel_size) are identical.

Usage:
  # Adam
  python ablation_optimizer.py --optimizer adam \
      --output_dir outputs/ablation --dataroot /mnt/rohit_data2/Abdomen-L2R

  # Levenberg (default params)
  python ablation_optimizer.py --optimizer levenberg \
      --output_dir outputs/ablation --dataroot /mnt/rohit_data2/Abdomen-L2R

  # Levenberg (recommended LUMIR-tuned params)
  python ablation_optimizer.py --optimizer levenberg \
      --lm_lambda_init 0.01 --lm_lambda_increase 1.8 --lm_lambda_decrease 0.95 \
      --output_dir outputs/ablation --dataroot /mnt/rohit_data2/Abdomen-L2R
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import gc

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import AbdomenMRCTDataset, collate_fn
from anatomix_engine import Engine
from fireants.registration.moments import MomentsRegistration
from fireants.registration.affine import AffineRegistration
from fireants.registration.greedy import GreedyRegistration


LABELS = [1, 2, 3, 4]   # spleen, right kidney, left kidney, liver


def dice_scores(moved_seg, fixed_seg, labels, eps=1e-5):
    '''Compute per-label Dice. Both inputs are integer-label tensors.'''
    dices = []
    for lab in labels:
        pred = (moved_seg == lab)
        gt   = (fixed_seg == lab)
        intersection = (pred & gt).sum().float()
        union = pred.sum().float() + gt.sum().float()
        dices.append((2.0 * intersection + eps) / (union + eps))
    return torch.stack(dices)


def build_optimizer_params(args):
    if args.optimizer == 'adam':
        return 'Adam', {'reset_step': True}
    elif args.optimizer == 'adam-no-reset':
        return 'Adam', {'reset_step': False}
    elif args.optimizer == 'levenberg':
        return 'levenberg', {
            'lambda_init':            args.lm_lambda_init,
            'lambda_increase_factor': args.lm_lambda_increase,
            'lambda_decrease_factor': args.lm_lambda_decrease,
            'tile_size':              args.lm_tile_size,
        }
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")


def main(args):
    dataset    = AbdomenMRCTDataset(args.dataroot)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)
    print(f"Number of pairs: {len(dataloader)}")
    if len(dataloader) == 0:
        raise ValueError("No pairs found")

    engine = Engine("/home/rohitrango/code/anatomix/model-weights/anatomix.pth")

    optimizer_name, optimizer_params = build_optimizer_params(args)
    print(f"Optimizer: {optimizer_name}  params: {optimizer_params}")

    all_dice   = []
    avg_dice   = 0.0
    avg_count  = 0

    for batch in tqdm(dataloader):
        if args.num_samples is not None and avg_count >= args.num_samples:
            break

        fixed_img  = batch['fixed_img']
        moving_img = batch['moving_img']
        fixed_seg  = batch['fixed_seg']
        moving_seg = batch['moving_seg']

        print(f"\nRegistering {batch['fixed_img_path']} -> {batch['moving_img_path']}")
        print(f"Image shape: {fixed_img.shape}")

        # --- Extract Anatomix features ---
        fixed_tensor  = fixed_img.batch_tensor
        moving_tensor = moving_img.batch_tensor
        fixednp   = fixed_tensor[0, 0].cpu().numpy()
        movingnp  = moving_tensor[0, 0].cpu().numpy()

        fixed_features, moving_features = engine.extract_features(fixednp, movingnp)
        fixed_img.batch_tensor  = fixed_features.contiguous()
        moving_img.batch_tensor = moving_features.contiguous()
        print(f"Anatomix feature shape: {fixed_features.shape}")

        # --- Step 1: Moments (mask-based) ---
        moments = MomentsRegistration(
            scale=2,
            fixed_images=batch['fixed_mask'],
            moving_images=batch['moving_mask'],
            moments=1,
        )
        moments.optimize()

        # --- Step 2: Affine (mask-based) ---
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

        # --- Step 3: Deformable (anatomix features, chosen optimizer) ---
        fac = 2
        deform = GreedyRegistration(
            scales=args.deformable_scales,
            iterations=args.deformable_iterations,
            fixed_images=fixed_img,
            moving_images=moving_img,
            loss_type='fusedcc',
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
            init_affine=affine.get_affine_matrix(),
            cc_kernel_size=args.cc_kernel_size,
            optimizer=optimizer_name,
            optimizer_lr=args.deformable_lr,
            optimizer_params=optimizer_params,
            max_tolerance_iters=20,
            smooth_grad_sigma=1.0 * fac,
            smooth_warp_sigma=0.5 * fac,
        )
        deform.optimize()

        # --- Evaluate ---
        # Segmentation is a single-channel integer label map (values 0-4).
        # Do NOT use max(dim=1).indices — that argmaxes over the single channel
        # and always returns 0, making all label checks trivially empty.
        moved_seg        = deform.evaluate(fixed_img, moving_seg).detach()
        fixed_seg_tensor = fixed_seg().detach()
        init_moved       = moving_seg().detach()

        init_dice = dice_scores(init_moved,  fixed_seg_tensor, LABELS)
        dice      = dice_scores(moved_seg,   fixed_seg_tensor, LABELS)

        avg_dice  += dice.mean().item()
        avg_count += 1
        print(f"Init Dice: {init_dice.mean().item():.4f}  ->  Dice: {dice.mean().item():.4f}  "
              f"(running avg: {avg_dice / avg_count:.4f})")
        print(f"Per-label: {[f'{d:.4f}' for d in dice.cpu().tolist()]}")
        all_dice.append(dice.cpu().numpy())

        del deform, moved_seg, fixed_seg_tensor, init_moved
        torch.cuda.empty_cache()
        gc.collect()

    all_dice = np.stack(all_dice, axis=0)   # [N, 4]
    os.makedirs(args.output_dir, exist_ok=True)
    tag      = f"greedy_{args.optimizer}"
    out_path = os.path.join(args.output_dir, f"{tag}_dice_scores.npy")
    np.save(out_path, all_dice)

    print(f"\nSaved dice scores -> {out_path}")
    print(f"Mean Dice over {avg_count} pairs: {all_dice.mean():.4f}")
    print(f"Std:  {all_dice.mean(axis=1).std():.4f}")
    print(f"Min:  {all_dice.mean(axis=1).min():.4f}")
    print(f"Max:  {all_dice.mean(axis=1).max():.4f}")
    print(f"Per-label mean: {all_dice.mean(axis=0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Abdomen-L2R ablation: Adam-with-reset vs Levenberg-Marquardt (Anatomix features)"
    )
    # data
    parser.add_argument("--dataroot",  type=str, default="/mnt/rohit_data2/Abdomen-L2R")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Limit number of pairs for quick testing")
    # affine pre-alignment
    parser.add_argument("--affine_scales",     type=str, default="4,2,1")
    parser.add_argument("--affine_iterations", type=str, default="200,100,30")
    # deformable
    parser.add_argument("--deformable_scales",     type=str,  default="6,4,2,1")
    parser.add_argument("--deformable_iterations", type=str,  default="200,200,100,20")
    parser.add_argument("--deformable_lr",         type=float, default=0.5)
    parser.add_argument("--cc_kernel_size",        type=int,   default=11)
    # optimizer choice
    parser.add_argument(
        "--optimizer", type=str, default="adam",
        choices=["adam", "adam-no-reset", "levenberg"],
        help=(
            "adam          : WarpAdam with reset_step=True\n"
            "adam-no-reset : WarpAdam with reset_step=False\n"
            "levenberg     : WarpLevenbergMarquardt"
        ),
    )
    # Levenberg hyper-params
    parser.add_argument("--lm_lambda_init",     type=float, default=0.1)
    parser.add_argument("--lm_lambda_increase", type=float, default=5.0)
    parser.add_argument("--lm_lambda_decrease", type=float, default=0.7)
    parser.add_argument("--lm_tile_size",       type=int,   default=1)

    args = parser.parse_args()
    args.affine_scales         = list(map(int, args.affine_scales.split(",")))
    args.affine_iterations     = list(map(int, args.affine_iterations.split(",")))
    args.deformable_scales     = list(map(int, args.deformable_scales.split(",")))
    args.deformable_iterations = list(map(int, args.deformable_iterations.split(",")))
    main(args)
