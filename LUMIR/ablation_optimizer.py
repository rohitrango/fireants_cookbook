'''
Ablation: Adam-with-reset vs Levenberg-Marquardt optimizer on LUMIR.

Two conditions:
  --optimizer adam       uses WarpAdam with reset_step=True (resets momentum at each scale)
  --optimizer levenberg  uses WarpLevenbergMarquardt

All other hyper-parameters (scales, iterations, lr, cc kernel size) are kept identical
so the only variable is the optimizer choice.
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


def build_optimizer_params(args):
    '''Return the optimizer name and optimizer_params dict for the chosen condition.'''
    if args.optimizer == 'adam':
        return 'Adam', {'reset_step': True}
    elif args.optimizer == 'adam-no-reset':
        return 'Adam', {'reset_step': False}
    elif args.optimizer == 'levenberg':
        li = args.lm_lambda_init
        li = float(li) if li.lower() != 'auto' else 'auto'
        lm_params = {
            'lambda_init': li,
            'lambda_increase_factor': args.lm_lambda_increase,
            'lambda_decrease_factor': args.lm_lambda_decrease,
            'tile_size': args.lm_tile_size,
            'scaledown': args.lm_scaledown,
            'multiply_jacobian': args.lm_multiply_jacobian,
        }
        return 'levenberg', lm_params
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")


def main(args):
    dataset = LUMIRDataset(data_root=args.data_root, split=args.split)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=lumir_collate_fn)
    print(f"Number of pairs: {len(dataloader)}")
    if len(dataloader) == 0:
        raise ValueError("No pairs found")

    optimizer_name, optimizer_params = build_optimizer_params(args)
    print(f"Optimizer: {optimizer_name}  params: {optimizer_params}")
    sleep(1)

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
        print(f"Fixed: {batch['fixed_img_path']}  Moving: {batch['moving_img_path']}")

        deform = DeformableRegistration(
            scales=args.deformable_scales,
            iterations=args.deformable_iterations,
            fixed_images=fixed_img,
            moving_images=moving_img,
            loss_type='fusedcc',
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
            cc_kernel_size=args.cc_kernel_size,
            optimizer=optimizer_name,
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
    reg_tag = 'greedy' if args.greedy else 'syn'
    tag = args.tag if args.tag else f"{reg_tag}_{args.optimizer}"
    out_path = os.path.join(args.output_dir, f"{tag}_dice_scores.npy")
    np.save(out_path, all_dice)
    print(f"\nSaved dice scores to {out_path}")
    print(f"Mean Dice over {avg_count} pairs: {all_dice.mean():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LUMIR ablation: Adam-with-reset vs Levenberg-Marquardt optimizer"
    )
    # data
    parser.add_argument("--data_root", type=str, default="/mnt/rohit_data2/LUMIR-L2R2024")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default=None,
                        help="If set, save displacement fields as disp_<pair_id>.nii.gz")
    # registration
    parser.add_argument("--deformable_scales", type=str, default="8,4,2,1")
    parser.add_argument("--deformable_iterations", type=str, default="200,150,100,50")
    parser.add_argument("--deformable_lr", type=float, default=0.75)
    parser.add_argument("--cc_kernel_size", type=int, default=7)
    parser.add_argument("--no-greedy", dest="greedy", action="store_false")
    parser.set_defaults(greedy=True)
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Limit number of pairs for quick testing")
    # optimizer choice
    parser.add_argument(
        "--optimizer", type=str, default="adam",
        choices=["adam", "adam-no-reset", "levenberg"],
        help=(
            "adam          : WarpAdam with reset_step=True (resets momentum at each scale)\n"
            "adam-no-reset : WarpAdam with reset_step=False\n"
            "levenberg     : WarpLevenbergMarquardt"
        ),
    )
    # Levenberg-Marquardt hyper-params (only used when --optimizer levenberg)
    parser.add_argument("--lm_lambda_init", type=str, default="0.1",
                        help="Initial damping value, or 'auto' to derive from gradient norm")
    parser.add_argument("--lm_lambda_increase", type=float, default=5.0)
    parser.add_argument("--lm_lambda_decrease", type=float, default=0.7)
    parser.add_argument("--lm_tile_size", type=int, default=1)
    parser.add_argument("--lm_scaledown", action="store_true", default=False,
                        help="Scale gradient even when norm < 1 (Levenberg scaledown=True)")
    parser.add_argument("--lm_multiply_jacobian", action="store_true", default=False,
                        help="Augment gradient with warp-field Jacobian before LM step")
    parser.add_argument("--tag", type=str, default=None,
                        help="Output file tag (default: {reg}_{optimizer})")

    args = parser.parse_args()
    args.deformable_scales     = list(map(int, args.deformable_scales.split(",")))
    args.deformable_iterations = list(map(int, args.deformable_iterations.split(",")))
    main(args)
