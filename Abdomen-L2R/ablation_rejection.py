'''
Ablation: Levenberg-Marquardt without rejection vs with rejection on Abdomen-L2R.

Two conditions:
  --condition levenberg           standard LM (rejection=False)
  --condition levenberg-rejection LM with rejection=True

Base LM params use the tuned defaults from Exp 1 (lambda_init=0.01, increase=1.8, decrease=0.95, tile_size=1).
Rejection params: loss_tolerance_ratio=1.0, lambda_max=1.0.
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
from anatomix_engine import Engine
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


def build_optimizer_params(args):
    base = {
        'lambda_init':            args.lm_lambda_init,
        'lambda_increase_factor': args.lm_lambda_increase,
        'lambda_decrease_factor': args.lm_lambda_decrease,
        'tile_size':              args.lm_tile_size,
    }
    if args.condition == 'levenberg-rejection':
        base['rejection'] = True
        base['loss_tolerance_ratio'] = args.loss_tolerance_ratio
        base['lambda_max'] = args.lambda_max
    else:
        base['rejection'] = False
    return 'levenberg', base


def main(args):
    dataset    = AbdomenMRCTDataset(args.dataroot, split=args.split)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)
    print(f"Number of pairs: {len(dataloader)}")
    if len(dataloader) == 0:
        raise ValueError("No pairs found")

    engine = Engine("/home/rohitrango/code/anatomix/model-weights/anatomix.pth")

    optimizer_name, optimizer_params = build_optimizer_params(args)
    print(f"Condition: {args.condition}")
    print(f"Optimizer: {optimizer_name}  params: {optimizer_params}")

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

        # --- Extract Anatomix features ---
        fixed_tensor  = fixed_img.batch_tensor
        moving_tensor = moving_img.batch_tensor
        fixednp  = fixed_tensor[0, 0].cpu().numpy()
        movingnp = moving_tensor[0, 0].cpu().numpy()

        fixed_features, moving_features = engine.extract_features(fixednp, movingnp)
        fixed_img.batch_tensor  = fixed_features.contiguous()
        moving_img.batch_tensor = moving_features.contiguous()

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

        # --- Step 3: Deformable ---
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

    all_dice = np.stack(all_dice, axis=0)
    os.makedirs(args.output_dir, exist_ok=True)
    tag = args.tag if args.tag else args.condition
    out_path = os.path.join(args.output_dir, f"{tag}_dice_scores.npy")
    np.save(out_path, all_dice)
    print(f"\nSaved dice scores to {out_path}")
    print(f"Mean Dice over {avg_count} pairs: {all_dice.mean():.4f}")
    print(f"Std:  {all_dice.mean(axis=1).std():.4f}")
    print(f"Min:  {all_dice.mean(axis=1).min():.4f}")
    print(f"Max:  {all_dice.mean(axis=1).max():.4f}")
    print(f"Per-label mean: {all_dice.mean(axis=0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Abdomen-L2R ablation: Levenberg without vs with rejection"
    )
    # data
    parser.add_argument("--dataroot",    type=str, default="/mnt/rohit_data2/Abdomen-L2R")
    parser.add_argument("--output_dir",  type=str, required=True)
    parser.add_argument("--split",       type=str, default="cross",
                        choices=["val", "train", "all", "cross"])
    parser.add_argument("--num_samples", type=int, default=None)
    # affine pre-alignment
    parser.add_argument("--affine_scales",     type=str, default="4,2,1")
    parser.add_argument("--affine_iterations", type=str, default="200,100,30")
    # deformable
    parser.add_argument("--deformable_scales",     type=str,   default="6,4,2,1")
    parser.add_argument("--deformable_iterations", type=str,   default="200,200,100,20")
    parser.add_argument("--deformable_lr",         type=float, default=0.5)
    parser.add_argument("--cc_kernel_size",        type=int,   default=11)
    # condition
    parser.add_argument(
        "--condition", type=str, default="levenberg",
        choices=["levenberg", "levenberg-rejection"],
    )
    # shared LM hyper-params (tuned defaults from Exp 1)
    parser.add_argument("--lm_lambda_init",     type=float, default=0.01)
    parser.add_argument("--lm_lambda_increase", type=float, default=1.8)
    parser.add_argument("--lm_lambda_decrease", type=float, default=0.95)
    parser.add_argument("--lm_tile_size",       type=int,   default=1)
    # rejection-specific
    parser.add_argument("--loss_tolerance_ratio", type=float, default=1.0)
    parser.add_argument("--lambda_max",           type=float, default=1.0)
    parser.add_argument("--tag", type=str, default=None)

    args = parser.parse_args()
    args.affine_scales         = list(map(int, args.affine_scales.split(",")))
    args.affine_iterations     = list(map(int, args.affine_iterations.split(",")))
    args.deformable_scales     = list(map(int, args.deformable_scales.split(",")))
    args.deformable_iterations = list(map(int, args.deformable_iterations.split(",")))
    main(args)
