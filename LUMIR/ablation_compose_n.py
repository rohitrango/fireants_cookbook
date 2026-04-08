'''
Ablation: Adam or SGD optimizer with varying compose_n (1..N).

compose_n controls how many times the current update step is self-composed
via scaling-and-squaring before being applied to the existing warp:

    new_warp = (Id + update)^n  ∘  old_warp

where (Id + update)^n is computed using binary decomposition of n so that
only O(log n) warp-compositions are needed.

n=1 recovers the standard single-step update.

All other hyper-parameters are held fixed at the LUMIR best-config values
so that compose_n is the only variable.
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from dataset import LUMIRDataset, lumir_collate_fn
from fireants.registration.greedy import GreedyRegistration
import argparse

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

    effective_lr = args.deformable_lr / args.compose_n if args.scale_lr else args.deformable_lr
    if args.optimizer == 'adam':
        optimizer_params = {'reset_step': True, 'compose_n': args.compose_n}
    else:  # sgd
        optimizer_params = {'compose_n': args.compose_n}
    print(f"optimizer={args.optimizer}  compose_n={args.compose_n}  "
          f"effective_lr={effective_lr:.6f}  optimizer_params={optimizer_params}")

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
            optimizer=args.optimizer,
            optimizer_lr=effective_lr,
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
    tag = args.tag if args.tag else f"{args.optimizer}_compose_n{args.compose_n}{'_scalelr' if args.scale_lr else ''}"
    out_path = os.path.join(args.output_dir, f"{tag}_dice_scores.npy")
    np.save(out_path, all_dice)
    print(f"\nSaved dice scores to {out_path}")
    print(f"Mean Dice over {avg_count} pairs: {all_dice.mean():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LUMIR ablation: Adam/SGD compose_n (1..N)"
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
    # optimizer / compose_n
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"],
                        help="Optimizer to use (adam or sgd)")
    parser.add_argument("--compose_n", type=int, default=1,
                        help="Number of times to self-compose the update step (1 = standard step)")
    parser.add_argument("--scale_lr", action="store_true", default=False,
                        help="Divide lr by compose_n to keep effective step size constant")
    parser.add_argument("--tag", type=str, default=None,
                        help="Output file tag (default: adam_compose_n{N}[_scalelr])")

    args = parser.parse_args()
    args.deformable_scales     = list(map(int, args.deformable_scales.split(",")))
    args.deformable_iterations = list(map(int, args.deformable_iterations.split(",")))
    main(args)
