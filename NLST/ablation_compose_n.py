'''
Ablation: Adam or SGD optimizer with varying compose_n (1..N) on NLST val split.

Uses the best-config hyperparameters from LOGBOOK Exp 4:
  smooth_grad_sigma=5.564, smooth_warp_sigma=1.266, cc_kernel_size=7
  scales=[6,4,2,1], iterations=[200,200,100,50], lr=0.5

Metric: TRE (mm) via evaluate_keypoints + compute_keypoint_distance(space='physical').
Lower is better.

n=1 recovers the standard single-step update.
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import csv
import argparse
import gc

import numpy as np
import torch
from pathlib import Path

from dataset import NLSTDataset
from fireants.io.image import Image, BatchedImages
from fireants.io.keypoints import Keypoints, BatchedKeypoints, compute_keypoint_distance
from fireants.registration.greedy import GreedyRegistration


def load_keypoints_csv(path):
    with open(path, 'r') as fi:
        data = np.stack([row for row in csv.reader(fi)]).astype(np.float32)
    return data  # (N, 3) pixel coords


def main(args):
    dataset = NLSTDataset(data_root=args.dataroot, split='val')
    print(f"Number of pairs: {len(dataset)}")
    if len(dataset) == 0:
        raise ValueError("No pairs found")

    effective_lr = args.deformable_lr / args.compose_n if args.scale_lr else args.deformable_lr
    if args.optimizer == 'adam':
        optimizer_params = {'reset_step': True, 'compose_n': args.compose_n}
    else:  # sgd
        optimizer_params = {'compose_n': args.compose_n}
    print(f"optimizer={args.optimizer}  compose_n={args.compose_n}  "
          f"effective_lr={effective_lr:.6f}  optimizer_params={optimizer_params}")

    tres_init, tres_final = [], []
    avg_count = 0

    proc_root = Path(args.dataroot) / 'imagesProcessedTr'
    kps_root  = Path(args.dataroot) / 'keypointsTr'

    for datum in dataset:
        if args.num_samples is not None and avg_count >= args.num_samples:
            break

        fixed_path  = datum['fixed_img_path']
        moving_path = datum['moving_img_path']
        fixed_base  = Path(fixed_path).stem.replace('.nii', '')   # NLST_0101_0000
        moving_base = Path(moving_path).stem.replace('.nii', '')  # NLST_0101_0001

        print(f"Registering {fixed_base} -> {moving_base}")

        # Load processed images
        fixed_img  = Image.load_file(str(proc_root / f'{fixed_base}.nii.gz'))
        moving_img = Image.load_file(str(proc_root / f'{moving_base}.nii.gz'))

        # Load keypoints
        fixed_kps_px  = load_keypoints_csv(str(kps_root / f'{fixed_base}.csv'))
        moving_kps_px = load_keypoints_csv(str(kps_root / f'{moving_base}.csv'))

        fixed_kps  = BatchedKeypoints(Keypoints(fixed_kps_px,  fixed_img,  space='pixel'))
        moving_kps = BatchedKeypoints(Keypoints(moving_kps_px, moving_img, space='pixel'))

        init_tre = compute_keypoint_distance(fixed_kps, moving_kps, space='physical').item()

        fixed_batch  = BatchedImages(fixed_img)
        moving_batch = BatchedImages(moving_img)

        reg = GreedyRegistration(
            scales=args.deformable_scales,
            iterations=args.deformable_iterations,
            fixed_images=fixed_batch,
            moving_images=moving_batch,
            loss_type='fusedcc',
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
            cc_kernel_size=args.cc_kernel_size,
            optimizer=args.optimizer,
            optimizer_lr=effective_lr,
            optimizer_params=optimizer_params,
            max_tolerance_iters=20,
            smooth_warp_sigma=args.smooth_warp_sigma,
            smooth_grad_sigma=args.smooth_grad_sigma,
        )
        reg.optimize()

        moved_kps = reg.evaluate_keypoints(fixed_kps, moving_kps)
        final_tre = compute_keypoint_distance(moved_kps, moving_kps, space='physical').item()

        tres_init.append(init_tre)
        tres_final.append(final_tre)
        avg_count += 1
        print(f"Init TRE: {init_tre:.4f} mm  ->  Final TRE: {final_tre:.4f} mm  "
              f"(running avg: {np.mean(tres_final):.4f} mm)")

        del reg, fixed_img, moving_img, fixed_batch, moving_batch
        torch.cuda.empty_cache()
        gc.collect()

    tres_final_np = np.array(tres_final)
    os.makedirs(args.output_dir, exist_ok=True)
    tag = args.tag if args.tag else \
        f"{args.optimizer}_compose_n{args.compose_n}{'_scalelr' if args.scale_lr else ''}"
    out_path = os.path.join(args.output_dir, f"{tag}_tres.npy")
    np.save(out_path, tres_final_np)
    print(f"\nSaved TREs to {out_path}")
    print(f"Mean TRE over {avg_count} pairs: {tres_final_np.mean():.4f} mm  "
          f"(std: {tres_final_np.std():.4f})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="NLST ablation: Adam/SGD compose_n (1..N)"
    )
    # data
    parser.add_argument('--dataroot',   type=str, default='/mnt/rohit_data2/NLST/NLST')
    parser.add_argument('--output_dir', type=str, required=True)
    # registration — defaults match LOGBOOK Exp 4 best config
    parser.add_argument('--deformable_scales',     type=str,   default='6,4,2,1')
    parser.add_argument('--deformable_iterations', type=str,   default='200,200,100,50')
    parser.add_argument('--deformable_lr',         type=float, default=0.5)
    parser.add_argument('--cc_kernel_size',        type=int,   default=7)
    parser.add_argument('--smooth_warp_sigma',     type=float, default=1.266)
    parser.add_argument('--smooth_grad_sigma',     type=float, default=5.564)
    parser.add_argument('--num_samples',           type=int,   default=None)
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
    args.deformable_scales     = list(map(int, args.deformable_scales.split(',')))
    args.deformable_iterations = list(map(int, args.deformable_iterations.split(',')))
    main(args)
