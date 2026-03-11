''' Compute TRE (mm) for NLST val pairs using MIND-SSC features.

Identical pipeline to evaluate.py, but replaces intensity images with
MIND-SSC descriptors (mind_descriptor_image_convex) before registration.
Loss type is 'cc' (not 'fusedcc') since MIND is already multi-channel.

Keypoint evaluation still uses the original image metadata for physical-space
distance computation.
'''

import os
import csv
import sys
sys.path.insert(0, '/data/vedant/MIND/src')

import numpy as np
from pathlib import Path
import argparse

from fireants.io.image import Image, BatchedImages
from fireants.io.keypoints import Keypoints, BatchedKeypoints, compute_keypoint_distance
from fireants.registration.greedy import GreedyRegistration

from mind.utils.io import mind_descriptor_image_convex


def load_keypoints_csv(path):
    with open(path, 'r') as fi:
        data = np.stack([row for row in csv.reader(fi)]).astype(np.float32)
    return data  # (N, 3) in pixel space (x, y, z)


def main(args):
    from dataset import NLSTDataset
    dataset = NLSTDataset(data_root=args.dataroot, split='val')

    tres_init, tres_final, pair_labels = [], [], []

    print(f"{'Pair':<28} {'Init TRE (mm)':>14} {'Final TRE (mm)':>15}")
    print('-' * 59)

    for datum in dataset:
        fixed_path  = datum['fixed_img_path']
        moving_path = datum['moving_img_path']
        fixed_base  = Path(fixed_path).stem.replace('.nii', '')   # NLST_0101_0000
        moving_base = Path(moving_path).stem.replace('.nii', '')  # NLST_0101_0001

        # load processed images (intensity, for keypoint metadata)
        proc_root = Path(args.dataroot) / 'imagesProcessedTr'
        fixed_img  = Image.load_file(str(proc_root / f'{fixed_base}.nii.gz'))
        moving_img = Image.load_file(str(proc_root / f'{moving_base}.nii.gz'))

        # load keypoints using original image for pixel→physical mapping
        kps_root = Path(args.dataroot) / 'keypointsTr'
        fixed_kps_px  = load_keypoints_csv(str(kps_root / f'{fixed_base}.csv'))
        moving_kps_px = load_keypoints_csv(str(kps_root / f'{moving_base}.csv'))

        fixed_kps  = BatchedKeypoints(Keypoints(fixed_kps_px,  fixed_img,  space='pixel'))
        moving_kps = BatchedKeypoints(Keypoints(moving_kps_px, moving_img, space='pixel'))

        # initial TRE (mm)
        init_tre = compute_keypoint_distance(fixed_kps, moving_kps, space='physical').item()

        # compute MIND-SSC descriptors (forces CUDA internally)
        fixed_mind  = mind_descriptor_image_convex(fixed_img)
        moving_mind = mind_descriptor_image_convex(moving_img)

        fixed_batch  = BatchedImages([fixed_mind])
        moving_batch = BatchedImages([moving_mind])

        optimizer_params = {}
        if args.optimizer.lower() == 'levenberg':
            optimizer_params = {
                'lambda_init':            args.lambda_init,
                'lambda_increase_factor': args.lambda_increase_factor,
                'lambda_decrease_factor': args.lambda_decrease_factor,
                'tile_size':              1,
            }
        reg = GreedyRegistration(
            scales=args.deformable_scales,
            iterations=args.deformable_iterations,
            fixed_images=fixed_batch,
            moving_images=moving_batch,
            loss_type='mse',
            cc_kernel_size=args.cc_kernel_size,
            optimizer=args.optimizer,
            optimizer_lr=args.deformable_lr,
            optimizer_params=optimizer_params,
            max_tolerance_iters=20,
            smooth_warp_sigma=args.smooth_warp_sigma,
            smooth_grad_sigma=args.smooth_grad_sigma,
        )
        reg.optimize()

        # warp fixed keypoints into moving space and measure TRE
        moved_kps = reg.evaluate_keypoints(fixed_kps, moving_kps)
        final_tre = compute_keypoint_distance(moved_kps, moving_kps, space='physical').item()

        tres_init.append(init_tre)
        tres_final.append(final_tre)
        label = f'{fixed_base}→{moving_base}'
        pair_labels.append(label)
        print(f'{label[-14:]:<28} {init_tre:>14.4f} {final_tre:>15.4f}')

    if tres_final:
        print('-' * 59)
        print(f'{"Mean":<28} {np.mean(tres_init):>14.4f} {np.mean(tres_final):>15.4f}')
        print(f'{"Std":<28} {np.std(tres_init):>14.4f} {np.std(tres_final):>15.4f}')
        print(f'{"Min":<28} {np.min(tres_init):>14.4f} {np.min(tres_final):>15.4f}')
        print(f'{"Max":<28} {np.max(tres_init):>14.4f} {np.max(tres_final):>15.4f}')

        # save CSV
        if args.out_csv:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
            with open(args.out_csv, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['pair', 'init_tre_mm', 'final_tre_mm',
                                 'optimizer', 'smooth_grad_sigma', 'smooth_warp_sigma',
                                 'cc_kernel_size'])
                for lbl, it, ft in zip(pair_labels, tres_init, tres_final):
                    writer.writerow([lbl, f'{it:.4f}', f'{ft:.4f}',
                                     args.optimizer, args.smooth_grad_sigma,
                                     args.smooth_warp_sigma, args.cc_kernel_size])
                writer.writerow(['MEAN', f'{np.mean(tres_init):.4f}', f'{np.mean(tres_final):.4f}', '', '', '', ''])
            print(f'\nResults saved to {args.out_csv}')

    return tres_init, tres_final


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataroot',              type=str,   default='/mnt/rohit_data2/NLST/NLST')
    parser.add_argument('--deformable_scales',     type=str,   default='6,4,2,1')
    parser.add_argument('--deformable_iterations', type=str,   default='200,200,100,50')
    parser.add_argument('--deformable_lr',         type=float, default=0.5)
    parser.add_argument('--smooth_warp_sigma',     type=float, default=1.266)
    parser.add_argument('--smooth_grad_sigma',     type=float, default=5.564)
    parser.add_argument('--cc_kernel_size',        type=int,   default=7)
    parser.add_argument('--optimizer',             type=str,   default='Adam')
    parser.add_argument('--lambda_init',           type=float, default=0.1)
    parser.add_argument('--lambda_increase_factor', type=float, default=5.0)
    parser.add_argument('--lambda_decrease_factor', type=float, default=0.7)
    parser.add_argument('--out_csv',               type=str,   default=None,
                        help='Path to save per-pair TRE results as CSV')
    args = parser.parse_args()
    args.deformable_scales     = [int(s) for s in args.deformable_scales.split(',')]
    args.deformable_iterations = [int(i) for i in args.deformable_iterations.split(',')]
    main(args)
