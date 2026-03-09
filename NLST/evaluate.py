''' Compute TRE (mm) for NLST val pairs using fireants evaluate_keypoints.

Runs GreedyRegistration on each val pair (imagesProcessedTr) and evaluates
landmark error via reg.evaluate_keypoints + compute_keypoint_distance.
'''

import os
import csv
import numpy as np
from pathlib import Path
import argparse

from fireants.io.image import Image, BatchedImages
from fireants.io.keypoints import Keypoints, BatchedKeypoints, compute_keypoint_distance
from fireants.registration.greedy import GreedyRegistration


def load_keypoints_csv(path):
    with open(path, 'r') as fi:
        data = np.stack([row for row in csv.reader(fi)]).astype(np.float32)
    return data  # (N, 3) in pixel space (x, y, z)


def main(args):
    from dataset import NLSTDataset
    dataset = NLSTDataset(data_root=args.dataroot, split='val')

    tres_init, tres_final = [], []

    print(f"{'Pair':<28} {'Init TRE (mm)':>14} {'Final TRE (mm)':>15}")
    print('-' * 59)

    for datum in dataset:
        fixed_path  = datum['fixed_img_path']
        moving_path = datum['moving_img_path']
        fixed_base  = Path(fixed_path).stem.replace('.nii', '')   # NLST_0101_0000
        moving_base = Path(moving_path).stem.replace('.nii', '')  # NLST_0101_0001

        # load processed images
        proc_root = Path(args.dataroot) / 'imagesProcessedTr'
        fixed_img  = Image.load_file(str(proc_root / f'{fixed_base}.nii.gz'))
        moving_img = Image.load_file(str(proc_root / f'{moving_base}.nii.gz'))

        # load keypoints and wrap with fireants API
        kps_root = Path(args.dataroot) / 'keypointsTr'
        fixed_kps_px  = load_keypoints_csv(str(kps_root / f'{fixed_base}.csv'))
        moving_kps_px = load_keypoints_csv(str(kps_root / f'{moving_base}.csv'))

        fixed_kps  = BatchedKeypoints(Keypoints(fixed_kps_px,  fixed_img,  space='pixel'))
        moving_kps = BatchedKeypoints(Keypoints(moving_kps_px, moving_img, space='pixel'))

        # initial TRE (mm)
        init_tre = compute_keypoint_distance(fixed_kps, moving_kps, space='physical').item()

        # run registration
        fixed_batch  = BatchedImages(fixed_img)
        moving_batch = BatchedImages(moving_img)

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
            loss_type='fusedcc',
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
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
        label = f'{fixed_base[-4:]}→{moving_base[-4:]}'
        print(f'{label:<28} {init_tre:>14.4f} {final_tre:>15.4f}')

    if tres_final:
        print('-' * 59)
        print(f'{"Mean":<28} {np.mean(tres_init):>14.4f} {np.mean(tres_final):>15.4f}')
        print(f'{"Std":<28} {np.std(tres_init):>14.4f} {np.std(tres_final):>15.4f}')
        print(f'{"Min":<28} {np.min(tres_init):>14.4f} {np.min(tres_final):>15.4f}')
        print(f'{"Max":<28} {np.max(tres_init):>14.4f} {np.max(tres_final):>15.4f}')

    return tres_init, tres_final


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataroot',            type=str,   default='/mnt/rohit_data2/NLST/NLST')
    parser.add_argument('--deformable_scales',   type=str,   default='6,4,2,1')
    parser.add_argument('--deformable_iterations', type=str, default='200,200,100,50')
    parser.add_argument('--deformable_lr',       type=float, default=0.5)
    parser.add_argument('--smooth_warp_sigma',       type=float, default=0.5)
    parser.add_argument('--smooth_grad_sigma',       type=float, default=3.0)
    parser.add_argument('--cc_kernel_size',          type=int,   default=15)
    parser.add_argument('--optimizer',               type=str,   default='Adam')
    parser.add_argument('--lambda_init',             type=float, default=0.1)
    parser.add_argument('--lambda_increase_factor',  type=float, default=5.0)
    parser.add_argument('--lambda_decrease_factor',  type=float, default=0.7)
    args = parser.parse_args()
    args.deformable_scales     = [int(s) for s in args.deformable_scales.split(',')]
    args.deformable_iterations = [int(i) for i in args.deformable_iterations.split(',')]
    main(args)
