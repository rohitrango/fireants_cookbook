'''
Ablation: Levenberg-Marquardt without rejection vs with rejection on NLST.

Two conditions:
  --condition levenberg           standard LM (rejection=False)
  --condition levenberg-rejection LM with rejection=True

Base LM params: lambda_init=0.00618, increase=1.511, decrease=0.975, tile_size=1
  (LUMIR-transferred params, best from Exp 6/7)
Best smoothing: smooth_grad_sigma=5.564, smooth_warp_sigma=1.266, cc_kernel_size=7
  (Optuna best from Exp 4)
Rejection params: loss_tolerance_ratio=1.0, lambda_max=1.0.
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import csv
import gc

import numpy as np
from pathlib import Path

from fireants.io.image import Image, BatchedImages
from fireants.io.keypoints import Keypoints, BatchedKeypoints, compute_keypoint_distance
from fireants.registration.greedy import GreedyRegistration


def load_keypoints_csv(path):
    with open(path, 'r') as fi:
        data = np.stack([row for row in csv.reader(fi)]).astype(np.float32)
    return data


def build_optimizer_params(args):
    base = {
        'lambda_init':            args.lm_lambda_init,
        'lambda_increase_factor': args.lm_lambda_increase,
        'lambda_decrease_factor': args.lm_lambda_decrease,
        'tile_size':              1,
    }
    if args.condition == 'levenberg-rejection':
        base['rejection'] = True
        base['loss_tolerance_ratio'] = args.loss_tolerance_ratio
        base['lambda_max'] = args.lambda_max
    else:
        base['rejection'] = False
    return 'levenberg', base


def main(args):
    from dataset import NLSTDataset
    dataset = NLSTDataset(data_root=args.dataroot, split='val')

    optimizer_name, optimizer_params = build_optimizer_params(args)
    print(f"Condition: {args.condition}")
    print(f"Optimizer: {optimizer_name}  params: {optimizer_params}")

    tres_init, tres_final = [], []

    print(f"{'Pair':<28} {'Init TRE (mm)':>14} {'Final TRE (mm)':>15}")
    print('-' * 59)

    for datum in dataset:
        fixed_path  = datum['fixed_img_path']
        moving_path = datum['moving_img_path']
        fixed_base  = Path(fixed_path).stem.replace('.nii', '')
        moving_base = Path(moving_path).stem.replace('.nii', '')

        proc_root = Path(args.dataroot) / 'imagesProcessedTr'
        fixed_img  = Image.load_file(str(proc_root / f'{fixed_base}.nii.gz'))
        moving_img = Image.load_file(str(proc_root / f'{moving_base}.nii.gz'))

        kps_root = Path(args.dataroot) / 'keypointsTr'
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
            optimizer=optimizer_name,
            optimizer_lr=args.deformable_lr,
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
        label = f'{fixed_base[-4:]}→{moving_base[-4:]}'
        print(f'{label:<28} {init_tre:>14.4f} {final_tre:>15.4f}')

        del reg, moved_kps
        gc.collect()

    if tres_final:
        print('-' * 59)
        print(f'{"Mean":<28} {np.mean(tres_init):>14.4f} {np.mean(tres_final):>15.4f}')
        print(f'{"Std":<28} {np.std(tres_init):>14.4f} {np.std(tres_final):>15.4f}')
        print(f'{"Min":<28} {np.min(tres_init):>14.4f} {np.min(tres_final):>15.4f}')
        print(f'{"Max":<28} {np.max(tres_init):>14.4f} {np.max(tres_final):>15.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="NLST ablation: Levenberg without vs with rejection"
    )
    parser.add_argument('--dataroot',            type=str,   default='/mnt/rohit_data2/NLST/NLST')
    parser.add_argument('--deformable_scales',   type=str,   default='6,4,2,1')
    parser.add_argument('--deformable_iterations', type=str, default='200,200,100,50')
    parser.add_argument('--deformable_lr',       type=float, default=0.5)
    parser.add_argument('--smooth_warp_sigma',   type=float, default=1.266)
    parser.add_argument('--smooth_grad_sigma',   type=float, default=5.564)
    parser.add_argument('--cc_kernel_size',      type=int,   default=7)
    # condition
    parser.add_argument(
        '--condition', type=str, default='levenberg',
        choices=['levenberg', 'levenberg-rejection'],
    )
    # shared LM hyper-params (LUMIR-transferred, best from Exp 6/7)
    parser.add_argument('--lm_lambda_init',     type=float, default=0.00618)
    parser.add_argument('--lm_lambda_increase', type=float, default=1.511)
    parser.add_argument('--lm_lambda_decrease', type=float, default=0.975)
    # rejection-specific
    parser.add_argument('--loss_tolerance_ratio', type=float, default=1.0)
    parser.add_argument('--lambda_max',           type=float, default=1.0)

    args = parser.parse_args()
    args.deformable_scales     = [int(s) for s in args.deformable_scales.split(',')]
    args.deformable_iterations = [int(i) for i in args.deformable_iterations.split(',')]
    main(args)
