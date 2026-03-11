''' Generate Learn2Reg submission packet using best Optuna hyperparameters.

Best config from tune_smoothing.py:
  smooth_grad_sigma = 5.563942760467276
  smooth_warp_sigma = 1.2661280368548322
  cc_kernel_size    = 7
  mean_TRE          = 0.7728 mm (on 5 val pairs)

Output structure:
  <output_dir>/
    disp_0101_0101.nii.gz
    disp_0102_0102.nii.gz
    ...
    disp_0110_0110.nii.gz
'''

import os
import csv
import argparse
import numpy as np
import torch
from pathlib import Path

from dataset import NLSTDataset
from fireants.io.image import BatchedImages
from fireants.io.keypoints import Keypoints, BatchedKeypoints, compute_keypoint_distance
from fireants.registration.greedy import GreedyRegistration


def load_keypoints_csv(path):
    with open(path, 'r') as fi:
        data = np.stack([row for row in csv.reader(fi)]).astype(np.float32)
    return data  # (N, 3) in pixel space


def main(args):
    dataset = NLSTDataset(data_root=args.dataroot, split='val')
    os.makedirs(args.output_dir, exist_ok=True)

    kps_root = Path(args.dataroot) / 'keypointsTr'
    tres_init, tres_final = [], []

    print(f"{'Pair':<28} {'Init TRE':>10} {'Final TRE':>10}")
    print('-' * 50)

    for datum in dataset:
        fixed_img = datum['fixed_img']
        moving_img = datum['moving_img']

        fixed_base = Path(datum['fixed_img_path']).stem.replace('.nii', '')   # NLST_0101_0000
        moving_base = Path(datum['moving_img_path']).stem.replace('.nii', '')  # NLST_0101_0001

        # Load keypoints if available
        fixed_kps_path = kps_root / f'{fixed_base}.csv'
        moving_kps_path = kps_root / f'{moving_base}.csv'
        has_kps = fixed_kps_path.exists() and moving_kps_path.exists()

        fixed_kps = moving_kps = init_tre = None
        if has_kps:
            fixed_kps_px  = load_keypoints_csv(str(fixed_kps_path))
            moving_kps_px = load_keypoints_csv(str(moving_kps_path))
            fixed_kps  = BatchedKeypoints(Keypoints(fixed_kps_px,  fixed_img,  space='pixel'))
            moving_kps = BatchedKeypoints(Keypoints(moving_kps_px, moving_img, space='pixel'))
            init_tre = compute_keypoint_distance(fixed_kps, moving_kps, space='physical').item()

        reg = GreedyRegistration(
            scales=args.scales,
            iterations=args.iterations,
            fixed_images=BatchedImages(fixed_img),
            moving_images=BatchedImages(moving_img),
            loss_type='fusedcc',
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
            cc_kernel_size=args.cc_kernel_size,
            optimizer_lr=args.lr,
            max_tolerance_iters=20,
            smooth_warp_sigma=args.smooth_warp_sigma,
            smooth_grad_sigma=args.smooth_grad_sigma,
        )
        reg.optimize()

        fixed_case = fixed_base.split('_')[1]   # 0101
        moving_case = moving_base.split('_')[1]  # 0101
        savepath = os.path.join(args.output_dir, f"disp_{fixed_case}_{moving_case}.nii.gz")
        reg.save_as_scipy_transforms(savepath)

        if has_kps:
            moved_kps = reg.evaluate_keypoints(fixed_kps, moving_kps)
            final_tre = compute_keypoint_distance(moved_kps, moving_kps, space='physical').item()
            tres_init.append(init_tre)
            tres_final.append(final_tre)
            label = f'{fixed_base[-4:]}→{moving_base[-4:]}'
            print(f'{label:<28} {init_tre:>9.4f}mm {final_tre:>9.4f}mm')
        else:
            print(f"Saved: {savepath} (no keypoints)")

        del reg
        torch.cuda.empty_cache()

    if tres_final:
        print('-' * 50)
        print(f'{"Mean":<28} {np.mean(tres_init):>9.4f}mm {np.mean(tres_final):>9.4f}mm')
        print(f'{"Std":<28} {np.std(tres_init):>9.4f}mm {np.std(tres_final):>9.4f}mm')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Learn2Reg NLST submission')
    parser.add_argument('--dataroot', type=str, default='/mnt/rohit_data2/NLST/NLST')
    parser.add_argument('--output_dir', type=str, default='outputs/submission')
    # Best Optuna params
    parser.add_argument('--smooth_grad_sigma', type=float, default=5.563942760467276)
    parser.add_argument('--smooth_warp_sigma', type=float, default=1.2661280368548322)
    parser.add_argument('--cc_kernel_size', type=int, default=7)
    # Registration schedule
    parser.add_argument('--scales', type=str, default='6,4,2,1')
    parser.add_argument('--iterations', type=str, default='200,200,100,50')
    parser.add_argument('--lr', type=float, default=0.5)

    args = parser.parse_args()
    args.scales = [int(s) for s in args.scales.split(',')]
    args.iterations = [int(i) for i in args.iterations.split(',')]
    main(args)
