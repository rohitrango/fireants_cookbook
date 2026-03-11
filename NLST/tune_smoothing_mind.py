'''
Hyperparameter search over smoothing and CC kernel size for NLST val set using
MIND-SSC features instead of intensity images.

Same search space and Optuna configuration as tune_smoothing.py (Adam optimizer),
but images are converted to MIND-SSC descriptors before registration.
Loss type is 'cc' (not 'fusedcc') since MIND is multi-channel.

Usage:
  python tune_smoothing_mind.py --output_dir outputs/tune_smoothing_mind \
      --num_samples_per_trial 5 --num_trials 32 \
      --gpus 6,7
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, '/data/vedant/MIND/src')

import argparse
import gc
import csv
import numpy as np
import torch

import ray
import ray.train
from ray import tune
from ray.tune import RunConfig
from ray.tune.search.optuna import OptunaSearch

from dataset import NLSTDataset
from fireants.io.image import Image, BatchedImages
from fireants.io.keypoints import Keypoints, BatchedKeypoints, compute_keypoint_distance
from fireants.registration.greedy import GreedyRegistration
from mind.utils.io import mind_descriptor_image_convex
from pathlib import Path


def load_keypoints_csv(path):
    with open(path, 'r') as fi:
        data = np.stack([row for row in csv.reader(fi)]).astype(np.float32)
    return data


def run_trial(config, args_dict):
    '''Ray Tune trial: runs MIND-based registration on a subset of val pairs.'''
    data_root   = args_dict['data_root']
    n_pairs     = args_dict['num_samples_per_trial']
    scales      = args_dict['scales']
    iterations  = args_dict['iterations']
    lr          = args_dict['lr']

    smooth_grad_sigma = config['smooth_grad_sigma']
    smooth_warp_sigma = config['smooth_warp_sigma']
    cc_kernel_size    = int(config['cc_kernel_size'])

    dataset   = NLSTDataset(data_root=data_root, split='val')
    proc_root = Path(data_root) / 'imagesProcessedTr'
    kps_root  = Path(data_root) / 'keypointsTr'

    tres = []
    for i, datum in enumerate(dataset):
        if i >= n_pairs:
            break

        fixed_path  = datum['fixed_img_path']
        moving_path = datum['moving_img_path']
        fixed_base  = Path(fixed_path).stem.replace('.nii', '')
        moving_base = Path(moving_path).stem.replace('.nii', '')

        fixed_img  = Image.load_file(str(proc_root / f'{fixed_base}.nii.gz'))
        moving_img = Image.load_file(str(proc_root / f'{moving_base}.nii.gz'))

        fixed_kps_px  = load_keypoints_csv(str(kps_root / f'{fixed_base}.csv'))
        moving_kps_px = load_keypoints_csv(str(kps_root / f'{moving_base}.csv'))

        fixed_kps  = BatchedKeypoints(Keypoints(fixed_kps_px,  fixed_img,  space='pixel'))
        moving_kps = BatchedKeypoints(Keypoints(moving_kps_px, moving_img, space='pixel'))

        fixed_mind  = mind_descriptor_image_convex(fixed_img)
        moving_mind = mind_descriptor_image_convex(moving_img)

        fixed_batch  = BatchedImages([fixed_mind])
        moving_batch = BatchedImages([moving_mind])

        try:
            reg = GreedyRegistration(
                scales=scales,
                iterations=iterations,
                fixed_images=fixed_batch,
                moving_images=moving_batch,
                loss_type='mse',
                cc_kernel_size=cc_kernel_size,
                optimizer_lr=lr,
                max_tolerance_iters=20,
                smooth_warp_sigma=smooth_warp_sigma,
                smooth_grad_sigma=smooth_grad_sigma,
            )
            reg.optimize()

            moved_kps = reg.evaluate_keypoints(fixed_kps, moving_kps)
            tre = compute_keypoint_distance(moved_kps, moving_kps, space='physical').item()
            tres.append(tre)

            del reg, moved_kps, fixed_mind, moving_mind
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            print(f'Trial failed on pair {i}: {e}')
            continue

    mean_tre = float(np.mean(tres)) if tres else 999.0
    tune.report({'mean_tre': mean_tre, 'num_pairs': len(tres)})


def main():
    parser = argparse.ArgumentParser(description='Smoothing hyperparameter search for NLST (MIND features)')
    parser.add_argument('--data_root',             type=str,   default='/mnt/rohit_data2/NLST/NLST')
    parser.add_argument('--deformable_scales',     type=str,   default='6,4,2,1')
    parser.add_argument('--deformable_iterations', type=str,   default='200,200,100,50')
    parser.add_argument('--deformable_lr',         type=float, default=0.5)
    parser.add_argument('--num_samples_per_trial', type=int,   default=5,
                        help='Number of NLST val pairs per trial')
    parser.add_argument('--num_trials',            type=int,   default=32,
                        help='Total number of Ray Tune trials')
    parser.add_argument('--output_dir',            type=str,   required=True)
    parser.add_argument('--gpus',                  type=str,   default=None,
                        help='Comma-separated GPU IDs, e.g. "6,7"')
    parser.add_argument('--trials_per_gpu',        type=int,   default=4,
                        help='Concurrent trials per GPU (default 4 → 0.25 GPU each)')
    args = parser.parse_args()

    scales     = list(map(int, args.deformable_scales.split(',')))
    iterations = list(map(int, args.deformable_iterations.split(',')))

    if args.gpus is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
        n_gpus = len(args.gpus.split(','))
    else:
        n_gpus = torch.cuda.device_count()

    gpu_fraction = 1.0 / args.trials_per_gpu

    args_dict = {
        'data_root':             args.data_root,
        'num_samples_per_trial': args.num_samples_per_trial,
        'scales':                scales,
        'iterations':            iterations,
        'lr':                    args.deformable_lr,
    }

    # Same search space as tune_smoothing.py
    search_space = {
        'smooth_grad_sigma': tune.loguniform(0.5, 15.0),
        'smooth_warp_sigma': tune.loguniform(0.25, 8.0),
        'cc_kernel_size':    tune.choice([7, 11, 15, 21, 31]),
    }

    searcher = OptunaSearch(metric='mean_tre', mode='min')

    os.environ.setdefault('RAY_AIR_NEW_OUTPUT', '0')
    os.environ['RAY_TRAIN_ENABLE_V2_MIGRATION_WARNINGS'] = '0'

    ray.init(ignore_reinit_error=True, num_gpus=n_gpus)

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(run_trial, args_dict=args_dict),
            resources={'gpu': gpu_fraction, 'cpu': 4},
        ),
        tune_config=tune.TuneConfig(
            metric='mean_tre',
            mode='min',
            search_alg=searcher,
            num_samples=args.num_trials,
        ),
        run_config=RunConfig(
            storage_path=os.path.abspath(args.output_dir),
            name='smoothing_tune_mind',
        ),
        param_space=search_space,
    )

    results = tuner.fit()

    best = results.get_best_result(metric='mean_tre', mode='min')
    print('\n=== Best trial ===')
    print(f'  Mean TRE : {best.metrics["mean_tre"]:.4f} mm')
    print(f'  Config   : {best.config}')

    os.makedirs(args.output_dir, exist_ok=True)
    df = results.get_dataframe()
    df = df.sort_values('mean_tre', ascending=True)
    out_csv = os.path.join(args.output_dir, 'tune_results.csv')
    df.to_csv(out_csv, index=False)
    print(f'\nFull results saved to {out_csv}')

    cols = ['mean_tre', 'config/smooth_grad_sigma', 'config/smooth_warp_sigma', 'config/cc_kernel_size']
    cols = [c for c in cols if c in df.columns]
    print('\nTop 10 configs:')
    print(df[cols].head(10).to_string(index=False))

    ray.shutdown()


if __name__ == '__main__':
    main()
