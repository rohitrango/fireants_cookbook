'''
Hyperparameter search for WarpLevenbergMarquardt on OASIS test set using Ray Tune.

Key parameters searched:
  lambda_init             – initial damping value (log-uniform)
  lambda_increase_factor  – multiply lambda when loss increases (uniform > 1)
  lambda_decrease_factor  – multiply lambda when loss decreases (uniform < 1)
  tile_size               – size of Hessian tile approximation (choice)

Usage:
  python tune_levenberg.py --output_dir outputs/tune_levenberg \
      --num_samples_per_trial 10 --num_trials 32 \
      --gpus 6,7
'''
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import gc
import numpy as np
import torch
from torch.utils.data import DataLoader

import ray
import ray.train
from ray import tune
from ray.tune import RunConfig
from ray.tune.search.optuna import OptunaSearch

from dataset import OASISDataset, oasis_collate_fn
from fireants.registration.greedy import GreedyRegistration


def dice_scores(moved_seg, fixed_seg, n_labels, eps=1e-5):
    dices = []
    for lab in range(1, n_labels + 1):
        pred = (moved_seg == lab)
        gt   = (fixed_seg == lab)
        intersection = (pred & gt).sum().float()
        union = pred.sum().float() + gt.sum().float()
        dices.append((2.0 * intersection + eps) / (union + eps))
    return torch.stack(dices)


def run_trial(config, args_dict):
    '''Ray Tune trial function. Runs registration on a subset of test pairs.'''
    csv_path       = args_dict['csv_path']
    n_pairs        = args_dict['num_samples_per_trial']
    scales         = args_dict['scales']
    iterations     = args_dict['iterations']
    lr             = args_dict['lr']
    cc_kernel_size = args_dict['cc_kernel_size']
    n_labels       = OASISDataset.N_LABELS

    optimizer_params = {
        'lambda_init':            config['lambda_init'],
        'lambda_increase_factor': config['lambda_increase_factor'],
        'lambda_decrease_factor': config['lambda_decrease_factor'],
        'tile_size':              config['tile_size'],
    }

    dataset    = OASISDataset(csv_path=csv_path)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=oasis_collate_fn)

    all_dice  = []
    count     = 0

    for batch in dataloader:
        if count >= n_pairs:
            break

        fixed_img  = batch['fixed_img']
        moving_img = batch['moving_img']
        fixed_seg  = batch['fixed_seg']
        moving_seg = batch['moving_seg']

        try:
            deform = GreedyRegistration(
                scales=scales,
                iterations=iterations,
                fixed_images=fixed_img,
                moving_images=moving_img,
                loss_type='fusedcc',
                loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
                cc_kernel_size=cc_kernel_size,
                optimizer='levenberg',
                optimizer_lr=lr,
                optimizer_params=optimizer_params,
                max_tolerance_iters=10,
            )
            deform.optimize()

            moved_seg        = deform.evaluate(fixed_img, moving_seg).detach()
            fixed_seg_tensor = fixed_seg().detach()

            dice = dice_scores(moved_seg, fixed_seg_tensor, n_labels)
            all_dice.append(dice.mean().item())

            del deform, moved_seg, fixed_seg_tensor
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            print(f"Trial failed on pair {count}: {e}")
            continue

        count += 1

    mean_dice = float(np.mean(all_dice)) if all_dice else 0.0
    tune.report({'mean_dice': mean_dice, 'num_pairs': len(all_dice)})


def main():
    parser = argparse.ArgumentParser(description='Levenberg hyperparameter search with Ray Tune on OASIS')
    # data / registration
    parser.add_argument('--csv_path',             type=str,   default='/mnt/rohit_data2/neurite-OASIS/test_subjects.csv')
    parser.add_argument('--deformable_scales',    type=str,   default='8,4,2,1')
    parser.add_argument('--deformable_iterations',type=str,   default='200,150,100,50')
    parser.add_argument('--deformable_lr',        type=float, default=0.75)
    parser.add_argument('--cc_kernel_size',       type=int,   default=7)
    # tuning
    parser.add_argument('--num_samples_per_trial',type=int,   default=10,
                        help='Number of OASIS test pairs per trial (use fewer for speed)')
    parser.add_argument('--num_trials',           type=int,   default=32,
                        help='Total number of Ray Tune trials')
    parser.add_argument('--output_dir',           type=str,   required=True)
    parser.add_argument('--gpus',                 type=str,   default=None,
                        help='Comma-separated GPU IDs to use, e.g. "6,7". '
                             'If not set, Ray will use all visible GPUs.')
    parser.add_argument('--trials_per_gpu',       type=int,   default=4,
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
        'csv_path':              args.csv_path,
        'num_samples_per_trial': args.num_samples_per_trial,
        'scales':                scales,
        'iterations':            iterations,
        'lr':                    args.deformable_lr,
        'cc_kernel_size':        args.cc_kernel_size,
    }

    # tile_size is fixed to 1 for this run; search only over lambda params.
    # Seed Optuna with the defaults from WarpLevenbergMarquardt.__init__:
    #   lambda_init=1e-2, lambda_increase_factor=1.5, lambda_decrease_factor=0.975
    search_space = {
        'lambda_init':            tune.loguniform(1e-3, 10.0),
        'lambda_increase_factor': tune.uniform(1.01, 20.0),
        'lambda_decrease_factor': tune.uniform(0.3, 0.999),
        'tile_size':              tune.choice([1]),   # fixed to 1
    }

    seed_point = [{
        'lambda_init':            1e-2,
        'lambda_increase_factor': 1.5,
        'lambda_decrease_factor': 0.975,
        'tile_size':              1,
    }]
    searcher = OptunaSearch(metric='mean_dice', mode='max',
                            points_to_evaluate=seed_point)

    os.environ.setdefault('RAY_AIR_NEW_OUTPUT', '0')
    os.environ['RAY_TRAIN_ENABLE_V2_MIGRATION_WARNINGS'] = '0'

    ray.init(ignore_reinit_error=True, num_gpus=n_gpus)

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(run_trial, args_dict=args_dict),
            resources={'gpu': gpu_fraction, 'cpu': 4},
        ),
        tune_config=tune.TuneConfig(
            metric='mean_dice',
            mode='max',
            search_alg=searcher,
            num_samples=args.num_trials,
        ),
        run_config=RunConfig(
            storage_path=os.path.abspath(args.output_dir),
            name='levenberg_tune',
        ),
        param_space=search_space,
    )

    results = tuner.fit()

    best = results.get_best_result(metric='mean_dice', mode='max')
    print('\n=== Best trial ===')
    print(f'  Mean Dice : {best.metrics["mean_dice"]:.4f}')
    print(f'  Config    : {best.config}')

    os.makedirs(args.output_dir, exist_ok=True)
    df = results.get_dataframe()
    df = df.sort_values('mean_dice', ascending=False)
    out_csv = os.path.join(args.output_dir, 'tune_results.csv')
    df.to_csv(out_csv, index=False)
    print(f'\nFull results saved to {out_csv}')

    import json
    best_config_path = os.path.join(args.output_dir, 'best_config.json')
    with open(best_config_path, 'w') as f:
        json.dump(best.config, f, indent=2)
    print(f'Best config saved to {best_config_path}')

    cols = ['mean_dice', 'config/lambda_init', 'config/lambda_increase_factor',
            'config/lambda_decrease_factor', 'config/tile_size']
    cols = [c for c in cols if c in df.columns]
    print('\nTop 5 configs:')
    print(df[cols].head(5).to_string(index=False))

    ray.shutdown()


if __name__ == '__main__':
    main()
