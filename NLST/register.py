''' script to perform registration on the NLST dataset '''

import os
import numpy as np
from dataset import NLSTDataset
import argparse
from fireants.io.image import BatchedImages
from fireants.io.keypoints import Keypoints, BatchedKeypoints, compute_keypoint_distance
from fireants.registration.affine import AffineRegistration
from fireants.registration.greedy import GreedyRegistration
from fireants.registration.syn import SyNRegistration


def main(args):
    dataset = NLSTDataset(data_root=args.dataroot, split=args.split)
    average_kps_error = []

    if args.split in ('val', 'test'):
        os.makedirs(args.output_dir, exist_ok=True)

    for datum in dataset:
        fixedimg = datum['fixed_img']
        movingimg = datum['moving_img']

        if args.split == 'train':
            fixedkps = BatchedKeypoints(Keypoints(datum['fixed_kps'], fixedimg, space='pixel'))
            movingkps = BatchedKeypoints(Keypoints(datum['moving_kps'], movingimg, space='pixel'))

        if args.masked:
            fixedimg = fixedimg.concat(datum['fixed_mask'])
            movingimg = movingimg.concat(datum['moving_mask'])

        fixedimg = BatchedImages(fixedimg)
        movingimg = BatchedImages(movingimg)

        loss_type = 'masked_fusedcc' if args.masked else 'fusedcc'

        DeformableRegistration = GreedyRegistration if args.greedy else SyNRegistration
        deform = DeformableRegistration(
            scales=args.deformable_scales,
            iterations=args.deformable_iterations,
            fixed_images=fixedimg,
            moving_images=movingimg,
            loss_type=loss_type,
            loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
            cc_kernel_size=args.cc_kernel_size,
            optimizer_lr=args.deformable_lr,
            max_tolerance_iters=20,
            smooth_warp_sigma=args.smooth_warp_sigma,
            smooth_grad_sigma=args.smooth_grad_sigma,
        )
        deform.optimize()

        if args.split == 'train':
            moved_keypoints = deform.evaluate_keypoints(fixedkps, movingkps)
            init_dist = compute_keypoint_distance(fixedkps, movingkps, space='pixel')
            dist = compute_keypoint_distance(movingkps, moved_keypoints, space='pixel')
            average_kps_error.append(dist.mean().item())
            print(f"Init keypoint error: {init_dist.mean().item():.4f}, "
                  f"Deformable keypoint error: {dist.mean().item():.4f}, "
                  f"Average keypoint error: {np.mean(average_kps_error):.4f}")
            print()
        else:
            fixed_name = os.path.basename(datum['fixed_img_path']).replace('.nii.gz', '').replace('NLST_', '')
            moving_name = os.path.basename(datum['moving_img_path']).replace('.nii.gz', '').replace('NLST_', '')
            savepath = os.path.join(args.output_dir, f"disp_{fixed_name}_{moving_name}.nii.gz")
            deform.save_as_scipy_transforms(savepath)
            print(f"Saved warp to {savepath}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # algo params
    parser.add_argument("--deformable_scales", type=str, default="6,4,2,1", required=False)
    parser.add_argument("--deformable_iterations", type=str, default="200,200,100,50", required=False)
    parser.add_argument("--deformable_lr", type=float, default=0.5, required=False)
    parser.add_argument("--no-greedy", dest="greedy", action="store_false")

    # loss params
    parser.add_argument("--smooth_warp_sigma", type=float, default=0.5, required=False)
    parser.add_argument("--smooth_grad_sigma", type=float, default=3.0, required=False)
    parser.add_argument("--cc_kernel_size", type=int, default=15, required=False)

    # dataset and save params
    parser.add_argument("--split", type=str, default="train", required=False)
    parser.add_argument("--output_dir", type=str, default="outputs", required=False,
                        help="Path to save the registration results")
    parser.add_argument("--dataroot", type=str, default="/mnt/rohit_data2/NLST/NLST", required=False,
                        help="Path to the dataset")

    # masked
    parser.add_argument("--masked", action="store_true")

    args = parser.parse_args()
    args.deformable_scales = [int(s) for s in args.deformable_scales.split(",")]
    args.deformable_iterations = [int(i) for i in args.deformable_iterations.split(",")]
    main(args)
