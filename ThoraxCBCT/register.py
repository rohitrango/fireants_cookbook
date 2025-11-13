''' script to perform registration on the ThoraxCBCT dataset '''

import os
import numpy as np
from dataset import ThoraxCBCTDataset
import argparse
from fireants.io.image import BatchedImages
from fireants.io.keypoints import Keypoints, BatchedKeypoints, compute_keypoint_distance
from fireants.registration.affine import AffineRegistration
from fireants.registration.greedy import GreedyRegistration
from fireants.registration.syn import SyNRegistration

def main(args):
    dataset = ThoraxCBCTDataset(data_root=args.dataroot, split=args.split)
    average_kps_error = []
    # run registration
    if args.split == 'val':
        os.makedirs(args.output_dir, exist_ok=True)

    for datum in dataset:
        # get keypoints
        fixedimg = datum['fixed_img']
        movingimg = datum['moving_img']

        if args.split == 'train':
            fixedkps = BatchedKeypoints(Keypoints(datum['fixed_kps'], fixedimg, space='pixel'))
            movingkps = BatchedKeypoints(Keypoints(datum['moving_kps'], movingimg, space='pixel'))

        # mask the images if needed
        if args.masked:
            fixedimg = fixedimg.concat(datum['fixed_mask'])
            movingimg = movingimg.concat(datum['moving_mask'])
        else:
            pass
        # make it batched
        fixedimg = BatchedImages(fixedimg)
        movingimg = BatchedImages(movingimg)

        loss_type = 'masked_fusedcc' if args.masked else 'fusedcc'
        
        # prelim affine registration
        # affine = AffineRegistration(
        #     scales=args.affine_scales,
        #     iterations=args.affine_iterations,
        #     fixed_images=fixedimg,
        #     moving_images=movingimg,
        #     loss_type=loss_type,
        #     loss_params={'smooth_nr': 1e-5, 'smooth_dr': 1e-5},
        #     cc_kernel_size=7,
        #     optimizer_lr=3e-2,
        # )
        # affine.optimize()
        # init_affine = affine.get_affine_matrix()

        # greedy registration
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
            # init_affine=init_affine,
            smooth_warp_sigma=args.smooth_warp_sigma,
            smooth_grad_sigma=args.smooth_grad_sigma,
        )
        deform.optimize()

        # get keypoint error
        if args.split == 'train':
            moved_keypoints = deform.evaluate_keypoints(fixedkps, movingkps)
            init_dist = compute_keypoint_distance(fixedkps, movingkps, space='pixel')
            dist = compute_keypoint_distance(movingkps, moved_keypoints, space='pixel')
            average_kps_error.append(dist.mean().item())
            print(f"Init keypoint error: {init_dist.mean().item()}, Deformable keypoint error: {dist.mean().item()}, Average keypoint error: {np.mean(average_kps_error)}")
            print()
        else:
            # get names
            fixed_name = (datum['fixed_img_path'].split('/')[-1].split('.')[0]).replace("ThoraxCBCT_", "")
            moving_name = (datum['moving_img_path'].split('/')[-1].split('.')[0]).replace("ThoraxCBCT_", "")
            # save moved image
            moved_image = deform.evaluate(fixedimg, movingimg)
            os.makedirs("moved_images", exist_ok=True)
            moved_image_name = f"moved_images/moved_image_{fixed_name}_{moving_name}.nii.gz"
            deform.save_moved_images(moved_image, moved_image_name, moving_to_fixed=True)
            # save warp
            savepath = os.path.join(args.output_dir, f"disp_{fixed_name}_{moving_name}.nii.gz")
            deform.save_as_scipy_transforms(savepath)
            print(f"Saved warp to {savepath}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # algo params
    parser.add_argument("--affine_scales", type=str, default="4,2,1", required=False)
    parser.add_argument("--affine_iterations", type=str, default="200, 100, 50", required=False)
    parser.add_argument("--deformable_scales", type=str, default="6,4,2,1", required=False)
    parser.add_argument("--deformable_iterations", type=str, default="200,200,100,50", required=False)
    parser.add_argument("--deformable_lr", type=float, default=0.5, required=False)
    parser.add_argument("--no-greedy", dest="greedy", action="store_false")

    # loss params
    parser.add_argument("--smooth_warp_sigma", type=float, default=4.0, required=False)
    parser.add_argument("--smooth_grad_sigma", type=float, default=7.0, required=False)
    parser.add_argument("--cc_kernel_size", type=int, default=31, required=False)
    
    # dataset and save params
    parser.add_argument("--split", type=str, default="train", required=False)
    parser.add_argument("--output_dir", type=str, default="outputs", required=False, help="Path to save the registration results")
    parser.add_argument("--dataroot", type=str, default="/mnt/rohit_data2/ThoraxCBCT", required=False, help="Path to the dataset")

    # masked
    parser.add_argument("--masked", action="store_true")
    args = parser.parse_args()
    args.affine_scales = [float(scale) for scale in args.affine_scales.split(",")]
    args.affine_iterations = [int(iter) for iter in args.affine_iterations.split(",")]
    args.deformable_scales = [int(scale) for scale in args.deformable_scales.split(",")]
    args.deformable_iterations = [int(iter) for iter in args.deformable_iterations.split(",")]
    main(args)