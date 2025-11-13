import torch
from torch.utils.data import Dataset
from fireants.io.image import Image, BatchedImages
from glob import glob
from natsort import natsorted
from pathlib import Path
import os
import json
from typing import Optional
import csv
import numpy as np
import scipy.ndimage as ndi
import SimpleITK as sitk

# get the data root from the environment variable
DATA_ROOT = os.environ.get("DATA_PATH2", None)
if DATA_ROOT is not None:
    DATA_ROOT = os.path.join(DATA_ROOT, "ThoraxCBCT")

def load_keypoints(path: str):
    # load keypoints in pixel space
    with open(path, "r") as fi:
        reader = csv.reader(fi)
        data = [row for row in reader]
        data = np.stack(data)
        data = data.astype(np.float32)
    return data

class ThoraxCBCTDataset(Dataset):
    def __init__(self, data_root: Optional[str] = DATA_ROOT, split: str = 'train', winsorize: bool = True):
        if data_root is None:
            raise ValueError("data_root is not specified")
        assert split in ['train', 'val']
        self.data_root = Path(data_root)
        self.winsorize = winsorize
        self.split = split
        with open(self.data_root / f"ThoraxCBCT_dataset.json", "r") as fi:
            data = json.load(fi)
        # get correct data
        if split == 'train':
            pairs = data['training_paired_images']
        elif split == 'val':
            pairs = data['registration_val']
        modalities = self.get_modalities(pairs)
        # get keypoints
        for mods, pair in zip(modalities, pairs):
            mod = max(mods)
            kpspath = f"keypoints0{mod}Tr"
            fixedkps = pair['fixed'].replace("imagesTr", kpspath).replace(".nii.gz", ".csv")
            movingkps = pair['moving'].replace("imagesTr", kpspath).replace(".nii.gz", ".csv")
            pair['fixed_kps'] = fixedkps if split == 'train' else None
            pair['moving_kps'] = movingkps if split == 'train' else None
            # get masks
            pair['fixed_mask'] = pair['fixed'].replace("imagesTr", "masksTr")
            pair['moving_mask'] = pair['moving'].replace("imagesTr", "masksTr")
            for k, v in pair.items():
                pair[k] = os.path.join(self.data_root, v) if v is not None else None

        # save the images and keypoints
        self.pairs = pairs
        self.modalities = modalities
    
    def __len__(self):
        return len(self.pairs)
    
    def clamp_and_winsorize(self, img):
        imgnp = img.array.cpu().numpy()
        imgnp = np.clip(imgnp, -1000, 1000)
        if self.winsorize:
            p1 = np.percentile(imgnp, 1)
            p2 = np.percentile(imgnp, 99)
        else:
            p1 = np.min(imgnp)
            p2 = np.max(imgnp)
        imgnp = np.clip(imgnp, p1, p2)
        imgnp = (imgnp - p1) / (p2 - p1)
        img.array = torch.from_numpy(imgnp).to(img.array.device)
        return img
    
    def __getitem__(self, idx):
        pair = self.pairs[idx]
        fixedimg = Image.load_file(pair['fixed'])
        movingimg = Image.load_file(pair['moving'])
        fixedimg = self.clamp_and_winsorize(fixedimg)
        movingimg = self.clamp_and_winsorize(movingimg)
        fixedmask = Image.load_file(pair['fixed_mask'],)
        movingmask = Image.load_file(pair['moving_mask'],)
        fixedmask.array = 1 - fixedmask.array
        movingmask.array = 1 - movingmask.array
        fixedkps = load_keypoints(pair['fixed_kps']) if pair['fixed_kps'] is not None else None
        movingkps = load_keypoints(pair['moving_kps']) if pair['moving_kps'] is not None else None
        return {
            'pair_idx': idx,
            'fixed_img_path': pair['fixed'],
            'moving_img_path': pair['moving'],
            'fixed_kps_path': pair['fixed_kps'],
            'moving_kps_path': pair['moving_kps'],
            'fixed_img': fixedimg,
            'moving_img': movingimg,
            'fixed_kps': fixedkps,
            'moving_kps': movingkps,
            'fixed_mask': fixedmask,
            'moving_mask': movingmask,
        }
    
    def get_modalities(self, pairs):
        modalities = []
        for pair in pairs:
            fixed = pair['fixed']
            moving = pair['moving']
            if "0001.nii.gz" in fixed:
                modalities.append((1, 0))
            elif "0002.nii.gz" in fixed:
                modalities.append((2, 0))
            elif "0001.nii.gz" in moving:
                modalities.append((0, 1))
            elif "0002.nii.gz" in moving:
                modalities.append((0, 2))
        return modalities


