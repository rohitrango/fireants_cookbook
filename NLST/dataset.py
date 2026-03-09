import torch
from torch.utils.data import Dataset
from fireants.io.image import Image, BatchedImages
from pathlib import Path
import os
import json
import csv
from typing import Optional
import numpy as np

# get the data root from the environment variable
DATA_ROOT = os.environ.get("DATA_PATH2", None)
if DATA_ROOT is not None:
    DATA_ROOT = os.path.join(DATA_ROOT, "NLST/NLST")


def load_keypoints(path: str):
    with open(path, "r") as fi:
        reader = csv.reader(fi)
        data = [row for row in reader]
        data = np.stack(data)
        data = data.astype(np.float32)
    return data


class NLSTDataset(Dataset):
    def __init__(self, data_root: Optional[str] = DATA_ROOT, split: str = 'train', winsorize: bool = True):
        if data_root is None:
            raise ValueError("data_root is not specified")
        assert split in ['train', 'val', 'test']
        self.data_root = Path(data_root)
        self.winsorize = winsorize
        self.split = split
        with open(self.data_root / "NLST_dataset.json", "r") as fi:
            data = json.load(fi)

        if split == 'train':
            pairs = data['training_paired_images']
        elif split == 'val':
            pairs = data['registration_val']
        elif split == 'test':
            pairs = data['registration_test']

        for pair in pairs:
            fixed_base = Path(pair['fixed']).stem.replace('.nii', '')  # e.g. NLST_0001_0000
            moving_base = Path(pair['moving']).stem.replace('.nii', '')  # e.g. NLST_0001_0001

            if split == 'train':
                pair['fixed_kps'] = str(self.data_root / f"keypointsTr/{fixed_base}.csv")
                pair['moving_kps'] = str(self.data_root / f"keypointsTr/{moving_base}.csv")
            else:
                pair['fixed_kps'] = None
                pair['moving_kps'] = None

            pair['fixed_mask'] = str(self.data_root / f"masksTr/{fixed_base}.nii.gz")
            pair['moving_mask'] = str(self.data_root / f"masksTr/{moving_base}.nii.gz")
            pair['fixed'] = str(self.data_root / pair['fixed'].lstrip('./'))
            pair['moving'] = str(self.data_root / pair['moving'].lstrip('./'))

        self.pairs = pairs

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
        fixedmask = Image.load_file(pair['fixed_mask'])
        movingmask = Image.load_file(pair['moving_mask'])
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
