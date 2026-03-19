import json
import os
from torch.utils.data import Dataset
from fireants.io.image import Image, BatchedImages
from pathlib import Path
from glob import glob
from typing import List, Dict
import torch
import numpy as np


def collate_fn(batch: List[Dict]):
    batched = {}
    for key in batch[0].keys():
        if isinstance(batch[0][key], Image):
            batched[key] = BatchedImages([item[key] for item in batch])
        else:
            batched[key] = torch.utils.data.dataloader.default_collate([item[key] for item in batch])
    return batched


class AbdomenMRCTDataset(Dataset):
    '''
    Abdomen MR-CT dataset (Learn2Reg).

    split="val"   → 3 official same-subject CT→MR pairs (from registration_val in JSON)
    split="train" → 8 same-subject paired training images (training_paired_images in JSON)
    split="all"   → all available same-subject paired images (union of train+val from JSON)
    split="cross" → 48 cross-modal pairs from training['0'] (MR) × training['1'] (CT) by index
                    This matches the original Exp 1 evaluation (48 pairs).

    The JSON defines explicit (fixed=CT, moving=MR) pairs; we respect those rather than
    constructing arbitrary cross-index pairings from all files.
    '''
    def __init__(self, dataroot, split="val", transform=None):
        self.transform = transform
        self.dataroot = Path(dataroot)

        json_path = self.dataroot / "AbdomenMRCT_dataset.json"
        with open(json_path, 'r') as f:
            meta = json.load(f)

        if split == "val":
            pairs_raw = meta["registration_val"]
        elif split == "train":
            pairs_raw = [{'fixed': p['0'], 'moving': p['1']}
                         for p in meta["training_paired_images"]]
        elif split == "all":
            val_pairs = meta["registration_val"]
            train_pairs = [{'fixed': p['0'], 'moving': p['1']}
                           for p in meta["training_paired_images"]]
            # deduplicate by (fixed, moving) key
            seen = set()
            pairs_raw = []
            for p in train_pairs + val_pairs:
                key = (p['fixed'], p['moving'])
                if key not in seen:
                    seen.add(key)
                    pairs_raw.append(p)
        elif split == "cross":
            # Pair training MR (modality 0) with CT (modality 1) by index — gives 48 pairs
            mr_list = meta["training"]["0"]
            ct_list = meta["training"]["1"]
            pairs_raw = [{'fixed': mr['image'], 'moving': ct['image'],
                          'fixed_label': mr['label'], 'moving_label': ct['label'],
                          'fixed_mask': mr['mask'], 'moving_mask': ct['mask']}
                         for mr, ct in zip(mr_list, ct_list)]
        else:
            raise ValueError(f"Unknown split '{split}'. Choose from: val, train, all, cross")

        # Resolve paths: JSON uses './' prefix relative to dataroot
        self.pairs = []
        skipped = 0
        for p in pairs_raw:
            fixed_img   = str(self.dataroot / p['fixed'].lstrip('./'))
            moving_img  = str(self.dataroot / p['moving'].lstrip('./'))
            # cross split carries explicit label/mask paths; others derive by dir substitution
            if 'fixed_label' in p:
                fixed_label  = str(self.dataroot / p['fixed_label'].lstrip('./'))
                moving_label = str(self.dataroot / p['moving_label'].lstrip('./'))
                fixed_mask   = str(self.dataroot / p['fixed_mask'].lstrip('./'))
                moving_mask  = str(self.dataroot / p['moving_mask'].lstrip('./'))
            else:
                fixed_label  = fixed_img.replace('imagesTr', 'labelsTr')
                moving_label = moving_img.replace('imagesTr', 'labelsTr')
                fixed_mask   = fixed_img.replace('imagesTr', 'masksTr')
                moving_mask  = moving_img.replace('imagesTr', 'masksTr')
            # Skip pairs with missing files (e.g. A000x-prefixed MR files)
            if not (os.path.exists(fixed_img) and os.path.exists(moving_img)):
                skipped += 1
                continue
            self.pairs.append((fixed_img, fixed_mask, fixed_label,
                               moving_img, moving_mask, moving_label))

        if skipped:
            print(f"AbdomenMRCTDataset split='{split}': skipped {skipped} pairs with missing files")
        print(f"AbdomenMRCTDataset split='{split}': {len(self.pairs)} pairs")

    def __len__(self):
        return len(self.pairs)

    def normalize(self, img):
        imgnp = img.array.cpu().numpy()
        p1 = np.percentile(imgnp, 2)
        p2 = np.percentile(imgnp, 98)
        img.array = torch.clamp(img.array, p1, p2)
        img.array = (img.array - p1) / (p2 - p1)
        return img

    def preprocess_and_load(self, img_path, mask_path, label_path):
        img   = Image.load_file(img_path)
        mask  = Image.load_file(mask_path)
        label = Image.load_file(label_path, is_segmentation=True,
                                max_seg_label=4, background_seg_label=-1)
        img = self.normalize(img)
        img.array = img.array * mask.array
        return img, mask, label

    def __getitem__(self, idx):
        fixed_img_path, fixed_mask_path, fixed_label_path, \
            moving_img_path, moving_mask_path, moving_label_path = self.pairs[idx]

        fixed_img,  fixed_mask,  fixed_lab  = self.preprocess_and_load(
            fixed_img_path, fixed_mask_path, fixed_label_path)
        moving_img, moving_mask, moving_lab = self.preprocess_and_load(
            moving_img_path, moving_mask_path, moving_label_path)

        return {
            "fixed_img":       fixed_img,
            "fixed_seg":       fixed_lab,
            "fixed_mask":      fixed_mask,
            "moving_img":      moving_img,
            "moving_seg":      moving_lab,
            "moving_mask":     moving_mask,
            "fixed_img_path":  fixed_img_path,
            "fixed_seg_path":  fixed_label_path,
            "moving_img_path": moving_img_path,
            "moving_seg_path": moving_label_path,
        }
