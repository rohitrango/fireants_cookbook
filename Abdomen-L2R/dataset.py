import json
import os
from torch.utils.data import Dataset
from fireants.io.image import Image, BatchedImages
from pathlib import Path
from glob import glob
from typing import List, Dict
import torch
import numpy as np

def filter_item(item, modality):
    img = item[0]
    return f"{modality}.nii" in img
        
import json

def collate_fn(batch: List[Dict]):
    batched = {}
    for key in batch[0].keys():
        if isinstance(batch[0][key], Image):
            batched[key] = BatchedImages([item[key] for item in batch])
        else:
            batched[key] = torch.utils.data.dataloader.default_collate([item[key] for item in batch])
    return batched

class AbdomenMRCTDataset(Dataset):
    def __init__(self, dataroot, split="val", transform=None):
        self.transform = transform
        # with open(json_path, 'r') as f:
        #     data = json.load(f)
        # Expecting data to be a list of dicts with 'mr' and 'ct' keys
        self.dataroot = Path(dataroot)
        labels = sorted(glob(str(self.dataroot / "labelsTr" / "*.nii.gz")))
        masks = [x.replace("labelsTr", "masksTr") for x in labels]
        images = [x.replace("labelsTr", "imagesTr") for x in labels]
        item = [(img, msk, lab) for img, msk, lab in zip(images, masks, labels)]
        self.items0 = list(filter(lambda x: filter_item(x, "0000"), item))
        self.items1 = list(filter(lambda x: filter_item(x, "0001"), item))

    def __len__(self):
        return min(len(self.items0), len(self.items1))
    
    def normalize(self, img):
        imgnp = img.array.cpu().numpy()
        p1 = np.percentile(imgnp, 2)
        p2 = np.percentile(imgnp, 98)
        img.array = torch.clamp(img.array, p1, p2)
        img.array = (img.array - p1) / (p2 - p1)
        return img
    
    def preprocess_and_load(self, filepath_tuple):
        img_path, mask_path, label_path = filepath_tuple
        img = Image.load_file(img_path)  # Placeholder for actual image loading
        mask = Image.load_file(mask_path)  # Placeholder for actual mask loading
        label = Image.load_file(label_path, is_segmentation=True, max_seg_label=4, background_seg_label=-1)  # Placeholder for actual label loading
        img = self.normalize(img)
        img.array = img.array * mask.array  # Apply mask
        # Add any preprocessing steps here
        return img, mask, label

    def __getitem__(self, idx):
        fixed = self.items0[idx]
        moving = self.items1[idx]
        fixed_img, fixed_mask, fixed_lab = self.preprocess_and_load(fixed)
        moving_img, moving_mask, moving_lab = self.preprocess_and_load(moving)
        return {
            "fixed_img": fixed_img,
            "fixed_seg": fixed_lab,
            "moving_img": moving_img,
            "moving_seg": moving_lab,
            "fixed_mask": fixed_mask,
            "moving_mask": moving_mask,
            "fixed_img_path": fixed[0],
            "fixed_seg_path": fixed[2],
            "moving_img_path": moving[0],
            "moving_seg_path": moving[2],
        }
