from webbrowser import BackgroundBrowser
import torch
from torch.utils.data import Dataset, DataLoader
import SimpleITK as sitk
from fireants.io.image import Image, BatchedImages
from glob import glob
from natsort import natsorted
from pathlib import Path
import os
import json

def seg_contiguous_preprocessor(array: torch.Tensor) -> torch.Tensor:
    ''' get contiguous segmentation mask '''
    labels = torch.unique(array)
    new_array = torch.zeros_like(array)
    for newlabel, label in enumerate(labels):
        new_array[array == label] = newlabel
    return new_array

def lumir_collate_fn(batch):
    # Collate images into BatchedImages, everything else default
    batched = {}
    for key in batch[0].keys():
        if isinstance(batch[0][key], Image):
            # Convert list of Images to BatchedImages
            batched[key] = BatchedImages([item[key] for item in batch])
        else:
            # Default collation for non-Image data
            batched[key] = torch.utils.data.dataloader.default_collate([item[key] for item in batch])
    return batched

class LUMIRDataset(Dataset):
    def __init__(self, data_root: str, split: str = 'val'):
        self.data_root = Path(data_root)
        self.split = split
        with open(self.data_root / f"lumir_{split}.json", "r") as fi:
            data = json.load(fi)
        self.pairs = data['pairs']
        self.background_label = 0

    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        datum = self.pairs[idx]
        for k, v in datum.items():
            if k == 'id':
                continue
            datum[k] = str(self.data_root / "/".join(v.split("/")[-2:]))
        fixedimg = Image.load_file(str(self.data_root / datum['f_img']))
        movingimg = Image.load_file(str(self.data_root / datum['m_img']))
        fixedseg = Image.load_file(str(self.data_root / datum['f_seg']), is_segmentation=True, seg_preprocessor=seg_contiguous_preprocessor, background_seg_label=self.background_label)
        movingseg = Image.load_file(str(self.data_root / datum['m_seg']), is_segmentation=True, seg_preprocessor=seg_contiguous_preprocessor, background_seg_label=self.background_label)
        return {
            'pair_idx': idx,
            'fixed_img_path': datum['f_img'],
            'moving_img_path': datum['m_img'],
            'fixed_seg_path': datum['f_seg'],
            'moving_seg_path': datum['m_seg'],
            'fixed_img': fixedimg,
            'moving_img': movingimg,
            'fixed_seg': fixedseg,
            'moving_seg': movingseg,
        }
