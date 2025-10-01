import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from fireants.io.image import Image, BatchedImages
import json

def seg_contiguous_preprocessor(array: torch.Tensor) -> torch.Tensor:
    labels = torch.unique(array)
    new_array = torch.zeros_like(array)
    for newlabel, label in enumerate(labels):
        new_array[array == label] = newlabel
    return new_array

def nimh_collate_fn(batch: List[Dict]):
    batched = {}
    for key in batch[0].keys():
        if isinstance(batch[0][key], Image):
            batched[key] = BatchedImages([item[key] for item in batch])
        else:
            batched[key] = torch.utils.data.dataloader.default_collate([item[key] for item in batch])
    return batched

class NIMHDataset(Dataset):
    """Torch dataset for NIMH data tree.
    """

    def __init__(
        self,
        json_path: str,
    ) -> None:
        super().__init__()
        self.json_path = json_path
        with open(self.json_path, "r") as f:
            self.data = json.load(f)['pairs']
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        datum = self.data[idx]
        fixedimg = Image.load_file(datum['f_img'])
        movingimg = Image.load_file(datum['m_img'])
        fixedseg = Image.load_file(datum['f_seg'], is_segmentation=True, seg_preprocessor=seg_contiguous_preprocessor)
        movingseg = Image.load_file(datum['m_seg'], is_segmentation=True, seg_preprocessor=seg_contiguous_preprocessor)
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
