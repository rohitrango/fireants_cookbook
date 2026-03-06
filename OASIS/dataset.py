import csv
import torch
from torch.utils.data import Dataset
from typing import Dict, List

from fireants.io.image import Image, BatchedImages


def oasis_collate_fn(batch: List[Dict]):
    batched = {}
    for key in batch[0].keys():
        if isinstance(batch[0][key], Image):
            batched[key] = BatchedImages([item[key] for item in batch])
        else:
            batched[key] = torch.utils.data.dataloader.default_collate([item[key] for item in batch])
    return batched


class OASISDataset(Dataset):
    """Dataset for neurite-OASIS pairs loaded from a CSV file.

    The CSV must have columns: fix_image, fix_label, mov_image, mov_label
    Labels are seg35 (35 foreground structures, integer-valued).
    """

    N_LABELS = 35

    def __init__(self, csv_path: str) -> None:
        super().__init__()
        self.pairs = []
        with open(csv_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.pairs.append(row)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        row = self.pairs[idx]
        fixed_img  = Image.load_file(row['fix_image'])
        moving_img = Image.load_file(row['mov_image'])
        fixed_seg  = Image.load_file(row['fix_label'],  is_segmentation=True)
        moving_seg = Image.load_file(row['mov_label'], is_segmentation=True)
        return {
            'pair_idx':        idx,
            'fixed_img_path':  row['fix_image'],
            'moving_img_path': row['mov_image'],
            'fixed_seg_path':  row['fix_label'],
            'moving_seg_path': row['mov_label'],
            'fixed_img':       fixed_img,
            'moving_img':      moving_img,
            'fixed_seg':       fixed_seg,
            'moving_seg':      moving_seg,
        }
