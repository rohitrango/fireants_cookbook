from webbrowser import BackgroundBrowser
import torch
from torch.utils.data import Dataset, DataLoader
import SimpleITK as sitk
from fireants.io.image import Image, BatchedImages
from glob import glob
from natsort import natsorted
import os

def seg_contiguous_preprocessor(array: torch.Tensor) -> torch.Tensor:
    ''' get contiguous segmentation mask '''
    labels = torch.unique(array)
    new_array = torch.zeros_like(array)
    for newlabel, label in enumerate(labels):
        new_array[array == label] = newlabel
    return new_array

def ultracortex_collate_fn(batch):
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

ignore_subjects = [37, 45, 57]

class UltracortexInterSubjectDataset(Dataset):
    def __init__(self, data_dir: str, seg_dir: str = "manual_segmentation", img_dir: str = "skullstrips", background_label: int = 0):
        self.data_dir = data_dir
        self.segmentations = natsorted(glob(os.path.join(data_dir, seg_dir, '*.nii')))
        # filter out subjects in ignore_subjects
        def filter_func(path):
            if any([f"sub-{s}" in path for s in ignore_subjects]):
                return False
            return True
        self.segmentations = list(filter(filter_func, self.segmentations))

        self.images = [x.replace(seg_dir, img_dir).replace("_seg", "_skullstrip") for x in self.segmentations]
        assert all(os.path.exists(x) for x in self.images), "Brain masks not found"
        self.n = len(self.segmentations)
        self.background_label = background_label
    
    def __len__(self):
        return self.n * (self.n - 1)
    
    def __getitem__(self, idx):
        i, j = idx // self.n, idx % (self.n - 1) + 1   # i is from 0 to n-1, j is from 1 to n-1 (offset)
        j = (i + j) % self.n
        fixedimg = Image.load_file(self.images[i])
        movingimg = Image.load_file(self.images[j])
        fixedseg = Image.load_file(self.segmentations[i], is_segmentation=True, seg_preprocessor=seg_contiguous_preprocessor, background_seg_label=self.background_label)
        movingseg = Image.load_file(self.segmentations[j], is_segmentation=True, seg_preprocessor=seg_contiguous_preprocessor, background_seg_label=self.background_label)
        return {
            'pair_idx': (i, j),
            'fixed_img_path': self.images[i],
            'moving_img_path': self.images[j],
            'fixed_seg_path': self.segmentations[i],
            'moving_seg_path': self.segmentations[j],
            'fixed_img': fixedimg,
            'moving_img': movingimg,
            'fixed_seg': fixedseg,
            'moving_seg': movingseg,
        }
