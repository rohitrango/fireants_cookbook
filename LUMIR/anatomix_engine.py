import torch
import torch.nn.functional as F
import numpy as np
import time
import argparse
import nibabel as nib
import os
import random
from sklearn.metrics import f1_score

from anatomix.registration.convex_adam_utils import (
    extract_features,
    load_model,
)
from anatomix.registration.instance_optimization import (
    run_stage1_registration,
    run_instance_opt,
    merge_features,
)

import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import nibabel as nib
import SimpleITK as sitk
# coupled convex optimisation with adam instance optimisation

class Engine:
    def __init__(self, ckpt_path):
        self.model = load_model(ckpt_path)
    
    def extract_features(self, imagefixed, imagemoving, minclipfixed=None, maxclipfixed=None, minclipmoving=None, maxclipmoving=None):
        fixed_features, moving_features = extract_features(imagefixed, imagemoving, self.model, minclipfixed, maxclipfixed, minclipmoving, maxclipmoving)
        return fixed_features, moving_features

