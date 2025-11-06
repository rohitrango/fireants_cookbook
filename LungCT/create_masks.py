# script to create masks
from glob import glob
import SimpleITK as sitk
import scipy.ndimage as ndi
import numpy as np

images = sorted(glob("imagesTr/*"))

for img in images:
    outimg = img.replace("imagesTr", "masksTr")
    itkimg = sitk.ReadImage(img)
    print(f"Loading {img}")
    data = sitk.GetArrayFromImage(itkimg)
    mask = (np.abs(data) < 1e-5).astype(int)
    labeled, ncomp = ndi.label(mask)
    sizes = [np.sum(labeled == i) for i in range(1, ncomp+1)]
    max2indices = np.argsort(sizes)[-2:]
    if len(max2indices) >= 2:
        mask = (labeled == max2indices[0]+1 ) | (labeled == max2indices[1] + 1)
    else:
        mask = (labeled == max2indices[0]+1)
    print(sizes)
    sitkmask = sitk.GetImageFromArray(mask.astype(np.uint8))
    sitkmask.CopyInformation(itkimg)
    sitk.WriteImage(sitkmask, outimg)
    print(f"Written mask to {outimg}\n")

