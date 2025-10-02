## Preprocessing steps

1. Run nBEST on the brains
2. Run `preprocess.py` to crop the cerebrum / subcortical / tissue images to the mask bbox and pad to the target shape
3. Run `affinealign.py` to align the cerebrum / subcortical / tissue images to the first image
4. Run `register.py` to register the images