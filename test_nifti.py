import nibabel as nib

img = nib.load(
    r"brats_data\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData\BraTS-GLI-01665-000\BraTS-GLI-01665-000-t1c.nii.gz"
)

data = img.get_fdata()
print("✅ Loaded volume successfully")
print("Volume shape:", data.shape)
