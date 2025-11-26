import torch
import nibabel as nib
from model_3d_unet import UNet3D

print("Loading data...")

img = nib.load(
    r"brats_data\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData\BraTS-GLI-01665-000\BraTS-GLI-01665-000-t1c.nii.gz"
)
mask = nib.load(
    r"brats_data\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData\BraTS-GLI-01665-000\BraTS-GLI-01665-000-seg.nii.gz"
)

x = img.get_fdata()
y = mask.get_fdata()

print("Original shape:", x.shape)

# Crop a smaller 3D patch
x = x[50:150, 50:150, 30:90]
y = y[50:150, 50:150, 30:90]

print("Cropped shape:", x.shape)

# ✅ FIXED: remap BraTS labels
y[y == 4] = 3

# Convert to tensors
x = torch.tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (B, C, D, H, W)
y = torch.tensor(y, dtype=torch.long).unsqueeze(0)                  # (B, D, H, W)

model = UNet3D()

optim = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = torch.nn.CrossEntropyLoss()

print("Running forward pass...")

pred = model(x)

# ✅ Match sizes safely
_, _, Dp, Hp, Wp = pred.shape
y = y[:, :min(Dp, y.shape[1]), :min(Hp, y.shape[2]), :min(Wp, y.shape[3])]

loss = loss_fn(pred, y)

loss.backward()
optim.step()

print("✅ Training step completed. Loss:", loss.item())
