import torch
import nibabel as nib
import numpy as np
from model_3d_unet_gnn import UNet3D_GNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("✅ Using device:", device)

# same cropping & class config
PATCH = (slice(50,150), slice(50,150), slice(30,90))

def fix_labels(mask):
    mask = mask.astype(np.int64)
    mask[mask == 4] = 3
    mask = np.clip(mask, 0, 3)
    return mask

# load model
model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=4).to(device)
model.load_state_dict(torch.load("unet3d_brats_gnn.pth", map_location=device))
model.eval()

# pick a case you like
CASE = "BraTS-GLI-01665-000"
t1c_path = fr"brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/{CASE}/{CASE}-t1c.nii.gz"
seg_path = fr"brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/{CASE}/{CASE}-seg.nii.gz"

img = nib.load(t1c_path).get_fdata()
mask = nib.load(seg_path).get_fdata()

d,h,w = PATCH
img = img[d,h,w]
mask = mask[d,h,w]
mask = fix_labels(mask)

x = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
y = torch.tensor(mask, dtype=torch.long).unsqueeze(0).to(device)

print("🧠 Running prediction...")
with torch.no_grad():
    pred = model(x)

pred_labels = torch.argmax(pred, dim=1)  # (1,D,H,W)

# crop GT to match pred
_, Dp, Hp, Wp = pred_labels.shape
y = y[:, :Dp, :Hp, :Wp]

acc = (pred_labels == y).float().mean()
print(f"✅ Pixel Accuracy: {acc.item() * 100:.2f}%")

# save prediction
out_np = pred_labels.cpu().numpy()[0].astype(np.uint8)
nib.save(nib.Nifti1Image(out_np, affine=np.eye(4)), "pred_output.nii.gz")
print("✅ Saved prediction as pred_output.nii.gz")
