import os
import torch
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from model_3d_unet_gnn import UNet3D_GNN

# ---------------- CONFIGURATION ----------------
# Use the exact same case and paths
CASE = "BraTS-GLI-01665-000"
DATA_DIR = "brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
MODEL_PATH = "unet3d_brats_gnn.pth"

# The patch coordinates used during training
PATCH_SLICE = (slice(50, 150), slice(50, 150), slice(30, 90))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Visualizing Case: {CASE} on {device}")

# ---------------- HELPER FUNCTIONS ----------------

def normalize(img):
    """
    CRITICAL: Must match training normalization exactly.
    Z-score normalization on non-zero pixels.
    """
    img = img.astype(np.float32)
    mask = img > 0
    if mask.sum() > 0:
        m = img[mask].mean()
        s = img[mask].std()
        img[mask] = (img[mask] - m) / (s + 1e-8)
    return img

def center_crop_to_match(data_to_crop, target_shape):
    """
    Crops the center of 'data_to_crop' to match 'target_shape'.
    Needed because Model Output (96x96x56) is smaller than Input (100x100x60).
    """
    d_in, h_in, w_in = data_to_crop.shape
    d_t, h_t, w_t = target_shape

    d1 = (d_in - d_t) // 2
    h1 = (h_in - h_t) // 2
    w1 = (w_in - w_t) // 2
    
    return data_to_crop[d1:d1+d_t, h1:h1+h_t, w1:w1+w_t]

# ---------------- 1. LOAD DATA & MODEL ----------------

# Load paths
t1c_path = os.path.join(DATA_DIR, CASE, f"{CASE}-t1c.nii.gz")
seg_path = os.path.join(DATA_DIR, CASE, f"{CASE}-seg.nii.gz")

print("   Loading MRI and Ground Truth...")
img_full = nib.load(t1c_path).get_fdata()
mask_full = nib.load(seg_path).get_fdata()

# Load Model
print("   Loading Model...")
model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=4).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ---------------- 2. PREPARE INPUT (THE FIX) ----------------

# A. Crop the patch
img_patch_raw = img_full[PATCH_SLICE]
mask_patch_raw = mask_full[PATCH_SLICE]

# B. Normalize (This fixes the "Red Blob" / 12% accuracy issue)
img_patch_norm = normalize(img_patch_raw.copy())

# C. Convert to Tensor
x = torch.from_numpy(img_patch_norm).float().unsqueeze(0).unsqueeze(0).to(device)

# ---------------- 3. RUN PREDICTION ----------------

print("🧠 Running Inference...")
with torch.no_grad():
    pred_logits = model(x)
    pred_labels = torch.argmax(pred_logits, dim=1).cpu().numpy()[0] # (D, H, W)

print(f"   Prediction shape: {pred_labels.shape}")

# ---------------- 4. ALIGN DATA FOR VISUALIZATION ----------------

# The model output (e.g., 96x96x56) is slightly smaller than input (100x100x60)
# We must crop the Raw MRI and Ground Truth to match the prediction size
# so they overlay perfectly.

target_shape = pred_labels.shape # (D, H, W)

mri_display = center_crop_to_match(img_patch_raw, target_shape)
gt_display = center_crop_to_match(mask_patch_raw, target_shape)
pred_display = pred_labels

# Normalize MRI for display brightness (0 to 1 range)
mri_display_norm = (mri_display - mri_display.min()) / (mri_display.max() - mri_display.min())

# Pick the Middle Slice
slice_idx = target_shape[0] // 2
mri_slice = mri_display_norm[slice_idx]
pred_slice = pred_display[slice_idx]
gt_slice = gt_display[slice_idx]

# ---------------- 5. VISUALIZATION ----------------

print("🎨 Generating Plot...")

# Create outline for prediction
tumor_mask = pred_slice > 0
eroded_mask = ndimage.binary_erosion(tumor_mask, iterations=1)
outline = tumor_mask ^ eroded_mask
outline_rgba = np.zeros((*mri_slice.shape, 4))
outline_rgba[outline] = [1, 0, 0, 1] # Red outline

# Setup Figure
plt.figure(figsize=(20, 6))

# A. MRI Only
plt.subplot(1, 4, 1)
plt.imshow(mri_slice, cmap="gray")
plt.title("MRI Scan (Normal Brain)", fontsize=14)
plt.axis("off")

# B. Ground Truth (What it SHOULD be)
plt.subplot(1, 4, 2)
plt.imshow(mri_slice, cmap="gray", alpha=0.6)
plt.imshow(gt_slice, cmap="jet", alpha=0.5, vmin=0, vmax=3)
plt.title("Ground Truth (Actual Tumor)", fontsize=14)
plt.axis("off")

# C. Prediction (What your model found)
plt.subplot(1, 4, 3)
plt.imshow(mri_slice, cmap="gray")
plt.imshow(pred_slice, cmap="magma", alpha=0.6, vmin=0, vmax=3)
plt.imshow(outline_rgba) # Add the red outline
plt.title("AI Prediction + Outline", fontsize=14)
plt.axis("off")

# D. Zoomed View (For detail)
plt.subplot(1, 4, 4)

# Find center of tumor to zoom in
if np.any(tumor_mask):
    y_indices, x_indices = np.where(tumor_mask)
    y_center, x_center = int(np.mean(y_indices)), int(np.mean(x_indices))
else:
    y_center, x_center = mri_slice.shape[0]//2, mri_slice.shape[1]//2

zoom_size = 25 # Zoom level
y_min = max(0, y_center - zoom_size)
y_max = min(mri_slice.shape[0], y_center + zoom_size)
x_min = max(0, x_center - zoom_size)
x_max = min(mri_slice.shape[1], x_center + zoom_size)

plt.imshow(mri_slice[y_min:y_max, x_min:x_max], cmap="gray")
plt.imshow(pred_slice[y_min:y_max, x_min:x_max], cmap="magma", alpha=0.6, vmin=0, vmax=3)
plt.imshow(outline_rgba[y_min:y_max, x_min:x_max]) # Outline on zoom too!
plt.title("Zoomed Area", fontsize=14)
plt.axis("off")

plt.tight_layout()
plt.show()

print("✅ Visualization Complete!")