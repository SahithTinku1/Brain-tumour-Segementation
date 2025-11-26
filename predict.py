import os
import torch
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from model_3d_unet_gnn import UNet3D_GNN

# ---------------- USER INPUT ----------------
# Put the path to the MRI file you want to test here:
INPUT_FILE = r"brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/BraTS-GLI-01665-000/BraTS-GLI-01665-000-t1c.nii.gz"

# ---------------- SYSTEM SETUP ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "unet3d_brats_gnn.pth"
PATCH = (slice(50, 150), slice(50, 150), slice(30, 90)) # The brain area your model knows

# ---------------- HELPER FUNCTIONS ----------------
def normalize(img):
    """Makes the image readable by the AI (Z-score normalization)"""
    img = img.astype(np.float32)
    mask = img > 0
    if mask.sum() > 0:
        m = img[mask].mean()
        s = img[mask].std()
        img[mask] = (img[mask] - m) / (s + 1e-8)
    return img

def load_and_prep(path):
    # 1. Load NIfTI file
    nii = nib.load(path)
    data = nii.get_fdata()
    
    # 2. Crop to the standard patch
    crop = data[PATCH]
    
    # 3. Normalize (Crucial!)
    norm_crop = normalize(crop)
    
    # 4. Turn into Tensor
    return torch.from_numpy(norm_crop).float().unsqueeze(0).unsqueeze(0).to(device), crop

# ---------------- MAIN PREDICTION ----------------
print(f"🔄 Loading AI Model from {MODEL_PATH}...")
model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=4).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print(f"🧠 Reading MRI: {os.path.basename(INPUT_FILE)}...")
input_tensor, original_crop = load_and_prep(INPUT_FILE)

with torch.no_grad():
    pred_logits = model(input_tensor)
    pred_mask = torch.argmax(pred_logits, dim=1).cpu().numpy()[0] # Output shape: (D, H, W)

# ---------------- RESULT ANALYSIS ----------------
# We check if the mask has any non-zero pixels (classes 1, 2, or 3)
tumor_pixels = np.sum(pred_mask > 0)
total_pixels = pred_mask.size
tumor_percentage = (tumor_pixels / total_pixels) * 100

print("\n" + "="*40)
print("       🧬 DIAGNOSTIC REPORT 🧬")
print("="*40)

if tumor_pixels > 50: # Threshold to ignore tiny noise
    print(f"🚨 RESULT: TUMOR DETECTED")
    print(f"📉 Tumor Size: {tumor_pixels} voxels")
    print(f"📊 Coverage:   {tumor_percentage:.2f}% of scanned area")
    
    # Identify sub-types
    has_core = 3 in pred_mask # Label 3/4
    has_edema = 2 in pred_mask
    if has_core:
        print("⚠️  Severity:  HIGH (Necrotic Core Detected)")
    elif has_edema:
        print("⚠️  Severity:  MODERATE (Edema Detected)")
        
    # --- VISUALIZATION (Only if tumor found) ---
    plt.figure(figsize=(10, 5))
    
    # Pick best slice
    counts = np.sum(pred_mask > 0, axis=(0,1))
    z_slice = np.argmax(counts)
    
    # Needs resizing if shapes don't match exactly (simple visual fix)
    # We just show the center slice of what we have
    
    plt.subplot(1, 2, 1)
    plt.imshow(original_crop[:, :, z_slice], cmap='gray')
    plt.title("MRI Scan Input")
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.imshow(original_crop[:, :, z_slice], cmap='gray', alpha=0.6)
    plt.imshow(pred_mask[:, :, z_slice], cmap='magma', alpha=0.6, vmin=0, vmax=3)
    plt.title(f"AI Detection (Slice {z_slice})")
    plt.axis("off")
    
    plt.tight_layout()
    plt.show()

else:
    print(f"✅ RESULT: NO TUMOR DETECTED")
    print("   The scan appears clear in the analyzed region.")

print("="*40 + "\n")