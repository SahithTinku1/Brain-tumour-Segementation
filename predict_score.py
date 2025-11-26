import os
import torch
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from model_3d_unet_gnn import UNet3D_GNN

# ---------------- USER INPUT ----------------
# Path to the MRI file (Input)
INPUT_FILE = r"brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/BraTS-GLI-01665-000/BraTS-GLI-01665-000-t1c.nii.gz"

# ---------------- SYSTEM SETUP ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "unet3d_brats_gnn.pth"
PATCH = (slice(50, 150), slice(50, 150), slice(30, 90))

# ---------------- HELPER FUNCTIONS ----------------
def normalize(img):
    img = img.astype(np.float32)
    mask = img > 0
    if mask.sum() > 0:
        m = img[mask].mean()
        s = img[mask].std()
        img[mask] = (img[mask] - m) / (s + 1e-8)
    return img

def fix_labels(mask):
    """Remap 4 -> 3 to match training"""
    mask = mask.astype(np.int64)
    mask[mask == 4] = 3
    mask[~np.isin(mask, [0, 1, 2, 3])] = 0
    return mask

def calculate_accuracy(pred, target):
    """
    Calculates how 'right' you are using Dice Score.
    Returns: Percentage (0% to 100%)
    """
    smooth = 1e-5
    # Flatten arrays
    p = pred.flatten()
    t = target.flatten()
    
    # We only care about Tumor pixels (Labels 1, 2, 3)
    # 0 is background, so we ignore it to be strict
    p_tumor = (p > 0).astype(float)
    t_tumor = (t > 0).astype(float)
    
    intersection = (p_tumor * t_tumor).sum()
    union = p_tumor.sum() + t_tumor.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice * 100

# ---------------- MAIN ----------------
print(f"🔄 Loading AI Model...")
model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=4).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# 1. Load Input MRI
print(f"🧠 Reading MRI...")
nii_img = nib.load(INPUT_FILE)
img_data = nii_img.get_fdata()[PATCH]
img_norm = normalize(img_data)
input_tensor = torch.from_numpy(img_norm).float().unsqueeze(0).unsqueeze(0).to(device)

# 2. Try to find Ground Truth (Answer Key)
folder = os.path.dirname(INPUT_FILE)
filename = os.path.basename(INPUT_FILE)
# Assume naming convention: replace '-t1c' with '-seg'
seg_filename = filename.replace("-t1c", "-seg")
SEG_FILE = os.path.join(folder, seg_filename)

has_ground_truth = os.path.exists(SEG_FILE)

# 3. Run Prediction
print("⚡ Running AI Prediction...")
with torch.no_grad():
    pred_logits = model(input_tensor)
    pred_mask = torch.argmax(pred_logits, dim=1).cpu().numpy()[0]

# ---------------- SCORING REPORT ----------------
print("\n" + "="*50)
print("             🎯 ACCURACY REPORT 🎯")
print("="*50)

if has_ground_truth:
    print(f"✅ Ground Truth Found: {seg_filename}")
    
    # Load and Fix Label
    gt_data = nib.load(SEG_FILE).get_fdata()[PATCH]
    gt_mask = fix_labels(gt_data)
    
    # Calculate Score
    # We must crop GT to match Prediction size (96 vs 100)
    d_diff = (gt_mask.shape[0] - pred_mask.shape[0]) // 2
    h_diff = (gt_mask.shape[1] - pred_mask.shape[1]) // 2
    w_diff = (gt_mask.shape[2] - pred_mask.shape[2]) // 2
    
    gt_cropped = gt_mask[
        d_diff : d_diff + pred_mask.shape[0],
        h_diff : h_diff + pred_mask.shape[1],
        w_diff : w_diff + pred_mask.shape[2]
    ]
    
    score = calculate_accuracy(pred_mask, gt_cropped)
    
    print(f"\n📢 HOW RIGHT IS THE AI?")
    print(f"   Your Prediction is {score:.2f}% Correct (Dice Score)")
    
    if score > 80:
        print("   🌟 RATING: EXCELLENT")
    elif score > 60:
        print("   ✅ RATING: GOOD")
    else:
        print("   ⚠️ RATING: NEEDS IMPROVEMENT")

    # Visualization
    z = np.argmax(np.sum(gt_cropped > 0, axis=(0,1))) # Best slice
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(gt_cropped[:, :, z], cmap='jet', vmin=0, vmax=3)
    plt.title("Doctor's Answer (Ground Truth)")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(pred_mask[:, :, z], cmap='magma', vmin=0, vmax=3)
    plt.title("AI Prediction")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    # Overlay Green (Correct) and Red (Wrong)
    diff = np.zeros((*pred_mask.shape, 3))
    # Green where they match (TP)
    match = (pred_mask > 0) & (pred_mask == gt_cropped)
    # Red where AI missed or guessed wrong
    mismatch = (pred_mask != gt_cropped) & ((pred_mask > 0) | (gt_cropped > 0))
    
    diff[match] = [0, 1, 0] # Green
    diff[mismatch] = [1, 0, 0] # Red
    
    plt.imshow(diff[:, :, z])
    plt.title("Green = Correct, Red = Wrong")
    plt.axis('off')
    
    plt.show()

else:
    print("❌ No Ground Truth file found (-seg.nii.gz).")
    print("   I cannot calculate a percentage without the answer key.")
    print("   (I can still show you the detection, but not the score.)")

print("="*50 + "\n")