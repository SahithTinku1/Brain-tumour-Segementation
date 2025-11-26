import os
import torch
import nibabel as nib
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
from model_3d_unet_gnn import UNet3D_GNN

# ---------------- CONFIGURATION ----------------
DATA_DIR = "brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
PATCH = (slice(50, 150), slice(50, 150), slice(30, 90))
EPOCHS = 30
MAX_TRAIN_CASES = 100 
MAX_VAL_CASES = 20    
LR = 1e-4
NUM_CLASSES = 4

# ---------------- DEVICE SETUP ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Configuration: {EPOCHS} Epochs | Device: {device}")

# ---------------- PREPARATION ----------------
all_cases = [d for d in os.listdir(DATA_DIR) if d.startswith("BraTS")]
all_cases.sort()
split_idx = int(len(all_cases) * 0.9)
train_list = all_cases[:split_idx]
val_list = all_cases[split_idx:]
print(f"✅ Data Split: {len(train_list)} Training | {len(val_list)} Validation")

# Lists to store history for plotting
history = {'loss': [], 'val_dice': []}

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
    mask = mask.astype(np.int64)
    mask[mask == 4] = 3
    mask[~np.isin(mask, [0, 1, 2, 3])] = 0
    return mask

def augment_data(img, mask):
    # Random Flip Left-Right
    if np.random.rand() > 0.5:
        img = np.flip(img, axis=1)
        mask = np.flip(mask, axis=1)
    # Random Flip Up-Down
    if np.random.rand() > 0.5:
        img = np.flip(img, axis=0)
        mask = np.flip(mask, axis=0)
    # Random Brightness
    if np.random.rand() > 0.5:
        factor = np.random.uniform(0.9, 1.1)
        img = img * factor
    return img.copy(), mask.copy()

def center_crop_to_match(data, target_shape):
    d_in, h_in, w_in = data.shape
    d_t, h_t, w_t = target_shape
    d1 = (d_in - d_t) // 2
    h1 = (h_in - h_t) // 2
    w1 = (w_in - w_t) // 2
    return data[d1:d1+d_t, h1:h1+h_t, w1:w1+w_t]

def save_validation_heatmap(epoch, img_tensor, gt_tensor, pred_tensor):
    """ Saves a visual comparison (Heatmap) of the first validation case """
    # Convert back to numpy (Taking middle slice of batch 0)
    img = img_tensor[0, 0].cpu().numpy()
    gt = gt_tensor[0].cpu().numpy()
    pred = torch.argmax(pred_tensor[0], dim=0).cpu().numpy()
    
    # Crop img and gt to match pred
    img = center_crop_to_match(img, pred.shape)
    gt = center_crop_to_match(gt, pred.shape)
    
    # Pick middle slice
    z = pred.shape[0] // 2
    
    plt.figure(figsize=(15, 5))
    
    # 1. MRI
    plt.subplot(1, 3, 1)
    plt.imshow(img[z], cmap='gray')
    plt.title(f"Epoch {epoch+1} - MRI Input")
    plt.axis('off')
    
    # 2. Ground Truth
    plt.subplot(1, 3, 2)
    plt.imshow(img[z], cmap='gray', alpha=0.6)
    plt.imshow(gt[z], cmap='jet', alpha=0.6, vmin=0, vmax=3)
    plt.title("Ground Truth")
    plt.axis('off')
    
    # 3. AI Prediction (Heatmap)
    plt.subplot(1, 3, 3)
    plt.imshow(img[z], cmap='gray', alpha=0.6)
    plt.imshow(pred[z], cmap='magma', alpha=0.6, vmin=0, vmax=3)
    plt.title("AI Prediction")
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f"validation_heatmap_epoch_{epoch+1}.png")
    plt.close()

def plot_history():
    """ Saves the Loss and Accuracy Graph """
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['loss'], label='Train Loss', color='red')
    plt.title("Training Loss (Lower is Better)")
    plt.xlabel("Epoch")
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['val_dice'], label='Val Dice', color='green')
    plt.title("Validation Accuracy (Higher is Better)")
    plt.xlabel("Epoch")
    plt.grid(True)
    
    plt.savefig("training_progress.png")
    plt.close()

def combined_loss(pred, target):
    ce = F.cross_entropy(pred, target)
    smooth = 1e-5
    pred_prob = torch.softmax(pred, dim=1)
    target_onehot = F.one_hot(target, num_classes=NUM_CLASSES).permute(0, 4, 1, 2, 3).float()
    intersection = (pred_prob * target_onehot).sum(dim=(2, 3, 4))
    union = pred_prob.sum(dim=(2, 3, 4)) + target_onehot.sum(dim=(2, 3, 4))
    dice = 1.0 - (2.0 * intersection + smooth) / (union + smooth)
    return ce + dice.mean()

# ---------------- MODEL & OPTIMIZER ----------------
model = UNet3D_GNN(in_channels=1, base_channels=32, out_channels=NUM_CLASSES).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

# ---------------- MAIN LOOP ----------------
print("\n🚀 STARTING TRAINING WITH VISUALIZATION...")

for epoch in range(EPOCHS):
    print(f"\n===== Epoch {epoch + 1}/{EPOCHS} =====")
    
    # --- TRAIN ---
    model.train()
    epoch_loss = 0
    np.random.shuffle(train_list)
    
    for i, case in enumerate(train_list[:MAX_TRAIN_CASES]):
        t1c = os.path.join(DATA_DIR, case, f"{case}-t1c.nii.gz")
        seg = os.path.join(DATA_DIR, case, f"{case}-seg.nii.gz")
        
        img = normalize(nib.load(t1c).get_fdata()[PATCH])
        mask = fix_labels(nib.load(seg).get_fdata()[PATCH])
        img, mask = augment_data(img, mask)
        
        x = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(device)
        y = torch.from_numpy(mask).long().unsqueeze(0).to(device)
        
        optimizer.zero_grad()
        pred = model(x)
        
        _, _, Dp, Hp, Wp = pred.shape
        _, Dg, Hg, Wg = y.shape
        d0, h0, w0 = (Dg-Dp)//2, (Hg-Hp)//2, (Wg-Wp)//2
        y_crop = y[:, d0:d0+Dp, h0:h0+Hp, w0:w0+Wp]
        
        loss = combined_loss(pred, y_crop)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        
        if (i+1) % 10 == 0:
            print(f"   [Step {i+1}] Loss: {loss.item():.4f}")

    avg_loss = epoch_loss / MAX_TRAIN_CASES
    history['loss'].append(avg_loss)
    print(f"📉 Avg Train Loss: {avg_loss:.4f}")

    # --- VALIDATION ---
    model.eval()
    dice_scores = {1: [], 2: [], 3: []} # Store scores for each class
    
    with torch.no_grad():
        for i, case in enumerate(val_list[:MAX_VAL_CASES]):
            t1c = os.path.join(DATA_DIR, case, f"{case}-t1c.nii.gz")
            seg = os.path.join(DATA_DIR, case, f"{case}-seg.nii.gz")
            
            img = normalize(nib.load(t1c).get_fdata()[PATCH])
            mask = fix_labels(nib.load(seg).get_fdata()[PATCH])
            
            x = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(device)
            y = torch.from_numpy(mask).long().unsqueeze(0).to(device)
            
            pred = model(x)
            
            # Crop Y
            _, _, Dp, Hp, Wp = pred.shape
            _, Dg, Hg, Wg = y.shape
            d0, h0, w0 = (Dg-Dp)//2, (Hg-Hp)//2, (Wg-Wp)//2
            y_crop = y[:, d0:d0+Dp, h0:h0+Hp, w0:w0+Wp]
            
            # Save Heatmap for the FIRST case only
            if i == 0:
                save_validation_heatmap(epoch, x, y, pred)

            # Per-Class Dice
            pred_mask = torch.argmax(pred, dim=1)
            smooth = 1e-5
            for cls in [1, 2, 3]:
                p = (pred_mask == cls).float()
                t = (y_crop == cls).float()
                inter = (p * t).sum()
                union = p.sum() + t.sum()
                score = (2. * inter + smooth) / (union + smooth)
                dice_scores[cls].append(score.item())

    # --- REPORTING ---
    avg_d1 = np.mean(dice_scores[1])
    avg_d2 = np.mean(dice_scores[2])
    avg_d3 = np.mean(dice_scores[3])
    avg_total = (avg_d1 + avg_d2 + avg_d3) / 3.0
    history['val_dice'].append(avg_total)
    
    print("-" * 40)
    print(f"🏆 VALIDATION RESULTS (Epoch {epoch+1}):")
    print(f"   🟢 Overall Dice Score:  {avg_total:.4f}")
    print(f"   -----------------------------")
    print(f"   🧠 Necrotic Core (1):   {avg_d1:.4f}")
    print(f"   🧠 Edema (2):           {avg_d2:.4f}")
    print(f"   🧠 Enhancing Tumor (3): {avg_d3:.4f}")
    print("-" * 40)
    
    # Save Plots & Model
    plot_history()
    scheduler.step(avg_total)
    torch.save(model.state_dict(), "unet3d_brats_gnn.pth")
    print(f"💾 Model & Heatmap saved for Epoch {epoch+1}")