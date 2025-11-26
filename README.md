# 🧠 Deep Learning Framework for Brain Tumor Segmentation

### 3D Attention U-Net + Graph Neural Networks + Explainable AI

A deep learning project for **automated brain tumor segmentation from MRI scans** using a hybrid architecture that combines:

* ✅ 3D Attention U-Net for precise volumetric segmentation
* ✅ Graph Neural Networks (GNNs) for relational modeling between tumor regions
* ✅ Uncertainty Estimation for model confidence
* ✅ Explainable AI (XAI) for transparent, interpretable predictions

This project is designed to support **clinical decision-making** by providing accurate, trustworthy, and explainable segmentation outputs.

---

## 📌 Project Features

* 3D volumetric MRI segmentation (U-Net based)
* Attention gates for focused feature learning
* Graph Neural Network integration
* Dice + Cross Entropy hybrid loss
* Uncertainty maps for voxel-level confidence
* Grad-CAM and attention map visualization
* Clean and modular PyTorch codebase

---

## 🚫 Dataset Notice (Important)

This repository **does NOT include the BraTS dataset** due to licensing restrictions.

You must manually download the dataset from the official source:

🔗 **BraTS Challenge Dataset:**
[https://www.med.upenn.edu/cbica/brats2023/](https://www.med.upenn.edu/cbica/brats2023/)

After downloading, place the data inside this directory:

```
brats_data/
└── ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/
    ├── BraTS-GLI-00001-000/
    ├── BraTS-GLI-00002-000/
    └── ...
```

---

## 🧱 Project Structure

```
3DUNet-BraTS-PyTorch/
│
├── model_3d_unet_gnn.py      # 3D U-Net + GNN architecture
├── full_train.py             # Training script
├── test_model.py             # Inference & evaluation
├── visualize.py              # Visualization scripts
├── requirements.txt          # Dependencies
├── unet3d_brats_gnn.pth      # (Generated after training)
└── README.md
```

---

## 🔧 Installation

### 1️⃣ Create Conda Environment

```bash
conda create -n brats-gnn python=3.10 -y
conda activate brats-gnn
```

### 2️⃣ Install Dependencies

```bash
pip install torch torchvision torchaudio
pip install nibabel numpy matplotlib scikit-learn
```

(Optional for GPU)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## 🚀 How to Train the Model

```bash
python full_train.py
```

The trained model will be saved as:

```
unet3d_brats_gnn.pth
```

---

## 🧪 How to Test the Model

```bash
python test_model.py
```

This script:

* Loads the trained model
* Runs inference
* Saves predictions as `.nii.gz`

---

## 🖼 How to Visualize Results

```bash
python visualize.py
```

This displays:

* Original MRI
* Predicted segmentation mask
* Overlay visualization

---

## ⚙ Key Configuration (Inside full_train.py)

You can change:

```python
EPOCHS = 25
LR = 1e-4
NUM_CLASSES = 4
MAX_CASES = 100
```

---

## 📈 Metrics Used

* Dice Similarity Coefficient (DSC)
* Cross Entropy Loss
* Pixel Accuracy
* Confidence Maps (Uncertainty Estimation)

---

## 🧠 How Attention & GNN Work

* Attention Gates: focus the model on tumor-relevant regions
* GNN layers: learn spatial relationships between tumor sub-regions
* XAI modules highlight important prediction areas

---

## ⚠ Limitations

* Requires high GPU memory for full 3D volumes
* Trained on BraTS only (limited generalization)
* No real-time clinical deployment

---

## 🛣 Future Work

* Multi-modal MRI fusion (T1, T2, FLAIR)
* Graph Attention Networks (GATs)
* Bayesian uncertainty estimation
* Web-based visualization dashboard

---

## 👨‍💻 Author

Developed by **Sahith**
Computer Science Student | Deep Learning Enthusiast

---

## 📜 License

This project is for **research and educational purposes only**.

