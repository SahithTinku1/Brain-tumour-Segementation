import os
import nibabel as nib

DATASET_PATH = r"C:\Users\91984\Downloads\BraTS2020_training_data\content\data"

# List patient folders
patients = os.listdir(DATASET_PATH)
print("Total cases:", len(patients))

# Pick first case
case = patients[0]
case_path = os.path.join(DATASET_PATH, case)

print("Testing case:", case)

files = os.listdir(case_path)
print("Files:", files)

# Load one MRI volume
for f in files:
    if "flair" in f.lower():
        flair_path = os.path.join(case_path, f)
        img = nib.load(flair_path)
        data = img.get_fdata()
        print("Flair shape:", data.shape)
        break
