from sklearn.model_selection import train_test_split
from dataset import HeadlightDataset
from torch.utils.data import DataLoader
import os

# Path configurations
img_dir = r"C:\Users\kadpan1\Master Thesis\Dataset_Jan 2026\dataset\COL_Images"
mask_dir = r"C:\Users\kadpan1\Master Thesis\Dataset_Jan 2026\dataset\COL_Masks"

#data split
all_imgs = sorted(os.listdir(img_dir))
train_imgs, val_imgs = train_test_split(all_imgs, test_size=0.2, random_state=42)

print(f"Total images: {len(all_imgs)}")
print(f"Train images: {len(train_imgs)}")
print(f"Val images: {len(val_imgs)}")

# Dataset instances
train_ds = HeadlightDataset(
    img_dir, mask_dir, file_list=train_imgs, crop_size=1024, aug=True
)

val_ds = HeadlightDataset(
    img_dir, mask_dir, file_list=val_imgs, crop_size=1024, aug=False
)

# DataLoaders
train_loader = DataLoader(
    train_ds,
    batch_size=2,                
    shuffle=True,
    num_workers=1,
    pin_memory=True,
    persistent_workers=True
)

val_loader = DataLoader(
    val_ds,
    batch_size=2,
    shuffle=False,
    num_workers=1,
    pin_memory=True,
    persistent_workers=True
)

print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")
