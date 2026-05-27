import os
import cv2
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Data Augmentation and Dataset class
class HeadlightDataset(Dataset):
    def __init__(self, img_dir, mask_dir, file_list, crop_size=1024, aug=True):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.file_list = sorted(file_list)
        self.crop_size = crop_size

        if aug:
            self.transform = A.Compose([
                A.RandomCrop(crop_size, crop_size),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
                A.GaussNoise(std_range=(0.002, 0.006), p=0.15),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.CenterCrop(crop_size, crop_size),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2(),
            ])

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        name = self.file_list[idx]
        img = cv2.imread(os.path.join(self.img_dir, name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask_name = name.replace(".jpg", "_COLmask.png")
        mask = cv2.imread(os.path.join(self.mask_dir, mask_name), cv2.IMREAD_GRAYSCALE)

        if mask.shape[:2] != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        mask = (mask > 127).astype(np.uint8)

        augmented = self.transform(image=img, mask=mask)

        return augmented["image"], augmented["mask"].unsqueeze(0).float()
