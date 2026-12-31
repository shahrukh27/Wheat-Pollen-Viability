import os
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2


class PollenDataset(Dataset):
    def __init__(self, split="train", transform=None, Config=None):
        self.img_dir = os.path.join(Config.PROCESSED_DIR, split, "images")
        self.mask_dir = os.path.join(Config.PROCESSED_DIR, split, "masks")

        valid_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
        self.img_paths = sorted([
            p for p in glob.glob(os.path.join(self.img_dir, "*"))
            if p.lower().endswith(valid_exts)
        ])

        # Explicitly pair each image with its matching mask stem
        mask_map = {
            os.path.splitext(os.path.basename(p))[0]: p
            for p in glob.glob(os.path.join(self.mask_dir, "*"))
            if p.lower().endswith(valid_exts)
        }
        self.mask_paths = []
        for img_p in self.img_paths:
            stem = os.path.splitext(os.path.basename(img_p))[0]
            assert stem in mask_map, f"Missing mask for image: {img_p}"
            self.mask_paths.append(mask_map[stem])

        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def get_sample_weights(self, minority_boost=4.0):
        """Assigns higher sampling weight to images containing Class 2 (Minority)."""
        weights = []
        for mask_p in self.mask_paths:
            mask = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE)
            if np.any(mask == 2):
                weights.append(minority_boost)
            else:
                weights.append(1.0)
        return weights

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        file_name = os.path.basename(img_path)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img_t = augmented['image']
            mask_t = augmented['mask'].long()
        else:
            img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            mask_t = torch.from_numpy(mask).long()

        return img_t, mask_t, file_name


def get_transforms(split="train", tuning_params=None, Config=None, seed=None):
    if split == "train":
        p_affine = tuning_params.get("p_affine", Config.P_AFFINE) if tuning_params else Config.P_AFFINE
        p_defocus = tuning_params.get("p_defocus", Config.P_DEFOCUS) if tuning_params else Config.P_DEFOCUS
        p_distortion = tuning_params.get("p_distortion", Config.P_DISTORTION) if tuning_params else Config.P_DISTORTION
        p_color = tuning_params.get("p_color", Config.P_COLOR) if tuning_params else Config.P_COLOR
        p_noise = tuning_params.get("p_noise", Config.P_NOISE) if tuning_params else Config.P_NOISE

        return A.Compose([
            # 1. Geometric & Spatial Transforms (mask interpolated with NEAREST automatically)
            A.Resize(height=Config.IMG_HEIGHT, width=Config.IMG_WIDTH, interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.8, 1.2),
                translate_percent=(-0.0625, 0.0625),
                rotate=(-45, 45),
                border_mode=cv2.BORDER_CONSTANT,
                p=p_affine
            ),
            A.OneOf([
                A.ElasticTransform(alpha=1, sigma=50, p=1.0),
                A.GridDistortion(p=1.0),
                A.OpticalDistortion(p=1.0),
            ], p=p_distortion),

            # 2. Photometric / Microscopy Focus & Stain Transforms (MUST run on uint8 BEFORE Normalize)
            A.Defocus(radius=(3, 7), alias_blur=(0.1, 0.3), p=p_defocus),
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=1.0),
                A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=15, p=1.0),
                A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.03, p=1.0),
            ], p=p_color),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.GaussNoise(std_range=(0.02, 0.08), p=p_noise),

            # 3. Normalize & Convert to Tensor LAST
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ], seed=seed)
    else:
        return A.Compose([
            A.Resize(height=Config.IMG_HEIGHT, width=Config.IMG_WIDTH, interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

def init_worker(worker_id):
    cv2.setNumThreads(0)


def get_dataloaders(tuning_params=None, batch_size=None, Config=None, oversample_minority=True, seed=None):
    current_batch_size = batch_size if batch_size is not None else Config.BATCH_SIZE
    loader_generator = (
        torch.Generator().manual_seed(seed) if seed is not None else None
    )

    train_ds = PollenDataset("train", Config=Config, transform=get_transforms("train", tuning_params=tuning_params, Config=Config, seed=seed))
    val_ds = PollenDataset("val", Config=Config, transform=get_transforms("val", Config=Config))
    test_ds = PollenDataset("test", Config=Config, transform=get_transforms("test", Config=Config))

    train_kwargs = dict(
        batch_size=current_batch_size,
        drop_last=False,
        num_workers=4,
        pin_memory=True,
        generator=loader_generator,
    )

    if oversample_minority:
        sample_weights = train_ds.get_sample_weights(minority_boost=4.0)
        sampler_generator = (
            torch.Generator().manual_seed(seed + 1) if seed is not None else None
        )
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=sampler_generator,
        )
        train_loader = DataLoader(train_ds, sampler=sampler, worker_init_fn=init_worker, **train_kwargs)
    else:
        train_loader = DataLoader(train_ds, shuffle=True, worker_init_fn=init_worker, **train_kwargs)

    val_loader = DataLoader(val_ds, batch_size=current_batch_size, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=init_worker)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=init_worker)

    return train_loader, val_loader, test_loader
