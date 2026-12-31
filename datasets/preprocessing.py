import os
import json
import glob
import shutil
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans


RAW_DATA_DIR = r"path/to/raw/images"
PROCESSED_DIR = r"path/to/Wheat-Pollen-Viability/data/processed"
CLASS_MAP = {"viable": 1, "non": 2}
SPLIT_RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
SEED = 42

def labelme_to_mask(json_path, img_shape):
    """Converts a Labelme JSON file into a multi-class segmentation mask."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    mask = np.zeros(img_shape[:2], dtype=np.uint8)

    # Process shapes (draw non-viable and viable based on mappings)
    for shape in data['shapes']:
        label = shape['label']
        if label in CLASS_MAP:
            class_id = CLASS_MAP[label]
            points = np.array(shape['points'], dtype=np.int32)
            cv2.fillPoly(mask, [points], class_id)

    return mask


def get_pixel_ratio_strata(masks, n_strata=10, seed=42):

    # Determine all unique class IDs (including background 0)
    class_ids = sorted(list(set([0] + list(CLASS_MAP.values()))))
    ratios = []

    for mask in masks:
        total_pixels = mask.size
        # Calculate fraction of pixels belonging to each class
        class_fractions = [np.sum(mask == cid) / total_pixels for cid in class_ids]
        ratios.append(class_fractions)

    ratios = np.array(ratios)

    # Ensure we don't have more clusters than samples
    n_clusters = min(n_strata, len(masks))
    if n_clusters <= 1:
        return np.zeros(len(masks), dtype=int)

    # Cluster images by their pixel-level class distribution
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    strata = kmeans.fit_predict(ratios)

    # Safety check: train_test_split requires at least 2 samples per class/stratum.
    # Merge any singleton clusters into the nearest cluster center.
    unique, counts = np.unique(strata, return_counts=True)
    for stratum_id, count in zip(unique, counts):
        if count < 2:
            idx = np.where(strata == stratum_id)[0][0]
            distances = np.linalg.norm(kmeans.cluster_centers_ - ratios[idx], axis=1)
            # Exclude self and other singleton clusters
            for u, c in zip(unique, counts):
                if c < 2:
                    distances[u] = np.inf
            if not np.all(np.isinf(distances)):
                strata[idx] = np.argmin(distances)

    return strata


def prepare_dataset():
    input_dirname = os.listdir(RAW_DATA_DIR)

    json_filenames = []
    for temp in input_dirname:
        json_filenames.extend(glob.glob(os.path.join(RAW_DATA_DIR, temp, "*.json")))

    # Sort for deterministic ordering before seed_retrains operations
    json_filenames.sort()

    valid_records = []

    print(f"Parsing {len(json_filenames)} labelme files and computing pixel ratios...")
    for j_path in json_filenames:
        base_name = os.path.splitext(j_path)[0]
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.PNG']:
            if os.path.exists(base_name + ext):
                img_path = base_name + ext
                break

        if img_path:
            img = cv2.imread(img_path)
            if img is None:
                continue
            mask = labelme_to_mask(j_path, img.shape)
            valid_records.append((img_path, j_path, mask))

    if not valid_records:
        print("No valid image-json pairs found.")
        return

    # Extract masks to compute stratification labels based on pixel class ratios
    all_masks = [rec[2] for rec in valid_records]
    strata = get_pixel_ratio_strata(all_masks, n_strata=10, seed=SEED)

    # Split dataset: Train vs Test (Stratified)
    train_records, test_records, train_strata, _ = train_test_split(
        valid_records,
        strata,
        test_size=SPLIT_RATIOS['test'],
        random_state=SEED,
        stratify=strata
    )

    # Adjust val ratio relative to remaining data
    val_adj_ratio = SPLIT_RATIOS['val'] / (SPLIT_RATIOS['train'] + SPLIT_RATIOS['val'])

    # Re-verify that train_strata has >= 2 members per stratum before second split
    unique, counts = np.unique(train_strata, return_counts=True)
    use_stratify = train_strata if np.all(counts >= 2) else None

    # Split dataset: Train vs Val (Stratified)
    train_records, val_records = train_test_split(
        train_records,
        test_size=val_adj_ratio,
        random_state=SEED,
        stratify=use_stratify
    )

    splits = {'train': train_records, 'val': val_records, 'test': test_records}

    # Write split filenames into json for reference (excluding mask array)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    serializable_splits = {
        split_name: [(img_p, json_p) for img_p, json_p, _ in records]
        for split_name, records in splits.items()
    }
    with open(os.path.join(PROCESSED_DIR, "input_file_splits.json"), "w", encoding="utf-8") as file:
        json.dump(serializable_splits, file, indent=4)

    # Save files and print pixel class distribution summary per split
    class_ids = sorted(list(set([0] + list(CLASS_MAP.values()))))

    for split_name, records in splits.items():
        img_out_dir = os.path.join(PROCESSED_DIR, split_name, "images")
        json_out_dir = os.path.join(PROCESSED_DIR, split_name, "jsons")
        mask_out_dir = os.path.join(PROCESSED_DIR, split_name, "masks")

        os.makedirs(img_out_dir, exist_ok=True)
        os.makedirs(json_out_dir, exist_ok=True)
        os.makedirs(mask_out_dir, exist_ok=True)

        total_class_pixels = {cid: 0 for cid in class_ids}
        total_pixels = 0

        for img_p, json_p, mask in records:
            img_filename = os.path.basename(img_p)
            json_filename = os.path.basename(json_p)
            base_no_ext = os.path.splitext(img_filename)[0]

            # Track pixel statistics for verification
            total_pixels += mask.size
            for cid in class_ids:
                total_class_pixels[cid] += int(np.sum(mask == cid))

            # Save into split structure
            shutil.copy(img_p, os.path.join(img_out_dir, img_filename))
            shutil.copy(json_p, os.path.join(json_out_dir, json_filename))
            cv2.imwrite(os.path.join(mask_out_dir, f"{base_no_ext}.png"), mask)

        # Print class distribution verification
        dist_str = ", ".join(
            [f"Class {cid}: {(total_class_pixels[cid] / total_pixels) * 100:.2f}%" for cid in class_ids]
        )
        print(f"[{split_name.upper()}] Images: {len(records)} | Pixel Distribution -> {dist_str}")

    print("Dataset generation and stratified splitting complete!")


if __name__ == "__main__":
    prepare_dataset()
