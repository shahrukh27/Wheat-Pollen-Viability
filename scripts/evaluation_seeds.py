"""
Multi-seed evaluation for all 9 pollen segmentation models.

Only model construction and the config/CSV names are registry-driven.

Standalone usage:
    python scripts/evaluation_seeds.py --model unet
    python scripts/evaluation_seeds.py --model convnext --seeds 42 32 --output-dir outputs/exp1
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("ALBUMENTATIONS_DISABLE_VERSION_CHECK", "1")

from datasets.datasets import get_dataloaders
from scripts.model_registry import (
    DEFAULT_OUTPUTS_ROOT, DEFAULT_SEEDS, get_spec, load_config, reroot_config,
)


def compute_boundary_f1_batch(preds, targets, num_classes, dilation_ratio=0.02):
    """Computes Boundary Precision/Recall counts for each class across a batch of masks."""
    batch_size, h, w = targets.shape
    diag = np.sqrt(h ** 2 + w ** 2)
    dil_pixels = max(1, int(round(dilation_ratio * diag)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_pixels + 1, 2 * dil_pixels + 1))

    # Accumulate tp_prec, tp_rec, fp, fn per class across the batch
    bf1_counts = {c: {"tp_prec": 0, "tp_rec": 0, "fp": 0, "fn": 0} for c in range(num_classes)}

    for i in range(batch_size):
        pred_mask = preds[i]
        gt_mask = targets[i]

        for c in range(num_classes):
            gt_c = (gt_mask == c).astype(np.uint8)
            pred_c = (pred_mask == c).astype(np.uint8)

            # Skip if neither ground truth nor prediction contains the class
            if gt_c.sum() == 0 and pred_c.sum() == 0:
                continue

            # Extract 1-pixel wide boundaries using morphological gradient
            gt_b = cv2.morphologyEx(gt_c, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            pred_b = cv2.morphologyEx(pred_c, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))

            # Dilate boundaries to allow a spatial tolerance window
            gt_b_dil = cv2.dilate(gt_b, kernel)
            pred_b_dil = cv2.dilate(pred_b, kernel)

            tp_prec = int(np.logical_and(pred_b > 0, gt_b_dil > 0).sum())
            tp_rec = int(np.logical_and(gt_b > 0, pred_b_dil > 0).sum())

            bf1_counts[c]["tp_prec"] += tp_prec
            bf1_counts[c]["tp_rec"] += tp_rec
            bf1_counts[c]["fp"] += int((pred_b > 0).sum()) - tp_prec
            bf1_counts[c]["fn"] += int((gt_b > 0).sum()) - tp_rec

    return bf1_counts


def calculate_metrics(conf_matrix, total_bf1_counts):
    """Calculates evaluation metrics per class and overall summary metrics."""
    num_classes = conf_matrix.shape[0]
    metrics = {}

    for c in range(num_classes):
        tp = conf_matrix[c, c]
        fp = conf_matrix[:, c].sum() - tp
        fn = conf_matrix[c, :].sum() - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

        # Standard Boundary F1 (Csurka et al.): harmonic mean of Boundary Precision & Recall
        tp_p = total_bf1_counts[c]["tp_prec"]
        tp_r = total_bf1_counts[c]["tp_rec"]
        b_fp = total_bf1_counts[c]["fp"]
        b_fn = total_bf1_counts[c]["fn"]

        b_prec = tp_p / (tp_p + b_fp) if (tp_p + b_fp) > 0 else 0.0
        b_rec = tp_r / (tp_r + b_fn) if (tp_r + b_fn) > 0 else 0.0
        bf1 = (2 * b_prec * b_rec) / (b_prec + b_rec) if (b_prec + b_rec) > 0 else 0.0

        metrics[c] = {
            "IoU": float(iou),
            "Dice": float(dice),
            "Precision": float(precision),
            "Recall": float(recall),
            "F1": float(f1),
            "Boundary_Precision": float(b_prec),
            "Boundary_Recall": float(b_rec),
            "Boundary_F1": float(bf1),
        }

    # Overall Pixel Accuracy
    total_correct = np.trace(conf_matrix)
    total_pixels = conf_matrix.sum()
    metrics["pixel_accuracy"] = float(total_correct / total_pixels) if total_pixels > 0 else 0.0

    # Overall & Foreground Macro Metrics
    metrics["mean_IoU"] = float(np.mean([metrics[c]["IoU"] for c in range(num_classes)]))
    metrics["foreground_mIoU"] = float(np.mean([metrics[c]["IoU"] for c in range(1, num_classes)]))
    metrics["foreground_Dice"] = float(np.mean([metrics[c]["Dice"] for c in range(1, num_classes)]))
    metrics["mean_boundary_f1"] = float(np.mean([metrics[c]["Boundary_F1"] for c in range(num_classes)]))
    metrics["foreground_boundary_f1"] = float(np.mean([metrics[c]["Boundary_F1"] for c in range(1, num_classes)]))

    return metrics


def evaluate_model(model_name, training_loss=None, class_weights=None, seed=42):
    spec = get_spec(model_name)
    cfg = load_config(spec)
    training_loss = training_loss if training_loss is not None else spec["loss"]
    class_weights = class_weights if class_weights is not None else spec["weights"]

    output_dir_model = os.path.join(cfg.OUTPUT_DIR_DICT[class_weights][training_loss]["model"], "seed_" + str(seed))
    output_dir_masks = os.path.join(cfg.OUTPUT_DIR_DICT[class_weights][training_loss]["mask"], "seed_" + str(seed))
    os.makedirs(output_dir_masks, exist_ok=True)

    _, _, test_loader = get_dataloaders(Config=cfg, oversample_minority=False)
    model = spec["build_model"](cfg, for_eval=True)

    model_path = os.path.join(output_dir_model, cfg.MODEL_SAVE_NAME)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint missing at {model_path}. Run training first.")

    model.load_state_dict(torch.load(model_path, map_location=cfg.DEVICE))
    model = model.to(cfg.DEVICE)
    model.eval()

    # Calculate total model parameters in Millions (M)
    total_params_m = sum(p.numel() for p in model.parameters()) / 1e6

    # Performance sizing and matrices
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    conf_matrix = np.zeros((cfg.NUM_CLASSES, cfg.NUM_CLASSES), dtype=np.int64)
    total_bf1_counts = {c: {"tp_prec": 0, "tp_rec": 0, "fp": 0, "fn": 0} for c in range(cfg.NUM_CLASSES)}

    scoring_times = []
    is_cuda = torch.cuda.is_available() and "cuda" in str(cfg.DEVICE)
    logging.info(f"Evaluating model and exporting mask outputs to: {output_dir_model}")

    with torch.no_grad():
        for images, masks, file_names in test_loader:
            images = images.to(cfg.DEVICE)

            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.time()
            outputs = model(images)
            if is_cuda:
                torch.cuda.synchronize()
            scoring_times.append((time.time() - t0) / images.size(0))

            preds_batch = torch.argmax(outputs, dim=1).cpu().numpy().astype(np.uint8)
            masks_batch = (
                masks.detach().cpu().numpy().astype(np.uint8)
                if torch.is_tensor(masks)
                else np.asarray(masks, dtype=np.uint8)
            )

            # Compute category pairs instantly for the whole batch using matrix binning
            bins = masks_batch.flatten().astype(np.int64) * cfg.NUM_CLASSES + preds_batch.flatten().astype(np.int64)
            conf_matrix += np.bincount(bins, minlength=cfg.NUM_CLASSES ** 2).reshape(cfg.NUM_CLASSES, cfg.NUM_CLASSES)

            # Accumulate Boundary F1 statistics for the batch
            batch_bf1 = compute_boundary_f1_batch(preds_batch, masks_batch, cfg.NUM_CLASSES)
            for c in range(cfg.NUM_CLASSES):
                total_bf1_counts[c]["tp_prec"] += batch_bf1[c]["tp_prec"]
                total_bf1_counts[c]["tp_rec"] += batch_bf1[c]["tp_rec"]
                total_bf1_counts[c]["fp"] += batch_bf1[c]["fp"]
                total_bf1_counts[c]["fn"] += batch_bf1[c]["fn"]

            # Save predicted masks
            for i in range(images.size(0)):
                base_name, _ = os.path.splitext(file_names[i])
                mask_filename = os.path.join(output_dir_masks, f"{base_name}_pred.png")
                cv2.imwrite(mask_filename, preds_batch[i])

    # Compute metric tables
    metrics_per_class = calculate_metrics(conf_matrix, total_bf1_counts)
    metrics_per_class["avg_scoring_time"] = float(np.mean(scoring_times))
    metrics_per_class["model_size"] = f"{model_size_mb:.2f} MB"
    metrics_per_class["parameters_M"] = round(total_params_m, 2)

    with open(os.path.join(output_dir_model, "eval.json"), "w", encoding="utf-8") as file:
        json.dump(metrics_per_class, file, indent=4)

    del model
    torch.cuda.empty_cache()


def get_model_output(model_name, random_seed, training_loss=None, class_weights=None):
    spec = get_spec(model_name)
    cfg = load_config(spec)
    training_loss = training_loss if training_loss is not None else spec["loss"]
    class_weights = class_weights if class_weights is not None else spec["weights"]

    tmp = {}
    tmp["Loss"] = training_loss
    tmp["Weights"] = "None" if class_weights == "without_weights" else "Log-smoothed"
    tmp["Random Seed"] = random_seed

    eval_path = os.path.join(
        cfg.OUTPUT_DIR_DICT[class_weights][training_loss]["model"], "seed_" + str(random_seed), "eval.json"
    )
    with open(eval_path, "r") as input_file:
        data = json.load(input_file)

    for key in data.keys():
        if key == "0":
            tmp["b_IoU"] = data["0"]["IoU"]
            tmp["b_Dice"] = data["0"]["Dice"]
            tmp["b_Precision"] = data["0"]["Precision"]
            tmp["b_Recall"] = data["0"]["Recall"]
            tmp["b_F1"] = data["0"]["F1"]
            tmp["b_Boundary_F1"] = data["0"]["Boundary_F1"]
        elif key == "1":
            tmp["v_IoU"] = data["1"]["IoU"]
            tmp["v_Dice"] = data["1"]["Dice"]
            tmp["v_Precision"] = data["1"]["Precision"]
            tmp["v_Recall"] = data["1"]["Recall"]
            tmp["v_F1"] = data["1"]["F1"]
            tmp["v_Boundary_F1"] = data["1"]["Boundary_F1"]
        elif key == "2":
            tmp["nv_IoU"] = data["2"]["IoU"]
            tmp["nv_Dice"] = data["2"]["Dice"]
            tmp["nv_Precision"] = data["2"]["Precision"]
            tmp["nv_Recall"] = data["2"]["Recall"]
            tmp["nv_F1"] = data["2"]["F1"]
            tmp["nv_Boundary_F1"] = data["2"]["Boundary_F1"]
    tmp["pixel_accuracy"] = data["pixel_accuracy"]
    tmp["mean_boundary_f1"] = data["mean_boundary_f1"]
    tmp["avg_scoring_time"] = data["avg_scoring_time"]
    tmp["model_size"] = data["model_size"]
    tmp["parameters_M"] = data["parameters_M"]

    return tmp


def compile_results(model_name, training_loss=None, class_weights=None, seeds=DEFAULT_SEEDS, csv_path=None):
    """Writes to <output root>/seeds_train/<model csv name> unless csv_path is given."""
    spec = get_spec(model_name)
    training_loss = training_loss if training_loss is not None else spec["loss"]
    class_weights = class_weights if class_weights is not None else spec["weights"]

    rows = []
    for seed in seeds:
        logging.info(f"Seed: {seed}")
        rows.append(get_model_output(model_name, seed, training_loss, class_weights))

    if csv_path is None:
        csv_path = os.path.join(DEFAULT_OUTPUTS_ROOT, "seeds_train", spec["csv"])
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logging.info(f"--> Compiled {len(seeds)}-seed evaluation table saved to: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-seed evaluation for the 9 pollen segmentation models.")
    parser.add_argument("--model", required=True, help="Model name (see scripts/model_registry.py).")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--loss", default=None, help="Training loss (default: the model's tuned combination).")
    parser.add_argument("--weights", default=None, help="Class-weight scheme (default: the model's tuned combination).")
    parser.add_argument("--output-dir", default=None, help="Base output folder override (where checkpoints were trained).")
    args = parser.parse_args()

    spec = get_spec(args.model)
    if args.output_dir:
        reroot_config(load_config(spec), args.output_dir)
        csv_path = os.path.join(os.path.abspath(args.output_dir), "seeds_train", spec["csv"])
    else:
        csv_path = None

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    for seed in args.seeds:
        evaluate_model(args.model, args.loss, args.weights, seed)
    compile_results(args.model, args.loss, args.weights, args.seeds, csv_path)


if __name__ == "__main__":
    main()
