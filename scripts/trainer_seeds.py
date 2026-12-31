"""
Multi-seed trainer for all 9 pollen segmentation models

Model-specific behavior (construction, parameter groups, loss etc.) comes from scripts/model_registry.py.

Standalone usage:
    python scripts/trainer_seeds.py --model unet
    python scripts/trainer_seeds.py --model convnext --seeds 42 32 --output-dir outputs/exp1
"""

import argparse
import gc
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("ALBUMENTATIONS_DISABLE_VERSION_CHECK", "1")

from datasets.datasets import get_dataloaders
from scripts.model_registry import (
    DEFAULT_SEEDS, EARLY_STOP_PATIENCE, LOSS_BUILDERS, SCHEDULER_PATIENCE,
    get_spec, load_config, reroot_config,
)


def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_model(model_name, training_loss=None, class_weights=None, seed=42):
    spec = get_spec(model_name)
    cfg = load_config(spec)
    training_loss = training_loss if training_loss is not None else spec["loss"]
    class_weights = class_weights if class_weights is not None else spec["weights"]
    display = spec["display"]

    seed_everything(seed)

    output_dir_model = os.path.join(cfg.OUTPUT_DIR_DICT[class_weights][training_loss]["model"], "seed_" + str(seed))
    output_dir_masks = os.path.join(cfg.OUTPUT_DIR_DICT[class_weights][training_loss]["mask"], "seed_" + str(seed))
    os.makedirs(output_dir_model, exist_ok=True)
    os.makedirs(output_dir_masks, exist_ok=True)

    logging.info(f"Initializing {display} (Random Seed: {seed}, {training_loss} | {class_weights})...")

    hyperparameters = cfg.HYPERPARAM_DICT[class_weights][training_loss]
    logging.info(f"Hyperparameters: {hyperparameters}")

    train_loader, val_loader, _ = get_dataloaders(Config=cfg, oversample_minority=False)

    model = spec["build_model"](cfg)
    optimizer_grouped_parameters = spec["param_groups"](model, hyperparameters)
    criterion = LOSS_BUILDERS[spec["loss_builder"]](hyperparameters, cfg, class_weights)

    optimizer = torch.optim.AdamW(
        optimizer_grouped_parameters,
        lr=hyperparameters["LR"],
        weight_decay=hyperparameters["WEIGHT_DECAY"],
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=SCHEDULER_PATIENCE, min_lr=1e-6)

    aux_weight = getattr(cfg, "AUX_LOSS_WEIGHT", 0.4) if spec["aux_loss"] else None
    skip_small_batches = spec["skip_small_batches"]

    best_foreground_mIoU = 0.0
    start_time = time.time()
    patience_counter = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_mIoU": [],
        "val_foreground_mIoU": [],
        "viable_iou": [],
        "minority_iou": [],
        "lrs": [],
        "train_epoch_times": [],
    }

    for epoch in range(cfg.EPOCHS):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_start = time.time()

        model.train()
        train_loss = 0.0
        total_train_samples = 0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.EPOCHS} [{display} Train]")
        for images, masks, _ in train_bar:
            if skip_small_batches and images.size(0) < 2 and cfg.BATCH_SIZE >= 2:
                continue

            images, masks = images.to(cfg.DEVICE), masks.to(cfg.DEVICE)
            if masks.dtype != torch.long:
                masks = masks.long()

            optimizer.zero_grad(set_to_none=True)
            if aux_weight is not None:
                final_out, aux_out = model(images)
                loss = criterion(final_out, masks) + aux_weight * criterion(aux_out, masks)
            else:
                logits = model(images)
                loss = criterion(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.GRADIENT_CLIPPING_MAX_NORM)
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            total_train_samples += images.size(0)
            train_bar.set_postfix(batch_loss=f"{loss.item():.4f}")

        if skip_small_batches:
            train_loss /= max(total_train_samples, 1)
        else:
            train_loss /= len(train_loader.dataset)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        epoch_train_time = time.time() - train_start

        model.eval()
        val_loss = 0.0
        total_intersection = torch.zeros(cfg.NUM_CLASSES, device=cfg.DEVICE)
        total_union = torch.zeros(cfg.NUM_CLASSES, device=cfg.DEVICE)

        with torch.no_grad():
            for images, masks, _ in val_loader:
                images, masks = images.to(cfg.DEVICE), masks.to(cfg.DEVICE)
                logits = model(images)
                if masks.dtype != torch.long:
                    masks = masks.long()

                val_loss += criterion(logits, masks).item() * images.size(0)
                preds_int = torch.argmax(logits, dim=1)

                for c in range(cfg.NUM_CLASSES):
                    total_intersection[c] += ((preds_int == c) & (masks == c)).sum()
                    total_union[c] += ((preds_int == c) | (masks == c)).sum()

        val_loss /= len(val_loader.dataset)

        class_ious = [
            0.0 if total_union[c] == 0 else (total_intersection[c] / total_union[c]).item()
            for c in range(cfg.NUM_CLASSES)
        ]
        val_mIoU = sum(class_ious) / cfg.NUM_CLASSES
        val_foreground_mIoU = sum(class_ious[1:]) / (cfg.NUM_CLASSES - 1)

        current_lrs = [param_group["lr"] for param_group in optimizer.param_groups]
        scheduler.step(val_foreground_mIoU)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mIoU"].append(val_mIoU)
        history["val_foreground_mIoU"].append(val_foreground_mIoU)
        history["viable_iou"].append(class_ious[1])
        history["minority_iou"].append(class_ious[2])
        history["lrs"].append(current_lrs)
        history["train_epoch_times"].append(round(epoch_train_time, 2))

        logging.info(
            f"Epoch {epoch + 1}/{cfg.EPOCHS} [Train Time: {epoch_train_time:.2f}s] | LRs: {current_lrs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Foreground mIoU: {val_foreground_mIoU:.4f}"
        )
        logging.info(
            f"--> IoU Breakdowns | BG: {class_ious[0]:.4f} | Viable: {class_ious[1]:.4f} | Minority: {class_ious[2]:.4f}"
        )

        if val_foreground_mIoU > best_foreground_mIoU:
            best_foreground_mIoU = val_foreground_mIoU
            torch.save(model.state_dict(), os.path.join(output_dir_model, cfg.MODEL_SAVE_NAME))
            logging.info(f"--> Saved Peak {display} Checkpoint with Foreground mIoU: {best_foreground_mIoU:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            logging.info(f"--> Validation Foreground mIoU plateaued: {patience_counter}/{EARLY_STOP_PATIENCE}")

        if patience_counter >= EARLY_STOP_PATIENCE:
            logging.warning("Early stopping triggered! Training loops concluded safely.")
            break

    total_time = time.time() - start_time
    logging.info(f"{display} Finished in {total_time:.2f} seconds.")

    with open(os.path.join(output_dir_model, f"{model_name.lower()}_training_history.json"), "w") as f:
        json.dump(history, f, indent=4)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    epochs_range = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs_range, history["train_loss"], label="Training Loss", color="royalblue", linewidth=2)
    ax1.plot(epochs_range, history["val_loss"], label="Validation Loss", color="darkorange", linewidth=2)
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss Scale")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(epochs_range, history["val_foreground_mIoU"], label="Val Foreground mIoU",
             color="forestgreen", linewidth=2, linestyle="-.")
    ax2.set_ylabel("mIoU Trackers")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    plt.title(f"{display} Training and Validation Curves")
    plt.savefig(os.path.join(output_dir_model, f"loss_curves_{model_name.lower()}.png"), dpi=300, bbox_inches="tight")
    plt.close()
    logging.info("--> Training and Validation curve plots saved.")

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="multi-seed trainer for the 9 pollen segmentation models.")
    parser.add_argument("--model", required=True, help="Model name (see scripts/model_registry.py).")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--loss", default=None, help="Training loss (default: the model's tuned combination).")
    parser.add_argument("--weights", default=None, help="Class-weight scheme (default: the model's tuned combination).")
    parser.add_argument("--output-dir", default=None, help="Optional base output folder override.")
    args = parser.parse_args()

    spec = get_spec(args.model)
    if args.output_dir:
        reroot_config(load_config(spec), args.output_dir)

    log_dir = PROJECT_ROOT / "logs" / "seed_retrains"
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_dir / f"unified_train_{args.model.lower()}.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    for seed in args.seeds:
        train_model(args.model, args.loss, args.weights, seed)


if __name__ == "__main__":
    main()
