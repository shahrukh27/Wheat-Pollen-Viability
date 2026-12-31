"""End-to-end training + evaluation pipeline for all 9 pollen segmentation models.

Drives the unified, registry-based scripts:
  * scripts/trainer_seeds.py     :: train_model(model_name, loss, weights, seed)
  * scripts/evaluation_seeds.py  :: evaluate_model(...) + compile_results(...)
  * scripts/model_registry.py    :: per-model configs, factories, and flags

For every selected model the pipeline runs, in order:
  1. Training for each seed
  2. Evaluation for each seed (metrics, eval.json, predicted masks)
  3. Result compilation across seeds -> <output_dir>/seeds_train/<model>_eval.csv
  4. Validation/training stats per seed (utilities/val_stats.py)
     -> <output_dir>/seeds_train/validation/<model>_val.csv

All model outputs are re-rooted under the base output folder passed at runtime,
preserving each model's own <weights>/<model>/<loss>/seed_<N> layout:

    <output_dir>/
        with_smoothed_if_weights/<model>/<loss>/seed_<N>/   (checkpoints, history, eval.json)
        without_weights/<model>/<loss>/seed_<N>/predicted_masks/
        seeds_train/<model>_eval.csv
        seeds_train/validation/<model>_val.csv
        logs/pipeline.log, logs/<model>.log

Usage:
    python run_pipeline.py                                   # all 9 models, default outputs/ root
    python run_pipeline.py -o E:\\runs\\exp1                  # all 9 models under a custom base folder
    python run_pipeline.py -o outputs\\exp1 -m unet convnext  # only the named models
    python run_pipeline.py -m all --seeds 42 32 35 55 67     # explicit seed list
    python run_pipeline.py -o outputs\\exp1 --dry-run         # print the resolved plan, run nothing
"""

import argparse
import gc
import logging
import os
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("ALBUMENTATIONS_DISABLE_VERSION_CHECK", "1")

from scripts.model_registry import (
    DEFAULT_OUTPUTS_ROOT, DEFAULT_SEEDS, MODEL_SPECS, load_config, reroot_config,
)

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"


def setup_pipeline_logging(base_dir):
    #Configure the root logger#
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter(LOG_FORMAT)
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    root.addHandler(stream)
    file_handler = logging.FileHandler(os.path.join(base_dir, "logs", "pipeline.log"), encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)


@contextmanager
def model_log_file(base_dir, model_name):
    handler = logging.FileHandler(os.path.join(base_dir, "logs", f"{model_name}.log"), encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()


def run_model(model_name, spec, base_dir, seeds, epochs=None):
    from scripts import trainer_seeds as unified_trainer
    from scripts import evaluation_seeds as unified_evaluation

    cfg = reroot_config(load_config(spec), base_dir)
    if epochs is not None:
        cfg.EPOCHS = epochs
    loss, weights = spec["loss"], spec["weights"]
    logging.info(
        f"=== {model_name.upper()} | loss={loss} | weights={weights} | seeds={seeds} | "
        f"outputs -> {cfg.OUTPUT_DIR_DICT[weights][loss]['model']} ==="
    )

    for seed in seeds:
        logging.info(f"--- {model_name} | seed {seed} | training ---")
        unified_trainer.train_model(model_name, loss, weights, seed)
        logging.info(f"--- {model_name} | seed {seed} | evaluation ---")
        unified_evaluation.evaluate_model(model_name, loss, weights, seed)

    unified_evaluation.compile_results(
        model_name, loss, weights, seeds,
        os.path.join(base_dir, "seeds_train", spec["csv"]),
    )

    from utilities.val_stats import get_val_stats
    model_dir = cfg.OUTPUT_DIR_DICT[weights][loss]["model"]
    get_val_stats(
        model_dir, seeds=seeds,
        output_csv=os.path.join(base_dir, "seeds_train", "validation",
                                Path(model_dir).parent.name + "_val.csv"),
    )
    logging.info(f"--> Validation/training stats CSV saved for {model_name} ({len(seeds)} seeds)")


def resolve_model_names(requested):
    if not requested or "all" in [name.lower() for name in requested]:
        return list(MODEL_SPECS)
    resolved = []
    for name in requested:
        key = name.lower()
        if key not in MODEL_SPECS:
            raise SystemExit(f"Unknown model {name!r}. Available: {', '.join(MODEL_SPECS)} (or 'all')")
        if key not in resolved:
            resolved.append(key)
    return resolved


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end 5-seed training + evaluation pipeline for the 9 pollen segmentation models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-o", "--output-dir", default=str(DEFAULT_OUTPUTS_ROOT),
        help="Base output folder; each model writes its own subfolders inside it.",
    )
    parser.add_argument(
        "-m", "--models", nargs="+", default=["all"], metavar="MODEL",
        help=f"Models to run (default: all). Choices: {', '.join(MODEL_SPECS)}, all.",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
        help="Random seeds to train and evaluate per model.",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override every model's configured epoch count (e.g. --epochs 1 for a smoke test).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the resolved plan (models, seeds, output paths) without training.",
    )
    args = parser.parse_args()

    base_dir = os.path.abspath(args.output_dir)
    model_names = resolve_model_names(args.models)
    seeds = args.seeds

    if args.dry_run:
        print(f"Base output folder : {base_dir}")
        print(f"Seeds              : {seeds}")
        if args.epochs is not None:
            print(f"Epoch override     : {args.epochs} (configured values ignored)")
        print(f"Models ({len(model_names)}):")
        for name in model_names:
            spec = MODEL_SPECS[name]
            cfg = reroot_config(load_config(spec), base_dir)
            model_dir = cfg.OUTPUT_DIR_DICT[spec["weights"]][spec["loss"]]["model"]
            print(f"  - {name:<14} loss={spec['loss']:<12} weights={spec['weights']:<26} -> {model_dir}")
            print(f"    compile CSV  : {os.path.join(base_dir, 'seeds_train', spec['csv'])}")
        return

    os.makedirs(os.path.join(base_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "seeds_train"), exist_ok=True)
    setup_pipeline_logging(base_dir)

    logging.info(f"Pipeline start | base output folder: {base_dir}")
    logging.info(f"Models: {model_names} | seeds: {seeds}"
                 + (f" | epochs override: {args.epochs}" if args.epochs is not None else ""))

    failures = {}
    for name in model_names:
        try:
            with model_log_file(base_dir, name):
                run_model(name, MODEL_SPECS[name], base_dir, seeds, args.epochs)
            logging.info(f"=== {name.upper()} completed (train + eval + compile for {len(seeds)} seeds) ===")
        except Exception:
            failures[name] = traceback.format_exc()
            logging.error(f"=== {name.upper()} FAILED ===\n{failures[name]}")
        finally:
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    logging.info("──────────── Pipeline summary ────────────")

    for name in model_names:
        status = "FAILED" if name in failures else "OK"
        logging.info(f"  {name:<14} {status}")
    if failures:
        logging.error(f"{len(failures)} model(s) failed: {', '.join(failures)}")
        sys.exit(1)
    logging.info(f"All {len(model_names)} model(s) finished successfully. Results under: {base_dir}")


if __name__ == "__main__":
    main()
