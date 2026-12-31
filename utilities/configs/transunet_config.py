import torch


class Config:
    # Directory Paths
    RAW_DATA_DIR = r"D:\E\Research\polen_viability\images\original"
    PROCESSED_DIR = r"E:/Research/Wheat-Pollen-Viability/data/processed"

    OUTPUT_DIR_DICT = {
        "with_smoothed_if_weights": {
            'ce_tversky': {
                'model': r"E:\Research\Wheat-Pollen-Viability\outputs\with_smoothed_if_weights\transunet\ce_tversky",
                'mask': r"E:\Research\Wheat-Pollen-Viability\outputs\with_smoothed_if_weights\transunet\ce_tversky\predicted_masks"
            }
        }
    }

    # Hardware Allocation
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # Dataset Properties
    CLASS_MAP = {"viable": 1, "non": 2}
    NUM_CLASSES = 3
    IMAGE_SIZE = 512
    IMG_HEIGHT = 512
    IMG_WIDTH = 512

    # Training settings
    BATCH_SIZE = 4
    EPOCHS = 100
    SEED = 42

    CNN_CHECKPOINT_PATH = r"E:\Research\Wheat-Pollen-Viability\backbone_models\microsoft\resnet_18"
    VIT_CHECKPOINT_PATH = r"E:\Research\Wheat-Pollen-Viability\backbone_models\WinKawaks\vit_tiny_patch16_224"

    LOG_IF_CLASS_WEIGHTS = torch.tensor([1.00, 3.10, 7.17]).to(DEVICE)
    ALPHA_FOCAL = [0.27, 0.83, 1.91]  # uses LOG_IF_CLASS_WEIGHTS

    GRADIENT_CLIPPING_MAX_NORM = 1.0

    HYPERPARAM_DICT = {
        "without_weights": {
            'ce_dice': {
                'LR': 0.000391676,
                'WEIGHT_DECAY': 1.06256e-05,
                'ENCODER_LR_DECAY': 0.12234086,
                'DICE_WEIGHT': 1.5,
                'CE_WEIGHT': 1.0
            },
            'ce_tversky': {
                'LR': 0.000391676,
                'WEIGHT_DECAY': 1.06256e-05,
                'ENCODER_LR_DECAY': 0.12234086,
                'TVERSKY_BETA': 0.50,
                'TVERSKY_WEIGHT': 1.0,
                'CE_WEIGHT': 0.9
            },
            'focal_dice': {
                'LR': 0.000137710,
                'WEIGHT_DECAY': 2.095661e-05,
                'ENCODER_LR_DECAY': 0.2645173,
                'DICE_WEIGHT': 1.5,
                'FOCAL_GAMMA': 1.3,
                'FOCAL_WEIGHT': 1.0
            },
            'focal_tversky': {
                'LR': 0.000137710,
                'WEIGHT_DECAY': 2.095661e-05,
                'ENCODER_LR_DECAY': 0.2645173,
                'TVERSKY_BETA': 0.7,
                'TVERSKY_WEIGHT': 1.0,
                'FOCAL_GAMMA': 3.0,
                'FOCAL_WEIGHT': 1.9
            }
        },
        "with_smoothed_if_weights": {
            'ce_dice': {
                'LR': 0.000391676,
                'WEIGHT_DECAY': 1.06256e-05,
                'ENCODER_LR_DECAY': 0.12234086,
                'DICE_WEIGHT': 4.2,
                'CE_WEIGHT': 1.0
            },
            'ce_tversky': {
                'LR': 0.000391676,
                'WEIGHT_DECAY': 1.06256e-05,
                'ENCODER_LR_DECAY': 0.12234086,
                'TVERSKY_BETA': 0.5,
                'TVERSKY_WEIGHT': 1.0,
                'CE_WEIGHT': 1.8
            },
            'focal_dice': {
                'LR': 0.0003811899,
                'WEIGHT_DECAY': 0.000188758,
                'ENCODER_LR_DECAY': 0.1361499,
                'DICE_WEIGHT': 1.8,
                'FOCAL_GAMMA': 2.0,
                'FOCAL_WEIGHT': 1.0
            },
            'focal_tversky': {
                'LR': 0.0003811899,
                'WEIGHT_DECAY': 0.000188758,
                'ENCODER_LR_DECAY': 0.1361499,
                'TVERSKY_BETA': 0.7,
                'TVERSKY_WEIGHT': 1.0,
                'FOCAL_GAMMA': 2.0,
                'FOCAL_WEIGHT': 0.30
            }
        }
    }

    # Augmentation Probabilities
    P_AFFINE = 0.60
    P_DEFOCUS = 0.15
    P_DISTORTION = 0.05
    P_COLOR = 0.30
    P_NOISE = 0.1

    # Model Checkpoint name
    MODEL_SAVE_NAME = "best_transunet_pollen.pth"