import torch


class Config:
    # Directory Paths
    RAW_DATA_DIR = r"D:\E\Research\polen_viability\images\original"
    PROCESSED_DIR = r"E:/Research/Wheat-Pollen-Viability/data/processed"

    OUTPUT_DIR_DICT = {
        "without_weights": {

            'ce_tversky': {'model': r"E:\Research\Wheat-Pollen-Viability\outputs\without_weights\hrnetv2ocr\ce_tversky",
                           'mask': r"E:\Research\Wheat-Pollen-Viability\outputs\without_weights\hrnetv2ocr\ce_tversky\predicted_masks"},
        }
    }

    # Hardware Allocation
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Dataset Properties
    NUM_CLASSES = 3
    CLASS_MAP = {"viable": 1, "non": 2}
    IMAGE_SIZE = (512, 512)
    IMG_HEIGHT = 512
    IMG_WIDTH = 512

    # Training settings
    BACKBONE_NAME = "hrnet_w32"
    OCR_MID_CHANNELS = 512
    OCR_KEY_CHANNELS = 256
    DROPOUT = 0.05
    AUX_LOSS_WEIGHT = 0.4  # Auxiliary supervision weight for OCR soft object regions

    EPOCHS = 100
    BATCH_SIZE = 2
    SEED = 42

    LOG_IF_CLASS_WEIGHTS = torch.tensor([1.00, 3.10, 7.17]).to(DEVICE)
    ALPHA_FOCAL = [0.27, 0.83, 1.91]  ## uses LOG_IF_CLASS_WEIGHTS

    HRNETV2OCR_BACKBONE = r"E:\Research\Wheat-Pollen-Viability\backbone_models\timm\hrnet_w32_ms_in1k"

    GRADIENT_CLIPPING_MAX_NORM = 1.0

    HYPERPARAM_DICT = {
        "without_weights": {
            'ce_dice': {
                'LR': 0.00033639720,
                'WEIGHT_DECAY': 0.0002466243,
                'ENCODER_LR_DECAY': 0.24468172,
                'DICE_WEIGHT': 1.5,
                'CE_WEIGHT': 1.0
            },
            'ce_tversky': {
                'LR': 0.000356369,
                'WEIGHT_DECAY': 0.000103861,
                'ENCODER_LR_DECAY': 0.24468172,
                'TVERSKY_BETA': 0.50,
                'TVERSKY_WEIGHT': 1.0,
                'CE_WEIGHT': 0.9
            },
            'focal_dice': {
                'LR': 3.25909e-04,
                'WEIGHT_DECAY': 0.0002466243,
                'ENCODER_LR_DECAY': 0.5290346,
                'DICE_WEIGHT': 1.5,
                'FOCAL_GAMMA': 1.3,
                'FOCAL_WEIGHT': 1.0
            },
            'focal_tversky': {
                'LR': 0.0003489195,
                'WEIGHT_DECAY': 6.96915e-05,
                'ENCODER_LR_DECAY': 0.5290346,
                'TVERSKY_BETA': 0.7,
                'TVERSKY_WEIGHT': 1.0,
                'FOCAL_GAMMA': 3.0,
                'FOCAL_WEIGHT': 1.9
            }
        },
        "with_smoothed_if_weights": {
            'ce_dice': {
                'LR': 0.00033639720,
                'WEIGHT_DECAY': 0.000166147,
                'ENCODER_LR_DECAY': 0.24468172,
                'DICE_WEIGHT': 4.2,
                'CE_WEIGHT': 1.0
            },
            'ce_tversky': {
                'LR': 0.000356369,
                'WEIGHT_DECAY': 0.00010677,
                'ENCODER_LR_DECAY': 0.24468172,
                'TVERSKY_BETA': 0.5,
                'TVERSKY_WEIGHT': 1.0,
                'CE_WEIGHT': 1.8
            },
            'focal_dice': {
                'LR': 3.25909e-04,
                'WEIGHT_DECAY': 0.0001576387,
                'ENCODER_LR_DECAY': 0.2722998,
                'DICE_WEIGHT': 1.8,
                'FOCAL_GAMMA': 2.0,
                'FOCAL_WEIGHT': 1.0
            },
            'focal_tversky': {
                'LR': 0.0003489195,
                'WEIGHT_DECAY': 0.0006228972,
                'ENCODER_LR_DECAY': 0.2722998,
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
    MODEL_SAVE_NAME = "best_hrnetv2ocr_pollen.pth"
