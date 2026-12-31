"""
Define all model specific settings
"""

import importlib
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
DEFAULT_SEEDS = [42, 32, 35, 55, 67]

SCHEDULER_PATIENCE = 5
EARLY_STOP_PATIENCE = 15


def load_config(spec):
    return importlib.import_module(spec["config"]).Config


def reroot_config(cfg, base_dir):
    """Point every output path of a model Config under base_dir, keeping the
    original <weights>/<model>/<loss>[/predicted_masks] relative layout."""
    base_dir = os.path.abspath(base_dir)

    def reroot(path):
        path = os.path.normpath(path)
        if not os.path.relpath(path, base_dir).startswith(".."):
            return path
        rel = os.path.relpath(path, DEFAULT_OUTPUTS_ROOT)
        if not rel.startswith(".."):
            return os.path.join(base_dir, rel)
        raise ValueError(f"Output path {path!r} is not under {DEFAULT_OUTPUTS_ROOT}")

    cfg.OUTPUT_DIR_DICT = {
        weights: {
            loss: {kind: reroot(path) for kind, path in dirs.items()}
            for loss, dirs in losses.items()
        }
        for weights, losses in cfg.OUTPUT_DIR_DICT.items()
    }
    cfg.OUTPUT_DIR_MODEL = reroot(cfg.OUTPUT_DIR_MODEL)
    cfg.OUTPUT_DIR_MASKS = reroot(cfg.OUTPUT_DIR_MASKS)
    return cfg

##################################################################
##  Loss builders (argument-driven class-weight / alpha policy)
##################################################################

def build_ce_dice(hp, cfg, class_weights):
    from utilities.losses import CombinedCEDiceLoss
    return CombinedCEDiceLoss(
        ce_weight=hp["CE_WEIGHT"],
        dice_weight=hp["DICE_WEIGHT"],
        class_weights=None if class_weights == "without_weights" else cfg.LOG_IF_CLASS_WEIGHTS,
    )


def build_focal_dice(hp, cfg, class_weights):
    from utilities.losses import CombinedFocalDiceLoss
    return CombinedFocalDiceLoss(
        focal_weight=hp["FOCAL_WEIGHT"],
        gamma=hp["FOCAL_GAMMA"],
        dice_weight=hp["DICE_WEIGHT"],
        alpha=None if class_weights == "without_weights" else cfg.ALPHA_FOCAL,
    )


def build_ce_tversky(hp, cfg, class_weights):
    from utilities.losses import CombinedCETverskyLoss
    return CombinedCETverskyLoss(
        ce_weight=hp["CE_WEIGHT"],
        tversky_weight=hp["TVERSKY_WEIGHT"],
        tversky_beta=hp["TVERSKY_BETA"],
        tversky_alpha=1 - hp["TVERSKY_BETA"],
        ce_class_weights=None if class_weights == "without_weights" else cfg.LOG_IF_CLASS_WEIGHTS,
    )


LOSS_BUILDERS = {
    "ce_dice": build_ce_dice,
    "focal_dice": build_focal_dice,
    "ce_tversky": build_ce_tversky,
}

############################################################################
##  Model factories (lazy imports so only the selected model's deps load)
###########################################################################

def _build_unet(cfg, for_eval=False):
    import segmentation_models_pytorch as smp
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None if for_eval else "imagenet",
        in_channels=3,
        classes=cfg.NUM_CLASSES,
    ).to(cfg.DEVICE)


def _build_convnext(cfg, for_eval=False):
    from models.ConvNextV2 import ConvNeXtV2Pollen
    return ConvNeXtV2Pollen(
        num_classes=cfg.NUM_CLASSES, pretrained=True, checkpoint_path=cfg.CONVNEXT_BACKBONE
    ).to(cfg.DEVICE)


def _build_segformer(cfg, for_eval=False):
    from models.SegFormer import SegFormerPollen
    return SegFormerPollen(num_classes=cfg.NUM_CLASSES, pretrained=True).to(cfg.DEVICE)


def _build_eva02(cfg, for_eval=False):
    from models.EVA02 import Eva02Pollen
    return Eva02Pollen(num_classes=cfg.NUM_CLASSES, pretrained=True, verify_loaded=True).to(cfg.DEVICE)


def _build_swint(cfg, for_eval=False):
    from models.SwinT import SwinPollen
    img_size = getattr(cfg, "IMG_SIZE", 512)
    return SwinPollen(
        num_classes=cfg.NUM_CLASSES, pretrained=True,
        checkpoint_path=cfg.BACKBONE_PATH, img_size=img_size,
    ).to(cfg.DEVICE)


def _build_dinov2(cfg, for_eval=False):
    from models.DinoV2Decoder import DINOv2SegPollen
    return DINOv2SegPollen(num_classes=cfg.NUM_CLASSES, pretrained=True, use_lora=True).to(cfg.DEVICE)


def _build_hrnet(cfg, for_eval=False):
    from models.HRNetV2OCR import HRNetV2OCR
    return HRNetV2OCR(
        num_classes=cfg.NUM_CLASSES,
        backbone_name=cfg.BACKBONE_NAME,
        pretrained=True,
        checkpoint_path=cfg.HRNETV2OCR_BACKBONE,
        ocr_mid_channels=cfg.OCR_MID_CHANNELS,
        ocr_key_channels=cfg.OCR_KEY_CHANNELS,
        dropout=cfg.DROPOUT,
    ).to(cfg.DEVICE)


def _build_siglip(cfg, for_eval=False):
    from models.SigLIP2 import SigLIP2SegPollen
    return SigLIP2SegPollen(
        num_classes=cfg.NUM_CLASSES, pretrained=True, use_lora=True, verify_loaded=True
    ).to(cfg.DEVICE)


def _build_transunet(cfg, for_eval=False):
    from models.TransUNet import TransUNetPollen
    img_size = getattr(cfg, "IMG_SIZE", 512)
    return TransUNetPollen(
        num_classes=cfg.NUM_CLASSES,
        pretrained=True,
        cnn_checkpoint_path=cfg.CNN_CHECKPOINT_PATH,
        vit_checkpoint_path=cfg.VIT_CHECKPOINT_PATH,
        img_size=img_size
    ).to(cfg.DEVICE)

############################################################################
##  Optimizer parameter-group factories (encoder differential LR)
###########################################################################

def _groups_flat(model, hp):
    return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": hp["LR"]}]


def _groups_backbone_prefix(model, hp):
    return [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")],
            "lr": hp["LR"] * hp["ENCODER_LR_DECAY"],
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")],
            "lr": hp["LR"],
        },
    ]


def _groups_segformer(model, hp):
    return [
        {
            "params": [p for n, p in model.model.segformer.named_parameters() if p.requires_grad],
            "lr": hp["LR"] * hp["ENCODER_LR_DECAY"],
        },
        {
            "params": [p for n, p in model.model.decode_head.named_parameters() if p.requires_grad],
            "lr": hp["LR"],
        },
    ]


def _groups_swint(model, hp):
    decoder_params = (
        list(model.stem_1x.parameters())
        + list(model.stem_2x.parameters())
        + list(model.dec4.parameters())
        + list(model.dec3.parameters())
        + list(model.dec2.parameters())
        + list(model.dec1.parameters())
        + list(model.dec0.parameters())
        + list(model.head.parameters())
    )
    return [
        {
            "params": [p for n, p in model.backbone.named_parameters() if p.requires_grad],
            "lr": hp["LR"] * hp["ENCODER_LR_DECAY"],
        },
        {
            "params": [p for p in decoder_params if p.requires_grad],
            "lr": hp["LR"],
        },
    ]


def _groups_dinov2(model, hp):
    return [
        {
            "params": [p for p in model.model.backbone.parameters() if p.requires_grad],
            "lr": hp["LR"] * hp["ENCODER_LR_DECAY"],
        },
        {
            "params": [
                p for n, p in model.model.named_parameters()
                if not n.startswith("backbone.") and p.requires_grad
            ],
            "lr": hp["LR"],
        },
    ]


def _groups_hrnet(model, hp):
    encoder_lr_decay = hp.get("ENCODER_LR_DECAY", 1.0)
    if encoder_lr_decay != 1.0:
        backbone_ids = {id(p) for p in model.backbone.parameters()}
        head_params = [p for p in model.parameters() if id(p) not in backbone_ids and p.requires_grad]
        return [
            {
                "params": [p for p in model.backbone.parameters() if p.requires_grad],
                "lr": hp["LR"] * encoder_lr_decay,
            },
            {"params": head_params, "lr": hp["LR"]},
        ]
    return [p for p in model.parameters() if p.requires_grad]


def _groups_siglip(model, hp):
    decoder_params = (
        [p for p in model.decoder.parameters() if p.requires_grad]
        + [p for p in model.fpn1.parameters() if p.requires_grad]
        + [p for p in model.fpn2.parameters() if p.requires_grad]
    )
    return [
        {
            "params": [p for p in model.vision_encoder.parameters() if p.requires_grad],
            "lr": hp["LR"] * hp["ENCODER_LR_DECAY"],
        },
        {"params": decoder_params, "lr": hp["LR"]},
    ]


def _groups_transunet(model, hp):

    decoder_params = (
            list(model.stem_1x.parameters())
            + list(model.stem_2x.parameters())
            + list(model.dec4.parameters())
            + list(model.dec3.parameters())
            + list(model.dec2.parameters())
            + list(model.dec1.parameters())
            + list(model.dec0.parameters())
            + list(model.head.parameters())
    )

    return [
        {
            "params": [p for n, p in model.backbone.named_parameters() if p.requires_grad],
            "lr": hp["LR"] * hp["ENCODER_LR_DECAY"],
        },
        {
            "params": [p for p in decoder_params if p.requires_grad],
            "lr": hp["LR"],
        },
    ]

############################################################################
##  loss/weights are each model's tuned default combination
##  csv preserves the original compiled-results filename
###########################################################################

MODEL_SPECS = {
    "unet": {
        "config": "utilities.configs.unet_config",
        "display": "UNet",
        "loss": "focal_dice", "weights": "without_weights",
        "loss_builder": "focal_dice", "csv": "unet_eval.csv",
        "build_model": _build_unet, "param_groups": _groups_flat,
        "skip_small_batches": False, "aux_loss": False,
    },
    "convnext": {
        "config": "utilities.configs.convnext_config",
        "display": "ConvNeXt-V2",
        "loss": "focal_dice", "weights": "with_smoothed_if_weights",
        "loss_builder": "focal_dice", "csv": "convnextv2_eval.csv",
        "build_model": _build_convnext, "param_groups": _groups_backbone_prefix,
        "skip_small_batches": False, "aux_loss": False,
    },
    "segformer": {
        "config": "utilities.configs.segformer_config",
        "display": "SegFormer",
        "loss": "focal_dice", "weights": "without_weights",
        "loss_builder": "focal_dice", "csv": "segformer_eval.csv",
        "build_model": _build_segformer, "param_groups": _groups_segformer,
        "skip_small_batches": False, "aux_loss": False,
    },
    "eva02": {
        "config": "utilities.configs.eva02_config",
        "display": "EVA-02",
        "loss": "ce_dice", "weights": "without_weights",
        "loss_builder": "ce_dice", "csv": "eva02_eval.csv",
        "build_model": _build_eva02, "param_groups": _groups_backbone_prefix,
        "skip_small_batches": False, "aux_loss": False,
    },
    "swint": {
        "config": "utilities.configs.swint_config",
        "display": "Swin-Transformer",
        "loss": "focal_dice", "weights": "without_weights",
        "loss_builder": "focal_dice", "csv": "swint_eval.csv",
        "build_model": _build_swint, "param_groups": _groups_swint,
        "skip_small_batches": False, "aux_loss": False,
    },
    "dinov2decoder": {
        "config": "utilities.configs.dinov2decode_config",
        "display": "DINOv2 + UPerNet",
        "loss": "ce_dice", "weights": "with_smoothed_if_weights",
        "loss_builder": "ce_dice", "csv": "dinov2_eval.csv",
        "build_model": _build_dinov2, "param_groups": _groups_dinov2,
        "skip_small_batches": True, "aux_loss": False,
    },
    "hrnetv2ocr": {
        "config": "utilities.configs.hrnetv2ocr_config",
        "display": "HRNetV2 + OCR",
        "loss": "ce_tversky", "weights": "without_weights",
        "loss_builder": "ce_tversky", "csv": "hrnetv2ocr_eval.csv",
        "build_model": _build_hrnet, "param_groups": _groups_hrnet,
        "skip_small_batches": False, "aux_loss": True,
    },
    "siglip2": {
        "config": "utilities.configs.siglip2_config",
        "display": "SigLIP2 + UPerNet",
        "loss": "focal_dice", "weights": "with_smoothed_if_weights",
        "loss_builder": "focal_dice", "csv": "siglip2_eval.csv",
        "build_model": _build_siglip, "param_groups": _groups_siglip,
        "skip_small_batches": True, "aux_loss": False,
    },
    "transunet": {
        "config": "utilities.configs.transunet_config",
        "display": "TransUNet",
        "loss": "ce_tversky", "weights": "with_smoothed_if_weights",
        "loss_builder": "ce_tversky", "csv": "transunet_eval.csv",
        "build_model": _build_transunet, "param_groups": _groups_transunet,
        "skip_small_batches": False, "aux_loss": False,
    },
}


def get_spec(model_name):
    key = model_name.lower()
    if key not in MODEL_SPECS:
        raise KeyError(f"Unknown model {model_name!r}. Available: {', '.join(MODEL_SPECS)}")
    return MODEL_SPECS[key]
