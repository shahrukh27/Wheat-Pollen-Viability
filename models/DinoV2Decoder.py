import json
import logging
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import Dinov2Config, UperNetConfig, UperNetForSemanticSegmentation
from peft import LoraConfig, get_peft_model
from utilities.configs.dinov2decode_config import Config

logger = logging.getLogger(__name__)


class DINOv2SegPollen(nn.Module):
    def __init__(self, num_classes=3, pretrained=True, use_lora=True, verify_loaded=True):
        super().__init__()

        backbone_path = Path(Config.DINOV2_BACKBONE.strip()).resolve()
        config_file = backbone_path / "config.json"
        weights_file = backbone_path / "model.safetensors"

        if not config_file.is_file():
            raise FileNotFoundError(f"Expected config.json at '{config_file}', but it was not found.")

        out_features = getattr(Config, "OUT_FEATURES", ["stage3", "stage6", "stage9", "stage12"])

        # 1. Load Dinov2Config directly from local config.json (bypasses Hub repo_id validation)
        with open(config_file, "r", encoding="utf-8") as f:
            config_dict = json.load(f)

        config_dict["out_features"] = out_features
        config_dict["reshape_hidden_states"] = True
        config_dict["apply_layernorm"] = True
        backbone_config = Dinov2Config.from_dict(config_dict)
        self.patch_size = backbone_config.patch_size  # 14 for DINOv2

        # 2. Official Hugging Face / MMSegmentation UPerNet architecture
        id2label = {i: f"class_{i}" for i in range(num_classes)}
        label2id = {v: k for k, v in id2label.items()}

        upernet_config = UperNetConfig(
            backbone_config=backbone_config,
            id2label=id2label,
            label2id=label2id,
            use_auxiliary_head=False,
        )
        self.model = UperNetForSemanticSegmentation(upernet_config)

        # 3. Load official pretrained weights directly from local model.safetensors
        cleaned_state_dict = None
        if pretrained:
            if not weights_file.is_file():
                raise FileNotFoundError(f"Expected model.safetensors at '{weights_file}', but it was not found.")

            raw_state_dict = load_file(str(weights_file))
            cleaned_state_dict = {}

            for k, v in raw_state_dict.items():
                if k.startswith("dinov2."):
                    k = k[len("dinov2."):]
                k = k.replace(".attention.attention.query.", ".attention.q_proj.")
                k = k.replace(".attention.attention.key.", ".attention.k_proj.")
                k = k.replace(".attention.attention.value.", ".attention.v_proj.")
                k = k.replace(".attention.output.dense.", ".attention.o_proj.")
                cleaned_state_dict[k] = v

            missing, _ = self.model.backbone.load_state_dict(cleaned_state_dict, strict=False)
            non_pooler_missing = [k for k in missing if not k.startswith("pooler.")]
            if non_pooler_missing:
                raise RuntimeError(f"Missing critical DINOv2 backbone keys: {non_pooler_missing}")
            del raw_state_dict

        # 4. Standard PEFT LoRA wrapper on DINOv2 transformer attention & MLP layers
        if use_lora:
            lora_config = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"],
                lora_dropout=0.05,
                bias="none",
            )
            peft_backbone = get_peft_model(self.model.backbone, lora_config)
            self.model.backbone = peft_backbone.base_model

        # 5. Built-in load & parameter sanity check
        if verify_loaded:
            self._verify_model_integrity(
                pretrained=pretrained,
                use_lora=use_lora,
                cleaned_state_dict=cleaned_state_dict,
            )

        del cleaned_state_dict

    def _verify_model_integrity(self, pretrained: bool, use_lora: bool, cleaned_state_dict=None):
        if pretrained and cleaned_state_dict is not None:
            raw_backbone_sd = self.model.backbone.state_dict()
            normalized_backbone_sd = {
                (k[len("model."):] if k.startswith("model.") else k): v
                for k, v in raw_backbone_sd.items()
            }

            sample_key = "embeddings.patch_embeddings.projection.weight"
            if sample_key not in normalized_backbone_sd or sample_key not in cleaned_state_dict:
                shared_keys = [
                    k for k in cleaned_state_dict.keys()
                    if k in normalized_backbone_sd and not k.startswith("pooler.")
                ]
                if not shared_keys:
                    raise RuntimeError(
                        f"No overlapping weight keys found! Sample backbone keys: "
                        f"{list(normalized_backbone_sd.keys())[:5]}"
                    )
                sample_key = shared_keys[0]

            loaded_tensor = normalized_backbone_sd[sample_key].detach().cpu()
            file_tensor = cleaned_state_dict[sample_key].detach().cpu()
            if not torch.allclose(loaded_tensor, file_tensor, atol=1e-6):
                raise RuntimeError(f"Pretrained DINOv2 weight parity check failed on '{sample_key}'!")

        backbone_trainable = sum(p.numel() for p in self.model.backbone.parameters() if p.requires_grad)
        backbone_frozen = sum(p.numel() for p in self.model.backbone.parameters() if not p.requires_grad)
        decoder_trainable = sum(
            p.numel() for n, p in self.model.named_parameters()
            if not n.startswith("backbone.") and p.requires_grad
        )

        if use_lora and (backbone_trainable == 0 or backbone_frozen == 0):
            raise RuntimeError(
                f"LoRA verification failed: backbone_trainable={backbone_trainable}, backbone_frozen={backbone_frozen}"
            )
        if decoder_trainable == 0:
            raise RuntimeError("UPerNet decoder verification failed: 0 trainable decoder parameters found.")

        logger.info(
            f"[DINOv2+UPerNet Verified] Pretrained={pretrained} | LoRA={use_lora} | "
            f"Backbone Trainable: {backbone_trainable:,} | Backbone Frozen: {backbone_frozen:,} | "
            f"Decoder Trainable: {decoder_trainable:,}"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # Prevent BatchNorm crash on (B=1, C, 1, 1) inside UPerNet's 1x1 Pyramid Pooling branch
        if mode and hasattr(self.model, "decode_head") and hasattr(self.model.decode_head, "psp_modules"):
            first_stage = next(iter(self.model.decode_head.psp_modules.children()), None)
            if first_stage is not None:
                for m in first_stage.modules():
                    if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                        m.eval()
        return self

    def forward(self, x):
        orig_H, orig_W = getattr(Config, "IMAGE_SIZE", (x.shape[2], x.shape[3]))

        # Compute nearest multiple of patch_size (e.g., 512 -> 518 for patch_size=14)
        target_H = math.ceil(orig_H / self.patch_size) * self.patch_size
        target_W = math.ceil(orig_W / self.patch_size) * self.patch_size

        if (x.shape[2], x.shape[3]) != (target_H, target_W):
            x_in = F.interpolate(
                x,
                size=(target_H, target_W),
                mode="bilinear",
                align_corners=False,
            )
        else:
            x_in = x

        outputs = self.model(pixel_values=x_in)
        logits = outputs.logits

        # Upscale logits back to exact Config.IMAGE_SIZE (512, 512)
        if logits.shape[-2:] != (orig_H, orig_W):
            logits = F.interpolate(
                logits,
                size=(orig_H, orig_W),
                mode="bilinear",
                align_corners=False,
            )

        return logits
