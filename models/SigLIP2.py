import gc
import json
import logging
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers.models.upernet.modeling_upernet import UperNetHead
from peft import LoraConfig, get_peft_model
from utilities.configs.siglip2_config import Config

from transformers import PretrainedConfig, SiglipVisionConfig as VisionConfigCls, SiglipVisionModel as VisionModelCls, UperNetConfig

logger = logging.getLogger(__name__)


class SigLIP2SegPollen(nn.Module):
    """Inputs are ImageNet-normalized batches from the shared dataloader; forward()
    converts them to the SigLIP [-1, 1] range internally.
    """

    def __init__(self, num_classes=3, pretrained=True, use_lora=True, verify_loaded=True):
        super().__init__()

        backbone_path = Path(Config.SIGLIP2_BACKBONE.strip()).resolve()
        config_file = backbone_path / "config.json"
        weights_file = backbone_path / "model.safetensors"

        if not config_file.is_file():
            raise FileNotFoundError(
                f"Expected config.json at '{config_file}', but it was not found. "
                f"Verify Config.SIGLIP_BACKBONE points to your local siglip2-base-patch16-512 directory."
            )

        # 1. Load SiglipVisionConfig directly from local config.json (bypasses Hub repo_id validation)
        with open(config_file, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)

        vision_cfg_dict = raw_cfg.get("vision_config", raw_cfg)
        vision_config = VisionConfigCls.from_dict(vision_cfg_dict)
        self.patch_size = vision_config.patch_size
        hidden_size = vision_config.hidden_size
        self.expected_size = vision_config.image_size  # 512; fixed-resolution variant

        # Dataloader normalization constants (datasets.datasets A.Normalize), used to
        # undo ImageNet scaling before applying the SigLIP [-1, 1] range in forward().
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # 2. Instantiate the vision model in pure float32
        self.vision_encoder = VisionModelCls(vision_config).float()

        # 3. Load official pretrained vision weights directly from local model.safetensors
        vision_sd = None
        if pretrained:
            if not weights_file.is_file():
                raise FileNotFoundError(f"Expected model.safetensors at '{weights_file}', but it was not found.")

            raw_sd = load_file(str(weights_file))
            vision_sd = {
                k[len("vision_model."):]: v.float()
                for k, v in raw_sd.items()
                if k.startswith("vision_model.")
            }
            del raw_sd
            gc.collect()

            if not vision_sd:
                raise RuntimeError("No 'vision_model.*' keys found in SigLIP 2 model.safetensors!")

            # strict=True guarantees 100% of SigLIP 2 vision encoder weights match with zero missing layers
            self.vision_encoder.load_state_dict(vision_sd, strict=True)

        # 4. Standard PEFT LoRA wrapper on SigLIP 2 attention & MLP projections
        if use_lora:
            lora_config = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
                lora_dropout=0.05,
                bias="none",
            )
            self.vision_encoder = get_peft_model(self.vision_encoder, lora_config).base_model

        # 5. Standard UPerNet multi-scale pyramid resampling (1/4, 1/8, 1/16, 1/32) + official UperNetHead
        self.stage_indices = getattr(Config, "OUT_LAYER_INDICES", [3, 6, 9, 12])

        stage_channels = [hidden_size] * len(self.stage_indices)

        # Standard ViT -> 4-stage FPN spatial resamplers (4x, 2x, 1x, 0.5x of 32x32 patch grid -> 128, 64, 32, 16)
        self.fpn1 = nn.Sequential(
            nn.ConvTranspose2d(hidden_size, hidden_size, kernel_size=2, stride=2),
            nn.BatchNorm2d(hidden_size),
            nn.GELU(),
            nn.ConvTranspose2d(hidden_size, hidden_size, kernel_size=2, stride=2),
        )
        self.fpn2 = nn.ConvTranspose2d(hidden_size, hidden_size, kernel_size=2, stride=2)
        self.fpn3 = nn.Identity()
        self.fpn4 = nn.MaxPool2d(kernel_size=2, stride=2)

        id2label = {i: f"class_{i}" for i in range(num_classes)}
        label2id = {v: k for k, v in id2label.items()}
        upernet_config = UperNetConfig(
            backbone_config=PretrainedConfig(stage_names=["s1", "s2", "s3", "s4"]),
            id2label=id2label,
            label2id=label2id,
            auxiliary_in_channels=stage_channels[-2],
            use_auxiliary_head=False,
        )
        self.decoder = UperNetHead(upernet_config, in_channels=stage_channels)

        if verify_loaded:
            self._verify_model_integrity(
                pretrained=pretrained,
                use_lora=use_lora,
                stage_channels=stage_channels,
                vision_sd=vision_sd,
            )

        del vision_sd
        gc.collect()

    def _verify_model_integrity(
        self,
        pretrained: bool,
        use_lora: bool,
        stage_channels: list,
        vision_sd: dict = None,
    ):
        if pretrained and vision_sd is not None:
            raw_sd = self.vision_encoder.state_dict()
            norm_sd = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in raw_sd.items()}
            sample_key = "embeddings.patch_embedding.weight"
            if sample_key not in norm_sd or sample_key not in vision_sd:
                shared = [k for k in vision_sd if k in norm_sd]
                if not shared:
                    raise RuntimeError("No overlapping keys between checkpoint and SigLIP 2 vision_encoder!")
                sample_key = shared[0]

            if not torch.allclose(norm_sd[sample_key].detach().cpu(), vision_sd[sample_key].detach().cpu(), atol=1e-6):
                raise RuntimeError(f"Pretrained SigLIP 2 weight parity check failed on '{sample_key}'!")

        backbone_trainable = sum(p.numel() for p in self.vision_encoder.parameters() if p.requires_grad)
        backbone_frozen = sum(p.numel() for p in self.vision_encoder.parameters() if not p.requires_grad)
        decoder_trainable = (
            sum(p.numel() for p in self.decoder.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.fpn1.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.fpn2.parameters() if p.requires_grad)
        )

        if use_lora and (backbone_trainable == 0 or backbone_frozen == 0):
            raise RuntimeError(
                f"LoRA verification failed: backbone_trainable={backbone_trainable}, backbone_frozen={backbone_frozen}"
            )
        if decoder_trainable == 0:
            raise RuntimeError("UPerNet decoder verification failed: 0 trainable parameters.")

        logger.info(
            f"[SigLIP2-512 ({VisionModelCls.__name__}) + UPerNet Verified] Pretrained={pretrained} | "
            f"Stages={stage_channels} | LoRA={use_lora} | Backbone Trainable: {backbone_trainable:,} | "
            f"Backbone Frozen: {backbone_frozen:,} | Decoder Trainable: {decoder_trainable:,}"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # Prevent BatchNorm crash on (B=1, C, 1, 1) inside UPerNet's 1x1 Pyramid Pooling branch
        if mode and hasattr(self.decoder, "psp_modules"):
            first_stage = next(iter(self.decoder.psp_modules.children()), None)
            if first_stage is not None:
                for m in first_stage.modules():
                    if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                        m.eval()
        return self

    def forward(self, x):
        orig_H, orig_W = x.shape[2], x.shape[3]

        if x.dtype != torch.float32:
            x = x.float()

        # Undo the dataloader's ImageNet normalization, then apply the SigLIP
        # processor scaling (mean=std=0.5 -> [-1, 1]).
        x = x * self.imagenet_std + self.imagenet_mean
        x = (x - 0.5) / 0.5

        if (x.shape[2], x.shape[3]) != (self.expected_size, self.expected_size):
            x = F.interpolate(x, size=(self.expected_size, self.expected_size), mode="bilinear", align_corners=False)

        # Native 512x512 -> 32x32 patch grid (1,024 tokens, zero CLS token in SigLIP 2)
        outputs = self.vision_encoder(pixel_values=x, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        B = x.shape[0]
        grid_H = self.expected_size // self.patch_size  # 512 // 16 = 32
        grid_W = self.expected_size // self.patch_size  # 512 // 16 = 32

        stage_maps = []
        for idx in self.stage_indices:
            tokens = hidden_states[idx]  # (B, 1024, 768)
            spatial = tokens.transpose(1, 2).reshape(B, -1, grid_H, grid_W)
            stage_maps.append(spatial)

        multi_scale_features = [
            self.fpn1(stage_maps[0]),  # (B, 768, 128, 128) -> 1/4 scale
            self.fpn2(stage_maps[1]),  # (B, 768, 64, 64)   -> 1/8 scale
            self.fpn3(stage_maps[2]),  # (B, 768, 32, 32)   -> 1/16 scale
            self.fpn4(stage_maps[3]),  # (B, 768, 16, 16)   -> 1/32 scale
        ]

        logits = self.decoder(multi_scale_features)

        if logits.shape[-2:] != (orig_H, orig_W):
            logits = F.interpolate(logits, size=(orig_H, orig_W), mode="bilinear", align_corners=False)

        return logits
