import gc
import logging
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.layers import resample_abs_pos_embed
from safetensors.torch import load_file as load_safetensors
from transformers import PretrainedConfig, UperNetConfig
from transformers.models.upernet.modeling_upernet import UperNetHead
from utilities.configs.eva02_config import Config

logger = logging.getLogger(__name__)


class Eva02Pollen(nn.Module):
    def __init__(self, num_classes=3, pretrained=True, verify_loaded=True):
        super().__init__()

        # Dataloader normalization constants (datasets.datasets A.Normalize) and the
        # CLIP constants from the checkpoint's pretrained_cfg; forward() converts
        # ImageNet-normalized inputs to the CLIP scaling EVA-02 was trained with.
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("clip_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

        backbone_path = Path(Config.EVA02_BACKBONE.strip()).resolve()
        model_name = Config.EVA02_MODEL_NAME
        target_size = Config.IMG_HEIGHT  # 512

        probe_model = timm.create_model(model_name, pretrained=False, num_classes=0)
        patch_size = probe_model.patch_embed.patch_size
        self.patch_h, self.patch_w = patch_size if isinstance(patch_size, tuple) else (patch_size, patch_size)
        del probe_model

        self.backbone_img_h = (target_size // self.patch_h) * self.patch_h  # 504
        self.backbone_img_w = (target_size // self.patch_w) * self.patch_w  # 504
        self.grid_h = self.backbone_img_h // self.patch_h  # 36
        self.grid_w = self.backbone_img_w // self.patch_w  # 36

        # 1. Instantiate standard EVA-02 backbone in float32 (no architectural customizations)
        self.backbone = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=0,
            img_size=(self.backbone_img_h, self.backbone_img_w),
        ).float()

        hidden_size = self.backbone.num_features  # 192 (tiny), 384 (small), 768 (base)

        # 2. Load official pretrained weights directly from local safetensors/bin
        vision_sd = None
        if pretrained:
            weight_file = None
            for fname in ("model.safetensors", "pytorch_model.bin"):
                candidate = backbone_path / fname
                if candidate.is_file():
                    weight_file = candidate
                    break
            if weight_file is None:
                raise FileNotFoundError(
                    f"[EVA-02] Expected model.safetensors or pytorch_model.bin in '{backbone_path}', but neither was found."
                )

            if weight_file.suffix == ".safetensors":
                raw_sd = load_safetensors(str(weight_file), device="cpu")
            else:
                raw_sd = torch.load(str(weight_file), map_location="cpu", weights_only=True)

            if "model" in raw_sd and isinstance(raw_sd["model"], dict):
                raw_sd = raw_sd["model"]
            elif "state_dict" in raw_sd and isinstance(raw_sd["state_dict"], dict):
                raw_sd = raw_sd["state_dict"]

            vision_sd = {
                k: v.float()
                for k, v in raw_sd.items()
                if not k.startswith("head.")
            }
            del raw_sd
            gc.collect()

            # Resample absolute positional embeddings from checkpoint size (e.g. 336 -> 504)
            if "pos_embed" in vision_sd and vision_sd["pos_embed"].shape != self.backbone.pos_embed.shape:
                num_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
                vision_sd["pos_embed"] = resample_abs_pos_embed(
                    vision_sd["pos_embed"],
                    new_size=(self.grid_h, self.grid_w),
                    num_prefix_tokens=num_prefix,
                )

            # strict=True guarantees 100% of EVA-02 encoder weights match with zero missing layers
            self.backbone.load_state_dict(vision_sd, strict=True)

        # 3. Standard UPerNet multi-scale pyramid resampling + official UperNetHead
        num_blocks = len(self.backbone.blocks)
        default_indices = [
            num_blocks // 4 - 1,
            num_blocks // 2 - 1,
            (3 * num_blocks) // 4 - 1,
            num_blocks - 1,
        ]
        self.stage_indices = list(getattr(Config, "OUT_LAYER_INDICES", default_indices))
        if len(self.stage_indices) != 4:
            raise ValueError(f"[EVA-02] OUT_LAYER_INDICES must have exactly 4 indices, got {self.stage_indices}.")

        stage_channels = [hidden_size] * 4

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
                stage_channels=stage_channels,
                vision_sd=vision_sd,
            )

        del vision_sd
        gc.collect()

    def _verify_model_integrity(
        self,
        pretrained: bool,
        stage_channels: list,
        vision_sd: dict = None,
    ):
        if pretrained and vision_sd is not None:
            norm_sd = self.backbone.state_dict()
            sample_key = "patch_embed.proj.weight"
            if sample_key not in norm_sd or sample_key not in vision_sd:
                shared = [k for k in vision_sd if k in norm_sd]
                if not shared:
                    raise RuntimeError("No overlapping keys between checkpoint and EVA-02 backbone!")
                sample_key = shared[0]

            if not torch.allclose(norm_sd[sample_key].detach().cpu(), vision_sd[sample_key].detach().cpu(), atol=1e-6):
                raise RuntimeError(f"Pretrained EVA-02 weight parity check failed on '{sample_key}'!")

        backbone_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        decoder_trainable = (
            sum(p.numel() for p in self.decoder.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.fpn1.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.fpn2.parameters() if p.requires_grad)
        )

        if decoder_trainable == 0:
            raise RuntimeError("UPerNet decoder verification failed: 0 trainable parameters.")

        logger.info(
            f"[EVA-02 ({Config.EVA02_MODEL_NAME}) + UPerNet Verified] Pretrained={pretrained} | "
            f"Input=512x512 -> Backbone={self.backbone_img_h}x{self.backbone_img_w} | "
            f"Stages={stage_channels} | Block Indices={self.stage_indices} | "
            f"Backbone Trainable: {backbone_trainable:,} | Decoder Trainable: {decoder_trainable:,}"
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

        # Undo the dataloader's ImageNet normalization, then apply the CLIP
        # mean/std the EVA-02 checkpoint was trained with (pretrained_cfg).
        x = x * self.imagenet_std + self.imagenet_mean
        x = (x - self.clip_mean) / self.clip_std

        if (orig_H, orig_W) != (self.backbone_img_h, self.backbone_img_w):
            x = F.interpolate(
                x,
                size=(self.backbone_img_h, self.backbone_img_w),
                mode="bilinear",
                align_corners=False,
            )

        _, stage_maps = self.backbone.forward_intermediates(
            x,
            indices=self.stage_indices,
            norm=True,
            output_fmt="NCHW",
            intermediates_only=False,
        )

        multi_scale_features = [
            self.fpn1(stage_maps[0]),  # (B, C, 144, 144) -> ~1/4 scale
            self.fpn2(stage_maps[1]),  # (B, C, 72, 72)   -> ~1/8 scale
            self.fpn3(stage_maps[2]),  # (B, C, 36, 36)   -> ~1/16 scale
            self.fpn4(stage_maps[3]),  # (B, C, 18, 18)   -> ~1/32 scale
        ]

        logits = self.decoder(multi_scale_features)

        if logits.shape[-2:] != (orig_H, orig_W):
            logits = F.interpolate(logits, size=(orig_H, orig_W), mode="bilinear", align_corners=False)

        return logits
