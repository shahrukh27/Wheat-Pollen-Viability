import logging
import os
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors.torch import load_file as load_safetensors
except ImportError:
    load_safetensors = None

logger = logging.getLogger(__name__)


def _load_local_state_dict(path: str) -> dict:
    if path.endswith(".safetensors"):
        if load_safetensors is None:
            raise ImportError(
                "safetensors is required to load .safetensors checkpoints. "
                "Install it with: pip install safetensors"
            )
        return load_safetensors(path, device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


class SpatialGatherModule(nn.Module):
    """Aggregates pixel features into soft object-region representations."""

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale

    def forward(self, feats: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        batch_size, num_classes, _, _ = probs.size()
        _, channels, _, _ = feats.size()

        probs = probs.view(batch_size, num_classes, -1)
        probs = F.softmax(self.scale * probs, dim=2)

        feats = feats.view(batch_size, channels, -1).permute(0, 2, 1)
        ocr_context = torch.matmul(probs, feats).permute(0, 2, 1).unsqueeze(3)
        return ocr_context


class ObjectAttentionBlock(nn.Module):
    """Computes pixel-to-object relation weights and enhances pixel features."""

    def __init__(self, in_channels: int, key_channels: int):
        super().__init__()
        self.key_channels = key_channels

        self.f_pixel = nn.Sequential(
            nn.Conv2d(in_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(key_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True),
        )
        self.f_object = nn.Sequential(
            nn.Conv2d(in_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(key_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True),
        )
        self.f_down = nn.Sequential(
            nn.Conv2d(in_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True),
        )
        self.f_up = nn.Sequential(
            nn.Conv2d(key_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feats: torch.Tensor, proxy: torch.Tensor) -> torch.Tensor:
        batch_size, _, h, w = feats.size()

        query = self.f_pixel(feats).view(batch_size, self.key_channels, -1).permute(0, 2, 1)
        key = self.f_object(proxy).view(batch_size, self.key_channels, -1)
        value = self.f_down(proxy).view(batch_size, self.key_channels, -1).permute(0, 2, 1)

        sim_map = torch.matmul(query, key) * (self.key_channels ** -0.5)
        sim_map = F.softmax(sim_map, dim=-1)

        context = torch.matmul(sim_map, value).permute(0, 2, 1).contiguous()
        context = context.view(batch_size, self.key_channels, h, w)
        return self.f_up(context)


class HRNetV2OCR(nn.Module):

    def __init__(
        self,
        num_classes: int = 3,
        backbone_name: str = "hrnet_w32",
        pretrained: bool = True,
        checkpoint_path: str = "",
        ocr_mid_channels: int = 512,
        ocr_key_channels: int = 256,
        dropout: float = 0.05,
        img_size: int = 512,
    ):
        super().__init__()

        resolved_checkpoint = ""
        if checkpoint_path:
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(
                    f"Checkpoint path does not exist: {checkpoint_path}"
                )

            if os.path.isdir(checkpoint_path):
                for fname in ("model.safetensors", "pytorch_model.bin", "model.pth"):
                    candidate = os.path.join(checkpoint_path, fname)
                    if os.path.isfile(candidate):
                        resolved_checkpoint = candidate
                        break
                if not resolved_checkpoint:
                    raise FileNotFoundError(
                        f"No valid weight file (model.safetensors / pytorch_model.bin / model.pth) "
                        f"found in directory: {checkpoint_path}"
                    )
            elif os.path.isfile(checkpoint_path):
                resolved_checkpoint = checkpoint_path
            else:
                raise ValueError(f"Invalid checkpoint_path provided: {checkpoint_path}")

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained if not resolved_checkpoint else False,
            features_only=True,
        )

        if resolved_checkpoint:
            raw_state = _load_local_state_dict(resolved_checkpoint)
            if isinstance(raw_state, dict):
                if "state_dict" in raw_state and isinstance(raw_state["state_dict"], dict):
                    raw_state = raw_state["state_dict"]
                elif "model" in raw_state and isinstance(raw_state["model"], dict):
                    raw_state = raw_state["model"]

            # Align key prefixes with self.backbone.state_dict() across timm versions
            model_keys = set(self.backbone.state_dict().keys())
            uses_model_prefix = any(k.startswith("model.") for k in model_keys)
            cleaned_state = {}
            for k, v in raw_state.items():
                clean_k = k[7:] if k.startswith("module.") else k
                if uses_model_prefix and not clean_k.startswith("model."):
                    clean_k = f"model.{clean_k}"
                elif not uses_model_prefix and clean_k.startswith("model."):
                    clean_k = clean_k[6:]
                cleaned_state[clean_k] = v

            missing_keys, unexpected_keys = self.backbone.load_state_dict(
                cleaned_state, strict=False
            )
            if missing_keys:
                raise RuntimeError(
                    f"Missing backbone keys when loading {resolved_checkpoint}: {missing_keys}"
                )

            allowed_prefixes = (
                "downsamp_modules.",
                "final_layer.",
                "classifier.",
                "model.downsamp_modules.",
                "model.final_layer.",
                "model.classifier.",
            )
            bad_unexpected = [
                k for k in unexpected_keys if not k.startswith(allowed_prefixes)
            ]
            if bad_unexpected:
                raise RuntimeError(
                    f"Unexpected non-head keys in {resolved_checkpoint}: {bad_unexpected}"
                )

        # Concatenate the 4 multi-resolution HRNetV2 branches (skipping stem index 0)
        all_channels = self.backbone.feature_info.channels()
        branch_indices = list(range(1, len(all_channels)))
        branch_channels = all_channels[1:]
        total_in_channels = sum(branch_channels)

        self.aux_head = nn.Sequential(
            nn.Conv2d(total_in_channels, total_in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(total_in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(total_in_channels, num_classes, kernel_size=1),
        )

        self.conv3x3_ocr = nn.Sequential(
            nn.Conv2d(total_in_channels, ocr_mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ocr_mid_channels),
            nn.ReLU(inplace=True),
        )

        self.ocr_gather_head = SpatialGatherModule(scale=1.0)
        self.ocr_distri_head = ObjectAttentionBlock(
            in_channels=ocr_mid_channels,
            key_channels=ocr_key_channels,
        )

        self.cls_head = nn.Sequential(
            nn.Conv2d(ocr_mid_channels * 2, ocr_mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(ocr_mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(ocr_mid_channels, num_classes, kernel_size=1),
        )

        backbone_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        if backbone_trainable == 0:
            raise RuntimeError(f"Backbone '{backbone_name}' initialized with 0 trainable parameters.")

        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        decoder_trainable = total_trainable - backbone_trainable
        is_pretrained = bool(pretrained or resolved_checkpoint)

        logger.info(
            f"[HRNetV2 ({backbone_name}) + OCR Verified] "
            f"Pretrained={is_pretrained} | "
            f"Input={img_size}x{img_size} -> Backbone={img_size}x{img_size} | "
            f"Stages={branch_channels} | "
            f"Branch Indices={branch_indices} | "
            f"Backbone Trainable: {backbone_trainable:,} | "
            f"Decoder Trainable: {decoder_trainable:,}"
        )

    def forward(self, x: torch.Tensor):
        input_size = x.shape[-2:]

        feat0, *other_feats = self.backbone(x)[1:]
        target_size = feat0.shape[-2:]

        upsampled_branches = [feat0]
        for feat in other_feats:
            upsampled_branches.append(
                F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            )
        hrnet_feats = torch.cat(upsampled_branches, dim=1)

        aux_logits = self.aux_head(hrnet_feats)

        feats = self.conv3x3_ocr(hrnet_feats)
        context = self.ocr_gather_head(feats, aux_logits)
        ocr_context = self.ocr_distri_head(feats, context)

        final_logits = self.cls_head(torch.cat([feats, ocr_context], dim=1))

        final_out = F.interpolate(final_logits, size=input_size, mode="bilinear", align_corners=False)
        aux_out = F.interpolate(aux_logits, size=input_size, mode="bilinear", align_corners=False)

        if self.training:
            return final_out, aux_out
        return final_out
