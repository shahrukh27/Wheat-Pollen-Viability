import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SwinBackbone, SwinConfig


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
            nn.GELU(),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SwinPollen(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        checkpoint_path: str = None,
        img_size: int = 512,
    ):
        super().__init__()

        if not checkpoint_path:
            raise ValueError("[SwinT] 'checkpoint_path' must be provided.")

        # Load official Hugging Face Swin config offline and set image_size=512
        cfg = SwinConfig.from_pretrained(checkpoint_path, local_files_only=True)
        cfg.image_size = img_size
        cfg.out_features = ["stage1", "stage2", "stage3", "stage4"]

        if pretrained:
            if not os.path.isfile(os.path.join(checkpoint_path, "model.safetensors")):
                raise FileNotFoundError(
                    f"[SwinT] Offline local 'model.safetensors' not found at: {checkpoint_path}"
                )
            self.backbone = SwinBackbone.from_pretrained(
                checkpoint_path,
                config=cfg,
                local_files_only=True,
                ignore_mismatched_sizes=True,
            )
            print(f"[SwinT] Successfully loaded Hugging Face SwinBackbone offline from: {checkpoint_path}")
        else:
            self.backbone = SwinBackbone(cfg)

        # High-resolution 1x and 2x stems matching ConvNeXtV2Pollen
        self.stem_1x = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )

        self.stem_2x = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )

        # Swin-Tiny stage channels: [96, 192, 384, 768]
        self.dec4 = DecoderBlock(in_channels=768, skip_channels=384, out_channels=384)
        self.dec3 = DecoderBlock(in_channels=384, skip_channels=192, out_channels=192)
        self.dec2 = DecoderBlock(in_channels=192, skip_channels=96, out_channels=96)
        self.dec1 = DecoderBlock(in_channels=96, skip_channels=32, out_channels=32)
        self.dec0 = DecoderBlock(in_channels=32, skip_channels=32, out_channels=32)

        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.stem_1x(x)
        s2 = self.stem_2x(s1)

        # SwinBackbone natively returns NCHW feature maps [B, C, H, W]
        feats = self.backbone(x).feature_maps
        c1, c2, c3, c4 = feats[0], feats[1], feats[2], feats[3]

        d4 = self.dec4(c4, c3)
        d3 = self.dec3(d4, c2)
        d2 = self.dec2(d3, c1)
        d1 = self.dec1(d2, s2)
        d0 = self.dec0(d1, s1)

        return self.head(d0)
