import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ConvNextV2Backbone, ConvNextV2Config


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


class ConvNeXtV2Pollen(nn.Module):
    def __init__(self, num_classes=3, pretrained=True, checkpoint_path=None):
        super().__init__()

        if not checkpoint_path:
            raise ValueError("[ConvNeXtV2] 'checkpoint_path' must be provided.")

            # Load config first and ensure hidden_sizes is a list (fixes transformers tuple+list bug)
        cfg = ConvNextV2Config.from_pretrained(checkpoint_path, local_files_only=True)
        cfg.hidden_sizes = list(cfg.hidden_sizes)
        cfg.out_features = ["stage1", "stage2", "stage3", "stage4"]

        if pretrained:
            if not os.path.isfile(os.path.join(checkpoint_path, "model.safetensors")):
                raise FileNotFoundError(
                    f"[ConvNeXtV2] Offline local 'model.safetensors' not found at: {checkpoint_path}"
                )
            # Loads Hugging Face facebook/convnextv2_atto natively & offline with 100% key match
            self.backbone = ConvNextV2Backbone.from_pretrained(
                checkpoint_path,
                config=cfg,
                local_files_only=True,
            )
            print(f"[ConvNeXtV2] Successfully loaded Hugging Face ConvNeXtV2 backbone offline from: {checkpoint_path}")
        else:
            self.backbone = ConvNextV2Backbone(cfg)

        c1, c2, c3, c4 = self.backbone.channels  # [40, 80, 160, 320] for convnextv2_atto

        # High-resolution skips to recover 1x (512x512) and 1/2x (256x256) pollen boundaries
        self.stem_1x = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.GELU(),
        )
        self.stem_2x = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )

        # U-Net skip-connection decoder: 16 -> 32 -> 64 -> 128 -> 256 -> 512
        self.dec4 = DecoderBlock(c4, c3, 256)   # 16x16 -> 32x32
        self.dec3 = DecoderBlock(256, c2, 128)  # 32x32 -> 64x64
        self.dec2 = DecoderBlock(128, c1, 64)   # 64x64 -> 128x128
        self.dec1 = DecoderBlock(64, 48, 48)    # 128x128 -> 256x256
        self.dec0 = DecoderBlock(48, 24, 32)    # 256x256 -> 512x512

        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        s0 = self.stem_1x(x)        # [B, 24, 512, 512]
        s1 = self.stem_2x(s0)       # [B, 48, 256, 256]

        f1, f2, f3, f4 = self.backbone(x).feature_maps  # strides 4, 8, 16, 32

        d4 = self.dec4(f4, f3)
        d3 = self.dec3(d4, f2)
        d2 = self.dec2(d3, f1)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)

        return self.head(d0)
