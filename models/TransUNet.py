import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ResNetBackbone, ResNetConfig, ViTModel, ViTConfig


def _verify_offline_weights(checkpoint_path: str, label: str):
    if not os.path.isdir(checkpoint_path):
        raise FileNotFoundError(f"[TransUNet] {label} directory does not exist: {checkpoint_path}")
    has_weights = any(
        os.path.isfile(os.path.join(checkpoint_path, fname))
        for fname in ("model.safetensors", "pytorch_model.bin")
    )
    if not has_weights:
        raise FileNotFoundError(
            f"[TransUNet] Neither 'model.safetensors' nor 'pytorch_model.bin' found for {label} at: {checkpoint_path}"
        )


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
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class TransUNetHybridBackbone(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        cnn_checkpoint_path: str = None,
        vit_checkpoint_path: str = None,
        img_size: int = 512,
    ):
        super().__init__()

        if not cnn_checkpoint_path or not vit_checkpoint_path:
            raise ValueError("[TransUNet] Both 'cnn_checkpoint_path' and 'vit_checkpoint_path' must be provided.")

        # 1. Load ResNet-18 Backbone (stages 1, 2, 3 -> strides 4, 8, 16; channels 64, 128, 256)
        cnn_cfg = ResNetConfig.from_pretrained(cnn_checkpoint_path, local_files_only=True)
        cnn_cfg.out_features = ["stage1", "stage2", "stage3"]

        if pretrained:
            _verify_offline_weights(cnn_checkpoint_path, "ResNet-18")
            self.cnn = ResNetBackbone.from_pretrained(
                cnn_checkpoint_path,
                config=cnn_cfg,
                local_files_only=True,
                ignore_mismatched_sizes=True,
            )
            print(f"[TransUNet] Loaded offline ResNet-18 backbone from: {cnn_checkpoint_path}")
        else:
            self.cnn = ResNetBackbone(cnn_cfg)

        # 2. Load ViT-Tiny Transformer Bottleneck (hidden_size = 192, 12 layers, 3 heads)
        vit_cfg = ViTConfig.from_pretrained(vit_checkpoint_path, local_files_only=True)

        if pretrained:
            _verify_offline_weights(vit_checkpoint_path, "ViT-Tiny")
            vit_full = ViTModel.from_pretrained(
                vit_checkpoint_path,
                config=vit_cfg,
                local_files_only=True,
                add_pooling_layer=False,
                ignore_mismatched_sizes=True,
            )
            print(f"[TransUNet] Loaded offline ViT-Tiny bottleneck from: {vit_checkpoint_path}")
        else:
            vit_full = ViTModel(vit_cfg, add_pooling_layer=False)

        vit_dim = vit_cfg.hidden_size  # 192 for ViT-Tiny

        # Project ResNet stage3 (256 ch at 1/16 res) -> ViT hidden dim (192 ch)
        self.patch_proj = nn.Conv2d(256, vit_dim, kernel_size=1, bias=True)

        # Interpolate pre-trained 2D positional embeddings (e.g., 14x14 -> 32x32 for 512x512 input)
        orig_pos_embed = vit_full.embeddings.position_embeddings[:, 1:, :]  # drop CLS token: [1, N_orig, D]
        orig_grid = int(math.sqrt(orig_pos_embed.shape[1]))
        target_grid = img_size // 16  # 512 // 16 = 32

        pos_2d = orig_pos_embed.reshape(1, orig_grid, orig_grid, vit_dim).permute(0, 3, 1, 2)
        pos_2d = F.interpolate(pos_2d, size=(target_grid, target_grid), mode="bicubic", align_corners=False)
        self.pos_embed = nn.Parameter(pos_2d.flatten(2).transpose(1, 2))  # [1, target_grid^2, D]

        self.pos_drop = vit_full.embeddings.dropout
        # transformers <5.0 uses vit_full.encoder (ViTEncoder); transformers >=5.0 uses vit_full.layers (ModuleList)
        self.transformer_encoder = getattr(vit_full, "encoder", None)
        self.transformer_layers = getattr(vit_full, "layers", None) if self.transformer_encoder is None else None
        self.transformer_norm = vit_full.layernorm

    def forward(self, x: torch.Tensor):
        feats = self.cnn(x).feature_maps
        c1, c2, c3 = feats[0], feats[1], feats[2]  # [B, 64, H/4, W/4], [B, 128, H/8, W/8], [B, 256, H/16, W/16]

        B, _, H16, W16 = c3.shape
        tokens = self.patch_proj(c3).flatten(2).transpose(1, 2)  # [B, H16*W16, 192]

        # Handle dynamic input sizes if different from init img_size
        if tokens.shape[1] != self.pos_embed.shape[1]:
            orig_g = int(math.sqrt(self.pos_embed.shape[1]))
            pos = self.pos_embed.transpose(1, 2).reshape(1, -1, orig_g, orig_g)
            pos = F.interpolate(pos, size=(H16, W16), mode="bicubic", align_corners=False)
            pos = pos.flatten(2).transpose(1, 2)
        else:
            pos = self.pos_embed

        hidden_states = self.pos_drop(tokens + pos)

        if self.transformer_encoder is not None:
            encoded = self.transformer_encoder(hidden_states).last_hidden_state
        else:
            for layer_module in self.transformer_layers:
                layer_outputs = layer_module(hidden_states)
                hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs
            encoded = hidden_states

        encoded = self.transformer_norm(encoded)

        # Reshape back to 2D spatial grid [B, 192, H/16, W/16]
        c4 = encoded.transpose(1, 2).reshape(B, -1, H16, W16)
        return c1, c2, c3, c4


class TransUNetPollen(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        cnn_checkpoint_path: str = None,
        vit_checkpoint_path: str = None,
        img_size: int = 512,
    ):
        super().__init__()

        self.backbone = TransUNetHybridBackbone(
            pretrained=pretrained,
            cnn_checkpoint_path=cnn_checkpoint_path,
            vit_checkpoint_path=vit_checkpoint_path,
            img_size=img_size,
        )

        # High-resolution 1x and 2x stems matching SwinPollen & ConvNeXtV2Pollen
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

        self.dec4 = DecoderBlock(in_channels=192, skip_channels=256, out_channels=256)
        self.dec3 = DecoderBlock(in_channels=256, skip_channels=128, out_channels=128)
        self.dec2 = DecoderBlock(in_channels=128, skip_channels=64, out_channels=64)
        self.dec1 = DecoderBlock(in_channels=64, skip_channels=32, out_channels=32)
        self.dec0 = DecoderBlock(in_channels=32, skip_channels=32, out_channels=32)

        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.stem_1x(x)
        s2 = self.stem_2x(s1)

        c1, c2, c3, c4 = self.backbone(x)

        d4 = self.dec4(c4, c3)
        d3 = self.dec3(d4, c2)
        d2 = self.dec2(d3, c1)
        d1 = self.dec1(d2, s2)
        d0 = self.dec0(d1, s1)

        return self.head(d0)
