import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, SegformerConfig, SegformerModel
from utilities.configs.segformer_config import Config


class SegFormerPollen(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super(SegFormerPollen, self).__init__()

        # Define custom label mappings matching your 3-class segmentation task
        id2label = {i: f"class_{i}" for i in range(num_classes)}
        label2id = {v: k for k, v in id2label.items()}

        if pretrained:
            # 1. Force load the local configuration
            config = SegformerConfig.from_pretrained(Config.SEGFORMER_BACKBONE)

            # 2. Re-assign class definitions explicitly inside the config object
            config.num_labels = num_classes
            config.id2label = id2label
            config.label2id = label2id

            # 3. Instantiate the complete semantic segmentation architecture
            self.model = SegformerForSemanticSegmentation(config)

            # 4. Load only the encoder blocks from the local folder
            base_encoder_config = SegformerConfig.from_pretrained(Config.SEGFORMER_BACKBONE)
            base_encoder_config.num_labels = num_classes
            base_encoder_config.id2label = id2label
            base_encoder_config.label2id = label2id

            # Load the base model weights with matching dimensions to prevent warning flags
            base_encoder = SegformerModel.from_pretrained(
                Config.SEGFORMER_BACKBONE,
                config=base_encoder_config,
                ignore_mismatched_sizes=True
            )

            self.model.segformer = base_encoder

            print("Successfully initialized SegFormer Segmentation model cleanly without label mapping warnings.")
        else:
            # Train model configuration completely from scratch with the correct maps
            config = SegformerConfig.from_pretrained(Config.SEGFORMER_BACKBONE)
            config.num_labels = num_classes
            config.id2label = id2label
            config.label2id = label2id
            self.model = SegformerForSemanticSegmentation(config)

    def forward(self, x, labels=None):
        outputs = self.model(pixel_values=x, labels=labels, return_dict=True)

        # During native PyTorch calls, SegFormer outputs downscaled logits [Batch, Classes, H/4, W/4]
        logits = outputs.logits

        # Programmatically upscale logits back to input image size using bilinear interpolation
        # Using index integers to capture dimensions explicitly
        upscaled_logits = F.interpolate(
            logits,
            size=(x.shape[2], x.shape[3]),
            mode="bilinear",
            align_corners=False
        )

        return upscaled_logits
