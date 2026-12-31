import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5, include_background=False, class_weights=None):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background

        if class_weights is not None:
            if isinstance(class_weights, (list, tuple)):
                self.class_weights = torch.tensor(class_weights)
            elif isinstance(class_weights, torch.Tensor):
                self.class_weights = class_weights
        else:
            self.class_weights = None

    def forward(self, pred, target):
        # pred: (N, C, H, W) logits -> convert to probs
        num_classes = pred.shape[1]
        probs = F.softmax(pred, dim=1)

        # One-hot encode target
        target_one_hot = F.one_hot(target.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()

        start_idx = 0 if self.include_background else 1
        probs = probs[:, start_idx:]
        target_one_hot = target_one_hot[:, start_idx:]

        # Calculate Dice per class
        intersection = (probs * target_one_hot).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + target_one_hot.sum(dim=(0, 2, 3))

        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice_score

        if self.class_weights is not None:
            weights = self.class_weights[start_idx:].to(device=pred.device, dtype=pred.dtype)
            weights = weights / weights.sum()
            return (dice_loss * weights).sum()

        # Return mean dice loss across classes
        return dice_loss.mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean', ignore_index=-100):
        """
        Focal Loss for 3-Class Segmentation.

        Args:
            gamma (float): Focusing parameter. Default 2.0.
            alpha (list or tensor, optional): Class balancing weights for [Bg, Viable, Non-Viable].
                                              If None, no class balancing is applied.
                                              Example: [0.286, 0.886, 1.829]
            reduction (str): 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index

        # Handle Alpha initialization
        if alpha is not None:
            if isinstance(alpha, (list, tuple)):
                assert len(alpha) == 3, "Alpha must have 3 values for [Bg, Viable, Non-Viable]"
                self.alpha = torch.tensor(alpha)
            elif isinstance(alpha, torch.Tensor):
                assert alpha.numel() == 3, "Alpha tensor must have 3 elements"
                self.alpha = alpha
            else:
                raise ValueError("Alpha must be None, list of 3 floats, or Tensor of size 3")
        else:
            self.alpha = None

    def forward(self, pred, target):
        """
        Args:
            pred: Raw logits of shape (N, C, H, W)
            target: Ground-truth class indices of shape (N, H, W)
        """
        target = target.long()

        # 1. Compute standard unweighted CE per pixel: -log(p_t)
        ce_loss = F.cross_entropy(
            pred,
            target,
            reduction='none',
            ignore_index=self.ignore_index
        )

        # 2. Recover p_t = exp(-ce_loss) safely (bounded in)
        pt = torch.exp(-ce_loss)

        # 3. Apply focal modulating factor: (1 - p_t)^gamma
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        # 4. Apply per-class alpha weights cleanly without double-weighting CE
        if self.alpha is not None:
            valid_mask = (target != self.ignore_index)
            safe_target = target.clamp(min=0)
            alpha_t = self.alpha.to(device=pred.device, dtype=pred.dtype)[safe_target]
            focal_loss = torch.where(valid_mask, alpha_t * focal_loss, torch.zeros_like(focal_loss))

        if self.reduction == 'mean':
            if self.ignore_index >= 0:
                valid_count = (target != self.ignore_index).sum().clamp(min=1)
                return focal_loss.sum() / valid_count
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class CrossEntropyLoss(nn.Module):
    def __init__(self, class_weights=None, reduction='mean'):
        """
        Standard Cross Entropy Loss with optional class weights.

        Args:
            class_weights (torch.Tensor, optional): Weights for each class [C,].
                                                    If None, uniform weights are used.
            reduction (str): 'mean' or 'sum'.
        """
        super().__init__()
        self.reduction = reduction
        if class_weights is not None:
            if isinstance(class_weights, (list, tuple)):
                self.class_weights = torch.tensor(class_weights)
            elif isinstance(class_weights, torch.Tensor):
                self.class_weights = class_weights
            else:
                raise ValueError("class_weights must be a list or tensor")
        else:
            self.class_weights = None

    def forward(self, pred, target):
        """
        Args:
            pred: Logits of shape (N, C, H, W) or (N, C)
            target: Ground truth of shape (N, H, W) or (N,) with values in [0, C-1]
        """
        # Ensure target is long
        target = target.long()

        # Move weights to device if provided
        weights = self.class_weights
        if weights is not None:
            weights = weights.to(pred.device).to(pred.dtype)

        # F.cross_entropy handles log_softmax internally and is numerically stable
        loss = F.cross_entropy(
            pred,
            target,
            weight=weights,
            reduction=self.reduction
        )
        return loss


class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-5, class_weights=None, include_background=False):
        """
        Tversky Loss for segmentation.
        L = 1 - Tversky Index

        Tversky Index = TP / (TP + alpha*FP + beta*FN)

        Args:
            alpha (float): Weight for False Positives. Default 0.5 (Dice).
            beta (float): Weight for False Negatives. Default 0.5 (Dice).
                          Set beta > alpha to prioritize Recall (e.g., 0.7).
            smooth (float): Smoothing factor to prevent division by zero.
            class_weights (torch.Tensor, optional): Weights for each class [C,].
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.include_background = include_background

        if class_weights is not None:
            if isinstance(class_weights, (list, tuple)):
                self.class_weights = torch.tensor(class_weights)
            elif isinstance(class_weights, torch.Tensor):
                self.class_weights = class_weights
        else:
            self.class_weights = None

    def forward(self, pred, target):
        num_classes = pred.shape[1]
        probs = F.softmax(pred, dim=1)
        target_one_hot = F.one_hot(target.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()

        start_idx = 0 if self.include_background else 1
        probs = probs[:, start_idx:]
        target_one_hot = target_one_hot[:, start_idx:]

        # Sum over batch AND spatial dimensions (B, H, W) -> shape (C_active,)
        dims = (0, 2, 3)
        tp = (probs * target_one_hot).sum(dim=dims)
        fp = (probs * (1.0 - target_one_hot)).sum(dim=dims)
        fn = ((1.0 - probs) * target_one_hot).sum(dim=dims)

        tversky_index = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        tversky_loss = 1.0 - tversky_index  # (C_active,)

        if self.class_weights is not None:
            weights = self.class_weights[start_idx:].to(device=pred.device, dtype=pred.dtype)
            weights = weights / weights.sum()
            return (tversky_loss * weights).sum()

        return tversky_loss.mean()


class CombinedFocalDiceLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, dice_weight=1.0, focal_weight=5.0):
        super().__init__()
        self.focal_loss = FocalLoss(gamma=gamma, alpha=alpha, reduction='mean')
        self.dice_loss = DiceLoss()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, pred, target):
        l_focal = self.focal_loss(pred, target)
        l_dice = self.dice_loss(pred, target)

        return self.focal_weight * l_focal + self.dice_weight * l_dice


class CombinedCEDiceLoss(nn.Module):
    def __init__(self, ce_weight=1.0, dice_weight=1.0,
                 class_weights=None):
        """
        Combined Loss: CE + Dice

        Args:
            ce_weight: Weight for CE component.
            dice_weight: Weight for Dice component.
            class_weights: Weights for target classes.
        """
        super().__init__()
        self.ce_loss = CrossEntropyLoss(class_weights=class_weights)
        self.dice_loss = DiceLoss()
        self.dice_weight = dice_weight
        self.class_weights = class_weights
        self.ce_weight = ce_weight

    def forward(self, pred, target):
        l_ce = self.ce_loss(pred, target)
        l_dice = self.dice_loss(pred, target)
        return self.ce_weight * l_ce + self.dice_weight * l_dice


class CombinedCETverskyLoss(nn.Module):
    def __init__(self, ce_weight=1.0, tversky_weight=1.0,
                 ce_class_weights=None, tversky_alpha=0.3, tversky_beta=0.7,
                 tversky_class_weights=None):
        """
        Combined Loss: CE + Tversky

        Args:
            ce_weight: Weight for CE component.
            tversky_weight: Weight for Tversky component.
            tversky_alpha: FP weight (default 0.3).
            tversky_beta: FN weight (default 0.7). Higher beta = higher recall focus.
        """
        super().__init__()
        self.ce_loss = CrossEntropyLoss(class_weights=ce_class_weights)
        self.tversky_loss = TverskyLoss(alpha=tversky_alpha, beta=tversky_beta, class_weights=tversky_class_weights)
        self.ce_weight = ce_weight
        self.tversky_weight = tversky_weight

    def forward(self, pred, target):
        l_ce = self.ce_loss(pred, target)
        l_tversky = self.tversky_loss(pred, target)
        return self.ce_weight * l_ce + self.tversky_weight * l_tversky


class CombinedFocalTverskyLoss(nn.Module):
    def __init__(self,
                 focal_gamma=2.0,
                 focal_alpha=None,
                 tversky_alpha=0.3,
                 tversky_beta=0.7,
                 focal_weight=5.0,
                 tversky_weight=1.0,
                 tversky_class_weights=None):
        """
        Combined Focal and Tversky Loss.

        Args:
            focal_gamma: Focusing parameter for Focal Loss.
            focal_alpha: Class balancing for Focal Loss (optional).
            tversky_alpha: Weight for False Positives in Tversky (default 0.3).
            tversky_beta: Weight for False Negatives in Tversky (default 0.7).
                          Higher beta prioritizes Recall (finding all minority cells).
            focal_weight: Scaling factor for Focal component.
            tversky_weight: Scaling factor for Tversky component.
            tversky_class_weights: Optional class weights for Tversky component.
        """
        super().__init__()
        self.focal_loss = FocalLoss(gamma=focal_gamma, alpha=focal_alpha, reduction='mean')
        self.tversky_loss = TverskyLoss(alpha=tversky_alpha, beta=tversky_beta, class_weights=tversky_class_weights)
        self.focal_weight = focal_weight
        self.tversky_weight = tversky_weight

    def forward(self, pred, target):
        l_focal = self.focal_loss(pred, target)
        l_tversky = self.tversky_loss(pred, target)

        return self.focal_weight * l_focal + self.tversky_weight * l_tversky
