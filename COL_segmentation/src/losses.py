import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.losses import TverskyLoss, DiceLoss, JaccardLoss

# FOCAL TVERSKY LOSS
class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=1.5, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)

        pred = pred.view(-1)
        target = target.view(-1)

        tp = (pred * target).sum()
        fn = (target * (1 - pred)).sum()
        fp = ((1 - target) * pred).sum()

        tversky = (tp + self.smooth) / (
            tp + self.alpha * fn + self.beta * fp + self.smooth
        )

        return (1 - tversky) ** self.gamma

# DICE LOSS
class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation (logits input)
    """
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)

        pred = pred.view(-1)
        target = target.view(-1)

        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice

# FOCAL TVERSKY + BCE LOSS
class FocalTverskyBCELoss(nn.Module):
    """
    Focal Tversky + BCE (GPU-safe)
    """
    def __init__(self, pos_weight=40.0):
        super().__init__()
        self.primary = FocalTverskyLoss()
        self.pos_weight_value = pos_weight  # store as float ONLY

    def forward(self, pred, target):
        target = target.float()

        pos_weight = torch.tensor(
            [self.pos_weight_value],
            device=pred.device,
            dtype=pred.dtype
        )

        bce = F.binary_cross_entropy_with_logits(
            pred, target, pos_weight=pos_weight
        )

        primary = self.primary(pred, target)

        return 0.7 * primary + 0.3 * bce

# DICE + BCE LOSS
class DiceBCELoss(nn.Module):
    """
    Dice + BCE loss (recommended baseline)
    """
    def __init__(self, pos_weight=40.0):
        super().__init__()
        self.dice = DiceLoss()
        self.pos_weight_value = pos_weight  # float only

    def forward(self, pred, target):
        target = target.float()

        pos_weight = torch.tensor(
            [self.pos_weight_value],
            device=pred.device,
            dtype=pred.dtype
        )

        bce = F.binary_cross_entropy_with_logits(
            pred, target, pos_weight=pos_weight
        )

        dice = self.dice(pred, target)

        return 0.7 * dice + 0.3 * bce
    

# MSE LOSS
mse_loss_fn = nn.MSELoss()

# WEIGHTED MSE LOSS
class WeightedMSELoss(nn.Module):
    def __init__(self, peak_weight=10.0):
        super().__init__()
        self.peak_weight = peak_weight

    def forward(self, pred, gt):
        weight = 1.0 + (self.peak_weight - 1.0) * gt
        return (weight * (pred - gt) ** 2).mean()
    


