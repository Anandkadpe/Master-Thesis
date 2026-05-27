import torch

def calculate_dice(preds, masks, threshold=0.5):
    """Calculate Dice coefficient."""
    preds = (torch.sigmoid(preds) > threshold).float()
    intersection = (preds * masks).sum()
    dice = (2. * intersection) / (preds.sum() + masks.sum() + 1e-8)
    return dice.item()

def calculate_iou(preds, masks, threshold=0.5):
    """Calculate IoU (Intersection over Union)."""
    preds = (torch.sigmoid(preds) > threshold).float()
    intersection = (preds * masks).sum()
    union = preds.sum() + masks.sum() - intersection
    iou = intersection / (union + 1e-8)
    return iou.item()

def calculate_accuracy(preds, masks, threshold=0.5):
    """Calculate pixel-wise accuracy."""
    preds = (torch.sigmoid(preds) > threshold).float()
    correct = (preds == masks).float().sum()
    total = masks.numel()
    return (correct / total).item()

def pixel_error(preds, masks, threshold=0.5):
    """Calculate pixel-wise error rate."""
    preds = (torch.sigmoid(preds) > threshold).float()
    incorrect = (preds != masks).float().sum()
    total = masks.numel()
    return (incorrect / total).item()