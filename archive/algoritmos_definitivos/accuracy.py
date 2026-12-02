# %%
import torch
import numpy as np

def iou_pytorch(y_pred, y_true, num_classes):
    """
    Calculate the Intersection over Union (IoU) for each class.

    Args:
        y_pred (Tensor): Predicted class labels (batch_size, height, width)
        y_true (Tensor): Ground truth class labels (batch_size, height, width)
        num_classes (int): Number of classes

    Returns:
        iou (Tensor): IoU for each class (num_classes)
    """
    y_pred = y_pred.flatten()
    y_true = y_true.flatten()

    iou = torch.zeros(num_classes)
    for cls in range(num_classes):
        pred_cls = (y_pred == cls).float()
        true_cls = (y_true == cls).float()
        intersection = (pred_cls * true_cls).sum()
        union = pred_cls.sum() + true_cls.sum() - intersection
        iou[cls] = intersection / union if union != 0 else 0

    return iou
# %%



