"""Intersection over Union (originally ``accuracy.py``).

IoU = area(prediction AND reference) / area(prediction OR reference), per
class: 0 = no overlap, 1 = perfect match. The "precision" values in the
progress reports are the mean IoU over classes.
"""

import torch


def iou_pytorch(y_pred, y_true, num_classes):
    """Calculate the Intersection over Union (IoU) for each class.

    Args:
        y_pred (Tensor): predicted class labels ``(batch_size, height, width)``
        y_true (Tensor): reference class labels ``(batch_size, height, width)``
        num_classes (int): number of classes

    Returns:
        Tensor of shape ``(num_classes,)`` with the IoU of each class.

    NOTE: a class absent from both prediction and reference gets IoU = 0 and
    still counts in ``iou.mean()``, which lowers the mean when many classes of
    the legend do not appear in the evaluated area.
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
