"""Class weights and focal loss (originally ``weights.py`` and ``focalloss.py``)."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils.class_weight import compute_class_weight


def calculate_weights(labels):
    """Balanced class weights from the pixel frequency of each class.

    Land-cover classes are very unbalanced (e.g. cultivated pasture covers far
    more pixels than most crops). ``class_weight="balanced"`` gives each class
    ``n_pixels / (n_classes * n_pixels_of_class)``, so rare classes weigh more
    in the loss. Only classes present in ``labels`` get a weight.

    The "frequency weights" runs used the inverse, ``1 / balanced_weights``
    (weights proportional to frequency).
    """
    labels_flat = np.ravel(labels, order="C")
    classes = np.unique(labels_flat)
    return compute_class_weight(class_weight="balanced", classes=classes, y=labels_flat)


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017) for segmentation with one-hot targets.

    ``FL(p_t) = -alpha_t * (1 - p_t) ** gamma * log(p_t)``

    The ``(1 - p_t) ** gamma`` factor lowers the loss of pixels that are
    already well classified, so training focuses on hard pixels, such as the
    confusion between forest, forest plantation and shrubland. ``gamma = 0``
    gives the ordinary cross-entropy. ``alpha`` holds per-class weights for
    class imbalance.

    Based on the widely used ``FocalLoss`` from clcarwin/focal_loss_pytorch,
    adapted to take one-hot targets of shape ``(N, C, H, W)``.
    """

    def __init__(self, gamma=0, alpha=None, size_average=True):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, (float, int)):
            self.alpha = torch.Tensor([alpha, 1 - alpha])
        if isinstance(alpha, list):
            self.alpha = torch.Tensor(alpha)
        self.size_average = size_average

    def forward(self, input, target):
        """``input``: logits ``(N, C, H, W)``; ``target``: one-hot ``(N, C, H, W)``."""
        # Flatten so every pixel is one row: (N, C, H, W) -> (N*H*W, C)
        if input.dim() > 2:
            input = input.view(input.size(0), input.size(1), -1)  # N,C,H,W => N,C,H*W
            input = input.transpose(1, 2)                          # N,C,H*W => N,H*W,C
            input = input.contiguous().view(-1, input.size(2))     # N,H*W,C => N*H*W,C
        target = target.view(target.size(0), target.size(1), -1)
        target = target.transpose(1, 2)
        logpt = F.log_softmax(input, dim=1)
        target = target.reshape(logpt.shape)
        target = target.argmax(dim=1).unsqueeze(1)  # one-hot -> class index of each pixel

        # log(p_t): log-probability of the true class of each pixel
        logpt = torch.gather(logpt, 1, target.to(torch.int64))
        logpt = logpt.view(-1)
        pt = torch.exp(logpt)

        if self.alpha is not None:
            if self.alpha.type() != input.data.type():
                self.alpha = self.alpha.type_as(input.data)
            at = self.alpha.gather(0, target.data.view(-1))  # weight of the true class of each pixel
            logpt = logpt * at

        loss = -1 * (1 - pt) ** self.gamma * logpt
        if self.size_average:
            return loss.mean()
        return loss.sum()
