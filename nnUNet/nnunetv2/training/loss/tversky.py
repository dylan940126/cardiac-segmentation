from typing import Callable
import torch
from torch import nn
from nnunetv2.utilities.ddp_allgather import AllGatherGrad

class MemoryEfficientTverskyLoss(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True, alpha: float = 0.3, beta: float = 0.7):
        """
        Tversky Loss implementation based on MemoryEfficientSoftDiceLoss.
        T = (TP + smooth) / (TP + alpha*FP + beta*FN + smooth)
        
        alpha: Weight for False Positives (default 0.3)
        beta: Weight for False Negatives (default 0.7) -> Higher beta emphasizes recall (good for small objects)
        """
        super(MemoryEfficientTverskyLoss, self).__init__()

        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.ddp = ddp
        self.alpha = alpha
        self.beta = beta

    def forward(self, x, y, loss_mask=None):
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        # make everything shape (b, c)
        axes = tuple(range(2, x.ndim))

        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))

            if x.shape == y.shape:
                y_onehot = y
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.bool)
                y_onehot.scatter_(1, y.long(), 1)

            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]

            # sum_gt = TP + FN
            sum_gt = y_onehot.sum(axes) if loss_mask is None else (y_onehot * loss_mask).sum(axes)

        # this one MUST be outside the with torch.no_grad(): context. Otherwise no gradients for you
        if not self.do_bg:
            x = x[:, 1:]

        if loss_mask is None:
            # TP
            intersect = (x * y_onehot).sum(axes)
            # sum_pred = TP + FP
            sum_pred = x.sum(axes)
        else:
            intersect = (x * y_onehot * loss_mask).sum(axes)
            sum_pred = (x * loss_mask).sum(axes)

        if self.ddp and self.batch_dice:
            intersect = AllGatherGrad.apply(intersect).sum(0)
            sum_pred = AllGatherGrad.apply(sum_pred).sum(0)
            sum_gt = AllGatherGrad.apply(sum_gt).sum(0)

        # TP = intersect
        # FP = sum_pred - intersect
        # FN = sum_gt - intersect
        
        tp = intersect
        fp = sum_pred - intersect
        fn = sum_gt - intersect

        nominator = tp + self.smooth
        denominator = tp + self.alpha * fp + self.beta * fn + self.smooth

        tversky = nominator / torch.clip(denominator, 1e-8)

        if self.batch_dice:
            tversky = tversky.mean(0)
        else:
            tversky = tversky.mean(1) # Mean over classes per sample

        return -tversky.mean()
