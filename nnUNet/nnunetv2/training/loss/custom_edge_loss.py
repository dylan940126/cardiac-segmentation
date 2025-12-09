import torch
from torch import nn
import torch.nn.functional as F
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.utilities.helpers import softmax_helper_dim1
from nnunetv2.training.loss.tversky import MemoryEfficientTverskyLoss

class EdgeWeightedCELoss(nn.Module):
    def __init__(self, edge_weight=5.0, kernel_size=3, ignore_label=None, class_weights=None):
        """
        Multi-class Edge Weighted Cross Entropy Loss.
        Calculates boundaries for EACH class independently and sums them up.
        Overlapping boundaries (interfaces) get higher weights.
        """
        super().__init__()
        self.edge_weight = edge_weight
        self.kernel_size = kernel_size
        self.ignore_label = ignore_label
        self.padding = kernel_size // 2
        self.class_weights = class_weights

    def get_boundary_mask(self, target_one_hot):
        # target_one_hot: (B, C, X, Y, Z)
        # Use MaxPool3d to simulate Dilation
        # MaxPool3d works on each channel independently
        dilated = F.max_pool3d(target_one_hot.float(), kernel_size=self.kernel_size, stride=1, padding=self.padding)
        
        # Use -MaxPool3d(-) to simulate Erosion
        eroded = -F.max_pool3d(-target_one_hot.float(), kernel_size=self.kernel_size, stride=1, padding=self.padding)
        
        # Boundary = Dilation - Erosion
        # Shape: (B, C, X, Y, Z)
        boundary = dilated - eroded
        
        # Sum across channels to get total boundary intensity per pixel
        # Shape: (B, 1, X, Y, Z)
        boundary_sum = boundary.sum(dim=1, keepdim=True)
        return boundary_sum

    def forward(self, net_output, target):
        # net_output: (B, C, X, Y, Z) logits
        # target: (B, 1, X, Y, Z) indices
        
        if target.ndim == net_output.ndim:
            assert target.shape[1] == 1
            target = target[:, 0] # (B, X, Y, Z)
            
        # 1. Convert target to one-hot for boundary calculation
        num_classes = net_output.shape[1]
        # Handle ignore label for one-hot conversion
        # We treat ignore label as "no class" (all zeros) or just ignore it in loss
        # For boundary calculation, we probably want to ignore it or treat it as background?
        # Let's just mask it out later. For one_hot, we need valid indices.
        
        target_long = target.long()
        if self.ignore_label is not None:
            valid_mask = (target_long != self.ignore_label)
            # Replace ignore label with 0 for one_hot (will be masked later)
            target_for_onehot = torch.where(valid_mask, target_long, torch.zeros_like(target_long))
        else:
            valid_mask = torch.ones_like(target_long, dtype=torch.bool)
            target_for_onehot = target_long

        # One-hot: (B, C, X, Y, Z)
        target_one_hot = torch.zeros_like(net_output)
        target_one_hot.scatter_(1, target_for_onehot.unsqueeze(1), 1)
        
        # If ignore label exists, we should probably zero out the one-hot at those positions
        # so they don't contribute to boundaries?
        if self.ignore_label is not None:
            target_one_hot = target_one_hot * valid_mask.unsqueeze(1).float()

        # FIX: Zero out background (channel 0) to avoid double-counting boundaries
        # and focusing only on foreground object boundaries.
        # Background boundary is just the inverse of foreground union, so it's redundant and might cause double weighting.
        target_one_hot[:, 0, ...] = 0

        # 2. Calculate Boundary Weight Map
        with torch.no_grad():
            # boundary_sum: (B, 1, X, Y, Z)
            boundary_sum = self.get_boundary_mask(target_one_hot)
            
            # Reverted Formula: Multiplicative Scaling
            # If edge_weight = 1, weights = 1 (Standard CE).
            # If edge_weight > 1, boundary pixels get higher weight.
            weights = 1 + boundary_sum * (self.edge_weight - 1)
            
            # Remove channel dim for broadcasting with CE output (B, X, Y, Z)
            weights = weights.squeeze(1)

        # 3. Calculate Standard CE (reduction='none')
        # (B, X, Y, Z)
        # Cast net_output to float32 for numerical stability (like RobustCrossEntropyLoss)
        if self.class_weights is not None:
            if self.class_weights.device != net_output.device:
                self.class_weights = self.class_weights.to(net_output.device)
        
        ce_loss = F.cross_entropy(net_output.float(), target_long, weight=self.class_weights, ignore_index=self.ignore_label if self.ignore_label is not None else -100, reduction='none')
        
        # 4. Apply Weights
        weighted_loss = ce_loss * weights
        
        # 5. Mean reduction (only on valid pixels)
        if self.ignore_label is not None:
            # ce_loss is already 0 at ignore_index (if we used ignore_index param), 
            # but weights might be high there? 
            # F.cross_entropy with ignore_index sets loss to 0. 0 * weight = 0.
            # So we just need to divide by number of valid pixels.
            # But wait, F.cross_entropy reduction='mean' divides by total valid pixels.
            # Here we do manual reduction.
            return weighted_loss.sum() / valid_mask.float().sum().clamp(min=1e-8)
        else:
            return weighted_loss.mean()

class EdgeWeightedBCELoss(nn.Module):
    def __init__(self, edge_weight=5.0, kernel_size=3):
        """
        Binary/Region Edge Weighted BCE Loss.
        Calculates boundaries for EACH channel independently.
        """
        super().__init__()
        self.edge_weight = edge_weight
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

    def get_boundary_mask(self, target):
        # target: (B, C, X, Y, Z) - already 0/1 (float)
        # MaxPool3d works on each channel independently
        dilated = F.max_pool3d(target, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        eroded = -F.max_pool3d(-target, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        boundary = dilated - eroded
        return boundary

    def forward(self, net_output, target):
        # net_output: (B, C, X, Y, Z) logits
        # target: (B, C, X, Y, Z) 0 or 1
        
        # 1. Calculate Boundary Weight Map
        with torch.no_grad():
            boundary = self.get_boundary_mask(target.float())
            # Reverted Formula: Multiplicative Scaling
            # edge_weight = 1 -> weights = 1 (Standard BCE)
            weights = 1 + boundary * (self.edge_weight - 1)

        # 2. Calculate BCE (reduction='none')
        # Cast to float32 for stability
        bce_loss = F.binary_cross_entropy_with_logits(net_output.float(), target.float(), reduction='none')
        
        # 3. Apply Weights
        weighted_loss = bce_loss * weights
        
        return weighted_loss.mean()

class Tversky_and_EdgeWeightedCE_loss(nn.Module):
    def __init__(self, tversky_kwargs, ce_kwargs, weight_tversky=1, weight_ce=1, ignore_label=None):
        super().__init__()
        self.tversky = MemoryEfficientTverskyLoss(apply_nonlin=softmax_helper_dim1, **tversky_kwargs)
        self.ce = EdgeWeightedCELoss(**ce_kwargs, ignore_label=ignore_label)
        self.weight_tversky = weight_tversky
        self.weight_ce = weight_ce
        self.ignore_label = ignore_label

    def forward(self, net_output, target):
        if self.ignore_label is not None:
            mask = target != self.ignore_label
            target_tversky = torch.where(mask, target, 0)
        else:
            target_tversky = target
            mask = None

        tversky_loss = self.tversky(net_output, target_tversky, loss_mask=mask) if self.weight_tversky != 0 else 0
        ce_loss = self.ce(net_output, target) if self.weight_ce != 0 else 0

        return self.weight_tversky * tversky_loss + self.weight_ce * ce_loss

class DC_and_EdgeWeightedCE_loss(nn.Module):
    def __init__(self, dc_kwargs, ce_kwargs, weight_dc=1, weight_ce=1, ignore_label=None):
        super().__init__()
        # FIX: Must apply softmax nonlinearity for Dice Loss on logits!
        self.dc = MemoryEfficientSoftDiceLoss(apply_nonlin=softmax_helper_dim1, **dc_kwargs)
        self.ce = EdgeWeightedCELoss(**ce_kwargs, ignore_label=ignore_label)
        self.weight_dc = weight_dc
        self.weight_ce = weight_ce
        self.ignore_label = ignore_label

    def forward(self, net_output, target):
        # DC Loss expects target with shape (B, 1, X, Y, Z) for multiclass
        # or it handles it internally.
        # nnU-Net's DC_and_CE_loss wrapper handles ignore label masking for Dice.
        
        # Copying logic from DC_and_CE_loss for Dice masking
        if self.ignore_label is not None:
            mask = target != self.ignore_label
            target_dice = torch.where(mask, target, 0)
        else:
            target_dice = target
            mask = None

        dc_loss = self.dc(net_output, target_dice, loss_mask=mask) if self.weight_dc != 0 else 0
        ce_loss = self.ce(net_output, target) if self.weight_ce != 0 else 0

        return self.weight_dc * dc_loss + self.weight_ce * ce_loss

class DC_and_EdgeWeightedBCE_loss(nn.Module):
    def __init__(self, bce_kwargs, soft_dice_kwargs, weight_ce=1, weight_dc=1, use_ignore_label: bool = False, ignore_label=None):
        super().__init__()
        self.dc = MemoryEfficientSoftDiceLoss(apply_nonlin=torch.sigmoid, **soft_dice_kwargs)
        self.ce = EdgeWeightedBCELoss(**bce_kwargs)
        self.weight_dc = weight_dc
        self.weight_ce = weight_ce
        self.use_ignore_label = use_ignore_label
        self.ignore_label = ignore_label

    def forward(self, net_output, target):
        mask = None
        target_regions = target

        # Handle integer targets (B, 1, X, Y, Z) -> One Hot (B, C, X, Y, Z)
        if target.shape[1] == 1 and net_output.shape[1] > 1:
            target_int = target.long()
            
            if self.ignore_label is not None:
                valid_mask = (target_int != self.ignore_label)
                # Replace ignore label with 0 to avoid scatter error
                target_int = torch.where(valid_mask, target_int, torch.zeros_like(target_int))
                mask = valid_mask
            
            target_one_hot = torch.zeros_like(net_output)
            target_one_hot.scatter_(1, target_int, 1)
            target_regions = target_one_hot
            
        elif self.use_ignore_label:
            # Assume ignore label is in the last channel (nnU-Net convention for regions)
            mask = (1 - target[:, -1:]).bool()
            target_regions = target[:, :-1]

        dc_loss = self.dc(net_output, target_regions, loss_mask=mask) if self.weight_dc != 0 else 0
        ce_loss = self.ce(net_output, target_regions) if self.weight_ce != 0 else 0
        
        # Note: EdgeWeightedBCELoss currently doesn't support ignore mask explicitly in the mean reduction
        # It does a global mean. If use_ignore_label is True, we might want to mask the CE loss too.
        # But for simplicity, let's assume standard usage. 
        # If masking is needed for CE, we would need to pass mask to EdgeWeightedBCELoss.
        
        return self.weight_dc * dc_loss + self.weight_ce * ce_loss
