import torch
from torch import nn


class CoordinateAttention2D(nn.Module):
    """
    Coordinate Attention (2D), aligned with the original CA design:
      - 1D global pooling along W -> (B, C, H, 1) and along H -> (B, C, 1, W)
      - Concatenate along the long axis after permuting to the same layout
      - Shared bottleneck (Conv->BN->Act) once, then split back to H/W branches
      - Produce a_h (B,C,H,1) and a_w (B,C,1,W), then re-weight: out = x * a_h * a_w

    Args:
        in_channels: input channels
        reduction: reduction ratio r (mid_channels = max(8, C // r))
        norm: 'bn' | 'gn'  (small batch時可用gn更穩)
        gn_groups: groups for GroupNorm if norm='gn'
        act: activation module (default LeakyReLU)
    """

    def __init__(self,
                 in_channels: int,
                 reduction: int = 32,
                 norm: str = 'in',
                 gn_groups: int = 1,
                 act: nn.Module = None):
        super().__init__()
        self.in_channels = in_channels
        self.mid_channels = max(8, in_channels // reduction)

        # 共享瓶頸：只做 "一次"
        self.conv1 = nn.Conv2d(in_channels, self.mid_channels, kernel_size=1, bias=True)
        if norm == 'in':
            self.bn1 = nn.InstanceNorm2d(self.mid_channels, affine=True)
        else:
            self.bn1 = nn.GroupNorm(gn_groups, self.mid_channels)
        self.act = act if act is not None else nn.LeakyReLU(inplace=True)

        # 分流後各自還原到 C 通道
        self.conv_h = nn.Conv2d(self.mid_channels, in_channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(self.mid_channels, in_channels, kernel_size=1, bias=True)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        # 1D global pooling
        # 沿寬度聚合 => (B, C, H, 1)
        pool_h = x.mean(dim=3, keepdim=True)
        # 沿高度聚合 => (B, C, 1, W)，為了 concat 到同一維，先把 W 軸轉到 "H 位置"
        pool_w = x.mean(dim=2, keepdim=True)          # (B, C, 1, W)
        pool_w_perm = pool_w.permute(0, 1, 3, 2)      # (B, C, W, 1)

        # concat 在「空間長邊」=> (B, C, H+W, 1)
        y = torch.cat([pool_h, pool_w_perm], dim=2)

        # 共享瓶頸（只做一次）
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)                               # (B, midC, H+W, 1)

        # split 回 H、W 兩段
        y_h, y_w = torch.split(y, [h, w], dim=2)      # y_h:(B,midC,H,1); y_w:(B,midC,W,1)
        y_w = y_w.permute(0, 1, 3, 2)                 # (B, midC, 1, W)

        # 產生注意力圖
        a_h = self.sigmoid(self.conv_h(y_h))          # (B, C, H, 1)
        a_w = self.sigmoid(self.conv_w(y_w))          # (B, C, 1, W)

        # 重新加權
        out = x * a_h * a_w
        return out
