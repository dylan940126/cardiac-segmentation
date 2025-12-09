from typing import List, Tuple

import torch
from torch import nn
from .attentions.coordinate_attention import CoordinateAttention2D

def conv3x3(in_ch, out_ch, bias=False):
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=bias)

class RICABlock(nn.Module):
    """
    RICA block (encoder only):
      Main:   Conv3x3-BN-ReLU -> Conv3x3-BN
      Skip:   CA(in) -> (optional) 1x1 Conv + BN  (PJS)  # only if in_ch != out_ch
      Out:    ReLU( main + skip )
    """
    def __init__(self, in_ch: int, out_ch: int, reduction: int = 32, norm='in'):
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch)
        self.bn1   = nn.InstanceNorm2d(out_ch, affine=True) if norm=='in' else nn.GroupNorm(1, out_ch)
        self.relu  = nn.LeakyReLU(inplace=True)
        self.conv2 = conv3x3(out_ch, out_ch)
        self.bn2   = nn.InstanceNorm2d(out_ch, affine=True) if norm=='in' else nn.GroupNorm(1, out_ch)

        # shortcut: CA on input, then projection (if needed) + BN
        self.ca    = CoordinateAttention2D(in_ch, reduction=reduction)
        if in_ch != out_ch:
            self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            self.proj_bn = nn.InstanceNorm2d(out_ch, affine=True) if norm=='in' else nn.GroupNorm(1, out_ch)
        else:
            self.proj, self.proj_bn = None, None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # main branch
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))  # 注意：第二層後不先 ReLU，先做殘差相加再激活

        # shortcut branch: CA -> (optional) 1x1+BN
        shortcut = self.ca(x)
        if self.proj is not None:
            shortcut = self.proj_bn(self.proj(shortcut))

        # add & activate
        out = self.relu(out + shortcut)
        return out


class BasicConvBlock(nn.Module):
    """兩個 3x3-BN-ReLU，用於 decoder"""
    def __init__(self, in_ch, out_ch, norm='in'):
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch)
        self.bn1   = nn.InstanceNorm2d(out_ch, affine=True) if norm=='in' else nn.GroupNorm(1, out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)
        self.bn2   = nn.InstanceNorm2d(out_ch, affine=True) if norm=='in' else nn.GroupNorm(1, out_ch)
        self.relu  = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x

class UpBlock(nn.Module):
    """
    論文 decoder：Upsample -> CA -> Concat(skip) -> BasicConvBlock
    """
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, reduction: int = 32, norm='bn'):
        super().__init__()
        self.up  = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.ca  = CoordinateAttention2D(in_ch, reduction=reduction)  # 對上採樣後特徵做 CA
        self.conv = BasicConvBlock(in_ch + skip_ch, out_ch, norm=norm)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self.ca(x)  # ← 論文：每次上採樣後插 CA

        # pad (處理奇數尺寸)
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y or diff_x:
            x = nn.functional.pad(x, [diff_x // 2, diff_x - diff_x // 2,
                                      diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class Decoder(nn.Module):
    def __init__(self, channels: List[int], num_classes: int, deep_supervision: bool = True,
                 reduction: int = 32, norm='bn'):
        super().__init__()
        # channels: [c0, c1, c2, c3, c4]
        self.deep_supervision = deep_supervision
        self.up3 = UpBlock(channels[4], channels[3], channels[3], reduction, norm)
        self.up2 = UpBlock(channels[3], channels[2], channels[2], reduction, norm)
        self.up1 = UpBlock(channels[2], channels[1], channels[1], reduction, norm)
        self.up0 = UpBlock(channels[1], channels[0], channels[0], reduction, norm)

        self.seg3 = nn.Conv2d(channels[3], num_classes, kernel_size=1)
        self.seg2 = nn.Conv2d(channels[2], num_classes, kernel_size=1)
        self.seg1 = nn.Conv2d(channels[1], num_classes, kernel_size=1)
        self.seg0 = nn.Conv2d(channels[0], num_classes, kernel_size=1)

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        c0, c1, c2, c3, c4 = feats
        d3 = self.up3(c4, c3)
        d2 = self.up2(d3, c2)
        d1 = self.up1(d2, c1)
        d0 = self.up0(d1, c0)
        if self.deep_supervision:
            return [self.seg0(d0), self.seg1(d1), self.seg2(d2), self.seg3(d3)]
        else:
            # 推論/實際驗證時，nnU-Net 的 predictor 期望網路回傳 Tensor
            # 以便做 torch.flip 與 mirror 加權平均；因此在關閉深度監督時直接回傳 Tensor。
            return self.seg0(d0)


class RICAUNet2D(nn.Module):
    """
    Encoder: RICA blocks (CA on shortcut + PJS)
    Decoder: Upsample -> CA -> Concat -> BasicConvBlock, with deep supervision heads
    """
    def __init__(self,
                 input_channels: int,
                 num_classes: int,
                 features: Tuple[int, int, int, int, int] = (32, 64, 128, 256, 512),
                 deep_supervision: bool = True,
                 reduction: int = 32,
                 norm: str = 'bn'):
        super().__init__()
        f0, f1, f2, f3, f4 = features

        # Encoder (RICA only here)
        self.enc0 = RICABlock(input_channels, f0, reduction, norm)
        self.pool0 = nn.MaxPool2d(2)
        self.enc1 = RICABlock(f0, f1, reduction, norm)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = RICABlock(f1, f2, reduction, norm)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = RICABlock(f2, f3, reduction, norm)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = RICABlock(f3, f4, reduction, norm)

        # Decoder (CA modules after upsampling)
        self.decoder = Decoder([f0, f1, f2, f3, f4], num_classes,
                               deep_supervision=deep_supervision,
                               reduction=reduction, norm=norm)

        self.deep_supervision = deep_supervision
        self.apply(self.initialize)

    @staticmethod
    def initialize(m: nn.Module):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        c0 = self.enc0(x)
        c1 = self.enc1(self.pool0(c0))
        c2 = self.enc2(self.pool1(c1))
        c3 = self.enc3(self.pool2(c2))
        c4 = self.enc4(self.pool3(c3))
        return self.decoder([c0, c1, c2, c3, c4])