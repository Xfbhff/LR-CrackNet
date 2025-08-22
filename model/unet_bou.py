import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(current_dir)
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from NMA import EMA
from fastvit import Stage
class Spatial(nn.Module):
    def __init__(self, kernel_size=7, padding=3):
        super(Spatial, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
 
    def forward(self, x):
        used_x = x
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return used_x * self.sigmoid(x)

class ATT(nn.Module):
    def __init__(self, in_channels):
        super(ATT, self).__init__()
        self.spatial = Spatial()
 
    def forward(self, x):
        out = self.spatial(x) * x
        return out

class eca_layer(nn.Module):
    """Constructs a ECA module.

    Args:
        channel: Number of channels of the input feature map
        k_size: Adaptive selection of kernel size
    """
    def __init__(self, channel, k_size=3):
        super(eca_layer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False) 
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Two different branches of ECA module
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)

class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        if mid_channels is None:
            mid_channels = out_channels
        super(DoubleConv, self).__init__(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        

class Down(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__(
            nn.MaxPool2d(2, stride=2),
            DoubleConv(in_channels, out_channels)
        )

class Encoder_star(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super(Encoder_star, self).__init__(
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            Block(out_channels),
            eca_layer(in_channels),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),  
        )

class conv_fast(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super(conv_fast, self).__init__()
        if mid_channels is None:
            mid_channels = out_channels
        div_channels = min(in_channels, mid_channels)
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False, groups=div_channels)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False, groups=out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        aux = x
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        
        return (x + aux)/2

class Encoder_for(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super(Encoder_for, self).__init__(
            nn.MaxPool2d(2, stride=2),
            DoubleConv(in_channels,out_channels),
            ATT(out_channels)
        )

class Encoder_fast(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super(Encoder_fast, self).__init__(
            nn.MaxPool2d(2, stride=2),
            conv_fast(in_channels,out_channels)
        )

class Encoder_tran(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super(Encoder_tran, self).__init__(
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),   
            # eca_layer(in_channels,k_size=1),  
            # Spatial(),
            # nn.BatchNorm2d(out_channels),
            # nn.ReLU(inplace=True),
            Stage(dim=out_channels, index=0, layers=[1], mlp_ratio=4., act_layer=nn.GELU, attn_bias=False, drop=0.1, drop_path_rate=0.1)
        )

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True,choice = True):
        super(Up, self).__init__()
        self.ch = in_channels
        self.choice = choice
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels//2, out_channels, in_channels // 2) #hu
        else:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            if choice == True:
                self.conv = nn.Sequential(
                    nn.Conv2d(in_channels//2,out_channels,kernel_size=3,padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                    Stage(dim=out_channels, index=0, layers=[1], mlp_ratio=4., act_layer=nn.GELU, attn_bias=False, drop=0.1, drop_path_rate=0.1)
                )
            else:
                self.conv = conv_fast(in_channels//2,out_channels)
        self.att = eca_layer(self.ch)
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # [N, C, H, W]
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        # padding_left, padding_right, padding_top, padding_bottom
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        # if self.choice == False:
        #     x2 = self.att(x2)
        x = x2+x1#hu
        x = self.conv(x)# + self.aux_conv(x1)
        out_channels = x.size()[1]
        # if out_channels > 32:
        #     x = self.att(x)
        return x


class OutConv(nn.Sequential):
    def __init__(self, in_channels, num_classes):
        super(OutConv, self).__init__(
            nn.Conv2d(in_channels, num_classes, kernel_size=1)
        )

class UNet(nn.Module):
    def __init__(self,
                 in_channels: int = 3,
                 num_classes: int = 4,
                 bilinear: bool = True,
                 base_c: int = 64):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear
        self.aux_in_conv = DoubleConv(1,base_c)
        self.aux_conv = nn.Conv2d(base_c * 2, base_c, kernel_size=1)
        self.in_conv = DoubleConv(in_channels, base_c)
        self.down1 = Encoder_fast(base_c, base_c * 2)
        self.down2 = Encoder_fast(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Encoder_for(base_c * 8, base_c * 16 // factor)
        self.vit = Stage(dim=base_c * 16 // factor, index=0, layers=[1], mlp_ratio=4., act_layer=nn.GELU, attn_bias=False, drop=0.1, drop_path_rate=0.1)
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, False,False)
        self.up4 = Up(base_c * 2, base_c, False,False)
        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x: torch.Tensor, bo: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        x1 = self.in_conv(x)
        if bo is not None:
            bo1 = self.aux_in_conv(bo)
            # 使用torch.cat在通道维度上拼接
            x1 = torch.cat([x1, bo1], dim=1)
            x1 = self.aux_conv(x1)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        # x3_ = F.interpolate(self.down2_(x2), size=(x3.size()[2:]), mode='bilinear', align_corners=True)
        # x3 = x3 + x3_
        x4 = self.down3(x3)
        # x4_ = F.interpolate(self.down3_(x3), size=(x4.size()[2:]), mode='bilinear', align_corners=True)
        # x4 = x4 + x4_
        x5 = self.down4(x4)
        x5 = self.vit(x5)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x6 = x
        x = self.up4(x, x1)
        logits = self.out_conv(x) #原conv
        logits = torch.sigmoid(logits)
        return logits,x6

if __name__ == "__main__":
    model = UNet(3,1,base_c = 32)
    model.eval()
    x = torch.randn([8, 3, 400, 400])
    out = model(x)
    print(out.shape)
    from fps import fps_params_flops
    fps_params_flops(model, (1, 3, 320, 320))