import torch
import torch.nn as nn
import torch.nn.functional as F
from .modules import ConvBatchNormReLU


class RISFusionDecoderStage1(nn.Module):
    def __init__(self, input_dim=256, output_channels=3, leaky=True, skip_channels=512):
        super(RISFusionDecoderStage1, self).__init__()

        self.skip_channels = skip_channels
        
        # 激活函数
        act_layer = nn.LeakyReLU(0.2, inplace=True) if leaky else nn.ReLU(inplace=True)

        # ---------------------------------------------------------------------
        # Helper: 动态 GroupNorm 构建器
        # 显存优化关键：随着通道数减少，自动降低 group 数，防止 InstanceNorm 退化
        # ---------------------------------------------------------------------
        def get_norm(channels):
            # 目标：每组大约 8-16 个通道，保证稳定性
            # 256ch -> 16 groups (16ch/grp)
            # 128ch -> 8 groups (16ch/grp)
            # 64ch  -> 8 groups (8ch/grp)
            # 32ch  -> 4 groups (8ch/grp)
            num_groups = max(4, channels // 16)
            # 确保能整除
            while channels % num_groups != 0:
                num_groups -= 1
            return nn.GroupNorm(num_groups=num_groups, num_channels=channels, eps=1e-3)

        # ---------------------------------------------------------------------
        # Helper: 基础卷积块 (ReplicationPad2d 防边缘伪影)
        # ---------------------------------------------------------------------
        def conv_block(in_c, out_c, kernel_size=3, use_norm=True):
            pad_size = kernel_size // 2
            layers = [
                nn.ReplicationPad2d(pad_size),
                nn.Conv2d(in_c, out_c, kernel_size, stride=1, padding=0, bias=False)
            ]
            if use_norm:
                layers.append(get_norm(out_c))
            layers.append(act_layer)
            return nn.Sequential(*layers)

        # 1. 输入投影 (保持 256)
        self.in_proj = conv_block(input_dim, 256)

        # 2. 跳跃连接投影 (显存优化：投影到 128 甚至更低)
        # Skip通常来自Encoder x2 (512+512=1024ch)，直接降维到 128 以节省计算
        self.skip_proj_x2 = nn.Sequential(
            nn.Conv2d(skip_channels * 2, 128, 1, 1, 0, bias=False),
            get_norm(128),
            act_layer
        )

        # 3. 融合层 (256 + 128 -> 256)
        self.merge_x2 = conv_block(256 + 128, 256)

        # 4. 上采样模块 (金字塔降维：256 -> 128 -> 64)
        # -------------------------------------------------------
        
        # Stage 1: H/4 -> H/2 (256 -> 128)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            conv_block(256, 128), # 降维
            conv_block(128, 128)  # 平滑
        )

        # Stage 2: H/2 -> H (128 -> 64)
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            conv_block(128, 64), # 降维
            conv_block(64, 64)   # 平滑
        )

        # 5. Refinement & Output (64 -> 32 -> 3)
        # -------------------------------------------------------
        self.refine = nn.Sequential(
            # Layer 1: 整理 (64 -> 32)
            nn.ReplicationPad2d(1),
            nn.Conv2d(64, 32, 3, 1, 0, bias=False),
            get_norm(32),
            act_layer,
            
            # Layer 2: 颜色回归 (32 -> 16), **无 Norm**
            # 移除 Norm 以允许高亮区域饱和，解决怪色问题
            nn.ReplicationPad2d(1),
            nn.Conv2d(32, 16, 3, 1, 0, bias=True),
            act_layer,
            
            # Layer 3: 输出 (16 -> 3), 3x3卷积利用空间信息
            nn.ReplicationPad2d(1),
            nn.Conv2d(16, output_channels, 3, 1, 0, bias=True) 
        )
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, fusion_in, target_h, target_w, 
                skip_x3_ir=None, skip_x3_vis=None,
                skip_x2_ir=None, skip_x2_vis=None):
        
        # 1. 软性数值保护
        if torch.isinf(fusion_in).any() or torch.isnan(fusion_in).any():
             fusion_in = torch.nan_to_num(fusion_in, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # 2. 投影
        x = self.in_proj(fusion_in) # [B, 256, H/4, W/4]

        # 3. 融合 Skip Connection (x2)
        if skip_x2_ir is not None and skip_x2_vis is not None:
            skip_x2 = torch.cat([skip_x2_ir, skip_x2_vis], dim=1)
            skip_x2 = self.skip_proj_x2(skip_x2) # [B, 128, H/4, W/4]
            
            if skip_x2.shape[-2:] != x.shape[-2:]:
                skip_x2 = F.interpolate(skip_x2, size=x.shape[-2:], mode='bilinear', align_corners=False)
            
            x = torch.cat([x, skip_x2], dim=1) # [B, 384, ...]
            x = self.merge_x2(x)               # [B, 256, ...]

        # 4. 上采样
        x = self.up1(x) # -> [B, 128, H/2, W/2]
        x = self.up2(x) # -> [B, 64, H, W]
        
        # 5. Refinement
        out = self.refine(x) # -> [B, 3, H, W]
        
        # 6. 输出激活 (Sigmoid)
        out = torch.sigmoid(out)
        
        # 7. 尺寸调整
        if out.shape[-2:] != (target_h, target_w):
            out = F.interpolate(out, size=(target_h, target_w), mode='bilinear', align_corners=False)
            
        return out

class RISFusionDecoderStage2(nn.Module):
    def __init__(self, input_dim=256, output_channels=3, leaky=True, skip_channels=512):
        super(RISFusionDecoderStage2, self).__init__()

        self.skip_channels = skip_channels
        
        # 激活函数
        act_layer = nn.LeakyReLU(0.2, inplace=True) if leaky else nn.ReLU(inplace=True)

        # ---------------------------------------------------------------------
        # Helper: 动态 GroupNorm 构建器
        # 显存优化关键：随着通道数减少，自动降低 group 数，防止 InstanceNorm 退化
        # ---------------------------------------------------------------------
        def get_norm(channels):
            # 目标：每组大约 8-16 个通道，保证稳定性
            # 256ch -> 16 groups (16ch/grp)
            # 128ch -> 8 groups (16ch/grp)
            # 64ch  -> 8 groups (8ch/grp)
            # 32ch  -> 4 groups (8ch/grp)
            num_groups = max(4, channels // 16)
            # 确保能整除
            while channels % num_groups != 0:
                num_groups -= 1
            return nn.GroupNorm(num_groups=num_groups, num_channels=channels, eps=1e-3)

        # ---------------------------------------------------------------------
        # Helper: 基础卷积块 (ReplicationPad2d 防边缘伪影)
        # ---------------------------------------------------------------------
        def conv_block(in_c, out_c, kernel_size=3, use_norm=True):
            pad_size = kernel_size // 2
            layers = [
                nn.ReplicationPad2d(pad_size),
                nn.Conv2d(in_c, out_c, kernel_size, stride=1, padding=0, bias=False)
            ]
            if use_norm:
                layers.append(get_norm(out_c))
            layers.append(act_layer)
            return nn.Sequential(*layers)

        # 1. 双分支输入投影 (保持 256)
        self.in_proj_mask = conv_block(input_dim, 256)
        self.in_proj_nonmask = conv_block(input_dim, 256)
        self.merge_in = conv_block(256 + 256, 256)

        # 2. 跳跃连接投影 (显存优化：投影到 128 甚至更低)
        # Skip通常来自Encoder x2 (512+512=1024ch)，直接降维到 128 以节省计算
        self.skip_proj_x2 = nn.Sequential(
            nn.Conv2d(skip_channels * 2, 128, 1, 1, 0, bias=False),
            get_norm(128),
            act_layer
        )

        # 3. 融合层 (256 + 128 -> 256)
        self.merge_x2 = conv_block(256 + 128, 256)

        # 4. 上采样模块 (金字塔降维：256 -> 128 -> 64)
        # -------------------------------------------------------
        
        # Stage 1: H/4 -> H/2 (256 -> 128)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            conv_block(256, 128), # 降维
            conv_block(128, 128)  # 平滑
        )

        # Stage 2: H/2 -> H (128 -> 64)
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            conv_block(128, 64), # 降维
            conv_block(64, 64)   # 平滑
        )

        # 5. Refinement & Output (64 -> 32 -> 3)
        # -------------------------------------------------------
        self.refine = nn.Sequential(
            # Layer 1: 整理 (64 -> 32)
            nn.ReplicationPad2d(1),
            nn.Conv2d(64, 32, 3, 1, 0, bias=False),
            get_norm(32),
            act_layer,
            
            # Layer 2: 颜色回归 (32 -> 16), **无 Norm**
            # 移除 Norm 以允许高亮区域饱和，解决怪色问题
            nn.ReplicationPad2d(1),
            nn.Conv2d(32, 16, 3, 1, 0, bias=True),
            act_layer,
            
            # Layer 3: 输出 (16 -> 3), 3x3卷积利用空间信息
            nn.ReplicationPad2d(1),
            nn.Conv2d(16, output_channels, 3, 1, 0, bias=True) 
        )
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, fusion_in_mask, fusion_in_nonmask, target_h, target_w, 
                skip_x3_ir=None, skip_x3_vis=None,
                skip_x2_ir=None, skip_x2_vis=None):
        
        # 1. 软性数值保护
        if torch.isinf(fusion_in_mask).any() or torch.isnan(fusion_in_mask).any():
             fusion_in_mask = torch.nan_to_num(fusion_in_mask, nan=0.0, posinf=10.0, neginf=-10.0)
        if torch.isinf(fusion_in_nonmask).any() or torch.isnan(fusion_in_nonmask).any():
             fusion_in_nonmask = torch.nan_to_num(fusion_in_nonmask, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # 2. 投影
        x_mask = self.in_proj_mask(fusion_in_mask)           # [B, 256, H/4, W/4]
        x_nonmask = self.in_proj_nonmask(fusion_in_nonmask)  # [B, 256, H/4, W/4]
        x = torch.cat([x_mask, x_nonmask], dim=1)            # [B, 512, H/4, W/4]
        x = self.merge_in(x)                                 # [B, 256, H/4, W/4]

        # 3. 融合 Skip Connection (x2)
        if skip_x2_ir is not None and skip_x2_vis is not None:
            skip_x2 = torch.cat([skip_x2_ir, skip_x2_vis], dim=1)
            skip_x2 = self.skip_proj_x2(skip_x2) # [B, 128, H/4, W/4]
            
            if skip_x2.shape[-2:] != x.shape[-2:]:
                skip_x2 = F.interpolate(skip_x2, size=x.shape[-2:], mode='bilinear', align_corners=False)
            
            x = torch.cat([x, skip_x2], dim=1) # [B, 384, ...]
            x = self.merge_x2(x)               # [B, 256, ...]

        # 4. 上采样
        x = self.up1(x) # -> [B, 128, H/2, W/2]
        x = self.up2(x) # -> [B, 64, H, W]
        
        # 5. Refinement
        out = self.refine(x) # -> [B, 3, H, W]
        
        # 6. 输出激活 (Sigmoid)
        out = torch.sigmoid(out)
        
        # 7. 尺寸调整
        if out.shape[-2:] != (target_h, target_w):
            out = F.interpolate(out, size=(target_h, target_w), mode='bilinear', align_corners=False)
            
        return out
