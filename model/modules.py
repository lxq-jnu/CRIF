import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBatchNormReLU(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        leaky=False,
        relu=True,
        instance=False,
    ):
        super(ConvBatchNormReLU, self).__init__()
        self.conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False)
        # nn.init.kaiming_normal_(self.conv.weight, mode="fan_out", nonlinearity="leaky_relu" if leaky else "relu")   

        if instance:
            self.bn = nn.InstanceNorm2d(num_features=out_channels)
        else:
            self.bn = nn.BatchNorm2d(
                    num_features=out_channels, eps=1e-5, momentum=0.1, affine=True
                )

        if leaky:
            self.relu = nn.LeakyReLU(0.1)
        elif relu:
            self.relu = nn.ReLU()
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class AdaptiveFusionModuleV2(nn.Module):
    def __init__(self, channels=128, r=4):
        super(AdaptiveFusionModuleV2, self).__init__()
        inter_channels = int(channels // r)

        def _group_norm(num_channels: int, num_groups: int = 32) -> nn.GroupNorm:
            groups = min(int(num_groups), int(num_channels))
            while groups > 1 and (
                (int(num_channels) % int(groups)) != 0 or (int(num_channels) // int(groups)) < 2
            ):
                groups -= 1
            return nn.GroupNorm(int(groups), int(num_channels))

        self.recalibrate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * channels, 2 * inter_channels, kernel_size=1, stride=1, padding=0),
            _group_norm(2 * inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * inter_channels, 2 * channels, kernel_size=1, stride=1, padding=0),
            _group_norm(2 * channels),
            nn.Sigmoid(),
        )

        self.channel_agg = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=1, stride=1, padding=0),
            _group_norm(channels),
            nn.ReLU(inplace=True),
        )

        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            _group_norm(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            _group_norm(channels),
        )

        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            _group_norm(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            _group_norm(channels),
        )

        self.att_fuse = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=1, stride=1, padding=0),
            _group_norm(channels),
            nn.ReLU(inplace=True),
        )

        self.weight_gen = nn.Conv2d(channels, 2 * channels, kernel_size=1, stride=1, padding=0, bias=True)
        nn.init.normal_(self.weight_gen.weight, mean=0.0, std=1e-3)
        if self.weight_gen.bias is not None:
            nn.init.constant_(self.weight_gen.bias, 0.0)
            with torch.no_grad():
                self.weight_gen.bias[:channels].fill_(-0.05)
                self.weight_gen.bias[channels:].fill_(0.05)

    def forward(self, x1, x2):
        _, c, _, _ = x1.shape
        input_cat = torch.cat([x1, x2], dim=1)

        recal_w = self.recalibrate(input_cat)
        recal_input = recal_w * input_cat
        recal_input = recal_input + input_cat
        x1, x2 = torch.split(recal_input, c, dim=1)

        agg_input = self.channel_agg(recal_input)
        local_w = self.local_att(agg_input)
        global_w = self.global_att(agg_input)
        if global_w.shape[-2:] != local_w.shape[-2:]:
            global_w = global_w.expand(-1, -1, local_w.size(-2), local_w.size(-1))
        att = self.att_fuse(torch.cat([local_w, global_w], dim=1))

        logits = self.weight_gen(att)
        logit1, logit2 = torch.split(logits, c, dim=1)
        weights = torch.softmax(torch.stack([logit1, logit2], dim=1), dim=1)
        w1, w2 = weights[:, 0, ...], weights[:, 1, ...]
        xo = w1 * x1 + w2 * x2
        return xo


class DFIM(nn.Module):
    """
    用于融合分支的浅层特征聚合
    处理 x1, x2, x3 三个层级的特征
    
    关键特点：
    1. 对每个层级的IR和VIS特征分别处理
    2. 使用AdaptiveFusionModule进行自适应融合
    3. 多尺度特征拼接
    """
    def __init__(self, channels_list=[512, 512, 512], out_channels=256, leaky=True):
        super(DFIM, self).__init__()
        
        # 对每个层级的IR和VIS特征分别处理
        # 注意：所有层级已经投影到相同维度（do=512）
        self.ir_conv1 = ConvBatchNormReLU(channels_list[0], out_channels//2, 3, 1, 1, 1, leaky=leaky)
        self.ir_conv2 = ConvBatchNormReLU(channels_list[1], out_channels//2, 3, 1, 1, 1, leaky=leaky)
        self.ir_conv3 = ConvBatchNormReLU(channels_list[2], out_channels//2, 3, 1, 1, 1, leaky=leaky)
        
        self.vis_conv1 = ConvBatchNormReLU(channels_list[0], out_channels//2, 3, 1, 1, 1, leaky=leaky)
        self.vis_conv2 = ConvBatchNormReLU(channels_list[1], out_channels//2, 3, 1, 1, 1, leaky=leaky)
        self.vis_conv3 = ConvBatchNormReLU(channels_list[2], out_channels//2, 3, 1, 1, 1, leaky=leaky)

        self.fusion1 = AdaptiveFusionModuleV2(out_channels//2)
        self.fusion2 = AdaptiveFusionModuleV2(out_channels//2)
        self.fusion3 = AdaptiveFusionModuleV2(out_channels//2)
        
        # 多尺度融合
        self.final_fusion = nn.Sequential(
            ConvBatchNormReLU(out_channels//2 * 3, out_channels, 3, 1, 1, 1, leaky=leaky),
            ConvBatchNormReLU(out_channels, out_channels, 3, 1, 1, 1, leaky=leaky)
        )
        

    def forward(self, ir_feats, vis_feats):
        """
        Args:
            ir_feats: list of [x1_ir, x2_ir, x3_ir]
            vis_feats: list of [x1_vis, x2_vis, x3_vis]
        Returns:
            fused: [B, out_channels, H/4, W/4] 聚合后的特征（纯视觉特征融合，不含文本）
        """
        x1_ir, x2_ir, x3_ir = ir_feats
        x1_vis, x2_vis, x3_vis = vis_feats
        
        # 获取目标尺寸（统一到x1的尺寸 H/4）
        h, w = x1_ir.shape[2], x1_ir.shape[3]
        
        # 处理每个层级
        f1_ir = self.ir_conv1(x1_ir)
        f1_vis = self.vis_conv1(x1_vis)
        f1 = self.fusion1(f1_ir, f1_vis)
        
        f2_ir = self.ir_conv2(x2_ir)
        f2_vis = self.vis_conv2(x2_vis)
        # x2和x1同尺寸，无需插值
        f2 = self.fusion2(f2_ir, f2_vis)
        
        f3_ir = self.ir_conv3(x3_ir)
        f3_vis = self.vis_conv3(x3_vis)
        # x3需要上采样到x1的尺寸
        f3_ir = F.interpolate(f3_ir, size=(h, w), mode='bilinear', align_corners=False)
        f3_vis = F.interpolate(f3_vis, size=(h, w), mode='bilinear', align_corners=False)
        f3 = self.fusion3(f3_ir, f3_vis)
        
        # 拼接多尺度特征
        multi_scale = torch.cat([f1, f2, f3], dim=1)
        fused = self.final_fusion(multi_scale)
        
        return fused
