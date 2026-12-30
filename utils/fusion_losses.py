"""
融合损失函数
包含：Intensity Loss, Structural Similarity Loss, Maximum Gradient Loss, Color Consistency Loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel=1):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def ssim(img1, img2, window_size=24, window=None, size_average=True, val_range=None):
    """计算SSIM（在FP32中执行，避免AMP下的dtype不匹配）"""
    # 强制使用FP32计算，避免Half/Float混合导致的错误
    img1 = img1.float()
    img2 = img2.float()

    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255
        else:
            max_val = 1

        if torch.min(img1) < -0.5:
            min_val = -1
        else:
            min_val = 0
        L = max_val - min_val
    else:
        L = val_range

    padd = 0
    (_, channel, height, width) = img1.size()

    # 确保window与img1的dtype/device一致（无论是否外部传入）
    if window is None:
        real_size = min(window_size, height, width)
        window = create_window(real_size, channel=channel)
    window = window.to(img1.device).to(img1.dtype)

    mu1 = F.conv2d(img1, window, padding=padd, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padd, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=padd, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padd, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padd, groups=channel) - mu1_mu2

    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2
    
    # 添加更大的epsilon防止除零
    eps = 1e-8

    v1 = 2.0 * sigma12 + C2
    v2 = sigma1_sq + sigma2_sq + C2 + eps
    cs = torch.mean(v1 / v2)  # contrast sensitivity

    ssim_map = ((2 * mu1_mu2 + C1) * v1) / ((mu1_sq + mu2_sq + C1) * v2 + eps)

    if size_average:
        ret = ssim_map.mean()
    else:
        ret = ssim_map.mean(1).mean(1).mean(1)

    return 1 - ret


class L_SSIM(torch.nn.Module):
    """SSIM损失"""
    def __init__(self, window_size=11, size_average=True, val_range=None):
        super(L_SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.val_range = val_range

        # Assume 1 channel for SSIM
        self.channel = 1
        self.window = create_window(window_size)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()
        (_, channel_2, _, _) = img2.size()

        if channel != channel_2 and channel == 1:
            img1 = torch.concat([img1, img1, img1], dim=1)
            channel = 3

        if channel == self.channel and self.window.dtype == img1.dtype:
            window = self.window.to(img1.device)
        else:
            window = create_window(self.window_size, channel).to(img1.device).to(img1.dtype)
            self.window = window
            self.channel = channel

        return ssim(img1, img2, window=window, window_size=self.window_size, size_average=self.size_average)


class L_Intensity(nn.Module):
    """强度损失 - 最大值融合原则"""
    def __init__(self):
        super(L_Intensity, self).__init__()

    def forward(self, image_visible, image_infrared, image_fused):
        # 强制转换为float32，避免AMP混合精度问题
        image_visible = image_visible.float()
        image_infrared = image_infrared.float()
        image_fused = image_fused.float()
        
        # MSIF_NET验证过的正确实现：RGB空间融合约束
        # 转换为灰度（用于创建mask）
        gray_visible = torch.mean(image_visible, dim=1, keepdim=True)
        gray_infrared = torch.mean(image_infrared, dim=1, keepdim=True)

        # 创建mask：IR强度高的区域取IR，否则取可见光
        mask = (gray_infrared > gray_visible).float()

        # 期望的融合结果（MSIF_NET方式：RGB空间直接融合）
        fused_image = mask * image_infrared + (1 - mask) * image_visible
        Loss_intensity = F.l1_loss(fused_image, image_fused)
        return Loss_intensity


class L_Grad_position(nn.Module):
    """最大梯度损失 - 保留最强边缘"""
    def __init__(self):
        super(L_Grad_position, self).__init__()
        # Sobel算子 - 不指定设备，让它跟随输入
        self.sobel_x = nn.Parameter(torch.FloatTensor([[-1, 0, 1],
                                                       [-2, 0, 2],
                                                       [-1, 0, 1]]).view(1, 1, 3, 3), requires_grad=False)
        self.sobel_y = nn.Parameter(torch.FloatTensor([[-1, -2, -1],
                                                       [0, 0, 0],
                                                       [1, 2, 1]]).view(1, 1, 3, 3), requires_grad=False)
        self.padding = (1, 1, 1, 1)

    def forward(self, image_A, image_B, image_fuse):
        # 强制转换为float32，避免AMP混合精度问题
        image_A = image_A.float()
        image_B = image_B.float()
        image_fuse = image_fuse.float()
        
        # 计算梯度
        gradient_A_x, gradient_A_y = self.gradient(image_A)
        gradient_B_x, gradient_B_y = self.gradient(image_B)
        gradient_fuse_x, gradient_fuse_y = self.gradient(image_fuse)
        
        # 融合图的梯度应该保持源图像的最大梯度
        loss = F.l1_loss(gradient_fuse_x, torch.max(gradient_A_x, gradient_B_x)) + \
               F.l1_loss(gradient_fuse_y, torch.max(gradient_A_y, gradient_B_y))
        return loss

    def gradient(self, image):
        """计算图像梯度"""
        image = F.pad(image, self.padding, mode='replicate')
        # 让Sobel算子跟随输入的数据类型和设备
        sobel_x = self.sobel_x.to(image.dtype).to(image.device)
        sobel_y = self.sobel_y.to(image.dtype).to(image.device)

        channels = image.shape[1]
        if channels > 1:
            # 针对每个通道单独计算梯度，保持RGB等多通道输入兼容
            sobel_x = sobel_x.repeat(channels, 1, 1, 1)
            sobel_y = sobel_y.repeat(channels, 1, 1, 1)
            gradient_x = F.conv2d(image, sobel_x, padding=0, groups=channels)
            gradient_y = F.conv2d(image, sobel_y, padding=0, groups=channels)
        else:
            gradient_x = F.conv2d(image, sobel_x, padding=0)
            gradient_y = F.conv2d(image, sobel_y, padding=0)
        return torch.abs(gradient_x), torch.abs(gradient_y)


class L_color(nn.Module):
    """颜色一致性损失 - 保持可见光图像的颜色信息"""
    def __init__(self):
        super(L_color, self).__init__()

    def forward(self, image_visible, image_fused):
        # 强制转换为float32，避免AMP混合精度问题
        image_visible = image_visible.float()
        image_fused = image_fused.float()
        
        # RGB转YCbCr
        ycbcr_visible = self.rgb_to_ycbcr(image_visible)
        ycbcr_fused = self.rgb_to_ycbcr(image_fused)

        # 提取Cb和Cr通道
        cb_visible = ycbcr_visible[:, 1, :, :]
        cr_visible = ycbcr_visible[:, 2, :, :]
        cb_fused = ycbcr_fused[:, 1, :, :]
        cr_fused = ycbcr_fused[:, 2, :, :]

        # 颜色通道应该保持一致
        loss_cb = F.l1_loss(cb_visible, cb_fused)
        loss_cr = F.l1_loss(cr_visible, cr_fused)

        loss_color = loss_cb + loss_cr
        return loss_color

    def rgb_to_ycbcr(self, image):
        r = image[:, 0, :, :]
        g = image[:, 1, :, :]
        b = image[:, 2, :, :]

        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b

        ycbcr_image = torch.stack((y, cb, cr), dim=1)
        return ycbcr_image


class GlobalFusionLoss(nn.Module):
    """整体融合损失 - 用于Stage 1
    
    包含：
    - 强度损失（max融合原则）
    - 梯度损失（保留最强边缘）
    - SSIM损失（结构相似性）
    - 颜色损失（YCbCr一致性）
    """
    def __init__(self):
        super(GlobalFusionLoss, self).__init__()
        self.loss_intensity = L_Intensity()
        self.loss_grad = L_Grad_position()
        self.loss_ssim = L_SSIM(window_size=11)  # 适中的窗口大小
        self.loss_color = L_color()

    def rgb2gray(self, image):
        """RGB转灰度"""
        b, c, h, w = image.size()
        if c == 1:
            return image
        image_gray = 0.299 * image[:, 0, :, :] + 0.587 * image[:, 1, :, :] + 0.114 * image[:, 2, :, :]
        image_gray = image_gray.unsqueeze(dim=1)
        return image_gray

    def forward(self, image_visible, image_infrared, image_fused, seg_mask=None):
        """
        计算整体融合损失
        
        Args:
            image_visible: [B, 3, H, W] RGB可见光图像，范围[0,1]
            image_infrared: [B, 3, H, W] RGB红外图像，范围[0,1]
            image_fused: [B, 3, H, W] 融合图像，范围[0,1]         
        Returns:
            total_loss: 总损失
            loss_dict: 各项损失字典
        """
            # Validate input values.
        if torch.isnan(image_visible).any() or torch.isnan(image_infrared).any() or torch.isnan(image_fused).any():
            print("[ERROR] NaN detected in fusion loss inputs!")
            print(f"  visible: min={image_visible.min():.4f}, max={image_visible.max():.4f}, nan={torch.isnan(image_visible).sum()}")
            print(f"  infrared: min={image_infrared.min():.4f}, max={image_infrared.max():.4f}, nan={torch.isnan(image_infrared).sum()}")
            print(f"  fused: min={image_fused.min():.4f}, max={image_fused.max():.4f}, nan={torch.isnan(image_fused).sum()}")
            # 返回一个有意义的损失而不是继续计算
            return torch.tensor(10.0, device=image_fused.device, requires_grad=True), {}
        
        # 输入数值检查和Clamp
        image_visible = torch.clamp(image_visible, 0.0, 1.0)
        image_infrared = torch.clamp(image_infrared, 0.0, 1.0)
        image_fused = torch.clamp(image_fused, 0.0, 1.0)
        
        # 转换为灰度图用于某些损失
        image_visible_gray = self.rgb2gray(image_visible)
        image_infrared_gray = self.rgb2gray(image_infrared)
        image_fused_gray = self.rgb2gray(image_fused)
        
        # 1. 强度损失（最大值融合 + 亮度保持）
        loss_int = self.loss_intensity(image_visible, image_infrared, image_fused)
        
        # 2. 梯度损失（保留最强边缘）
        loss_gradient = self.loss_grad(image_visible, image_infrared, image_fused)
        
        # 3. SSIM损失（结构相似性）
        loss_ssim_vis = self.loss_ssim(image_fused, image_visible)
        loss_ssim_ir = self.loss_ssim(image_fused_gray, image_infrared_gray)
        loss_struct = 1.0 * loss_ssim_vis + 1.0 * loss_ssim_ir
        
        # 4. 颜色损失（YCbCr一致性）
        loss_col = self.loss_color(image_visible, image_fused)
        
        total_loss = 5.0 * loss_int + 15.0 * loss_gradient + 1.0 * loss_struct + 15.0 * loss_col
        
        # NaN/Inf检查 - 只在真正出现问题时替换
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"[ERROR] NaN/Inf in global fusion loss!")
            print(f"  intensity: {loss_int.item()}, gradient: {loss_gradient.item()}")
            print(f"  ssim: {loss_struct.item()}, color: {loss_col.item()}")
            # 返回一个有意义的损失而不是接近0
            total_loss = torch.tensor(1.0, device=image_fused.device, requires_grad=True)
        
        loss_dict = {
            'intensity': loss_int,
            'gradient': loss_gradient,
            'ssim': loss_struct,
            'color': loss_col,
            'total': total_loss
        }
        
        return total_loss, loss_dict

class RegionalWeightedFusionLoss(nn.Module):

    def __init__(self):
        super(RegionalWeightedFusionLoss, self).__init__()
        
        # Sobel算子用于梯度计算
        self.sobel_x = nn.Parameter(torch.FloatTensor([[-1, 0, 1],
                                                       [-2, 0, 2],
                                                       [-1, 0, 1]]).view(1, 1, 3, 3), requires_grad=False)
        self.sobel_y = nn.Parameter(torch.FloatTensor([[-1, -2, -1],
                                                       [0, 0, 0],
                                                       [1, 2, 1]]).view(1, 1, 3, 3), requires_grad=False)
        
        # 全局融合质量损失组件（完整的RIS-Fuse风格）
        self.loss_func_intensity = L_Intensity()  # 强度max融合
        self.loss_func_gradient = L_Grad_position()  # 梯度max融合
        self.loss_func_ssim = L_SSIM(window_size=11)  # 结构相似性
        self.loss_func_color = L_color()  # 颜色一致性
    
    def forward(self, image_visible, image_infrared, image_fused, seg_mask=None):
        image_visible = image_visible.float()
        image_infrared = image_infrared.float()
        image_fused = image_fused.float()
        if seg_mask is not None:
            seg_mask = seg_mask.float()

        B, C, H, W = image_fused.shape
        device = image_fused.device
        eps = 1e-8

        image_visible = torch.clamp(image_visible, 0.0, 1.0)
        image_infrared = torch.clamp(image_infrared, 0.0, 1.0)
        image_fused = torch.clamp(image_fused, 0.0, 1.0)

        if seg_mask is None:
            seg_mask = torch.zeros(B, 1, H, W, device=device)

        if seg_mask.dim() == 4 and seg_mask.shape[1] != 1:
            seg_mask = seg_mask.mean(dim=1, keepdim=True)
        elif seg_mask.dim() == 3:
            seg_mask = seg_mask.unsqueeze(1)

        if seg_mask.shape[-2:] != (H, W):
            seg_mask = F.interpolate(seg_mask, size=(H, W), mode='bilinear', align_corners=False)

        roi_mask = seg_mask
        bg_mask = 1.0 - roi_mask

        def mask_image(image, mask):
            if mask.shape[1] == 1 and image.shape[1] != 1:
                mask = mask.expand(-1, image.shape[1], -1, -1)
            return image * mask

        roi_ratio = roi_mask.mean().clamp_min(eps)
        bg_ratio = bg_mask.mean().clamp_min(eps)

        if roi_ratio <= eps:
            loss_roi_ir_intensity = torch.zeros((), device=device)
            loss_roi_gradient = torch.zeros((), device=device)
        else:
            fused_roi = mask_image(image_fused, roi_mask)
            ir_roi = mask_image(image_infrared, roi_mask)
            visible_roi = mask_image(image_visible, roi_mask)
            loss_roi_ir_intensity = self.loss_func_intensity(ir_roi, ir_roi, fused_roi)
            loss_roi_gradient = self.loss_func_gradient(visible_roi, ir_roi, fused_roi)

        if roi_ratio <= eps:
            loss_roi_ssim_ir = torch.zeros((), device=device)
        else:
            loss_roi_ssim_ir = self.loss_func_ssim(fused_roi, ir_roi)

        if bg_ratio <= eps:
            loss_intensity_bg = torch.zeros((), device=device)
            loss_gradient_bg = torch.zeros((), device=device)
            loss_ssim_bg = torch.zeros((), device=device)
            loss_color_bg = torch.zeros((), device=device)
            bg_loss = torch.zeros((), device=device)
        else:
            vis_bg = mask_image(image_visible, bg_mask)
            ir_bg = mask_image(image_infrared, bg_mask)
            fused_bg = mask_image(image_fused, bg_mask)

            loss_intensity_bg = self.loss_func_intensity(vis_bg, ir_bg, fused_bg)
            loss_gradient_bg = self.loss_func_gradient(vis_bg, ir_bg, fused_bg)
            loss_ssim_bg = self.loss_func_ssim(fused_bg, vis_bg) + self.loss_func_ssim(fused_bg, ir_bg)
            loss_color_bg = self.loss_func_color(vis_bg, fused_bg)
            bg_loss = 1.0 * loss_intensity_bg + 5.0 * loss_gradient_bg + 1.0 * loss_ssim_bg + 15.0 * loss_color_bg

        roi_loss = 5.0 * loss_roi_ir_intensity + 10.0 * loss_roi_gradient + 1.0 * loss_roi_ssim_ir
        roi_w = 100.0
        total_loss = bg_loss + roi_w * roi_loss

        if torch.isnan(total_loss) or torch.isinf(total_loss):
            total_loss = torch.tensor(0.01, device=device, requires_grad=True)

        loss_dict = {
            'roi_ir_intensity': loss_roi_ir_intensity,
            'roi_gradient': loss_roi_gradient,
            'roi_ssim_ir': loss_roi_ssim_ir,
            'bg_intensity': loss_intensity_bg,
            'bg_gradient': loss_gradient_bg,
            'bg_ssim': loss_ssim_bg,
            'bg_color': loss_color_bg,
            'bg_total': bg_loss,
            'roi_total': roi_loss,
            'total': total_loss
        }

        return total_loss, loss_dict
    
    def compute_gradient(self, image):
        """计算图像的梯度，支持单通道和多通道输入"""
        padding = (1, 1, 1, 1)
        image_padded = F.pad(image, padding, mode='replicate')
        
        # 确保Sobel算子与输入图像的dtype和device匹配（支持AMP混合精度）
        sobel_x = self.sobel_x.to(dtype=image.dtype, device=image.device)
        sobel_y = self.sobel_y.to(dtype=image.dtype, device=image.device)
        
        # 获取通道数
        num_channels = image.shape[1]
        
        # 根据通道数调整卷积
        if num_channels == 1:
            # 单通道（灰度图）
            gradient_x = F.conv2d(image_padded, sobel_x, padding=0)
            gradient_y = F.conv2d(image_padded, sobel_y, padding=0)
        else:
            # 多通道（RGB图）
            gradient_x = F.conv2d(image_padded, sobel_x.repeat(num_channels, 1, 1, 1), 
                                 padding=0, groups=num_channels)
            gradient_y = F.conv2d(image_padded, sobel_y.repeat(num_channels, 1, 1, 1), 
                                 padding=0, groups=num_channels)
        
        return torch.abs(gradient_x), torch.abs(gradient_y)
    
    def rgb_to_ycbcr(self, image):
        """将RGB图像转换到YCbCr色彩空间"""
        r = image[:, 0, :, :]
        g = image[:, 1, :, :]
        b = image[:, 2, :, :]
        
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        
        return torch.stack((y, cb, cr), dim=1)


class RegionalVISFusionLoss(nn.Module):
    def __init__(self):
        super(RegionalVISFusionLoss, self).__init__()
        
        # Sobel算子用于梯度计算
        self.sobel_x = nn.Parameter(torch.FloatTensor([[-1, 0, 1],
                                                       [-2, 0, 2],
                                                       [-1, 0, 1]]).view(1, 1, 3, 3), requires_grad=False)
        self.sobel_y = nn.Parameter(torch.FloatTensor([[-1, -2, -1],
                                                       [0, 0, 0],
                                                       [1, 2, 1]]).view(1, 1, 3, 3), requires_grad=False)
        
        self.loss_func_intensity = L_Intensity()  # 强度max融合
        self.loss_func_gradient = L_Grad_position()  # 梯度max融合
        self.loss_func_ssim = L_SSIM(window_size=11)  # 结构相似性
        self.loss_func_color = L_color()  # 颜色一致性
    
    def forward(self, image_visible, image_infrared, image_fused, seg_mask=None):

        image_visible = image_visible.float()
        image_infrared = image_infrared.float()
        image_fused = image_fused.float()
        if seg_mask is not None:
            seg_mask = seg_mask.float()

        B, C, H, W = image_fused.shape
        device = image_fused.device
        eps = 1e-8

        image_visible = torch.clamp(image_visible, 0.0, 1.0)
        image_infrared = torch.clamp(image_infrared, 0.0, 1.0)
        image_fused = torch.clamp(image_fused, 0.0, 1.0)

        if seg_mask is None:
            seg_mask = torch.zeros(B, 1, H, W, device=device)

        if seg_mask.dim() == 4 and seg_mask.shape[1] != 1:
            seg_mask = seg_mask.mean(dim=1, keepdim=True)
        elif seg_mask.dim() == 3:
            seg_mask = seg_mask.unsqueeze(1)

        if seg_mask.shape[-2:] != (H, W):
            seg_mask = F.interpolate(seg_mask, size=(H, W), mode='bilinear', align_corners=False)

        roi_mask = seg_mask
        bg_mask = 1.0 - roi_mask

        def mask_image(image, mask):
            if mask.shape[1] == 1 and image.shape[1] != 1:
                mask = mask.expand(-1, image.shape[1], -1, -1)
            return image * mask

        roi_ratio = roi_mask.mean().clamp_min(eps)
        bg_ratio = bg_mask.mean().clamp_min(eps)

        if roi_ratio <= eps:
            loss_roi_vis_intensity = torch.zeros((), device=device)
            loss_roi_color = torch.zeros((), device=device)
            loss_roi_gradient = torch.zeros((), device=device)
            loss_roi_ssim_vis = torch.zeros((), device=device)
        else:
            fused_roi = mask_image(image_fused, roi_mask)
            ir_roi = mask_image(image_infrared, roi_mask)
            visible_roi = mask_image(image_visible, roi_mask)
            loss_roi_vis_intensity = self.loss_func_intensity(visible_roi, visible_roi, fused_roi)
            loss_roi_color = self.loss_func_color(visible_roi, fused_roi)
            loss_roi_gradient = self.loss_func_gradient(visible_roi, ir_roi, fused_roi)
            loss_roi_ssim_vis = self.loss_func_ssim(fused_roi, visible_roi)

        if bg_ratio <= eps:
            loss_intensity_bg = torch.zeros((), device=device)
            loss_gradient_bg = torch.zeros((), device=device)
            loss_ssim_bg = torch.zeros((), device=device)
            loss_color_bg = torch.zeros((), device=device)
            bg_loss = torch.zeros((), device=device)
        else:
            vis_bg = mask_image(image_visible, bg_mask)
            ir_bg = mask_image(image_infrared, bg_mask)
            fused_bg = mask_image(image_fused, bg_mask)

            loss_intensity_bg = self.loss_func_intensity(vis_bg, ir_bg, fused_bg)
            loss_gradient_bg = self.loss_func_gradient(vis_bg, ir_bg, fused_bg)
            loss_ssim_bg = self.loss_func_ssim(fused_bg, ir_bg) + self.loss_func_ssim(fused_bg, vis_bg)
            loss_color_bg = self.loss_func_color(vis_bg, fused_bg)
            bg_loss = 1.0 * loss_intensity_bg + 5.0 * loss_gradient_bg + 1.0 * loss_ssim_bg + 15.0 * loss_color_bg

        roi_loss = 5.0 * loss_roi_vis_intensity + 15.0 * loss_roi_color + 10.0 * loss_roi_gradient + 1.0 * loss_roi_ssim_vis
        roi_w = 100.0
        total_loss = bg_loss + roi_w * roi_loss

        if torch.isnan(total_loss) or torch.isinf(total_loss):
            total_loss = torch.tensor(0.01, device=device, requires_grad=True)

        loss_dict = {
            'roi_vis_intensity': loss_roi_vis_intensity,
            'roi_color': loss_roi_color,
            'roi_gradient': loss_roi_gradient,
            'bg_intensity': loss_intensity_bg,
            'bg_gradient': loss_gradient_bg,
            'bg_ssim': loss_ssim_bg,
            'bg_color': loss_color_bg,
            'bg_total': bg_loss,
            'roi_total': roi_loss,
            'total': total_loss
        }

        return total_loss, loss_dict
    
    def compute_gradient(self, image):
        """计算图像的梯度，支持单通道和多通道输入"""
        padding = (1, 1, 1, 1)
        image_padded = F.pad(image, padding, mode='replicate')
        
        # 确保Sobel算子与输入图像的dtype和device匹配（支持AMP混合精度）
        sobel_x = self.sobel_x.to(dtype=image.dtype, device=image.device)
        sobel_y = self.sobel_y.to(dtype=image.dtype, device=image.device)
        
        # 获取通道数
        num_channels = image.shape[1]
        
        # 根据通道数调整卷积
        if num_channels == 1:
            # 单通道（灰度图）
            gradient_x = F.conv2d(image_padded, sobel_x, padding=0)
            gradient_y = F.conv2d(image_padded, sobel_y, padding=0)
        else:
            # 多通道（RGB图）
            gradient_x = F.conv2d(image_padded, sobel_x.repeat(num_channels, 1, 1, 1), 
                                 padding=0, groups=num_channels)
            gradient_y = F.conv2d(image_padded, sobel_y.repeat(num_channels, 1, 1, 1), 
                                 padding=0, groups=num_channels)
        
        return torch.abs(gradient_x), torch.abs(gradient_y)
    
    def rgb_to_ycbcr(self, image):
        """将RGB图像转换到YCbCr色彩空间"""
        r = image[:, 0, :, :]
        g = image[:, 1, :, :]
        b = image[:, 2, :, :]
        
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        
        return torch.stack((y, cb, cr), dim=1)
