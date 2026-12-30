import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

import math
import os


def conv_layer(in_dim, out_dim, kernel_size=1, padding=0, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_dim, out_dim, kernel_size, stride, padding, bias=False),
        nn.BatchNorm2d(out_dim), nn.ReLU(True))


def linear_layer(in_dim, out_dim, bias=False):
    return nn.Sequential(nn.Linear(in_dim, out_dim, bias),
                         nn.BatchNorm1d(out_dim), nn.ReLU(True))


class CoordConv(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 padding=1,
                 stride=1):
        super().__init__()
        self.conv1 = conv_layer(in_channels + 2, out_channels, kernel_size,
                                padding, stride)

    def add_coord(self, input):
        b, _, h, w = input.size()
        x_range = torch.linspace(-1, 1, w, device=input.device)
        y_range = torch.linspace(-1, 1, h, device=input.device)
        y, x = torch.meshgrid(y_range, x_range)
        y = y.expand([b, 1, -1, -1])
        x = x.expand([b, 1, -1, -1])
        coord_feat = torch.cat([x, y], 1)
        input = torch.cat([input, coord_feat], 1)
        return input

    def forward(self, x):
        x = self.add_coord(x)
        x = self.conv1(x)
        return x


class Projector(nn.Module):
    def __init__(self, word_dim=1024, in_dim=256, kernel_size=3):
        super().__init__()
        self.in_dim = in_dim
        self.kernel_size = kernel_size
        self.vis = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear'),
            conv_layer(in_dim * 2, in_dim * 2, 3, padding=1),
            nn.Upsample(scale_factor=2, mode='bilinear'),
            conv_layer(in_dim * 2, in_dim, 3, padding=1),
            nn.Conv2d(in_dim, in_dim, 1))
        out_dim = 1 * in_dim * kernel_size * kernel_size + 1
        self.txt = nn.Linear(word_dim, out_dim)

    def forward(self, x, word):
        x = self.vis(x)
        B, C, H, W = x.size()
        x = x.reshape(1, B * C, H, W)
        word = self.txt(word)
        weight, bias = word[:, :-1], word[:, -1]
        weight = weight.reshape(B, C, self.kernel_size, self.kernel_size)
        out = F.conv2d(x,
                       weight,
                       padding=self.kernel_size // 2,
                       groups=weight.size(0),
                       bias=bias)
        out = out.transpose(0, 1)
        return out


class TransformerDecoder(nn.Module):
    def __init__(self,
                 num_layers,
                 d_model,
                 nhead,
                 dim_ffn,
                 dropout,
                 return_intermediate=False):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model=d_model,
                                    nhead=nhead,
                                    dim_feedforward=dim_ffn,
                                    dropout=dropout) for _ in range(num_layers)
        ])
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)
        self.return_intermediate = return_intermediate

    @staticmethod
    def pos1d(d_model, length):
        if d_model % 2 != 0:
            raise ValueError("Cannot use sin/cos positional encoding with "
                             "odd dim (got dim={:d})".format(d_model))
        pe = torch.zeros(length, d_model)
        position = torch.arange(0, length).unsqueeze(1)
        div_term = torch.exp((torch.arange(0, d_model, 2, dtype=torch.float) *
                              -(math.log(10000.0) / d_model)))
        pe[:, 0::2] = torch.sin(position.float() * div_term)
        pe[:, 1::2] = torch.cos(position.float() * div_term)

        return pe.unsqueeze(1)

    @staticmethod
    def pos2d(d_model, height, width):
        if d_model % 4 != 0:
            raise ValueError("Cannot use sin/cos positional encoding with "
                             "odd dimension (got dim={:d})".format(d_model))
        pe = torch.zeros(d_model, height, width)
        d_model = int(d_model / 2)
        div_term = torch.exp(
            torch.arange(0., d_model, 2) * -(math.log(10000.0) / d_model))
        pos_w = torch.arange(0., width).unsqueeze(1)
        pos_h = torch.arange(0., height).unsqueeze(1)
        pe[0:d_model:2, :, :] = torch.sin(pos_w * div_term).transpose(
            0, 1).unsqueeze(1).repeat(1, height, 1)
        pe[1:d_model:2, :, :] = torch.cos(pos_w * div_term).transpose(
            0, 1).unsqueeze(1).repeat(1, height, 1)
        pe[d_model::2, :, :] = torch.sin(pos_h * div_term).transpose(
            0, 1).unsqueeze(2).repeat(1, 1, width)
        pe[d_model + 1::2, :, :] = torch.cos(pos_h * div_term).transpose(
            0, 1).unsqueeze(2).repeat(1, 1, width)

        return pe.reshape(-1, 1, height * width).permute(2, 1, 0)

    def forward(self, vis, txt, pad_mask):
        B, C, H, W = vis.size()
        _, L, D = txt.size()
        vis_pos = self.pos2d(C, H, W)
        txt_pos = self.pos1d(D, L)
        vis = vis.reshape(B, C, -1).permute(2, 0, 1)
        txt = txt.permute(1, 0, 2)
        output = vis
        intermediate = []
        for layer in self.layers:
            output = layer(output, txt, vis_pos, txt_pos, pad_mask)
            if self.return_intermediate:
                intermediate.append(self.norm(output).permute(1, 2, 0))

        if self.norm is not None:
            output = self.norm(output).permute(1, 2, 0)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)
                return intermediate
            else:
                return output
        return output


class TransformerDecoderLayer(nn.Module):
    def __init__(self,
                 d_model=512,
                 nhead=9,
                 dim_feedforward=2048,
                 dropout=0.1):
        super().__init__()
        self.self_attn_norm = nn.LayerNorm(d_model)
        self.cross_attn_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model,
                                                    nhead,
                                                    dropout=dropout,
                                                    kdim=d_model,
                                                    vdim=d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, dim_feedforward),
                                 nn.ReLU(True), nn.Dropout(dropout),
                                 nn.LayerNorm(dim_feedforward),
                                 nn.Linear(dim_feedforward, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos.to(tensor.device)

    def forward(self, vis, txt, vis_pos, txt_pos, pad_mask):
        vis2 = self.norm1(vis)
        q = k = self.with_pos_embed(vis2, vis_pos)
        vis2 = self.self_attn(q, k, value=vis2)[0]
        vis2 = self.self_attn_norm(vis2)
        vis = vis + self.dropout1(vis2)
        vis2 = self.norm2(vis)
        vis2 = self.multihead_attn(query=self.with_pos_embed(vis2, vis_pos),
                                   key=self.with_pos_embed(txt, txt_pos),
                                   value=txt,
                                   key_padding_mask=pad_mask)[0]
        vis2 = self.cross_attn_norm(vis2)
        vis = vis + self.dropout2(vis2)
        vis2 = self.norm3(vis)
        vis2 = self.ffn(vis2)
        vis = vis + self.dropout3(vis2)
        return vis


class FPN(nn.Module):
    def __init__(self,
                 in_channels=[512, 1024, 1024],
                 out_channels=[256, 512, 1024]):
        super(FPN, self).__init__()
        self.txt_proj = linear_layer(in_channels[2], out_channels[2])
        self.f1_v_proj = conv_layer(in_channels[2], out_channels[2], 1, 0)
        self.norm_layer = nn.Sequential(nn.BatchNorm2d(out_channels[2]),
                                        nn.ReLU(True))
        self.f2_v_proj = conv_layer(in_channels[1], out_channels[1], 3, 1)
        self.f2_cat = conv_layer(out_channels[2] + out_channels[1],
                                 out_channels[1], 1, 0)
        self.f3_v_proj = conv_layer(in_channels[0], out_channels[0], 3, 1)
        self.f3_cat = conv_layer(out_channels[0] + out_channels[1],
                                 out_channels[1], 1, 0)
        self.f4_proj5 = conv_layer(out_channels[2], out_channels[1], 3, 1)
        self.f4_proj4 = conv_layer(out_channels[1], out_channels[1], 3, 1)
        self.f4_proj3 = conv_layer(out_channels[1], out_channels[1], 3, 1)
        self.aggr = conv_layer(3 * out_channels[1], out_channels[1], 1, 0)
        self.coordconv = nn.Sequential(
            CoordConv(out_channels[1], out_channels[1], 3, 1),
            conv_layer(out_channels[1], out_channels[1], 3, 1))

    def forward(self, imgs, state):
        v3, v4, v5 = imgs
        state = self.txt_proj(state).unsqueeze(-1).unsqueeze(
            -1)
        f5 = self.f1_v_proj(v5)
        f5 = self.norm_layer(f5 * state)
        f4 = self.f2_v_proj(v4)
        f5_ = F.interpolate(f5, size=f4.shape[-2:], mode='bilinear', align_corners=False)
        f4 = self.f2_cat(torch.cat([f4, f5_], dim=1))
        f3 = self.f3_v_proj(v3)
        f3 = F.avg_pool2d(f3, 2, 2)
        f3 = self.f3_cat(torch.cat([f3, f4], dim=1))
        fq5 = self.f4_proj5(f5)
        fq4 = self.f4_proj4(f4)
        fq3 = self.f4_proj3(f3)
        fq5 = F.interpolate(fq5, size=fq4.shape[-2:], mode='bilinear', align_corners=False)
        fq = torch.cat([fq3, fq4, fq5], dim=1)
        fq = self.aggr(fq)
        fq = self.coordconv(fq)
        return fq


CRIFProjector = Projector
CRIFTransformerDecoder = TransformerDecoder
CRIFFPN = FPN

from .modules import ConvBatchNormReLU
from .modules import *
from .transformer import TransformerEncoderLayer, TransformerEncoder, MultiLayerCrossAttention
from .modules_risf_fusion import RISFusionDecoderStage1, RISFusionDecoderStage2
from .position_encoding import *
from .clip_encoders import CLIPImageEncoder, CLIPTextEncoder
import clip
import sys

sys.path.append('../')
from utils.utils import *


class TextGatedDualFusion(nn.Module):
    def __init__(self, dim, hidden_dim=None, dropout=0.0):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(64, dim // 2)
        self.spatial_conv1 = nn.Conv2d(dim * 2, hidden_dim, kernel_size=1, stride=1, padding=0)
        self.spatial_act = nn.ReLU(inplace=True)
        self.spatial_conv2 = nn.Conv2d(hidden_dim, 1, kernel_size=1, stride=1, padding=0)

        self.text_to_spatial = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.text_to_channel = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

    def forward(self, feat_ir, feat_vis, text_global):
        x = torch.cat([feat_ir, feat_vis], dim=1)
        x = self.spatial_conv1(x)
        t = self.text_to_spatial(text_global).unsqueeze(-1).unsqueeze(-1)
        x = self.spatial_act(x + t)
        g_s = torch.sigmoid(self.spatial_conv2(x))

        g_c = self.text_to_channel(text_global).unsqueeze(-1).unsqueeze(-1)
        g_c = self.dropout(g_c)

        alpha = g_s * g_c
        feat_vis_g = feat_vis * alpha
        feat_ir_g = feat_ir * (1.0 - alpha)
        return feat_vis_g + feat_ir_g


class CRIF_Net(nn.Module):
    
    def __init__(self, clip_model='RN50', tunelang=False, do=512, leaky=True, length=17, 
                 skip_ris_in_stage1=True, dropout=0.15, input_size=416):
        super(CRIF_Net, self).__init__()

        self.tunelang = tunelang
        self.length = length
        self.visu_dim = do  # 图像特征维度统一为do=512
        self.textdim = do   # 文本特征维度统一为do=512
        self.training_stage = 3  # 默认值，可由外部训练脚本覆盖
        self._nan_debug_count = 0
        self.dropout_rate = dropout  # 添加dropout率参数

        ## Init Encoders - 使用新的CLIP ResNet编码器
        # IR encoder (三通道输入，数据加载器已将灰度图复制为3通道)
        self.image_encoder_ir = CLIPImageEncoder(
            d_model=do,
            pretrained=True,
            use_clip=True,
            input_channels=3,  # 数据加载器返回3通道
            clip_model=clip_model,
        )
        print("IR encoder (CLIP ResNet) initialized")
        
        # VIS encoder (三通道输入)
        self.image_encoder_vis = CLIPImageEncoder(
            d_model=do,
            pretrained=True,
            use_clip=True,
            input_channels=3,  # 可见光三通道
            clip_model=clip_model,
        )
        print("VIS encoder (CLIP ResNet) initialized")

        # 文本编码器
        self.text_encoder = CLIPTextEncoder(
            d_text=do,
            max_length=length,
            use_clip=True,
            tunelang=self.tunelang,
            clip_model=clip_model,
        )
        if not self.tunelang:
            print("Text encoder (CLIP) initialized (frozen)")
        else:
            print("Text encoder (CLIP) initialized (trainable)")

        ## Fusion branch - shallow feature aggregation
        self.detail_aggregator = DFIM(
            channels_list=[do, do, do],  # x1, x2, x3都已投影到do维度
            out_channels=256,  # 输出256维细节特征
            leaky=leaky
        )

        self.seg_semantic_gate = TextGatedDualFusion(dim=do, hidden_dim=do // 2, dropout=dropout)

        # ★RIS融合decoder：生成fused_image（分割/融合解耦）★
        # The feature aggregator outputs 256 channels.
        self.fusion_decoder = RISFusionDecoderStage1(
            input_dim=256,
            output_channels=3,
            leaky=leaky,
            skip_channels=do
        )

        self.fusion_decoder_ctrl = RISFusionDecoderStage2(
            input_dim=256,
            output_channels=3,
            leaky=leaky,
            skip_channels=do
        )
        # 细节特征→融合解码器的特征适配器（维度调整）
        self.fusion_adapter = nn.Sequential(
            ConvBatchNormReLU(256, 256, 3, 1, 1, 1, leaky=leaky),
            nn.Conv2d(256, 256, 1)
        )

        self.fusion_downsample = nn.Sequential(
            ConvBatchNormReLU(256, 256, 3, 2, 1, 1, leaky=leaky),
            ConvBatchNormReLU(256, 256, 3, 2, 1, 1, leaky=leaky),
            nn.Conv2d(256, 256, 1)
        )

        self.fusion_adapter_ctrl = nn.Sequential(
            ConvBatchNormReLU(256, 256, 3, 1, 1, 1, leaky=leaky),
            nn.Conv2d(256, 256, 1)
        )
        # Stage 2 controllable fusion with mask-guided feature interaction.
        # 使用更深的网络生成空间自适应融合权重
        self.mask_feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        # 融合特征与mask特征的交互模块
        self.controllable_gate = nn.Sequential(
            nn.Conv2d(256 + 64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 256, 1, 1, 0),  # 输出多通道调制
            nn.Sigmoid()
        )
        self.ctrl_dim = 256
        self.ctrl_fusion_proj = nn.Conv2d(256, self.ctrl_dim, kernel_size=1, stride=1, padding=0)
        self.ctrl_fusion_unproj = nn.Conv2d(self.ctrl_dim, 256, kernel_size=1, stride=1, padding=0)
        self.ctrl_text_proj = nn.Linear(do, self.ctrl_dim)
        self.ctrl_mask_prompt = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, self.ctrl_dim, 1, 1, 0),
        )
        self.ctrl_mask_pool = nn.AdaptiveAvgPool2d((4, 4))  # 16 mask prompt tokens
        self.ctrl_attn = nn.MultiheadAttention(self.ctrl_dim, num_heads=8, dropout=0.1, batch_first=True)
        self.ctrl_to_mod = nn.Sequential(
            nn.Conv2d(self.ctrl_dim, 256, 1, 1, 0),
            nn.Sigmoid(),
        )

        ## Segmentation branch (WGDA Supervisor)
        f_dim = do
        self.norm1 = nn.LayerNorm(f_dim)
        self.norm2 = nn.LayerNorm(f_dim)
        
        # Visual branch - 处理完整IR+VIS特征
        self.pos_embedding = PositionEmbeddingSine(f_dim)
        encoder_layer = TransformerEncoderLayer(f_dim, nhead=8, dim_feedforward=f_dim,
                                                dropout=0.2, activation='relu', normalize_before=False)
        self.encoder = TransformerEncoder(encoder_layer, num_layers=2, norm=nn.LayerNorm(f_dim))

        ## Decoder for segmentation - 输入完整IR+VIS特征
        self.mask_decoder = mask_decoder(f_dim, seg_out_stride=2)

        self.fc_2 = nn.Linear(do, do)
        # Cross-Attention for language-visual interaction
        self.lang_tf_enc = MultiLayerCrossAttention(
            visual_dim=do,
            text_dim=do, 
            hidden_dim=do, 
            num_layers=3,
            head_num=8,
            dropout=0.2
        )
        # Coefficient projection layers
        self.proj1 = ConvBatchNormReLU(do, do, 3, 1, 1, 1, leaky=leaky)
        self.proj2 = ConvBatchNormReLU(do, do, 3, 1, 1, 1, leaky=leaky)
        self.proj3 = nn.Conv2d(do, 32, 3, 1, 1, 1)
        self._coef_grid = max(1, input_size // 32)
        self.projout = nn.Linear(self._coef_grid * self._coef_grid * 32, 32, bias=False)


        self.seg_mode = 'crif'
        self.crif_neck_ir = CRIFFPN(in_channels=[512, 1024, 1024], out_channels=[256, 512, 1024])
        self.crif_neck_vis = CRIFFPN(in_channels=[512, 1024, 1024], out_channels=[256, 512, 1024])
        self.crif_decoder = CRIFTransformerDecoder(num_layers=3,
                                                    d_model=do,
                                                    nhead=8,
                                                    dim_ffn=2048,
                                                    dropout=0.1,
                                                    return_intermediate=False)
        self.crif_proj = CRIFProjector(word_dim=1024, in_dim=do // 2, kernel_size=3)


    def sync_ctrl_from_global(self):
        # Stage2 controllable decoder differs from Stage1 global decoder.
        # - Stage1: in_proj
        # - Stage2: in_proj_mask / in_proj_nonmask / merge_in
        # So we do a compatible partial sync instead of strict loading.
        src_sd = self.fusion_decoder.state_dict()
        dst_sd = self.fusion_decoder_ctrl.state_dict()

        remapped = {}
        copied, skipped = 0, 0
        for k, v in src_sd.items():
            # Copy Stage1 input projection weights into both Stage2 branches.
            if k.startswith('in_proj.'):
                k_mask = k.replace('in_proj.', 'in_proj_mask.', 1)
                k_nonmask = k.replace('in_proj.', 'in_proj_nonmask.', 1)
                for kk in (k_mask, k_nonmask):
                    if kk in dst_sd and dst_sd[kk].shape == v.shape:
                        remapped[kk] = v
                        copied += 1
                    else:
                        skipped += 1
                continue

            # Other layers with identical names/shapes can be copied directly.
            if k in dst_sd and dst_sd[k].shape == v.shape:
                remapped[k] = v
                copied += 1
            else:
                skipped += 1

        self.fusion_decoder_ctrl.load_state_dict(remapped, strict=False)

        # Adapter is expected to be architecturally identical; still use strict=False for safety.
        self.fusion_adapter_ctrl.load_state_dict(self.fusion_adapter.state_dict(), strict=False)

        print(f"[sync_ctrl_from_global] Copied {copied} params into fusion_decoder_ctrl, skipped {skipped} (shape/name mismatch)")


    def fusion_forward_only(self, image_ir, image_vis):
        if image_ir.size(1) == 1:
            image_ir = image_ir.repeat(1, 3, 1, 1)

        input_h, input_w = image_ir.size(2), image_ir.size(3)

        ir_features = self.image_encoder_ir(image_ir)
        x1_ir = ir_features['x1']
        x2_ir = ir_features['x2']
        x3_ir = ir_features['x3']

        vis_features = self.image_encoder_vis(image_vis)
        x1_vis = vis_features['x1']
        x2_vis = vis_features['x2']
        x3_vis = vis_features['x3']

        F_detail = self.detail_aggregator(
            ir_feats=[x1_ir, x2_ir, x3_ir],
            vis_feats=[x1_vis, x2_vis, x3_vis]
        )

        F_fusion_raw = self.fusion_adapter(F_detail)
        fused_image = self.fusion_decoder(
            F_fusion_raw,
            input_h, input_w,
            skip_x3_ir=x3_ir, skip_x3_vis=x3_vis,
            skip_x2_ir=x2_ir, skip_x2_vis=x2_vis,
        )
        return fused_image


    def forward(self, image_ir, image_vis, word_id, word_mask, phrase_texts=None):
        """
        Args:
            image_ir: [B, 1, H, W] IR image (单通道)
            image_vis: [B, 3, H, W] VIS image (三通道)
            word_id: [B, L] tokenized text
            word_mask: [B, L] text mask
            phrase_texts: list of str, 原始文本描述 (用于新的text_encoder)
        Returns:
            mask_out: [B, 1, H, W] segmentation mask (same as input size)
            fused_image: [B, 3, H, W] RIS-fused image (same as input size)
        """
        # 确保IR为3通道（数据侧若为单通道则复制）
        if image_ir.size(1) == 1:
            image_ir = image_ir.repeat(1, 3, 1, 1)

        batch_size = image_ir.size(0)
        input_h, input_w = image_ir.size(2), image_ir.size(3)  # 记录输入尺寸

        # ========== 1. 图像特征提取（双流）==========
        # IR分支：提取所有层级特征（x1-x5 + global）
        ir_features = self.image_encoder_ir(image_ir)
        x1_ir = ir_features['x1']  # [B, do, H/4, W/4] - 浅层：纹理细节
        x2_ir = ir_features['x2']  # [B, do, H/4, W/4]
        x3_ir = ir_features['x3']  # [B, do, H/8, W/8]
        x4_ir = ir_features['x4']  # [B, do, H/16, W/16]
        x5_ir = ir_features['x5']  # [B, do, H/32, W/32] - 深层：语义特征

        # VIS分支：提取所有层级特征（x1-x5 + global）
        vis_features = self.image_encoder_vis(image_vis)
        x1_vis = vis_features['x1']  # [B, do, H/4, W/4] - 浅层：纹理细节
        x2_vis = vis_features['x2']  # [B, do, H/4, W/4]
        x3_vis = vis_features['x3']  # [B, do, H/8, W/8]
        x4_vis = vis_features['x4']  # [B, do, H/16, W/16]
        x5_vis = vis_features['x5']  # [B, do, H/32, W/32] - 深层：语义特征

        # ========== 2. 文本特征提取 ==========
        # 使用新的text_encoder处理原始文本
        if phrase_texts is None:
            print("Warning: phrase_texts is None, using default placeholder")
            # Use a placeholder when raw text is not provided.
            phrase_texts = ["referring expression"] * batch_size
        
        text_features = self.text_encoder(phrase_texts)
        raw_fword = text_features['local']  # [B, L, do]
        eos_token = text_features['global']  # [B, do]
        state_token = text_features.get('state', eos_token)

        # ========== 4a. Fusion branch: shallow feature aggregation ==========
        # The fusion branch uses shallow visual features x1, x2, and x3.
        F_detail = self.detail_aggregator(
            ir_feats=[x1_ir, x2_ir, x3_ir],
            vis_feats=[x1_vis, x2_vis, x3_vis]
        )  # [B, 256, H/4, W/4] - 纯视觉特征融合

        # ========== 4b. 深层语义特征：分割分支与融合分支解耦 ==========
        # 4b-1. 分割分支（文本引导）- 对齐CRIF：IR/VIS分别过neck(FPN)再融合
        x3_ir_crif = ir_features.get('x3_crif', x3_ir)
        x4_ir_crif = ir_features.get('x4_crif', x4_ir)
        x5_ir_crif = ir_features.get('x5_crif', x5_ir)
        x3_vis_crif = vis_features.get('x3_crif', x3_vis)
        x4_vis_crif = vis_features.get('x4_crif', x4_vis)
        x5_vis_crif = vis_features.get('x5_crif', x5_vis)

        # x3_ir_crif = x3_ir_crif.detach()
        # x3_vis_crif = x3_vis_crif.detach()

        F_sem_ir_seg = self.crif_neck_ir([x3_ir_crif, x4_ir_crif, x5_ir_crif], state_token)
        F_sem_vis_seg = self.crif_neck_vis([x3_vis_crif, x4_vis_crif, x5_vis_crif], state_token)
        F_cat_semantic_seg = self.seg_semantic_gate(F_sem_ir_seg, F_sem_vis_seg, eos_token)  # [B, do, h, w]
        
        # ========== 5. 融合分支细节特征（当前版本不做语义注入） ==========
        F_detail_fusion = F_detail  # [B, 256, H/4, W/4]
        
        # 准备融合解码器的输入
        F_fusion_raw = self.fusion_adapter(F_detail_fusion)  # [B, 256, H/4, W/4]
        
        # ========== 6. 分割分支（使用语义特征，允许梯度更新分割模块）=========
        pad_mask = None
        if getattr(self, 'seg_mode', 'crif') == 'crif':
            txt_len = raw_fword.size(1)
            if isinstance(text_features, dict) and 'tokens' in text_features:
                tokens = text_features['tokens']  # [B, L]
                if tokens.size(1) > txt_len:
                    tokens = tokens[:, :txt_len]
                elif tokens.size(1) < txt_len:
                    pad = torch.zeros((tokens.size(0), txt_len - tokens.size(1)), device=tokens.device, dtype=tokens.dtype)
                    tokens = torch.cat([tokens, pad], dim=1)
                pad_mask = (tokens == 0).bool()
            elif isinstance(text_features, dict) and 'attention_mask' in text_features:
                attn_mask = text_features['attention_mask']  # [B, L], 1=valid, 0=pad
                if attn_mask.size(1) > txt_len:
                    attn_mask = attn_mask[:, :txt_len]
                elif attn_mask.size(1) < txt_len:
                    pad = torch.zeros((attn_mask.size(0), txt_len - attn_mask.size(1)), device=attn_mask.device, dtype=attn_mask.dtype)
                    attn_mask = torch.cat([attn_mask, pad], dim=1)
                pad_mask = (attn_mask == 0).bool()
            else:
                # Fallback to legacy behavior for compatibility.
                if word_id.size(1) >= txt_len:
                    word_id_for_mask = word_id[:, :txt_len]
                else:
                    pad = torch.zeros((word_id.size(0), txt_len - word_id.size(1)), device=word_id.device, dtype=word_id.dtype)
                    word_id_for_mask = torch.cat([word_id, pad], dim=1)
                pad_mask = torch.zeros_like(word_id_for_mask).masked_fill_(word_id_for_mask == 0, 1).bool()

            fq = F_cat_semantic_seg
            b, c, h, w = fq.size()
            fq = self.crif_decoder(fq, raw_fword, pad_mask)
            fq = fq.reshape(b, c, h, w)

            mask_out = self.crif_proj(fq, state_token)
            
        if os.environ.get('CRIF_NAN_DEBUG') and self._nan_debug_count < 3:
            with torch.no_grad():
                logit_min = mask_out.min().item()
                logit_max = mask_out.max().item()
                logit_mean = mask_out.mean().item()
                if self._nan_debug_count == 0:
                    print(f"[MaskDebug] logits range: min={logit_min:.3f}, max={logit_max:.3f}, mean={logit_mean:.3f}")
                    self._nan_debug_count += 1

        if os.environ.get('CRIF_NAN_DEBUG') and self._nan_debug_count < 5:
            if torch.isnan(mask_out).any() or torch.isinf(mask_out).any():
                self._nan_debug_count += 1
                with torch.no_grad():
                    out_absmax = torch.nan_to_num(mask_out.float(), nan=0.0, posinf=0.0, neginf=0.0).abs().max().item()
                print(f"[SegDebug] non-finite mask_out detected. out_absmax={out_absmax:.4f}")
                
        training_stage = getattr(self, 'training_stage', 2)
        
        if training_stage == 1:
            # ===== Stage 1: 联合训练融合+分割 =====
            fusion_in = F_fusion_raw
            fused_image = self.fusion_decoder(
                fusion_in,
                input_h, input_w,
                skip_x3_ir=x3_ir, skip_x3_vis=x3_vis,
                skip_x2_ir=x2_ir, skip_x2_vis=x2_vis
            )  # [B, 3, H, W]
            
        else:
            # ===== Stage 2: 可控融合训练 =====
            detail_h, detail_w = F_detail_fusion.shape[2], F_detail_fusion.shape[3]

            mask_feat = F.interpolate(mask_out.detach(), size=(detail_h, detail_w), mode='bilinear', align_corners=False)
            mask_prob = torch.sigmoid(mask_feat)  # [B, 1, H/4, W/4]
            mask_thresh = float(getattr(self, 'ctrl_mask_thresh', 0.35))
            mask_bin = (mask_prob >= mask_thresh).float()

            fusion_in_mask = self.fusion_adapter_ctrl(F_detail_fusion * mask_bin)
            fusion_in_nonmask = self.fusion_adapter_ctrl(F_detail_fusion * (1.0 - mask_bin))

            fused_ctrl = self.fusion_decoder_ctrl(
                fusion_in_mask, fusion_in_nonmask,
                input_h, input_w,
                skip_x3_ir=None, skip_x3_vis=None,
                skip_x2_ir=x2_ir, skip_x2_vis=x2_vis
            )  # [B, 3, H, W]

            fused_image = fused_ctrl
        
        mask_out = F.interpolate(mask_out, size=(input_h, input_w), mode='bilinear', align_corners=False)
        
        return mask_out, fused_image


class mask_decoder(nn.Module):
    def __init__(self, input_1, seg_out_stride=2, leaky=True):
        super(mask_decoder, self).__init__()
        self.proj1 = ConvBatchNormReLU(input_1, input_1//2, 3, 1, 1, 1, leaky=leaky)
        self.proj2 = ConvBatchNormReLU(input_1//2, input_1//2, 3, 1, 1, 1, leaky=leaky)

        self.proj3 = ConvBatchNormReLU(input_1//2, input_1//2, 3, 1, 1, 1, leaky=leaky)
        self.proj4 = ConvBatchNormReLU(input_1//2, input_1//2, 3, 1, 1, 1, leaky=leaky)
        self.proj5 = ConvBatchNormReLU(input_1//2, input_1//2, 3, 1, 1, 1, leaky=leaky)
        
        # 添加额外的上采样层以支持更高分辨率输出
        self.proj6 = ConvBatchNormReLU(input_1//2, input_1//2, 3, 1, 1, 1, leaky=leaky)
        self.proj = nn.Conv2d(input_1//2, 32, 3, 1, 1, 1)

    def forward(self, x, seg_out_stride):
        x = self.proj1(x)
        x = self.proj2(x)

        if seg_out_stride <= 8:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            x = self.proj3(x)

        if seg_out_stride <= 4:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            x = self.proj4(x)

        if seg_out_stride <= 2:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            x = self.proj5(x)
            
        # 添加额外上采样：支持 seg_out_stride=1 时进一步上采样
        if seg_out_stride <= 1:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            x = self.proj6(x)

        x = self.proj(x)
        
        return x
