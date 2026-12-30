
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPProcessor
try:
    import open_clip
    OPEN_CLIP_AVAILABLE = True
except ImportError:
    OPEN_CLIP_AVAILABLE = False
    print("Warning: open-clip-torch is unavailable; the CLIP image encoder requires it.")
    print("Install with: pip install open-clip-torch")
import torchvision.models as models
import warnings
warnings.filterwarnings('ignore', message='Some weights of the model checkpoint')


class AttentionPool2d(nn.Module):
    """  
    将空间特征图池化为全局特征，使用多头自注意力机制
    """
    def __init__(self, spatial_dim, embed_dim, num_heads, output_dim=None):
        """
        Args:
            spatial_dim: H*W，空间维度（可以为None，运行时动态确定）
            embed_dim: 输入通道数 C
            num_heads: 注意力头数
            output_dim: 输出维度（如果为None则等于embed_dim）
        """
        super().__init__()
        self.spatial_dim = spatial_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.output_dim = output_dim or embed_dim
        
        # 位置编码（如果spatial_dim已知则预先创建，否则运行时创建）
        self.positional_embedding = None
        if spatial_dim is not None:
            self.positional_embedding = nn.Parameter(
                torch.randn(spatial_dim + 1, embed_dim) / embed_dim ** 0.5
            )
        
        # Query, Key, Value投影
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3)
        
        # 输出投影
        self.out_proj = nn.Linear(embed_dim, self.output_dim)
        
        # Layer Norm
        self.ln_pre = nn.LayerNorm(embed_dim)
        self.ln_post = nn.LayerNorm(self.output_dim)
    
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] 特征图
        Returns:
            global_feat: [B, output_dim] 全局特征 z̄
        """
        B, C, H, W = x.shape
        spatial_dim = H * W
        
        # 1. Flatten空间维度: [B, C, H, W] -> [B, C, H*W] -> [B, H*W, C]
        x_flat = x.reshape(B, C, spatial_dim).permute(0, 2, 1)  # [B, H*W, C]
        
        # 2. 全局平均池化作为第一个token: [B, C, H, W] -> [B, C]
        x_global = x.mean(dim=[2, 3])  # [B, C]
        
        # 3. 拼接: [x_global, x_flat] -> [B, 1+H*W, C]
        x_seq = torch.cat([x_global.unsqueeze(1), x_flat], dim=1)  # [B, 1+H*W, C]
        
        # 4. 添加位置编码
        if self.positional_embedding is not None:
            # 如果位置编码已预先创建
            if self.positional_embedding.shape[0] == spatial_dim + 1:
                x_seq = x_seq + self.positional_embedding.unsqueeze(0)
            else:
                # 位置编码尺寸不匹配，动态创建
                pos_emb = self._create_positional_embedding(spatial_dim + 1, C, x.device)
                x_seq = x_seq + pos_emb
        else:
            # 动态创建位置编码
            pos_emb = self._create_positional_embedding(spatial_dim + 1, C, x.device)
            x_seq = x_seq + pos_emb
        
        # 5. Layer Norm
        x_seq = self.ln_pre(x_seq)
        
        # 6. 多头自注意力 (简化版，使用PyTorch内置)
        # [B, 1+H*W, C] -> [B, 1+H*W, C]
        x_attn = self._multihead_attention(x_seq)
        
        # 7. 只取第一个token作为全局特征
        global_feat = x_attn[:, 0, :]  # [B, C]
        
        # 8. 输出投影
        global_feat = self.out_proj(global_feat)  # [B, output_dim]
        global_feat = self.ln_post(global_feat)

        spatial_tokens = x_attn[:, 1:, :]
        spatial_feat = spatial_tokens.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        return global_feat, spatial_feat
    
    def _create_positional_embedding(self, seq_len, embed_dim, device):
        """动态创建位置编码"""
        pos_emb = torch.randn(1, seq_len, embed_dim, device=device) / embed_dim ** 0.5
        return pos_emb
    
    def _multihead_attention(self, x):
        """
        简化的多头自注意力
        Args:
            x: [B, N, C]
        Returns:
            out: [B, N, C]
        """
        B, N, C = x.shape
        
        # QKV投影
        qkv = self.qkv_proj(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, num_heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 注意力计算
        head_dim = C // self.num_heads
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # 加权求和
        attn_out = torch.matmul(attn_weights, v)  # [B, num_heads, N, head_dim]
        attn_out = attn_out.transpose(1, 2).reshape(B, N, C)  # [B, N, C]
        
        return attn_out


class CLIPImageEncoder(nn.Module):
    """
    基于CLIP ResNet的图像编码器
    """
    
    def __init__(self, d_model=256, pretrained=True, use_clip=True, input_channels=3, clip_model: str = 'RN50'):
        super().__init__()
        
        if use_clip and not OPEN_CLIP_AVAILABLE:
            raise ImportError(
                "CLIPImageEncoder requires open-clip-torch when use_clip=True. "
                "Install it with: pip install open-clip-torch"
            )
        self.use_clip = use_clip
        self.input_channels = input_channels
        self.clip_model_name = str(clip_model)

        if isinstance(self.clip_model_name, str):
            name_u = self.clip_model_name.upper()
            if not name_u.startswith('RN'):
                raise ValueError(
                    f"CLIPImageEncoder only supports ResNet-based CLIP backbones (RN*), got: {self.clip_model_name}"
                )
        
        # 如果输入不是3通道，添加更丰富的适配层
        if input_channels != 3:
            # 使用更丰富的网络结构来适配单通道到3通道
            # 而非简单的1x1卷积，提供更好的特征转换能力
            self.input_adapter = nn.Sequential(
                nn.Conv2d(input_channels, 16, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 3, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(3),
                nn.ReLU(inplace=True)
            )
        else:
            self.input_adapter = None
        
        if self.use_clip and pretrained:
            print(f"Loading CLIP {self.clip_model_name} (OpenAI pretrained)...")
            try:
                clip_model, _, _ = open_clip.create_model_and_transforms(
                    self.clip_model_name,
                    pretrained='openai',
                    force_quick_gelu=True  # Ensure activation matches OpenAI weights
                )
                
                # 提取ResNet backbone
                visual = clip_model.visual
                
                # CLIP ModifiedResNet 结构:
                # visual.conv1, visual.bn1, visual.relu (单个relu)
                # visual.conv2, visual.bn2 (可能不存在)
                # visual.conv3, visual.bn3
                # visual.avgpool
                # visual.layer1 (256 channels)
                # visual.layer2 (512 channels)
                # visual.layer3 (1024 channels)
                # visual.layer4 (2048 channels)
                
                # Stage 1: 初始卷积层 + 池化
                # CLIP ModifiedResNet 的 stem: 手动提取各层组件
                # 这样可以避免引入不必要的参数
                
                # 提取 stem 的各个组件（conv1, bn1, act1, conv2, bn2, act2, conv3, bn3, act3, avgpool）
                stage1_layers = []
                
                if hasattr(visual, 'conv1'):
                    stage1_layers.append(visual.conv1)
                if hasattr(visual, 'bn1'):
                    stage1_layers.append(visual.bn1)
                if hasattr(visual, 'act1'):
                    stage1_layers.append(visual.act1)
                elif hasattr(visual, 'relu'):
                    stage1_layers.append(visual.relu)
                
                if hasattr(visual, 'conv2'):
                    stage1_layers.append(visual.conv2)
                if hasattr(visual, 'bn2'):
                    stage1_layers.append(visual.bn2)
                if hasattr(visual, 'act2'):
                    stage1_layers.append(visual.act2)
                elif hasattr(visual, 'relu'):
                    stage1_layers.append(nn.ReLU(inplace=True))
                
                if hasattr(visual, 'conv3'):
                    stage1_layers.append(visual.conv3)
                if hasattr(visual, 'bn3'):
                    stage1_layers.append(visual.bn3)
                if hasattr(visual, 'act3'):
                    stage1_layers.append(visual.act3)
                elif hasattr(visual, 'relu'):
                    stage1_layers.append(nn.ReLU(inplace=True))
                
                if hasattr(visual, 'avgpool'):
                    stage1_layers.append(visual.avgpool)
                
                self.stage1 = nn.Sequential(*stage1_layers)
                
                # Stage 2-5: 提取ResNet所有层
                self.stage2 = visual.layer1  # [B, 256, H/4, W/4]
                self.stage3 = visual.layer2  # [B, 512, H/8, W/8]
                self.stage4 = visual.layer3  # [B, 1024, H/16, W/16]
                self.stage5 = visual.layer4  # [B, 2048, H/32, W/32] - 新增：最深层特征
                
                # 不保存整个 visual 模块，避免引入不必要的参数
                
                # 特征投影
                self.stage1_proj = nn.Conv2d(64, d_model, 1)  # x1层投影
                self.stage2_proj = nn.Conv2d(256, d_model, 1)
                self.stage3_proj = nn.Conv2d(512, d_model, 1)
                self.stage4_proj = nn.Conv2d(1024, d_model, 1)
                self.stage5_proj = nn.Conv2d(2048, d_model, 1)  # 新增：x5层投影

                self.stage5_crif_proj = nn.Conv2d(2048, 1024, 1)
                
                print(f"✓ CLIP {self.clip_model_name} loaded successfully")
                
            except Exception as e:
                raise RuntimeError(
                    f"Failed to initialize CLIP image encoder {self.clip_model_name}. "
                    "Check the open-clip-torch installation and pretrained weight availability."
                ) from e
        
        # 仅在调用方显式指定 use_clip=False 时使用标准 ResNet
        if not self.use_clip:
            resnet_ctor = models.resnet50
            fallback_name = 'ResNet-50'
            if isinstance(self.clip_model_name, str) and self.clip_model_name.upper() == 'RN101':
                resnet_ctor = models.resnet101
                fallback_name = 'ResNet-101'

            if not OPEN_CLIP_AVAILABLE:
                print(f"Warning: open-clip not available, using standard {fallback_name}")
            else:
                print(f"Using standard {fallback_name} (ImageNet pretrained)...")
            
            if pretrained:
                resnet = resnet_ctor(pretrained=True)
            else:
                resnet = resnet_ctor(pretrained=False)
            
            # ResNet各阶段
            self.stage1 = nn.Sequential(
                resnet.conv1,
                resnet.bn1,
                resnet.relu,
                resnet.maxpool
            )
            
            self.stage2 = resnet.layer1  # [B, 256, H/4, W/4]
            self.stage3 = resnet.layer2  # [B, 512, H/8, W/8]
            self.stage4 = resnet.layer3  # [B, 1024, H/16, W/16]
            self.stage5 = resnet.layer4  # [B, 2048, H/32, W/32] - 新增：最深层特征
            
            # 特征投影
            self.stage1_proj = nn.Conv2d(64, d_model, 1)  # x1层投影
            self.stage2_proj = nn.Conv2d(256, d_model, 1)
            self.stage3_proj = nn.Conv2d(512, d_model, 1)
            self.stage4_proj = nn.Conv2d(1024, d_model, 1)
            self.stage5_proj = nn.Conv2d(2048, d_model, 1)  # 新增：x5层投影

            self.stage5_crif_proj = nn.Conv2d(2048, 1024, 1)
        
        # 可选：冻结早期层
        # for param in self.stage1.parameters():
        #     param.requires_grad = False
        
        self.d_model = d_model
        
    def forward(self, images):
        """
        Args:
            images: [B, C, H, W] 输入图像（红外或可见光）
        """
        B, C, H, W = images.shape
        
        # 通道适配
        if self.input_adapter is not None:
            images = self.input_adapter(images)  # 转换到3通道
        elif C == 1:
            # If no adapter is available and the input is single-channel, replicate it to 3 channels.
            images = images.repeat(1, 3, 1, 1)
        
        # 可选：使用CLIP预处理归一化，使输入分布贴合预训练
        # 默认不使用CLIP预处理，因为数据加载器已经归一化到[0,1]
        use_clip_preprocess = False
        if use_clip_preprocess:
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=images.device, dtype=images.dtype).view(1,3,1,1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=images.device, dtype=images.dtype).view(1,3,1,1)
            images = (images - mean) / std

        enc_dtype = next(self.stage1.parameters()).dtype
        if images.dtype != enc_dtype:
            images = images.to(dtype=enc_dtype)

        # 逐阶段提取特征
        x1_raw = self.stage1(images)  # [B, 64, H/4, W/4] - 最浅层特征
        
        x2_raw = self.stage2(x1_raw)   # [B, 256, H/4, W/4]
        x3_raw = self.stage3(x2_raw)  # [B, 512, H/8, W/8]
        x4_raw = self.stage4(x3_raw)  # [B, 1024, H/16, W/16]
        x5_raw = self.stage5(x4_raw)  # [B, 2048, H/32, W/32] - 最深层特征
        
        # 投影到统一维度
        x1 = self.stage1_proj(x1_raw)  # [B, d_model, H/4, W/4]
        x2 = self.stage2_proj(x2_raw)  # [B, d_model, H/4, W/4]
        x3 = self.stage3_proj(x3_raw)  # [B, d_model, H/8, W/8]
        x4 = self.stage4_proj(x4_raw)  # [B, d_model, H/16, W/16]
        x5 = self.stage5_proj(x5_raw)  # [B, d_model, H/32, W/32]

        x5_crif = self.stage5_crif_proj(x5_raw)
        
        return {
            'x1': x1,  # F_v1: [B, d_model, H/4, W/4] - 最浅层特征
            'x2': x2,  # F_v2: [B, d_model, H/4, W/4]
            'x3': x3,  # F_v3: [B, d_model, H/8, W/8]
            'x4': x4,  # F_v4: [B, d_model, H/16, W/16]
            'x5': x5,  # F_v5: [B, d_model, H/32, W/32] - 最深层特征
            'x3_crif': x3_raw,
            'x4_crif': x4_raw,
            'x5_crif': x5_crif
        }


class CLIPTextEncoder(nn.Module):
    """
    基于CLIP的文本编码器（使用open_clip RN50，与图像编码器一致）
    提取词级特征和全局文本特征
    """
    
    def __init__(self, d_text=768, max_length=48, use_clip=True, tunelang: bool = False, clip_model: str = 'RN50'):
        super().__init__()
        
        self.use_clip = use_clip and OPEN_CLIP_AVAILABLE
        self.d_text = d_text
        self.max_length = max_length
        self.tunelang = bool(tunelang)
        self.clip_model_name = str(clip_model)

        if isinstance(self.clip_model_name, str):
            name_u = self.clip_model_name.upper()
            if not name_u.startswith('RN'):
                raise ValueError(
                    f"CLIPTextEncoder only supports ResNet-based CLIP backbones (RN*), got: {self.clip_model_name}"
                )
        
        if self.use_clip:
            print(f"Loading CLIP {self.clip_model_name} Text Encoder (OpenAI pretrained)...")
            try:
                clip_model, _, _ = open_clip.create_model_and_transforms(
                    self.clip_model_name,
                    pretrained='openai',
                    force_quick_gelu=True  # Match OpenAI pretrained quick GELU setting
                )
                
                # 提取文本编码器（transformer）
                self.clip_text_model = clip_model.transformer
                self.token_embedding = clip_model.token_embedding
                self.positional_embedding = clip_model.positional_embedding
                self.ln_final = clip_model.ln_final
                self.text_projection = clip_model.text_projection
                
                # 由 tunelang 控制是否解冻文本编码器
                for param in self.clip_text_model.parameters():
                    param.requires_grad = self.tunelang
                for param in self.token_embedding.parameters():
                    param.requires_grad = self.tunelang
                self.positional_embedding.requires_grad = self.tunelang
                for param in self.ln_final.parameters():
                    param.requires_grad = self.tunelang
                if self.text_projection is not None:
                    self.text_projection.requires_grad = self.tunelang
                
                # 获取 tokenizer（使用自定义max_length）
                # open_clip的tokenizer需要通过context_length参数指定长度
                self.context_length = max_length
                
                # 创建tokenizer wrapper确保正确的长度
                def tokenize_wrapper(texts):
                    return open_clip.tokenize(texts, context_length=self.context_length)
                
                self.tokenizer = tokenize_wrapper
                
                # CLIP RN* 的文本特征维度通常为 512（Transformer width）
                clip_text_dim = 512
                
                print(f"✓ CLIP {self.clip_model_name} Text Encoder loaded (text_dim={clip_text_dim})")
                
            except Exception as e:
                print(f"Failed to load CLIP text encoder: {e}")
                print("Falling back to transformers CLIP...")
                self.use_clip = False
        
        if not self.use_clip:
            # Fallback: 使用 transformers CLIP
            print("Loading transformers CLIP Text Model...")
            self.clip_text_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            
            # 由 tunelang 控制是否解冻文本编码器
            for param in self.clip_text_model.parameters():
                param.requires_grad = self.tunelang
            
            clip_text_dim = 512
        
        # 特征投影（统一到 d_text 维度）
        self.local_proj = nn.Linear(clip_text_dim, d_text)  # 局部特征投影
        self.global_proj = nn.Linear(clip_text_dim, d_text)  # 全局特征投影

        self.state_dim = 1024
        self.state_proj = nn.Linear(clip_text_dim, self.state_dim)

        self.register_buffer('attn_mask', self._build_attention_mask(max_length), persistent=False)

    def _build_attention_mask(self, context_length: int):
        mask = torch.empty(context_length, context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        return mask
        
    def forward(self, texts):
        """
        Args:
            texts: list of str, 文本描述
        Returns:
            dict:
                - 'local': [B, L, d_text] 词级特征 F_t
                - 'global': [B, d_text] 全局特征 F_tg (EOS token)
                - 'attention_mask': [B, L] 注意力掩码
        """
        if self.use_clip:
            # 使用 open_clip 编码流程
            device = next(self.clip_text_model.parameters()).device
            
            # Tokenize 文本
            text_tokens = self.tokenizer(texts).to(device)  # [B, L]
            
            # Token embedding
            x = self.token_embedding(text_tokens)  # [B, L, 512]
            
            # 添加位置编码
            # 动态使用实际序列长度对应的位置编码
            seq_len = x.shape[1]  # [B, L, C] -> L
            x = x + self.positional_embedding[:seq_len]

            # Transformer 编码
            attn_mask = self.attn_mask[:seq_len, :seq_len].to(dtype=x.dtype, device=x.device)
            x = self.clip_text_model(x, attn_mask=attn_mask)  # [B, L, C]
            
            # Layer normalization
            x = self.ln_final(x)  # [B, L, 512]
            
            # 局部特征（词级）
            local_features = self.local_proj(x)  # [B, L, d_text]

            # 全局特征（EOT token 特征，参考 CLIP 标准做法）
            # open_clip: pad_id=0, SOT=49406, EOT=49407
            eos_indices = text_tokens.argmax(dim=-1)
            
            # 提取 EOS token 的特征
            global_features = x[torch.arange(x.shape[0], device=x.device), eos_indices]  # [B, 512]

            if self.text_projection is not None and self.text_projection.shape[1] == self.state_dim:
                state_features = global_features @ self.text_projection
            else:
                state_features = self.state_proj(global_features)
            
            # 注意：不使用 text_projection
            # text_projection 是 CLIP 为图像-文本对比学习设计的（512→1024）
            # 对于多模态融合任务，直接从 transformer 输出投影到目标维度即可
            # 这样 local (512) 和 global (512) 特征维度保持一致
            
            # 投影到目标维度
            global_features = self.global_proj(global_features)  # [B, d_text]

            # 创建 attention mask
            attention_mask = (text_tokens != 0).long()  # [B, L]
            
        else:
            # Fallback: 使用 transformers CLIP
            inputs = self.processor.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            
            # 移动到正确的设备
            device = next(self.clip_text_model.parameters()).device
            input_ids = inputs['input_ids'].to(device)
            attention_mask = inputs['attention_mask'].to(device)
            
            # 提取文本特征
            outputs = self.clip_text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            
            # 获取最后一层的隐藏状态
            last_hidden_states = outputs.last_hidden_state  # [B, L, 512]
            
            # 局部特征（词级）
            local_features = self.local_proj(last_hidden_states)  # [B, L, d_text]
            
            # 全局特征（EOS token的激活值）
            eos_positions = (input_ids == self.processor.tokenizer.eos_token_id).nonzero(as_tuple=True)
            
            if len(eos_positions[0]) > 0:
                B = input_ids.shape[0]
                global_features = []
                for b in range(B):
                    eos_idx = eos_positions[1][eos_positions[0] == b][0]
                    global_feat = last_hidden_states[b, eos_idx]
                    global_features.append(global_feat)
                global_features = torch.stack(global_features)
            else:
                global_features = outputs.pooler_output
            
            state_features = self.state_proj(global_features)

            # 投影全局特征
            global_features = self.global_proj(global_features)  # [B, d_text]
        
        return {
            'local': local_features,   # F_t: [B, L, d_text]
            'global': global_features,  # F_tg: [B, d_text]
            'state': state_features,
            'attention_mask': attention_mask,  # [B, L]
            'tokens': text_tokens if self.use_clip else input_ids  # [B, L]
        }
