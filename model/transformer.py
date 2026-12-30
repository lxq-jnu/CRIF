import copy
from typing import Optional
import torch.nn.functional as F
from torch import nn, Tensor


class MultiLayerCrossAttention(nn.Module):
    """Multi-layer Cross-Attention for enhanced vision-language interaction
    
    Stack multiple cross-attention layers to improve visual-language alignment
    """
    def __init__(self, visual_dim, text_dim, hidden_dim, num_layers=3, head_num=8, dropout=0.1):
        super(MultiLayerCrossAttention, self).__init__()
        self.num_layers = num_layers
        
        # Dimension alignment
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        
        # Multi-layer cross-attention
        self.cross_attn_layers = nn.ModuleList([
            CrossAttentionLayer(hidden_dim, head_num, dropout) for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, visual_dim)
        self.output_norm = nn.LayerNorm(visual_dim)
    
    def forward(self, vision_input, lang_input):
        """
        Args:
            vision_input: [B, N_v, visual_dim]
            lang_input: [B, N_l, text_dim]
        Returns:
            output: [B, N_v, visual_dim]
        """
        # Dimension alignment
        vis_feat = self.visual_proj(vision_input)  # [B, N_v, hidden_dim]
        text_feat = self.text_proj(lang_input)     # [B, N_l, hidden_dim]
        
        # Multi-layer cross-attention
        output = vis_feat
        for layer in self.cross_attn_layers:
            output = layer(output, text_feat)
        
        # Project back to original dimension
        output = self.output_proj(output)
        output = self.output_norm(output + vision_input[:, :, :output.shape[-1]] if vision_input.shape[-1] >= output.shape[-1] else output)
        return output


class CrossAttentionLayer(nn.Module):
    """Single cross-attention layer with FFN"""
    def __init__(self, hidden_dim, head_num, dropout=0.1):
        super(CrossAttentionLayer, self).__init__()
        self.cross_attn = nn.MultiheadAttention(hidden_dim, head_num, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, query, key_value):
        """
        Args:
            query: [B, N_q, D] (visual features)
            key_value: [B, N_kv, D] (text features)
        Returns:
            output: [B, N_q, D]
        """
        # Cross-attention: Q from visual, K/V from text
        q = query.permute(1, 0, 2)  # [N_q, B, D]
        kv = key_value.permute(1, 0, 2)  # [N_kv, B, D]
        
        attn_output, _ = self.cross_attn(q, kv, kv)
        attn_output = attn_output.permute(1, 0, 2)  # [B, N_q, D]
        
        # Residual + Norm
        query = self.norm1(query + attn_output)
        
        # FFN + Residual + Norm
        output = self.norm2(query + self.ffn(query))
        return output


class TransformerEncoder(nn.Module):

    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, pos: Optional[Tensor] = None):
        output = src

        for layer in self.layers:
            output = layer(output, pos=pos)

        if self.norm is not None:
            output = self.norm(output)

        return output


class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    # @get_local("weights")
    def forward_post(self, src, pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(src, pos)
        src2, weights = self.self_attn(q, k, value=src, need_weights=False)
        
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward_pre(self, src, pos: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2, weights = self.self_attn(q, k, value=src2)
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src, pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, pos)
        return self.forward_post(src, pos)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):

    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"Expected relu, gelu or glu, got {activation}.")
