import torch
from torch import nn
from src.utils.tensors import trunc_normal_


class EfficientCrossAttention(nn.Module):
    """
    使用 Einstein Summation 约定的交叉注意力层，功能与原 CrossAttention 完全一致。
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, scale=None, attn_drop=0., proj_drop=0., **kwargs):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = scale or self.head_dim ** -0.5

        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_dropout = nn.Dropout(attn_drop)
        self.proj_layer = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(proj_drop)
        )

    def forward(self, x_q, x_kv, mask=None):
        B, N_q, C = x_q.shape
        _, N_kv, _ = x_kv.shape

        # Q: [B, N_q, Heads, Dim]
        q = self.to_q(x_q).view(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)

        # KV: [B, N_kv, 2, Heads, Dim] -> split -> [B, Heads, N_kv, Dim]
        kv = self.to_kv(x_kv).view(B, N_kv, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        # Scaled Dot-Product Attention
        dots = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            # Mask shape: [B, N_kv] -> [B, 1, 1, N_kv]
            # 注意：mask=True 表示被 mask 掉 (设为 -inf)
            dots = dots.masked_fill(mask[:, None, None, :] == True, float('-inf'))

        attn_weights = self.attn_dropout(dots.softmax(dim=-1))

        # Recombine heads
        out = (attn_weights @ v).transpose(1, 2).reshape(B, N_q, C)
        return self.proj_layer(out), attn_weights


class DenormHandler:
    """处理反归一化逻辑的独立组件"""

    @staticmethod
    def apply(value, scaler):
        if scaler is None:
            return value
        if scaler.numel() == 4:
            code, mean, std, _eps = scaler[0], scaler[1], scaler[2], scaler[3]
            transformed = value * std + mean
            code_i = int(torch.round(code).item())
            if code_i == 0:
                return torch.clamp(transformed, min=0.0)
            if code_i == 1:
                return torch.clamp(transformed, min=0.0).pow(2)
            if code_i == 2:
                return torch.clamp(torch.expm1(transformed), min=0.0)
            raise ValueError(f"Invalid robust target-transform code: {code_i}")
        # 线性 (TN)
        if scaler.numel() == 2:
            val = value * scaler[1] + scaler[0]
            return torch.clamp(val, min=0)
        # Log-space
        elif scaler.numel() >= 3:
            mean, std, eps = scaler[0], scaler[1], scaler[2]
            return torch.clamp(torch.exp(value * std + mean) - eps, min=0.0)
        else:
            # Fallback or strict error
            raise ValueError("Invalid scaler shape")


class TaskSpecificDecoder(nn.Module):
    """单任务解码器"""

    def __init__(self, embed_dim, num_heads, norm_scaler, init_std=0.02, norm_layer=nn.LayerNorm, cross_attention=True):
        super().__init__()
        # 注册 buffer
        if norm_scaler is not None:
            self.register_buffer("norm_params", torch.tensor(norm_scaler))
        else:
            self.register_buffer("norm_params", torch.tensor([0., 1.]))

        # 任务 Token
        self.cross_attention = bool(cross_attention)
        if self.cross_attention:
            self.query_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            trunc_normal_(self.query_token, std=init_std)

        # 网络层
        self.pre_norm = norm_layer(embed_dim)
        if self.cross_attention:
            self.attention = EfficientCrossAttention(embed_dim, num_heads)

        # 输出头
        self.regressor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim // 4, 1)
        )

    def forward(self, encoder_out, mask=None, return_attn=False, denorm=False):
        B = encoder_out.shape[0]

        # 扩展 query token
        if self.cross_attention:
            queries = self.query_token.expand(B, -1, -1)
            features, attn_map = self.attention(queries, self.pre_norm(encoder_out), mask=mask)
        else:
            valid = torch.ones_like(encoder_out[:, :, :1]) if mask is None else (~mask.bool()).unsqueeze(-1).to(encoder_out.dtype)
            features = (self.pre_norm(encoder_out) * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp_min(1)
            attn_map = None

        # 回归预测
        prediction = self.regressor(features).squeeze(-1)

        if return_attn:
            return attn_map

        if denorm:
            return DenormHandler.apply(prediction, self.norm_params)

        return prediction


class DownModel(nn.Module):
    def __init__(self, embed_dim, num_heads, task_configs, init_std=0.02, cross_attention=True):
        super().__init__()
        self.init_std = init_std
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # 使用 ModuleDict 管理多任务
        self.heads = nn.ModuleDict()
        for cfg in task_configs:
            self.heads[cfg["name"]] = TaskSpecificDecoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                norm_scaler=cfg["norm_scaler"],
                cross_attention=cross_attention,
            )

        self._init_all_weights()

    def _init_all_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                trunc_normal_(m.weight, std=self.init_std)
                if m.bias is not None: nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x, trait_name=None, return_attn=False, denorm=False):
        # 核心逻辑：分离 mask token 和 内容
        # x: [Batch, Length, Dim + 1] -> 最后一维是 mask flag
        content = x[:, :, :-1]
        mask_token = x[:, :, -1]

        # 如果指定了任务名，直接返回 Tensor
        if trait_name:
            return self.heads[trait_name](content, mask=mask_token, return_attn=return_attn, denorm=denorm)

        # 否则返回 Dict
        return {
            name: module(content, mask=mask_token, denorm=denorm)
            for name, module in self.heads.items()
        }
