import math
from functools import partial
import torch
import torch.nn as nn
from src.utils.tensors import trunc_normal_


class LearnablePositionalEncoding(nn.Module):
    """位置编码层"""

    def __init__(self, dim, max_len=1000, std=0.02):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(1, max_len, dim))
        trunc_normal_(self.embedding, std=std)

    def forward(self, x, indices=None):
        B, SeqLen, Dim = x.shape
        if indices is None:
            # 自动生成索引 [0, 1, ... SeqLen-1]
            idx = torch.arange(SeqLen, device=x.device).repeat(B, 1)
        else:
            idx = indices

        # Gather position embeddings: [1, MaxLen, Dim] -> [B, SeqLen, Dim]
        pos_emb = self.embedding.expand(B, -1, -1)
        gathered = torch.gather(pos_emb, 1, idx.unsqueeze(-1).expand(-1, -1, Dim))

        return x + gathered


class SpectralEmbedder(nn.Module):
    """
    负责将原始光谱及其一阶/二阶差分转换为特征向量。
    融合了原有的 Diff, SplitProject 和 Embedder 逻辑。
    """

    def __init__(self, dim, patch_size, num_orders=3, init_std=0.02, input_length=None, derivative_orders=None):
        super().__init__()
        self.derivative_orders = tuple(range(num_orders)) if derivative_orders is None else tuple(derivative_orders)
        if self.derivative_orders not in ((0,), (0, 1), (0, 2), (0, 1, 2)):
            raise ValueError(f"Unsupported derivative orders: {self.derivative_orders}")
        num_orders = len(self.derivative_orders)
        if dim % num_orders:
            raise ValueError("Embedding dimension must be divisible by the number of input branches")
        self.patch_size = int(patch_size)
        self.input_length = int(input_length) if input_length is not None else None
        self.num_patches = (
            self.input_length // self.patch_size if self.input_length is not None else None
        )
        if self.input_length is not None and self.input_length % self.patch_size != 0:
            raise ValueError(
                f"input_length={self.input_length} must be divisible by patch_size={self.patch_size}"
            )

        # 投影层：针对 原始, 一阶差分, 二阶差分
        sub_dim = dim // num_orders
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, sub_dim, kernel_size=patch_size, stride=patch_size),
                nn.LayerNorm(sub_dim)
            ) for _ in range(num_orders)
        ])

        self._init_std = init_std
        self.apply(self._init_weights)

    def _compute_diffs(self, x):
        """计算级联差分"""
        orders = [x]
        curr = x
        for _ in range(2):  # 计算 1阶 和 2阶
            d = torch.diff(curr, dim=-1)
            d = torch.cat([d, d[:, -1:]], dim=-1)
            orders.append(d)
            curr = d
        return orders

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError(f"SpectralEmbedder expects [batch, length], got {tuple(x.shape)}")
        if self.input_length is not None and x.shape[-1] != self.input_length:
            raise ValueError(
                f"Corrected JEPA expects preprocessed spectra of length {self.input_length}, "
                f"got {x.shape[-1]}. Raw 509-point spectra must pass through shared preprocessing."
            )
        if x.shape[-1] % self.patch_size != 0:
            raise ValueError(
                f"Spectrum length {x.shape[-1]} is not divisible by patch_size={self.patch_size}"
            )
        # 1. 计算多阶差分
        signals = self._compute_diffs(x)

        # 2. 生成 Padding Mask (检查 patch 是否含有 0)
        if self.input_length is not None:
            # Corrected JEPA uses replicate-last padding before the model, so
            # all 51 tokens are real. A reflectance value of exactly zero is
            # valid data and must never be mistaken for sequence padding.
            mask = torch.zeros(
                (x.shape[0], x.shape[1] // self.patch_size),
                dtype=torch.bool,
                device=x.device,
            )
        else:
            patches = x.unfold(1, self.patch_size, self.patch_size)
            mask = (patches == 0).any(dim=-1)  # legacy behavior

        # 3. 投影并拼接
        embeddings = []
        for order, proj_layer in zip(self.derivative_orders, self.projections):
            signal = signals[order]
            feat = signal.unsqueeze(1)
            feat = proj_layer[0](feat)
            feat = feat.transpose(1, 2)
            feat = proj_layer[1](feat)
            embeddings.append(feat)

        return torch.cat(embeddings, dim=-1), mask

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            trunc_normal_(m.weight, std=self._init_std)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


class TransformerBlock(nn.Module):
    """标准的 Transformer Encoder Block"""

    def __init__(self, dim, num_heads, mlp_ratio=4., drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm2 = norm_layer(dim)
        mid_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mid_dim),
            act_layer(),
            nn.Dropout(drop),
            nn.Linear(mid_dim, dim),
            nn.Dropout(drop)
        )
        self.drop_path_rate = drop_path

    def _drop_path(self, x):
        if self.drop_path_rate == 0. or not self.training:
            return x
        keep = 1 - self.drop_path_rate
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep + torch.rand(shape, device=x.device, dtype=x.dtype)
        return x.div(keep) * random_tensor.floor()

    def forward(self, x, src_mask=None):
        res = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x, key_padding_mask=src_mask, need_weights=False)
        x = res + self._drop_path(x)
        x = x + self._drop_path(self.mlp(self.norm2(x)))
        return x


@torch.no_grad()
def _rescale_residual_outputs(blocks: nn.ModuleList) -> None:
    """Apply the paper's 1/sqrt(2 * layer_id) output-weight scaling."""
    for layer_id, block in enumerate(blocks, start=1):
        scale = math.sqrt(2.0 * layer_id)
        block.attn.out_proj.weight.div_(scale)
        block.mlp[3].weight.div_(scale)


class TransformerEncoder(nn.Module):
    """主干网络"""

    def __init__(self, dim, depth, heads, mlp_ratio=4., drop_path=0., init_std=0.02, **kwargs):
        super().__init__()
        self.dim = dim
        self.pos_encoder = LearnablePositionalEncoding(dim, std=init_std)

        dpr = torch.linspace(0, drop_path, depth).tolist()
        self.layers = nn.ModuleList([
            TransformerBlock(
                dim=dim, num_heads=heads, mlp_ratio=mlp_ratio,
                drop_path=dpr[i], norm_layer=partial(nn.LayerNorm, eps=1e-6)
            ) for i in range(depth)
        ])

        self.apply(lambda m: self._init_weights(m, init_std))
        _rescale_residual_outputs(self.layers)

    def _init_weights(self, m, std):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=std)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0)

    def forward(self, x, mask=None, indices=None):
        x = self.pos_encoder(x, indices=indices)
        for layer in self.layers:
            x = layer(x, src_mask=mask)
        return x


class MaskPredictor(nn.Module):
    """MIM (Masked Image Modeling) 风格的预测头"""

    def __init__(self, in_dim, pred_dim, depth, heads, **kwargs):
        super().__init__()

        # 维度投影: Encoder Dim -> Predictor Dim
        self.proj_in = nn.Linear(in_dim, pred_dim)

        # 掩码 Token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        trunc_normal_(self.mask_token, std=0.02)

        # 位置编码 & Transformer
        self.pos_enc = LearnablePositionalEncoding(pred_dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(dim=pred_dim, num_heads=heads, norm_layer=partial(nn.LayerNorm, eps=1e-6))
            for _ in range(depth)
        ])

        # 输出投影
        self.norm_out = nn.LayerNorm(pred_dim)
        self.proj_out = nn.Linear(pred_dim, in_dim)
        _rescale_residual_outputs(self.blocks)

    def forward(self, ctx_emb, tgt_shape, ctx_idx, tgt_idx, repeat_num, valid_mask):
        # 1. 投影 Context 并添加位置编码
        ctx = self.proj_in(ctx_emb)
        ctx = self.pos_enc(ctx, ctx_idx)

        # 2. 复制以匹配 Target Block 数量，并筛选
        ctx = ctx.repeat_interleave(repeat_num, dim=0)
        ctx = ctx[valid_mask]

        # 3. 准备 Mask Tokens
        # ============ 关键修复：严格按照原版逻辑提取 Batch 和 Num_Tokens ============
        B_expand = tgt_shape[0]
        N_mask = tgt_shape[1]
        # =========================================================================

        masks = self.mask_token.repeat(B_expand, N_mask, 1)
        # 加上位置编码 (tgt_idx 已经由调用者传入并与 masks 对齐)
        masks = self.pos_enc(masks, tgt_idx[valid_mask])

        # 4. 拼接
        x = torch.cat([ctx, masks], dim=1)

        # 5. Transformer Pass
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_out(x)

        # 6. 只取 Mask 部分进行预测
        pred = x[:, ctx.shape[1]:]
        return self.proj_out(pred)


class EncoderFactory:
    """模型构建工厂"""

    @staticmethod
    def create(size, **kwargs):
        specs = {
            'tiny': {'dim': 96, 'depth': 2, 'heads': 3},
            'small': {'dim': 192, 'depth': 4, 'heads': 6},
            'base': {'dim': 384, 'depth': 6, 'heads': 6},
            'large': {'dim': 768, 'depth': 8, 'heads': 12},
        }
        if size not in specs:
            raise ValueError(f"Unknown size: {size}")

        config = specs[size]
        return TransformerEncoder(
            dim=config['dim'], depth=config['depth'], heads=config['heads'], **kwargs
        )


class UpModel(nn.Module):
    """主入口模型"""

    def __init__(
        self,
        model_size,
        patch_size=10,
        pred_depth=4,
        pred_emb_dim=96,
        input_length=None,
        derivative_orders=None,
    ):
        super().__init__()

        self.encoder = EncoderFactory.create(model_size)

        # Match the paper: the predictor uses the encoder's attention head count.
        pred_heads = self.encoder.layers[0].attn.num_heads
        if pred_emb_dim % pred_heads != 0:
            raise ValueError(
                f"predictor dim {pred_emb_dim} must be divisible by {pred_heads} heads"
            )

        self.predictor = MaskPredictor(
            in_dim=self.encoder.dim,
            pred_dim=pred_emb_dim,
            depth=pred_depth,
            heads=pred_heads
        )

        self.embedder = SpectralEmbedder(
            self.encoder.dim,
            patch_size,
            input_length=input_length,
            derivative_orders=derivative_orders,
        )

    def forward(self, x):
        feats, mask = self.embedder(x)
        encoded = self.encoder(feats, mask=mask)
        return torch.cat([encoded, mask.unsqueeze(-1)], dim=-1)
