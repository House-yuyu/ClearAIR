"""Resolution-invariant, zero-init residual conditioning modules for ClearAIR.

Modules:
  1. IQAAdapter: LayerNorm(4096) -> Linear -> GELU -> Linear.
  2. QualityGuidanceModule (QGM): residual FiLM modulation with zero-init projection.
  3. mask_average_pool_v2: explicit background channel + overlap-normalized MAP.
  4. TransposedSemanticCrossAttention (SCA): O(C^2 HW) transposed channel cross-attention.
  5. DegradationPromptGenerator: prototype attention + direct linear residual from f_d.
  6. DegradationAwareModule (DAM): multi-token content cross-attention + local
     frequency-spatial gating.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import LayerNorm2d


class IQAAdapter(nn.Module):
    """Maps raw 4096-D DeQA hidden state Q to a compact quality embedding."""

    def __init__(self, in_dim: int = 4096, mid_dim: int = 256, out_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, out_dim),
        )

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return self.net(q)


class QualityGuidanceModule(nn.Module):
    """Residual FiLM modulation conditioned on the DeQA quality embedding."""

    def __init__(self, dim: int, fq_dim: int):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        self.scale = nn.Linear(fq_dim, dim)
        self.shift = nn.Linear(fq_dim, dim)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)
        nn.init.zeros_(self.proj.weight)

    def forward(self, x: torch.Tensor, fq: torch.Tensor) -> torch.Tensor:
        gamma = self.scale(fq).unsqueeze(-1).unsqueeze(-1)
        beta = self.shift(fq).unsqueeze(-1).unsqueeze(-1)
        mod = self.norm(x) * (1.0 + gamma) + beta
        return x + self.proj(mod)


def mask_average_pool_v2(
    features: torch.Tensor,
    masks: torch.Tensor,
    *,
    mask_dropout: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """Overlap-normalized Mask Average Pooling with explicit background channel.

    Parameters
    ----------
    features : (B, C, H, W)
    masks    : (B, Nm, H, W) in [0, 1]
    returns  : (B, C, H, W)
    """
    b, c, h, w = features.shape
    orig_dtype = features.dtype

    m = masks.to(device=features.device, dtype=torch.float32)
    if training and mask_dropout > 0.0:
        keep = (torch.rand(b, m.shape[1], 1, 1, device=m.device) >= mask_dropout).to(
            m.dtype
        )
        m = m * keep

    # Explicit background mask for pixels not covered by any active mask.
    coverage = m.sum(dim=1, keepdim=True)
    bg = (coverage < 0.5).to(m.dtype)
    all_masks = torch.cat([m, bg], dim=1)  # (B, Nm + 1, H, W)

    # Partition of unity across overlapping masks.
    denom = all_masks.sum(dim=1, keepdim=True).clamp_min(1.0)
    norm_masks = all_masks / denom

    feat_flat = features.float().reshape(b, c, -1)  # (B, C, HW)
    mask_flat = norm_masks.reshape(b, all_masks.shape[1], -1)  # (B, Nm+1, HW)

    region_sum = mask_flat @ feat_flat.transpose(1, 2)  # (B, Nm+1, C)
    region_area = mask_flat.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # (B, Nm+1, 1)
    region_mean = region_sum / region_area

    f_sem = region_mean.transpose(1, 2) @ mask_flat  # (B, C, HW)
    return f_sem.reshape(b, c, h, w).to(orig_dtype)


class TransposedSemanticCrossAttention(nn.Module):
    """Resolution-invariant O(C^2 HW) transposed semantic cross-attention."""

    def __init__(self, dim: int, num_heads: int = 4, bias: bool = False):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.norm = LayerNorm2d(dim)
        self.semantic_norm = LayerNorm2d(dim)

        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias
        )
        self.kv_proj = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(
            dim * 2,
            dim * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim * 2,
            bias=bias,
        )
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, f_sem: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        orig_dtype = x.dtype

        q = self.q_dwconv(self.q_proj(self.norm(x)))
        kv = self.kv_dwconv(self.kv_proj(self.semantic_norm(f_sem)))
        k, v = kv.chunk(2, dim=1)

        head_dim = c // self.num_heads
        q = q.reshape(b, self.num_heads, head_dim, h * w).float()
        k = k.reshape(b, self.num_heads, head_dim, h * w).float()
        v = v.reshape(b, self.num_heads, head_dim, h * w).float()

        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)

        attn = (q @ k.transpose(-2, -1)) * self.temperature.float()
        attn = attn.softmax(dim=-1)
        out = (attn @ v).to(orig_dtype).reshape(b, c, h, w)
        return x + self.out_proj(out)


class DegradationPromptGenerator(nn.Module):
    """Combines soft prototype selection with continuous degradation residual."""

    def __init__(self, fd_dim: int = 512, num_prompts: int = 16, prompt_dim: int = 192):
        super().__init__()
        self.prompts = nn.Parameter(torch.randn(num_prompts, prompt_dim) * 0.02)
        self.fd_mlp = nn.Sequential(
            nn.Linear(fd_dim, fd_dim // 2),
            nn.GELU(),
            nn.Linear(fd_dim // 2, num_prompts),
        )
        self.prompt_mlp = nn.Sequential(
            nn.Linear(prompt_dim, prompt_dim),
            nn.GELU(),
            nn.Linear(prompt_dim, prompt_dim),
        )
        self.fd_direct = nn.Linear(fd_dim, prompt_dim)

    def forward(self, fd: torch.Tensor) -> torch.Tensor:
        weights = self.fd_mlp(fd).softmax(dim=-1)
        weighted = weights @ self.prompts
        return self.prompt_mlp(weighted) + self.fd_direct(fd)


class DegradationAwareModule(nn.Module):
    """Multi-token content cross-attention + local frequency-spatial gating."""

    def __init__(
        self,
        dim: int,
        prompt_dim: int = 192,
        fc_dim: int = 512,
        num_heads: int = 4,
        num_content_tokens: int = 8,
        bias: bool = False,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_content_tokens = num_content_tokens
        self.scale = self.head_dim ** -0.5

        self.norm = LayerNorm2d(dim)
        self.in_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        # Multi-token content cross-attention: softmax is over M tokens (not HW).
        fc_rank = min(fc_dim, 64)
        self.fc_down = nn.Sequential(
            nn.Linear(fc_dim, fc_rank),
            nn.GELU(),
        )
        self.fc_k = nn.Linear(fc_rank, num_content_tokens * dim)
        self.fc_v = nn.Linear(fc_rank, num_content_tokens * dim)
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.attn_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        # Frequency-spatial modulation driven by degradation prompt F_p.
        self.fp_mod = nn.Sequential(
            nn.Linear(prompt_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim * 3),
        )
        nn.init.zeros_(self.fp_mod[-1].weight)
        nn.init.zeros_(self.fp_mod[-1].bias)
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=True),
            nn.Conv2d(dim, 1, kernel_size=1, bias=True),
        )

        # Zero-init fusion residual.
        self.fuse = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        nn.init.zeros_(self.fuse.weight)
        if self.fuse.bias is not None:
            nn.init.zeros_(self.fuse.bias)

    def forward(self, x: torch.Tensor, fc: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        orig_dtype = x.dtype

        x_hat = self.in_conv(self.norm(x))

        # --- Multi-token content cross-attention (softmax over M=8) --------
        fc_r = self.fc_down(fc)
        q = self.q_proj(x_hat).reshape(b, self.num_heads, self.head_dim, h * w).transpose(-2, -1)
        k = self.fc_k(fc_r).reshape(b, self.num_content_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.fc_v(fc_r).reshape(b, self.num_content_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = (q.float() @ k.float().transpose(-2, -1)) * self.scale  # (B, heads, HW, M)
        attn = attn.softmax(dim=-1)
        x_att = (attn @ v.float()).to(orig_dtype)  # (B, heads, HW, head_dim)
        x_att = x_att.transpose(-2, -1).reshape(b, c, h, w)
        x_att = self.attn_proj(x_att)

        # --- Local frequency-spatial modulation ----------------------------
        low = F.avg_pool2d(x_hat, kernel_size=3, stride=1, padding=1)
        high = x_hat - low
        g_low, g_high, g_bias = self.fp_mod(fp).chunk(3, dim=-1)
        g_low = g_low.unsqueeze(-1).unsqueeze(-1)
        g_high = g_high.unsqueeze(-1).unsqueeze(-1)
        g_bias = g_bias.unsqueeze(-1).unsqueeze(-1)
        m_spatial = torch.sigmoid(self.spatial_conv(x_hat))
        f_m = m_spatial * (low * (1.0 + g_low) + high * (1.0 + g_high) + g_bias)

        out = self.fuse(torch.cat([x_att, f_m], dim=1))
        return x + out


# Backward-compatible aliases for existing imports.
mask_average_pool = mask_average_pool_v2
SemanticCrossAttention = TransposedSemanticCrossAttention
