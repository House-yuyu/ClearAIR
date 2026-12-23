"""Main ClearAIR model with frozen real or dummy auxiliary priors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .auxiliary import MLLMIQA, SemanticGuidanceUnit, TaskIdentifier
from .blocks import (
    Downsample,
    OverlapPatchEmbed,
    PromptTransformerBlock,
    Upsample,
)
from .modules import (
    DegradationAwareModule,
    DegradationPromptGenerator,
    IQAAdapter,
    QualityGuidanceModule,
    TransposedSemanticCrossAttention,
    mask_average_pool_v2,
)


@dataclass
class ClearAIRConfig:
    in_channels: int = 3
    out_channels: int = 3
    base_dim: int = 48
    num_blocks: List[int] = field(default_factory=lambda: [3, 5, 6, 8])
    num_heads: List[int] = field(default_factory=lambda: [1, 2, 4, 8])
    num_refinement_blocks: int = 4
    ffn_expansion: float = 2.66
    bias: bool = False

    # Auxiliary dimensions & conditioning
    iqa_hidden_dim: int = 4096
    iqa_mid_dim: int = 128
    prompt_dim: int = 192
    fc_dim: int = 512
    fd_dim: int = 512
    num_deg_prompts: int = 16
    num_content_tokens: int = 8
    num_masks: int = 16
    mask_dropout: float = 0.2
    grad_checkpoint_highres: bool = False

    # Auxiliary backend settings
    dummy_auxiliaries: bool = True
    auxiliary_device: str = "cuda"
    deqa_model_path: str = "pretrained/DeQA-Score-Mix3"
    deqa_load_in_4bit: bool = True
    sam2_model_path: str = "pretrained/sam2/sam2.1_hiera_tiny.pt"
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_t.yaml"
    sam2_points_per_batch: int = 16
    sam2_points_per_crop: int = 4
    sam2_pred_iou_thresh: float = 0.50
    daclip_checkpoint_path: str = "pretrained/daclip/daclip_ViT-B-32.pt"


class ConditionedLevel(nn.Module):
    def __init__(
        self,
        dim: int,
        num_blocks: int,
        num_heads: int,
        prompt_dim: int,
        fq_dim: int,
        fc_dim: int,
        num_content_tokens: int = 8,
        ffn_expansion: float = 2.66,
        bias: bool = False,
    ):
        super().__init__()
        first = num_blocks // 2
        second = num_blocks - first

        self.pre_blocks = nn.ModuleList(
            [PromptTransformerBlock(dim, num_heads, ffn_expansion, bias) for _ in range(first)]
        )
        self.qgm = QualityGuidanceModule(dim, fq_dim)
        self.sem_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.sca = TransposedSemanticCrossAttention(dim, num_heads=num_heads, bias=bias)
        self.dam = DegradationAwareModule(
            dim,
            prompt_dim=prompt_dim,
            fc_dim=fc_dim,
            num_heads=num_heads,
            num_content_tokens=num_content_tokens,
            bias=bias,
        )
        self.post_blocks = nn.ModuleList(
            [PromptTransformerBlock(dim, num_heads, ffn_expansion, bias) for _ in range(second)]
        )

    def forward(
        self,
        x: torch.Tensor,
        f_q: torch.Tensor,
        f_sem: torch.Tensor,
        f_c: torch.Tensor,
        f_p: torch.Tensor,
    ) -> torch.Tensor:
        for blk in self.pre_blocks:
            x = blk(x)
        x = self.qgm(x, f_q)
        x = self.sca(x, self.sem_proj(f_sem))
        x = self.dam(x, f_c, f_p)
        for blk in self.post_blocks:
            x = blk(x)
        return x


class ClearAIR(nn.Module):
    """ClearAIR restoration network with frozen real or dummy auxiliaries."""

    def __init__(self, cfg: ClearAIRConfig | None = None):
        super().__init__()
        self.cfg = cfg or ClearAIRConfig()
        cfg = self.cfg

        dim = cfg.base_dim
        nb = cfg.num_blocks
        nh = cfg.num_heads
        ffn = cfg.ffn_expansion
        bias = cfg.bias
        prompt_dim = cfg.prompt_dim

        # Keep frozen auxiliaries outside nn.Module parameter tree so
        # state_dict() only contains trainable restoration weights (633 keys).
        object.__setattr__(self, "_online_aux", None)
        object.__setattr__(self, "_dummy_aux", None)
        if not cfg.dummy_auxiliaries:
            self.attach_online_auxiliaries(cfg.auxiliary_device)
        else:
            dummy_bundle = (
                MLLMIQA(hidden_dim=cfg.iqa_hidden_dim, out_dim=cfg.iqa_hidden_dim, dummy=True),
                SemanticGuidanceUnit(num_masks=cfg.num_masks, mask_dropout=0.0, dummy=True),
                TaskIdentifier(embed_dim=cfg.fc_dim, dummy=True),
            )
            object.__setattr__(self, "_dummy_aux", dummy_bundle)

        # ---- Prior adapters ------------------------------------------------
        self.iqa_adapter = IQAAdapter(
            in_dim=cfg.iqa_hidden_dim, mid_dim=cfg.iqa_mid_dim, out_dim=prompt_dim
        )
        self.fq_per_level = nn.ModuleList(
            [nn.Linear(prompt_dim, dim * (2 ** i)) for i in range(4)]
        )
        self.deg_prompt_gen = DegradationPromptGenerator(
            fd_dim=cfg.fd_dim,
            num_prompts=cfg.num_deg_prompts,
            prompt_dim=prompt_dim,
        )

        # ---- Shallow extraction --------------------------------------------
        self.patch_embed = OverlapPatchEmbed(cfg.in_channels, dim, bias=bias)

        # ---- Encoder -------------------------------------------------------
        self.enc1 = ConditionedLevel(
            dim, nb[0], nh[0], prompt_dim, dim, cfg.fc_dim,
            cfg.num_content_tokens, ffn, bias,
        )
        self.down1 = Downsample(dim)

        self.enc2 = ConditionedLevel(
            dim * 2, nb[1], nh[1], prompt_dim, dim * 2, cfg.fc_dim,
            cfg.num_content_tokens, ffn, bias,
        )
        self.down2 = Downsample(dim * 2)

        self.enc3 = ConditionedLevel(
            dim * 4, nb[2], nh[2], prompt_dim, dim * 4, cfg.fc_dim,
            cfg.num_content_tokens, ffn, bias,
        )
        self.down3 = Downsample(dim * 4)

        self.bottleneck = ConditionedLevel(
            dim * 8, nb[3], nh[3], prompt_dim, dim * 8, cfg.fc_dim,
            cfg.num_content_tokens, ffn, bias,
        )

        # ---- Decoder -------------------------------------------------------
        self.up3 = Upsample(dim * 8)
        self.reduce3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.dec3 = ConditionedLevel(
            dim * 4, nb[2], nh[2], prompt_dim, dim * 4, cfg.fc_dim,
            cfg.num_content_tokens, ffn, bias,
        )

        self.up2 = Upsample(dim * 4)
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.dec2 = ConditionedLevel(
            dim * 2, nb[1], nh[1], prompt_dim, dim * 2, cfg.fc_dim,
            cfg.num_content_tokens, ffn, bias,
        )

        self.up1 = Upsample(dim * 2)
        self.dec1 = ConditionedLevel(
            dim * 2, nb[0], nh[0], prompt_dim, dim * 2, cfg.fc_dim,
            cfg.num_content_tokens, ffn, bias,
        )

        # ---- Refinement & reconstruction ----------------------------------
        self.refine = nn.Sequential(
            *[
                PromptTransformerBlock(dim * 2, nh[0], ffn, bias)
                for _ in range(cfg.num_refinement_blocks)
            ]
        )
        self.output = nn.Conv2d(
            dim * 2, cfg.out_channels, kernel_size=3, stride=1, padding=1, bias=bias
        )

    def attach_online_auxiliaries(self, device: str | None = None) -> None:
        """Load the frozen real DeQA, SAM2, and DA-CLIP backends."""
        from .real_auxiliary import build_real_auxiliaries

        if device is not None:
            self.cfg.auxiliary_device = str(device)
        aux_bundle = build_real_auxiliaries(self.cfg)
        object.__setattr__(self, "_online_aux", aux_bundle)

    @torch.no_grad()
    def extract_priors(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract priors using real frozen auxiliaries or lightweight dummy proxies."""
        aux = getattr(self, "_online_aux", None)
        if aux is not None:
            prompt = (
                "USER: How would you rate the quality of this image?\n"
                "<|image|>\nASSISTANT: The quality of the image is"
            )
            q = aux.deqa(x, prompt).clone().to(device=x.device, dtype=x.dtype)
            fc, fd = aux.daclip(x)
            fc = fc.clone().to(device=x.device, dtype=x.dtype)
            fd = fd.clone().to(device=x.device, dtype=x.dtype)
            masks = aux.sam2(x, num_masks=self.cfg.num_masks).clone().to(
                device=x.device, dtype=torch.float32
            )
            return {"q": q, "fc": fc, "fd": fd, "masks": masks}

        dummy = getattr(self, "_dummy_aux", None)
        if dummy is None:
            raise RuntimeError("No priors supplied and no auxiliary backend is initialized.")
        iqa, sgu, task_id = dummy
        iqa.to(x.device)
        sgu.to(x.device)
        task_id.to(x.device)
        x_f32 = x.float()
        q = iqa(x_f32).to(device=x.device, dtype=x.dtype)
        fc, fd = task_id(x_f32)
        fc = fc.to(device=x.device, dtype=x.dtype)
        fd = fd.to(device=x.device, dtype=x.dtype)
        masks = sgu(x_f32).to(device=x.device, dtype=torch.float32)
        return {"q": q, "fc": fc, "fd": fd, "masks": masks}

    def _semantic_features(self, feats: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        _, _, h, w = feats.shape
        if masks.shape[-2:] != (h, w):
            masks_resized = F.interpolate(masks, size=(h, w), mode="nearest")
        else:
            masks_resized = masks
        return mask_average_pool_v2(
            feats,
            masks_resized,
            mask_dropout=self.cfg.mask_dropout,
            training=self.training,
        )

    def forward(
        self,
        x: torch.Tensor,
        priors: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if priors is None:
            priors = self.extract_priors(x)

        q = priors["q"].to(device=x.device, dtype=x.dtype)
        fc = priors["fc"].to(device=x.device, dtype=x.dtype)
        fd = priors["fd"].to(device=x.device, dtype=x.dtype)
        masks = priors["masks"].to(device=x.device)

        f_q_root = self.iqa_adapter(q)
        f_q_levels = [proj(f_q_root) for proj in self.fq_per_level]
        f_p = self.deg_prompt_gen(fd)

        x0 = self.patch_embed(x)
        use_ckpt = self.cfg.grad_checkpoint_highres and self.training and torch.is_grad_enabled()

        sem1 = self._semantic_features(x0, masks)
        if use_ckpt:
            e1 = checkpoint(self.enc1, x0, f_q_levels[0], sem1, fc, f_p, use_reentrant=False)
        else:
            e1 = self.enc1(x0, f_q_levels[0], sem1, fc, f_p)
        e2_in = self.down1(e1)
        e2 = self.enc2(e2_in, f_q_levels[1], self._semantic_features(e2_in, masks), fc, f_p)
        e3_in = self.down2(e2)
        e3 = self.enc3(e3_in, f_q_levels[2], self._semantic_features(e3_in, masks), fc, f_p)
        b_in = self.down3(e3)
        b_out = self.bottleneck(b_in, f_q_levels[3], self._semantic_features(b_in, masks), fc, f_p)

        d3 = self.reduce3(torch.cat([self.up3(b_out), e3], dim=1))
        d3 = self.dec3(d3, f_q_levels[2], self._semantic_features(d3, masks), fc, f_p)

        d2 = self.reduce2(torch.cat([self.up2(d3), e2], dim=1))
        d2 = self.dec2(d2, f_q_levels[1], self._semantic_features(d2, masks), fc, f_p)

        d1 = torch.cat([self.up1(d2), e1], dim=1)
        sem_d1 = self._semantic_features(d1, masks)
        if use_ckpt:
            d1 = checkpoint(self.dec1, d1, f_q_levels[1], sem_d1, fc, f_p, use_reentrant=False)
            out = checkpoint(self.refine, d1, use_reentrant=False)
        else:
            d1 = self.dec1(d1, f_q_levels[1], sem_d1, fc, f_p)
            out = self.refine(d1)
        return x + self.output(out)
