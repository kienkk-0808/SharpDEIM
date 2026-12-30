"""
Feature Fusion & Spatial Tuning Adapter (STA) for SharpDEIM.
- Aligns and fuses DINOv3 ViT semantic features (Stride 16) with High-Res CNN spatial features (Stride 4, 8, 16).
- Uses Windowed Cross-Attention (O(N * W^2) linear complexity for high-res VisDrone/AI-TOD)
  + Gated Spatial-Semantic Fusion (GSSF) across Stride 4, 8, 16.
- Generates the 4-level Feature Pyramid: P2 (Stride 4), P3 (Stride 8), P4 (Stride 16), P5 (Stride 32).
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import ConvBNAct


class GatedSpatialSemanticFusion(nn.Module):
    """
    Adaptively fuses fine spatial CNN features with upsampled/aligned ViT semantic features
    using a pixel-wise spatial-channel gate so small-object edges are preserved.
    """

    def __init__(self, spatial_ch: int, semantic_ch: int, out_ch: int) -> None:
        super().__init__()
        self.spatial_proj = ConvBNAct(spatial_ch, out_ch, kernel_size=1, stride=1, padding=0, act="silu")
        self.semantic_proj = ConvBNAct(semantic_ch, out_ch, kernel_size=1, stride=1, padding=0, act="silu")

        self.gate = nn.Sequential(
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Sigmoid(),
        )
        self.refine = ConvBNAct(out_ch, out_ch, kernel_size=3, stride=1, act="silu")

    def forward(self, f_spatial: torch.Tensor, f_semantic: torch.Tensor) -> torch.Tensor:
        if f_semantic.shape[-2:] != f_spatial.shape[-2:]:
            f_semantic = F.interpolate(
                f_semantic, size=f_spatial.shape[-2:], mode="bilinear", align_corners=False
            )
        s = self.spatial_proj(f_spatial)
        m = self.semantic_proj(f_semantic)
        g = self.gate(torch.cat([s, m], dim=1))
        fused = g * s + (1.0 - g) * m + s
        return self.refine(fused)


class WindowedCrossAttentionFusionS16(nn.Module):
    """
    Windowed Cross-Attention + Gated Fusion at Stride 16:
    Partitions Stride-16 feature maps into local windows (default 8x8) so cross-attention
    between CNN spatial queries and DINOv3 semantic keys/values scales linearly O(N)
    even on 1024x1024 high-resolution small-object datasets.
    """

    def __init__(
        self,
        cnn_ch: int,
        vit_ch: int,
        out_ch: int,
        num_heads: int = 8,
        window_size: int = 8,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.q_proj = nn.Conv2d(cnn_ch, out_ch, kernel_size=1, bias=False)
        self.kv_proj = nn.Conv2d(vit_ch, out_ch, kernel_size=1, bias=False)
        self.norm_q = nn.LayerNorm(out_ch)
        self.norm_kv = nn.LayerNorm(out_ch)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=out_ch, num_heads=num_heads, dropout=0.0, batch_first=True
        )
        self.gate_fusion = GatedSpatialSemanticFusion(cnn_ch, out_ch, out_ch)

    def _window_partition(self, x: torch.Tensor, ws: int) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
        b, c, h, w = x.shape
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        hp, wp = h + pad_h, w + pad_w
        # (B, C, hp//ws, ws, wp//ws, ws) -> (B * num_win, ws*ws, C)
        x = x.view(b, c, hp // ws, ws, wp // ws, ws)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous().view(-1, ws * ws, c)
        return x, (h, w, hp, wp)

    @staticmethod
    def _window_unpartition(
        windows: torch.Tensor, ws: int, b: int, c: int, dims: Tuple[int, int, int, int]
    ) -> torch.Tensor:
        h, w, hp, wp = dims
        x = windows.view(b, hp // ws, wp // ws, ws, ws, c)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous().view(b, c, hp, wp)
        return x[:, :, :h, :w]

    def forward(self, f_cnn16: torch.Tensor, f_vit16: torch.Tensor) -> torch.Tensor:
        b, _, h, w = f_cnn16.shape
        if f_vit16.shape[-2:] != (h, w):
            f_vit16 = F.interpolate(f_vit16, size=(h, w), mode="bilinear", align_corners=False)

        q_map = self.q_proj(f_cnn16)
        kv_map = self.kv_proj(f_vit16)
        c = q_map.shape[1]

        ws = min(self.window_size, max(h, w))
        q_win, dims = self._window_partition(q_map, ws)
        kv_win, _ = self._window_partition(kv_map, ws)

        q_n = self.norm_q(q_win)
        kv_n = self.norm_kv(kv_win)
        attn_out, _ = self.cross_attn(q_n, kv_n, kv_n, need_weights=False)
        aligned_win = q_win + attn_out
        semantic_aligned = self._window_unpartition(aligned_win, ws, b, c, dims)

        return self.gate_fusion(f_cnn16, semantic_aligned)


class SpatialTuningAdapter(nn.Module):
    """
    Spatial Tuning Adapter (STA):
    Produces P2 (Stride 4), P3 (Stride 8), P4 (Stride 16), and P5 (Stride 32)
    by fusing DINOv3 semantic features with High-Res CNN spatial features.
    """

    def __init__(
        self,
        vit_dim: int = 384,
        cnn_channels: Tuple[int, int, int] = (64, 128, 256),
        d_model: int = 256,
        num_heads: int = 8,
        window_size: int = 8,
    ) -> None:
        super().__init__()
        c4, c8, c16 = cnn_channels

        # Stride 16: Windowed Cross-Attention + Gated Fusion -> P4
        self.fuse_s16 = WindowedCrossAttentionFusionS16(
            c16, vit_dim, d_model, num_heads=num_heads, window_size=window_size
        )

        # Stride 8: Top-down semantic propagation + Gated Fusion -> P3
        self.fuse_s8 = GatedSpatialSemanticFusion(c8, d_model, d_model)

        # Stride 4: Top-down semantic propagation + Gated Fusion -> P2 (Crucial for Small Objects)
        self.fuse_s4 = GatedSpatialSemanticFusion(c4, d_model, d_model)

        # Stride 32: Downsample P4 -> P5
        self.down_p5 = ConvBNAct(d_model, d_model, kernel_size=3, stride=2, act="silu")

    def forward(
        self, vit_s16: torch.Tensor, cnn_feats: Dict[str, torch.Tensor]
    ) -> List[torch.Tensor]:
        p4 = self.fuse_s16(cnn_feats["s16"], vit_s16) # Stride 16
        p3 = self.fuse_s8(cnn_feats["s8"], p4)        # Stride 8
        p2 = self.fuse_s4(cnn_feats["s4"], p3)        # Stride 4
        p5 = self.down_p5(p4)                         # Stride 32
        return [p2, p3, p4, p5]
