"""
Multi-Scale Hybrid Encoder (RT-DETR / DEIMv2-style) for SharpDEIM.
Operates on 4 feature scales: P2 (Stride 4), P3 (Stride 8), P4 (Stride 16), P5 (Stride 32).
1. Intra-scale Interaction (AIFI): Transformer encoder on P5 (and optionally P4) with 2D sincos pos embed.
2. Cross-scale Fusion (CCFM): Top-down & bottom-up PANet-style fusion with RepC3 blocks,
   preserving P2 high-resolution small-object details while enriching it with deep semantics.
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import ConvBNAct


class RepVggBlock(nn.Module):
    """RepVGG-style 3x3 + 1x1 parallel conv block (training-time)."""

    def __init__(self, channels: int, act: str = "silu") -> None:
        super().__init__()
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True) if act == "silu" else nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv3x3(x) + self.conv1x1(x))


class CSPRepLayer(nn.Module):
    """CSP-style RepC3 fusion block used in RT-DETR / DEIMv2 CCFM."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 3,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = int(out_channels * expansion)
        self.conv1 = ConvBNAct(in_channels, hidden, kernel_size=1, padding=0, act="silu")
        self.conv2 = ConvBNAct(in_channels, hidden, kernel_size=1, padding=0, act="silu")
        self.bottlenecks = nn.Sequential(*[RepVggBlock(hidden, act="silu") for _ in range(num_blocks)])
        self.conv3 = ConvBNAct(hidden * 2, out_channels, kernel_size=1, padding=0, act="silu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.bottlenecks(self.conv1(x))
        x2 = self.conv2(x)
        return self.conv3(torch.cat([x1, x2], dim=1))


class AIFIBlock(nn.Module):
    """Attention-based Intra-scale Feature Interaction on high-level feature map (P5)."""

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    @staticmethod
    def _build_2d_sincos_pos(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
        y = torch.arange(h, device=device, dtype=torch.float32)
        x = torch.arange(w, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        pos_dim = dim // 4
        omega = torch.arange(pos_dim, device=device, dtype=torch.float32) / pos_dim
        omega = 1.0 / (10000.0 ** omega)
        out_y = grid_y.reshape(-1, 1) * omega.reshape(1, -1)
        out_x = grid_x.reshape(-1, 1) * omega.reshape(1, -1)
        pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
        if pos.shape[1] < dim:
            pos = F.pad(pos, (0, dim - pos.shape[1]))
        return pos.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pos = self._build_2d_sincos_pos(h, w, c, x.device)
        tokens = x.flatten(2).transpose(1, 2) + pos
        out = self.encoder(tokens)
        return out.transpose(1, 2).reshape(b, c, h, w)


class HybridEncoder(nn.Module):
    """
    4-Scale Hybrid Encoder (P2, P3, P4, P5) for SharpDEIM.
    Top-down FPN + Bottom-up PAN with CSPRepLayer blocks.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        dim_feedforward: int = 1024,
        num_rep_blocks: int = 2,
        aifi_layers: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Intra-scale interaction on P5
        self.aifi_p5 = AIFIBlock(
            d_model=d_model,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            num_layers=aifi_layers,
        )

        # Top-down FPN: P5 -> P4 -> P3 -> P2
        self.lat_p5 = ConvBNAct(d_model, d_model, kernel_size=1, padding=0, act="silu")
        self.fpn_p4 = CSPRepLayer(d_model * 2, d_model, num_blocks=num_rep_blocks)

        self.lat_p4 = ConvBNAct(d_model, d_model, kernel_size=1, padding=0, act="silu")
        self.fpn_p3 = CSPRepLayer(d_model * 2, d_model, num_blocks=num_rep_blocks)

        self.lat_p3 = ConvBNAct(d_model, d_model, kernel_size=1, padding=0, act="silu")
        self.fpn_p2 = CSPRepLayer(d_model * 2, d_model, num_blocks=num_rep_blocks)

        # Bottom-up PAN: P2 -> P3 -> P4 -> P5
        self.down_p2 = ConvBNAct(d_model, d_model, kernel_size=3, stride=2, act="silu")
        self.pan_p3 = CSPRepLayer(d_model * 2, d_model, num_blocks=num_rep_blocks)

        self.down_p3 = ConvBNAct(d_model, d_model, kernel_size=3, stride=2, act="silu")
        self.pan_p4 = CSPRepLayer(d_model * 2, d_model, num_blocks=num_rep_blocks)

        self.down_p4 = ConvBNAct(d_model, d_model, kernel_size=3, stride=2, act="silu")
        self.pan_p5 = CSPRepLayer(d_model * 2, d_model, num_blocks=num_rep_blocks)

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        p2, p3, p4, p5 = feats

        # 1. AIFI on P5
        p5 = self.aifi_p5(p5)

        # 2. Top-down FPN
        p5_lat = self.lat_p5(p5)
        p4_td = self.fpn_p4(
            torch.cat([F.interpolate(p5_lat, size=p4.shape[-2:], mode="nearest"), p4], dim=1)
        )

        p4_lat = self.lat_p4(p4_td)
        p3_td = self.fpn_p3(
            torch.cat([F.interpolate(p4_lat, size=p3.shape[-2:], mode="nearest"), p3], dim=1)
        )

        p3_lat = self.lat_p3(p3_td)
        p2_out = self.fpn_p2(
            torch.cat([F.interpolate(p3_lat, size=p2.shape[-2:], mode="nearest"), p2], dim=1)
        )

        # 3. Bottom-up PAN
        p3_out = self.pan_p3(torch.cat([self.down_p2(p2_out), p3_lat], dim=1))
        p4_out = self.pan_p4(torch.cat([self.down_p3(p3_out), p4_lat], dim=1))
        p5_out = self.pan_p5(torch.cat([self.down_p4(p4_out), p5_lat], dim=1))

        return [p2_out, p3_out, p4_out, p5_out]
